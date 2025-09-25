# scripts/train_fullchat_multilingual.py

import os, json, random
import pandas as pd
from typing import List
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModel,
    TrainingArguments, Trainer, set_seed
)
import torch
import torch.nn as nn
import numpy as np
import evaluate

# -------------------------------------------------------
# Paths
# -------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data", "custom")
OUT_DIR  = os.path.join(ROOT, "models", "fullchat-multilingual-v1")
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------
# Repro
# -------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

# -------------------------------------------------------
# A) Load & normalize the data
# -------------------------------------------------------
def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def file_lang(path: str) -> str:
    name = os.path.basename(path).lower()
    if "english" in name: return "en"
    if "iraqi"   in name: return "ar-iq"
    return "ar"  # default: Arabic (MSA)

def chat_to_text(chat):
    # Full-chat concatenation with speaker tags
    return "  ".join(f"[{m['role'].upper()}] {m['content']}" for m in chat)

pol_map = {"negative":0, "neutral":1, "positive":2}

def build_dataframe(files: List[str]) -> pd.DataFrame:
    rows = []
    for fp in files:
        lang = file_lang(fp)
        for item in load_jsonl(fp):
            lbl = item["label"]
            pol = pol_map[lbl["polarity"]["label"].lower()]
            prob_exists = 1 if lbl["problem"]["exists"] else 0
            resolved = 1 if (prob_exists and lbl["problem"].get("resolved", False)) else 0
            txt = chat_to_text(item["chat"])
            rows.append({
                "text": txt,
                "polarity": pol,          # 0/1/2
                "problem": prob_exists,   # 0/1
                "resolved": resolved,     # 0/1 (only meaningful if problem==1)
                "lang": lang
            })
    return pd.DataFrame(rows)

files = [
    os.path.join(DATA_DIR, "english_chats_1k.jsonl"),
    os.path.join(DATA_DIR, "arabic_chats_1k.jsonl"),
    os.path.join(DATA_DIR, "iraqi_chats_1k.jsonl"),
]
df = build_dataframe(files)

# Stratify on (lang, polarity, problem) to keep balance
strat = df[["lang","polarity","problem"]].astype(str).agg("-".join, axis=1)
train_df, test_df = train_test_split(df, test_size=0.1, random_state=SEED, stratify=strat)

# -------------------------------------------------------
# B) Tokenization
# -------------------------------------------------------
BASE = "xlm-roberta-base"   # multilingual & lightweight
tok = AutoTokenizer.from_pretrained(BASE)

def tokenize(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=512)

ds = DatasetDict({
    "train": Dataset.from_pandas(train_df, preserve_index=False),
    "test":  Dataset.from_pandas(test_df,  preserve_index=False)
}).map(tokenize, batched=True, desc="Tokenizing")

# Trainer expects 'labels' for the primary task; keep others as extra fields
ds = ds.rename_columns({
    "polarity": "labels",          # sentiment labels (0/1/2)
    "problem":  "labels_prob",     # problem labels   (0/1)
    "resolved": "labels_res"       # resolved labels  (0/1, ignored if problem=0)
})

# Mask resolved where problem == 0 (set to -100 so CE ignores)
def mask_resolved(example):
    if example["labels_prob"] == 0:
        example["labels_res"] = -100
    return example
ds = ds.map(mask_resolved)

cols = ["input_ids","attention_mask","labels","labels_prob","labels_res"]
ds.set_format("torch", columns=cols)

# -------------------------------------------------------
# C) Multi-head model
# -------------------------------------------------------
class MultiHeadXLMR(nn.Module):
    """
    Encoder + 3 classification heads:
      - sent_head: polarity (3)
      - prob_head: problem  (2)
      - res_head : resolved (2, masked when problem=0)
    """
    def __init__(self, base_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.sent_head = nn.Linear(hidden, 3)
        self.prob_head = nn.Linear(hidden, 2)
        self.res_head  = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask,
                labels=None, labels_prob=None, labels_res=None):
        enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        cls = enc.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)

        logits_sent = self.sent_head(cls)
        logits_prob = self.prob_head(cls)
        logits_res  = self.res_head(cls)

        loss = None
        if labels is not None:
            ce = nn.CrossEntropyLoss()
            loss_sent = ce(logits_sent, labels)
            loss_prob = ce(logits_prob, labels_prob)

            # resolved has masked labels (-100)
            ce_ignore = nn.CrossEntropyLoss(ignore_index=-100)
            loss_res  = ce_ignore(logits_res, labels_res)

            # slightly up-weight resolution (it’s the trickiest one)
            loss = loss_sent + loss_prob + 1.2 * loss_res

        # Trainer will grab "logits" as eval_pred.predictions; we also return the others
        return {
            "loss": loss,
            "logits": logits_sent,     # used for metrics (sentiment)
            "logits_prob": logits_prob,
            "logits_res":  logits_res,
        }

model = MultiHeadXLMR(BASE)

# -------------------------------------------------------
# D) Metrics (robust to tuple/array for preds and labels)
# -------------------------------------------------------
acc = evaluate.load("accuracy")
f1  = evaluate.load("f1")

def compute_metrics(eval_pred):
    preds_obj = eval_pred.predictions
    labels_obj = eval_pred.label_ids

    # Extract sentiment logits
    if isinstance(preds_obj, (list, tuple)):
        logits_sent = preds_obj[0]
    else:
        logits_sent = preds_obj

    # Extract sentiment labels (the first element corresponds to "labels")
    if isinstance(labels_obj, (list, tuple)):
        labels_sent = labels_obj[0]
    else:
        labels_sent = labels_obj

    preds = np.argmax(logits_sent, axis=1)
    return {
        "sent_acc": acc.compute(predictions=preds, references=labels_sent)["accuracy"],
        "sent_f1_macro": f1.compute(predictions=preds, references=labels_sent, average="macro")["f1"]
    }

# -------------------------------------------------------
# E) Trainer (FP16, warmup, logging)
# -------------------------------------------------------
args = TrainingArguments(
    output_dir=OUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="sent_f1_macro",

    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=6,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),

    logging_dir=os.path.join(OUT_DIR, "logs"),
    logging_strategy="steps",
    logging_steps=50,
    report_to=[],

    remove_unused_columns=False,   # <— IMPORTANT on older Transformers
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    compute_metrics=compute_metrics,
)

# -------------------------------------------------------
# Train & Save (single combined checkpoint)
# -------------------------------------------------------
if __name__ == "__main__":
    trainer.train()

    # Save tokenizer (so inference can load from OUT_DIR)
    tok.save_pretrained(OUT_DIR)

    # Save full module state (encoder + heads)
    model_to_save = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    full_state_path = os.path.join(OUT_DIR, "full_state.pt")
    torch.save(model_to_save.state_dict(), full_state_path)

    # Also save a small meta so the loader knows the backbone name
    with open(os.path.join(OUT_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"base_name": BASE}, f, ensure_ascii=False, indent=2)

    print(f"✅ Training complete.")
    print(f"✅ Saved tokenizer to: {OUT_DIR}")
    print(f"✅ Saved FULL state to: {full_state_path}")
    print(f"ℹ️  Load with FullChatMultiTask(model_dir='{OUT_DIR}')")
