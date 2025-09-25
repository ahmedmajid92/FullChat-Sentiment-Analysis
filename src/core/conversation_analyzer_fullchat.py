# src/core/conversation_analyzer_fullchat.py
import os, time
from typing import List, Dict, Any
from src.models.fullchat_multitask import FullChatMultiTask
m = FullChatMultiTask("models/fullchat-multilingual-v1")
demo = [{"role":"user","content":"Payment failed twice."},
        {"role":"assistant","content":"I’ve restored your payment; please try again."},
        {"role":"user","content":"Thanks, it works now."}]
print(m.predict_full_chat(demo))

class ChatSentimentAnalyzerFullChat:
    """
    Same public API as your existing ChatSentimentAnalyzer,
    but powered by the trained full-chat multi-task model.
    Keeps per-message breakdown for UI consistency.
    """

    def __init__(self, model_dir: str = None):
        root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.model_dir = model_dir or os.path.join(root, "models", "fullchat-multilingual-v1")
        self.model = FullChatMultiTask(self.model_dir)

    def analyze_conversation(self, messages: List[Dict[str,str]]) -> Dict[str,Any]:
        t0 = time.time()

        # Full-chat prediction
        chat_out = self.model.predict_full_chat(messages)
        # Per-turn breakdown
        details  = self.model.predict_per_message(messages)

        pos_sum = sum(d["sentiment"]["polarity"]["score"]
                      for d in details if d["sentiment"]["polarity"]["label"]=="positive")
        neg_sum = sum(d["sentiment"]["polarity"]["score"]
                      for d in details if d["sentiment"]["polarity"]["label"]=="negative")
        neu_sum = sum(d["sentiment"]["polarity"]["score"]
                      for d in details if d["sentiment"]["polarity"]["label"]=="neutral")

        out = {
            "polarity": chat_out["polarity"],
            "problem": {
                "exists": chat_out["problem"]["exists"],
                "resolved": chat_out["problem"]["resolved"],
                "llm_reason": None  # fill only if you use fallback later
            },
            "final": chat_out["final"],
            "detailed_analysis": details,
            "conversation_stats": {
                "total_messages": len(messages),
                "user_messages": sum(1 for m in messages if m["role"]=="user"),
                "assistant_messages": sum(1 for m in messages if m["role"]=="assistant"),
                "sentiment_breakdown": {
                    "positive": round(pos_sum,4),
                    "negative": round(neg_sum,4),
                    "neutral":  round(neu_sum,4),
                }
            },
            "processing_time": round(time.time()-t0, 4)
        }
        return out
