# sanity_eval.py (run from repo root)
from src.models.fullchat_multitask import FullChatMultiTask

m = FullChatMultiTask("models/fullchat-multilingual-v1")

good = [
    {"role":"user","content":"Payment failed twice."},
    {"role":"assistant","content":"I’ve restored the payment; please try again."},
    {"role":"user","content":"Thanks, it works now!"}
]
bad = [
    {"role":"user","content":"Charged twice; refund never arrived."},
    {"role":"assistant","content":"I'll check."},
    {"role":"user","content":"Still no update. This is unacceptable."}
]

print("GOOD:", m.predict_full_chat(good))
print("BAD :", m.predict_full_chat(bad))
