import sys
sys.path.insert(0, ".")
import torch
import json
from collections import Counter
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import load_config
from torch.utils.data import DataLoader

vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
cfg = load_config("results/iteration_4/config.yaml")

model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=cfg.external)
ckpt = torch.load("results/iteration_4/best.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]
rem298   = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) > 3]

def eval_records(records, name):
    dl = DataLoader(ReasoningDataset(records, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    preds, labels = [], []
    with torch.no_grad():
        for b in dl:
            out, _ = model(b["facts"], b["fact_mask"])
            preds.extend(out.argmax(-1).tolist())
            labels.extend(b["label"].tolist())
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    print(f"\n{name} (N={len(records)}): Acc = {acc:.4%}")
    print(f"  Preds:  {Counter(preds)}")
    print(f"  Labels: {Counter(labels)}")
    cm = Counter(zip(labels, preds))
    print(f"  (label, pred): {dict(cm)}")

eval_records(cur, "All 500")
eval_records(exact202, "Exact 202")
eval_records(rem298, "Remaining 298")
