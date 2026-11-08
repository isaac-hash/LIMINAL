import sys
sys.path.insert(0, ".")
import torch
import json
from torch.utils.data import DataLoader
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import load_config

vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
cfg = load_config("results/iteration_4/config.yaml")
model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=cfg.external)
ckpt = torch.load("results/iteration_4/best.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

adapter = ProntoQAAdapter()
train_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=3, max_samples=2000)

with open("DATA/PROSQA/prosqa_train.json") as f:
    raw_tr = json.load(f)

tr_exact = [c for c in train_d3 if len(raw_tr[int(c['id'].split('_')[0])]['steps']) == 3]
tr_more  = [c for c in train_d3 if len(raw_tr[int(c['id'].split('_')[0])]['steps']) > 3]

def eval_split(records, name):
    dl = DataLoader(ReasoningDataset(records, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    preds, labels = [], []
    with torch.no_grad():
        for b in dl:
            out, _ = model(b["facts"], b["fact_mask"])
            preds.extend(out.argmax(-1).tolist())
            labels.extend(b["label"].tolist())
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    print(f"[{name}] N={len(records)}, Acc = {acc:.4%}")

eval_split(train_d3, "Train D3 All")
eval_split(tr_exact, "Train D3 Exact 3")
eval_split(tr_more, "Train D3 More 3")
