import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
import torch
from torch.utils.data import DataLoader
from src.models.model import ReasoningModel
from src.utils.config import load_config
from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter

cfg = load_config("results/iteration_4/config.yaml")
vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
model = ReasoningModel(cfg.model, vocab, external_config=cfg.external)
ckpt = torch.load("results/iteration_4/best.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

adapter = ProntoQAAdapter()

print("=" * 60)
print("INDEPENDENT POST-VICTORY BENCHMARK EVALUATION (DEPTHS 1, 2, 3)")
print("=" * 60)

for d in [1, 2, 3]:
    records = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=d, max_samples=500, seed=42)
    dl = DataLoader(ReasoningDataset(records, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    
    preds, labels = [], []
    with torch.no_grad():
        for b in dl:
            out, _ = model(b["facts"], b["fact_mask"])
            preds.extend(out.argmax(dim=-1).tolist())
            labels.extend(b["label"].tolist())
            
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    c0 = sum(1 for p in preds if p == 0)
    c1 = sum(1 for p in preds if p == 1)
    tn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 0)
    fp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
    tp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 1)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    
    print(f"Depth {d}:")
    print(f"  Total: {len(labels)}, Correct: {sum(p == l for p, l in zip(preds, labels))}")
    print(f"  Accuracy: {acc:.4%} ({acc:.6f})")
    print(f"  Balanced Accuracy: {bal_acc:.4%}")
    print(f"  Pred Distribution: class 0 = {c0}, class 1 = {c1}")
    print(f"  Confusion: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  TPR={tpr:.4%}, TNR={tnr:.4%}")

    if d == 3:
        with open("DATA/PROSQA/prosqa_test.json", "r", encoding="utf-8") as f:
            raw_test = json.load(f)
        exact_indices = [i for i, r in enumerate(records) if len(raw_test[int(r["id"].split("_")[0])]["steps"]) == 3]
        rem_indices = [i for i, r in enumerate(records) if len(raw_test[int(r["id"].split("_")[0])]["steps"]) > 3]
        
        acc_exact = sum(preds[i] == labels[i] for i in exact_indices) / len(exact_indices)
        acc_rem = sum(preds[i] == labels[i] for i in rem_indices) / len(rem_indices)
        print(f"  Subsets:")
        print(f"    Exact Depth 3 (n={len(exact_indices)}): {acc_exact:.4%} ({sum(preds[i] == labels[i] for i in exact_indices)}/{len(exact_indices)})")
        print(f"    Remaining Depth > 3 (n={len(rem_indices)}): {acc_rem:.4%} ({sum(preds[i] == labels[i] for i in rem_indices)}/{len(rem_indices)})")
print("=" * 60)
