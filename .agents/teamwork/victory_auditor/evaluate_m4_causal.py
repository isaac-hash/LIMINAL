import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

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
records = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42)
dl = DataLoader(ReasoningDataset(records, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

# 1. Standard evaluation (T=4)
preds = []
labels = []
all_logits = []
with torch.no_grad():
    for b in dl:
        out, info = model(b["facts"], b["fact_mask"])
        all_logits.append(out)
        preds.extend(out.argmax(dim=-1).tolist())
        labels.extend(b["label"].tolist())

acc_standard = sum(p == l for p, l in zip(preds, labels)) / len(labels)
print(f"Standard Accuracy (T=4): {acc_standard:.4%} ({sum(p == l for p, l in zip(preds, labels))}/{len(labels)})")

# 2. Continuous logit statistics
all_logits_tensor = torch.cat(all_logits, dim=0)
diffs = all_logits_tensor[:, 1] - all_logits_tensor[:, 0]
distinct_diffs = len(set(round(d.item(), 4) for d in diffs))
print(f"Logits shape: {all_logits_tensor.shape}")
print(f"Logit 0 min: {all_logits_tensor[:, 0].min():.4f}, max: {all_logits_tensor[:, 0].max():.4f}, mean: {all_logits_tensor[:, 0].mean():.4f}, std: {all_logits_tensor[:, 0].std():.4f}")
print(f"Logit 1 min: {all_logits_tensor[:, 1].min():.4f}, max: {all_logits_tensor[:, 1].max():.4f}, mean: {all_logits_tensor[:, 1].mean():.4f}, std: {all_logits_tensor[:, 1].std():.4f}")
print(f"Distinct logit differences (rounded 4dp): {distinct_diffs} / {len(labels)}")

# 3. Message passing ablation: T=0 steps
model.reasoning_steps = 0
preds_t0 = []
with torch.no_grad():
    for b in dl:
        out, info = model(b["facts"], b["fact_mask"])
        preds_t0.extend(out.argmax(dim=-1).tolist())
acc_t0 = sum(p == l for p, l in zip(preds_t0, labels)) / len(labels)
print(f"Ablation Accuracy (T=0 message passing): {acc_t0:.4%}")
print(f"Causal accuracy drop without message passing: {(acc_standard - acc_t0):.4%}")
model.reasoning_steps = 4

# 4. Option Swap Symmetry Check
records_swapped = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42)
for r in records_swapped:
    r["ground_truth"] = 1 - r["ground_truth"]
    for f in r["input_facts"]:
        if f.get("key") == "query_opt0":
            f["key"] = "query_opt1"
        elif f.get("key") == "query_opt1":
            f["key"] = "query_opt0"

dl_swapped = DataLoader(ReasoningDataset(records_swapped, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
preds_swapped = []
with torch.no_grad():
    for b in dl_swapped:
        out, info = model(b["facts"], b["fact_mask"])
        preds_swapped.extend(out.argmax(dim=-1).tolist())

flip_count = sum(p_orig != p_swap for p_orig, p_swap in zip(preds, preds_swapped))
acc_swapped = sum(p == (1 - l) for p, l in zip(preds_swapped, labels)) / len(labels)
print(f"Option Swap Consistency (Flips): {flip_count}/{len(labels)} ({flip_count/len(labels):.2%})")
print(f"Swapped Query Accuracy: {acc_swapped:.4%}")
