import sys, json, torch
sys.path.insert(0, ".")
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from torch.utils.data import DataLoader
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config
from collections import Counter

adapter = ProntoQAAdapter()

# 1. Load splits
val_cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=3, max_samples=200)
val_json = [r for r in adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_valid.json", clean=True) if r["difficulty"]["num_hops"] == 3]

test_cur = [r for r in adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3) if int(r["id"].split("_")[0]) in [i for i, x in enumerate(json.load(open("DATA/PROSQA/prosqa_test.json"))) if len(x["steps"]) == 3]]
test_json = [r for r in adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json", clean=True) if r["difficulty"]["num_hops"] == 3]

print(f"Lengths: val_cur={len(val_cur)}, val_json={len(val_json)}, test_cur={len(test_cur)}, test_json={len(test_json)}")

# Check label distribution
print(f"val_cur labels: {Counter(r['ground_truth'] for r in val_cur)}")
print(f"val_json labels: {Counter(r['ground_truth'] for r in val_json)}")
print(f"test_cur labels: {Counter(r['ground_truth'] for r in test_cur)}")
print(f"test_json labels: {Counter(r['ground_truth'] for r in test_json)}")

# Load checkpoint from results/test_trial
ckpt = torch.load("results/test_trial/last.pt", weights_only=False)
vocab = ckpt["vocab"] if "vocab" in ckpt else torch.load("results/test_trial/vocab.pt", weights_only=False)
mcfg = ckpt["config"].model
ecfg = ckpt["config"].external
model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

def eval_records(records, name):
    dl = DataLoader(ReasoningDataset(records, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    preds, labels = [], []
    with torch.no_grad():
        for b in dl:
            out, _ = model(b["facts"], b["fact_mask"])
            preds.extend(out.argmax(dim=-1).tolist())
            labels.extend(b["label"].tolist())
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    cm = Counter(zip(labels, preds))
    print(f"[{name}] Acc: {acc:.4%} ({sum(p == l for p, l in zip(preds, labels))}/{len(labels)}) | Preds: {Counter(preds)} | CM: {dict(cm)}")
    return acc

eval_records(val_cur, "val_cur")
eval_records(val_json, "val_json")
eval_records(test_cur, "test_cur")
eval_records(test_json, "test_json")
