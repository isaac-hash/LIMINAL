import sys
sys.path.insert(0, ".")
import torch
from pathlib import Path
from src.utils.config import load_config
from src.models.model import ReasoningModel
from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from torch.utils.data import DataLoader
from src.data.prontoqa_adapter import ProntoQAAdapter

out_dir = Path("results/iteration_4")
vocab = torch.load(out_dir / "vocab.pt", weights_only=False)
cfg = load_config(out_dir / "config.yaml")
model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=cfg.external)
ckpt = torch.load(out_dir / "best.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

adapter = ProntoQAAdapter()
test_recs = adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json", clean=True)
test_d3 = [r for r in test_recs if r["difficulty"]["num_hops"] == 3]

dl = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=1, shuffle=False, collate_fn=collate_reasoning_batch)

for idx, b in enumerate(dl):
    out, info = model(b["facts"], b["fact_mask"])
    pred = out.argmax(dim=-1).item()
    gt = b["label"].item()
    if pred != gt and idx < 10:
        print(f"=== Mispredicted Example {idx} ===")
        print(f"GT: {gt}, Pred: {pred}, Logits: {out.tolist()}")
        print(f"Trace: {test_d3[idx]['proof_trace'][-1]}")
        q_facts = [f for f in test_d3[idx]["input_facts"] if "query" in f.get("key", "")]
        print(f"Query facts: {q_facts}")
        root, o0, o1 = model._query_slots(b["facts"], b["fact_mask"])
        print(f"Slots: root={root.item()}, opt0={o0.item()}, opt1={o1.item()}")
