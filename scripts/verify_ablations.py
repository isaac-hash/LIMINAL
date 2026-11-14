"""Ablation controls for an official-track checkpoint (valid split only).

Usage: python scripts/verify_ablations.py stage3_full_runs/<run_dir>
"""
import copy
import random
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_official import load_model_from_checkpoint, reverse_relation_facts  # noqa: E402
from src.data.prosqa_official import load_prosqa_official  # noqa: E402
from src.evaluation.official_eval import evaluate_official  # noqa: E402

t0 = time.time()
run = REPO / "results/official" / (sys.argv[1] if len(sys.argv) > 1 else "stage2_training/smoke2k_rev_20261113T154338Z")
vocab = torch.load(run / "vocab.pt", weights_only=False)
model = load_model_from_checkpoint(run / "best.pt", vocab)
recs = reverse_relation_facts(
    load_prosqa_official(REPO / "DATA/PROSQA/prosqa_valid.json", num_slots=32, seed=0, bidirectional=False)
)
print(f"loaded in {time.time()-t0:.1f}s", flush=True)


def acc(r):
    return round(evaluate_official(model, r, vocab, split_name="valid")["accuracy"], 3)


print("normal", acc(recs), flush=True)

r1 = copy.deepcopy(recs)
for x in r1:
    x["input_facts"] = [f for f in x["input_facts"] if f["type"] != "relation"]
print("no relation facts (expect ~0.5)", acc(r1), flush=True)

rng = random.Random(0)
r2 = copy.deepcopy(recs)
for x in r2:
    ents = sorted({f["entity"] for f in x["input_facts"]})
    for f in x["input_facts"]:
        if f["type"] == "relation":
            f["key"] = rng.choice(ents)
print("edges randomly rewired (expect ~0.5)", acc(r2), flush=True)

r3 = copy.deepcopy(recs)
for x in r3:
    q = [f for f in x["input_facts"] if f["key"] in ("query_opt0", "query_opt1")]
    q[0]["op"], q[1]["op"] = q[1]["op"], q[0]["op"]
print("options swapped (expect ~1 - normal)", acc(r3), flush=True)
print(f"total {time.time()-t0:.1f}s", flush=True)
