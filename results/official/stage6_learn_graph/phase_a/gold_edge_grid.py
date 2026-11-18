"""Stage 6A follow-up: S1 models on the harder T2 cells with gold / corrected / learned E.

Tests whether soft GIN-max's depth failures with learned edges come from the learned graph
(expected: gold E restores it, as in Stage 5) or from the processor. Valid/synthetic only.
Usage: python results/official/stage6_learn_graph/phase_a/gold_edge_grid.py
"""
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.stage4_ood_eval import GEN_SEED, N_PER_CELL
from scripts.stage6_eval import CELLS
from scripts.train_text import evaluate, load_text_model
from src.data import prosqa_text as pt
from src.data.prosqa_synth import generate_split
from src.data.prosqa_text_batch import encode_record
HERE = Path(__file__).parent
runs = ["T2_PGs_S1_20261115T093515Z", "T2_PL_S1_20261115T083019Z"]
data = {c: [encode_record(r) for r in pt.render_split(generate_split(*c, N_PER_CELL, seed=GEN_SEED), "T2", "synth")] for c in CELLS}
out = {}
for run in runs:
    model, meta = load_text_model(HERE / run / "best.pt")
    out[run] = {}
    for h, n in CELLS:
        for src in ("gold", "corrected", "learned"):
            t = time.time()
            r = evaluate(model, data[(h, n)], h, bs=32, edge_source=src, sup="S1")
            out[run][f"h{h}_n{n}_T{h}_{src}"] = r["accuracy"]
            print(run, h, n, src, round(r["accuracy"], 4), f"[{time.time()-t:.0f}s]", flush=True)
    (HERE / "gold_edge_grid.json").write_text(json.dumps(out, indent=1))
