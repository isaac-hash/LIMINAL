"""Test-time reasoning steps: evaluate trained everyday models with T = 8 (trained), 12, 16."""
import json, pickle, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import everyday_exp as X
torch.set_num_threads(4)
sets = pickle.loads((ROOT / "results/everyday/_eval_sets.pkl").read_bytes())
out = {}
for run in sorted((ROOT / "results/everyday").glob("*_s*")):
    if not (run / "result.json").exists():
        continue
    r = json.loads((run / "result.json").read_text())
    proc = r["args"]["processor"]
    m = X.Reasoner(proc, width=r["width"] if proc == "gine" else None)
    m.load_state_dict(torch.load(run / "best.pt"))
    for T in (8, 12, 16):
        m.steps = T
        for k in ("test", "test_long"):
            e = X.evaluate(m, sets[k])
            out[f"{run.name}|T{T}|{k}"] = {q: e[q] for q in ("acc", "kinship", "town", "older")}
            print(run.name, T, k, {q: round(e[q], 3) for q in ("acc", "kinship", "town", "older")}, flush=True)
(ROOT / "results/everyday/test_time_steps.json").write_text(json.dumps(out, indent=1))
