"""Test-time reasoning steps: evaluate trained everyday models with T = 8 (trained), 12, 16."""
import json, pickle, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import everyday_exp as X
torch.set_num_threads(4)
sets = pickle.loads((ROOT / "results/everyday/_eval_sets.pkl").read_bytes())
out = {}
PAT = sys.argv[1] if len(sys.argv) > 1 else "*_s*"
TS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [8, 12, 16]
OUTF = ROOT / "results/everyday" / (sys.argv[3] if len(sys.argv) > 3 else "test_time_steps.json")
for run in sorted((ROOT / "results/everyday").glob(PAT)):
    if not (run / "result.json").exists():
        continue
    r = json.loads((run / "result.json").read_text())
    proc = r["args"]["processor"]
    m = X.Reasoner(proc, width=r["width"] if proc == "gine" else None)
    m.load_state_dict(torch.load(run / "best.pt"))
    for T in TS:
        m.steps = T
        for k in ("test", "test_long"):
            e = X.evaluate(m, sets[k])
            out[f"{run.name}|T{T}|{k}"] = {q: e[q] for q in ("acc", "kinship", "town", "older")}
            print(run.name, T, k, {q: round(e[q], 3) for q in ("acc", "kinship", "town", "older")}, flush=True)
OUTF.write_text(json.dumps(out, indent=1))
