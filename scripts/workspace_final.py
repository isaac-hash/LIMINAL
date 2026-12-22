"""Score the best workspace checkpoints (training stopped early at the valid plateau)."""
import json, pickle, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import workspace_exp as W
torch.set_num_threads(4)
sets = pickle.loads((ROOT / "results/workspace/_eval.pkl").read_bytes())
out = {k + "_refs": W.refs(sets[k]) for k in ("test", "test_big")}
for proc in ("liminal", "gine"):
    run = ROOT / f"results/workspace/{proc}_s0"
    st = torch.load(run / "state.pt", weights_only=False)["st"]
    if proc == "liminal":
        m = W.Workspace("liminal")
    else:
        tgt = W.n_params(W.Workspace("liminal"))
        w = min(range(32, 257, 4), key=lambda w: abs(W.n_params(W.Workspace("gine", width=w)) - tgt))
        m = W.Workspace("gine", width=w)
    m.load_state_dict(torch.load(run / "best.pt")); m.steps = 12
    out[proc] = {"params": W.n_params(m), "epochs_trained": len(st["log"]), "best_valid": st["best"],
                 **{k: W.evaluate(m, sets[k]) for k in ("test", "test_big")}}
    for T in (20,):
        m.steps = T; out[proc][f"test_big_T{T}"] = W.evaluate(m, sets["test_big"])
(ROOT / "results/workspace/final.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
