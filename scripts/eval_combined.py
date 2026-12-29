"""Gates for the combined model (SUMMARY BO): many-report features + long-chain training with the reach probe.
Compares it with the served decide (many-report), decide-1 and decide-2 on: the quality suite, long chains to 32
links, and the many-report synthetic test sets. -> results/deep_train/combined_eval.json"""
import json, pickle, sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import torch
import liminal_api.decide as D, liminal_api.quality as Q
import workspace_exp as WX

CK = ROOT / "results/deep_train/liminal_s0_reach_v2/best.pt"
BIG = dict(slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True)
E = {"decide-1": D.Engine(ROOT / "models/api/decide_liminal.pt"),
     "decide-2": D.Engine(ROOT / "models/api/decide2_liminal.pt", **BIG),
     "decide (many)": D.Engine(ROOT / "models/api/decide_many_liminal.pt", features="v2", fit_batch=True),
     "combined": D.Engine(CK, features="v2", **BIG)}
out = {}
part = sys.argv[1] if len(sys.argv) > 1 else "all"
if part in ("quality", "all"):
    out["quality"] = {}
    for n, e in E.items():
        right = tr = trw = 0
        for q in Q.questions()["decide"]:
            d = e.decide(D.DecideRequest(**q["request"]))["decisions"][0]; lo, hi = q["accept"]
            ok = lo - 1e-9 <= d["value"] <= hi + 1e-9; right += ok; tr += d["trust"] == "trust"; trw += d["trust"] == "trust" and not ok
        out["quality"][n] = {"right": right, "trusted": tr, "trusted_wrong": trw}
    print(json.dumps(out["quality"]), flush=True)
if part in ("chains", "all"):
    sys.argv = [sys.argv[0]]
    exec(open(ROOT / "scripts/chain_check_models.py").read().split("E = {")[0])   # chain() only
    out["chains"] = {}
    for H in (8, 12, 16, 24, 32, 40):
        row = {}
        for n in ("decide-2", "decide (many)", "combined"):
            far = cw = 0; allk = 0.0
            for s in range(10):
                req, vals = chain(H, 7000 * H + s)
                dec = {d["quantity"]: d for d in E[n].decide(req)["decisions"]}
                ok = [abs(dec[f"q{k}"]["value"] - vals[k]) < 1e-6 for k in range(H + 1)]
                far += ok[-1]; allk += sum(ok) / len(ok)
                cw += sum(1 for k in range(H + 1) if dec[f"q{k}"]["trust"] == "trust" and not ok[k])
            row[n] = {"far": f"{far}/10", "all": round(allk / 10, 3), "trusted_wrong": cw}
        out["chains"][H] = row; print(H, json.dumps(row), flush=True)
if part in ("many", "all"):
    sets = pickle.loads((ROOT / "results/many_train/_eval.pkl").read_bytes())
    out["many"] = {}
    for n, ck in (("decide (many)", ROOT / "models/api/decide_many_liminal.pt"), ("combined", CK)):
        m = WX.Workspace("liminal", steps=12); m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)); m.eval()
        out["many"][n] = {k: round(WX.evaluate(m, sets[k])["quantity_acc"], 4) for k in ("test", "test_big", "old_test")}
        print(n, out["many"][n], flush=True)
f = ROOT / "results/deep_train/combined_eval.json"
prev = json.loads(f.read_text()) if f.exists() else {}
prev.update(out); f.write_text(json.dumps(prev, indent=1))
