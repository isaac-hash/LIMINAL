"""Train a LIMINAL decide model on many-report worlds (src/data/many_reports.py; SUMMARY BI).
Same architecture and recipe as the decide model (scripts/workspace_exp.py: 12 shared steps, max aggregation, random
T 6-14 in training, 25 epochs x 4000 fresh worlds), new candidate features (feat_v2). Selection on a many-report
validation set (quantity accuracy). Also reported: the ordinary 1-3 report worlds of the original decide model, turned
into v2 features (tier rate as the given reliability), to check nothing is lost there.
    python scripts/train_many.py --seed 0 --time-budget 150      (exit 3 = call again)"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import workspace_exp as WX
from src.data import many_reports as M
from src.data import uncertain_arith as UA


def old_to_v2(ws):
    """Original 1-3 report worlds with v2 features: each report's reliability = its tier rate."""
    out = []
    for w in ws:
        w2 = dict(w); w2["reports"] = [(q, v, UA.RATES[t], UA.RATES[t]) for q, v, t in w["reports"]]
        g = M.workspace_graph(w2)
        if len(g["nodes"]) <= 64:
            out.append({**w2, "graph": g, "slot": w["slot"][:len(g["nodes"])] if len(w["slot"]) >= len(g["nodes"]) else list(range(len(g["nodes"])))})
    return out


def refs(ws):
    wv = np.mean([np.mean([a == b for a, b in zip(M.weighted_vote(w), w["true"])]) for w in ws])
    bm = [M.bayes_map(w) for w in ws]
    by = np.mean([np.mean([a == b for a, b in zip(p, w["true"])]) for w, p in zip(ws, bm) if p is not None])
    return {"weighted_vote": round(float(wv), 4), "bayes_given_rel": round(float(by), 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--per-epoch", type=int, default=4000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--time-budget", type=float, default=0); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args(); torch.set_num_threads(a.threads); t0 = time.time()
    run = ROOT / "results" / "many_train" / f"s{a.seed}"; run.mkdir(parents=True, exist_ok=True)
    if (run / "result.json").exists(): print("[done]"); return 0
    cache = run.parent / "_eval.pkl"
    if cache.exists(): sets = pickle.loads(cache.read_bytes())
    else:
        sets = {"valid": M.generate(800, "valid"), "test": M.generate(2000, "test"), "test_big": M.generate(2000, "test_big", (9, 12)),
                "old_test": old_to_v2(UA.generate(2000, "test", (4, 8)))}
        cache.write_bytes(pickle.dumps(sets))
    torch.manual_seed(a.seed)
    model = WX.Workspace("liminal", steps=12)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); spe = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": []}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]
    trng = np.random.default_rng(a.seed + 11 + st["epoch"] * 1000 + st["batch"])
    save = lambda: torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")
    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]; data = M.generate(a.per_epoch, f"train|{a.seed}|{ep}"); model.train()
        for bi in range(st["batch"], spe):
            b = WX.collate(data[bi * a.bs:(bi + 1) * a.bs]); model.steps = int(trng.integers(6, 15))
            lg = model(b)
            loss = (F.cross_entropy(lg.view(-1, WX.C), b["y"].view(-1), reduction="none") * b["qm"].view(-1)).sum() / b["qm"].sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 40: save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget: save(); print(f"[pause] ep {ep} batch {bi + 1}/{spe}"); return 3
        model.steps = 12; v = WX.evaluate(model, sets["valid"]); st["log"].append({"epoch": ep, **v})
        if v["quantity_acc"] > st["best"]:
            st["best"] = v["quantity_acc"]; torch.save(model.state_dict(), run / "best.pt")
        print(f"ep {ep} valid quantity {v['quantity_acc']:.4f} answer {v['answer_exact']:.4f}", flush=True)
        st["epoch"] += 1; st["batch"] = 0; save(); last = time.time()
        if a.time_budget and time.time() - t0 > a.time_budget: return 3
    model.load_state_dict(torch.load(run / "best.pt")); model.steps = 12
    res = {"args": vars(a), "params": WX.n_params(model), "log": st["log"]}
    for k in ("test", "test_big", "old_test"):
        res[k] = WX.evaluate(model, sets[k]); res[k + "_refs"] = refs(sets[k])
    (run / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in res if k not in ("args", "log")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
