"""Train LIMINAL and size-matched GINE on deeper chains (SUMMARY AG). Resumable in short slices.

    python scripts/train_deep.py --processor liminal --seed 0 --time-budget 150     # exit 3 = call again
    python scripts/train_deep.py --processor gine    --seed 0 --time-budget 150

Same recipe for both processors: each epoch is half the original shallow worlds (src.data.uncertain_arith, 4-8
quantities) and half cross-checked chains (deep_chain.world, 2-10 links, strong or mixed links), random reasoning
steps T in [6, 48] per batch, from scratch. Selection on a fixed validation set (shallow answer accuracy + chain
far-end accuracy at T = 8 x links). Output: results/deep_train/<processor>_s<seed>/{best.pt,state.pt,log}.
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import workspace_exp as W  # noqa: E402
from liminal_api import decide as D  # noqa: E402
from src.data.uncertain_arith import generate  # noqa: E402
import deep_chain as DC  # noqa: E402   (it raises slot limits for its own tests; training keeps the trained limits)
from src.data import many_reports as MR  # noqa: E402
FEATURES = "v2" if "--features" in sys.argv and sys.argv[sys.argv.index("--features") + 1] == "v2" else "v1"


def shallow_worlds(n, seed, q_range=(4, 8)):
    """v1: the original 1-3 report worlds; v2 (SUMMARY BO): many-report worlds with full-evidence features"""
    return MR.generate(n, seed, q_range) if FEATURES == "v2" else generate(n, seed, q_range)
W.N, W.G = 64, 12
D.N, D.G, D.MAX_FACTORS = 64, 12, 48

OUT = ROOT / "results" / "deep_train"
H_RANGE = (2, 10)


def chain_world(H, rng, strong):
    """A deep_chain world converted to the model's training format (graph from the production engine)."""
    DC.STRONG_CHAIN = strong
    req, vals, _ = DC.world(H, rng)
    eng = _builder()
    r = D.DecideRequest(**req)
    qs, order, groups, _ = eng._candidates(r)
    g = eng._graph(r, order, groups)
    truth = {f"q{k}": vals[k] for k in range(H + 1)}
    return {"Q": len(order), "graph": g, "slot": list(range(len(g["nodes"]))), "true": [truth[q] for q in order],
            "cands": [[c["value"] for c in groups[q]] for q in order], "H": H, "order": order,
            "anchor": order.index("q0")}


_B = None


def _builder():
    global _B
    if _B is None:
        _B = D.Engine.__new__(D.Engine)       # graph-building methods only; no model needed
        _B.features = FEATURES
    return _B


def forward_states(model, b):
    """Workspace.forward, also returning the node states after every step (for the reach probe)."""
    B = b["feat"].shape[0]; N = W.N
    V0 = model.inp(b["feat"]) * b["mask"].unsqueeze(-1)
    m = b["em"] > 0
    bb = torch.arange(B).unsqueeze(1).expand_as(b["em"])[m]
    s_, d_, t_ = b["ed"][..., 0][m], b["ed"][..., 1][m], b["ed"][..., 2][m]
    rd = model.rel.embedding_dim
    idx = (torch.cat([bb, bb]), torch.cat([d_, s_]), torch.cat([s_, d_]))
    Er = torch.zeros(B, N, N, rd).index_put(idx, torch.cat([model.rel(2 * t_), model.rel(2 * t_ + 1)]), accumulate=True)
    E0 = torch.zeros(B, N, N); E0[idx] = 1.0
    E = torch.cat([E0.unsqueeze(-1), Er], -1)
    V, states = V0, []
    for _ in range(model.steps):
        V = model.mp(V, E, b["mask"], V0); states.append(V)
    sc = model.score(torch.cat([V, V0], -1)).squeeze(-1)
    lg = torch.gather(sc, 1, b["grp"].view(B, -1)).view(B, W.G, W.C).masked_fill(b["gm"] == 0, -1e9)
    return lg, states, E0


def reach_targets(rs, b, E0, T):
    """r_t[b, n] = 1 if node n is within t hops of the anchor quantity's candidate nodes (undirected edges)."""
    B, N = b["mask"].shape
    r = torch.zeros(B, N); w = torch.zeros(B, N)
    for k, x in enumerate(rs):
        if x.get("anchor") is None:
            continue
        for n in x["graph"]["groups"][x["anchor"]]:
            r[k, x["slot"][n]] = 1.0
        w[k] = b["mask"][k]
    A = (E0 > 0).float(); out = []
    for _ in range(T):
        r = ((r + torch.einsum("bij,bj->bi", A, r)) > 0).float() * b["mask"]
        out.append(r)
    return torch.stack(out), w


def build(processor, steps=12):
    if processor == "liminal_ln":
        import liminal_variants as LV
        return LV.make(W, "liminal_ln", steps)
    if processor == "liminal":
        return W.Workspace("liminal", steps=steps)
    tgt = W.n_params(W.Workspace("liminal"))
    w = min(range(32, 257, 4), key=lambda w: abs(W.n_params(W.Workspace("gine", width=w)) - tgt))
    return W.Workspace("gine", steps=steps, width=w)


def valid_sets():
    f = OUT / ("_valid_v2.pkl" if FEATURES == "v2" else "_valid.pkl")
    if f.exists():
        return pickle.loads(f.read_bytes())
    rng = np.random.default_rng(777)
    v = {"shallow": shallow_worlds(400, "deepvalid", (4, 8)),
         "chain": [chain_world(int(H), rng, bool(s)) for H in range(4, 11, 2) for s in (0, 1) for _ in range(30)]}
    f.write_bytes(pickle.dumps(v)); return v


def chain_far_acc(model, rs):
    ok = []
    with torch.no_grad():
        for r in rs:
            model.steps = min(96, max(12, 8 * r["H"]))
            lg = model(W.collate([r]))[0]
            qi = r["order"].index(f"q{r['H']}"); n = len(r["cands"][qi])
            ok.append(r["cands"][qi][int(lg[qi, :n].argmax())] == r["true"][qi])
    return float(np.mean(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", choices=["liminal", "gine", "liminal_ln"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--per-epoch", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--t-range", default="6,48")
    ap.add_argument("--time-budget", type=float, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--features", choices=["v1", "v2"], default="v1", help="v2: many-report features and worlds (SUMMARY BO)")
    ap.add_argument("--reach-weight", type=float, default=0.0, help="Stage 4e-style per-step reach probe on chain worlds")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); t0 = time.time()
    run = OUT / (f"{a.processor}_s{a.seed}" + ("_reach" if a.reach_weight > 0 else "") + ("_v2" if a.features == "v2" else "")); run.mkdir(parents=True, exist_ok=True)
    if (run / "done").exists():
        print("[done]"); return 0
    vs = valid_sets()
    torch.manual_seed(a.seed); model = build(a.processor)
    if a.reach_weight > 0:
        model.reach_head = nn.Linear(model.d, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": []}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]
    lo, hi = (int(x) for x in a.t_range.split(","))

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")

    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        drng = np.random.default_rng([a.seed, ep])          # same data for both processors
        shallow = shallow_worlds(a.per_epoch // 2, f"deep|{a.seed}|{ep}", (4, 8))
        chains = [chain_world(int(drng.integers(H_RANGE[0], H_RANGE[1] + 1)), drng, bool(drng.integers(0, 2)))
                  for _ in range(a.per_epoch - len(shallow))]
        data = shallow + chains
        perm = np.random.default_rng([a.seed, ep, 1]).permutation(len(data)); data = [data[i] for i in perm]
        trng = np.random.default_rng([a.seed, ep, 2, st["batch"]])
        model.train()
        for bi in range(st["batch"], spe):
            b = W.collate(data[bi * a.bs:(bi + 1) * a.bs])
            model.steps = int(trng.integers(lo, hi + 1))
            batch = data[bi * a.bs:(bi + 1) * a.bs]
            if a.reach_weight > 0:
                lg, states, E0 = forward_states(model, b)
            else:
                lg = model(b)
            loss = (F.cross_entropy(lg.view(-1, W.C), b["y"].view(-1), reduction="none") * b["qm"].view(-1)).sum() / b["qm"].sum()
            if a.reach_weight > 0:
                tg, wt = reach_targets(batch, b, E0, model.steps)
                if wt.sum() > 0:
                    pl = model.reach_head(torch.stack(states)).squeeze(-1)          # [T, B, N]
                    bce = F.binary_cross_entropy_with_logits(pl, tg, reduction="none")
                    wv = wt.unsqueeze(0).expand_as(bce)
                    loss = loss + a.reach_weight * (bce * wv).sum() / wv.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 40:
                save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget:
                save(); print(f"[pause] ep {ep} batch {bi + 1}/{spe}", flush=True); return 3
        model.eval(); model.steps = 12
        sh = W.evaluate(model, vs["shallow"])["answer_exact"]; ch = chain_far_acc(model, vs["chain"])
        score = (sh + ch) / 2
        st["log"].append({"epoch": ep, "shallow_answer": sh, "chain_far": ch, "score": score})
        if score > st["best"]:
            st["best"] = score
            torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("reach_head")}, run / "best.pt")
        print(f"ep {ep} shallow {sh:.3f} chain-far {ch:.3f} score {score:.3f}", flush=True)
        st["epoch"] += 1; st["batch"] = 0; save(); last = time.time()
        (run / "log.json").write_text(json.dumps(st["log"], indent=1))
        if a.time_budget and time.time() - t0 > a.time_budget:
            return 3
    (run / "done").write_text("1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
