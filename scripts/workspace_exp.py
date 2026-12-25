"""Symbolic external workspace: LIMINAL picks believed values on the executor-built graph; exact executor
computes the answer. LIMINAL vs size-matched GINE; references: local vote, exact Bayes MAP.

    python scripts/workspace_exp.py --processor liminal --seed 0 --time-budget 140
Train worlds with 4-8 quantities (fresh every epoch); test 4-8 and 9-12. Exit 3 = call again.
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
from everyday_exp import GINE  # noqa: E402
from src.data.uncertain_arith import bayes_map, execute, generate, local_vote  # noqa: E402
from src.models.message_passing import MessagePassingLayer  # noqa: E402

N, G, C = 64, 12, 3  # slots, max quantities, max candidates per quantity
ETYPES = ["rival", "supports"]


def collate(rs, n=None, g=None):
    """n, g: slot and quantity limits (default: the module values N, G)."""
    B = len(rs); n = n or N; g = g or G
    E_ = max(len(r["graph"]["edges"]) for r in rs)
    feat = torch.zeros(B, n, 13); mask = torch.zeros(B, n)
    ed = torch.zeros(B, E_, 3, dtype=torch.long); em = torch.zeros(B, E_)
    grp = torch.zeros(B, g, C, dtype=torch.long); gm = torch.zeros(B, g, C); y = torch.zeros(B, g, dtype=torch.long); qm = torch.zeros(B, g)
    for b, r in enumerate(rs):
        sl = r["slot"]; g = r["graph"]
        for i, nd in enumerate(g["nodes"]):
            mask[b, sl[i]] = 1
            feat[b, sl[i], :11] = torch.tensor(nd["feat"], dtype=torch.float)
            feat[b, sl[i], 11 if nd["kind"] == "cand" else 12] = 1
        for j, (s, d, t) in enumerate(g["edges"]):
            ed[b, j] = torch.tensor([sl[s], sl[d], ETYPES.index(t)]); em[b, j] = 1
        for q, members in enumerate(g["groups"]):
            qm[b, q] = 1
            for k, i in enumerate(members):
                grp[b, q, k] = sl[i]; gm[b, q, k] = 1
                if g["nodes"][i]["v"] == r["true"][q]:
                    y[b, q] = k
    return dict(feat=feat, mask=mask, ed=ed, em=em, grp=grp, gm=gm, y=y, qm=qm)


class Workspace(nn.Module):
    def __init__(self, processor="liminal", d=64, rel_dim=16, steps=12, width=None):
        super().__init__()
        w = width or d
        self.steps, self.d = steps, w
        self.inp = nn.Sequential(nn.Linear(13, w), nn.ReLU(), nn.Linear(w, w))
        self.rel = nn.Embedding(2 * len(ETYPES), rel_dim)
        if processor == "liminal":
            self.mp = MessagePassingLayer(w, 1 + rel_dim, 64, edge_gating=True, aggregation="max")
            self.mp.sparse_messages = True
        else:
            self.mp = GINE(w, 1 + rel_dim)
        self.score = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, 1))

    def forward(self, b):
        B, n = b["feat"].shape[:2]; g = b["grp"].shape[1]     # sizes come from the batch
        V0 = self.inp(b["feat"]) * b["mask"].unsqueeze(-1)
        m = b["em"] > 0
        bb = torch.arange(B).unsqueeze(1).expand_as(b["em"])[m]
        s, d, t = b["ed"][..., 0][m], b["ed"][..., 1][m], b["ed"][..., 2][m]
        rd = self.rel.embedding_dim
        idx = (torch.cat([bb, bb]), torch.cat([d, s]), torch.cat([s, d]))
        Er = torch.zeros(B, n, n, rd).index_put(idx, torch.cat([self.rel(2 * t), self.rel(2 * t + 1)]), accumulate=True)
        E0 = torch.zeros(B, n, n); E0[idx] = 1.0
        E = torch.cat([E0.unsqueeze(-1), Er], -1)
        V = V0
        for _ in range(self.steps):
            V = self.mp(V, E, b["mask"], V0)
        sc = self.score(torch.cat([V, V0], -1)).squeeze(-1)            # [B, N]
        lg = torch.gather(sc, 1, b["grp"].view(B, -1)).view(B, g, C)
        return lg.masked_fill(b["gm"] == 0, -1e9)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def picks_from(lg, rs):
    out = []
    for b, r in enumerate(rs):
        idx = lg[b].argmax(-1).tolist()
        out.append([r["cands"][q][idx[q]] if idx[q] < len(r["cands"][q]) else r["cands"][q][0] for q in range(r["Q"])])
    return out


def evaluate(model, rs, bs=128):
    model.eval(); ok = []; qacc = []
    with torch.no_grad():
        for i in range(0, len(rs), bs):
            chunk = rs[i:i + bs]
            pk = picks_from(model(collate(chunk)), chunk)
            for r, p in zip(chunk, pk):
                ok.append(execute(r, p) == r["answer"]); qacc.append(np.mean([a == t for a, t in zip(p, r["true"])]))
    return {"answer_exact": float(np.mean(ok)), "quantity_acc": float(np.mean(qacc))}


def refs(rs):
    lv = np.mean([execute(r, local_vote(r)) == r["answer"] for r in rs])
    bm = [bayes_map(r) for r in rs]
    by = np.mean([execute(r, b) == r["answer"] for r, b in zip(rs, bm) if b is not None])
    return {"local_vote": float(lv), "exact_bayes": float(by), "bayes_n": int(sum(b is not None for b in bm))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=["liminal", "gine"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--per-epoch", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--random-t", default="6,14")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", default="results/workspace")
    ap.add_argument("--time-budget", type=float, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); t0 = time.time()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    run = out / f"{a.processor}_s{a.seed}"; run.mkdir(exist_ok=True)
    if (run / "result.json").exists():
        print("[done]"); return 0
    cache = out / "_eval.pkl"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
    else:
        sets = {"valid": generate(800, "valid", (4, 8)), "test": generate(2000, "test", (4, 8)),
                "test_big": generate(2000, "test_big", (9, 12))}
        cache.write_bytes(pickle.dumps(sets))
    torch.manual_seed(a.seed)
    if a.processor == "liminal":
        model = Workspace("liminal", steps=a.steps)
    else:
        tgt = n_params(Workspace("liminal"))
        w = min(range(32, 257, 4), key=lambda w: abs(n_params(Workspace("gine", width=w)) - tgt))
        model = Workspace("gine", steps=a.steps, width=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": []}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]
    lo, hi = (int(x) for x in a.random_t.split(",")); trng = np.random.default_rng(a.seed + 11)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")

    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        data = generate(a.per_epoch, f"train|{a.seed}|{ep}", (4, 8))
        model.train()
        for bi in range(st["batch"], spe):
            b = collate(data[bi * a.bs:(bi + 1) * a.bs])
            model.steps = int(trng.integers(lo, hi + 1))
            lg = model(b)
            loss = (F.cross_entropy(lg.view(-1, C), b["y"].view(-1), reduction="none") * b["qm"].view(-1)).sum() / b["qm"].sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 45:
                save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget:
                save(); print(f"[pause] ep {ep} batch {bi + 1}"); return 3
        model.steps = a.steps
        v = evaluate(model, sets["valid"])
        st["log"].append({"epoch": ep, **v})
        if v["answer_exact"] > st["best"]:
            st["best"] = v["answer_exact"]; torch.save(model.state_dict(), run / "best.pt")
        print(f"ep {ep} valid answer {v['answer_exact']:.3f} quantity {v['quantity_acc']:.3f}", flush=True)
        st["epoch"] += 1; st["batch"] = 0; save(); last = time.time()
        if a.time_budget and time.time() - t0 > a.time_budget:
            return 3
    model.load_state_dict(torch.load(run / "best.pt")); model.steps = a.steps
    res = {"args": vars(a), "params": n_params(model), "log": st["log"]}
    for k in ("test", "test_big"):
        res[k] = evaluate(model, sets[k]); res[k + "_refs"] = refs(sets[k])
    (run / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("test", "test_refs", "test_big", "test_big_refs")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
