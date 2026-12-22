"""Stage C1: can LIMINAL compute exact values over a given computation graph?

    python scripts/arith_exp.py --processor liminal --seed 0 --time-budget 140
Graphs: 3-6 input quantities (1-99), a main chain of `hops` operations ending at the target, plus 2-8
distractor operations. Ops: add(a,b), sub(a,b), mul_k(a), div_k(a) (exact), add_k(a); values stay in
[0, 9999]. Edges carry the op type, operand side and the constant k. The model predicts log1p(target);
a prediction is exact if it rounds to the true integer. Train 1-6 hops (fresh graphs every epoch),
test 1-12 hops. Exit 3 = call again.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from everyday_exp import GINE  # noqa: E402
from src.models.message_passing import MessagePassingLayer  # noqa: E402

N = 32
OPS = ["add_l", "add_r", "sub_l", "sub_r", "mul_k", "div_k", "add_k"]


def apply(op, a, b=None, k=None):
    return {"add": lambda: a + b, "sub": lambda: a - b, "mul_k": lambda: a * k, "div_k": lambda: a // k,
            "add_k": lambda: a + k}[op]()


def make_example(rng, hops):
    nodes, edges = [], []  # nodes: dict(value, is_input); edges: (src, dst, type, k)
    for _ in range(rng.randint(3, 6)):
        nodes.append({"v": rng.randint(1, 99), "inp": True})

    def new_op(src_pool, force_src=None):
        for _ in range(50):
            a = force_src if force_src is not None else rng.choice(src_pool)
            va = nodes[a]["v"]
            op = rng.choice(["add", "sub", "mul_k", "div_k", "add_k"])
            if op in ("add", "sub"):
                b = rng.choice([x for x in src_pool if x != a] or [a])
                if b == a:
                    continue
                vb = nodes[b]["v"]
                if op == "sub" and va < vb:
                    a, b, va, vb = b, a, vb, va
                    if force_src is not None:
                        a, b, va, vb = b, a, vb, va
                        if va < vb:
                            continue
                v = apply(op, va, vb)
                if not 0 <= v <= 9999:
                    continue
                nodes.append({"v": v, "inp": False}); n = len(nodes) - 1
                edges.append((a, n, op + "_l", 0)); edges.append((b, n, op + "_r", 0))
                return n
            k = rng.randint(2, 4) if op in ("mul_k", "div_k") else rng.randint(1, 20)
            if op == "div_k" and va % k:
                continue
            v = apply(op, va, k=k)
            if not 0 <= v <= 9999:
                continue
            nodes.append({"v": v, "inp": False}); n = len(nodes) - 1
            edges.append((a, n, op, k))
            return n
        return None

    cur = rng.randrange(len(nodes))
    for _ in range(hops):
        pool = list(range(len(nodes)))
        nxt = new_op(pool, force_src=cur)
        if nxt is None:
            return None
        cur = nxt
    target = cur
    for _ in range(rng.randint(2, 8)):
        if len(nodes) >= N:
            break
        new_op([x for x in range(len(nodes)) if x != target])
    # hops = longest dependency path into the target (what must be computed in sequence)
    depth = {i: 0 for i in range(len(nodes))}
    for s, d, _, _ in sorted(edges, key=lambda e: e[1]):
        depth[d] = max(depth[d], depth[s] + 1)
    perm = list(range(N)); rng.shuffle(perm)
    return {"nodes": nodes, "edges": edges, "target": target, "y": nodes[target]["v"], "hops": depth[target],
            "slot": perm[:len(nodes)]}


def generate(n, seed, hop_range):
    rng = random.Random(f"arith|{seed}|{hop_range}")
    out = []
    while len(out) < n:
        ex = make_example(rng, rng.randint(*hop_range))
        if ex is not None and hop_range[0] <= ex["hops"] <= hop_range[1]:
            out.append(ex)
    return out


def enc_val(v):
    return [v / 100.0, math.log1p(v) / 5.0] + [((v // 10 ** p) % 10) / 9.0 for p in range(4)]


def collate(rs):
    B = len(rs)
    E_ = max(len(r["edges"]) for r in rs)
    feat = torch.zeros(B, N, 8); mask = torch.zeros(B, N)
    ed = torch.zeros(B, E_, 4, dtype=torch.long); em = torch.zeros(B, E_); ek = torch.zeros(B, E_)
    tgt = torch.zeros(B, dtype=torch.long); y = torch.zeros(B)
    for b, r in enumerate(rs):
        sl = r["slot"]
        for i, nd in enumerate(r["nodes"]):
            mask[b, sl[i]] = 1
            if nd["inp"]:
                feat[b, sl[i], :6] = torch.tensor(enc_val(nd["v"])); feat[b, sl[i], 6] = 1
        feat[b, sl[r["target"]], 7] = 1
        for j, (s, d, t, k) in enumerate(r["edges"]):
            ed[b, j, 0], ed[b, j, 1], ed[b, j, 2] = sl[s], sl[d], OPS.index(t)
            ek[b, j] = k / 10.0; em[b, j] = 1
        tgt[b] = sl[r["target"]]; y[b] = math.log1p(r["y"])
    return dict(feat=feat, mask=mask, ed=ed, ek=ek, em=em, tgt=tgt, y=y, yint=torch.tensor([r["y"] for r in rs]))


class ArithReasoner(nn.Module):
    def __init__(self, processor="liminal", d=64, rel_dim=16, steps=12, width=None):
        super().__init__()
        w = width or d
        self.steps, self.d = steps, w
        self.inp = nn.Sequential(nn.Linear(8, w), nn.ReLU(), nn.Linear(w, w))
        self.rel = nn.Embedding(2 * len(OPS), rel_dim - 1)
        ed = 1 + rel_dim
        if processor == "liminal":
            self.mp = MessagePassingLayer(w, ed, 64, edge_gating=True, aggregation="max")
            self.mp.sparse_messages = True
        else:
            self.mp = GINE(w, ed)
        self.head = nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))

    def forward(self, b):
        B = b["feat"].shape[0]
        V0 = self.inp(b["feat"]) * b["mask"].unsqueeze(-1)
        m = b["em"] > 0
        bb = torch.arange(B).unsqueeze(1).expand_as(b["em"])[m]
        s, d, t, k = b["ed"][..., 0][m], b["ed"][..., 1][m], b["ed"][..., 2][m], b["ek"][m]
        rd = self.rel.embedding_dim
        E = torch.zeros(B, N, N, 1 + rd + 1)
        E[bb, d, s, 0] = 1.0; E[bb, s, d, 0] = 1.0
        idx = (torch.cat([bb, bb]), torch.cat([d, s]), torch.cat([s, d]))
        vals = torch.cat([torch.cat([self.rel(2 * t), k.unsqueeze(-1)], -1),
                          torch.cat([self.rel(2 * t + 1), k.unsqueeze(-1)], -1)])
        E = E + torch.cat([torch.zeros(B, N, N, 1), torch.zeros(B, N, N, rd + 1).index_put(idx, vals, accumulate=True)], -1)
        V = V0
        for _ in range(self.steps):
            V = self.mp(V, E, b["mask"], V0)
        return self.head(V[torch.arange(B), b["tgt"]]).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def evaluate(model, rs, bs=256):
    model.eval()
    pr, yi = [], []
    with torch.no_grad():
        for i in range(0, len(rs), bs):
            b = collate(rs[i:i + bs])
            pr.append(torch.expm1(model(b)).clamp(min=0).numpy()); yi.append(b["yint"].numpy())
    p, y = np.concatenate(pr), np.concatenate(yi)
    exact = np.round(p) == y
    rel = np.abs(p - y) / np.maximum(y, 1)
    out = {"exact": float(exact.mean()), "within_1pct": float((rel <= 0.01).mean()), "within_5pct": float((rel <= 0.05).mean())}
    hops = np.array([r["hops"] for r in rs])
    out["by_hops"] = {int(h): [float(exact[hops == h].mean()), float((rel[hops == h] <= 0.05).mean()), int((hops == h).sum())]
                      for h in sorted(set(hops))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=["liminal", "gine"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per-epoch", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--random-t", default="8,16")
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--out", default="results/arith_c1")
    ap.add_argument("--time-budget", type=float, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    run = out / f"{a.processor}_s{a.seed}"; run.mkdir(exist_ok=True)
    if (run / "result.json").exists():
        print("[done]"); return 0
    cache = out / "_eval.pkl"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
    else:
        sets = {"valid": generate(1000, "valid", (1, 6)), "test": generate(2000, "test", (1, 6)),
                "test_long": generate(2400, "test_long", (7, 12))}
        cache.write_bytes(pickle.dumps(sets))
    torch.manual_seed(a.seed)
    if a.processor == "liminal":
        model = ArithReasoner("liminal", steps=a.steps)
    else:
        target = n_params(ArithReasoner("liminal"))
        w = min(range(32, 257, 4), key=lambda w: abs(n_params(ArithReasoner("gine", width=w)) - target))
        model = ArithReasoner("gine", steps=a.steps, width=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": []}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]
    lo, hi = (int(x) for x in a.random_t.split(","))
    trng = np.random.default_rng(a.seed + 7)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")

    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        data = generate(a.per_epoch, f"train|{a.seed}|{ep}", (1, 6))
        model.train()
        for bi in range(st["batch"], spe):
            b = collate(data[bi * a.bs:(bi + 1) * a.bs])
            model.steps = int(trng.integers(lo, hi + 1))
            loss = F.smooth_l1_loss(model(b), b["y"], beta=0.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 45:
                save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget:
                save(); print(f"[pause] ep {ep} batch {bi + 1}"); return 3
        model.steps = a.steps
        v = evaluate(model, sets["valid"])
        st["log"].append({"epoch": ep, **{k: v[k] for k in ("exact", "within_1pct", "within_5pct")}})
        if v["within_1pct"] > st["best"]:
            st["best"] = v["within_1pct"]; torch.save(model.state_dict(), run / "best.pt")
        print(f"ep {ep} valid exact {v['exact']:.3f} 1% {v['within_1pct']:.3f} 5% {v['within_5pct']:.3f}", flush=True)
        st["epoch"] += 1; st["batch"] = 0; save(); last = time.time()
        if a.time_budget and time.time() - t0 > a.time_budget:
            return 3
    model.load_state_dict(torch.load(run / "best.pt")); model.steps = a.steps
    res = {"args": vars(a), "params": n_params(model), "width": model.d, "log": st["log"],
           "test": evaluate(model, sets["test"]), "test_long": evaluate(model, sets["test_long"])}
    (run / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {x: res[k][x] for x in ("exact", "within_1pct", "within_5pct")} for k in ("test", "test_long")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
