"""Everyday reasoning with typed relations and free answers: LIMINAL's processor vs a tied GINE baseline.

    python scripts/everyday_exp.py --processor liminal --seed 0 --out results/everyday --time-budget 140
Exit code 3 = time budget used, call again (resumable). Fresh training worlds every epoch.
Answer space = pointer over the 32 slots + CLASSES (kinship labels, yes, no); one cross-entropy.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.everyday_world import CLASSES, GENDERS, KINDS, QTYPES, RELS, generate  # noqa: E402
from src.models.message_passing import MessagePassingLayer as MessagePassing  # noqa: E402

N = 32
K = len(CLASSES)


def collate(rs):
    B = len(rs)
    F_ = max(len(r["facts"]) for r in rs)
    kind = torch.zeros(B, N, dtype=torch.long)
    gen = torch.zeros(B, N, dtype=torch.long)
    role = torch.zeros(B, N, dtype=torch.long)
    mask = torch.zeros(B, N)
    fct = torch.zeros(B, F_, 3, dtype=torch.long)
    fm = torch.zeros(B, F_)
    qt = torch.zeros(B, dtype=torch.long)
    subj = torch.zeros(B, dtype=torch.long)
    obj = torch.full((B,), -1, dtype=torch.long)
    y = torch.zeros(B, dtype=torch.long)
    aux = torch.full((B, N), -100, dtype=torch.long)
    for b, r in enumerate(rs):
        for e, c in r.get("aux_kin", {}).items():
            aux[b, r["slot"][e]] = c
        sl = r["slot"]
        for e, (k, g) in enumerate(zip(r["kinds"], r["gender"])):
            kind[b, sl[e]] = KINDS.index(k) + 1
            gen[b, sl[e]] = GENDERS.index(g)
            mask[b, sl[e]] = 1
        for f, (s, rel, d) in enumerate(r["facts"]):
            fct[b, f] = torch.tensor([sl[s], RELS.index(rel), sl[d]])
            fm[b, f] = 1
        qt[b] = QTYPES.index(r["qtype"])
        subj[b] = sl[r["subj"]]
        role[b, sl[r["subj"]]] = 1
        if r["obj"] is not None:
            obj[b] = sl[r["obj"]]
            role[b, sl[r["obj"]]] = 2
        t, v = r["answer"]
        y[b] = sl[v] if t == "entity" else N + v
    return dict(kind=kind, gen=gen, role=role, mask=mask, facts=fct, fmask=fm, qt=qt, subj=subj, obj=obj, y=y, aux=aux)


class GINE(nn.Module):
    """Tied GINE step with max aggregation, residual + LayerNorm (edge features enter each message)."""

    def __init__(self, d, edge_dim):
        super().__init__()
        self.we = nn.Linear(edge_dim, d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.eps = nn.Parameter(torch.zeros(1))
        self.ln = nn.LayerNorm(d)

    def forward(self, V, E, A, V0=None):
        B, n, d = V.shape
        nb = (E[..., 0] > 0) & (A.unsqueeze(1) > 0)
        bi, ii, jj = nb.nonzero(as_tuple=True)
        msg = F.relu(V[bi, jj] + self.we(E[bi, ii, jj]))
        row = (bi * n + ii).unsqueeze(-1).expand(-1, d)
        agg = V.new_full((B * n, d), float("-inf")).scatter_reduce(0, row, msg, "amax", include_self=True)
        agg = torch.where(nb.any(2).reshape(B * n, 1), agg, torch.zeros_like(agg)).reshape(B, n, d)
        return self.ln(V + self.mlp((1 + self.eps) * V + agg))


class Reasoner(nn.Module):
    def __init__(self, processor="liminal", d=64, rel_dim=16, steps=8, width=None):
        super().__init__()
        w = width or d
        self.d, self.steps, self.processor = w, steps, processor
        self.kind = nn.Embedding(len(KINDS) + 1, w)
        self.gen = nn.Embedding(len(GENDERS), w)
        self.role = nn.Embedding(3, w)
        self.qemb = nn.Embedding(len(QTYPES), w)
        self.rel = nn.Embedding(2 * len(RELS), rel_dim)
        ed = 1 + rel_dim
        if processor == "liminal":
            self.mp = MessagePassing(w, ed, 64, edge_gating=True, aggregation="max")
            self.mp.sparse_messages = True
        else:
            self.mp = GINE(w, ed)
        self.ptr = nn.Sequential(nn.Linear(3 * w, w), nn.ReLU(), nn.Linear(w, 1))
        self.cls = nn.Sequential(nn.Linear(3 * w, w), nn.ReLU(), nn.Linear(w, K))
        self.edge_mode = "typed"

    def edges(self, b):
        fct, fm = b["facts"], b["fmask"]
        B, F_ = fm.shape
        bb = torch.arange(B).unsqueeze(1).expand(B, F_)[fm > 0]
        s, r, d = fct[..., 0][fm > 0], fct[..., 1][fm > 0], fct[..., 2][fm > 0]
        E0 = torch.zeros(B, N, N)
        E0[bb, d, s] = 1.0  # receiver d hears sender s
        E0[bb, s, d] = 1.0
        rel_dim = self.rel.embedding_dim
        if self.edge_mode == "none":
            E0 = torch.zeros_like(E0)
        if self.edge_mode != "typed":
            return torch.cat([E0.unsqueeze(-1), torch.zeros(B, N, N, rel_dim)], -1)
        idx = torch.cat([bb, bb]), torch.cat([d, s]), torch.cat([s, d])
        vals = torch.cat([self.rel(2 * r), self.rel(2 * r + 1)])
        Er = torch.zeros(B, N, N, rel_dim).index_put(idx, vals, accumulate=True)
        return torch.cat([E0.unsqueeze(-1), Er], -1)

    def forward(self, b):
        B = b["kind"].shape[0]
        q = self.qemb(b["qt"])
        V0 = (self.kind(b["kind"]) + self.gen(b["gen"]) + self.role(b["role"]) + q.unsqueeze(1)) * b["mask"].unsqueeze(-1)
        E = self.edges(b)
        V = V0
        for _ in range(self.steps):
            V = self.mp(V, E, b["mask"], V0)
        ar = torch.arange(B)
        vs = V[ar, b["subj"]]
        vo = torch.where((b["obj"] >= 0).unsqueeze(-1), V[ar, b["obj"].clamp(min=0)], torch.zeros_like(vs))
        pl = self.ptr(torch.cat([V, vs.unsqueeze(1).expand_as(V), q.unsqueeze(1).expand_as(V)], -1)).squeeze(-1)
        pl = pl.masked_fill(b["mask"] == 0, -1e9)
        cl = self.cls(torch.cat([vs, vo, q], -1))
        self.aux_logits = self.cls(torch.cat([vs.unsqueeze(1).expand_as(V), V, q.unsqueeze(1).expand_as(V)], -1))
        return torch.cat([pl, cl], -1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def matched_width(target):
    best = None
    for w in range(32, 257, 4):
        n = n_params(Reasoner("gine", width=w))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
    return best


def evaluate(model, rs, bs=128):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(rs), bs):
            b = collate(rs[i:i + bs])
            preds.append((model(b).argmax(-1) == b["y"]).numpy())
    ok = np.concatenate(preds)
    out = {"acc": float(ok.mean())}
    for qt in QTYPES:
        m = np.array([r["qtype"] == qt for r in rs])
        if m.any():
            out[qt] = float(ok[m].mean())
    hops = {}
    for r, o in zip(rs, ok):
        hops.setdefault(f"{r['qtype']}@{r['hops']}", []).append(o)
    out["by_hops"] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(hops.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=["liminal", "gine"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--per-epoch", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default="results/everyday")
    ap.add_argument("--tag", default="")
    ap.add_argument("--time-budget", type=float, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--aux", type=float, default=0.0, help="weight of per-person kinship-to-subject loss")
    ap.add_argument("--balance", action="store_true", help="kinship questions uniform over labels")
    ap.add_argument("--init", default="", help="run dir whose best.pt initialises the model (fine-tuning)")
    ap.add_argument("--random-t", default="", help="lo,hi: sample reasoning steps per batch during training")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    run = out / f"{a.processor}_s{a.seed}{a.tag}"
    run.mkdir(exist_ok=True)
    if (run / "result.json").exists():
        print("[done]", run)
        return 0
    cache = out / "_eval_sets.pkl"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
    else:
        sets = {"valid": generate(900, "valid", (1, 4)), "test": generate(1500, "test", (1, 4)),
                "test_long": generate(1500, "test_long", (5, 8))}
        cache.write_bytes(pickle.dumps(sets))
    torch.manual_seed(a.seed)
    if a.processor == "liminal":
        model = Reasoner("liminal", steps=a.steps)
    else:
        w, _ = matched_width(n_params(Reasoner("liminal", steps=a.steps)))
        model = Reasoner("gine", steps=a.steps, width=w)
    if a.init:
        model.load_state_dict(torch.load(ROOT / a.init / "best.pt"))
    t_lo, t_hi = (int(x) for x in a.random_t.split(",")) if a.random_t else (a.steps, a.steps)
    trng = np.random.default_rng(a.seed + 1000)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_ep = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_ep, pct_start=0.05)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": []}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")

    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        data = generate(a.per_epoch, f"train|{a.seed}|{ep}", (1, 4), balance_labels=a.balance)
        model.train()
        for bi in range(st["batch"], steps_per_ep):
            b = collate(data[bi * a.bs:(bi + 1) * a.bs])
            model.steps = int(trng.integers(t_lo, t_hi + 1)) if a.random_t else a.steps
            loss = F.cross_entropy(model(b), b["y"])
            if a.aux and (b["aux"] >= 0).any():
                loss = loss + a.aux * F.cross_entropy(model.aux_logits.reshape(-1, K), b["aux"].reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 45:
                save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget:
                save(); print(f"[pause] ep {ep} batch {bi + 1}"); return 3
        model.steps = a.steps
        v = evaluate(model, sets["valid"])
        st["log"].append({"epoch": ep, "valid": v["acc"], **{q: v[q] for q in QTYPES}})
        if v["acc"] > st["best"]:
            st["best"] = v["acc"]
            torch.save(model.state_dict(), run / "best.pt")
        print(f"ep {ep} valid {v['acc']:.3f} " + " ".join(f"{q} {v[q]:.3f}" for q in QTYPES), flush=True)
        st["epoch"] += 1; st["batch"] = 0
        save(); last = time.time()
        if a.time_budget and time.time() - t0 > a.time_budget:
            return 3
    model.load_state_dict(torch.load(run / "best.pt"))
    model.steps = a.steps
    res = {"args": vars(a), "params": n_params(model), "width": model.d, "best_valid": st["best"], "log": st["log"]}
    for k in ("test", "test_long"):
        res[k] = evaluate(model, sets[k])
        for mode in ("untyped", "none"):
            model.edge_mode = mode
            res[f"{k}_{mode}_edges"] = evaluate(model, sets[k])["acc"]
            model.edge_mode = "typed"
    (run / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["acc"] if isinstance(v, dict) and "acc" in v else v) for k, v in res.items() if k.startswith("test")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
