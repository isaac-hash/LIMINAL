"""RAMDocs: LLM extracts per document -> executor builds evidence graph -> LIMINAL marks each candidate answer true/false.

    python scripts/ramdocs_exp.py cv --processor liminal      (5-fold CV on the dev half: picks epochs + threshold)
    python scripts/ramdocs_exp.py final --processor liminal   (train on all dev, 3 seeds, score test ONCE)
Processors: liminal | gine (width-matched) | mlp (no message passing: ablation). Exit 3 = call again.
Training pools the DeepSeek and Llama-8B extraction graphs of the dev questions; test is scored per extractor.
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
import ramdocs_llm as M  # noqa: E402
from everyday_exp import GINE  # noqa: E402
from src.data.ramdocs_graph import build, parse_json  # noqa: E402
from src.models.message_passing import MessagePassingLayer  # noqa: E402

OUT = ROOT / "results" / "ramdocs"
N = 32
ETYPES = ["says", "near_copy", "rival_entity"]
EXTRACTORS = ("deepseek", "llama8b")
THRS = [0.3, 0.4, 0.5, 0.6, 0.7]


def graphs():
    cp = OUT / "_graphs.pkl"
    if cp.exists():
        return pickle.loads(cp.read_bytes())
    R = M.load(); res = M.load_responses(); G = []
    for r in R:
        for mk in EXTRACTORS:
            ext = [parse_json(res[f"{mk}_doc|{r['id']}|{k}"]["text"]) for k in range(len(r["documents"]))]
            g = build(r, ext)
            if len(g["nodes"]) > N:
                g["nodes"] = g["nodes"][:N]  # never hit in practice; guard
            G.append({"r": r, "mk": mk, **g})
    cp.write_bytes(pickle.dumps(G))
    return G


def collate(gs, rng=None):
    B = len(gs); E_ = max(1, max(len(g["edges"]) for g in gs))
    feat = torch.zeros(B, N, 10); mask = torch.zeros(B, N)
    ed = torch.zeros(B, E_, 3, dtype=torch.long); es = torch.zeros(B, E_); em = torch.zeros(B, E_)
    cm = torch.zeros(B, N); y = torch.zeros(B, N)
    for b, g in enumerate(gs):
        perm = list(range(N)) if rng is None else list(rng.permutation(N))
        sl = perm[:len(g["nodes"])]
        for i, nd in enumerate(g["nodes"]):
            mask[b, sl[i]] = 1
            feat[b, sl[i], :8] = torch.tensor(nd["feat"], dtype=torch.float)
            feat[b, sl[i], 8 if nd["kind"] == "doc" else 9] = 1
        for ci in range(len(g["cands"])):
            cm[b, sl[g["n_docs"] + ci]] = 1; y[b, sl[g["n_docs"] + ci]] = g["labels"][ci]
        for j, (s, d, t, w) in enumerate(g["edges"]):
            ed[b, j] = torch.tensor([sl[s], sl[d], ETYPES.index(t)]); es[b, j] = w; em[b, j] = 1
        g["_slots"] = sl
    return dict(feat=feat, mask=mask, ed=ed, es=es, em=em, cm=cm, y=y)


class Net(nn.Module):
    def __init__(self, processor="liminal", d=48, rel_dim=8, steps=6, width=None):
        super().__init__()
        w = width or d
        self.processor, self.steps = processor, steps
        self.inp = nn.Sequential(nn.Linear(10, w), nn.ReLU(), nn.Linear(w, w))
        self.rel = nn.Embedding(2 * len(ETYPES), rel_dim)
        if processor == "liminal":
            self.mp = MessagePassingLayer(w, 1 + rel_dim, 64, edge_gating=True, aggregation="max"); self.mp.sparse_messages = True
        elif processor == "gine":
            self.mp = GINE(w, 1 + rel_dim)
        else:
            self.mp = None
        self.score = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, 1))

    def forward(self, b):
        B = b["feat"].shape[0]
        V0 = self.inp(b["feat"]) * b["mask"].unsqueeze(-1); V = V0
        if self.mp is not None:
            m = b["em"] > 0
            bb = torch.arange(B).unsqueeze(1).expand_as(b["em"])[m]
            s, d, t, w = b["ed"][..., 0][m], b["ed"][..., 1][m], b["ed"][..., 2][m], b["es"][m]
            idx = (torch.cat([bb, bb]), torch.cat([d, s]), torch.cat([s, d]))
            Er = torch.zeros(B, N, N, self.rel.embedding_dim).index_put(idx, torch.cat([self.rel(2 * t), self.rel(2 * t + 1)]), accumulate=True)
            E0 = torch.zeros(B, N, N).index_put(idx, torch.cat([w, w]))
            E = torch.cat([E0.unsqueeze(-1), Er], -1)
            for _ in range(self.steps):
                V = self.mp(V, E, b["mask"], V0)
        return self.score(torch.cat([V, V0], -1)).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def make(processor, seed):
    torch.manual_seed(seed)
    if processor != "gine":
        return Net(processor)
    tgt = n_params(Net("liminal"))
    w = min(range(24, 200, 2), key=lambda w: abs(n_params(Net("gine", width=w)) - tgt))
    torch.manual_seed(seed)
    return Net("gine", width=w)


def predict(model, gs):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(gs), 128):
            ch = gs[i:i + 128]; b = collate(ch); p = torch.sigmoid(model(b))
            for k, g in enumerate(ch):
                out.append([float(p[k, g["_slots"][g["n_docs"] + ci]]) for ci in range(len(g["cands"]))])
    return out


def answers(g, probs, thr):
    if not g["cands"]:
        return []
    pick = [c["text"] for c, p in zip(g["cands"], probs) if p >= thr]
    return pick or [g["cands"][int(np.argmax(probs))]["text"]]


def accuracy(gs, P, thr):
    return float(np.mean([M.correct(answers(g, p, thr), g["r"]) for g, p in zip(gs, P)]))


def train(processor, seed, tr, epochs, evalset=None, lr=2e-3):
    model = make(processor, seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01); curve = []
    for ep in range(epochs):
        model.train(); order = rng.permutation(len(tr))
        for i in range(0, len(tr), 32):
            b = collate([tr[j] for j in order[i:i + 32]], rng)
            lg = model(b)
            loss = (F.binary_cross_entropy_with_logits(lg, b["y"], reduction="none") * b["cm"]).sum() / b["cm"].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if evalset is not None:
            P = predict(model, evalset); curve.append({thr: accuracy(evalset, P, thr) for thr in THRS})
    return model, curve


def cmd_cv(a):
    G = graphs(); dev = [g for g in G if g["r"]["split"] == "dev"]
    ids = sorted({g["r"]["id"] for g in dev}); rng = np.random.default_rng(0); rng.shuffle(ids)
    folds = [set(ids[k::5]) for k in range(5)]
    path = OUT / f"cv_{a.processor}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    for k in range(5):
        if str(k) in done:
            continue
        tr = [g for g in dev if g["r"]["id"] not in folds[k]]; va = [g for g in dev if g["r"]["id"] in folds[k]]
        _, curve = train(a.processor, k, tr, a.epochs, va)
        done[str(k)] = curve; path.write_text(json.dumps(done))
        print(f"[cv] fold {k} done {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > a.time_budget:
            return 3
    mean = {(e, thr): np.mean([done[str(k)][e][str(thr)] if isinstance(next(iter(done[str(k)][e])), str) else done[str(k)][e][thr] for k in range(5)])
            for e in range(a.epochs) for thr in THRS}
    (e, thr), v = max(mean.items(), key=lambda kv: kv[1])
    sel = {"epochs": e + 1, "thr": thr, "cv_acc": round(float(v), 3)}
    (OUT / f"sel_{a.processor}.json").write_text(json.dumps(sel)); print("[cv] selected", sel)
    return 0


def cmd_final(a):
    G = graphs(); sel = json.loads((OUT / f"sel_{a.processor}.json").read_text())
    dev = [g for g in G if g["r"]["split"] == "dev"]; test = [g for g in G if g["r"]["split"] == "test"]
    path = OUT / f"final_{a.processor}.json"
    if path.exists():
        print(path.read_text()); return 0
    res = {"sel": sel, "seeds": {}}
    for seed in range(3):
        model, _ = train(a.processor, 100 + seed, dev, sel["epochs"])
        res["params"] = n_params(model)
        row = {}
        for mk in EXTRACTORS:
            ts = [g for g in test if g["mk"] == mk]; P = predict(model, ts)
            row[mk] = accuracy(ts, P, sel["thr"])
            if seed == 0:
                (OUT / f"pred_{a.processor}_{mk}.json").write_text(json.dumps(
                    {g["r"]["id"]: answers(g, p, sel["thr"]) for g, p in zip(ts, P)}))
        res["seeds"][seed] = row
    for mk in EXTRACTORS:
        v = [res["seeds"][s][mk] for s in range(3)]
        res[mk] = {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
        ts = [g for g in test if g["mk"] == mk]
        res[mk]["oracle"] = round(float(np.mean([M.correct([c["text"] for c, l in zip(g["cands"], g["labels"]) if l], g["r"]) for g in ts])), 3)
    path.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    return 0


def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["cv", "final"])
    p.add_argument("--processor", default="liminal", choices=["liminal", "gine", "mlp"])
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--time-budget", type=float, default=140)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    sys.exit({"cv": cmd_cv, "final": cmd_final}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
