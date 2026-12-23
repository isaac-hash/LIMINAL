"""Truth discovery on real web data: Flight (Li, Dong, Lyons, Meng, Srivastava, VLDB 2012; mirror: BigDaMa/raha).
38 flight websites report 4 times for 100 flights (400 items); ground truth from the airlines.

Semi-supervised setting: truth is known for half the flights (an "audited" set); the other half is scored.
    python scripts/flight_truth.py --processor liminal|gine|mlp --split 0..4   (exit 3 = call again)
    python scripts/flight_truth.py --report
Baselines on every split: majority vote; unsupervised iterative trust-weighted vote (ACCU/TruthFinder style);
weighted vote with each site's accuracy measured on the audited half (same information LIMINAL gets).
"""
from __future__ import annotations

import argparse, csv, json, math, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from everyday_exp import GINE  # noqa: E402
from src.models.message_passing import MessagePassingLayer  # noqa: E402

DATA = ROOT / "data/fusion"
OUT = ROOT / "results/flight_truth"
ATTRS = ["sched_dep_time", "act_dep_time", "sched_arr_time", "act_arr_time"]
ETYPES = ["claims", "rival", "copies"]


def parse_time(s):
    m = re.search(r"(\d{1,2}):(\d{2})\s*([ap])", s or "", re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3).lower()
    return (h % 12 + (12 if ap == "p" else 0)) * 60 + mi


def load():
    D = list(csv.DictReader(open(DATA / "flights_dirty.csv", encoding="utf-8")))
    C = list(csv.DictReader(open(DATA / "flights_clean.csv", encoding="utf-8")))
    truth = {(r["flight"], a): parse_time(r[a]) for r in C for a in ATTRS}
    claims = defaultdict(dict)                         # item -> {source: value}
    for r in D:
        for a in ATTRS:
            v = parse_time(r[a])
            if v is not None:
                claims[(r["flight"], a)][r["src"]] = v
    items = sorted(i for i in claims if truth.get(i) is not None)
    sources = sorted({s for i in items for s in claims[i]})
    flights = sorted({i[0] for i in items})
    return items, sources, flights, claims, truth


def splits(flights, k):
    rng = np.random.default_rng(1000 + k); f = list(flights); rng.shuffle(f)
    return set(f[:len(f) // 2]), set(f[len(f) // 2:])          # audited, scored


# ----------------------------------------------------------------------------- baselines

def majority(items, claims):
    return {i: Counter(claims[i].values()).most_common(1)[0][0] for i in items}


def weighted(items, claims, acc):
    out = {}
    for i in items:
        sc = defaultdict(float)
        for s, v in claims[i].items():
            a = min(max(acc.get(s, 0.5), 0.02), 0.98)
            sc[v] += math.log(a / (1 - a)) + 1e-3
        out[i] = max(sc, key=sc.get)
    return out


def accu(items, claims, iters=20):
    est = majority(items, claims)
    for _ in range(iters):
        hit, n = Counter(), Counter()
        for i in items:
            for s, v in claims[i].items():
                n[s] += 1; hit[s] += v == est[i]
        acc = {s: (hit[s] + 1) / (n[s] + 2) for s in n}
        est = weighted(items, claims, acc)
    return est


def audited_acc(claims, truth, aud_items):
    hit, n = Counter(), Counter()
    for i in aud_items:
        for s, v in claims[i].items():
            n[s] += 1; hit[s] += v == truth[i]
    return {s: (hit[s] + 1) / (n[s] + 2) for s in n}, n


# ----------------------------------------------------------------------------- graph

def copy_edges(items, sources, claims):
    agree, both = Counter(), Counter()
    for i in items:
        cs = claims[i]; ss = sorted(cs)
        for x in range(len(ss)):
            for y in range(x + 1, len(ss)):
                both[(ss[x], ss[y])] += 1; agree[(ss[x], ss[y])] += cs[ss[x]] == cs[ss[y]]
    return {p: agree[p] / both[p] for p in both if both[p] >= 20 and agree[p] / both[p] >= 0.9}


def build_graph(items, sources, claims, truth, visible, cp):
    """visible: set of items whose truth is an input. Features recomputed from the visible labels only."""
    acc, n_aud = audited_acc(claims, truth, visible)
    maj = majority(items, claims)
    agree_maj = Counter(); n_all = Counter()
    for i in items:
        for s, v in claims[i].items():
            n_all[s] += 1; agree_maj[s] += v == maj[i]
    sidx = {s: k for k, s in enumerate(sources)}
    feat = []
    for s in sources:
        feat.append([n_all[s] / 400, agree_maj[s] / max(1, n_all[s]), acc.get(s, 0.5), n_aud[s] / 200, 0, 0, 0, 0, 1, 0])
    cand_index, edges, cand_item, cand_y, cand_val = {}, [], [], [], []
    wv = weighted(items, claims, acc)
    for i in items:
        vals = Counter(claims[i].values()); tot = sum(vals.values())
        lo = defaultdict(float)
        for s, v in claims[i].items():
            a = min(max(acc.get(s, 0.5), 0.02), 0.98); lo[v] += math.log(a / (1 - a))
        mx = max(lo.values())
        ids = []
        for v, c in vals.items():
            k = len(feat)
            known = i in visible
            feat.append([c / 38, c / tot, (lo[v] - mx) / 10, float(v == wv[i]), float(known and v == truth[i]),
                         float(known and v != truth[i]), float(known), len(vals) / 5, 0, 1])
            cand_index[(i, v)] = k; ids.append(k); cand_item.append(i); cand_y.append(int(v == truth[i])); cand_val.append(v)
        for s, v in claims[i].items():
            edges.append((sidx[s], cand_index[(i, v)], 0, 1.0))
        for x in ids:
            for y in ids:
                if x < y:
                    edges.append((x, y, 1, 1.0))
    for (a, b), r in cp.items():
        edges.append((sidx[a], sidx[b], 2, r))
    return {"feat": torch.tensor(feat, dtype=torch.float), "edges": edges, "n_src": len(sources),
            "cand_item": cand_item, "cand_y": torch.tensor(cand_y, dtype=torch.float), "cand_val": cand_val}


class Net(nn.Module):
    def __init__(self, processor, d=48, rel_dim=8, steps=6, width=None):
        super().__init__()
        w = width or d; self.steps = steps
        self.inp = nn.Sequential(nn.Linear(10, w), nn.ReLU(), nn.Linear(w, w))
        self.rel = nn.Embedding(2 * len(ETYPES), rel_dim)
        if processor == "liminal":
            self.mp = MessagePassingLayer(w, 1 + rel_dim, 64, edge_gating=True, aggregation="max"); self.mp.sparse_messages = True
        elif processor == "gine":
            self.mp = GINE(w, 1 + rel_dim)
        else:
            self.mp = None
        self.score = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, 1))

    def forward(self, g):
        Nn = g["feat"].shape[0]
        V0 = self.inp(g["feat"]).unsqueeze(0); V = V0
        if self.mp is not None:
            if "_E" not in g:
                ed = torch.tensor([(s, d, t) for s, d, t, _ in g["edges"]]); w = torch.tensor([x[3] for x in g["edges"]], dtype=torch.float)
                g["_E"] = (ed, w)
            ed, w = g["_E"]; s, d, t = ed[:, 0], ed[:, 1], ed[:, 2]
            Er = torch.zeros(1, Nn, Nn, self.rel.embedding_dim)
            Er[0, torch.cat([d, s]), torch.cat([s, d])] = torch.cat([self.rel(2 * t), self.rel(2 * t + 1)])
            E0 = torch.zeros(1, Nn, Nn); E0[0, torch.cat([d, s]), torch.cat([s, d])] = torch.cat([w, w])
            E = torch.cat([E0.unsqueeze(-1), Er], -1); A = torch.ones(1, Nn)
            for _ in range(self.steps):
                V = self.mp(V, E, A, V0)
        return self.score(torch.cat([V, V0], -1)).squeeze(-1)[0, g["n_src"]:]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def make(processor, seed):
    torch.manual_seed(seed)
    if processor != "gine":
        return Net(processor)
    tgt = n_params(Net("liminal"))
    w = min(range(24, 200, 2), key=lambda w: abs(n_params(Net("gine", width=w)) - tgt))
    torch.manual_seed(seed); return Net("gine", width=w)


def item_loss(lg, g, mask_items):
    """Softmax over each item's candidates, on the items in mask_items."""
    by = defaultdict(list)
    for k, i in enumerate(g["cand_item"]):
        if i in mask_items:
            by[i].append(k)
    ls = []
    for i, ks in by.items():
        ks = torch.tensor(ks); y = g["cand_y"][ks]
        if y.sum() == 0:
            continue
        ls.append(-(torch.log_softmax(lg[ks], 0) * y).sum() / y.sum())
    return torch.stack(ls).mean()


def picks(lg, g):
    best = {}
    for k, i in enumerate(g["cand_item"]):
        if i not in best or lg[k] > lg[best[i]]:
            best[i] = k
    return {i: g["cand_val"][k] for i, k in best.items()}


def acc_on(est, items, truth):
    return float(np.mean([est[i] == truth[i] for i in items]))


def run(a):
    items, sources, flights, claims, truth = load()
    aud_f, sc_f = splits(flights, a.split)
    aud = [i for i in items if i[0] in aud_f]; scored = [i for i in items if i[0] in sc_f]
    cp = copy_edges(items, sources, claims)
    rng = np.random.default_rng(a.split)
    # validation inside the audited half: 10 flights held out to pick the training length
    af = sorted(aud_f); rng.shuffle(af); val_f = set(af[:10])
    tr_items = [i for i in aud if i[0] not in val_f]; val_items = [i for i in aud if i[0] in val_f]
    res = {"split": a.split, "n_scored_items": len(scored), "copy_pairs": len(cp)}
    acc_a, _ = audited_acc(claims, truth, aud)
    res["majority"] = acc_on(majority(scored, claims), scored, truth)
    res["accu_unsup"] = acc_on(accu(items, claims), scored, truth)
    res["weighted_audited"] = acc_on(weighted(scored, claims, acc_a), scored, truth)
    out = []
    for seed in [a.seed]:
        model = make(a.processor, seed); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        g_val = build_graph(items, sources, claims, truth, set(tr_items), cp)
        best, best_state, curve = -1, None, []
        for step in range(a.steps):
            hide = set(x for x in tr_items if rng.random() < 0.3)
            g = build_graph(items, sources, claims, truth, set(tr_items) - hide, cp)
            model.train(); loss = item_loss(model(g), g, hide)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if (step + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    v = acc_on(picks(model(g_val), g_val), val_items, truth)
                curve.append(v)
                if v > best:
                    best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
        model.load_state_dict(best_state); model.eval()
        g_test = build_graph(items, sources, claims, truth, set(aud), cp)
        with torch.no_grad():
            out.append(acc_on(picks(model(g_test), g_test), scored, truth))
    res[a.processor] = {"mean": float(np.mean(out)), "seeds": out, "params": n_params(model)}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processor", default="liminal", choices=["liminal", "gine", "mlp"])
    p.add_argument("--split", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=100)
    p.add_argument("--report", action="store_true"); p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(); torch.set_num_threads(a.threads); OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*_s*_r*.json"))]
        base = {}; per = defaultdict(lambda: defaultdict(list))
        for r in rows:
            base[r["split"]] = {k: r[k] for k in ("majority", "accu_unsup", "weighted_audited")}
            for k in ("liminal", "gine", "mlp"):
                if k in r:
                    per[k][r["split"]].append(r[k]["mean"])
        agg = {k: [base[s][k] for s in sorted(base)] for k in ("majority", "accu_unsup", "weighted_audited")}
        for k in per:
            agg[k] = [float(np.mean(per[k][s])) for s in sorted(per[k])]
        rep = {k: {"mean": round(float(np.mean(v)), 4), "std_over_splits": round(float(np.std(v)), 4), "per_split": [round(x, 3) for x in v]} for k, v in agg.items()}
        rep["runs"] = {k: sum(len(x) for x in per[k].values()) for k in per}
        print(json.dumps(rep, indent=1)); (OUT / "report.json").write_text(json.dumps(rep, indent=1)); return 0
    f = OUT / f"{a.processor}_s{a.split}_r{a.seed}.json"
    if f.exists():
        print("[done]"); return 0
    t0 = time.time(); res = run(a); res["sec"] = round(time.time() - t0)
    f.write_text(json.dumps(res, indent=1)); print(json.dumps(res)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
