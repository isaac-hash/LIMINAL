"""Many-report worlds for training a LIMINAL decide model that weighs crowds, not just 1-3 sources (SUMMARY BH/BI).

Same world format as uncertain_arith (Q base quantities, decoy values, cross-check sums/differences, a target), but:
- reports per quantity: 1-3 (30% of quantities, the ordinary regime) or 4-50 (log-uniform);
- each report has its own true accuracy (continuous: uniform 0.30-0.97, a crowd-like 0.50-0.85 band, or the old tiers),
  and the model is given a NOISY estimate of it (as gold questions give), sd 0-0.08;
- wrong reports pick a decoy; 20% of quantities have a systematic confusion (most errors on one decoy).
Candidate-node features (feat_v2) keep the full evidence instead of 5 tiers capped at 3:
  [sum of log-odds weights agreeing / 10, the same disagreeing / 10, log1p(n agreeing) / 4, log1p(n disagreeing) / 4,
   max reliability agreeing, max disagreeing, mean agreeing, mean disagreeing, n candidates / 3, 0, 0]
Factor nodes are unchanged (check tier one-hot + arity), so cross-checks work as before.
"""
from __future__ import annotations

import itertools, math, random

import numpy as np

from src.data.uncertain_arith import RATES, check_value

N_DECOY_ASSUMED = 2


def weight(r: float) -> float:
    r = min(max(r, 0.02), 0.98)
    return math.log(r / ((1 - r) / N_DECOY_ASSUMED))


def feat_v2(agree_rels, dis_rels, n_cands):
    wa = sum(weight(r) for r in agree_rels); wd = sum(weight(r) for r in dis_rels)
    return [wa / 10.0, wd / 10.0, math.log1p(len(agree_rels)) / 4.0, math.log1p(len(dis_rels)) / 4.0,
            max(agree_rels, default=0.0), max(dis_rels, default=0.0),
            float(np.mean(agree_rels)) if agree_rels else 0.0, float(np.mean(dis_rels)) if dis_rels else 0.0,
            n_cands / 3.0, 0.0, 0.0]


def _accuracy(rng):
    u = rng.random()
    if u < 0.45:
        return rng.uniform(0.30, 0.97)
    if u < 0.80:
        return rng.uniform(0.50, 0.85)
    return RATES[rng.randrange(5)]


def make_world(rng, q_range=(4, 8)):
    Q = rng.randint(*q_range)
    true = [rng.randint(5, 60) for _ in range(Q)]
    reports, cands = [], []
    for q in range(Q):
        decoys = set()
        while len(decoys) < rng.randint(1, 2):
            d = true[q] + rng.choice([-1, 1]) * rng.randint(2, 15)
            if d > 0 and d != true[q]:
                decoys.add(d)
        decoys = sorted(decoys)
        n = rng.randint(1, 3) if rng.random() < 0.3 else int(round(math.exp(rng.uniform(math.log(4), math.log(50)))))
        sys_decoy = rng.choice(decoys) if rng.random() < 0.2 else None
        noise = rng.uniform(0.0, 0.08)
        for _ in range(50):
            rq = []
            for _ in range(n):
                a = _accuracy(rng)
                if rng.random() < a:
                    v = true[q]
                else:
                    v = sys_decoy if (sys_decoy is not None and rng.random() < 0.8) else rng.choice(decoys)
                r_hat = min(0.97, max(0.05, a + rng.gauss(0, noise)))
                rq.append((q, v, a, r_hat))
            if any(v == true[q] for _, v, _, _ in rq):
                break
        else:
            rq = [(q, true[q], 0.9, 0.9)]
        reports += rq
        cands.append(sorted({v for _, v, _, _ in rq}))
    checks = []
    for _ in range(rng.randint(max(2, Q - 2), Q + 2)):
        kind = rng.choice(["sum", "sum", "diff"])
        k = 2 if kind == "diff" else rng.randint(2, min(3, Q))
        qs = rng.sample(range(Q), k)
        tv = true[qs[0]] - true[qs[1]] if kind == "diff" else sum(true[x] for x in qs)
        t = rng.randrange(5)
        v = tv if rng.random() < RATES[t] else tv + rng.choice([-1, 1]) * rng.randint(1, 15)
        checks.append({"kind": kind, "qs": qs, "value": v, "tier": t})
    sub = sorted(rng.sample(range(Q), rng.randint(2, Q)))
    mult = rng.choice([1, 1, 2, 3, 4, 6, 12])
    return {"Q": Q, "true": true, "reports": reports, "cands": cands, "checks": checks,
            "target": {"qs": sub, "mult": mult}, "answer": mult * sum(true[x] for x in sub)}


def workspace_graph(w, max_factors=48):
    nodes, groups = [], []
    for q, cs in enumerate(w["cands"]):
        g = []
        for v in cs:
            ag = [r for qq, rv, _, r in w["reports"] if qq == q and rv == v]
            ds = [r for qq, rv, _, r in w["reports"] if qq == q and rv != v]
            nodes.append({"kind": "cand", "q": q, "v": v, "feat": feat_v2(ag, ds, len(cs))})
            g.append(len(nodes) - 1)
        groups.append(g)
    edges = [(a, b, "rival") for g in groups for a in g for b in g if a != b]
    nfac = 0
    for c in w["checks"]:
        tier = [0] * 5; tier[c["tier"]] = 1
        for combo in itertools.product(*[groups[q] for q in c["qs"]]):
            vals = {nodes[i]["q"]: nodes[i]["v"] for i in combo}
            if check_value(c, [vals.get(x, 0) for x in range(w["Q"])]) == c["value"]:
                if nfac >= max_factors:
                    break
                nodes.append({"kind": "factor", "feat": tier + [len(c["qs"]) / 3.0, 1.0, 0, 0, 0, 0]})
                f = len(nodes) - 1; nfac += 1
                for i in combo:
                    edges.append((i, f, "supports"))
    return {"nodes": nodes, "groups": groups, "edges": edges}


def _ll(w, q, v, oracle=True):
    ll = 0.0
    for qq, rv, a, r in w["reports"]:
        if qq == q:
            p = a if oracle else r
            ll += math.log(max(p, 1e-6)) if rv == v else math.log(max((1 - p) / N_DECOY_ASSUMED, 1e-6))
    return ll


def weighted_vote(w):
    """Log-odds vote with the GIVEN (noisy) reliabilities - the strongest per-item baseline."""
    return [max(cs, key=lambda v: _ll(w, q, v, oracle=False)) for q, cs in enumerate(w["cands"])]


def bayes_map(w, cap=200000, oracle=False):
    sizes = [len(c) for c in w["cands"]]
    if math.prod(sizes) > cap:
        return None
    unary = [[_ll(w, q, v, oracle) for v in cs] for q, cs in enumerate(w["cands"])]
    best, best_ll = None, -1e18
    for combo in itertools.product(*[range(s) for s in sizes]):
        vals = [w["cands"][q][i] for q, i in enumerate(combo)]
        ll = sum(unary[q][i] for q, i in enumerate(combo))
        for c in w["checks"]:
            p = RATES[c["tier"]]
            ll += math.log(p) if check_value(c, vals) == c["value"] else math.log((1 - p) / 30)
        if ll > best_ll:
            best, best_ll = vals, ll
    return best


def generate(n, seed, q_range=(4, 8)):
    rng = random.Random(f"many|{seed}|{q_range}")
    out = []
    while len(out) < n:
        w = make_world(rng, q_range)
        g = workspace_graph(w)
        if len(g["nodes"]) > 64:
            continue
        perm = list(range(64)); rng.shuffle(perm)
        out.append({**w, "graph": g, "slot": perm[:len(g["nodes"])]})
    return out
