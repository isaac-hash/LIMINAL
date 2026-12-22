"""Uncertain arithmetic: conflicting reports of quantities, cross-check totals, an exact target.

World: Q base quantities (true integers 5-60). Each has 1-3 reports from sources whose tier says how
often they are right (90/72/59/43/29%); a wrong report gives one of the quantity's 1-2 decoy values,
so wrong reports can agree with each other. Cross-checks report sums or differences of 2-3 base
quantities, also from sources of mixed reliability. The question asks for k x (sum of a subset of base
quantities). The true value of every base quantity is among its reported values.

The exact executor turns a world into the symbolic-workspace graph for LIMINAL: one candidate node per
(quantity, reported value), and one factor node per (cross-check, combination of candidates that
reproduces the cross-check's reported value). LIMINAL picks a candidate per quantity; the executor
computes the answer from the picks.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np

RATES = [0.90, 0.72, 0.59, 0.43, 0.29]
N_DECOY_ASSUMED = 2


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
        for _ in range(50):
            rq = []
            for _ in range(rng.randint(1, 3)):
                t = rng.randrange(5)
                v = true[q] if rng.random() < RATES[t] else rng.choice(decoys)
                rq.append((q, v, t))
            if any(v == true[q] for _, v, _ in rq):
                break
        else:
            rq = [(q, true[q], 0)]
        reports += rq
        cands.append(sorted({v for _, v, _ in rq}))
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


def check_value(c, vals):
    return vals[c["qs"][0]] - vals[c["qs"][1]] if c["kind"] == "diff" else sum(vals[x] for x in c["qs"])


def execute(w, picks):
    """Exact executor: the target value from one chosen value per quantity."""
    return w["target"]["mult"] * sum(picks[x] for x in w["target"]["qs"])


def _report_ll(w, q, v):
    ll = 0.0
    for qq, rv, t in w["reports"]:
        if qq == q:
            ll += math.log(RATES[t]) if rv == v else math.log((1 - RATES[t]) / N_DECOY_ASSUMED)
    return ll


def local_vote(w):
    return [max(cs, key=lambda v: _report_ll(w, q, v)) for q, cs in enumerate(w["cands"])]


def bayes_map(w, cap=200000):
    """Exact MAP over all candidate combinations (direct reports + cross-checks)."""
    sizes = [len(c) for c in w["cands"]]
    if math.prod(sizes) > cap:
        return None
    unary = [[_report_ll(w, q, v) for v in cs] for q, cs in enumerate(w["cands"])]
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


def workspace_graph(w, max_factors=48):
    """Candidate nodes + supporting-combination factor nodes, computed exactly by the executor."""
    nodes, groups = [], []
    for q, cs in enumerate(w["cands"]):
        g = []
        for v in cs:
            agree = [0] * 5; disagree = [0] * 5
            for qq, rv, t in w["reports"]:
                if qq == q:
                    (agree if rv == v else disagree)[t] += 1
            nodes.append({"kind": "cand", "q": q, "v": v, "feat": agree + disagree + [len(cs) / 3.0]})
            g.append(len(nodes) - 1)
        groups.append(g)
    edges = []
    for g in groups:
        for a in g:
            for b in g:
                if a != b:
                    edges.append((a, b, "rival"))
    nfac = 0
    for ci, c in enumerate(w["checks"]):
        tier = [0] * 5; tier[c["tier"]] = 1
        combos = itertools.product(*[groups[q] for q in c["qs"]])
        matched = 0
        for combo in combos:
            vals = {nodes[i]["q"]: nodes[i]["v"] for i in combo}
            full = [vals.get(x, 0) for x in range(w["Q"])]
            if check_value(c, full) == c["value"]:
                if nfac >= max_factors:
                    break
                nodes.append({"kind": "factor", "feat": tier + [len(c["qs"]) / 3.0, 1.0, 0, 0, 0, 0]})
                f = len(nodes) - 1; nfac += 1; matched += 1
                for i in combo:
                    edges.append((i, f, "supports"))
        # a cross-check that no combination reproduces is evidence against nothing in particular
    return {"nodes": nodes, "groups": groups, "edges": edges}


def generate(n, seed, q_range=(4, 8)):
    rng = random.Random(f"uarith|{seed}|{q_range}")
    out = []
    while len(out) < n:
        w = make_world(rng, q_range)
        g = workspace_graph(w)
        if len(g["nodes"]) > 64:
            continue
        perm = list(range(64)); rng.shuffle(perm)
        out.append({**w, "graph": g, "slot": perm[:len(g["nodes"])]})
    return out
