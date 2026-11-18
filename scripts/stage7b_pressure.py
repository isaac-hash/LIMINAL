"""Stage 7B: how much memory pressure does the generator create?

For each cell, simulate an LRU store of capacity R under three write policies and report
the oracle accuracy (credit 0.5 when the options cannot be separated):
  all      every reached entity of the page is written (the 7A policy, under a cap)
  needed   only reached entities that are a region source on a LATER page (the ideal selective writer)
  random   `needed`-sized random choice among reached entities (random selection at the same budget)
The point is to pick R where `all` fails and `needed` holds.
"""
from __future__ import annotations

import json
import random
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import prosqa_paged as pp  # noqa: E402


def exits_of(ep):
    """per page: (all exits, reached exits)."""
    adj = pp._adj([e for pg in ep["pages"] for e in pg["edges"]])
    reach = set(pp._bfs(adj, [ep["root"]]))
    allx = [[v for g in pg["regions"] for v in g["exits"]] for pg in ep["pages"]]
    return allx, [[v for v in xs if v in reach] for xs in allx]


def later_sources(ep):
    """entity -> last page on which it is a region source (portals are used once)."""
    out = {}
    for p, pg in enumerate(ep["pages"]):
        for g in pg["regions"]:
            if g["kind"] == "portal":
                out[g["source"]] = p
    return out


def capped_oracle(ep, cap, policy, rng=None):
    """policy: all (every reached entity) | exits (every exit portal, reached or not) |
    reached_exits (the ideal selective writer) | random (same count as reached_exits, among reached entities)."""
    mem: OrderedDict[int, None] = OrderedDict()
    allx, rx = exits_of(ep)
    out = []
    for p, pg in enumerate(ep["pages"]):
        starts = [v for v in pg["entities"] if v in mem]
        if pg["root"] is not None:
            starts.append(pg["root"])
        got = pp._bfs(pp._adj(pg["edges"]), starts)
        reached = [v for v in pg["entities"] if v in got]
        if policy == "all":
            w = reached
        elif policy == "exits":
            w = allx[p]
        elif policy == "reached_exits":
            w = rx[p]
        else:
            w = rng.sample(reached, min(len(reached), len(rx[p])))
        for v in w:
            mem[v] = None
            mem.move_to_end(v)
        while len(mem) > cap:
            mem.popitem(last=False)
        q = pg["question"]
        if q:
            t, n = q["target"] in got, q["neg"] in got
            out.append((q["span"], 1.0 if (t and not n) else 0.0 if (n and not t) else 0.5))
    return out


def pending_profile(ep):
    """max number of needed records alive at once (reached portals written, not yet consumed)."""
    src = later_sources(ep)
    need = exits_of(ep)[1]
    alive, peak = set(), 0
    for p in range(ep["K"]):
        alive -= {v for v in alive if src.get(v, 10**9) <= p}      # consumed by the page that uses it as a source
        alive |= set(need[p])
        peak = max(peak, len(alive))
    return peak


def main():
    cells = {
        "train K2-4 H1-8": dict(n=400, k=(2, 4), kw={}),
        "K8": dict(n=200, k=(8, 8), kw=dict(policy="mixed")),
        "K16": dict(n=100, k=(16, 16), kw=dict(policy="mixed")),
        "K32 chain": dict(n=40, k=(32, 32), kw=dict(policy="deepest", p_chain=1.0)),
    }
    caps = (1, 2, 3, 4, 6, 8)
    res = {}
    rng = random.Random(0)
    for name, c in cells.items():
        eps = pp.generate_split(c["n"], "pressure", c["k"][0], c["k"][1], **c["kw"])
        peaks = [pending_profile(e) for e in eps]
        row = {"peak_needed_mean": sum(peaks) / len(peaks), "peak_needed_max": max(peaks),
               "peak_hist": {k: peaks.count(k) for k in sorted(set(peaks))}}
        for cap in caps:
            for pol in ("all", "exits", "reached_exits", "random"):
                sc = [(s, cr) for e in eps for s, cr in capped_oracle(e, cap, pol, rng)]
                ge1 = [cr for s, cr in sc if s >= 1]
                row[f"cap{cap}_{pol}"] = round(sum(ge1) / max(1, len(ge1)), 3)
        res[name] = row
        print(name, {k: v for k, v in row.items() if k != "peak_hist"}, "hist", row["peak_hist"], flush=True)
    out = REPO / "results/official/stage7_workspace/pressure.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
