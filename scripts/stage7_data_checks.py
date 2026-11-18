"""Stage 7.0 data checks for paged reachability (no model involved).

1. Streaming oracle (BFS per page + set of reached keys): 1.000 on every cell.
2. Memoryless oracle: 1.000 at span 0, chance at span >= 1.
3. Capacity oracle: with memory capped, accuracy follows an independent eviction count
   (a lower bound; within 0.03 on train-like episodes).
4. Rule-based leakage probes at chance at span >= 1 (features a model can see without
   the store). The two ``mem_*`` features need the store and are reported separately.
5. K = 1 pages satisfy the Stage 4 invariants (validated at generation) and official
   ProsQA examples convert to single-page episodes that the oracle answers.

Usage: python scripts/stage7_data_checks.py   (writes results/official/stage7_workspace/data_checks.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import prosqa_paged as pp  # noqa: E402

OUT = REPO / "results" / "official" / "stage7_workspace" / "data_checks.json"
CELLS = {
    "train_like K2-4 H1-8": dict(n=3000, k_lo=2, k_hi=4),
    "K8 mixed": dict(n=600, k_lo=8, k_hi=8, policy="mixed"),
    "K16 mixed": dict(n=300, k_lo=16, k_hi=16, policy="mixed"),
    "K32 deepest chain": dict(n=150, k_lo=32, k_hi=32, policy="deepest", p_chain=1.0),
    "K4 H12": dict(n=600, k_lo=4, k_hi=4, h_lo=12, h_hi=12),
    "K1": dict(n=1000, k_lo=1, k_hi=1),
}


def by_span(res):
    d = defaultdict(list)
    for s, c in res:
        d["span0" if s == 0 else "span>=1"].append(c)
    return {k: {"acc": sum(v) / len(v), "n": len(v)} for k, v in sorted(d.items())}


def main() -> int:
    out, ok = {"cells": {}}, True
    for name, kw in CELLS.items():
        kw = dict(kw)
        eps = pp.generate_split(kw.pop("n"), "checks", **kw)
        c = {"episodes": len(eps), "pages": sum(e["K"] for e in eps),
             "entities_mean": sum(e["n_entities"] for e in eps) / len(eps),
             "entities_max": max(e["n_entities"] for e in eps),
             "page_nodes_max": max(len(p["entities"]) for e in eps for p in e["pages"]),
             "span_max": max((p["question"]["span"] for e in eps for p in e["pages"] if p["question"]), default=0),
             "total_hops_max": max((p["question"]["total_hops"] for e in eps for p in e["pages"] if p["question"]),
                                   default=0)}
        c["oracle_stream"] = by_span([r for e in eps for r in pp.oracle_stream(e)])
        c["oracle_memoryless"] = by_span([r for e in eps for r in pp.oracle_stream(e, memory=False)])
        ok &= all(v["acc"] == 1.0 for v in c["oracle_stream"].values())
        ok &= c["oracle_memoryless"]["span0"]["acc"] == 1.0
        if "span>=1" in c["oracle_memoryless"]:
            ok &= c["oracle_memoryless"]["span>=1"]["acc"] == 0.5
            c["capacity"] = {}
            for cap in (2, 6, 12, 24, 48):
                sim = by_span([r for e in eps for r in pp.oracle_stream(e, cap=cap)])["span>=1"]["acc"]
                pred = by_span([r for e in eps for r in pp.capacity_prediction(e, cap)])["span>=1"]["acc"]
                c["capacity"][cap] = {"simulated": sim, "predicted": pred}
                # The count assumes every reached entity is written. Once a chain breaks, the capped
                # oracle writes less and evicts less, so the count is a lower bound; it is tight
                # (< 0.03) on short episodes, where chains rarely break twice.
                ok &= pred <= sim + 1e-9 and (abs(sim - pred) < 0.03 or kw["k_hi"] > 4)
            feats = [f for e in eps for f in pp.probe_features(e) if f["span"] >= 1]
            c["probes_span>=1"] = pp.probe_scores(feats)
            for k, v in c["probes_span>=1"].items():
                if not k.startswith("mem_"):
                    # 3 sigma: 8 probes x 5 cells are tested, so 1.96 would flag by chance
                    v["pass"] = v["abs_dev"] <= 3 * 0.5 / v["n"] ** 0.5
                    ok &= v["pass"]
            q = [p["question"] for e in eps for p in e["pages"] if p["question"] and p["question"]["span"] >= 1]
            c["neg_source_is_portal_frac"] = sum(x["neg_source_kind"] == "portal" for x in q) / len(q)
        out["cells"][name] = c
        print(name, json.dumps({k: c[k] for k in ("episodes", "entities_mean", "span_max", "total_hops_max",
                                                    "oracle_stream", "oracle_memoryless")}), flush=True)
    # official ProsQA valid as single-page episodes (never test)
    valid = json.loads((REPO / "DATA" / "PROSQA" / "prosqa_valid.json").read_text(encoding="utf-8"))
    eps = [pp.from_official(x) for x in valid]
    for e in eps:
        e["pages"][0]["regions"] = []
    res = [r for e in eps for r in pp.oracle_stream(e)]
    lab = sum(e["pages"][0]["question"]["label"] for e in eps) / len(eps)
    out["official_valid_as_K1"] = {"n": len(eps), "oracle": sum(c for _, c in res) / len(res),
                                   "label1_frac": lab,
                                   "nodes_max": max(e["n_entities"] for e in eps)}
    ok &= out["official_valid_as_K1"]["oracle"] == 1.0
    out["all_pass"] = bool(ok)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("official valid as K=1:", out["official_valid_as_K1"])
    print("ALL PASS" if ok else "FAILED", "->", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
