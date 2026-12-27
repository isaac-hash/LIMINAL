"""Phase 2 of the memory fix: echoes count once, a 'contradicted later' feature, and a still-current gate on trust.
Threshold for the gate is chosen on DEV users (<2% trust errors over all questions), TEST is scored once.
The calibrated rules get the same information (v2 table, same gate) so the comparison stays fair."""
from __future__ import annotations

import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from memory.world import make_users  # noqa: E402
from memory.standard import visible, latest_firm  # noqa: E402
from memory.liminal_layer import ReliabilityTable, StillCurrent, decide, features, dedupe  # noqa: E402

KEYS = ["city", "employer", "diet", "car", "dogs", "cats"]


def run(users, t1, t2, sc):
    rows = []
    for u in users:
        l1, l2 = decide(u, KEYS, t1), decide(u, KEYS, t2)
        for key in KEYS:
            vis = visible(u.mentions, key)
            if not vis:
                continue
            truth = u.final[key]
            dv = dedupe(vis)
            best2 = max(zip(dv, features(dv, u.sessions, True)), key=lambda x: (t2(x[1]), x[0]["session"]))[0]["value"]
            firm, sure = latest_firm(vis)
            rows.append({"answerable": any(v["value"] == truth for v in vis),
                         "v1": l1[key]["value"] == truth, "v1_trust": l1[key]["trust"] == "trust",
                         "v2": l2[key]["value"] == truth, "v2_trust": l2[key]["trust"] == "trust",
                         "v2_still": sc(key, vis, l2[key]["value"], u.sessions),
                         "best2": best2 == truth, "best2_still": sc(key, vis, best2, u.sessions),
                         "firm": firm == truth, "firm_sure": sure, "firm_still": sc(key, vis, firm, u.sessions)})
    return rows


def lane(rows, ok, gate, still=None, g=0.0):
    t = [r for r in rows if (gate is None or r[gate]) and (still is None or r[still] >= g)]
    return round(len(t) / len(rows), 3), round(sum(not r[ok] for r in t) / max(len(t), 1), 4)


def main():
    dev, test = make_users(400, seed=101), make_users(600, seed=202)
    t1 = ReliabilityTable().fit(dev, KEYS + ["pets_total"])
    t2 = ReliabilityTable().fit(dev, KEYS + ["pets_total"], v2=True)
    sc = StillCurrent().fit(dev, KEYS)
    D, T = run(dev, t1, t2, sc), run(test, t1, t2, sc)
    grid = [x / 100 for x in range(50, 100)]
    arms = {"liminal v2 + gate": ("v2", "v2_trust", "v2_still"), "best single v2 + gate": ("best2", None, "best2_still"),
            "latest firm sure + gate": ("firm", "firm_sure", "firm_still")}
    res = {"accuracy_test": {k: round(sum(r[k] for r in T) / len(T), 4) for k in ("v1", "v2", "best2", "firm")},
           "accuracy_test_answerable": {k: round(sum(r[k] for r in T if r["answerable"]) / sum(r["answerable"] for r in T), 4)
                                        for k in ("v1", "v2", "best2", "firm")},
           "lanes_test_no_gate": {"liminal v1 trust": lane(T, "v1", "v1_trust"), "liminal v2 trust": lane(T, "v2", "v2_trust"),
                                  "latest firm sure": lane(T, "firm", "firm_sure")}}
    for name, (ok, gate, still) in arms.items():
        g = next((g for g in grid if lane(D, ok, gate, still, g)[1] < 0.02), None)
        res.setdefault("gated", {})[name] = {"gate_from_dev": g, "dev": lane(D, ok, gate, still, g) if g else None,
                                             "test (coverage, error)": lane(T, ok, gate, still, g) if g else None,
                                             "test answerable": lane([r for r in T if r["answerable"]], ok, gate, still, g) if g else None}
    Path(HERE / "phase2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
