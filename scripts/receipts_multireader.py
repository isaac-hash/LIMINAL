"""CORD receipts with different kinds of reader (SUMMARY BP): 5 text agents (CORD's word annotations), 3 vision models
(the image), 1 OCR route (Tesseract -> DeepSeek). Reliabilities per reader and field from dev; test scored once.
Combiners: weighted vote, LIMINAL (served default model) with claims, + the agents' own arithmetic as checks, and with
`group` = input route. -> results/receipts/multireader.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import receipts_eval as E, receipts_collect as R, receipts_vision_collect as RV
import liminal_api.decide as D

TEXT = list(R.AGENTS); VIS = [f"vision:{m}" for m in RV.VISION]; OCR = [f"ocr:{RV.OCR_READER}"]
short = lambda m: ("text:" + m.split("/")[-1]) if m in TEXT else m.split(":")[0] + ":" + m.split("/")[-1]


def main():
    B = json.loads((E.OUT / "cache_bundle.json").read_text())
    rows = E.load()
    for r in rows:
        for rd in VIS + OCR:
            k = f"{rd.replace('/', '_').replace(':', '-')}__{r['id']}"
            r["ex"][rd] = E.parse(B[k]["text"]); r.setdefault("rcost", {})[rd] = B[k]["cost"]
        for m in TEXT:
            r.setdefault("rcost", {})[m] = B[f"{m.replace('/', '_')}__{r['id']}"]["cost"]
    dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    ALL = TEXT + VIS + OCR
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in R.FIELDS} for m in ALL}
    full = {m: sum(all(E.val(r["ex"][m], f) == v for f, v in r["gold"].items()) for r in dev) / len(dev) for m in ALL}
    eng = D.Engine(ROOT / "models/api/decide_combined_liminal.pt", features="v2", slots=160, quantities=48, max_factors=400,
                   steps=(12, 3, 160), fit_batch=True)
    res = {"n_dev": len(dev), "n_test": len(test), "readers": {}}
    for m in ALL:
        res["readers"][short(m)] = {"dev_all_correct": round(full[m], 4), **E.score(test, {r["id"]: (r["ex"][m] or {}) for r in test})}
    route = {m: ("text-input" if m in TEXT else "image" if m in VIS else "ocr") for m in ALL}
    teams = {"5 text": TEXT, "3 vision": VIS, "3 vision + OCR": VIS + OCR,
             "1 text + 1 vision + OCR": [TEXT[3], VIS[0], OCR[0]], "5 text + 3 vision + OCR": ALL}
    res["teams"] = {}
    for name, team in teams.items():
        R.AGENTS = list(team); best = max(team, key=lambda m: full[m]); P, A = {}, {}
        arms = [("liminal", False, {}), ("liminal + checks", True, {})]
        if name == "5 text + 3 vision + OCR":
            arms.append(("liminal, group = input", False, {m: route[m] for m in team}))
        for r in test:
            rid = r["id"]
            P.setdefault("weighted vote", {})[rid] = {f: E.vote(r, f, team, rel, True, best) for f in R.FIELDS}
            A.setdefault("all readers agree", {})[rid] = all(len({E.val(r["ex"][m], f) for m in team}) == 1 for f in R.FIELDS) and r["ex"][best] is not None
            for arm, checks, grp in arms:
                E.GROUP.clear(); E.GROUP.update(grp)
                p, t = E.run_liminal(r, eng, rel, {}, checks)
                P.setdefault(arm, {})[rid] = p; A.setdefault(arm, {})[rid] = bool(t) and all(v == "trust" for v in t.values())
        E.GROUP.clear()
        cost = 1000 * sum(sum(r["rcost"][m] for m in team) for r in test) / len(test)
        res["teams"][name] = {"cost_per_1k_receipts": round(cost, 3),
                              "fully_right": {a: E.score(test, P[a])["receipt_all_correct"] for a in P},
                              "auto_accept": {a: E.gate(test, P["weighted vote" if a == "all readers agree" else a], A[a]) for a in A}}
        print(name, json.dumps(res["teams"][name]), flush=True)
    R.AGENTS = TEXT
    (E.OUT / "multireader.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["readers"], indent=0))


if __name__ == "__main__":
    main()
