"""Require independent agreement for `trust` (SUMMARY BR): what `min_independent` does to trusted errors and coverage.

No API calls: cached readers / agents only. Served default model (decide_combined_liminal.pt), no temperature.
  receipts  CORD, every 1-, 2- and 3-reader team from the BQ pool (DeepSeek, Mistral on text; DeepSeek, Hy4, Gemma 4 on
            the image) plus all nine; group = each reader (every reader independent) or = input route; claims only,
            and claims + the readers' own arithmetic as checks (to see whether an independent check should count).
            Field rule: a receipt is accepted when every field is `trust`.
  maths     GSM8K and MATH-500 (numeric subset), five agents, one claim per agent; trust coverage and precision.
  quality   the 26-question decide suite (liminal_api/quality.py).
Dev and test are both reported; any setting is chosen on dev.
  python scripts/independent_trust_eval.py   -> results/independent_trust/result.json"""
import importlib, itertools, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import liminal_api.decide as D

OUT = ROOT / "results" / "independent_trust"; OUT.mkdir(parents=True, exist_ok=True)
MINS = (1, 2, 3)


def engine():
    return D.Engine(ROOT / "models/api/decide_combined_liminal.pt", features="v2", slots=160, quantities=48,
                    max_factors=400, steps=(12, 3, 160), fit_batch=True)


def with_min(req, m):
    req.min_independent = m
    return req


# ---------------------------------------------------------------- receipts
def receipts(eng):
    import receipts_eval as E, receipts_collect as R, receipts_multireader as MR, receipts_record_trust as RT
    rows = RT.load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    TEXT, VIS, OCR = MR.TEXT, MR.VIS, MR.OCR; ALL = TEXT + VIS + OCR
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in R.FIELDS} for m in ALL}
    pool = [TEXT[3], TEXT[1], VIS[1], VIS[2], VIS[0]]
    route = {m: ("text-input" if m in TEXT else "image" if m in VIS else "ocr") for m in ALL}
    reader = {m: MR.short(m) for m in ALL}
    teams = {" + ".join(MR.short(m) for m in t): list(t) for k in (1, 2, 3) for t in itertools.combinations(pool, k)}
    teams["all nine"] = ALL

    def run(rs, team, grp, m, checks):
        R.AGENTS = list(team); E.GROUP.clear(); E.GROUP.update(grp)
        acc = wrong = right_all = 0
        for r in rs:
            req = E.request(r, rel, {}, checks)
            if req is None:
                continue
            ds = eng.decide(with_min(req, m))["decisions"]
            p = {d["quantity"]: int(round(d["value"])) for d in ds if d.get("value") is not None}
            ok = all(p.get(f) == v for f, v in r["gold"].items()); right_all += ok
            if all(d["trust"] == "trust" for d in ds):
                acc += 1; wrong += not ok
        E.GROUP.clear(); R.AGENTS = TEXT
        return {"fully_right": round(right_all / len(rs), 4), "accepted": round(acc / len(rs), 4), "wrong": wrong}

    res = {}
    for name, team in teams.items():
        for gname, grp in (("reader", reader), ("route", route)):
            for checks in (False, True):
                arms = [(m, True) for m in MINS] + ([(2, False)] if checks else [])
                for m, cc in arms:
                    D.INDEPENDENT_CHECKS_COUNT = cc
                    key = f"{name} | group={gname} | {'claims+checks' if checks else 'claims'} | min={m}" + ("" if cc else " (checks not counted)")
                    res[key] = {"team_size": len(team), "dev": run(dev, team, grp, m, checks), "test": run(test, team, grp, m, checks)}
                    print("receipts", key, json.dumps(res[key]), flush=True)
                D.INDEPENDENT_CHECKS_COUNT = True
    return res


# ---------------------------------------------------------------- maths
def maths(eng, dataset):
    os.environ["ORCH_DATASET"] = dataset
    import orchestrate_collect as C, orchestrate_eval as O
    C = importlib.reload(C); O = importlib.reload(O)
    rows = O.load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    rel = {m: sum(O.same(r["ans"][m], r["gold"]) for r in dev) / len(dev) for m in C.AGENTS}

    def run(rs, m):
        tr = right = 0
        for r in rs:
            claims = [{"quantity": "answer", "value": float(a), "source": k.split("/")[-1], "reliability": rel[k]}
                      for k, a in r["ans"].items() if a is not None]
            if not claims:
                continue
            d = eng.decide(D.DecideRequest(claims=claims, min_independent=m))["decisions"][0]
            if d["trust"] == "trust":
                tr += 1; right += O.same(d["value"], r["gold"])
        return {"trusted": round(tr / len(rs), 4), "trusted_wrong": tr - right,
                "precision": round(right / max(tr, 1), 4)}

    res = {}
    for m in MINS:
        res[f"min={m}"] = {"dev": run(dev, m), "test": run(test, m)}
        print(dataset, m, json.dumps(res[f"min={m}"]), flush=True)
    return res


# ---------------------------------------------------------------- quality suite
def quality(eng):
    from liminal_api import quality as Q
    res = {}
    for m in MINS:
        n = right = trusted = wrong = 0
        for q in Q.questions()["decide"]:
            d = eng.decide(D.DecideRequest(**q["request"], min_independent=m))["decisions"][0]
            lo, hi = q["accept"]; ok = d["value"] is not None and lo - 1e-9 <= d["value"] <= hi + 1e-9
            n += 1; right += ok; trusted += d["trust"] == "trust"; wrong += d["trust"] == "trust" and not ok
        res[f"min={m}"] = {"total": n, "right": right, "trusted": trusted, "trusted_wrong": wrong}
        print("quality", m, json.dumps(res[f"min={m}"]), flush=True)
    return res


def main():
    eng = engine(); res = {}
    res["quality"] = quality(eng)
    res["gsm8k"] = maths(eng, "gsm8k"); res["math500"] = maths(eng, "math500")
    res["receipts"] = receipts(eng)
    (OUT / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
