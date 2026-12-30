"""A safe default for callers who send no `temperature` (SUMMARY BT). No API calls; served default model.

A new customer has not fitted a temperature (scripts/fit_temperature.py) and usually sends no `group`. Grid over the
built-in temperature T (used when the request has none) and the default min_independent. Per setting, on dev and test:
  quality    26-question decide suite (one fixed set; reported, not split)
  gsm8k      five agents, one claim each
  math500    the same, numeric MATH-500 subset
  receipts   single readers, four pairs, one triple and all nine (claims + the readers' own checks, no group);
             a receipt counts as trusted when every field is 'trust'
Selection on dev: fewest trusted errors summed over gsm8k, math500 and receipts, then the most trusted items.
  python scripts/safe_default_eval.py   -> results/safe_default/result.json"""
import importlib, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import liminal_api.decide as D
import independent_trust_eval as ITE

OUT = ROOT / "results" / "safe_default"; OUT.mkdir(parents=True, exist_ok=True)
TEMPS = (1.0, 1.5, 2.0, 3.0)
MINS = (1, 2)


def maths_rows(dataset):
    os.environ["ORCH_DATASET"] = dataset
    import orchestrate_collect as C, orchestrate_eval as O
    C = importlib.reload(C); O = importlib.reload(O)
    rows = O.load(); dev = [r for r in rows if r["split"] == "dev"]
    rel = {m: sum(O.same(r["ans"][m], r["gold"]) for r in dev) / len(dev) for m in C.AGENTS}
    reqs = {"dev": [], "test": []}
    for r in rows:
        claims = [{"quantity": "answer", "value": float(a), "source": k.split("/")[-1], "reliability": rel[k]}
                  for k, a in r["ans"].items() if a is not None]
        reqs[r["split"]].append((claims, r["gold"]))
    return reqs, O.same


def receipts_rows():
    import receipts_eval as E, receipts_collect as R, receipts_multireader as MR, receipts_record_trust as RT
    rows = RT.load(); dev = [r for r in rows if r["split"] == "dev"]
    TEXT, VIS, OCR = MR.TEXT, MR.VIS, MR.OCR; ALL = TEXT + VIS + OCR
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in R.FIELDS} for m in ALL}
    ds_t, mi_t, ds_v, hy_v, ge_v = TEXT[3], TEXT[1], VIS[1], VIS[2], VIS[0]
    teams = [[ds_t], [mi_t], [ds_v], [hy_v], [ge_v], [ds_t, ds_v], [ds_t, hy_v], [mi_t, ge_v], [hy_v, ge_v],
             [ds_t, ds_v, hy_v], ALL]
    reqs = {"dev": [], "test": []}
    for team in teams:
        R.AGENTS = list(team); E.GROUP.clear()
        for r in rows:
            req = E.request(r, rel, {}, True)
            if req is not None:
                reqs[r["split"]].append((req, r["gold"]))
    R.AGENTS = TEXT
    return reqs


def main():
    eng = ITE.engine()
    data = {"gsm8k": maths_rows("gsm8k"), "math500": maths_rows("math500")}
    rec = receipts_rows()
    from liminal_api import quality as Q
    res = {}
    for T in TEMPS:
        eng.temperature = T
        for m in MINS:
            key = f"T={T} min={m}"; row = {}
            n = right = trusted = wrong = 0
            for q in Q.questions()["decide"]:
                d = eng.decide(D.DecideRequest(**q["request"], min_independent=m))["decisions"][0]
                lo, hi = q["accept"]; ok = d["value"] is not None and lo - 1e-9 <= d["value"] <= hi + 1e-9
                n += 1; right += ok; trusted += d["trust"] == "trust"; wrong += d["trust"] == "trust" and not ok
            row["quality"] = {"total": n, "right": right, "trusted": trusted, "trusted_wrong": wrong}
            for name, (reqs, same) in data.items():
                row[name] = {}
                for sp in ("dev", "test"):
                    tr = bad = 0
                    for claims, gold in reqs[sp]:
                        if not claims:
                            continue
                        d = eng.decide(D.DecideRequest(claims=claims, min_independent=m))["decisions"][0]
                        if d["trust"] == "trust":
                            tr += 1; bad += not same(d["value"], gold)
                    row[name][sp] = {"trusted": round(tr / len(reqs[sp]), 4), "trusted_wrong": bad}
            row["receipts"] = {}
            for sp in ("dev", "test"):
                acc = bad = 0
                for req, gold in rec[sp]:
                    req.min_independent = m
                    ds = eng.decide(req)["decisions"]
                    if all(d["trust"] == "trust" for d in ds):
                        acc += 1
                        p = {d["quantity"]: int(round(d["value"])) for d in ds if d.get("value") is not None}
                        bad += not all(p.get(f) == v for f, v in gold.items())
                row["receipts"][sp] = {"accepted": round(acc / len(rec[sp]), 4), "wrong": bad}
            res[key] = row
            print(key, json.dumps(row), flush=True)
    eng.temperature = 1.0

    def dev_score(r):
        wrong = r["gsm8k"]["dev"]["trusted_wrong"] + r["math500"]["dev"]["trusted_wrong"] + r["receipts"]["dev"]["wrong"]
        cover = r["gsm8k"]["dev"]["trusted"] + r["math500"]["dev"]["trusted"] + r["receipts"]["dev"]["accepted"]
        return wrong, -cover
    ranked = sorted(res, key=lambda k: dev_score(res[k]))
    out = {"grid": res, "ranked_on_dev": [{"setting": k, "dev_trusted_wrong": dev_score(res[k])[0],
                                           "dev_coverage_sum": round(-dev_score(res[k])[1], 4)} for k in ranked]}
    (OUT / "result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["ranked_on_dev"], indent=1))


if __name__ == "__main__":
    main()
