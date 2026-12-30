"""The API's record verdict on the CORD receipts (SUMMARY BS). No API calls; served default model.

For each team (BQ's 2- and 3-reader teams, single readers, all nine), with group = input route (the setting the
handoff recommends for pilots) and = each reader, and with the readers' own arithmetic sent as checks:
  field rule          every field 'trust' (BK/BP/BQ)
  field + adds up     ... and the picked figures add up (receipt arithmetic, BQ)
  record verdict      the API's `record.trust` (every field trusted, sent checks hold, >= 2 independent sources per pick)
Accepted share and wrong receipts among accepted, dev and test.  -> results/receipts/record_verdict.json"""
import itertools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import receipts_eval as E, receipts_collect as R, receipts_multireader as MR, receipts_record_trust as RT
import liminal_api.decide as D

MIN_FIELD = int(sys.argv[1]) if len(sys.argv) > 1 else D.MIN_INDEPENDENT


def main():
    rows = RT.load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    TEXT, VIS, OCR = MR.TEXT, MR.VIS, MR.OCR; ALL = TEXT + VIS + OCR
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in R.FIELDS} for m in ALL}
    eng = D.Engine(ROOT / "models/api/decide_combined_liminal.pt", features="v2", slots=160, quantities=48, max_factors=400,
                   steps=(12, 3, 160), fit_batch=True)
    pool = [TEXT[3], TEXT[1], VIS[1], VIS[2], VIS[0]]
    teams = {" + ".join(MR.short(m) for m in t): list(t) for k in (1, 2, 3) for t in itertools.combinations(pool, k)}
    teams["all nine"] = ALL
    route = {m: ("text-input" if m in TEXT else "image" if m in VIS else "ocr") for m in ALL}
    reader = {m: MR.short(m) for m in ALL}

    def run(rs, team, grp):
        R.AGENTS = list(team); E.GROUP.clear(); E.GROUP.update(grp)
        acc = {"field rule": [0, 0], "field + adds up": [0, 0], "record verdict": [0, 0]}; right_all = 0
        for r in rs:
            req = E.request(r, rel, {}, True)
            if req is None:
                continue
            req.min_independent = MIN_FIELD
            out = eng.decide(req); ds = out["decisions"]
            p = {d["quantity"]: int(round(d["value"])) for d in ds if d.get("value") is not None}
            ok = all(p.get(f) == v for f, v in r["gold"].items()); right_all += ok
            field = all(d["trust"] == "trust" for d in ds)
            for k, a in (("field rule", field), ("field + adds up", field and E.adds_up({f: p.get(f) for f in R.FIELDS})),
                         ("record verdict", out["record"]["trust"] == "trust")):
                if a:
                    acc[k][0] += 1; acc[k][1] += not ok
        E.GROUP.clear(); R.AGENTS = TEXT
        return {"fully_right": round(right_all / len(rs), 4),
                **{k: {"accepted": round(a / len(rs), 4), "wrong": w} for k, (a, w) in acc.items()}}

    res = {"min_independent_per_field": MIN_FIELD}
    for name, team in teams.items():
        for gname, grp in (("route", route), ("reader", reader)):
            key = f"{name} | group={gname}"
            res[key] = {"team_size": len(team), "dev": run(dev, team, grp), "test": run(test, team, grp)}
            print(key, json.dumps(res[key]), flush=True)
    (E.OUT / "record_verdict.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
