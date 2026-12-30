"""Record-level trust and the cheapest safe team on the CORD receipts (SUMMARY BQ).

1. Teams: every 2- and 3-reader team from the five best readers (2 text, 3 image), plus the BP teams.
2. Record trust: one accept/review decision per receipt, fitted on dev, scored once on test:
   - field rule (BK/BP): accept when every field is `trust`;
   - min rule: accept when the lowest field confidence >= a threshold chosen on dev (dev precision >= 0.99);
   - record model: logistic regression on receipt features (lowest / mean field confidence, number of fields, whether
     the picked figures add up, lowest share of readers agreeing exactly with a pick), threshold chosen the same way.
-> results/receipts/record_trust.json"""
import itertools, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import receipts_eval as E, receipts_collect as R, receipts_vision_collect as RV, receipts_multireader as MR
import liminal_api.decide as D

TEXT, VIS, OCR = MR.TEXT, MR.VIS, MR.OCR


def load():
    B = json.loads((E.OUT / "cache_bundle.json").read_text()); rows = E.load()
    for r in rows:
        r["rcost"] = {m: B[f"{m.replace('/', '_')}__{r['id']}"]["cost"] for m in TEXT}
        for rd in VIS + OCR:
            k = f"{rd.replace('/', '_').replace(':', '-')}__{r['id']}"
            r["ex"][rd] = E.parse(B[k]["text"]); r["rcost"][rd] = B[k]["cost"]
    return rows


def run(rows, team, rel, eng, group=None):
    """per receipt: picks, field confidences/trust, features"""
    R.AGENTS = list(team); E.GROUP.clear(); E.GROUP.update(group or {})
    out = {}
    for r in rows:
        req = E.request(r, rel, {}, False)
        if req is None:
            out[r["id"]] = None; continue
        ds = eng.decide(req)["decisions"]
        p = {d["quantity"]: int(round(d["value"])) for d in ds if d.get("value") is not None}
        conf = [d["confidence"] for d in ds]; tr = [d["trust"] for d in ds]
        agree = [sum(E.val(r["ex"][m], d["quantity"]) == p.get(d["quantity"]) for m in team) / len(team) for d in ds]
        picks = {f: p.get(f) for f in R.FIELDS}
        out[r["id"]] = {"p": p, "all_trust": all(t == "trust" for t in tr),
                        "x": [min(conf), sum(conf) / len(conf), len(ds) / 7, float(E.adds_up(picks)), min(agree)]}
    E.GROUP.clear(); R.AGENTS = TEXT
    return out


def right(r, o):
    return o is not None and all(o["p"].get(f) == v for f, v in r["gold"].items())


def fit_logit(X, y, l2=1.0, it=2000):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= 0.5 * g
    return w


def score_fn(w):
    return lambda x: 1 / (1 + math.exp(-(w[0] + np.dot(w[1:], x))))


def pick_thr(dev_scores, target=0.99):
    """lowest threshold whose accepted dev receipts are >= target right (else accept nothing)"""
    for t in sorted({s for s, _ in dev_scores}):
        acc = [ok for s, ok in dev_scores if s >= t]
        if acc and sum(acc) / len(acc) >= target:
            return t
    return 2.0


def gate(rows, outs, accept):
    a = [r for r in rows if outs[r["id"]] is not None and accept(outs[r["id"]])]
    return {"accepted": round(len(a) / len(rows), 4), "wrong": sum(not right(r, outs[r["id"]]) for r in a)}


def main():
    rows = load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    ALL = TEXT + VIS + OCR
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in R.FIELDS} for m in ALL}
    eng = D.Engine(ROOT / "models/api/decide_combined_liminal.pt", features="v2", slots=160, quantities=48, max_factors=400,
                   steps=(12, 3, 160), fit_batch=True)
    pool = [TEXT[3], TEXT[1], VIS[1], VIS[2], VIS[0]]           # DeepSeek & Mistral text; DeepSeek, Hy4, Gemma image
    teams = {" + ".join(MR.short(m) for m in t): (list(t), None) for k in (2, 3) for t in itertools.combinations(pool, k)}
    route = {m: ("text-input" if m in TEXT else "image" if m in VIS else "ocr") for m in ALL}
    teams["all nine, group = input route"] = (ALL, route); teams["all nine"] = (ALL, None); teams["5 text"] = (TEXT, None)
    res = {}
    for name, (team, grp) in teams.items():
        od, ot = run(dev, team, rel, eng, grp), run(test, team, rel, eng, grp)
        Xd = np.array([od[r["id"]]["x"] for r in dev if od[r["id"]]]); yd = np.array([right(r, od[r["id"]]) for r in dev if od[r["id"]]], float)
        w = fit_logit(Xd, yd); sf = score_fn(w)
        t_min = pick_thr([(od[r["id"]]["x"][0], right(r, od[r["id"]])) for r in dev if od[r["id"]]])
        t_mod = pick_thr([(sf(od[r["id"]]["x"]), right(r, od[r["id"]])) for r in dev if od[r["id"]]])
        res[name] = {"cost_per_1k": round(1000 * sum(sum(r["rcost"][m] for m in team) for r in test) / len(test), 3),
                     "fully_right": round(sum(right(r, ot[r["id"]]) for r in test) / len(test), 4),
                     "field_rule": gate(test, ot, lambda o: o["all_trust"]),
                     "min_rule": {"threshold": round(t_min, 4), **gate(test, ot, lambda o: o["x"][0] >= t_min)},
                     "record_model": {"threshold": round(t_mod, 4), **gate(test, ot, lambda o: sf(o["x"]) >= t_mod)}}
        print(name, json.dumps(res[name]), flush=True)
    (E.OUT / "record_trust.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
