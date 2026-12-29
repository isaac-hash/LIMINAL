"""Fit LIMINAL's calibration temperature for your own setting, from labelled examples.

Input: a JSONL file, one example per line: {"claims": [...as in a liminal/decide request...], "truth": {"<quantity>": <value>}}.
Output: the temperature (pass it as "temperature" in later liminal/decide requests) and the confidence threshold that
gives your target precision on these examples. Use a few hundred examples from the same kind of traffic you will send.

  python scripts/fit_temperature.py examples.jsonl [--model decide|decide-many] [--target 0.99]
"""
import argparse, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import liminal_api.decide as D

FILES = {"decide": ("decide_liminal.pt", "v1"), "decide-many": ("decide_many_liminal.pt", "v2")}


def same(a, b):
    try: return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError): return str(a) == str(b)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("examples"); ap.add_argument("--model", default="decide-many")
    ap.add_argument("--target", type=float, default=0.99); a = ap.parse_args()
    f, feats = FILES[a.model]
    eng = D.Engine(ROOT / "models" / "api" / f, features=feats, fit_batch=True)
    ex = [json.loads(l) for l in Path(a.examples).read_text().splitlines() if l.strip()]
    def run(T):
        out = []
        for e in ex:
            for d in eng.decide(D.DecideRequest(claims=e["claims"], temperature=T))["decisions"]:
                if d["quantity"] in e["truth"]:
                    t = e["truth"][d["quantity"]]
                    p = next((c["probability"] for c in d["candidates"] if same(c["value"], t)), 0.0)
                    here = any(same(c["value"], t) for c in d["candidates"])
                    out.append((d["confidence"], same(d["value"], t), p, len(d["candidates"]), here))
        return out
    best = None
    for T in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]:
        r = [x for x in run(T) if x[3] > 1 and x[4]]   # contested, truth among the candidates: the rest carry no signal
        nll = -sum(math.log(max(x[2], 1e-6)) for x in r) / max(1, len(r))
        if best is None or nll < best[1]: best = (T, nll)
    r = run(best[0]); thr = None
    for c in sorted({x[0] for x in r}):
        acc = [x[1] for x in r if x[0] >= c]
        if acc and sum(acc) / len(acc) >= a.target: thr = c; break
    cov = sum(x[0] >= thr for x in r) / len(r) if thr is not None else 0.0
    print(json.dumps({"model": f"liminal/{a.model}", "examples": len(ex), "decisions": len(r), "temperature": best[0],
                      "contested_nll": round(best[1], 4), "target_precision": a.target,
                      "confidence_threshold": thr, "accepted_share": round(cov, 4),
                      "note": "pass temperature in each request; accept answers with confidence >= threshold, review/escalate the rest"}, indent=1))


if __name__ == "__main__":
    main()
