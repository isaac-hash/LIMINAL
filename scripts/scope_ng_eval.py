"""Nigerian figures with and without scope tags (SUMMARY AL). Scope is added only where the source's own name says
what it counts: MSME survey edition; GDP base year / period. Other figures are unchanged (no scope)."""
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from liminal_api import decide as D  # noqa: E402

QSCOPE = {"msmes": {"survey": 2020}, "gdp_2024": {"base_year": 2019, "period": 2024}}


def claim_scope(fid, c):
    s = c["source"].lower()
    if fid == "msmes":
        m = re.search(r"(20\d\d) survey|nbs (20\d\d)|smedan (20\d\d)", s)
        y = next((g for g in (m.groups() if m else ()) if g), None)
        if "smedan/nbs report" in s or "msme survey 2024" in s:
            y = y or "2020"
        return {"survey": int(y)} if y else {}
    if fid == "gdp_2024":
        if "pre-rebasing" in s:
            return {"base_year": 2010}
        if "2014 rebasing" in s:
            return {"period": 2013}
    return {}


def run(eng, scoped):
    figs = json.loads((ROOT / "data/ng_figures/figures.json").read_text())["figures"]; rows = []
    for f in figs:
        random.Random(f"ngfig|{f['id']}").shuffle(f["claims"])
        for prefer in (False, True):
            q = {"id": f["id"], "prefer_recent": prefer and f["prefer_recent"]}
            if scoped and f["id"] in QSCOPE:
                q["scope"] = QSCOPE[f["id"]]
            claims = [{**c, "quantity": f["id"], **({"scope": claim_scope(f["id"], c)} if scoped and claim_scope(f["id"], c) else {})}
                      for c in f["claims"]]
            d = eng.decide(D.DecideRequest(quantities=[q], claims=claims))["decisions"][0]
            ok = d["value"] is not None and f["accept"][0] - 1e-9 <= d["value"] <= f["accept"][1] + 1e-9
            rows.append((f["id"], prefer, ok, d["trust"] == "trust", round(d["confidence"], 2), len(d.get("excluded", []))))
    return rows


if __name__ == "__main__":
    engs = {"decide": D.Engine(ROOT / "models/api/decide_liminal.pt"),
            "decide-2": D.Engine(ROOT / "models/api/decide2_liminal.pt", slots=160, quantities=48, max_factors=400,
                                 steps=(12, 3, 160), fit_batch=True)}
    out = {}
    for name, eng in engs.items():
        for scoped in (False, True):
            r = run(eng, scoped); key = f"{name} {'with scope' if scoped else 'no scope'}"
            out[key] = {"right": sum(x[2] for x in r), "n": len(r), "trust": sum(x[3] for x in r),
                        "trust_wrong": sum(x[3] and not x[2] for x in r),
                        "changed_rows": [x for x in r if x[0] in QSCOPE]}
            print(key, json.dumps({k: v for k, v in out[key].items() if k != "changed_rows"}), out[key]["changed_rows"], flush=True)
    (ROOT / "results" / "scope_ng.json").write_text(json.dumps(out, indent=1))
