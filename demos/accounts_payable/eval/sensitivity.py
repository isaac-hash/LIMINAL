"""Same comparison as standard_vs_liminal.py, at several paperwork error levels, with perfect reading (documents'
figures used as extracted), so the result is about matching, not OCR. No API calls.

    python demos/accounts_payable/eval/sensitivity.py [N per level]

Levels scale every document's error rate and the share of lines with no goods-received entry. "study" is the
error level of the 150-order study; "typical" is tuned so the standard match blocks roughly the ~14% of invoices
that AP surveys report; "clean" is a well-run AP operation.
"""
from __future__ import annotations

import json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standard_vs_liminal as S  # noqa: E402

PM, D = S.PM, S.D
STUDY = {"po": 0.93, "grn": 0.95, "invoice": 0.85, "waybill": 0.70, "whatsapp": 0.60, "register": 0.95}
LEVELS = {"clean": (0.15, 0.01), "typical": (0.3, 0.03), "messy": (0.6, 0.08), "study": (1.0, 0.15)}


def make(n, err_scale, missing_grn, seed):
    rel = {k: 1 - (1 - v) * err_scale for k, v in STUDY.items()}
    rng = random.Random(seed); cases, have = [], {}
    for k in range(n):
        lines = []
        for name, lo, hi in rng.sample(PM.ITEMS, rng.randint(3, 4)):
            ordered = rng.randint(2, 40) * 5
            delivered = ordered if rng.random() < 0.55 else max(5, ordered - rng.randint(1, 6) * 5)
            lines.append({"item": name, "ordered": ordered, "delivered": delivered, "price": round(rng.uniform(lo, hi) / 50) * 50})

        def qerr(l):
            d = l["delivered"]
            return rng.choice([l["ordered"] if l["ordered"] != d else d + 10, max(1, d + rng.choice([-10, -5, 5, 10, 20])),
                               int(str(d)[::-1]) if d >= 10 and not str(d).endswith("0") and str(d)[::-1] != str(d) else d + 5])

        def perr(l):
            return round(l["price"] * rng.choice([1.08, 1.12, 1.15, 0.9, 1.2]) / 50) * 50

        def m(doc, good, bad):
            return good if rng.random() < rel[doc] else bad
        cid = f"s{k:04d}"; docs = {x: [] for x in ("po", "grn", "invoice", "waybill", "whatsapp")}
        for l in lines:
            docs["po"].append({"item": l["item"], "qty": l["ordered"], "qty_means": "ordered", "price": m("po", l["price"], perr(l))})
            if rng.random() >= missing_grn:
                docs["grn"].append({"item": l["item"], "qty": m("grn", l["delivered"], qerr(l)), "qty_means": "delivered"})
            docs["invoice"].append({"item": l["item"], "qty": m("invoice", l["delivered"], qerr(l)), "qty_means": "delivered",
                                    "price": m("invoice", l["price"], perr(l))})
            if rng.random() < 0.8:
                docs["waybill"].append({"item": l["item"], "qty": m("waybill", l["delivered"], qerr(l)), "qty_means": "delivered"})
            if rng.random() < 0.5:
                docs["whatsapp"].append({"item": l["item"], "qty": m("whatsapp", l["delivered"], qerr(l)), "qty_means": "delivered",
                                         "price": m("whatsapp", l["price"], perr(l))})
        units = sum(l["delivered"] for l in lines)
        reg = units if rng.random() < rel["register"] else units + rng.choice([-10, 5, 10, 15])
        for kind, ls in docs.items():
            have[f"ex|{cid}|{kind}"] = {"text": json.dumps({"lines": ls}), "cost": 0.0}
        cases.append({"id": cid, "lines": lines, "register": reg, "truth": sum(l["delivered"] * l["price"] for l in lines)})
    return cases, have, rel


def run(n):
    eng = D.Engine(S.ROOT / "models" / "api" / "decide_liminal.pt"); out = {}
    for name, (scale, miss) in LEVELS.items():
        cases, have, rel = make(n, scale, miss, seed=11)
        PM.REL.update(rel)                       # LIMINAL is told the same document reliabilities
        ok = lambda v, c: v is not None and abs(v - c["truth"]) < 1
        r = {k: {"auto": 0, "wrong": 0, "touch": 0} for k in "ABCD"}
        cleared = blocked = 0
        for c in cases:
            st, amt, _ = S.standard(c, have)
            lam, trust = S.liminal(c, have, eng)
            lim_pay = lam if (lam is not None and trust) else None
            audit_ok = st == "pay" and lam is not None and trust and abs(lam - amt) < 1
            blocked += st == "blocked"; cleared += st == "blocked" and lim_pay is not None
            for arm, paid in (("A", amt), ("B", amt if st == "pay" else lim_pay), ("C", amt if audit_ok else None),
                              ("D", (amt if audit_ok else None) if st == "pay" else lim_pay)):
                if paid is None:
                    r[arm]["touch"] += 1
                else:
                    r[arm]["auto"] += 1; r[arm]["wrong"] += not ok(paid, c)
        out[name] = {"n": n, "standard_exception_rate": round(blocked / n, 3), "liminal_cleared_of_blocked": round(cleared / max(1, blocked), 3),
                     **{arm: {"touchless": round(v["auto"] / n, 3), "wrong_payments_per_1000": round(1000 * v["wrong"] / n, 1),
                              "clerk_touches_per_1000": round(1000 * v["touch"] / n)} for arm, v in r.items()}}
        print(name, json.dumps(out[name]), flush=True)
    PM.REL.update(STUDY)
    dest = S.ROOT / "results" / "ap_standard_vs_liminal"; dest.mkdir(parents=True, exist_ok=True)
    (dest / "sensitivity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
