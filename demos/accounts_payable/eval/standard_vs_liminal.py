"""Does LIMINAL improve an accounts-payable pipeline built the normal way?

    python demos/accounts_payable/eval/standard_vs_liminal.py        (from the LIMINAL folder; no API calls)

Data: the 150 orders of the three-way-match study (SUMMARY.md section AC, results/procurement/), with the DeepSeek
extractions already paid for. Every arm sees the same extracted figures.

Arms
  A  Standard three-way match, as ERP/AP software does it (SAP MIRO, Oracle, Coupa): only PO, goods-received note
     and invoice. Per invoice line: must be on the PO (else NOT_ON_PO), must have a receipt (else NO_RECEIPT),
     invoice qty <= received qty (else QTY_OVER_RECEIPT), invoice price within 2% of PO price (else PRICE_VARIANCE).
     No exception -> pay the invoice automatically. Any exception -> blocked, a clerk resolves it.
  B  A, then LIMINAL on blocked invoices only: it weighs every document (incl. waybill, supplier WhatsApp, stock
     register). If it labels every figure trust, pay its amount; otherwise the clerk.
  C  A, plus LIMINAL as an audit on invoices A would pay: if LIMINAL's amount differs or any figure is check, hold
     for the clerk.
  D  B and C together.
  E  DeepSeek alone (reasoning, all documents), the "AI agent" approach: pays its own answer, no signal for review.
Clerks are assumed to resolve what they see correctly (optimistic for every arm equally); what differs is how many
invoices they must touch and how many wrong payments go out unseen.
"""
from __future__ import annotations

import json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import procurement_match as PM  # noqa: E402
from liminal_api import decide as D  # noqa: E402

PRICE_TOL = 0.02


def extracted(case, have, kind):
    g = have.get(f"ex|{case['id']}|{kind}")
    if not g:
        return None
    try:
        js = json.loads(PM.re.sub(r"^```(?:json)?|```$", "", g["text"].strip(), flags=PM.re.M))
    except json.JSONDecodeError:
        return None
    items = [l["item"] for l in case["lines"]]
    out = {}
    for l in js.get("lines") or []:
        it = PM.match_item(l.get("item"), items)
        if it is None:
            out.setdefault("_unmatched", []).append(l)
            continue
        out[it] = {"qty": _f(l.get("qty")), "price": _f(l.get("price"))}
    return out


def _f(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def standard(case, have):
    """Returns (status, amount or None, reasons)."""
    po, grn, inv = (extracted(case, have, k) for k in ("po", "grn", "invoice"))
    if inv is None or po is None:
        return "blocked", None, ["UNREADABLE"]
    reasons, amount = [], 0.0
    if inv.get("_unmatched"):
        reasons.append("NOT_ON_PO")
    for item, l in inv.items():
        if item == "_unmatched":
            continue
        p, g = po.get(item), (grn or {}).get(item)
        if p is None:
            reasons.append("NOT_ON_PO"); continue
        if l["qty"] is None or l["price"] is None:
            reasons.append("UNREADABLE"); continue
        if g is None or g["qty"] is None:
            reasons.append("NO_RECEIPT")
        elif l["qty"] > g["qty"]:
            reasons.append("QTY_OVER_RECEIPT")
        if p["price"] is None or abs(l["price"] - p["price"]) > PRICE_TOL * p["price"]:
            reasons.append("PRICE_VARIANCE")
        amount += l["qty"] * l["price"]
    return ("blocked", None, sorted(set(reasons))) if reasons else ("pay", amount, [])


def liminal(case, have, eng):
    cl = PM.claims_for(case, have)
    if not cl:
        return None, False
    qs = sorted({x["quantity"] for x in cl}); qty = [q for q in qs if q.startswith("qty::")]
    req = {"claims": cl, "quantities": [{"id": q, "tolerance": 0.001} for q in qs],
           "checks": [{"kind": "sum", "quantities": qty, "value": case["register"], "source": "stock register",
                       "reliability": PM.REL["register"]}] if 2 <= len(qty) <= 4 else []}
    out = eng.decide(D.DecideRequest(**req))
    picks = {d["quantity"]: d["value"] for d in out["decisions"]}
    return PM.amount_from(picks, case), all(d["trust"] == "trust" for d in out["decisions"])


def main():
    cases = pickle.loads((PM.OUT / "cases.pkl").read_bytes()); have = PM.done()
    eng = D.Engine(ROOT / "models" / "api" / "decide_liminal.pt")
    ok = lambda v, c: v is not None and abs(v - c["truth"]) < 1
    arms = {k: {"auto": 0, "auto_right": 0, "touch": 0, "wrong": 0, "over": 0.0, "under": 0.0}
            for k in ("A standard", "B +LIMINAL clears exceptions", "C +LIMINAL audits payments", "D +LIMINAL both", "E DeepSeek alone")}
    reasons, rows = {}, []

    def tally(arm, paid, c):
        a = arms[arm]
        if paid is None:
            a["touch"] += 1; return
        a["auto"] += 1
        if ok(paid, c):
            a["auto_right"] += 1
        else:
            a["wrong"] += 1
            if paid > c["truth"]:
                a["over"] += paid - c["truth"]
            else:
                a["under"] += c["truth"] - paid
    for c in cases:
        st, amt, why = standard(c, have)
        for r in why:
            reasons[r] = reasons.get(r, 0) + 1
        lam, trust = liminal(c, have, eng)
        lim_pay = lam if (lam is not None and trust) else None
        tally("A standard", amt, c)
        tally("B +LIMINAL clears exceptions", amt if st == "pay" else lim_pay, c)
        audit_ok = st == "pay" and lam is not None and trust and abs(lam - amt) < 1
        tally("C +LIMINAL audits payments", amt if audit_ok else None, c)
        tally("D +LIMINAL both", (amt if audit_ok else None) if st == "pay" else lim_pay, c)
        g = have.get(f"alone|{c['id']}")
        tally("E DeepSeek alone", PM.parse_amount(g["text"]) if g else None, c)
        rows.append({"id": c["id"], "standard": st, "reasons": why, "standard_right": ok(amt, c) if st == "pay" else None,
                     "liminal_amount_right": ok(lam, c), "liminal_trust": trust})
    n = len(cases)
    blocked = [r for r in rows if r["standard"] == "blocked"]
    table = {"n": n, "standard_exception_reasons": reasons,
             "standard_blocked": len(blocked),
             "liminal_on_blocked": {"all_trust": sum(r["liminal_trust"] for r in blocked),
                                    "all_trust_and_right": sum(r["liminal_trust"] and r["liminal_amount_right"] for r in blocked)},
             "arms": {k: {**v, "auto_share": round(v["auto"] / n, 3), "over": round(v["over"]), "under": round(v["under"]),
                          "final_right_if_clerks_right": round((v["auto_right"] + v["touch"]) / n, 3)} for k, v in arms.items()}}
    out = ROOT / "results" / "ap_standard_vs_liminal"; out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(table, indent=1)); (out / "rows.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
