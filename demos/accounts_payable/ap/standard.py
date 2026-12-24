"""Standard three-way match, the way ERP / AP software does it (SAP MIRO, Oracle Payables, Dynamics 365, Coupa).

Input: extracted documents (extract.parse format). Only the purchase order, goods-received note(s) and invoice(s)
are used; other paperwork is ignored by the rules. Output: a verdict with reason codes, line-by-line comparison and
the amount the rules would release.

Checks, in the usual order of precedence (the first that fails decides the verdict; all failures are listed):
  REJECT_DOCUMENT_MISMATCH   invoice cites another PO, or vendor (tax ID / name) differs from the PO
  REJECT_DUPLICATE_INVOICE   two invoices bill the same order and amount
  HOLD_MISSING_RECEIPT       no goods-received note
  REJECT_INVOICE_MATH_ERROR  qty x price != line total, lines != subtotal, or subtotal + tax + freight != total
  HOLD_UNORDERED_ITEM        invoice line not on the PO
  HOLD_QUALITY_REJECTION     invoice bills units the receipt rejected
  HOLD_QUANTITY_VARIANCE     invoice qty above received qty, or above ordered qty
  HOLD_PRICE_VARIANCE        unit price above PO beyond tolerance, or freight not allowed / above tolerance
  APPROVED_PARTIAL_DELIVERY  invoice bills exactly a partial receipt
  APPROVED_WITHIN_TOLERANCE  small freight / price variance inside policy
  APPROVED
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .reconcile import match_item, _similar


@dataclass
class Policy:
    freight_tolerance: float = 15.0      # currency units
    total_tolerance_pct: float = 1.0     # % of PO total
    price_tolerance_pct: float = 1.0     # per unit price
    math_tolerance: float = 0.05         # rounding allowed in arithmetic checks
    allow_partial: bool = True
    require_receipt: bool = True


ORDER = ["REJECT_DOCUMENT_MISMATCH", "REJECT_DUPLICATE_INVOICE", "HOLD_MISSING_RECEIPT", "REJECT_INVOICE_MATH_ERROR",
         "HOLD_UNORDERED_ITEM", "HOLD_QUALITY_REJECTION", "HOLD_QUANTITY_VARIANCE", "HOLD_PRICE_VARIANCE"]
APPROVE = ("APPROVED", "APPROVED_PARTIAL_DELIVERY", "APPROVED_WITHIN_TOLERANCE")


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _key(line):
    return _norm(line.get("sku")) or None


def _match(line, candidates):
    """Match an invoice/receipt line to a PO line: SKU first, then description."""
    k = _key(line)
    if k:
        for c in candidates:
            if _key(c) == k:
                return c
        for c in candidates:   # one misread character in a code (scans): accept if the description agrees too
            ck = _key(c)
            if ck and len(ck) == len(k) and sum(a != b for a, b in zip(ck, k)) == 1 and _similar(line["item"], c["item"]) >= 0.5:
                return c
    names = [c["item"] for c in candidates]
    m = match_item(line["item"], names)
    return next((c for c in candidates if c["item"] == m), None) if m else None


def _close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


def match(docs: list[dict], policy: Policy | None = None) -> dict:
    P = policy or Policy()
    pos = [d for d in docs if d["doc_type"] == "po"]
    grns = [d for d in docs if d["doc_type"] == "grn"]
    invs = [d for d in docs if d["doc_type"] == "invoice"]
    issues: list[tuple[str, str]] = []
    if not pos or not invs:
        return {"verdict": "HOLD_INCOMPLETE", "issues": [("HOLD_INCOMPLETE", "Need at least a purchase order and an invoice.")],
                "lines": [], "amount_released": None}
    po, inv = pos[0], invs[0]

    # document identity
    if inv.get("po_number") and po.get("number") and _norm(inv["po_number"]) != _norm(po["number"]):
        issues.append(("REJECT_DOCUMENT_MISMATCH", f"Invoice cites {inv['po_number']}, not {po['number']}."))
    if inv.get("vendor_tax_id") and po.get("vendor_tax_id") and _norm(inv["vendor_tax_id"]) != _norm(po["vendor_tax_id"]):
        issues.append(("REJECT_DOCUMENT_MISMATCH", f"Vendor tax ID {inv['vendor_tax_id']} differs from the PO's {po['vendor_tax_id']}."))
    elif inv.get("vendor_name") and po.get("vendor_name") and _similar(inv["vendor_name"], po["vendor_name"]) < 0.45:
        issues.append(("REJECT_DOCUMENT_MISMATCH", f"Invoice vendor '{inv['vendor_name']}' is not the PO vendor '{po['vendor_name']}'."))

    # duplicates
    if len(invs) > 1:
        a, b = invs[0], invs[1]
        if _close(a.get("total"), b.get("total"), 0.5) or (a.get("number") and b.get("number") and
                                                           _norm(b["number"]).startswith(_norm(a["number"])[:8])):
            issues.append(("REJECT_DUPLICATE_INVOICE", f"Invoices {a.get('number')} and {b.get('number')} bill the same order."))

    if P.require_receipt and not grns:
        issues.append(("HOLD_MISSING_RECEIPT", "No goods-received note confirms delivery."))
    grn = grns[0] if grns else None

    # invoice arithmetic
    lt_sum = 0.0; lt_complete = True
    for l in inv["lines"]:
        if l["qty"] is not None and l["unit_price"] is not None and l["line_total"] is not None:
            if abs(l["qty"] * l["unit_price"] - l["line_total"]) > P.math_tolerance + 0.0005 * abs(l["line_total"]):
                issues.append(("REJECT_INVOICE_MATH_ERROR", f"{l['item']}: {l['qty']:g} x {l['unit_price']:,.2f} != {l['line_total']:,.2f}."))
        if l["line_total"] is None:
            lt_complete = False
        else:
            lt_sum += l["line_total"]
    if lt_complete and inv["lines"] and inv.get("subtotal") is not None and abs(lt_sum - inv["subtotal"]) > 0.5:
        issues.append(("REJECT_INVOICE_MATH_ERROR", f"Lines add to {lt_sum:,.2f}, subtotal says {inv['subtotal']:,.2f}."))
    if inv.get("subtotal") is not None and inv.get("total") is not None:
        calc = inv["subtotal"] + (inv.get("tax") or 0) + (inv.get("freight") or 0)
        if abs(calc - inv["total"]) > 0.5:
            issues.append(("REJECT_INVOICE_MATH_ERROR", f"Subtotal + tax + freight = {calc:,.2f}, total says {inv['total']:,.2f}."))

    # line by line
    rows, partial, small_var, released = [], False, False, 0.0
    for l in inv["lines"]:
        p = _match(l, po["lines"])
        g = _match(l, grn["lines"]) if grn else None
        row = {"item": l["item"], "sku": l.get("sku"), "billed": l["qty"], "billed_price": l["unit_price"],
               "ordered": p and p["qty"], "po_price": p and p["unit_price"],
               "received": g and (g["qty_received"] if g["qty_received"] is not None else g["qty"]),
               "accepted": g and g["qty_accepted"], "rejected": g and g["qty_rejected"]}
        rows.append(row)
        if p is None:
            issues.append(("HOLD_UNORDERED_ITEM", f"{l['item']} is billed but not on the purchase order.")); continue
        q, rec = l["qty"], row["received"]
        acc = row["accepted"] if row["accepted"] is not None else (rec - row["rejected"] if rec is not None and row["rejected"] else None)
        if grn is not None and g is None:
            issues.append(("HOLD_QUANTITY_VARIANCE", f"{l['item']}: no receipt line."))
        if q is not None and acc is not None and rec is not None and acc < rec and q > acc:
            issues.append(("HOLD_QUALITY_REJECTION", f"{l['item']}: billed {q:g}, but only {acc:g} of {rec:g} passed inspection."))
        elif q is not None and rec is not None and q > rec:
            issues.append(("HOLD_QUANTITY_VARIANCE", f"{l['item']}: billed {q:g}, received {rec:g}."))
        if q is not None and p["qty"] is not None and q > p["qty"]:
            issues.append(("HOLD_QUANTITY_VARIANCE", f"{l['item']}: billed {q:g}, ordered {p['qty']:g}."))
        if q is not None and p["qty"] is not None and q < p["qty"] and rec is not None and q == rec:
            partial = True
        if l["unit_price"] is not None and p["unit_price"]:
            gap = l["unit_price"] - p["unit_price"]
            if gap > p["unit_price"] * P.price_tolerance_pct / 100:
                issues.append(("HOLD_PRICE_VARIANCE", f"{l['item']}: invoice price {l['unit_price']:,.2f} vs PO {p['unit_price']:,.2f}."))
            elif gap > 0.005:
                small_var = True
        okq = min(x for x in (q, rec, acc, p["qty"]) if x is not None) if q is not None else 0
        released += okq * min(x for x in (l["unit_price"], p["unit_price"]) if x is not None) if (l["unit_price"] or p["unit_price"]) else 0

    # freight
    inv_f, po_f = inv.get("freight") or 0.0, po.get("freight") or 0.0
    terms = (po.get("shipping_terms") or "").lower()
    extra = inv_f - (0.0 if ("destination" in terms or "included" in terms) else po_f)
    po_total = po.get("total") or po.get("subtotal") or 0.0
    if extra > 0.005:
        if extra <= P.freight_tolerance and (not po_total or extra <= po_total * P.total_tolerance_pct / 100):
            small_var = True
        else:
            issues.append(("HOLD_PRICE_VARIANCE", f"Freight/surcharge {inv_f:,.2f} not allowed by the PO ({po.get('shipping_terms') or 'terms not stated'}, PO freight {po_f:,.2f})."))

    codes = {c for c, _ in issues}
    verdict = next((c for c in ORDER if c in codes), None)
    if verdict is None:
        verdict = "APPROVED_PARTIAL_DELIVERY" if (partial and P.allow_partial) else ("APPROVED_WITHIN_TOLERANCE" if small_var else "APPROVED")
    return {"verdict": verdict, "issues": issues, "lines": rows,
            "amount_released": inv.get("total") if verdict in APPROVE else None,
            "suggested_short_pay_subtotal": round(released, 2)}
