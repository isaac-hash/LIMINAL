"""Tests for the accounts-payable demo. No LLM calls: documents are given as already-extracted figures, and the real
LIMINAL engine decides. Run from demos/accounts_payable:  python -m pytest -q tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ap import extract as X, reconcile as R  # noqa: E402


def doc(kind, lines, name=None, **kw):
    return {"doc_type": kind, "name": name or f"{kind}.pdf", "reference": kw.get("ref"), "stated_total": kw.get("total"),
            "register_total": kw.get("register"), "lines": [
                {"item": i, "qty": q, "price": p, "qty_means": m} for i, q, p, m in lines], "cost": 0.0}


CEMENT, RODS, SHEETS = "Dangote cement 50kg bags", "12mm iron rods (lengths)", "Aluminium roofing sheets"


def clean_docs():
    return [doc("po", [(CEMENT, 120, 11800, "ordered"), (RODS, 60, 9650, "ordered"), (SHEETS, 80, 8200, "ordered")]),
            doc("grn", [("Cement", 120, None, "delivered"), ("Iron rods 12mm", 60, None, "delivered"), ("Roofing sheets", 80, None, "delivered")]),
            doc("invoice", [(CEMENT, 120, 11800, "delivered"), (RODS, 60, 9650, "delivered"), (SHEETS, 80, 8200, "delivered")],
                total=120 * 11800 + 60 * 9650 + 80 * 8200),
            doc("register", [], register=260)]


def test_item_matching_handles_short_names():
    anchors = [CEMENT, RODS, SHEETS]
    assert R.match_item("cement bags", anchors) == CEMENT
    assert R.match_item("Iron rods 12mm", anchors) == RODS
    assert R.match_item("Roofing nails (kg)", anchors) is None


def test_clean_order_is_auto_approved_at_the_right_amount():
    rep = R.report(clean_docs())
    assert rep["lane"] == "auto-approve"
    assert rep["amount_to_pay"] == 120 * 11800 + 60 * 9650 + 80 * 8200
    assert rep["checks_used"], "the stock register total should be used as a sum check"


def test_purchase_order_quantity_is_never_a_delivered_quantity():
    docs = clean_docs()
    docs[1]["lines"][0]["qty"] = 95                      # GRN: 95 bags arrived
    docs[2]["lines"][0]["qty"] = 120                     # invoice bills the ordered 120
    docs[3]["register_total"] = 235
    docs.append(doc("waybill", [("cement bags", 95, None, "delivered")]))
    req, _ = R.build_request(docs)
    assert not any(c["source"].startswith("Purchase order") and c["quantity"].startswith("qty::") for c in req["claims"])
    rep = R.report(docs)
    cement = next(l for l in rep["lines"] if l["item"] == CEMENT)
    assert cement["qty"]["value"] == 95
    assert rep["amount_to_pay"] == 95 * 11800 + 60 * 9650 + 80 * 8200
    assert "Hold back" in rep["summary"]


def test_billed_item_not_on_order_goes_to_review():
    docs = clean_docs()
    docs[2]["lines"].append({"item": "Roofing nails (kg)", "qty": 20, "price": 2100, "qty_means": "delivered"})
    rep = R.report(docs)
    assert rep["lane"] == "review"
    assert any("not on the purchase order" in f for f in rep["flags"])


def test_line_with_no_delivery_record_is_held():
    docs = clean_docs()[:3]
    docs[1]["lines"] = docs[1]["lines"][:2]               # GRN misses the sheets
    docs[2]["lines"][2]["qty_means"] = "ordered"          # and the invoice only restates the order
    rep = R.report(docs)
    assert rep["lane"] == "review" and rep["amount_to_pay"] is None
    assert any("no delivery record" in f for f in rep["flags"])


def test_register_rows_are_a_total_not_items():
    docs = clean_docs()
    docs[3] = doc("register", [("Okafor & Sons", 260, None, "delivered")])   # reader put the CSV row in as a line
    rep = R.report(docs)
    assert rep["lane"] == "auto-approve" and not rep["flags"]
    assert rep["checks_used"] and rep["checks_used"][0]["value"] == 260


def test_parse_tolerates_fences_and_naira_strings():
    out = X.parse('```json\n{"doc_type":"invoice","stated_total":"N1,234,500","lines":[{"item":"Cement","qty":"40",'
                  '"price":"₦11,800","qty_means":"billed"}]}\n```')
    assert out["stated_total"] == 1234500 and out["lines"][0]["price"] == 11800 and out["lines"][0]["qty_means"] == "unknown"


def test_load_reads_text_pdf_and_csv(tmp_path):
    from reportlab.pdfgen import canvas
    p = tmp_path / "po.pdf"; c = canvas.Canvas(str(p)); c.drawString(50, 750, "PURCHASE ORDER PO-1 cement 120 bags at N11,800"); c.save()
    d = X.load("po.pdf", p.read_bytes(), "po")
    assert d.kind == "po" and "PURCHASE ORDER" in d.text and not d.images
    assert X.load("r.csv", b"units_received\n260\n").text.startswith("units_received")


# ---------- standard three-way match ----------
from ap import standard as S  # noqa: E402


def ln(sku, item, qty, price=None, **kw):
    d = {"sku": sku, "item": item, "qty": qty, "unit_price": price, "price": price, "line_total": qty * price if price else None,
         "qty_means": "unknown", "qty_ordered": None, "qty_received": None, "qty_accepted": None, "qty_rejected": None, "line_no": None}
    d.update(kw); return d


def packet(inv_qty=10, rec=10, inv_price=100.0, po_price=100.0, freight=0.0, terms="FOB Origin, Prepaid & Add", total=None, rejected=0):
    po = {"doc_type": "po", "number": "PO-1", "vendor_tax_id": "11-1", "shipping_terms": terms, "freight": 0.0,
          "lines": [ln("A-1", "Widget", 10, po_price), ln("B-2", "Gadget", 5, 50.0)], "total": 10 * po_price + 250}
    grn = {"doc_type": "grn", "number": "GRN-1", "lines": [ln("A-1", "Widget", rec, qty_received=rec, qty_accepted=rec - rejected,
                                                            qty_rejected=rejected), ln("B-2", "Gadget", 5, qty_received=5)]}
    sub = inv_qty * inv_price + 250
    inv = {"doc_type": "invoice", "number": "INV-9", "po_number": "PO-1", "vendor_tax_id": "11-1", "freight": freight,
           "lines": [ln("A-1", "Widget", inv_qty, inv_price), ln("B-2", "Gadget", 5, 50.0)], "subtotal": sub, "tax": 0.0,
           "total": total if total is not None else sub + freight}
    return [po, grn, inv]


def test_standard_verdicts():
    assert S.match(packet())["verdict"] == "APPROVED"
    assert S.match(packet(inv_qty=10, rec=7))["verdict"] == "HOLD_QUANTITY_VARIANCE"
    assert S.match(packet(inv_qty=7, rec=7))["verdict"] == "APPROVED_PARTIAL_DELIVERY"
    assert S.match(packet(inv_price=115.0))["verdict"] == "HOLD_PRICE_VARIANCE"
    assert S.match(packet(freight=11.0))["verdict"] == "APPROVED_WITHIN_TOLERANCE"
    assert S.match(packet(freight=300.0, terms="FOB Destination (Freight Included)"))["verdict"] == "HOLD_PRICE_VARIANCE"
    assert S.match(packet(total=9999.0))["verdict"] == "REJECT_INVOICE_MATH_ERROR"
    assert S.match(packet(rejected=2))["verdict"] == "HOLD_QUALITY_REJECTION"
    assert S.match(packet()[:1] + packet()[2:])["verdict"] == "HOLD_MISSING_RECEIPT"
    docs = packet(); docs[2]["po_number"] = "PO-77"
    assert S.match(docs)["verdict"] == "REJECT_DOCUMENT_MISMATCH"


def test_combine_clears_and_audits():
    from ap import app as A
    # rules hold a short delivery billed in full; LIMINAL, with the waybill agreeing with the receipt, clears it
    docs = clean_docs()
    docs[1]["lines"][0]["qty"] = 95; docs[2]["lines"][0]["qty"] = 120; docs[3]["register_total"] = 235
    docs.append(doc("waybill", [("cement bags", 95, None, "delivered")]))
    for d in docs:
        for l in d["lines"]:
            l.setdefault("unit_price", l["price"]); l.setdefault("sku", None); l.setdefault("line_total", None)
            for k in ("qty_received", "qty_accepted", "qty_rejected", "qty_ordered"):
                l.setdefault(k, None)
        d.setdefault("number", d.get("reference")); d.setdefault("total", d.get("stated_total"))
    std = S.match(docs)
    assert std["verdict"] == "HOLD_QUANTITY_VARIANCE"
    out = A.combine(std, R.report(docs), docs)
    assert out["decision"] == "pay" and out["by"] == "cleared by LIMINAL" and out["amount"] == 95 * 11800 + 60 * 9650 + 80 * 8200
