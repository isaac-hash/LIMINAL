"""Turn extracted documents into LIMINAL claims, let LIMINAL decide each figure, then work out what to pay.

Payment rule (three-way match): pay for the quantity actually DELIVERED at the AGREED unit price.
  - quantities come from delivery records (goods-received note, waybill, stock register) and the invoice's billed
    quantity; a purchase order's quantity is what was ORDERED, so it is never used as a delivered quantity;
  - prices come from the purchase order, the invoice and any supplier message.
LIMINAL picks the value to believe for every figure and labels it trust or check. An order goes to the auto-approve
lane only if every figure is labelled trust and nothing else looks wrong.
"""
from __future__ import annotations

import difflib, json, os, re, urllib.request
from pathlib import Path

# How often each kind of document is right per figure. Defaults from our three-way-match study (results AC); a real
# deployment should measure its own from past audits and set them here.
RELIABILITY = {"grn": 0.95, "register": 0.95, "po": 0.93, "invoice": 0.85, "waybill": 0.70, "whatsapp": 0.60,
               "other": 0.50}
LABEL = {"po": "Purchase order", "grn": "Goods-received note", "invoice": "Supplier invoice",
         "waybill": "Driver's waybill", "whatsapp": "Supplier message", "register": "Stock register", "other": "Other"}
STOP = {"of", "the", "and", "x", "kg", "pcs", "pc", "no", "nos", "bag", "bags", "units", "unit", "lengths", "rolls",
        "cartons", "sheets", "l", "mm", "inch", "in"}
REPO = Path(__file__).resolve().parents[3]


# ---------- item matching: documents name the same item differently ----------
def _tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+|\d+", name.lower()) if t not in STOP and len(t) > 1}


def _similar(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    contain = len(ta & tb) / min(len(ta), len(tb))
    return 0.7 * contain + 0.3 * difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def match_item(name: str, anchors: list[str], threshold: float = 0.5) -> str | None:
    scored = sorted(((_similar(name, a), a) for a in anchors), reverse=True)
    if not scored or scored[0][0] < threshold:
        return None
    if len(scored) > 1 and scored[1][0] >= scored[0][0] - 0.05 and scored[1][0] >= threshold:
        return None          # ambiguous: two items fit equally well; better flagged than guessed
    return scored[0][1]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]


# ---------- claims ----------
def build_request(docs: list[dict], reliability: dict | None = None) -> tuple[dict, dict]:
    """docs: outputs of extract.extract(). Returns (decide request, context for the report)."""
    rel = {**RELIABILITY, **(reliability or {})}
    by_kind = {}
    for d in docs:
        by_kind.setdefault(d["doc_type"], []).append(d)
    anchor_docs = by_kind.get("po") or by_kind.get("invoice") or docs
    anchors: list[str] = []
    for d in anchor_docs:
        for l in d["lines"]:
            if not match_item(l["item"], anchors, 0.8):
                anchors.append(l["item"])
    claims, unmatched, not_ordered = [], [], []
    for d in by_kind.get("register", []):   # a register only gives total units received; its rows are not items
        if d.get("register_total") is None:
            qs = [l["qty"] for l in d["lines"] if l.get("qty") is not None]
            d["register_total"] = sum(qs) if qs else None
    for d in docs:
        if d["doc_type"] == "register":
            continue
        kind, src = d["doc_type"], f"{LABEL[d['doc_type']]} {d.get('reference') or d['name']}".strip()
        for l in d["lines"]:
            item = match_item(l["item"], anchors)
            if item is None:
                if kind != "po" and l.get("qty"):
                    # something billed or delivered that the order does not list
                    (not_ordered if by_kind.get("po") else unmatched).append({"doc": src, "item": l["item"], "qty": l["qty"], "price": l["price"]})
                continue
            s = slug(item)
            delivered = kind in ("grn", "waybill", "register") or (kind in ("invoice", "whatsapp", "other") and l["qty_means"] != "ordered")
            if l["qty"] is not None and kind != "po" and delivered:
                claims.append({"quantity": f"qty::{s}", "value": l["qty"], "source": src, "reliability": rel[kind],
                               "evidence_id": d["name"]})
            if l["price"] is not None and kind not in ("grn", "register"):
                claims.append({"quantity": f"price::{s}", "value": l["price"], "source": src, "reliability": rel[kind],
                               "evidence_id": d["name"]})
    qty_ids = [f"qty::{slug(a)}" for a in anchors if any(c["quantity"] == f"qty::{slug(a)}" for c in claims)]
    checks, notes = [], []
    for d in by_kind.get("register", []) + [x for x in docs if x["doc_type"] != "register" and x.get("register_total")]:
        total = d.get("register_total")
        if total is None:
            continue
        if 2 <= len(qty_ids) <= 4 and len(qty_ids) == len(anchors):
            checks.append({"kind": "sum", "quantities": qty_ids, "value": total, "tolerance": 0.0005,
                           "source": f"{LABEL[d['doc_type']]} {d.get('reference') or d['name']} (units received)",
                           "reliability": rel["register"]})
        else:
            notes.append(f"Stock register total ({total:,.0f} units) not used as a check: it needs 2-4 lines, each with a delivery record.")
        break
    quantities = []
    for a in anchors:
        quantities += [{"id": f"qty::{slug(a)}", "label": f"{a}: quantity delivered", "tolerance": 0.001},
                       {"id": f"price::{slug(a)}", "label": f"{a}: agreed unit price", "tolerance": 0.001}]
    present = {c["quantity"] for c in claims}
    req = {"quantities": [q for q in quantities if q["id"] in present], "claims": claims, "checks": checks}
    ctx = {"anchors": anchors, "unmatched": unmatched, "not_ordered": not_ordered, "notes": notes, "docs": docs,
           "invoice_total": next((d["stated_total"] for d in by_kind.get("invoice", []) if d.get("stated_total")), None)}
    return req, ctx


# ---------- LIMINAL ----------
_engine = None


def decide(req: dict) -> dict:
    """Call LIMINAL: over HTTP if LIMINAL_BASE_URL is set (as a customer would), else the local engine."""
    base = os.environ.get("LIMINAL_BASE_URL")
    if base:
        body = {"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(req)}]}
        r = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json",
                                            "Authorization": f"Bearer {os.environ.get('LIMINAL_API_KEY', 'local-test-key')}"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            out = json.loads(resp.read())
        return out.get("liminal") or json.loads(out["choices"][0]["message"]["content"])
    global _engine
    if _engine is None:
        import sys
        sys.path.insert(0, str(REPO))
        from liminal_api import decide as D
        _engine = (D, D.Engine(REPO / "models" / "api" / "decide_liminal.pt"))
    D, eng = _engine
    return eng.decide(D.DecideRequest(**req))


# ---------- the decision an AP clerk sees ----------
def report(docs: list[dict], reliability: dict | None = None) -> dict:
    req, ctx = build_request(docs, reliability)
    if not req["claims"]:
        return {"lane": "review", "amount_to_pay": None, "lines": [], "flags": ["No figures could be read from these documents."],
                "documents": _doc_summary(docs), "request": req}
    out = decide(req)
    dec = {d["quantity"]: d for d in out["decisions"]}
    lines, flags, total, complete = [], list(ctx["notes"]), 0.0, True
    for a in ctx["anchors"]:
        q, p = dec.get(f"qty::{slug(a)}"), dec.get(f"price::{slug(a)}")
        row = {"item": a, "qty": _fig(q), "price": _fig(p)}
        if q is None:
            flags.append(f"{a}: no delivery record. Nothing confirms it arrived; do not pay this line yet.")
        if p is None:
            flags.append(f"{a}: no price on any document.")
        if q and p:
            row["amount"] = q["value"] * p["value"]; total += row["amount"]
        else:
            row["amount"] = None; complete = False
        for name, d in (("quantity", q), ("price", p)):
            if d and d["trust"] == "check":
                alts = ", ".join(f"{c['value']:,.0f} ({'; '.join(s['source'] for s in c['supported_by'])})"
                                 for c in d["candidates"] if c["value"] != d["value"])
                flags.append(f"{a}: {name} {d['value']:,.0f} needs checking (confidence {d['confidence']:.0%})"
                             + (f"; other figures: {alts}" if alts else "") + ".")
        lines.append(row)
    for x in ctx["not_ordered"]:
        flags.append(f"{x['doc']} lists \"{x['item']}\" ({x['qty']:,.0f}), which is not on the purchase order.")
    for x in ctx["unmatched"]:
        flags.append(f"{x['doc']}: could not match \"{x['item']}\" to a line item.")
    all_trust = all(d["trust"] == "trust" for d in out["decisions"])
    lane = "auto-approve" if (complete and all_trust and not ctx["not_ordered"] and not ctx["unmatched"]) else "review"
    pay = round(total, 2) if complete else None
    inv = ctx["invoice_total"]
    summary = None
    if pay is not None and inv:
        gap = inv - pay
        summary = ("Invoice matches what was delivered." if abs(gap) < 1 else
                   f"Invoice asks for N{inv:,.0f}; delivered goods at agreed prices come to N{pay:,.0f}. "
                   + (f"Hold back N{gap:,.0f}." if gap > 0 else f"The invoice is N{-gap:,.0f} under; check before paying."))
    return {"lane": lane, "amount_to_pay": pay, "invoice_total": inv, "summary": summary, "lines": lines, "flags": flags,
            "checks_used": req["checks"], "documents": _doc_summary(docs), "engine": out.get("engine"),
            "reader_cost_usd": round(sum(d.get("cost", 0) for d in docs), 5)}


def _fig(d):
    if not d:
        return None
    return {"value": d["value"], "trust": d["trust"], "confidence": d["confidence"], "reasons": d.get("reasons", []),
            "candidates": [{"value": c["value"], "probability": c["probability"],
                            "sources": [s["source"] for s in c["supported_by"]]} for c in d["candidates"]]}


def _doc_summary(docs):
    return [{"name": d["name"], "type": LABEL[d["doc_type"]], "reference": d.get("reference"), "read_as": d.get("read_as"),
             "lines": len(d["lines"]), "reliability": RELIABILITY[d["doc_type"]]} for d in docs]
