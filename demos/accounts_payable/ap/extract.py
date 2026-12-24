"""Read one procurement document (text, Word, PDF or photo) and extract its fields with a vision-capable LLM.

The LLM only transcribes. Matching and decisions happen elsewhere (standard.py; LIMINAL is optional, reconcile.py).
"""
from __future__ import annotations

import base64, io, json, os, re, time, urllib.error, urllib.request
from dataclasses import dataclass, field

LLM_BASE = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.environ.get("AP_READER_MODEL", "deepseek/deepseek-v4.1-flash")   # reads text and images
MAX_IMAGE_SIDE = 2000
DOC_TYPES = ("po", "grn", "invoice", "waybill", "whatsapp", "register", "other")

PROMPT = """You read ONE procurement document for an accounts-payable team. Transcribe what it states.
Do not correct, compute, infer or add anything: copy figures exactly as printed or written, including any that look
wrong. If a field is absent or unreadable, use null. Read handwritten notes and stamps too.

doc_type: "po" (purchase order), "grn" (goods received note / warehouse or dock receipt), "invoice",
"waybill" (driver's delivery note), "whatsapp" (chat message), "register" (stock register), or "other".
For each line: qty is the quantity the document states as its main quantity (ordered on a PO, billed on an invoice,
delivered on a waybill/message). On a goods-received note also give qty_ordered, qty_received, qty_accepted and
qty_rejected if shown. qty_means: "ordered", "delivered" (received/delivered/billed) or "unknown".

JSON only, with these keys:
{"doc_type": "invoice", "number": "INV-5012", "po_number": "PO-2026-40008", "grn_ref": null,
 "vendor_name": "...", "vendor_tax_id": "...", "date": "...", "shipping_terms": "...",
 "lines": [{"line_no": 1, "sku": "IT-8829", "item": "description as written", "qty": 8, "qty_means": "delivered",
            "qty_ordered": null, "qty_received": null, "qty_accepted": null, "qty_rejected": null,
            "unit_price": 245.0, "line_total": 1960.0}],
 "subtotal": 7201.0, "tax": 576.08, "freight": 50.0, "total": 7827.08,
 "register_total": null, "notes": "stamps and handwritten notes, verbatim"}"""


@dataclass
class Doc:
    name: str
    kind: str | None = None          # user's label; None = let the reader decide
    text: str | None = None
    images: list[bytes] = field(default_factory=list)   # JPEG bytes


def load(name: str, data: bytes, kind: str | None = None) -> Doc:
    """Turn an uploaded file into text and/or images the reader model can take."""
    low = name.lower()
    doc = Doc(name=name, kind=kind if kind in DOC_TYPES else None)
    if low.endswith(".pdf"):
        from pypdf import PdfReader
        pdf = PdfReader(io.BytesIO(data))
        text = "\n\n".join((p.extract_text() or "") for p in pdf.pages).strip()
        if len(text) >= 40:
            doc.text = text
        else:  # a scanned PDF: take the page images
            for p in pdf.pages[:4]:
                for im in p.images:
                    doc.images.append(_shrink(im.data))
            if not doc.images:
                raise ValueError(f"{name}: PDF has no text layer and no page images")
    elif low.endswith(".docx"):
        doc.text = _docx_text(data)
    elif low.endswith((".png", ".jpg", ".jpeg", ".webp")):
        doc.images.append(_shrink(data))
    else:
        doc.text = data.decode("utf-8", errors="replace")
    return doc


def _docx_text(data: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(data)); out = []
    body = d.element.body
    for child in body.iterchildren():          # keep paragraphs and tables in document order
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            t = "".join(n.text or "" for n in child.iter() if n.tag.endswith("}t")).strip()
            if t:
                out.append(t)
        elif tag == "tbl":
            for row in child.iter():
                if row.tag.endswith("}tr"):
                    cells = ["".join(n.text or "" for n in c.iter() if n.tag.endswith("}t")).strip()
                             for c in row.iterchildren() if c.tag.endswith("}tc")]
                    out.append(" | ".join(cells))
    return "\n".join(out)


def _shrink(data: bytes) -> bytes:
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def messages_for(doc: Doc) -> list[dict]:
    hint = f"\nThe user says this document is: {doc.kind}." if doc.kind else ""
    parts: list[dict] = [{"type": "text", "text": PROMPT + hint + f"\n\nFile name: {doc.name}"}]
    if doc.text:
        parts.append({"type": "text", "text": "Document:\n" + doc.text[:30000]})
    for img in doc.images:
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}})
    return [{"role": "user", "content": parts}]


def call_llm(messages: list[dict], key: str, model: str = LLM_MODEL, timeout: float = 120, json_mode: bool = True,
             max_tokens: int = 4000) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "reasoning": {"enabled": False}, "usage": {"include": True}}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(LLM_BASE.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            text = out["choices"][0]["message"]["content"] or ""
            return {"text": text, "cost": float((out.get("usage") or {}).get("cost") or 0.0)}
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError, OSError) as e:
            last = e; time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"reader model failed: {last}")


NUM_KEYS = ("qty", "qty_ordered", "qty_received", "qty_accepted", "qty_rejected", "unit_price", "line_total")


def parse(text: str) -> dict:
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        js = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        try:
            js = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            js = {}
    lines = []
    for l in js.get("lines") or []:
        if not isinstance(l, dict) or not (l.get("item") or l.get("sku")):
            continue
        row = {k: _num(l.get(k)) for k in NUM_KEYS}
        if row["unit_price"] is None:
            row["unit_price"] = _num(l.get("price"))
        row.update(item=str(l.get("item") or l.get("sku")), sku=(str(l["sku"]).strip() if l.get("sku") else None),
                   line_no=_num(l.get("line_no")),
                   qty_means=l.get("qty_means") if l.get("qty_means") in ("delivered", "ordered") else "unknown")
        row["price"] = row["unit_price"]          # older callers use "price"
        lines.append(row)
    kind = js.get("doc_type") if js.get("doc_type") in DOC_TYPES else "other"
    out = {"doc_type": kind, "lines": lines}
    for k in ("number", "po_number", "grn_ref", "vendor_name", "vendor_tax_id", "date", "shipping_terms", "notes"):
        out[k] = (str(js[k]).strip() if js.get(k) not in (None, "") else None)
    for k in ("subtotal", "tax", "freight", "total", "register_total"):
        out[k] = _num(js.get(k))
    if out["total"] is None:
        out["total"] = _num(js.get("stated_total"))
    out["reference"] = out["number"]; out["stated_total"] = out["total"]   # older callers
    return out


def _num(x):
    if x in (None, "", "null"):
        return None
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^\d.\-]", "", str(x))
    try:
        return float(s) if s not in ("", ".", "-") else None
    except ValueError:
        return None


def register_from_csv(doc: Doc) -> dict | None:
    """A stock-register export is structured: import it, don't have an LLM read it."""
    import csv
    if not (doc.text and doc.name.lower().endswith(".csv")):
        return None
    rows = list(csv.DictReader(io.StringIO(doc.text)))
    col = next((c for c in (rows[0].keys() if rows else []) if c and re.search(r"units|qty|quantity", c, re.I)), None)
    if not col:
        return None
    vals = [_num(r.get(col)) for r in rows]
    if any(v is None for v in vals):
        return None
    return {"doc_type": "register", "lines": [], "register_total": sum(vals), "number": None, "po_number": None,
            "grn_ref": None, "vendor_name": None, "vendor_tax_id": None, "date": None, "shipping_terms": None, "notes": None,
            "subtotal": None, "tax": None, "freight": None, "total": None, "reference": None, "stated_total": None}


def extract(doc: Doc, key: str) -> dict:
    reg = register_from_csv(doc) if doc.kind in (None, "register") else None
    if reg is not None:
        reg.update(name=doc.name, cost=0.0, read_as="csv import")
        return reg
    r = call_llm(messages_for(doc), key)
    out = parse(r["text"])
    if doc.kind:              # the user's label wins over the reader's guess
        out["doc_type"] = doc.kind
    out.update(name=doc.name, cost=r["cost"], read_as="image" if doc.images and not doc.text else "text")
    return out
