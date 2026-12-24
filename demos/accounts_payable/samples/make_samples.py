"""Make the demo's sample paperwork: four building-materials orders, each a realistic mix of files.

    python samples/make_samples.py        (from demos/accounts_payable; needs reportlab and Pillow)

Typed PDFs (purchase orders, invoices), phone photos of a goods-received note, a handwritten-style waybill, a WhatsApp
screenshot, a scanned (image-only) invoice and a stock-register export. The figures are invented; the mistakes are
the usual ones: an invoice billing the ordered quantity, an old price, a reversed digit, an extra billed item.
"""
from __future__ import annotations

import json, math, random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent / "orders"
FONTS = Path("/usr/share/fonts/truetype/dejavu")
CO = "Adeyemi Builders Ltd, 14 Ikorodu Road, Lagos"
SUP = "Okafor & Sons Building Supplies, Onitsha"


def font(name="DejaVuSans.ttf", size=26):
    try:
        return ImageFont.truetype(str(FONTS / name), size)
    except OSError:
        return ImageFont.load_default()


def naira(x):
    return f"N{x:,.0f}"


# ---------- typed PDF ----------
def pdf(path, title, ref, date, party, rows, cols, total=None, footer=""):
    c = canvas.Canvas(str(path), pagesize=A4); w, h = A4; y = h - 60
    c.setFont("Helvetica-Bold", 16); c.drawString(50, y, title); y -= 22
    c.setFont("Helvetica", 10)
    for s in (f"Reference: {ref}    Date: {date}", party, f"Buyer: {CO}"):
        c.drawString(50, y, s); y -= 15
    y -= 15; x = [50, 300, 380, 470]
    c.setFont("Helvetica-Bold", 10)
    for xi, col in zip(x, cols):
        c.drawString(xi, y, col)
    y -= 6; c.line(50, y, 545, y); y -= 16; c.setFont("Helvetica", 10)
    for r in rows:
        for xi, v in zip(x, r):
            c.drawString(xi, y, str(v))
        y -= 16
    c.line(50, y + 6, 545, y + 6)
    if total is not None:
        c.setFont("Helvetica-Bold", 11); c.drawString(380, y - 10, f"TOTAL: {naira(total)}")
    c.setFont("Helvetica", 9); c.drawString(50, 60, footer)
    c.save()


def po(path, ref, lines):
    rows = [(l["item"], l["ordered"], naira(l["po_price"]), naira(l["ordered"] * l["po_price"])) for l in lines]
    pdf(path, "PURCHASE ORDER", ref, "2 Dec 2026", f"Supplier: {SUP}", rows, ["Item", "Qty ordered", "Unit price", "Amount"],
        sum(l["ordered"] * l["po_price"] for l in lines), "Prices agreed with supplier. Pay only for goods received.")


def invoice_rows(lines):
    return [(l["inv_item"], l["inv_qty"], naira(l["inv_price"]), naira(l["inv_qty"] * l["inv_price"])) for l in lines]


def invoice(path, ref, lines):
    pdf(path, "TAX INVOICE", ref, "9 Dec 2026", f"From: {SUP}", invoice_rows(lines), ["Description", "Qty", "Rate", "Amount"],
        sum(l["inv_qty"] * l["inv_price"] for l in lines), "Payment to Okafor & Sons, account on file. Thank you for your patronage.")


# ---------- photos ----------
def paper(w=1100, h=1400, tint=(246, 243, 232)):
    im = Image.new("RGB", (w, h), tint); d = ImageDraw.Draw(im)
    rng = random.Random(w + h)
    for _ in range(4000):
        x, y = rng.randrange(w), rng.randrange(h); v = rng.randint(-12, 6)
        d.point((x, y), fill=tuple(max(0, min(255, c + v)) for c in tint))
    return im, d


def photograph(im, angle, path, blur=0.6):
    bg = Image.new("RGB", (im.width + 160, im.height + 160), (92, 78, 66))
    bg.paste(im, (80, 80)); bg = bg.rotate(angle, resample=Image.BICUBIC, fillcolor=(92, 78, 66))
    shade = Image.linear_gradient("L").resize(bg.size).point(lambda v: 205 + v // 5)
    bg = Image.composite(bg, Image.new("RGB", bg.size, (40, 35, 30)), shade).filter(ImageFilter.GaussianBlur(blur))
    bg.save(path, "JPEG", quality=82)


def grn_photo(path, ref, lines, angle=-2.5):
    im, d = paper(); f, fb, hand = font(size=26), font("DejaVuSans-Bold.ttf", 34), font("DejaVuSans-Oblique.ttf", 30)
    d.text((60, 60), "GOODS RECEIVED NOTE", font=fb, fill=(20, 20, 40))
    d.text((60, 115), f"No. {ref}     Store: Ikorodu yard     Date: 6/12/26", font=f, fill=(30, 30, 50))
    d.text((60, 160), f"Supplier: {SUP.split(',')[0]}", font=f, fill=(30, 30, 50))
    y = 240; d.line((60, y - 10, 1040, y - 10), fill=(60, 60, 80), width=2)
    d.text((60, y), "Item", font=fb, fill=(30, 30, 50)); d.text((720, y), "Qty received", font=fb, fill=(30, 30, 50)); y += 70
    rng = random.Random(len(ref))
    for l in lines:
        if l.get("grn") is None:
            continue
        d.text((60, y), l["item"], font=f, fill=(30, 30, 50))
        d.text((760 + rng.randint(-8, 8), y - 4 + rng.randint(-4, 4)), str(l["grn"]), font=hand, fill=(25, 40, 140))
        d.line((60, y + 45, 1040, y + 45), fill=(170, 170, 180), width=1); y += 70
    d.text((60, y + 60), "Received in good condition by: ", font=f, fill=(30, 30, 50))
    d.text((480, y + 50), "T. Bello (storekeeper)", font=hand, fill=(25, 40, 140))
    photograph(im, angle, path)


def waybill_photo(path, ref, entries, angle=3.0):
    im, d = paper(1000, 900, (238, 236, 210)); hand = font("DejaVuSans-Oblique.ttf", 36); rng = random.Random(ref)
    d.text((50, 40), f"WAYBILL  No {ref}", font=font("DejaVuSans-Bold.ttf", 34), fill=(120, 20, 20))
    d.text((50, 100), "Driver: Emeka   Truck: KJA 482 XB", font=font(size=24), fill=(60, 30, 30))
    y = 190
    for name, q in entries:
        x = 60
        for ch in f"{name} - {q}":
            d.text((x, y + rng.randint(-3, 3)), ch, font=hand, fill=(10, 30, 110)); x += hand.getlength(ch) + rng.randint(-1, 2)
        y += 85
    d.text((60, y + 30), "Recvd: ________", font=hand, fill=(10, 30, 110))
    photograph(im, angle, path, blur=0.9)


def whatsapp_png(path, msgs):
    w, h = 720, 260 + 150 * len(msgs); im = Image.new("RGB", (w, h), (236, 229, 221)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 110), fill=(7, 94, 84)); d.text((30, 38), "Okafor & Sons (Mr Chidi)", font=font("DejaVuSans-Bold.ttf", 28), fill="white")
    y, f = 150, font(size=24)
    for t, when in msgs:
        words, rows, cur = t.split(), [], ""
        for wd in words:
            if f.getlength(cur + " " + wd) > 560:
                rows.append(cur); cur = wd
            else:
                cur = (cur + " " + wd).strip()
        rows.append(cur); bh = 36 * len(rows) + 50
        d.rounded_rectangle((24, y, 640, y + bh), 16, fill="white")
        for i, r in enumerate(rows):
            d.text((44, y + 14 + 36 * i), r, font=f, fill=(20, 20, 20))
        d.text((560, y + bh - 32), when, font=font(size=18), fill=(120, 120, 120)); y += bh + 24
    im.crop((0, 0, w, y + 20)).save(path)


def scanned_invoice_pdf(path, ref, lines):
    im, d = paper(1240, 1754, (250, 250, 247)); f, fb = font("DejaVuSans.ttf", 28), font("DejaVuSans-Bold.ttf", 40)
    d.text((80, 80), "INVOICE", font=fb, fill=(10, 10, 10))
    d.text((80, 150), f"{SUP}\nInvoice no: {ref}    Date: 10/12/2026\nBill to: {CO}", font=f, fill=(10, 10, 10), spacing=10)
    y = 360; d.line((80, y, 1160, y), fill=(0, 0, 0), width=2); y += 20
    for col, x in (("Description", 80), ("Qty", 640), ("Rate", 800), ("Amount", 980)):
        d.text((x, y), col, font=fb.font_variant(size=28), fill=(0, 0, 0))
    y += 60
    for r in invoice_rows(lines):
        for v, x in zip(r, (80, 640, 800, 980)):
            d.text((x, y), str(v), font=f, fill=(15, 15, 15))
        y += 55
    tot = sum(l["inv_qty"] * l["inv_price"] for l in lines)
    d.text((800, y + 30), f"TOTAL {naira(tot)}", font=fb.font_variant(size=30), fill=(0, 0, 0))
    im = im.convert("L").rotate(0.8, fillcolor=255, resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.7))
    im.save(path, "PDF", resolution=150)


# ---------- the four orders ----------
def L(item, ordered, delivered, price, **kw):
    d = {"item": item, "ordered": ordered, "delivered": delivered, "price": price, "po_price": price, "inv_item": item,
         "inv_qty": delivered, "inv_price": price, "grn": delivered}
    d.update(kw); return d


ORDERS = [
    ("01-clean", "Clean order", "Everything agrees: the delivery matches the order and the invoice bills what arrived.",
     [L("Dangote cement 50kg bags", 120, 120, 11800), L("12mm iron rods (lengths)", 60, 60, 9650),
      L("Aluminium roofing sheets", 80, 80, 8200)], {"waybill": True, "whatsapp": None, "register": True, "scanned": False}),
    ("02-short-delivery", "Short delivery, billed in full",
     "Only 95 of 120 bags of cement arrived (the goods-received note and the waybill agree), but the invoice bills all 120.",
     [L("Dangote cement 50kg bags", 120, 95, 11800, inv_qty=120), L("Emulsion paint 20L", 30, 30, 26500),
      L("4-inch PVC pipes", 150, 150, 4300)], {"waybill": True, "whatsapp": None, "register": True, "scanned": False}),
    ("03-price-and-handwriting", "Raised price and a smudged waybill",
     "The invoice charges a higher rate for tiles than the order agreed; the supplier's WhatsApp quotes yet another price; "
     "the waybill has a reversed digit; there is no goods-received entry for the cable.",
     [L("Floor tiles (cartons)", 64, 64, 11250, inv_price=12600), L("Electrical cable 2.5mm (rolls)", 25, 25, 47500, grn=None),
      L("Plywood sheets 18mm", 40, 35, 18200, inv_qty=35)],
     {"waybill": {"Floor tiles": 46, "Cable 2.5mm": 25, "Plywood": 35},
      "whatsapp": [("Good morning sir. We have dropped the tiles 64 cartons and cable 25 rolls. Tiles is 13,100 per carton now "
                    "because of dollar. Plywood 35 sheets also delivered.", "10:42")], "register": False, "scanned": False}),
    ("04-scanned-extra-item", "Scanned invoice with an extra item",
     "The invoice is a scan with no text layer, and it bills 20 kg of roofing nails that were never ordered.",
     [L("Aluminium roofing sheets", 200, 200, 8350), L("12mm iron rods (lengths)", 90, 90, 9900)],
     {"waybill": True, "whatsapp": None, "register": True, "scanned": True,
      "extra": {"item": "Roofing nails (kg)", "inv_item": "Roofing nails (kg)", "inv_qty": 20, "inv_price": 2100}}),
]


def main():
    for k, (sid, title, story, lines, opt) in enumerate(ORDERS):
        d = OUT / sid; d.mkdir(parents=True, exist_ok=True)
        files = []
        po(d / "purchase_order.pdf", f"PO-24{31 + k}", lines); files.append(("purchase_order.pdf", "po"))
        grn_photo(d / "goods_received_photo.jpg", f"GRN-81{50 + k}", lines); files.append(("goods_received_photo.jpg", "grn"))
        inv_lines = lines + ([opt["extra"]] if opt.get("extra") else [])
        if opt["scanned"]:
            scanned_invoice_pdf(d / "invoice_scan.pdf", f"INV-50{70 + k}", inv_lines); files.append(("invoice_scan.pdf", "invoice"))
        else:
            invoice(d / "invoice.pdf", f"INV-50{70 + k}", inv_lines); files.append(("invoice.pdf", "invoice"))
        if opt["waybill"]:
            entries = (list(opt["waybill"].items()) if isinstance(opt["waybill"], dict)
                       else [(l["item"].split(" (")[0].replace("Dangote ", "").replace(" 50kg bags", " bags"), l["delivered"]) for l in lines])
            waybill_photo(d / "waybill_photo.jpg", f"WB-3{10 + k}", entries); files.append(("waybill_photo.jpg", "waybill"))
        if opt["whatsapp"]:
            whatsapp_png(d / "whatsapp.png", opt["whatsapp"]); files.append(("whatsapp.png", "whatsapp"))
        if opt["register"]:
            units = sum(l["delivered"] for l in lines)
            (d / "stock_register.csv").write_text(
                "date,order,supplier,units_received,clerk\n" f"2026-12-06,PO-24{31 + k},Okafor & Sons,{units},T. Bello\n")
            files.append(("stock_register.csv", "register"))
        pay = sum(l["delivered"] * l["price"] for l in lines)
        meta = {"title": title, "story": story, "files": [{"file": f, "kind": kd} for f, kd in files],
                "expected": {"amount_to_pay": pay, "invoice_total": sum(l["inv_qty"] * l["inv_price"] for l in inv_lines),
                             "lines": [{"item": l["item"], "delivered": l["delivered"], "price": l["price"]} for l in lines]}}
        (d / "order.json").write_text(json.dumps(meta, indent=1))
        print(sid, "->", [f for f, _ in files], "pay", naira(pay))


if __name__ == "__main__":
    main()
