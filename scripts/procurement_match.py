"""Use case with natural conflict: three-way match of purchase order, delivery records and supplier invoice.

    python scripts/procurement_match.py gen            # 150 synthetic procurement cases (seeded), saved
    python scripts/procurement_match.py run [--only deepseek_alone|extract]   # resumable API calls
    python scripts/procurement_match.py score

Each case: 3-5 line items. Truth = quantity actually delivered and the agreed unit price per line; the amount to pay
is sum(delivered x agreed price). Documents (each wrong per field with probability 1 - reliability, the way real
paperwork goes wrong: the invoice bills the ordered quantity, a handwritten waybill digit is misread, a WhatsApp
message quotes last month's price):
  purchase order (filing, 0.72)          agreed price per line; ordered quantity (NOT the delivered quantity)
  warehouse goods-received note (official, 0.90)   delivered quantity, for most lines
  supplier invoice (invoice, 0.72)       quantity billed and unit price per line, plus its own total
  driver's waybill (company, 0.43)       delivered quantity
  supplier WhatsApp message (social, 0.29)  quantity and price for some lines
  stock register (official, 0.90)        total units received across all lines (a sum check)
Arms: DeepSeek alone (reasoning; told the document types and their usual reliability and the payment rule);
DeepSeek extracts each document -> LIMINAL decide (checks: register total) -> code computes the amount;
reliability-weighted vote over the same extractions; extraction ceiling (true value present among extractions).
Synthetic: built to look like real paperwork, but the error rates are ours, so report it as a demonstration.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, math, pickle, random, re, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path.home() / "api"))
import llm_compare as LC  # noqa: E402
import os  # noqa: E402

V2 = os.environ.get("PM_VERSION", "2") == "2"   # v1: noisy paperwork (results/procurement_v1_noisy); v2: realistic
OUT = ROOT / "results" / ("procurement" if V2 else "procurement_v1_noisy"); OUT.mkdir(parents=True, exist_ok=True)
RESP = OUT / "responses.jsonl"; LOCK = threading.Lock()
N = 150
ITEMS = [("Dangote cement 50kg bags", 9500, 14500), ("12mm iron rods (lengths)", 7800, 11500),
         ("Aluminium roofing sheets", 6200, 9800), ("Emulsion paint 20L", 21000, 38000),
         ("4-inch PVC pipes", 3500, 6200), ("Roofing nails (kg)", 1600, 2600), ("Floor tiles (cartons)", 8800, 15500),
         ("Electrical cable 2.5mm (rolls)", 38000, 61000), ("Plywood sheets 18mm", 14000, 23000)]
REL = ({"po": 0.93, "grn": 0.95, "invoice": 0.85, "waybill": 0.70, "whatsapp": 0.60, "register": 0.95} if V2 else
       {"po": 0.72, "grn": 0.90, "invoice": 0.72, "waybill": 0.43, "whatsapp": 0.29, "register": 0.90})
TYPE = {"po": "filing", "grn": "official", "invoice": "invoice", "waybill": "company", "whatsapp": "social", "register": "official"}
NAME = {"po": "Purchase order", "grn": "Goods-received note (warehouse)", "invoice": "Supplier invoice",
        "waybill": "Driver's waybill (handwritten)", "whatsapp": "Supplier WhatsApp message"}


def naira(x):
    return f"N{x:,.0f}"


def gen():
    rng = random.Random(7); cases = []
    for k in range(N):
        lines = []
        for name, lo, hi in rng.sample(ITEMS, rng.randint(3, 4) if V2 else rng.randint(3, 5)):
            ordered = rng.randint(2, 40) * 5
            delivered = ordered if rng.random() < 0.55 else max(5, ordered - rng.randint(1, 6) * 5)
            price = round(rng.uniform(lo, hi) / 50) * 50
            lines.append({"item": name, "ordered": ordered, "delivered": delivered, "price": price})

        def qty_err(l):  # how a quantity goes wrong
            return rng.choice([l["ordered"] if l["ordered"] != l["delivered"] else l["delivered"] + 10,
                               l["delivered"] + rng.choice([-10, -5, 5, 10, 20]),
                               int(str(l["delivered"])[::-1]) if l["delivered"] >= 10 and str(l["delivered"])[::-1] != str(l["delivered"]) and not str(l["delivered"]).endswith("0") else l["delivered"] + 5])

        def price_err(l):
            return round(l["price"] * rng.choice([1.08, 1.12, 1.15, 0.9, 1.2]) / 50) * 50

        def maybe(doc, good, bad):
            v = good if rng.random() < REL[doc] else bad
            return max(1, v)
        docs = {"po": [], "grn": [], "invoice": [], "waybill": [], "whatsapp": []}
        for l in lines:
            docs["po"].append({"item": l["item"], "ordered": l["ordered"], "price": maybe("po", l["price"], price_err(l))})
            if rng.random() < 0.85:
                docs["grn"].append({"item": l["item"], "qty": maybe("grn", l["delivered"], qty_err(l))})
            docs["invoice"].append({"item": l["item"], "qty": maybe("invoice", l["delivered"], qty_err(l)),
                                    "price": maybe("invoice", l["price"], price_err(l))})
            if rng.random() < 0.8:
                docs["waybill"].append({"item": l["item"], "qty": maybe("waybill", l["delivered"], qty_err(l))})
            if rng.random() < 0.5:
                docs["whatsapp"].append({"item": l["item"], "qty": maybe("whatsapp", l["delivered"], qty_err(l)),
                                         "price": maybe("whatsapp", l["price"], price_err(l))})
        true_units = sum(l["delivered"] for l in lines)
        register = true_units if rng.random() < REL["register"] else true_units + rng.choice([-10, 5, 10, 15])
        cases.append({"id": f"pm{k:03d}", "lines": lines, "docs": docs, "register": register,
                      "truth": sum(l["delivered"] * l["price"] for l in lines), "text": render(k, docs, register, rng)})
    (OUT / "cases.pkl").write_bytes(pickle.dumps(cases))
    (OUT / "cases_sample.json").write_text(json.dumps(cases[:3], indent=1))
    print(len(cases), "cases; example:\n", cases[0]["text"][:1500])


def render(k, docs, register, rng):
    po = "\n".join(f"  {i+1}. {d['item']} - qty {d['ordered']} @ {naira(d['price'])}" for i, d in enumerate(docs["po"]))
    grn = "\n".join(f"  {d['item']}: received {d['qty']}" for d in docs["grn"]) or "  (not yet completed)"
    inv = "\n".join(f"  {d['item']} | {d['qty']} x {naira(d['price'])} = {naira(d['qty'] * d['price'])}" for d in docs["invoice"])
    inv_total = sum(d["qty"] * d["price"] for d in docs["invoice"])
    wb = "; ".join(f"{d['item'].split(' (')[0]} {d['qty']}" for d in docs["waybill"]) or "(illegible)"
    wa = " ".join(f"We dropped {d['qty']} {d['item'].split(' (')[0].lower()} at {naira(d['price'])} each." for d in docs["whatsapp"]) or "Delivered sir, thank you."
    return (f"PURCHASE ORDER PO-{2400+k} (issued by our procurement team)\n{po}\n\n"
            f"GOODS-RECEIVED NOTE GRN-{8100+k} (warehouse, signed by storekeeper)\n{grn}\n\n"
            f"SUPPLIER INVOICE INV-{5000+k}\n{inv}\n  TOTAL DUE: {naira(inv_total)}\n\n"
            f"DRIVER'S WAYBILL WB-{300+k} (handwritten, scanned): {wb}\n\n"
            f"SUPPLIER WHATSAPP MESSAGE: \"{wa}\"\n\n"
            f"STOCK REGISTER ENTRY: total units received for this order: {register}")


ALONE = ("You check supplier invoices for a Nigerian building-materials company before payment. Pay for the quantity "
         "actually DELIVERED at the AGREED unit price. Documents disagree and some are wrong. How often each document "
         "is right, per figure: goods-received note {grn:.0%}; stock register {register:.0%}; purchase order "
         "{po:.0%}; supplier invoice {invoice:.0%}; driver's waybill {waybill:.0%}; supplier WhatsApp message "
         "{whatsapp:.0%}. The purchase order's quantity is what was ORDERED, "
         "not what was delivered. The stock register total is the total number of units received across all lines.\n\n"
         "{text}\n\nWork out the correct quantity delivered and agreed price for each line, then the correct total to "
         "pay. End with a line exactly like: AMOUNT TO PAY: N1,234,567")
EXTRACT = ("Extract every figure from ONE procurement document. For each line item give the quantity and the unit "
           "price it states, and say what the quantity means: \"delivered\" (received/delivered/billed/dropped) or "
           "\"ordered\" (a purchase order's quantity). Use the item names exactly as written. JSON only: "
           "{{\"lines\": [{{\"item\": \"...\", \"qty\": 10, \"qty_means\": \"delivered\", \"price\": 9500}}], "
           "\"register_total\": null}}. Use null for anything the document does not state.\n\nDocument ({kind}):\n{doc}")


def doc_blocks(text):
    parts = re.split(r"\n\n(?=[A-Z][A-Z'’ ]+)", text)
    kinds = ["po", "grn", "invoice", "waybill", "whatsapp", "register"]
    return dict(zip(kinds, parts))


def jobs(cases, only):
    out = []
    for c in cases:
        if only in ("", "deepseek_alone"):
            out.append((f"alone|{c['id']}", [{"role": "user", "content": ALONE.format(text=c["text"], **REL)}], True, 24000))
        if only in ("", "extract"):
            for kind, block in doc_blocks(c["text"]).items():
                if kind == "register":
                    continue
                out.append((f"ex|{c['id']}|{kind}", [{"role": "user", "content": EXTRACT.format(kind=NAME[kind], doc=block)}], False, 3000))
    return out


def done():
    d = {}
    if RESP.exists():
        for l in open(RESP, encoding="utf-8"):
            j = json.loads(l); d[j["job"]] = j
    return d


def run(a):
    key = LC.api_key(); cases = pickle.loads((OUT / "cases.pkl").read_bytes()); have = done()
    todo = [j for j in jobs(cases, a.only) if j[0] not in have]
    spend = LC.Spend(OUT / "spend.json", a.budget); t0 = time.time()
    print(len(todo), "to do; spent", round(spend.total, 3))

    def work(j):
        jid, msgs, reason, cap = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return 0
        for att in range(3):
            try:
                r = LC.call(key, LC.MODELS["deepseek"], msgs, 0.0, reasoning=reason, json_mode=not reason, max_tokens=cap); break
            except Exception:  # noqa: BLE001
                time.sleep(2 + 3 * att)
        else:
            return 0
        spend.add(r["cost"])
        with LOCK, open(RESP, "a", encoding="utf-8") as f:
            f.write(json.dumps({"job": jid, "text": r["text"], "cost": r["cost"], "latency": r["latency"]}) + "\n")
        return 1
    with cf.ThreadPoolExecutor(a.threads) as ex:
        n = sum(ex.map(work, todo))
    print("did", n, "spent", round(spend.total, 3), "left", len(todo) - n)


def parse_amount(text):
    m = re.findall(r"AMOUNT TO PAY:\s*N?\s*([\d,]+(?:\.\d+)?)", text or "", re.I)
    return float(m[-1].replace(",", "")) if m else None


def match_item(name, items):
    n = re.sub(r"[^a-z0-9]", "", (name or "").lower())
    best = [i for i in items if re.sub(r"[^a-z0-9]", "", i.lower())[:12] in n or n[:12] in re.sub(r"[^a-z0-9]", "", i.lower())]
    return best[0] if best else None


def claims_for(c, have):
    """Code-side scope check: keep only quantities that mean 'delivered'; drop the PO's ordered quantity."""
    items = [l["item"] for l in c["lines"]]; claims = []
    for kind in ("po", "grn", "invoice", "waybill", "whatsapp"):
        g = have.get(f"ex|{c['id']}|{kind}")
        if not g:
            continue
        try:
            js = json.loads(re.sub(r"^```(?:json)?|```$", "", g["text"].strip(), flags=re.M))
        except json.JSONDecodeError:
            continue
        for l in js.get("lines") or []:
            it = match_item(l.get("item"), items)
            if not it:
                continue
            q = it.split(" (")[0]
            if l.get("qty") not in (None, "") and l.get("qty_means") == "delivered" and kind != "po":
                claims.append({"quantity": f"qty::{q}", "value": float(l["qty"]), "source": kind, "reliability": REL[kind]})
            if l.get("price") not in (None, ""):
                claims.append({"quantity": f"price::{q}", "value": float(l["price"]), "source": kind, "reliability": REL[kind]})
    return claims


def amount_from(picks, c):
    tot = 0.0
    for l in c["lines"]:
        q = l["item"].split(" (")[0]
        if f"qty::{q}" not in picks or f"price::{q}" not in picks:
            return None
        tot += picks[f"qty::{q}"] * picks[f"price::{q}"]
    return tot


def vote(claims):
    w = {}
    for cl in claims:
        r = REL[cl["source"]]
        w.setdefault(cl["quantity"], {}).setdefault(cl["value"], 0.0)
        w[cl["quantity"]][cl["value"]] += math.log(r / ((1 - r) / 2))
    return {q: max(v, key=v.get) for q, v in w.items()}


def score(a):
    from liminal_api import decide as D
    eng = D.Engine(Path.home() / "api/models/api/decide_liminal.pt")
    cases = pickle.loads((OUT / "cases.pkl").read_bytes()); have = done()
    rows = {"DeepSeek alone (reasoning)": [], "DeepSeek extracts -> LIMINAL decide": [],
            "DeepSeek extracts -> LIMINAL, trust-labelled subset": [], "DeepSeek extracts -> weighted vote": [],
            "DeepSeek extracts -> LIMINAL, no register check": [], "extraction ceiling": []}
    cost = {"alone": [], "pair": []}; per = {}; trust_n = 0
    for c in cases:
        g = have.get(f"alone|{c['id']}")
        if g:
            v = parse_amount(g["text"]); ok = v is not None and abs(v - c["truth"]) < 1
            rows["DeepSeek alone (reasoning)"].append(ok); cost["alone"].append(g["cost"])
            per.setdefault(c["id"], {})["alone"] = ok
        ex = [have.get(f"ex|{c['id']}|{k}") for k in ("po", "grn", "invoice", "waybill", "whatsapp")]
        if not all(ex):
            continue
        cost["pair"].append(sum(e["cost"] for e in ex))
        cl = claims_for(c, have)
        qs = sorted({x["quantity"] for x in cl})
        req = {"claims": cl, "quantities": [{"id": q, "tolerance": 0.001} for q in qs],
               "checks": [{"kind": "sum", "quantities": [q for q in qs if q.startswith("qty::")][:4], "value": c["register"],
                           "source": "stock register", "reliability": REL["register"]}]
               if 2 <= len([q for q in qs if q.startswith("qty::")]) <= 4 else []}
        out = eng.decide(D.DecideRequest(**req))
        picks = {d["quantity"]: d["value"] for d in out["decisions"]}
        lim_ok = (v := amount_from(picks, c)) is not None and abs(v - c["truth"]) < 1
        rows["DeepSeek extracts -> LIMINAL decide"].append(lim_ok); per.setdefault(c["id"], {})["liminal"] = lim_ok
        if all(d["trust"] == "trust" for d in out["decisions"]):
            rows["DeepSeek extracts -> LIMINAL, trust-labelled subset"].append(lim_ok); trust_n += 1
        out2 = eng.decide(D.DecideRequest(**{**req, "checks": []}))
        v2 = amount_from({d["quantity"]: d["value"] for d in out2["decisions"]}, c)
        rows["DeepSeek extracts -> LIMINAL, no register check"].append(v2 is not None and abs(v2 - c["truth"]) < 1)
        vv = amount_from(vote(cl), c); rows["DeepSeek extracts -> weighted vote"].append(vv is not None and abs(vv - c["truth"]) < 1)
        ceil = all(any(x["quantity"] == f"{f}::{l['item'].split(' (')[0]}" and abs(x["value"] - l[t]) < 0.5 for x in cl)
                   for l in c["lines"] for f, t in (("qty", "delivered"), ("price", "price")))
        rows["extraction ceiling"].append(ceil)
    from math import comb
    both = [p for p in per.values() if "alone" in p and "liminal" in p]
    w = sum(p["liminal"] and not p["alone"] for p in both); l_ = sum(p["alone"] and not p["liminal"] for p in both)
    p = min(1.0, 2 * sum(comb(w + l_, k) for k in range(min(w, l_) + 1)) / 2 ** (w + l_)) if w + l_ else 1.0
    table = {k: {"acc": round(sum(v) / len(v), 3) if v else None, "n": len(v)} for k, v in rows.items()}
    table["_paired"] = {"n": len(both), "liminal_only_right": w, "alone_only_right": l_, "sign_p": round(p, 5)}
    table["_cost_per_1k_usd"] = {"alone": round(1000 * sum(cost["alone"]) / max(1, len(cost["alone"])), 2),
                                 "pair": round(1000 * sum(cost["pair"]) / max(1, len(cost["pair"])), 2)}
    table["_alone_unparsed"] = sum(1 for c in cases if (g := have.get(f"alone|{c['id']}")) and parse_amount(g["text"]) is None)
    (OUT / "results.json").write_text(json.dumps(table, indent=1)); print(json.dumps(table, indent=1))


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("gen")
    r = sp.add_parser("run"); r.add_argument("--only", default=""); r.add_argument("--max-sec", type=float, default=140)
    r.add_argument("--threads", type=int, default=32); r.add_argument("--budget", type=float, default=6.0)
    sp.add_parser("score")
    a = p.parse_args(); {"gen": lambda a: gen(), "run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
