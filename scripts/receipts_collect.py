"""Multi-agent document pipeline test (CORD-v2 receipts, CC BY 4.0), step 1: agents extract fields.

Each receipt's OCR text (CORD's own word annotations, labels removed, words laid out by row) goes to the same five
cheap agents as the orchestration test (BJ). Each returns items, subtotal, tax, service, discount, total, cash, change.
Fields are cross-checkable: subtotal + tax + service - discount = total, cash - change = total, items add up to the
subtotal. Dev = CORD validation (100), test = CORD test (100) + first train shard (200). Resumable; exit 3 = more to do.
  python scripts/receipts_collect.py [--budget 150]
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import orchestrate_collect as O

OUT = ROOT / "results" / "receipts"; CACHE = OUT / "cache"
AGENTS = O.AGENTS
FIELDS = ["subtotal", "tax", "service", "discount", "total", "cash", "change"]
GOLD = {"subtotal": ("sub_total", "subtotal_price"), "tax": ("sub_total", "tax_price"), "service": ("sub_total", "service_price"),
        "discount": ("sub_total", "discount_price"), "total": ("total", "total_price"), "cash": ("total", "cashprice"),
        "change": ("total", "changeprice")}
PROMPT = ("Read this shop receipt (OCR text; Indonesian receipts, where . or , may be thousand separators). Return JSON "
          "with keys: items (list of {\"name\", \"qty\", \"price\"}, price = the line amount as printed), subtotal, tax, "
          "service, discount, total, cash, change. Use null for anything the receipt does not show. Write every amount "
          "as a plain integer in the receipt's currency units (\"45,500\" -> 45500). Output only the JSON.\n\nReceipt:\n{t}")


def text(g):
    rows = {}
    for line in g["valid_line"]:
        for w in line["words"]:
            q = w["quad"]; rows.setdefault(w["row_id"], []).append(((q["x1"] + q["x2"]) / 2, (q["y1"] + q["y3"]) / 2, w["text"]))
    ordered = sorted(rows.values(), key=lambda ws: sum(y for _, y, _ in ws) / len(ws))
    return "\n".join(" ".join(t for _, _, t in sorted(ws)) for ws in ordered)


def amount(s):
    """'45,500' / 'Rp 45.500' / '45,500.00' / 45500 -> 45500 (receipt units); None if absent or unreadable"""
    if s is None or isinstance(s, (list, dict)): return None
    if isinstance(s, (int, float)): return int(round(abs(s)))
    import re
    s = re.sub(r"[.,]00$", "", str(s).strip())
    d = re.sub(r"\D", "", s)
    return int(d) if d and len(d) < 13 else None


def receipts():
    gt = json.loads((ROOT / "data" / "cord" / "gt.json").read_text()); out = []
    for split, name in [("dev", "validation"), ("test", "test"), ("test", "train0")]:
        for i, g in enumerate(gt[name]):
            p = g["gt_parse"]; gold = {}
            for f, (a, b) in GOLD.items():
                v = (p.get(a) or {}).get(b) if isinstance(p.get(a), dict) else None
                if isinstance(v, str) and amount(v) is not None: gold[f] = amount(v)
            if "total" in gold:
                out.append({"id": f"{name}{i}", "split": split, "text": text(g), "gold": gold})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=150); a = ap.parse_args()
    O.load_env(); CACHE.mkdir(parents=True, exist_ok=True); t0 = time.time()
    jobs = [(CACHE / f"{m.replace('/', '_')}__{r['id']}.json", m, r) for r in receipts() for m in AGENTS
            if not (CACHE / f"{m.replace('/', '_')}__{r['id']}.json").exists()]
    print(len(jobs), "calls to do", flush=True); done = 0
    with ThreadPoolExecutor(24) as ex:
        futs = {}; it = iter(jobs)
        def submit():
            j = next(it, None)
            if j and time.time() - t0 < a.budget - 70:
                futs[ex.submit(O.chat, j[1], [{"role": "user", "content": PROMPT.replace("{t}", j[2]["text"])}], 1500)] = j
        for _ in range(40): submit()
        while futs:
            for fu in as_completed(list(futs)):
                j = futs.pop(fu); r = fu.result()
                if r["text"]: O.write(j[0], r); done += 1
                submit(); break
    print(f"done {done}, left {len(jobs) - done}, {time.time() - t0:.0f}s"); sys.exit(3 if len(jobs) - done else 0)


if __name__ == "__main__":
    main()
