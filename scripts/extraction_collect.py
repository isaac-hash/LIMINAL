"""Collect the figures Analyscope's harvest read off pages (four batches, Dec 2026) with the target unit and the
page text around each number, for hand labelling (results/analyscope_extraction/figures.jsonl)."""
import json, glob, re, sys
R, OUT = sys.argv[1], sys.argv[2]
BATCHES = ["2026-12-23T1344Z", "2026-12-23T1510Z", "2026-12-26T0021Z"]  # 1256Z ran without LIMINAL


def resolve(ev, ref):
    m = re.match(r"(E\d+)(?:\.(\d+))?$", ref)
    e = next((x for x in ev if x["id"] == m.group(1)), None)
    if e is None: return ""
    if m.group(2):
        items = []
        for v in (e.get("data") or {}).values():
            if isinstance(v, list) and v and isinstance(v[0], dict): items = v; break
        i = int(m.group(2)) - 1
        return json.dumps(items[i], ensure_ascii=False) if 0 <= i < len(items) else ""
    return json.dumps(e.get("data"), ensure_ascii=False)


def around(text, value):
    pats = {f"{value:,.0f}", f"{value:.0f}", f"{value*100:g}", f"{value:g}"}
    for p in sorted(pats, key=len, reverse=True):
        i = text.find(p)
        if i >= 0: return text[max(0, i - 400): i + 250]
    return text[:600]


rows, seen = [], set()
for B in BATCHES:
    for f in sorted(glob.glob(f"{R}/{B}/runs/*.json")):
        d = json.load(open(f, encoding="utf-8")); idea = f.split("/")[-1].split("__")[0]
        sm = [e for e in d["evidence"] if e["tool"] == "size_market"]
        if not sm: continue
        a = sm[-1]["input"]; a = json.loads(a) if isinstance(a, str) else a
        t = sm[-1]["data"].get("triangulation") or {}
        for h in (t.get("harvest") or {}).get("found", []):
            key = (idea, h["input"], round(h["value"], 4), B)
            if key in seen: continue
            seen.add(key)
            rows.append({"id": f"{B[-5:]}-{idea}-{len(rows)}", "batch": B, "idea": idea, "unit": a.get("unit"),
                         "input": h["input"], "value": h["value"], "evidence_id": h["evidence_id"],
                         "page": around(resolve(d["evidence"], h["evidence_id"]), h["value"]),
                         "model_scope": h.get("scope")})
with open(OUT, "w", encoding="utf-8") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "figures;", sum(r["input"] == "customer_count" for r in rows), "counts")
