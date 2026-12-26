"""How often the typed extraction labels a harvested count right (Analyscope's harvest, schema of app/figures.py).
For each hand-labelled count: the run's unit, the page text around the number, and the figure go to the run's model,
which must reply in the HarvestFigure shape (one retry on a schema error). Two passes; a disagreement becomes unknown.
Decision-relevant metric: only fits_unit == "same" lets a count compete with the analyst's."""
import json, os, re, sys, time, collections, urllib.request
sys.path.insert(0, sys.argv[1])  # Analyscope backend, for app.figures
from app.figures import parse_figures

D = "results/analyscope_extraction"
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash-1017")
KEY = os.environ["OPENROUTER_API_KEY"]
rows = [json.loads(l) for l in open(f"{D}/figures.jsonl", encoding="utf-8")]
lab = {int(k): v for k, v in json.load(open(f"{D}/labels.json", encoding="utf-8")).items() if not k.startswith("_")}


def chat(msgs):
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", method="POST",
                                 data=json.dumps({"model": MODEL, "messages": msgs, "temperature": 0.7}).encode(),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    for t in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=25))["choices"][0]["message"]["content"] or ""
        except Exception:
            time.sleep(2 + 3 * t)
    return ""


def ask(r):
    prompt = (f"Customer unit: {r['unit']}\n\nA page prints the figure {r['value']:g} (evidence {r['evidence_id']}), "
              f"a candidate for {r['input']} (how many customers of this unit exist).\n\nPage text:\n{' '.join(r['page'].split())}\n\n"
              "Say what this figure counts and for which place, exactly as the page puts it, and whether it counts the "
              "same customers as the unit: \"same\", \"broader\" (a wider group, such as all residents or all firms), "
              "\"narrower\" (a subset, such as one market, one website's listings or one programme's beneficiaries), "
              "\"other\" (a different kind of thing) or \"unknown\".\n"
              'Reply with JSON only: {"figures": [{"input": "customer_count", "value": 3650000, "evidence_id": "E5.2", '
              '"counts": "registered pharmacies", "place": "Abuja", "year": 2024, "fits_unit": "same", "quote": "..."}]}')
    msgs = [{"role": "system", "content": "You read figures off web pages. Reply with JSON only."}, {"role": "user", "content": prompt}]
    txt = chat(msgs)
    m = re.search(r"\{.*\}", txt, re.S)
    raw = json.loads(m.group(0)).get("figures") if m else None
    good, errs = parse_figures(raw) if raw is not None else ([], ["no JSON"])
    retried = False
    if errs or not good:
        retried = True
        msgs += [{"role": "assistant", "content": txt}, {"role": "user", "content": "These figures do not fit the format:\n"
                 + "\n".join(errs) + "\nReply again with the whole corrected JSON."}]
        txt = chat(msgs); m = re.search(r"\{.*\}", txt, re.S)
        try:
            good, errs = parse_figures(json.loads(m.group(0)).get("figures")) if m else ([], ["no JSON"])
        except Exception:
            good = []
    return (good[0] if good else None), retried


CACHE = f"{D}/eval_cache_{MODEL.split('/')[-1]}.jsonl"   # resumable: one line per labelled count
done = {}
if os.path.exists(CACHE):
    for l in open(CACHE, encoding="utf-8"):
        o = json.loads(l); done[o["i"]] = o
DEADLINE = time.time() + float(os.environ.get("BUDGET_S", "1e9"))
out = []
for i, (fit, place) in sorted(lab.items()):
    if i in done:
        out.append(done[i]); continue
    if time.time() > DEADLINE:
        print("budget used; run again to continue"); sys.exit(3)
    r = rows[i]; p = [ask(r) for _ in range(2)]
    fits = [(x.fits_unit if x else "invalid") for x, _ in p]
    out.append({"i": i, "idea": r["idea"], "value": r["value"], "truth": fit, "place_truth": place,
                "pass1": fits[0], "pass2": fits[1], "retried": [rt for _, rt in p],
                "place": [(x.place if x else "") for x, _ in p], "counts": [(x.counts if x else "") for x, _ in p]})
    print(i, fit, fits, out[-1]["place"], flush=True)
    open(CACHE, "a", encoding="utf-8").write(json.dumps(out[-1]) + "\n")
json.dump(out, open(f"{D}/eval_{MODEL.split('/')[-1]}.json", "w"), indent=1)

n = len(out); c = collections.Counter()
for o in out:
    both = o["pass1"] if o["pass1"] == o["pass2"] else "unknown"
    c["p1 right"] += o["pass1"] == o["truth"]; c["agree"] += o["pass1"] == o["pass2"]; c["two-pass right"] += both == o["truth"]
    for tag, pred in (("p1", o["pass1"]), ("2p", both)):
        c[f"{tag} same TP"] += pred == "same" and o["truth"] == "same"
        c[f"{tag} same FP"] += pred == "same" and o["truth"] != "same"
        c[f"{tag} same FN"] += pred != "same" and o["truth"] == "same"
    c["place ok"] += all(o["place_truth"] in (pl or "").lower() for pl in o["place"])
    c["schema retry"] += sum(o["retried"]); c["invalid"] += [o["pass1"], o["pass2"]].count("invalid")
print(f"\n{n} counts, model {MODEL}")
for k in ["p1 right", "agree", "two-pass right", "place ok"]:
    print(f"  {k}: {c[k]}/{n}")
for t in ("p1", "2p"):
    print(f"  'same' {t}: TP {c[t+' same TP']}, FP {c[t+' same FP']} (wrongly let compete), FN {c[t+' same FN']}")
print(f"  schema retries {c['schema retry']}/{2*n}, still invalid {c['invalid']}")
