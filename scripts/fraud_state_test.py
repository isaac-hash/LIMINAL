"""Fraud test A: does LIMINAL-cleaned state help a fraud judge (Cencori/Muken grayson-1)?

Data: Bank Account Fraud (BAF, NeurIPS 2022, Feedzai; data/baf/Base.csv): account-opening applications generated from
a real anonymised bank dataset. Months 0-5 = dev, months 6-7 = test (scored once). Stratified samples (fraud
over-sampled; AUC and recall at a fixed false-alarm rate do not depend on prevalence).

Three fields come from several sources at onboarding: income (decile 0.1-0.9), customer_age (decade), and
current_address_months_count. Each gets 2-3 reports from: the applicant's form, a credit bureau (sometimes stale),
an ID/payslip document read by OCR (sometimes misread), a data broker (often wrong). Error rates are fixed below.
Conditions: indep - errors independent of fraud; fraudster - applicants who commit fraud misstate far more often
(an ASSUMPTION, reported separately).

Versions of each application sent to grayson-1 (all other BAF fields true and unchanged):
  true       - the true values (ceiling)
  applicant  - the applicant's own values (what most onboarding uses)
  majority   - the most common reported value, ties to the more reliable source
  liminal    - the value liminal/decide chose
  liminal_flags  - liminal + <field>_verified = (decision == trust)
  majority_flags - majority + <field>_sources_agree = (all reports equal)   [fair baseline for liminal_flags]
Question to grayson-1 (noul): is this application fraudulent?
"""
import argparse, csv, hashlib, json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "fraud_state"; CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
FIELDS = ["income", "customer_age", "current_address_months_count"]
SOURCES = {  # name: (source_type for LIMINAL, error rate in the 'indep' condition)
    "applicant_form": ("unknown", 0.15), "credit_bureau": ("official", 0.08),
    "document_ocr": ("filing", 0.10), "data_broker": ("industry", 0.25)}
FRAUDSTER_APPLICANT_ERR = (0.60, 0.10)   # 'fraudster' condition: applicant error rate if fraud / if genuine
VERSIONS = ["true", "applicant", "majority", "liminal", "liminal_flags", "majority_flags"]
QUESTION = {"fraud": {"type": "noul", "instructions": "Is this bank account opening application fraudulent?"}}


def env_key():
    for line in open(ROOT / "_confidence_exp" / ".env", encoding="utf-8"):
        line = line.strip().replace("\r", "")
        if line.startswith("CENCORI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("CENCORI_API_KEY missing in _confidence_exp/.env")


def wrong(field, true, source, rng):
    """A plausible wrong value, by how each source typically goes wrong."""
    if field == "income":
        if source == "applicant_form": return round(min(0.9, true + 0.1 * rng.randint(1, 3)), 1)   # overstated
        if source == "credit_bureau": return round(min(0.9, max(0.1, true + rng.choice([-0.1, 0.1]))), 1)  # stale
        if source == "document_ocr": return round(min(0.9, max(0.1, true + rng.choice([-0.2, 0.2]))), 1)
        return round(0.1 * rng.randint(1, 9), 1)
    if field == "customer_age":
        if source == "applicant_form": return max(10, true - 10)                                    # younger
        if source == "document_ocr": return max(10, min(90, true + rng.choice([-20, -10, 10, 20])))
        if source == "credit_bureau": return max(10, min(90, true + rng.choice([-10, 10])))
        return 10 * rng.randint(2, 7)
    # current_address_months_count
    if source == "applicant_form": return max(0, int(true * rng.uniform(1.5, 3.0)) + rng.randint(1, 12))  # longer
    if source == "credit_bureau": return max(0, true - rng.randint(6, 60))                              # stale
    if source == "document_ocr": return max(0, int(str(true)[::-1]) if true >= 10 else true + rng.randint(1, 9))
    return rng.randint(0, 300)


def reports(row, cond, rng):
    """field -> list of (source, value)."""
    fraud = int(row["fraud_bool"]) == 1
    out = {}
    for f in FIELDS:
        t = float(row[f]) if f == "income" else int(float(row[f]))
        if f == "current_address_months_count" and t < 0:
            continue                                            # missing in the data: no reports
        srcs = ["applicant_form"] + rng.sample([s for s in SOURCES if s != "applicant_form"], rng.randint(1, 2))
        reps = []
        for s in srcs:
            err = SOURCES[s][1]
            if s == "applicant_form" and cond == "fraudster":
                err = FRAUDSTER_APPLICANT_ERR[0] if fraud else FRAUDSTER_APPLICANT_ERR[1]
            v = wrong(f, t, s, rng) if rng.random() < err else t
            reps.append((s, v))
        out[f] = (t, reps)
    return out


def majority(reps):
    # ties go to the more reliable source (by the same measured error rates LIMINAL is given)
    rel = {s: i for i, s in enumerate(sorted(SOURCES, key=lambda s: SOURCES[s][1]))}
    count = {}
    for s, v in reps:
        count.setdefault(v, []).append(s)
    return max(count.items(), key=lambda kv: (len(kv[1]), -min(rel[s] for s in kv[1])))[0]


def measured_reliability(source, cond):
    """What an operator would measure for each source on past, verified applications: 1 - its error rate. In the
    'fraudster' condition the applicant's rate is the population average (fraud is ~1% of BAF applications); nobody
    knows in advance who is a fraudster."""
    err = SOURCES[source][1]
    if source == "applicant_form" and cond == "fraudster":
        err = 0.011 * FRAUDSTER_APPLICANT_ERR[0] + 0.989 * FRAUDSTER_APPLICANT_ERR[1]
    return round(1 - err, 3)


def liminal_resolve(rep, engine, D, cond="indep"):
    claims = [{"quantity": f, "value": float(v), "source": s, "reliability": min(0.99, measured_reliability(s, cond))}
              for f, (_, reps) in rep.items() for s, v in reps]
    if not claims:
        return {}
    q = [{"id": f, "tolerance": 0.001} for f in rep]
    res = engine.decide(D.DecideRequest(quantities=q, claims=claims))
    out = {}
    for d in res["decisions"]:
        v = d["value"]
        if v is not None and d["quantity"] != "income":
            v = int(round(v))
        out[d["quantity"]] = (v, d["trust"])
    return out


def state_for(row, version, rep, lim):
    s = {k: v for k, v in row.items() if k not in ("fraud_bool", "month")}
    for f, (t, reps) in rep.items():
        if version == "true": val = t
        elif version == "applicant": val = dict(reps)["applicant_form"]
        elif version.startswith("majority"): val = majority(reps)
        else: val = lim[f][0]
        s[f] = val
        if version == "liminal_flags": s[f + "_verified"] = lim[f][1] == "trust"
        if version == "majority_flags": s[f + "_sources_agree"] = len({v for _, v in reps}) == 1
    return s


def grayson(state, key):
    body = json.dumps({"model": "grayson-1", "state": state, "questions": QUESTION}, sort_keys=True)
    f = CACHE / f"g_{hashlib.sha1(body.encode()).hexdigest()[:20]}.json"
    if f.exists():
        return json.loads(f.read_text())
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://api.cencori.com/v1/judgments", data=body.encode(), method="POST",
                                         headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                                  "User-Agent": "liminal-research/0.1 (+python)", "Accept": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=60))
            v = {"p": r["answers"]["fraud"]["noul"], "tokens": r.get("usage", {}).get("input_tokens", 0)}
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(v)); tmp.replace(f)
            return v
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503):
                time.sleep(float(e.headers.get("retry-after") or 2 * (attempt + 1))); continue
            raise RuntimeError(f"grayson HTTP {e.code}: {e.read().decode()[:300]}")
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("grayson: too many retries")


def sample(split, n_fraud, n_legit, seed=11):
    """Stratified sample from Base.csv: dev = months 0-5, test = months 6-7."""
    months = range(0, 6) if split == "dev" else range(6, 8)
    cache = OUT / f"sample_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    fr, lg = [], []
    with open(ROOT / "data" / "baf" / "Base.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["month"]) in months:
                (fr if row["fraud_bool"] == "1" else lg).append(row)
    rng = random.Random(seed)
    rows = rng.sample(fr, n_fraud) + rng.sample(lg, n_legit); rng.shuffle(rows)
    cache.write_text(json.dumps(rows))
    print(f"{split}: {len(fr)} fraud / {len(lg)} genuine available; sampled {n_fraud} / {n_legit}")
    return rows


def auc(pos, neg):
    allv = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    ranks, i = {}, 0
    while i < len(allv):                                   # average ranks for ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    r_pos = sum(ranks[k] for k, (_, y) in enumerate(allv) if y == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def recall_at_fpr(pos, neg, fpr=0.05):
    thr = sorted(neg, reverse=True)[max(0, int(len(neg) * fpr) - 1)]
    return sum(p > thr for p in pos) / len(pos)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); ap.add_argument("--cond", default="indep")
    ap.add_argument("--n-fraud", type=int); ap.add_argument("--n-legit", type=int); ap.add_argument("--budget", type=float, default=160)
    ap.add_argument("--workers", type=int, default=24); a = ap.parse_args(); t0 = time.time()
    nf = a.n_fraud or (75 if a.split == "dev" else 200); nl = a.n_legit or (225 if a.split == "dev" else 600)
    if a.split == "test" and (OUT / f"final_test_{a.cond}.json").exists():
        sys.exit(f"test/{a.cond} was already scored once: {OUT / f'final_test_{a.cond}.json'}")
    rows = sample(a.split, nf, nl)
    from liminal_api import decide as D
    engine = D.Engine(ROOT / "models" / "api" / "decide_liminal.pt")
    key = env_key()
    cases = []
    for i, row in enumerate(rows):
        rng = random.Random(f"{a.cond}|{a.split}|{i}")
        rep = reports(row, a.cond, rng)
        lim = liminal_resolve(rep, engine, D, a.cond)
        cases.append((row, rep, lim))
    jobs = [(ci, v, state_for(row, v, rep, lim)) for ci, (row, rep, lim) in enumerate(cases) for v in VERSIONS]
    # identical states (all sources agreed, so several versions match) go to Grayson once
    body = lambda st: json.dumps({"model": "grayson-1", "state": st, "questions": QUESTION}, sort_keys=True)
    uniq = {}
    for ci, v, st in jobs:
        uniq.setdefault(body(st), st)
    todo = {b: st for b, st in uniq.items() if not (CACHE / f"g_{hashlib.sha1(b.encode()).hexdigest()[:20]}.json").exists()}
    print(f"{len(jobs)} judgments, {len(uniq)} distinct states, {len(todo)} not yet asked")
    from concurrent.futures import as_completed, wait, FIRST_COMPLETED
    pool = ThreadPoolExecutor(a.workers); futs = {pool.submit(grayson, st, key): b for b, st in todo.items()}
    errors = 0
    while futs:
        left = a.budget - (time.time() - t0) if a.budget else None
        if left is not None and left <= 0:
            break
        done_set, _ = wait(list(futs), timeout=left, return_when=FIRST_COMPLETED)
        for fu in done_set:
            futs.pop(fu)
            if fu.exception():
                errors += 1; print("error:", str(fu.exception())[:200])
    if futs:
        pool.shutdown(wait=False, cancel_futures=True)
        print(f"[pause] {len(todo) - len(futs)}/{len(todo)} asked this run; run again to continue (answers are cached)")
        os._exit(0)
    pool.shutdown()
    scores = {}
    for ci, v, st in jobs:
        f = CACHE / f"g_{hashlib.sha1(body(st).encode()).hexdigest()[:20]}.json"
        if f.exists():
            scores[(ci, v)] = json.loads(f.read_text())["p"]
    missing = len(jobs) - len(scores)
    if missing:
        print(f"{missing} judgments missing after errors; run again"); return
    # field accuracy of each way of choosing a value
    acc = {m: [0, 0] for m in ("applicant", "majority", "liminal")}
    trust_right = [0, 0]
    for row, rep, lim in cases:
        for f, (t, reps) in rep.items():
            same = (lambda x: abs(float(x) - float(t)) < 1e-9)
            for m, val in (("applicant", dict(reps)["applicant_form"]), ("majority", majority(reps)), ("liminal", lim[f][0])):
                acc[m][0] += same(val); acc[m][1] += 1
            if lim[f][1] == "trust":
                trust_right[0] += same(lim[f][0]); trust_right[1] += 1
    y = [int(r["fraud_bool"]) for r, _, _ in cases]
    report = {"split": a.split, "cond": a.cond, "n": len(cases), "fraud": sum(y),
              "field_accuracy": {m: round(c / n, 4) for m, (c, n) in acc.items()},
              "liminal_trust": {"share": round(trust_right[1] / max(1, sum(n for _, n in [acc['liminal']])), 4),
                                "right": round(trust_right[0] / max(1, trust_right[1]), 4)},
              "grayson": {}}
    for v in VERSIONS:
        pos = [scores[(i, v)] for i in range(len(cases)) if y[i] == 1 and (i, v) in scores]
        neg = [scores[(i, v)] for i in range(len(cases)) if y[i] == 0 and (i, v) in scores]
        report["grayson"][v] = {"auc": round(auc(pos, neg), 4), "recall_at_5pct_fpr": round(recall_at_fpr(pos, neg), 4)}
    name = f"final_test_{a.cond}.json" if a.split == "test" else f"dev_{a.cond}.json"
    (OUT / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
