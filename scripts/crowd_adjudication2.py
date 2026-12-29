"""Adjudication test 2: LIMINAL fed reliabilities LEARNED across all items (Dawid-Skene), not only from gold.
Same data, splits (5 seeds, 10% gold) and scoring as crowd_adjudication.py (SUMMARY BG).
Each claim's reliability = P(true label = a | this worker said a) under the Dawid-Skene model fitted with the gold
answers fixed: the worker's label-specific precision (keeps most of DS's confusion pattern in one number).
Arms: dawid_skene_gold (reference), liminal_gold (BG), liminal_ds (LIMINAL + DS-learned label-specific reliabilities),
liminal_ds_acc (LIMINAL + DS-learned overall accuracy per worker, one number each)."""
import collections, json, math, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowd_adjudication as C


def ds_fit(by, labels, gold, iters=50):
    K = len(labels); L = {l: i for i, l in enumerate(labels)}; items = sorted(by)
    workers = sorted({w for q in by for w, _ in by[q]}); W = {w: i for i, w in enumerate(workers)}
    post = np.zeros((len(items), K))
    for i, q in enumerate(items):
        for w, a in by[q]: post[i, L[a]] += 1
        post[i] /= post[i].sum()
    for _ in range(iters):
        for i, q in enumerate(items):
            if q in gold: post[i] = 0; post[i, L[gold[q]]] = 1
        prior = post.mean(0) + 1e-6
        conf = np.full((len(workers), K, K), 0.01)
        for i, q in enumerate(items):
            for w, a in by[q]: conf[W[w], :, L[a]] += post[i]
        conf /= conf.sum(2, keepdims=True)
        logp = np.tile(np.log(prior), (len(items), 1))
        for i, q in enumerate(items):
            for w, a in by[q]: logp[i] += np.log(conf[W[w], :, L[a]])
        post = np.exp(logp - logp.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)
    for i, q in enumerate(items):
        if q in gold: post[i] = 0; post[i, L[gold[q]]] = 1
    return {q: post[i] for i, q in enumerate(items)}, conf, prior / prior.sum(), W, L


def run(name, seed, engine, D):
    by, T, labels = C.load(name); K = len(labels)
    items = sorted(T); rng = random.Random(seed)
    gold = set(rng.sample(items, max(1, len(items) // 10))); test = [q for q in items if q not in gold]   # same as BG
    if len(test) > 2500:      # product: a fixed random 2,500 of its ~7,500 test items per split (same items for every arm)
        test = random.Random(1000 + seed).sample(test, 2500)
    acc = collections.defaultdict(lambda: [1, 2])
    for q in gold:
        for w, a in by[q]: acc[w][0] += a == T[q]; acc[w][1] += 1
    mean_rel = float(np.mean([c / n for c, n in acc.values()])) if acc else 0.7
    rel_gold = lambda w: min(0.95, max(0.05, acc[w][0] / acc[w][1])) if w in acc else mean_rel
    post, conf, prior, W, L = ds_fit(by, labels, {q: T[q] for q in gold})
    def rel_label(w, a):        # P(true = a | worker said a)
        col = conf[W[w], :, L[a]] * prior
        return float(min(0.95, max(0.05, col[L[a]] / col.sum())))
    def rel_acc(w):             # worker's overall accuracy under DS
        return float(min(0.95, max(0.05, (np.diag(conf[W[w]]) * prior).sum())))
    arms = {"liminal_gold": lambda w, a: rel_gold(w), "liminal_ds": rel_label, "liminal_ds_acc": lambda w, a: rel_acc(w)}
    res = collections.defaultdict(int); trust = {k: [] for k in arms}; dsc = []
    for q in test:
        p = post[q]; dsc.append((float(p.max()), labels[int(p.argmax())] == T[q])); res["dawid_skene_gold"] += labels[int(p.argmax())] == T[q]
        for arm, rf in arms.items():
            claims = [{"quantity": "y", "value": float(labels.index(a)), "source": f"w{w}", "reliability": rf(w, a)} for w, a in by[q]]
            d = engine.decide(D.DecideRequest(claims=claims))["decisions"][0]
            ok = d["value"] is not None and labels[int(round(d["value"]))] == T[q]
            res[arm] += ok; trust[arm].append((d["trust"] == "trust", ok))
    n = len(test); out = {m: round(c / n, 4) for m, c in res.items()}; out["n_test"] = n
    for arm, tl in trust.items():
        cov = sum(t for t, _ in tl) / n; prec = sum(ok for t, ok in tl if t) / max(1, sum(t for t, _ in tl))
        k = int(round(cov * n)); top = sorted(dsc, key=lambda x: -x[0])[:k]
        out[f"{arm}_trust"] = {"coverage": round(cov, 4), "precision": round(prec, 4),
                               "ds_precision_same_coverage": round(sum(ok for _, ok in top) / max(1, k), 4)}
    return out


if __name__ == "__main__":
    from liminal_api import decide as D
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    many = "--many" in sys.argv          # the many-report model (results/many_train/s0, v2 features; SUMMARY BI)
    engine = (D.Engine(C.ROOT / "results" / "many_train" / "s0" / "best.pt", features="v2") if many
              else D.Engine(C.ROOT / "models" / "api" / "decide_liminal.pt"))
    PFX = "v3_" if many else "v2_"; t0 = time.time()
    for name in args or ["duck", "dog", "face", "product"]:
        runs = []
        for s in range(5):
            fs = C.OUT / f"{PFX}{name}_s{s}.json"
            if not fs.exists():
                if time.time() - t0 > 100: print(name, f"[pause] at split {s}"); sys.exit()
                fs.write_text(json.dumps(run(name, s, engine, D)))
            runs.append(json.loads(fs.read_text()))
        m = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in ("dawid_skene_gold", "liminal_gold", "liminal_ds", "liminal_ds_acc")}
        sd = {k + "_sd": round(float(np.std([r[k] for r in runs])), 4) for k in ("liminal_gold", "liminal_ds")}
        tr = {arm: {k: round(float(np.mean([r[f"{arm}_trust"][k] for r in runs])), 4) for k in ("coverage", "precision", "ds_precision_same_coverage")}
              for arm in ("liminal_gold", "liminal_ds", "liminal_ds_acc")}
        (C.OUT / f"{PFX}{name}.json").write_text(json.dumps({"mean": m, "sd": sd, "trust": tr, "runs": runs}, indent=1))
        print(name, json.dumps(m), json.dumps(sd), "| trust", json.dumps(tr["liminal_ds"]))
