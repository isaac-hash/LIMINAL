"""Adjudication test: several labellers disagree; which label is true, and when can we trust it?

Data: classic crowdsourcing benchmarks with true labels, from the truth-inference survey repository (Zheng et al.,
VLDB 2017; github.com/zhydhkcws/crowd_truth_infer; no licence file - research benchmarking only): duck (Bluebirds,
binary), product (record matching, binary), dog (4 breeds), face (4 sentiments). data/crowd/ (not committed).
Protocol: per split (5 seeds), 10% of items are gold questions with known answers (as labelling platforms use);
the other 90% are scored. Worker reliability = smoothed accuracy on gold; unseen workers get the mean.
Methods: majority vote; weighted vote (log-odds weights from gold reliability); Dawid-Skene EM (unsupervised; the
standard); Dawid-Skene with gold answers fixed (semi-supervised: the fair match); LIMINAL decide with gold reliabilities.
Trust: LIMINAL `trust` precision vs Dawid-Skene (gold) at the same coverage (its most confident items).
"""
import csv, collections, json, math, random, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "crowd"; OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    A = list(csv.reader(open(ROOT / "data" / "crowd" / name / "answer.csv")))[1:]
    T = dict(list(csv.reader(open(ROOT / "data" / "crowd" / name / "truth.csv")))[1:])
    by = collections.defaultdict(list)
    for q, w, a in A:
        by[q].append((w, a))
    labels = sorted({a for _, _, a in A} | set(T.values()))
    return by, T, labels


def dawid_skene(by, labels, gold=None, iters=50):
    """Classic DS EM with full confusion matrices; gold items (dict q->label) are clamped if given."""
    K = len(labels); L = {l: i for i, l in enumerate(labels)}; items = sorted(by); workers = sorted({w for q in by for w, _ in by[q]})
    W = {w: i for i, w in enumerate(workers)}
    post = np.zeros((len(items), K))
    for i, q in enumerate(items):                                   # init: vote shares
        for w, a in by[q]: post[i, L[a]] += 1
        post[i] /= post[i].sum()
    for _ in range(iters):
        if gold:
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
    if gold:
        for i, q in enumerate(items):
            if q in gold: post[i] = 0; post[i, L[gold[q]]] = 1
    return {q: post[i] for i, q in enumerate(items)}


def run(name, seed, engine, D):
    by, T, labels = load(name); K = len(labels)
    items = sorted(T); rng = random.Random(seed)
    gold = set(rng.sample(items, max(1, len(items) // 10))); test = [q for q in items if q not in gold]
    acc = collections.defaultdict(lambda: [1, 2])                 # Laplace-smoothed accuracy on gold
    for q in gold:
        for w, a in by[q]: acc[w][0] += a == T[q]; acc[w][1] += 1
    mean_rel = float(np.mean([c / n for c, n in acc.values()])) if acc else 0.7
    rel = lambda w: min(0.95, max(0.05, acc[w][0] / acc[w][1])) if w in acc else mean_rel
    wt = lambda w: math.log(max(1e-6, (K - 1) * rel(w) / max(1e-6, 1 - rel(w))))
    ds_u = dawid_skene(by, labels); ds_g = dawid_skene(by, labels, gold={q: T[q] for q in gold})
    res = collections.defaultdict(int); lim_conf = []; dsg_conf = []
    for q in test:
        votes = collections.Counter(a for _, a in by[q])
        top = max(votes.values()); mv = sorted(l for l, c in votes.items() if c == top)[rng.randrange(sum(1 for c in votes.values() if c == top))]
        res["majority"] += mv == T[q]
        score = collections.defaultdict(float)
        for w, a in by[q]: score[a] += wt(w)
        res["weighted_vote"] += max(score, key=score.get) == T[q]
        res["dawid_skene"] += labels[int(ds_u[q].argmax())] == T[q]
        p = ds_g[q]; res["dawid_skene_gold"] += labels[int(p.argmax())] == T[q]; dsg_conf.append((float(p.max()), labels[int(p.argmax())] == T[q]))
        claims = [{"quantity": "y", "value": float(labels.index(a)), "source": f"w{w}", "reliability": rel(w)} for w, a in by[q]]
        d = engine.decide(D.DecideRequest(claims=claims))["decisions"][0]
        ok = d["value"] is not None and labels[int(round(d["value"]))] == T[q]
        res["liminal"] += ok; lim_conf.append((d["trust"] == "trust", ok))
    n = len(test); out = {m: round(c / n, 4) for m, c in res.items()}
    cov = sum(t for t, _ in lim_conf) / n
    lim_prec = sum(ok for t, ok in lim_conf if t) / max(1, sum(t for t, _ in lim_conf))
    k = int(round(cov * n)); top = sorted(dsg_conf, key=lambda x: -x[0])[:k]
    ds_prec = sum(ok for _, ok in top) / max(1, k)
    out.update({"n_test": n, "trust_coverage": round(cov, 4), "liminal_trust_precision": round(lim_prec, 4),
                "ds_gold_precision_same_coverage": round(ds_prec, 4)})
    return out


if __name__ == "__main__":
    from liminal_api import decide as D
    engine = D.Engine(ROOT / "models" / "api" / "decide_liminal.pt")
    names = sys.argv[1:] or ["duck", "dog", "face", "product"]
    for name in names:
        f = OUT / f"{name}.json"
        if f.exists():
            print(name, "done"); continue
        t0 = time.time(); runs = []
        for s in range(5):                                         # one split per file, so long datasets resume
            fs = OUT / f"{name}_s{s}.json"
            if not fs.exists():
                if time.time() - t0 > 100:
                    print(name, f"[pause] at split {s}"); sys.exit()
                fs.write_text(json.dumps(run(name, s, engine, D)))
            runs.append(json.loads(fs.read_text()))
        summ = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
        summ.update({k + "_sd": round(float(np.std([r[k] for r in runs])), 4) for k in ("liminal", "dawid_skene_gold", "dawid_skene", "majority")})
        f.write_text(json.dumps({"mean": summ, "runs": runs}, indent=1)); print(name, json.dumps(summ), f"{time.time()-t0:.0f}s")
