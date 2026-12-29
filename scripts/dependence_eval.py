"""Phase 1 (SUMMARY BL): dependence-aware weighting of agents, BP-TD style (Berti-Equille 2026, arXiv 2611.04805).

Agents reading the same input repeat each other's mistakes. On the dev split, for each agent pair, c_ab = how often
they give the SAME wrong answer, relative to the rarer of their wrong answers (smoothed). Each agent's weight is
w_a = 1 / (1 + lam * sum_b c_ab); lam is chosen on dev (lam = 0 is the plain reliability-weighted vote).
Arms: majority, weighted (naive Bayes with dev accuracies), decorrelated weighted, LIMINAL decide with dev
reliabilities, LIMINAL with decorrelated reliabilities (logit scaled by w_a). Data already collected: MATH-500
numeric, GSM8K (orchestration test), CORD-v2 receipt fields (each field one question). Ten random dev/test resplits
of each pool (dev size as in the original split); only contested items need LIMINAL.
  python scripts/dependence_eval.py DATASET [--splits 10]  -> results/dependence/DATASET.json (resumable)
"""
import argparse, importlib, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import liminal_api.decide as D

OUT = ROOT / "results" / "dependence"; LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def items(ds):
    if ds in ("math500", "gsm8k"):
        os.environ["ORCH_DATASET"] = ds
        import orchestrate_collect as C; importlib.reload(C)
        B = json.loads((C.OUT / "cache_bundle.json").read_text()); out = []
        for x in C.questions():
            out.append({"id": x["id"], "gold": x["gold"], "dev0": x["split"] == "dev",
                        "ans": {m: C.parse(B[f"{m.replace('/', '_')}__{x['id']}"]["text"]) for m in C.AGENTS}})
        return out
    import receipts_eval as E, receipts_collect as R
    out = []
    for r in E.load():
        for f, g in r["gold"].items():
            out.append({"id": f"{r['id']}:{f}", "gold": g, "dev0": r["split"] == "dev", "field": f,
                        "ans": {m: E.val(r["ex"][m], f) for m in R.AGENTS}})
    return out


def same(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6


def logit(p):
    p = min(max(p, 0.02), 0.98); return math.log(p / (1 - p))


def fit(dev, agents):
    rel = {a: (sum(same(x["ans"][a], x["gold"]) for x in dev if x["ans"][a] is not None) + 1) /
              (sum(1 for x in dev if x["ans"][a] is not None) + 2) for a in agents}
    wrong = {a: sum(1 for x in dev if x["ans"][a] is not None and not same(x["ans"][a], x["gold"])) for a in agents}
    c = {}
    for a in agents:
        for b in agents:
            if a < b:
                sw = sum(1 for x in dev if same(x["ans"][a], x["ans"][b]) and not same(x["ans"][a], x["gold"]))
                c[a, b] = c[b, a] = sw / (min(wrong[a], wrong[b]) + 1)
    return rel, c


def weights(c, agents, lam):
    return {a: 1 / (1 + lam * sum(c[a, b] for b in agents if b != a)) for a in agents}


def vote(x, score):
    g = defaultdict(float); n = defaultdict(int)
    for a, v in x["ans"].items():
        if v is not None: g[float(v)] += score(a); n[float(v)] += 1
    return max(g, key=lambda v: (g[v], n[v])) if g else None


def liminal(eng, x, rel):
    cl = [{"quantity": "q", "value": float(v), "source": a.split("/")[-1], "reliability": round(min(max(rel[a], 0.05), 0.97), 4)}
          for a, v in x["ans"].items() if v is not None]
    if not cl: return None
    if len({c["value"] for c in cl}) == 1: return cl[0]["value"]
    return eng.decide(D.DecideRequest(quantities=[{"id": "q", "tolerance": 0.0}], claims=cl))["decisions"][0]["value"]


def groups_of(c, agents, tau=0.5):
    """agents whose same-wrong rate c_ab >= tau are one bloc (union-find)"""
    par = {a: a for a in agents}
    def f(a):
        while par[a] != a: a = par[a]
        return a
    for (p, q), v in c.items():
        if v >= tau: par[f(p)] = f(q)
    return {a: f(a) for a in agents}


def liminal_grouped(eng, x, rel, grp):
    """one claim per (bloc, value): a bloc that agrees counts once, at its best member's reliability"""
    best = {}
    for a, v in x["ans"].items():
        if v is None: continue
        k = (grp[a], float(v))
        if k not in best or rel[a] > rel[best[k]]: best[k] = a
    return liminal(eng, {"ans": {a: x["ans"][a] for a in best.values()}}, rel)


def acc(xs, pick):
    return sum(same(pick(x), x["gold"]) for x in xs) / len(xs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--budget", type=float, default=150); ap.add_argument("--clone", default="")
    a = ap.parse_args(); t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"{a.ds}{'_clone_' + a.clone.replace(':', 'x') if a.clone else ''}.json"
    res = json.loads(f.read_text()) if f.exists() else {"splits": {}}
    xs = items(a.ds)
    if a.clone:            # stress test: k exact copies of one agent (the same model sampled again at temperature 0)
        who, k = a.clone.split(":"); src = next(m for m in xs[0]["ans"] if who in m)
        for x in xs:
            for i in range(int(k)): x["ans"][f"{src}#copy{i + 1}"] = x["ans"][src]
    agents = sorted(xs[0]["ans"]); ndev = sum(x["dev0"] for x in xs)
    eng = D.Engine(ROOT / "models" / "api" / "decide_liminal.pt", fit_batch=True)
    for s in range(a.splits):
        if str(s) in res["splits"]: continue
        if time.time() - t0 > a.budget: break
        if s == 0:
            dev = [x for x in xs if x["dev0"]]; test = [x for x in xs if not x["dev0"]]
        else:
            idx = list(range(len(xs))); random.Random(s).shuffle(idx)
            dev = [xs[i] for i in idx[:ndev]]; test = [xs[i] for i in idx[ndev:]]
        rel, c = fit(dev, agents)
        lam = max(LAMS, key=lambda l: (acc(dev, lambda x: vote(x, lambda m: weights(c, agents, l)[m] * logit(rel[m]))), -l))
        w = weights(c, agents, lam)
        grp = groups_of(c, agents)
        reld = {m: 1 / (1 + math.exp(-w[m] * logit(rel[m]))) for m in agents}
        r = {"lam": lam, "weights": {m.split("/")[-1]: round(w[m], 3) for m in agents},
             "c": {f"{p.split('/')[-1]}|{q.split('/')[-1]}": round(v, 3) for (p, q), v in c.items() if p < q},
             "majority": acc(test, lambda x: vote(x, lambda m: 1 + 1e-6 * rel[m])),
             "weighted": acc(test, lambda x: vote(x, lambda m: logit(rel[m]))),
             "decorrelated": acc(test, lambda x: vote(x, lambda m: w[m] * logit(rel[m]))),
             "liminal": acc(test, lambda x: liminal(eng, x, rel)),
             "liminal_decorrelated": acc(test, lambda x: liminal(eng, x, reld)),
             "liminal_grouped": acc(test, lambda x: liminal_grouped(eng, x, rel, grp)),
             "blocs": sorted({tuple(sorted(m.split("/")[-1] for m in agents if grp[m] == g)) for g in set(grp.values()) if sum(grp[m] == g for m in agents) > 1}),
             "best_agent": acc(test, lambda x: x["ans"][max(agents, key=lambda m: rel[m])])}
        res["splits"][str(s)] = r; f.write_text(json.dumps(res, indent=1))
        print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("c", "weights", "blocs")}, flush=True)
    done = len(res["splits"])
    if done >= a.splits:
        arms = ["best_agent", "majority", "weighted", "decorrelated", "liminal", "liminal_decorrelated", "liminal_grouped"]
        sp = list(res["splits"].values())
        m = lambda k: sum(r[k] for r in sp) / len(sp)
        sd = lambda k: (sum((r[k] - m(k)) ** 2 for r in sp) / (len(sp) - 1)) ** 0.5
        res["mean"] = {k: round(m(k), 4) for k in arms}; res["sd"] = {k: round(sd(k), 4) for k in arms}
        diff = lambda k1, k2: [r[k1] - r[k2] for r in sp]
        res["paired"] = {p: {"mean": round(sum(diff(*p.split(" - "))) / len(sp), 4),
                             "wins": sum(d > 1e-9 for d in diff(*p.split(" - "))), "losses": sum(d < -1e-9 for d in diff(*p.split(" - ")))}
                         for p in ["decorrelated - weighted", "liminal_decorrelated - liminal", "liminal_decorrelated - decorrelated", "decorrelated - best_agent", "liminal_grouped - liminal", "liminal_grouped - weighted"]}
        f.write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("mean", "sd", "paired")}, indent=1))
    sys.exit(0 if done >= a.splits else 3)


if __name__ == "__main__":
    main()
