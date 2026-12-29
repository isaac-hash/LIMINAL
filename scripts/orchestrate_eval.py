"""Multi-agent orchestration test, step 2: score the orchestrators.

Five cheap agents answer each GSM8K problem. An orchestrator must (a) pick the final answer and (b) decide when the
pick is safe to accept versus when to escalate to a stronger model. Everything that is fitted (agent reliabilities,
LIMINAL's temperature, every confidence threshold) is fitted on the 400-problem dev split; the 919-problem test split
is scored once.

  python scripts/orchestrate_eval.py            -> results/orchestrate/result.json + printed tables
"""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import orchestrate_collect as C
import liminal_api.decide as D

OUT = C.OUT


def same(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6


def load():
    B = json.loads((OUT / "cache_bundle.json").read_text())
    rows = []
    for x in C.questions():
        r = {"id": x["id"], "split": x["split"], "gold": x["gold"], "ans": {}, "cost": 0.0}
        for m in C.AGENTS:
            g = B[f"{m.replace('/', '_')}__{x['id']}"]
            r["ans"][m] = C.parse(g["text"]); r["cost"] += g["cost"]
        g = B[f"STRONG__{x['id']}"]; r["strong"], r["strong_cost"] = C.parse(g["text"]), g["cost"]
        if f"JUDGE__{x['id']}" in B:
            g = B[f"JUDGE__{x['id']}"]; r["judge"], r["judge_cost"] = C.parse(g["text"]), g["cost"]
        rows.append(r)
    return rows


def groups(r):
    """distinct answers -> list of agents that gave it (None answers dropped)"""
    g = defaultdict(list)
    for m, a in r["ans"].items():
        if a is not None:
            g[float(a)].append(m)
    return g


def logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3); return math.log(p / (1 - p))


def methods(r, rel, best, engines):
    """returns {method: (answer, confidence score in [0,1] used for escalation, extra_cost)}"""
    g = groups(r); out = {}
    if not g:
        for k in ["best_agent", "majority", "weighted", "judge"] + list(engines):
            out[k] = (None, 0.0, 0.0)
        return out
    n = sum(len(v) for v in g.values())
    out["best_agent"] = (r["ans"][best], None, 0.0)
    maj = max(g, key=lambda v: (len(g[v]), max(rel[m] for m in g[v])))
    out["majority"] = (maj, len(g[maj]) / 5, 0.0)
    # weighted vote = naive-Bayes posterior under independent agents with dev accuracies (uniform wrong-answer spread)
    sc = {v: sum(logit(rel[m]) for m in ms) for v, ms in g.items()}
    wv = max(sc, key=sc.get); z = sum(math.exp(s - sc[wv]) for s in sc.values())
    out["weighted"] = (wv, 1 / z, 0.0)
    if len(g) == 1:
        out["judge"] = (maj, 1.0, 0.0)
    else:
        out["judge"] = (r.get("judge"), None, r.get("judge_cost", 0.0))
    for name, eng in engines.items():
        claims = [{"quantity": "answer", "value": float(a), "source": m.split("/")[-1], "reliability": rel[m]}
                  for m, a in r["ans"].items() if a is not None]
        d = eng.decide(D.DecideRequest(claims=claims))["decisions"][0]
        out[name] = (d["value"], d["confidence"], 0.0, d["trust"])
    return out


def run_engines(rows, rel, best, engines):
    for r in rows:
        r["m"] = methods(r, rel, best, engines)


def accuracy(rows, k):
    return sum(same(r["m"][k][0], r["gold"]) for r in rows) / len(rows)


def escalate(rows, k, thr):
    """accept the orchestrator's pick when its score >= thr, else use the strong model's answer"""
    acc = cost = esc = 0
    for r in rows:
        a, s = r["m"][k][0], r["m"][k][1]
        base = r["cost"] + r["m"][k][2]
        if s is None or s < thr or a is None:
            esc += 1; acc += same(r["strong"], r["gold"]); cost += base + r["strong_cost"]
        else:
            acc += same(a, r["gold"]); cost += base
    n = len(rows); return {"accuracy": round(acc / n, 4), "escalated": round(esc / n, 4), "cost_per_1k": round(1000 * cost / n, 4)}


def thr_for_rate(rows, k, rate):
    """smallest threshold on dev that escalates at most `rate` of items"""
    s = sorted((r["m"][k][1] if r["m"][k][1] is not None else -1) for r in rows)
    i = min(len(s) - 1, max(0, int(math.ceil(rate * len(s))) - 1))
    return s[i] + 1e-9 if rate > 0 else -1


def thr_for_precision(rows, k, target):
    """lowest threshold on dev whose accepted items are >= target correct (accept-set precision)"""
    cand = sorted({r["m"][k][1] for r in rows if r["m"][k][1] is not None})
    for t in cand:
        acc = [same(r["m"][k][0], r["gold"]) for r in rows if r["m"][k][1] is not None and r["m"][k][1] >= t]
        if acc and sum(acc) / len(acc) >= target:
            return t
    return 2.0


def fit_temperature(rows, eng_name, engine, rel):
    """temperature for LIMINAL's softmax, fitted on dev contested items by NLL of the gold answer"""
    best = (1.0, 1e9)
    for T in [0.5, 0.75, 1.0, 1.25, 1.5, 2, 2.5, 3, 4, 6]:
        engine.temperature = T; nll = 0; n = 0
        for r in rows:
            g = groups(r)
            if len(g) < 2 or not any(same(v, r["gold"]) for v in g):
                continue
            claims = [{"quantity": "answer", "value": float(a), "source": m.split("/")[-1], "reliability": rel[m]}
                      for m, a in r["ans"].items() if a is not None]
            d = engine.decide(D.DecideRequest(claims=claims))["decisions"][0]
            p = next((c["probability"] for c in d["candidates"] if same(c["value"], r["gold"])), 0.0)
            nll -= math.log(max(p, 1e-6)); n += 1
        if nll / max(n, 1) < best[1]:
            best = (T, nll / max(n, 1))
    engine.temperature = best[0]
    return best


def main():
    rows = load()
    dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    rel = {m: sum(same(r["ans"][m], r["gold"]) for r in dev) / len(dev) for m in C.AGENTS}
    best = max(rel, key=rel.get)
    engines = {"liminal_v1": D.Engine(ROOT / "models" / "api" / "decide_liminal.pt", fit_batch=True),
               "liminal_v2": D.Engine(ROOT / "results" / "many_train" / "s0" / "best.pt", features="v2", fit_batch=True)}
    res = {"n_dev": len(dev), "n_test": len(test), "agents": {m: {"dev_accuracy": round(v, 4)} for m, v in rel.items()}}
    for m in C.AGENTS:
        res["agents"][m]["test_accuracy"] = round(sum(same(r["ans"][m], r["gold"]) for r in test) / len(test), 4)
    res["strong"] = {"model": C.STRONG, "test_accuracy": round(sum(same(r["strong"], r["gold"]) for r in test) / len(test), 4),
                     "cost_per_1k": round(1000 * sum(r["strong_cost"] for r in test) / len(test), 4)}
    res["agents_cost_per_1k"] = round(1000 * sum(r["cost"] for r in test) / len(test), 4)
    res["oracle_any_agent_right"] = round(sum(any(same(a, r["gold"]) for a in r["ans"].values()) for r in test) / len(test), 4)

    # calibrate LIMINAL for this setting on dev (temperature), as an orchestrator would at deployment
    res["temperature"] = {}
    for k, e in engines.items():
        T, nll = fit_temperature(dev, k, e, rel); res["temperature"][k] = {"T": T, "dev_nll": round(nll, 4)}
    run_engines(dev, rel, best, engines); run_engines(test, rel, best, engines)

    keys = ["best_agent", "majority", "weighted", "judge", "liminal_v1", "liminal_v2"]
    res["pick_accuracy_test"] = {k: round(accuracy(test, k), 4) for k in keys}
    judge_rows = [r for r in test if len(groups(r)) > 1]
    res["judge"] = {"model": C.JUDGE, "called_on": round(len(judge_rows) / len(test), 4),
                    "cost_per_1k": round(1000 * sum(r.get("judge_cost", 0) for r in test) / len(test), 4)}

    # LIMINAL's own TRUST label, as returned by the API
    res["trust_label_test"] = {}
    for k in ["liminal_v1", "liminal_v2"]:
        tr = [r for r in test if len(r["m"][k]) > 3 and r["m"][k][3] == "trust"]
        res["trust_label_test"][k] = {"coverage": round(len(tr) / len(test), 4),
                                      "precision": round(sum(same(r["m"][k][0], r["gold"]) for r in tr) / max(1, len(tr)), 4)}
        # escalate every CHECK item
        acc = cost = 0
        for r in test:
            if len(r["m"][k]) > 3 and r["m"][k][3] == "trust":
                acc += same(r["m"][k][0], r["gold"]); cost += r["cost"]
            else:
                acc += same(r["strong"], r["gold"]); cost += r["cost"] + r["strong_cost"]
        res["trust_label_test"][k]["escalate_check"] = {"accuracy": round(acc / len(test), 4),
                                                         "escalated": round(1 - len(tr) / len(test), 4),
                                                         "cost_per_1k": round(1000 * cost / len(test), 4)}

    # escalation curves: thresholds fitted on dev, applied to test
    scored = ["majority", "weighted", "liminal_v1", "liminal_v2"]
    res["escalation_fixed_rate"] = {}
    for rate in [0.05, 0.1, 0.15, 0.2, 0.3]:
        res["escalation_fixed_rate"][str(rate)] = {k: escalate(test, k, thr_for_rate(dev, k, rate)) for k in scored}
    res["escalation_target_precision"] = {}
    for tgt in [0.98, 0.99, 0.995]:
        res["escalation_target_precision"][str(tgt)] = {}
        for k in scored:
            t = thr_for_precision(dev, k, tgt)
            res["escalation_target_precision"][str(tgt)][k] = {"threshold": round(t, 4), **escalate(test, k, t)}
    # judge + escalate nothing / judge then strong on disagreement
    acc = sum(same(r["strong"] if len(groups(r)) > 1 else r["m"]["judge"][0], r["gold"]) for r in test) / len(test)
    res["escalate_all_disagreements"] = {"accuracy": round(acc, 4), "escalated": round(len(judge_rows) / len(test), 4),
                                         "cost_per_1k": round(1000 * sum(r["cost"] + (r["strong_cost"] if len(groups(r)) > 1 else 0) for r in test) / len(test), 4)}
    # where they differ: contested items only
    cont = [r for r in test if len(groups(r)) > 1]
    res["pick_accuracy_contested"] = {"n": len(cont), **{k: round(accuracy(cont, k), 4) for k in keys}}
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
