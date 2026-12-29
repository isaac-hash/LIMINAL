"""Multi-agent document pipeline test, step 2: combine five agents' receipt extractions.

Arms (all reliabilities and choices fitted on dev; test scored once):
  best_agent        the single agent with the most fully-correct dev receipts
  majority          per-field plurality (ties -> best agent)
  weighted          per-field naive-Bayes vote with per-agent, per-field dev accuracies
  consistent_vote   the strong rule baseline: per field, vote only among agents whose own extraction adds up
                    (subtotal+tax+service-discount=total, cash-change=total); weighted vote if none adds up
  liminal_claims    LIMINAL decide with the field claims only (no arithmetic)
  liminal_checks    + each agent's arithmetic as checks, + each agent's item sum as a claim on the subtotal
  (and the same two with liminal/decide-many)
Auto-accept policies (a receipt is accepted when every field is accepted): unanimity, consistent_vote's pick adds up,
LIMINAL 'trust' on every field.
  python scripts/receipts_eval.py -> results/receipts/result.json
"""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import receipts_collect as R
import liminal_api.decide as D

OUT = R.OUT
F = R.FIELDS
GROUP = {}          # reader -> group name for the `group` claim field (SUMMARY BP); empty = every reader independent


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m: return None
    try: j = json.loads(m.group(0))
    except Exception:
        try: j = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception: return None
    if not isinstance(j, dict): return None
    out = {f: R.amount(j.get(f)) for f in F}
    items = [R.amount(it.get("price")) for it in (j.get("items") or []) if isinstance(it, dict)]
    items = [x for x in items if x is not None]
    out["items_sum"] = sum(items) if items else None
    return out


def adds_up(e):
    if e is None or e["total"] is None: return False
    ok = True
    if e["subtotal"] is not None:
        ok &= e["subtotal"] + (e["tax"] or 0) + (e["service"] or 0) - (e["discount"] or 0) == e["total"]
    if e["cash"] is not None and e["change"] is not None:
        ok &= e["cash"] - e["change"] == e["total"]
    return ok


def printed(text):
    return {R.amount(t) for t in re.findall(r"\d[\d.,]*", text)} - {None}


def load():
    B = json.loads((OUT / "cache_bundle.json").read_text()); rows = []
    for r in R.receipts():
        seen = printed(r["text"])
        r["dropped"] = {f: v for f, v in r["gold"].items() if v not in seen}
        r["gold"] = {f: v for f, v in r["gold"].items() if v in seen}
        if "total" not in r["gold"]:
            continue
        r["ex"] = {m: parse(B[f"{m.replace('/', '_')}__{r['id']}"]["text"]) for m in R.AGENTS}
        r["cost"] = sum(B[f"{m.replace('/', '_')}__{r['id']}"]["cost"] for m in R.AGENTS)
        rows.append(r)
    return rows


def val(e, f):
    return None if e is None else e.get(f)


def logit(p):
    p = min(max(p, 0.02), 0.98); return math.log(p / (1 - p))


def vote(r, f, agents, rel, weighted, best):
    g = defaultdict(list)
    for m in agents:
        v = val(r["ex"][m], f)
        if v is not None: g[v].append(m)
    if not g: return None
    if weighted:
        return max(g, key=lambda v: sum(logit(rel[m][f]) for m in g[v]))
    top = max(len(x) for x in g.values()); c = [v for v in g if len(g[v]) == top]
    bv = val(r["ex"][best], f)
    return bv if bv in c else c[0]


def request(r, rel, rel_items, checks, items=False):
    claims, cks = [], []
    reported = {f for m in R.AGENTS for f in F if val(r["ex"][m], f) is not None}
    for m in R.AGENTS:
        e = r["ex"][m]
        if e is None: continue
        src = m.split("/")[-1]
        for f in F:
            if e[f] is not None:
                claims.append({"quantity": f, "value": e[f], "source": src, "reliability": round(min(max(rel[m][f], 0.3), 0.97), 3),
                               **({"group": GROUP[m]} if m in GROUP else {})})
        if not checks: continue
        tgt = "subtotal" if "subtotal" in reported else "total"
        if items and e["items_sum"] is not None:
            claims.append({"quantity": tgt, "value": e["items_sum"], "source": src + "-items",
                           "reliability": round(min(max(rel_items[m], 0.3), 0.97), 3)})
        rl = round(min(max(rel[m]["total"], 0.3), 0.97), 3)
        if e["total"] is not None and e["subtotal"] is not None and not e["discount"]:
            parts = ["subtotal"] + [f for f in ("tax", "service") if e[f] is not None]
            if len(parts) >= 2:
                cks.append({"kind": "sum", "quantities": parts, "value": e["total"], "tolerance": 0.0, "source": src, "reliability": rl})
            else:
                cks.append({"kind": "diff", "quantities": ["total", "subtotal"], "value": 0, "tolerance": 0.0, "source": src, "reliability": rl})
        if e["total"] is not None and e["cash"] is not None and e["change"] is not None:
            cks.append({"kind": "diff", "quantities": ["cash", "change"], "value": e["total"], "tolerance": 0.0, "source": src, "reliability": rl})
    qs = [{"id": f, "tolerance": 0.0} for f in F if f in reported]
    return D.DecideRequest(quantities=qs, claims=claims, checks=cks) if claims else None


def run_liminal(r, eng, rel, rel_items, checks, items=False):
    req = request(r, rel, rel_items, checks, items)
    if req is None: return {}, {}
    out = eng.decide(req)
    return ({d["quantity"]: (int(round(d["value"])) if d.get("value") is not None else None) for d in out["decisions"]},
            {d["quantity"]: d["trust"] for d in out["decisions"]})


def score(rows, picks):
    fld = sum(picks[r["id"]].get(f) == v for r in rows for f, v in r["gold"].items())
    n = sum(len(r["gold"]) for r in rows)
    rec = sum(all(picks[r["id"]].get(f) == v for f, v in r["gold"].items()) for r in rows)
    tot = sum(picks[r["id"]].get("total") == r["gold"]["total"] for r in rows)
    return {"field_acc": round(fld / n, 4), "receipt_all_correct": round(rec / len(rows), 4), "total_acc": round(tot / len(rows), 4)}


def gate(rows, picks, accept):
    acc = [r for r in rows if accept[r["id"]]]
    wrong = sum(not all(picks[r["id"]].get(f) == v for f, v in r["gold"].items()) for r in acc)
    return {"auto_accepted": round(len(acc) / len(rows), 4), "wrong_among_accepted": wrong,
            "precision": round(1 - wrong / max(1, len(acc)), 4)}


def main():
    rows = load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    rel = {m: {f: (sum(val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and val(r["ex"][m], f) is not None) + 2) for f in F} for m in R.AGENTS}
    def items_ok(r, m):
        t = r["gold"].get("subtotal", r["gold"]["total"]); return val(r["ex"][m], "items_sum") == t
    rel_items = {m: (sum(items_ok(r, m) for r in dev if val(r["ex"][m], "items_sum") is not None) + 1) /
                 (sum(1 for r in dev if val(r["ex"][m], "items_sum") is not None) + 2) for m in R.AGENTS}
    full = {m: sum(all(val(r["ex"][m], f) == v for f, v in r["gold"].items()) for r in dev) / len(dev) for m in R.AGENTS}
    best = max(full, key=full.get)
    res = {"n_dev": len(dev), "n_test": len(test), "gold_fields_dropped_not_printed": sum(len(r["dropped"]) for r in rows), "agents": {}, "best_agent": best,
           "agent_cost_per_1k_receipts": round(1000 * sum(r["cost"] for r in test) / len(test), 4),
           "item_sum_reliability_dev": {m: round(v, 3) for m, v in rel_items.items()}}
    for m in R.AGENTS:
        res["agents"][m] = {"dev_receipt_all_correct": round(full[m], 4), **score(test, {r["id"]: (r["ex"][m] or {}) for r in test}),
                            "adds_up_test": round(sum(adds_up(r["ex"][m]) for r in test) / len(test), 4)}
    P, A = {}, {}
    for r in test:
        rid = r["id"]
        P.setdefault("best_agent", {})[rid] = r["ex"][best] or {}
        P.setdefault("majority", {})[rid] = {f: vote(r, f, R.AGENTS, rel, False, best) for f in F}
        P.setdefault("weighted", {})[rid] = {f: vote(r, f, R.AGENTS, rel, True, best) for f in F}
        good = [m for m in R.AGENTS if adds_up(r["ex"][m])]
        cv = {f: vote(r, f, good or R.AGENTS, rel, True, best) for f in F}
        P.setdefault("consistent_vote", {})[rid] = cv
        A.setdefault("unanimous", {})[rid] = all(len({val(r["ex"][m], f) for m in R.AGENTS}) == 1 for f in F) and r["ex"][best] is not None
        A.setdefault("consistent_vote_adds_up", {})[rid] = adds_up(cv) and len(good) >= 2
    engines = {"liminal": D.Engine(ROOT / "models" / "api" / "decide_liminal.pt", fit_batch=True),
               "liminal_many": D.Engine(ROOT / "models" / "api" / "decide_many_liminal.pt", features="v2", fit_batch=True)}
    for en, eng in engines.items():
        for checks, items in ((False, False), (True, False), (True, True)):
            k = f"{en}_{'checks' if checks else 'claims'}{'_items' if items else ''}"
            for r in test:
                p, t = run_liminal(r, eng, rel, rel_items, checks, items)
                P.setdefault(k, {})[r["id"]] = p
                A.setdefault(k + "_trust", {})[r["id"]] = bool(t) and all(v == "trust" for v in t.values())
    res["test"] = {k: score(test, v) for k, v in P.items()}
    res["auto_accept"] = {
        "unanimous": gate(test, P["majority"], A["unanimous"]),
        "consistent_vote_adds_up": gate(test, P["consistent_vote"], A["consistent_vote_adds_up"]),
        **{k: gate(test, P[k[:-6]], A[k]) for k in A if k.endswith("_trust")}}
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("best_agent", "agent_cost_per_1k_receipts", "agents", "test", "auto_accept")}, indent=1))


if __name__ == "__main__":
    main()
