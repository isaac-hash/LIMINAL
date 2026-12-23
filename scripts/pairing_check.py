"""Does pairing help? DeepSeek alone vs DeepSeek extracts + LIMINAL, question by question, on every test where both ran.

    python scripts/pairing_check.py
Uses saved answers only (no API calls). For each test: accuracy of both, wins/losses on the same questions, exact
two-sided sign test on the questions where exactly one is right, cost per 1k, and the same comparison restricted to the
questions where DeepSeek alone finished (gave a parseable answer before its thinking-token cap).
"""
from __future__ import annotations

import json, pickle, sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402

OUT = ROOT / "results" / "pairing_check.json"


def resp(d):
    out = {}
    for l in open(ROOT / f"results/{d}/responses.jsonl", encoding="utf-8"):
        j = json.loads(l); out[j["job"]] = j
    return out


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n)


BIG = {}
_bp = ROOT / "results/bigcap/responses.jsonl"
if _bp.exists():
    for _l in open(_bp, encoding="utf-8"):
        _j = json.loads(_l); BIG[_j["job"]] = _j


def with_big(suite, alone, correct_fn, parse_ok_fn):
    """DeepSeek alone with its 48k re-run substituted wherever it had not finished; also who finished at 48k."""
    a2, fin2, extra = dict(alone), {}, {}
    for i in alone:
        g = BIG.get(f"{suite}|{i}")
        fin2[i] = True
        if g is not None:
            a2[i] = float(correct_fn(i, g["text"])); fin2[i] = parse_ok_fn(i, g["text"]); extra[i] = g["cost"]
    return a2, fin2, extra


def compare(name, ids, alone, pairs, finished, cost_alone, cost_pair, note=""):
    """alone: {id: 0/1}; pairs: list (one per seed) of {id: 0/1}; finished: {id: bool}."""
    row = {"test": name, "n": len(ids), "deepseek_alone": round(float(np.mean([alone[i] for i in ids])), 3),
           "deepseek_liminal": round(float(np.mean([np.mean([p[i] for i in ids]) for p in pairs])), 3),
           "usd_per_1k_alone": round(cost_alone, 2), "usd_per_1k_pair": round(cost_pair, 2), "note": note}
    ws = [sum(1 for i in ids if p[i] > alone[i]) for p in pairs]; ls = [sum(1 for i in ids if p[i] < alone[i]) for p in pairs]
    row["wins_losses_per_seed"] = [f"{w}/{l}" for w, l in zip(ws, ls)]
    row["sign_test_p_per_seed"] = [round(sign_p(w, l), 4) for w, l in zip(ws, ls)]
    fin = [i for i in ids if finished[i]]
    row["deepseek_finished"] = len(fin)
    if len(fin) < len(ids):
        row["finished_only"] = {"n": len(fin), "deepseek_alone": round(float(np.mean([alone[i] for i in fin])), 3),
                                "deepseek_liminal": round(float(np.mean([np.mean([p[i] for i in fin]) for p in pairs])), 3),
                                "sign_test_p_per_seed": [round(sign_p(sum(1 for i in fin if p[i] > alone[i]), sum(1 for i in fin if p[i] < alone[i])), 4) for p in pairs]}
    return row


def mean_cost(res, jobs):
    return 1000 * float(np.mean([sum(res[j]["cost"] for j in js if j in res) for js in jobs]))


def main():
    rows = []
    # heavy suite: deep logic, biology pathways
    res = resp("heavy_suite"); per = json.loads((ROOT / "results/heavy_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/heavy_suite/items.pkl").read_bytes())}
    for cat, lab in (("logic", "Deep logic chains (8-16 steps)"), ("pathway", "Biology pathways (8-12 steps)")):
        a = per[f"DeepSeek alone|{cat}"]; p = per[f"DeepSeek + LIMINAL|{cat}"]; ids = sorted(a)
        fin = {i: LC.parse_answer(res[f"deepseek_alone|{i}"]["text"], items[i]["options"]) is not None for i in ids}
        rows.append(compare(lab, ids, a, [p], fin, mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]),
                            mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids]), "certain facts, no unreliable sources"))
    # uncertain claims (made-up words)
    res = resp("uncertain_suite"); per = json.loads((ROOT / "results/uncertain_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/uncertain_suite/items.pkl").read_bytes())}
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    fin = {i: LC.parse_answer(res[f"deepseek_alone|{i}"]["text"], items[i]["options"]) is not None for i in ids}
    rows.append(compare("Uncertain claims, made-up words", ids, a,
                        [per["DeepSeek extracts -> LIMINAL (s0)"], per["DeepSeek extracts -> LIMINAL (s1)"]], fin,
                        mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]), mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids]),
                        "unreliable sources"))
    # real-world uncertain
    import real_world_suite as RW
    res = resp("real_world_suite"); per = json.loads((ROOT / "results/real_world_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/real_world_suite/items.pkl").read_bytes())}
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    fin = {i: RW.parse_choice(res[f"deepseek_alone|{i}"]["text"], items[i]["options"]) is not None for i in ids}
    rows.append(compare("Real-world uncertain (supply chains, command, bus routes)", ids, a,
                        [per["DeepSeek extracts -> LIMINAL (s0)"], per["DeepSeek extracts -> LIMINAL (s1)"]], fin,
                        mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]), mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids]),
                        "unreliable sources, 4-10 steps"))
    # uncertain arithmetic (symbolic workspace)
    import workspace_llm as WL
    res = resp("workspace_llm"); per = json.loads((ROOT / "results/workspace_llm/per_item.json").read_text())
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    fin = {i: WL.num(res[f"deepseek_alone|{i}"]["text"]) is not None for i in ids}
    rows.append(compare("Uncertain arithmetic (conflicting figures)", ids, a,
                        [per["DeepSeek extracts -> LIMINAL workspace -> executor"]], fin,
                        mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]), mean_cost(res, [[f"deepseek_extract2|{i}"] for i in ids]),
                        "LIMINAL picks figures, a calculator computes; one LIMINAL model"))
    # RAMDocs (outside benchmark), test half
    import ramdocs_exp as X, ramdocs_llm as M
    R = {r["id"]: r for r in M.load()}; res = M.load_responses(); thr = json.loads((X.OUT / "sel_liminal.json").read_text())["thr"]
    G = {(g["r"]["id"], g["mk"]): g for g in X.graphs()}; ids = sorted(i for i, r in R.items() if r["split"] == "test")
    a = {i: float(M.correct(M.parse_final(res[f"deepseek_concat|{i}"]["text"]), R[i])) for i in ids}
    pairs = []
    for s in range(3):
        P = pickle.loads((ROOT / f"results/ramdocs/router/probs_test{s}.pkl").read_bytes())
        pairs.append({i: float(M.correct(X.answers(G[(i, "deepseek")], P[(i, "deepseek")], thr), R[i])) for i in ids})
    fin = {i: M.parse_final(res[f"deepseek_concat|{i}"]["text"]) is not None for i in ids}
    rows.append(compare("RAMDocs, outside benchmark (test half)", ids, a, pairs, fin,
                        mean_cost(res, [[f"deepseek_concat|{i}"] for i in ids]),
                        mean_cost(res, [[f"deepseek_doc|{i}|{k}" for k in range(len(R[i]["documents"]))] for i in ids]),
                        "real-world-style documents; ambiguity, misinformation, noise"))
    OUT.write_text(json.dumps(rows, indent=1))
    big_rows = big_compare()
    (ROOT / "results" / "pairing_check_48k.json").write_text(json.dumps(big_rows, indent=1))
    print("\n-- DeepSeek alone with a 48k cap on the questions it had not finished --")
    for r in big_rows:
        fo = r.get("finished_only")
        print(f"{r['test'][:55]:55s} n={r['n']:3d} alone {r['deepseek_alone']:.3f} pair {r['deepseek_liminal']:.3f} "
              f"W/L {r['wins_losses_per_seed']} p {r['sign_test_p_per_seed']} ${r['usd_per_1k_alone']}->${r['usd_per_1k_pair']}"
              + (f" | finished {fo['n']}: alone {fo['deepseek_alone']:.3f} pair {fo['deepseek_liminal']:.3f} p {fo['sign_test_p_per_seed']}" if fo else " | DeepSeek finished all"))
    for r in rows:
        fo = r.get("finished_only")
        print(f"{r['test'][:55]:55s} n={r['n']:3d} alone {r['deepseek_alone']:.3f} pair {r['deepseek_liminal']:.3f} "
              f"W/L {r['wins_losses_per_seed']} p {r['sign_test_p_per_seed']} ${r['usd_per_1k_alone']}->${r['usd_per_1k_pair']}"
              + (f" | finished {fo['n']}: alone {fo['deepseek_alone']:.3f} pair {fo['deepseek_liminal']:.3f} p {fo['sign_test_p_per_seed']}" if fo else " | DeepSeek finished all"))


def big_compare():
    import real_world_suite as RW, workspace_llm as WL
    rows = []
    res = resp("heavy_suite"); per = json.loads((ROOT / "results/heavy_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/heavy_suite/items.pkl").read_bytes())}
    for cat, lab in (("logic", "Deep logic chains (8-16 steps)"), ("pathway", "Biology pathways (8-12 steps)")):
        a = per[f"DeepSeek alone|{cat}"]; ids = sorted(a)
        a2, fin, extra = with_big("heavy_suite", a, lambda i, t: LC.parse_answer(t, items[i]["options"]) == items[i]["label"],
                                  lambda i, t: LC.parse_answer(t, items[i]["options"]) is not None)
        c = mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]) + 1000 * sum(extra.values()) / len(ids)
        rows.append(compare(lab, ids, a2, [per[f"DeepSeek + LIMINAL|{cat}"]], fin, c, mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids])))
    res = resp("uncertain_suite"); per = json.loads((ROOT / "results/uncertain_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/uncertain_suite/items.pkl").read_bytes())}
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    a2, fin, extra = with_big("uncertain_suite", a, lambda i, t: LC.parse_answer(t, items[i]["options"]) == items[i]["label"],
                              lambda i, t: LC.parse_answer(t, items[i]["options"]) is not None)
    c = mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]) + 1000 * sum(extra.values()) / len(ids)
    rows.append(compare("Uncertain claims, made-up words", ids, a2, [per["DeepSeek extracts -> LIMINAL (s0)"], per["DeepSeek extracts -> LIMINAL (s1)"]],
                        fin, c, mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids])))
    res = resp("real_world_suite"); per = json.loads((ROOT / "results/real_world_suite/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/real_world_suite/items.pkl").read_bytes())}
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    a2, fin, extra = with_big("real_world_suite", a, lambda i, t: RW.parse_choice(t, items[i]["options"]) == items[i]["label"],
                              lambda i, t: RW.parse_choice(t, items[i]["options"]) is not None)
    c = mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]) + 1000 * sum(extra.values()) / len(ids)
    rows.append(compare("Real-world uncertain (supply chains, command, bus routes)", ids, a2,
                        [per["DeepSeek extracts -> LIMINAL (s0)"], per["DeepSeek extracts -> LIMINAL (s1)"]], fin, c,
                        mean_cost(res, [[f"deepseek_extract|{i}"] for i in ids])))
    res = resp("workspace_llm"); per = json.loads((ROOT / "results/workspace_llm/per_item.json").read_text())
    items = {i["id"]: i for i in pickle.loads((ROOT / "results/workspace_llm/items.pkl").read_bytes())}
    a = per["DeepSeek alone (reasoning)"]; ids = sorted(a)
    a2, fin, extra = with_big("workspace_llm", a, lambda i, t: WL.num(t) is not None and abs(WL.num(t) - items[i]["w"]["answer"]) < 0.5,
                              lambda i, t: WL.num(t) is not None)
    c = mean_cost(res, [[f"deepseek_alone|{i}"] for i in ids]) + 1000 * sum(extra.values()) / len(ids)
    rows.append(compare("Uncertain arithmetic (conflicting figures)", ids, a2, [per["DeepSeek extracts -> LIMINAL workspace -> executor"]], fin, c,
                        mean_cost(res, [[f"deepseek_extract2|{i}"] for i in ids])))
    return rows


if __name__ == "__main__":
    main()
