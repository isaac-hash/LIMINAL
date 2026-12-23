"""Heavy reasoning suite: DeepSeek / Llama-8B alone vs each extracting facts for LIMINAL; Sonnet 5.5 sample.

    python scripts/heavy_suite.py build | run --max-sec 120 | score
Categories (60 each):
  logic     deep category chains in English: 8 / 12 / 16-step proofs, 40-60 entities, 30% denied
            claims, 50% distractor sentences (src/data/text_noisy.py)
  pathway   biochemical pathways: "A is converted into B", denials and distractors; "starting only
            from X, which can the cell make: A or B?" (same graph generator, 8-12 steps, 40-50 compounds)
  everyday  long everyday chains (5-8 steps): reuses results/everyday_llm (no new calls except Sonnet)
  arith     multi-step arithmetic word problems (LLMs only; LIMINAL has no arithmetic)
  physics   multi-step physics problems: energy + friction + spring, circuits, projectiles (LLMs only)
LIMINAL for logic / pathway = frozen Stage-4e model (models/frozen/liminal-4e-reach-s1), 64 slots,
T = 64 steps, given the extracted edges (no confidences). Sonnet 5.5 runs on the first 12 of each.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import pickle
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402
from src.data.text_noisy import generate_text_split  # noqa: E402

OUT = ROOT / "results" / "heavy_suite"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5"}
N_SONNET = 12


# ----------------------------------------------------------------------------- task generators

def logic_items():
    items = []
    for h, n in ((8, 40), (12, 48), (16, 60)):
        rs = generate_text_split(20, 9500 + h, ("train", "heldB"), 0.5, "eval", hops_range=(h, h),
                                 nodes_range=(n, n), retract_frac=0.3, distract_frac=0.5)
        rng = random.Random(f"heavy|logic|{h}")
        for i, r in enumerate(rs):
            q = LC.make_question(r, rng)
            items.append({"cat": "logic", "id": f"logic-h{h}-{i}", "graph": r, **q,
                          "story": LC.facts_text(r), "answer_text": q["options"][q["label"]], "hops": h})
    return items


PATH_TRUE = ["{A} is converted into {B}.", "Enzymes turn {A} into {B}.", "{B} is synthesised from {A}.",
             "{A} is a precursor of {B}.", "In this cell, {A} gets metabolised to {B}."]
PATH_DENY = ["{A} cannot be converted into {B}.", "Contrary to older reports, {A} is not a precursor of {B}.",
             "No enzyme in this cell turns {A} into {B}."]
PATH_DISTRACT = ["{A} inhibits the enzyme that acts on {B}.", "{A} and {B} are both found in the mitochondria.",
                 "High levels of {A} are often seen alongside {B}.", "{A} binds weakly to {B}."]
SUFFIX = ["ate", "ine", "ol", "ase", "one", "ide"]


def pathway_items():
    items = []
    for h, n in ((8, 40), (10, 44), (12, 50)):
        rs = generate_text_split(20, 9700 + h, ("train",), 0.0, "eval", hops_range=(h, h), nodes_range=(n, n))
        for i, r in enumerate(rs):
            rng = random.Random(f"heavy|path|{h}|{i}")
            names = [nm + SUFFIX[k % len(SUFFIX)] for k, nm in enumerate(r["names"])]
            nn_ = r["num_nodes"]
            true = set(r["true_edges"])
            sents = [rng.choice(PATH_TRUE).format(A=names[s].capitalize(), B=names[d]).replace(names[d] + " is synthesised", names[d].capitalize() + " is synthesised") for s, d in true]
            sents = []
            for s, d in true:
                t = rng.choice(PATH_TRUE)
                sents.append(t.format(A=names[s], B=names[d]))
            non = [(a, b) for a in range(nn_) for b in range(nn_) if a != b and (a, b) not in true]
            for a, b in rng.sample(non, int(0.3 * len(true))):
                sents.append(rng.choice(PATH_DENY).format(A=names[a], B=names[b]))
            for a, b in rng.sample(non, int(0.5 * len(true))):
                sents.append(rng.choice(PATH_DISTRACT).format(A=names[a], B=names[b]))
            sents = [s[0].upper() + s[1:] for s in sents]
            rng.shuffle(sents)
            opts = [r["target"], r["neg"]]
            rng.shuffle(opts)
            g = {**r, "names": names}
            items.append({"cat": "pathway", "id": f"pathway-h{h}-{i}", "graph": g, "story": " ".join(sents),
                          "question": f"Starting only from {names[r['root']]}, which compound can this cell eventually make: {names[opts[0]]} or {names[opts[1]]}?",
                          "options": [names[opts[0]], names[opts[1]]], "label": 0 if opts[0] == r["target"] else 1,
                          "answer_text": names[r["target"]], "hops": h})
    return items


NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Ivy"]


def arith_items():
    items = []
    rng = random.Random("heavy|arith")
    for i in range(60):
        while True:
            a, b = rng.sample(NAMES, 2)
            x = rng.randint(20, 90)
            lines = [f"{a} starts the week with {x} stamps."]
            y = None
            steps = rng.randint(7, 10)
            ok = True
            for k in range(steps):
                op = rng.choice(["buy", "give", "double", "third", "trade", "pack", "pct"])
                if op == "buy":
                    p, q = rng.randint(2, 6), rng.randint(3, 12)
                    x += p * q; lines.append(f"Then {a} buys {p} packs of {q} stamps.")
                elif op == "give":
                    g = rng.randint(1, max(1, x // 3)); x -= g; lines.append(f"{a} gives {g} stamps to a friend.")
                elif op == "double":
                    if y is None:
                        y = 2 * x - rng.randint(1, 9)
                        lines.append(f"{b} has {2 * x - y} fewer than twice as many stamps as {a} has now.")
                    else:
                        y *= 2; lines.append(f"{b} doubles their collection.")
                elif op == "third":
                    if x % 3:
                        continue
                    x -= x // 3; lines.append(f"{a} loses a third of their stamps in a move.")
                elif op == "trade" and y is not None:
                    t = rng.randint(1, max(1, min(x, y) // 4)); x += t; y -= t
                    lines.append(f"{b} hands {t} stamps to {a}.")
                elif op == "pack":
                    s = rng.choice([4, 5, 6, 8])
                    if x % s:
                        continue
                    lines.append(f"{a} sorts their stamps into sheets of {s}, then sells two sheets.")
                    x -= 2 * s
                elif op == "pct":
                    if x % 4:
                        continue
                    x += x // 4; lines.append(f"A relative adds 25% more stamps to {a}'s collection.")
                if x < 0 or (y is not None and y < 0):
                    ok = False
                    break
            if ok and y is not None and len(lines) >= 7:
                break
        ans = x + y
        items.append({"cat": "arith", "id": f"arith-{i}", "story": " ".join(lines),
                      "question": f"How many stamps do {a} and {b} have in total at the end?",
                      "answer_num": float(ans), "unit": "stamps"})
    return items


def physics_items():
    items = []
    rng = random.Random("heavy|physics")
    g = 9.8
    for i in range(60):
        kind = i % 3
        if kind == 0:
            m, h, mu, L, k = rng.choice([1.5, 2.0, 2.5, 3.0]), rng.choice([2.0, 3.0, 4.0, 5.0]), rng.choice([0.1, 0.2, 0.25]), rng.choice([1.0, 2.0, 3.0]), rng.choice([400, 600, 800, 1200])
            e = m * g * h - mu * m * g * L
            if e <= 0:
                e = m * g * h; L = 0.0
            x = math.sqrt(2 * e / k) * 100
            story = (f"A {m} kg block is released from rest at the top of a frictionless ramp {h} m high. At the bottom it slides "
                     f"across a rough horizontal floor {L} m long (coefficient of kinetic friction {mu}) and then hits a spring "
                     f"of stiffness {k} N/m on a frictionless section. Take g = 9.8 m/s^2.")
            q, ans, unit = "What is the maximum compression of the spring, in centimetres?", x, "cm"
        elif kind == 1:
            V, R1, R2, R3 = rng.choice([9, 12, 18, 24]), rng.choice([2, 4, 5, 6]), rng.choice([3, 6, 10, 12]), rng.choice([4, 6, 15, 20])
            Rp = R2 * R3 / (R2 + R3); I = V / (R1 + Rp); V3 = I * Rp; P3 = V3 ** 2 / R3
            story = (f"An ideal {V} V battery is connected to resistor R1 = {R1} ohm in series with a parallel pair "
                     f"R2 = {R2} ohm and R3 = {R3} ohm.")
            q, ans, unit = "How much power is dissipated in R3, in watts?", P3, "W"
        else:
            v, th, H = rng.choice([12.0, 15.0, 20.0, 25.0]), rng.choice([30, 37, 45, 53]), rng.choice([10.0, 20.0, 35.0])
            vx, vy = v * math.cos(math.radians(th)), v * math.sin(math.radians(th))
            t = (vy + math.sqrt(vy ** 2 + 2 * g * H)) / g
            story = (f"A ball is thrown from the edge of a cliff {H} m above flat ground with speed {v} m/s at {th} degrees above "
                     f"the horizontal. Ignore air resistance; take g = 9.8 m/s^2.")
            q, ans, unit = "How far from the base of the cliff does it land, in metres?", vx * t, "m"
        items.append({"cat": "physics", "id": f"physics-{i}", "story": story, "question": q, "answer_num": ans, "unit": unit})
    return items


def everyday_items():
    ev = pickle.loads((ROOT / "results/everyday_llm/items.pkl").read_bytes())
    out = []
    for it in ev:
        if it["set"] != "long":
            continue
        out.append({"cat": "everyday", "id": "everyday-" + it["id"], "src_id": it["id"], "story": it["story"],
                    "question": it["question"], "ev": it})
    return out[:60]


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items = logic_items() + pathway_items() + everyday_items() + arith_items() + physics_items()
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    from collections import Counter
    print(Counter(i["cat"] for i in items))
    for c in ("pathway", "arith", "physics"):
        it = next(i for i in items if i["cat"] == c)
        print("\n", c, it["story"][:600], "\nQ:", it["question"], it.get("answer_text", it.get("answer_num")))


# ----------------------------------------------------------------------------- prompts

def alone_msgs(it, cot):
    if it["cat"] in ("logic", "pathway"):
        fmt = f"{it['options'][0]} or {it['options'][1]}"
        note = ("Some statements are denied or irrelevant; use only what is asserted as true. Membership "
                "('every A is a B') chains." if it["cat"] == "logic" else
                "Some statements are denials or irrelevant; only stated conversions count, and conversions chain.")
    elif it["cat"] == "everyday":
        from everyday_llm import alone_msgs as ev_alone
        return ev_alone(it["ev"], cot)
    else:
        fmt, note = f"a number, in {it['unit']}", ""
    pre = "Think it through step by step, then end" if cot else "End"
    return [{"role": "user", "content": f"{it['story']}\n\nQuestion: {it['question']}\n{note}\n"
             f"{pre} your reply with a final line exactly: ANSWER: <{fmt}>"}]


def pathway_extract_msgs(it):
    numbered = "\n".join(f"{k + 1}. {s}." for k, s in enumerate(re.split(r"(?<=\.) ", it["story"].rstrip(".")))
                         ) if False else it["story"]
    return [{"role": "user", "content": (
        "List every conversion the text asserts as TRUE: 'A is converted into B', 'Enzymes turn A into B', "
        "'B is synthesised from A', 'A is a precursor of B', 'A gets metabolised to B' all mean A -> B. "
        "Do NOT list denied conversions or other relations (inhibits, binds, found alongside, ...). Use names exactly as written.\n"
        'Reply with JSON only: {"facts": [{"member": "A", "category": "B", "confidence": 1.0}]}\n\n' + numbered)}]


def jobs(items):
    out = []
    for it in items:
        if it["cat"] == "everyday":
            if it in items and items.index(it) - next(k for k, x in enumerate(items) if x["cat"] == "everyday") < N_SONNET:
                out.append((f"sonnet_alone|{it['id']}", "sonnet", "alone", it))
            continue
        out.append((f"deepseek_alone|{it['id']}", "deepseek", "alone", it))
        out.append((f"llama8b_alone|{it['id']}", "llama8b", "alone_cot", it))
        if it["cat"] in ("logic", "pathway"):
            out.append((f"deepseek_extract|{it['id']}", "deepseek", "extract", it))
            out.append((f"llama8b_extract|{it['id']}", "llama8b", "extract", it))
    for c in ("logic", "pathway", "arith", "physics"):
        lim = None if c in ("logic", "pathway") else N_SONNET  # all depths for the chain tasks
        for it in [x for x in items if x["cat"] == c][:lim]:
            out.append((f"sonnet_alone|{it['id']}", "sonnet", "alone", it))
    return out


def cmd_run(a):
    key = LC.api_key()
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp, encoding="utf-8")} if cp.exists() else set()
    spend = LC.Spend(OUT / "spend.json", a.budget)
    todo = [j for j in jobs(items) if j[0] not in done and (not a.only or j[0].startswith(a.only))]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}")
    lock, t0 = threading.Lock(), time.time()

    def work(j):
        jid, mk, kind, it = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return "skip"
        try:
            if kind == "extract":
                msgs = LC.extract_messages(it) if it["cat"] == "logic" else pathway_extract_msgs(it)
                res = LC.call(key, MODELS[mk], msgs, 0.0, reasoning=False if mk == "deepseek" else None,
                              json_mode=True, max_tokens=8000)
            elif kind == "alone":
                res = LC.call(key, MODELS[mk], alone_msgs(it, False), 0.0 if mk != "sonnet" else 1.0,
                              reasoning=True, max_tokens=24000)
            else:
                res = LC.call(key, MODELS[mk], alone_msgs(it, True), 0.0, max_tokens=3000)
        except Exception as e:  # noqa: BLE001
            return f"err {e} {getattr(e, 'read', lambda: b'')()[:200]}"
        spend.add(res["cost"])
        with lock, open(cp, "a", encoding="utf-8") as f:
            f.write(json.dumps({"job": jid, **res}) + "\n")
        return "ok"

    st = {}
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for s in ex.map(work, todo):
            k = "err" if s.startswith("err") else s
            st[k] = st.get(k, 0) + 1
            if k == "err" and st[k] <= 3:
                print(s[:300])
    print(f"[run] {st} spent ${spend.total:.3f}")
    return 3 if st.get("ok", 0) < len(todo) else 0


# ----------------------------------------------------------------------------- scoring

def num_answer(text):
    m = re.findall(r"ANSWER:\s*\**\s*\$?(-?[\d,]*\.?\d+)", text or "")
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def pathway_raw(it, facts):
    r = it["graph"]
    idx = {nm.lower(): k for k, nm in enumerate(r["names"])}
    ment, seen = [], set()
    true = set(r["true_edges"])
    for mem, cat, c in facts or []:
        s, d = idx.get(mem.lower().strip()), idx.get(cat.lower().strip())
        if s is None or d is None or s == d or (s, d) in seen:
            continue
        seen.add((s, d))
        ment.append((s, d, 0.99, (s, d) in true))
    return {"num_nodes": r["num_nodes"], "hops": r["hops"], "true_edges": list(r["true_edges"]), "mentions": ment,
            "root": r["root"], "target": r["target"], "neg": r["neg"], "ext": {}}


def cmd_score(a):
    import torch
    from src.data.prosqa_noisy import bfs_decision, to_records
    from src.evaluation.official_eval import evaluate_official
    from src.models.frozen import load_frozen
    torch.set_num_threads(4)
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    model, vocab, _ = load_frozen("liminal-4e-reach-s1", num_slots=64, reasoning_steps=64,
                                  root=Path.home() / "mnt/LIMINAL/models/frozen")
    rows = {}

    per_item = {}

    def add(arm, cat, ok, cost=0.0, lat=0.0, hops=None, iid=None):
        rows.setdefault((arm, cat), []).append((bool(ok), cost, lat, hops))
        if iid is not None:
            per_item.setdefault(f"{arm}|{cat}", {})[iid] = float(bool(ok))

    def liminal(raws):
        recs = to_records(raws, "binary", "heavy", seed=7, num_slots=64)
        out = evaluate_official(model, recs, vocab, split_name="heavy")
        return [p == y for p, y in zip(out["predictions"], out["labels"])]

    for cat in ("logic", "pathway"):
        its = [i for i in items if i["cat"] == cat]
        true_raws = [{**pathway_raw(i, []), "mentions": [(s, d, 0.99, True) for s, d in i["graph"]["true_edges"]]} for i in its]
        for i, ok in zip(its, liminal(true_raws)):
            add("LIMINAL on the true facts", cat, ok, hops=i["hops"])
        for i, r in zip(its, true_raws):
            add("graph search (BFS) on the true facts", cat, bfs_decision(r, "binary") == 1.0, hops=i["hops"])
        for mk, lab in (("deepseek", "DeepSeek"), ("llama8b", "Llama-8B")):
            raws, meta = [], []
            for i in its:
                g = res.get(f"{mk}_extract|{i['id']}")
                facts = LC.parse_facts(g["text"]) if g else []
                if cat == "logic":
                    raws.append(LC.extracted_raw({**i, "graph": i["graph"]}, [facts or []], "union"))
                else:
                    raws.append(pathway_raw(i, facts))
                meta.append(g)
            for i, ok, g in zip(its, liminal(raws), meta):
                add(f"{lab} + LIMINAL", cat, ok and g is not None, g["cost"] if g else 0, g["latency"] if g else 0, i["hops"], iid=i["id"])
    for i in items:
        cat = i["cat"]
        for mk, lab in (("deepseek", "DeepSeek alone"), ("llama8b", "Llama-8B alone"), ("sonnet", "Sonnet 5.5 alone")):
            if cat == "everyday" and mk != "sonnet":
                continue
            g = res.get(f"{mk}_alone|{i['id']}")
            if not g:
                continue
            if cat in ("logic", "pathway"):
                ok = LC.parse_answer(g["text"], i["options"]) == i["label"]
            elif cat == "everyday":
                from everyday_llm import norm, parse_alone, truth
                ok = parse_alone(g["text"], i["ev"]) == norm(truth(i["ev"]))
            else:
                v = num_answer(g["text"])
                ok = v is not None and abs(v - i["answer_num"]) <= 0.02 * abs(i["answer_num"]) + 1e-6
            add(lab, cat, ok, g["cost"], g["latency"], i.get("hops"), iid=i["id"])
    # everyday arms already run in results/everyday_llm (long set, first 60 items)
    ev = json.loads((ROOT / "results/everyday_llm/results.json").read_text())
    table = {}
    for (arm, cat), rs in sorted(rows.items()):
        table.setdefault(arm, {})[cat] = {"acc": float(np.mean([r[0] for r in rs])), "n": len(rs),
                                          "usd_per_1k": 1000 * float(np.mean([r[1] for r in rs])),
                                          "latency_s": float(np.mean([r[2] for r in rs]))}
        hs = sorted({r[3] for r in rs if r[3] is not None})
        if hs:
            table[arm][cat]["by_hops"] = {str(h): float(np.mean([r[0] for r in rs if r[3] == h])) for h in hs}
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    (OUT / "per_item.json").write_text(json.dumps(per_item))
    for arm, d in table.items():
        print(f"{arm:38s} " + "  ".join(f"{c} {v['acc']:.3f} (n={v['n']}, ${v['usd_per_1k']:.2f}/1k, {v['latency_s']:.0f}s)" for c, v in d.items()))
        for c, v in d.items():
            if "by_hops" in v:
                print(f"{'':38s}   {c} by hops {v['by_hops']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=110)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--budget", type=float, default=4.5)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
