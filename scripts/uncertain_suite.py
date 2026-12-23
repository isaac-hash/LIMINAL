"""Uncertain-claims chain puzzles: does LIMINAL add something graph search cannot?

    python scripts/uncertain_suite.py build | run --max-sec 120 | score
Each story states category claims ("every X is a Y") with a reliability cue (confirmed / reliable source /
reportedly / someone claimed / unreliable rumour). True and false claims are drawn from the calibrated
noisy-extractor simulator (src/data/prosqa_noisy.py): a claim's cue tier matches its probability of being
true. Proofs 3-6 steps, 16-24 categories. 150 questions; Sonnet 5.5 on the first 60.
Arms: DeepSeek alone (reasoning), Sonnet 5.5 alone (reasoning), and DeepSeek extracting each claim with a
confidence (never sees the question) feeding: LIMINAL (conf, fresh-data x40, seeds 0/1), GIN-max (same
recipe), graph search on any claim / on claims >= 0.5, an independent-edge probabilistic reasoner and the
constraint-aware rejection sampler.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pickle
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402
from src.data.prosqa_noisy import generate_raw_split  # noqa: E402
from src.data.prosqa_synth import _word_pool  # noqa: E402

OUT = ROOT / "results" / "uncertain_suite"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5"}
N, N_SONNET = 150, 60
PEOPLE = ["Dana", "Gus", "Mia", "Leo", "Ivy", "Max", "Zoe", "Sam", "Kai", "Ana"]
TIERS = [(0.80, ["It has been confirmed that {c}.", "Verified fact: {c}."]),
         (0.65, ["A reliable source says that {c}.", "According to a trusted textbook, {c}."]),
         (0.50, ["Reportedly, {c}.", "It is often said that {c}."]),
         (0.35, ["Someone once claimed that {c}.", "A forum post suggests that {c}."]),
         (0.00, ["An unreliable rumour says that {c}.", "A dubious website claims that {c}."])]


def claim(s, d, names, root):
    if s == root:
        return f"{names[s]} is {LC.article(names[d])}"
    return f"every {names[s]} is {LC.article(names[d])}"


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    raws = generate_raw_split(N, "uncertain_suite")
    items = []
    for i, r in enumerate(raws):
        rng = random.Random(f"uncertain|{i}")
        names = _word_pool(rng, r["num_nodes"])
        names[r["root"]] = rng.choice(PEOPLE)
        # Claims into the root ("every X is a Dana") are always false and unreadable; drop them.
        r = {**r, "mentions": [m for m in r["mentions"] if m[1] != r["root"]]}
        sents = []
        for s, d, c, _ in r["mentions"]:
            tmpl = rng.choice(next(t for lo, t in TIERS if c >= lo))
            sents.append(tmpl.format(c=claim(s, d, names, r["root"])))
        rng.shuffle(sents)
        sents = [x[0].upper() + x[1:] for x in sents]
        opts = [r["target"], r["neg"]]
        rng.shuffle(opts)
        items.append({"id": f"u{i}", "raw": r, "names": names, "story": " ".join(sents),
                      "question": f"Is {names[r['root']]} {LC.article(names[opts[0]])} or {LC.article(names[opts[1]])}?",
                      "options": [names[opts[0]], names[opts[1]]], "label": 0 if opts[0] == r["target"] else 1})
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    print(items[0]["story"][:700], "\n", items[0]["question"], items[0]["options"][items[0]["label"]])
    print("sentences per story", np.mean([len(i["raw"]["mentions"]) for i in items]))


def alone_msgs(it):
    return [{"role": "user", "content": (
        f"{it['story']}\n\nQuestion: {it['question']}\n"
        "The claims differ in reliability and some of them are false; the wording says how reliable each one is. "
        "'Every A is a B' chains (if X is an A, X is a B). Exactly one option is actually true. "
        "Give the option that is most likely to be true.\n"
        f"End your reply with a final line exactly: ANSWER: <{it['options'][0]} or {it['options'][1]}>")}]


CAL_NOTE = ("How often each kind of claim is actually true: 'It has been confirmed' / 'Verified fact' 90%; "
            "'A reliable source says' / 'According to a trusted textbook' 72%; 'Reportedly' / 'It is often said' 59%; "
            "'Someone once claimed' / 'A forum post suggests' 43%; 'An unreliable rumour says' / 'A dubious website claims' 29%. "
            "Repeated claims are independent reports. The categories form a layered hierarchy with no cycles, and "
            "nothing is claimed to be the person.")


def alone_cal_msgs(it):
    m = alone_msgs(it)
    m[0]["content"] = m[0]["content"].replace("Give the option that is most likely to be true.",
                                              CAL_NOTE + " Give the option that is most likely to be true.")
    return m


def extract_msgs(it):
    numbered = "\n".join(f"{k + 1}. {s}" for k, s in enumerate(it["story"].split(". ")))
    return [{"role": "user", "content": (
        "Each numbered sentence makes one category claim ('every A is a B', or 'Name is a B') with a reliability cue. "
        "List every claim, one entry per sentence (keep repeats), with your probability (0 to 1) that the claim is "
        "actually true, judged from how reliable the cue sounds. Names singular, exactly as written.\n"
        'Reply with JSON only: {"facts": [{"sentence": 1, "member": "A", "category": "B", "confidence": 0.9}]}\n\n'
        + numbered)}]


def jobs(items):
    out = []
    for k, it in enumerate(items):
        out.append((f"deepseek_alone|{it['id']}", "deepseek", "alone", it))
        out.append((f"deepseek_extract|{it['id']}", "deepseek", "extract", it))
        if k < N_SONNET:
            out.append((f"deepseek_alonecal|{it['id']}", "deepseek", "alonecal", it))
            out.append((f"sonnet_alone|{it['id']}", "sonnet", "alone", it))
            out.append((f"sonnet_alonecal|{it['id']}", "sonnet", "alonecal", it))
    return out


def cmd_run(a):
    key = LC.api_key()
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp, encoding="utf-8")} if cp.exists() else set()
    spend = LC.Spend(OUT / "spend.json", a.budget)
    todo = [j for j in jobs(items) if j[0] not in done]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}")
    lock, t0 = threading.Lock(), time.time()

    def work(j):
        jid, mk, kind, it = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return "skip"
        try:
            if kind == "extract":
                res = LC.call(key, MODELS[mk], extract_msgs(it), 0.0, reasoning=False, json_mode=True, max_tokens=6000)
            else:
                res = LC.call(key, MODELS[mk], (alone_cal_msgs if kind == "alonecal" else alone_msgs)(it), 1.0 if mk == "sonnet" else 0.0, reasoning=True,
                              max_tokens=16000)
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


def extracted(it, facts):
    """Mentions (src, dst, conf, is_true), one per extracted claim (repeats kept)."""
    r = it["raw"]
    idx = {}
    for k, nm in enumerate(it["names"]):
        idx[nm.lower()] = k
        idx[LC.plural(nm).lower()] = k
    true = set(map(tuple, r["true_edges"]))
    ment = []
    for mem, cat, c in facts or []:
        s, d = idx.get(mem.lower().strip()), idx.get(cat.lower().strip())
        if s is None or d is None or s == d:
            continue
        ment.append((s, d, min(0.99, max(0.01, c)), (s, d) in true))
    return {**r, "mentions": ment, "ext": {}}


def cmd_score(a):
    import torch
    from conf_exp import acc, build, model_overrides, predict
    from src.data.prosqa_noisy import bfs_decision, constrained_decision, prob_decision, to_records
    from src.data.prosqa_official import build_official_vocab
    torch.set_num_threads(4)
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    rows = {}

    def add(arm, k, ok, cost=0.0, lat=0.0):
        rows.setdefault(arm, {})[k] = (float(ok), cost, lat)

    def learned(raws, proc, s):
        recs = to_records(raws, "conf", "test", seed=s * 10 + 2)
        vocab = build_official_vocab(recs, 32)
        m = build(model_overrides("conf", proc, 8), vocab)
        m.load_state_dict(torch.load(ROOT / f"results/overfit/conf_{proc}_s{s}_online_e40/best.pt"))
        p, y = predict(m, recs, vocab)
        return [float((pp > 0.5) == yy) for pp, yy in zip(p, y)]

    ex_raws, costs = [], []
    for it in items:
        g = res.get(f"deepseek_extract|{it['id']}")
        ex_raws.append(extracted(it, LC.parse_facts(g["text"]) if g else []))
        costs.append((g["cost"], g["latency"]) if g else (0, 0))
    sim_raws = [it["raw"] for it in items]
    for name, raws in (("DeepSeek extracts", ex_raws), ("simulator confidences (ceiling input)", sim_raws)):
        for proc, lab in (("liminal", "LIMINAL"), ("gin", "GIN-max")):
            per = [learned(raws, proc, s) for s in (0, 1)]
            for s in (0, 1):
                for k, it in enumerate(items):
                    add(f"{name} -> {lab} (s{s})", it["id"], per[s][k], *(costs[k] if name.startswith("Deep") else (0, 0)))
        for k, (it, r) in enumerate(zip(items, raws)):
            c = costs[k] if name.startswith("Deep") else (0, 0)
            add(f"{name} -> graph search, any claim", it["id"], bfs_decision(r, "binary"), *c)
            add(f"{name} -> graph search, claims >= 0.5", it["id"], bfs_decision(r, "thresh"), *c)
            pt, pn = prob_decision(r, samples=2000, rng=np.random.default_rng(k))
            add(f"{name} -> probabilistic reasoner (independent edges)", it["id"], (1.0 if pt > pn else 0.5 if pt == pn else 0.0), *c)
            if a.constrained:
                pc, _ = constrained_decision(r, samples=5000, generator=np.random.default_rng(k))
                if pc is None:
                    pc = 1.0 if pt > pn else 0.0
                add(f"{name} -> constraint-aware reasoner", it["id"], pc, *c)
    for it in items:
        for job, lab in (("deepseek_alone", "DeepSeek alone (reasoning)"), ("sonnet_alone", "Sonnet 5.5 alone (reasoning)"),
                         ("deepseek_alonecal", "DeepSeek alone, told the cue reliabilities"),
                         ("sonnet_alonecal", "Sonnet 5.5 alone, told the cue reliabilities")):
            g = res.get(f"{job}|{it['id']}")
            if g:
                add(lab, it["id"], LC.parse_answer(g["text"], it["options"]) == it["label"], g["cost"], g["latency"])
    sonnet_ids = [it["id"] for it in items[:N_SONNET]]
    table = {}
    for arm, d in rows.items():
        v = list(d.values())
        sub = [d[i][0] for i in sonnet_ids if i in d]
        table[arm] = {"acc": float(np.mean([x[0] for x in v])), "n": len(v), "acc_first60": float(np.mean(sub)) if sub else None,
                      "usd_per_1k": 1000 * float(np.mean([x[1] for x in v])), "latency_s": float(np.mean([x[2] for x in v]))}
        print(f"{arm:70s} acc {table[arm]['acc']:.3f} (n={len(v)})  first60 {table[arm]['acc_first60']:.3f}  ${table[arm]['usd_per_1k']:.2f}/1k  {table[arm]['latency_s']:.1f}s")
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    (OUT / "per_item.json").write_text(json.dumps({arm: {k: v[0] for k, v in d.items()} for arm, d in rows.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=110)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--constrained", action="store_true")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
