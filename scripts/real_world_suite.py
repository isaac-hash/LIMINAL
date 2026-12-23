"""Real-word uncertain-reasoning suite: supply chains, chains of command and bus routes.

    python scripts/real_world_suite.py build | run --max-sec 100 | score
Graphs and claim reliabilities come from the calibrated simulator (src/data/prosqa_noisy.py), rendered as
plain English with ordinary names. Every claim carries a source cue whose reliability is told to the LLMs.
Three difficulty tiers, 50 questions each (domains rotate): medium 4-6 steps / 18-24 entities,
hard 7-8 / 24-30, very hard 9-10 / 27-31. ~40-80 claims per story plus irrelevant sentences.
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

OUT = ROOT / "results" / "real_world_suite"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5"}
TIERS_SPEC = [("medium", (4, 6), (18, 24)), ("hard", (7, 8), (24, 30)), ("very hard", (9, 10), (27, 31))]
N_PER_TIER = 50
RATES = [0.90, 0.72, 0.59, 0.43, 0.29]
BOUNDS = [0.80, 0.65, 0.50, 0.35, 0.0]

FIRST = ["Priya", "Omar", "Grace", "Daniel", "Aisha", "Tom", "Sofia", "Kwame", "Hannah", "Liam", "Mei", "Carlos",
         "Fatima", "James", "Zara", "Ethan", "Chloe", "Ravi", "Ngozi", "Lucas", "Amara", "Ben", "Yuki", "Isaac",
         "Leah", "Mateo", "Ruth", "Sam", "Elena", "Femi", "Nora", "David", "Ivy", "Ahmed", "Rosa", "Kofi"]
LAST = ["Shah", "Okafor", "Bennett", "Novak", "Haddad", "Clarke", "Moreno", "Mensah", "Fischer", "Walsh", "Chen",
        "Rossi", "Adeyemi", "Patel", "Kowalski", "Hughes", "Silva", "Byrne", "Nakamura", "Ortiz", "Reid", "Turner"]
KINDS = ["Farm", "Foods", "Dairy", "Mill", "Packing", "Logistics", "Wholesale", "Distribution", "Market", "Grocery",
         "Bakery", "Deli", "Butchers", "Supplies", "Traders", "Kitchen"]
PRE = ["Ash", "Brook", "Elm", "Fair", "Glen", "Holly", "Kings", "Lang", "Mill", "North", "Oak", "Red", "Stan",
       "Thorn", "West", "Wil", "Cold", "Dun", "Har", "Low"]
SUF = ["ford", "bury", "ton", "field", "ham", "wick", "stead", "more", "dale", "well", "bridge", "by"]

DOMAINS = {
    "supply": {
        "cues": [["Shipping records show that", "According to the invoices,"],
                 ["The warehouse manager confirmed that", "A signed delivery note shows that"],
                 ["Reportedly,", "It is said that"],
                 ["A delivery driver thinks that", "A former employee suggested that"],
                 ["An anonymous social media post claims that", "A rumour in the industry says that"]],
        "rel": ["{A} ships goods to {B}", "{A} supplies {B}", "{A} sends its products on to {B}"],
        "noise": ["{A} and {B} share a car park.", "{A} once sued {B}.", "{A} sponsors the same football team as {B}."],
        "rule": "Goods flow along supply links, so anything shipped to a business can travel onward to whoever it supplies.",
        "q": "A contaminated batch left {R}. Which of these could it have reached: {O0} or {O1}?",
    },
    "company": {
        "cues": [["The official org chart shows that", "HR's records show that"],
                 ["The department head confirmed that", "A recent all-staff email says that"],
                 ["Apparently,", "It is said that"],
                 ["A colleague vaguely remembers that", "A new hire thinks that"],
                 ["Office gossip says that", "An anonymous comment online claims that"]],
        "rel": ["{A} reports to {B}", "{A}'s manager is {B}", "{A} works under {B}"],
        "noise": ["{A} sits next to {B}.", "{A} plays squash with {B}.", "{A} went to university with {B}."],
        "rule": "Management chains: if A reports to B and B reports to C, then C is in A's chain of management.",
        "q": "Which of these two people is in {R}'s chain of management (directly or indirectly): {O0} or {O1}?",
    },
    "travel": {
        "cues": [["The official timetable lists that", "The bus company's website says that"],
                 ["The station staff said that", "A regular commuter confirmed that"],
                 ["Reportedly,", "It is often said that"],
                 ["A tourist forum suggests that", "A visitor thinks that"],
                 ["A stranger at the pub claimed that", "An old, out-of-date map shows that"]],
        "rel": ["there is a direct bus from {A} to {B}", "a bus runs from {A} to {B}", "you can take a bus from {A} to {B}"],
        "noise": ["{A} is twinned with {B}.", "{A} is bigger than {B}.", "{A} and {B} share a football league."],
        "rule": "Buses only run in the stated direction, and you can change buses as often as you like.",
        "q": "Starting in {R}, which of these towns can you reach by bus: {O0} or {O1}?",
    },
}


def names_for(domain, n, rng):
    if domain == "company":
        pool = [f"{f} {l}" for f in FIRST for l in LAST]
    elif domain == "travel":
        pool = [p + s for p in PRE for s in SUF]
    else:
        pool = [f"{l} {k}" for l in LAST for k in KINDS] + [f"{p}{s} {k}" for p in PRE[:8] for s in SUF[:6] for k in KINDS]
    rng.shuffle(pool)
    return pool[:n]


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for tier, hr, nr in TIERS_SPEC:
        raws = generate_raw_split(N_PER_TIER, f"real|{tier}", hops_range=hr, nodes_range=nr)
        for i, r in enumerate(raws):
            dom = list(DOMAINS)[i % 3]
            D = DOMAINS[dom]
            rng = random.Random(f"real|{tier}|{i}")
            names = names_for(dom, r["num_nodes"], rng)
            if dom == "supply":
                names[r["root"]] = names[r["root"]].rsplit(" ", 1)[0] + " Farm"
            r = {**r, "mentions": [m for m in r["mentions"] if m[1] != r["root"]]}
            sents = []
            for s, d, c, _ in r["mentions"]:
                tier_i = next(k for k, lo in enumerate(BOUNDS) if c >= lo)
                sents.append(f"{rng.choice(D['cues'][tier_i])} {rng.choice(D['rel']).format(A=names[s], B=names[d])}.")
            for _ in range(len(r["mentions"]) // 5):
                x, y = rng.sample(range(r["num_nodes"]), 2)
                sents.append(rng.choice(D["noise"]).format(A=names[x], B=names[y]))
            rng.shuffle(sents)
            sents = [x[0].upper() + x[1:] for x in sents]
            opts = [r["target"], r["neg"]]
            rng.shuffle(opts)
            items.append({"id": f"{tier.replace(' ', '')}-{i}", "tier": tier, "domain": dom, "raw": r, "names": names,
                          "story": " ".join(sents),
                          "question": D["q"].format(R=names[r["root"]], O0=names[opts[0]], O1=names[opts[1]]),
                          "options": [names[opts[0]], names[opts[1]]], "label": 0 if opts[0] == r["target"] else 1})
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    for k in (0, 51, 102):
        it = items[k]
        print(f"\n[{it['tier']} / {it['domain']}] {len(it['raw']['mentions'])} claims, {it['raw']['hops']} steps\n{it['story'][:700]} ...\nQ: {it['question']}  ->  {it['options'][it['label']]}")


def cue_table(dom):
    D = DOMAINS[dom]
    return "; ".join(f"{' / '.join(repr(c) for c in cs)} {int(p * 100)}%" for cs, p in zip(D["cues"], RATES))


def alone_msgs(it):
    D = DOMAINS[it["domain"]]
    return [{"role": "user", "content": (
        f"{it['story']}\n\nQuestion: {it['question']}\n"
        f"{D['rule']} Not every claim is true. How often each kind of source turns out to be right: {cue_table(it['domain'])}. "
        "Repeated claims are independent reports. Sentences about other topics are irrelevant. Exactly one option is "
        "actually correct; give the one that is most likely.\n"
        f"End your reply with a final line exactly: ANSWER: <{it['options'][0]} or {it['options'][1]}>")}]


def extract_msgs(it):
    D = DOMAINS[it["domain"]]
    rel = {"supply": "A supplies / ships to B", "company": "A reports to / works under / is managed by B",
           "travel": "a bus runs from A to B"}[it["domain"]]
    numbered = "\n".join(f"{k + 1}. {s}" for k, s in enumerate(it["story"].replace(". ", ".\n").split("\n")))
    return [{"role": "user", "content": (
        f"For every numbered sentence that claims a link of the form '{rel}', output one entry (keep repeats): "
        "from = A, to = B (names exactly as written), and your probability (0 to 1) that the claim is true, judged "
        f"from its source. Source reliabilities: {cue_table(it['domain'])}. Skip sentences about other relations.\n"
        'Reply with JSON only: {"facts": [{"sentence": 1, "member": "A", "category": "B", "confidence": 0.9}]} '
        "(member = from, category = to)\n\n" + numbered)}]


def jobs(items):
    out = []
    for it in items:
        out.append((f"deepseek_extract|{it['id']}", "deepseek", "extract", it))
        out.append((f"deepseek_alone|{it['id']}", "deepseek", "alone", it))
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
                res = LC.call(key, MODELS[mk], extract_msgs(it), 0.0, reasoning=False, json_mode=True, max_tokens=8000)
            else:
                res = LC.call(key, MODELS[mk], alone_msgs(it), 1.0 if mk == "sonnet" else 0.0, reasoning=True,
                              max_tokens=24000 if mk == "deepseek" else 16000)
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


def parse_choice(text, options):
    """Index of the option named on the last ANSWER line (multi-word names), else None."""
    import re
    m = re.findall(r"ANSWER:\s*(.+)", text or "")
    if not m:
        return None
    ans = m[-1].lower()
    hits = [i for i, o in enumerate(options) if o.lower() in ans]
    return hits[0] if len(hits) == 1 else None


def extracted(it, facts):
    idx = {nm.lower(): k for k, nm in enumerate(it["names"])}
    true = set(map(tuple, it["raw"]["true_edges"]))
    ment = []
    for mem, cat, c in facts or []:
        s, d = idx.get(mem.lower().strip()), idx.get(cat.lower().strip())
        if s is None or d is None or s == d:
            continue
        ment.append((s, d, min(0.99, max(0.01, c)), (s, d) in true))
    return {**it["raw"], "mentions": ment, "ext": {}}


def cmd_score(a):
    import torch
    from conf_exp import build, model_overrides, predict
    from src.data.prosqa_noisy import bfs_decision, prob_decision, to_records
    from src.data.prosqa_official import build_official_vocab
    torch.set_num_threads(4)
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    rows = {}

    per_item = {}

    def add(arm, it, ok, cost=0.0, lat=0.0):
        rows.setdefault(arm, []).append((it["tier"], it["domain"], float(ok), cost, lat))
        per_item.setdefault(arm, {})[it["id"]] = float(ok)

    def learned(raws, ckpt, proc, T, s):
        recs = to_records(raws, "conf", "test", seed=s * 10 + 2)
        vocab = build_official_vocab(recs, 32)
        m = build(model_overrides("conf", proc, T), vocab)
        m.load_state_dict(torch.load(ROOT / ckpt))
        p, y = predict(m, recs, vocab)
        return [float((pp > 0.5) == yy) for pp, yy in zip(p, y)]

    ex, costs = [], []
    for it in items:
        g = res.get(f"deepseek_extract|{it['id']}")
        ex.append(extracted(it, LC.parse_facts(g["text"]) if g else []))
        costs.append((g["cost"], g["latency"]) if g else (0, 0))
    arms = [("LIMINAL", "liminal", "results/long_conf/conf_liminal_s{s}/best.pt", 12),
            ("GIN-max", "gin", "results/long_conf/conf_gin_s{s}/best.pt", 12),
            ("LIMINAL, short-chain model", "liminal", "results/overfit/conf_liminal_s{s}_online_e40/best.pt", 8)]
    for lab, proc, ck, T in arms:
        for s in (0, 1):
            if not (ROOT / ck.format(s=s)).exists():
                continue
            for it, ok, c in zip(items, learned(ex, ck.format(s=s), proc, T, s), costs):
                add(f"DeepSeek extracts -> {lab} (s{s})", it, ok, *c)
    for k, (it, r, c) in enumerate(zip(items, ex, costs)):
        add("DeepSeek extracts -> graph search (any claim)", it, bfs_decision(r, "binary"), *c)
        add("DeepSeek extracts -> graph search (claims >= 0.5)", it, bfs_decision(r, "thresh"), *c)
        pt, pn = prob_decision(r, samples=2000, rng=np.random.default_rng(k))
        add("DeepSeek extracts -> probabilistic reasoner (independent claims)", it, 1.0 if pt > pn else 0.5 if pt == pn else 0.0, *c)
        for mk, lab in (("deepseek", "DeepSeek alone (reasoning)"), ("sonnet", "Sonnet 5.5 alone (reasoning)")):
            g = res.get(f"{mk}_alone|{it['id']}")
            if g:
                add(lab, it, parse_choice(g["text"], it["options"]) == it["label"], g["cost"], g["latency"])
    table = {}
    for arm, rs in rows.items():
        row = {"all": float(np.mean([r[2] for r in rs])), "n": len(rs),
               "usd_per_1k": 1000 * float(np.mean([r[3] for r in rs])), "latency_s": float(np.mean([r[4] for r in rs]))}
        for t, _, _ in TIERS_SPEC:
            row[t] = float(np.mean([r[2] for r in rs if r[0] == t]))
        for d in DOMAINS:
            row[d] = float(np.mean([r[2] for r in rs if r[1] == d]))
        table[arm] = row
        print(f"{arm:62s} all {row['all']:.3f} | medium {row['medium']:.2f} hard {row['hard']:.2f} very hard {row['very hard']:.2f}"
              f" | supply {row['supply']:.2f} company {row['company']:.2f} travel {row['travel']:.2f} | ${row['usd_per_1k']:.2f}/1k {row['latency_s']:.0f}s n={row['n']}")
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    (OUT / "per_item.json").write_text(json.dumps(per_item))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
