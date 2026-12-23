"""Plain-English uncertain arithmetic: LLM alone vs LLM extracts -> LIMINAL symbolic workspace -> exact executor.

    python scripts/workspace_llm.py build | run --max-sec 100 | score
100 questions: 50 worlds with 4-8 suppliers, 50 with 9-12 (from the workspace test sets).
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, pickle, random, re, sys, threading, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402
from src.data.uncertain_arith import RATES, bayes_map, execute, local_vote, workspace_graph  # noqa: E402

OUT = ROOT / "results" / "workspace_llm"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5"}
CUES = [["The signed delivery note says", "The official invoice shows"],
        ["The warehouse manager says", "A stock check found that"],
        ["Reportedly,", "It is said that"],
        ["A driver thinks", "A temp worker remembers that"],
        ["A rumour in the office says", "An unverified message claims"]]
SUPPLIERS = ["Northfield Farm", "Rossi Foods", "Elm Dairy", "Patel Wholesale", "Haddad Bakery", "Chen Traders",
             "Byrne Mill", "Okafor Produce", "Walsh Packing", "Silva Fresh", "Mensah Supplies", "Reid Grocers",
             "Hughes Orchard", "Novak Meats", "Turner Logistics", "Fischer Organics"]
TABLE = "; ".join(f"{' / '.join(repr(c) for c in cs)} {int(p * 100)}%" for cs, p in zip(CUES, RATES))


def render(w, rng):
    names = rng.sample(SUPPLIERS, w["Q"])
    sents = []
    for q, v, t in w["reports"]:
        sents.append(f"{rng.choice(CUES[t])} {names[q]} delivered {v} boxes.")
    for c in w["checks"]:
        cue = rng.choice(CUES[c["tier"]])
        if c["kind"] == "sum":
            who = ", ".join(names[x] for x in c["qs"][:-1]) + " and " + names[c["qs"][-1]]
            sents.append(f"{cue} {who} together delivered {c['value']} boxes.")
        else:
            a, b = names[c["qs"][0]], names[c["qs"][1]]
            v = c["value"]
            sents.append(f"{cue} {a} delivered {abs(v)} {'more' if v >= 0 else 'fewer'} boxes than {b}." if v else f"{cue} {a} and {b} delivered the same number of boxes.")
    rng.shuffle(sents)
    sents = [s[0].upper() + s[1:] for s in sents]
    who = [names[x] for x in w["target"]["qs"]]
    whos = ", ".join(who[:-1]) + " and " + who[-1]
    if w["target"]["mult"] == 1:
        q = f"How many boxes did {whos} deliver in total?"
    else:
        q = f"Each box holds {w['target']['mult']} bottles. How many bottles did {whos} deliver in total?"
    return names, " ".join(sents), q


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    sets = pickle.loads((ROOT / "results/workspace/_eval.pkl").read_bytes())
    items = []
    for name, key in (("medium", "test"), ("large", "test_big")):
        for i, w in enumerate(sets[key][:50]):
            names, story, q = render(w, random.Random(f"wsllm|{name}|{i}"))
            items.append({"id": f"{name}-{i}", "size": name, "w": w, "names": names, "story": story, "question": q})
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    it = items[60]
    print(it["story"], "\nQ:", it["question"], "->", it["w"]["answer"])


def alone_msgs(it):
    return [{"role": "user", "content": (
        f"{it['story']}\n\nQuestion: {it['question']}\n"
        f"Some statements are wrong, including some of the totals and differences. How often each kind of source is right: {TABLE}. "
        "Wrong figures for a supplier tend to repeat the same few wrong numbers. Work out the most likely true number of boxes for each "
        "supplier, using all the statements together, then answer.\n"
        "End your reply with a final line exactly: ANSWER: <number>")}]


def picks_msgs(it):
    w = it["w"]
    who = [it["names"][x] for x in w["target"]["qs"]]
    return [{"role": "user", "content": (
        f"{it['story']}\n\n"
        f"Some statements are wrong, including some of the totals and differences. How often each kind of source is right: {TABLE}. "
        "Wrong figures for a supplier tend to repeat the same few wrong numbers. Using all the statements together, decide the most "
        f"likely true number of boxes delivered by each of these suppliers: {', '.join(who)}. "
        "A calculator will compute the final answer from your numbers, so you do not need to do the final sum.\n"
        'End your reply with a final line exactly: VALUES: {"<supplier>": <boxes>, ...}')}]


def extract_msgs(it):
    return [{"role": "user", "content": (
        "Turn the statements below into JSON. Do not answer the question or decide which statements are true.\n"
        f"Classify each statement's source into a reliability tier 0-4 using this table (tier 0 = most reliable): "
        + "; ".join(f"tier {k}: {' / '.join(repr(c) for c in cs)}" for k, cs in enumerate(CUES)) + ".\n"
        'Reply with JSON only: {"reports": [{"supplier": "...", "boxes": 24, "tier": 0}], '
        '"totals": [{"suppliers": ["...", "..."], "boxes": 54, "tier": 1}], '
        '"differences": [{"more": "...", "less": "...", "boxes": 6, "tier": 2}], '
        '"question": {"suppliers": ["..."], "bottles_per_box": 1}}\n'
        "Rules: 'reports' are ONLY statements about a single supplier's own number of boxes (one entry per such sentence, keep repeats). "
        "A sentence about several suppliers 'together' goes ONLY in 'totals' (never in 'reports'). A sentence comparing two suppliers "
        "('X delivered 6 more/fewer boxes than Y') goes ONLY in 'differences', with 'more' = the supplier with more boxes. "
        "For 'A delivered the same number as B' use a difference of 0. Use bottles_per_box 1 if the question asks for boxes.\n\n"
        f"Statements: {it['story']}\nQuestion: {it['question']}")}]


def split_sentences(story):
    return [x.strip() + ("" if x.strip().endswith(".") else ".") for x in re.split(r"(?<=\.)\s+", story) if x.strip()]


def sentence_msgs(sent, names):
    tiers = "; ".join(f"tier {k}: {' / '.join(repr(c) for c in cs)}" for k, cs in enumerate(CUES))
    return [{"role": "user", "content": (
        f"Suppliers: {', '.join(names)}.\nSource tiers: {tiers}.\n"
        f"Sentence: {sent}\n"
        "Convert this one sentence to JSON. Use exactly one of these forms:\n"
        '{"type": "report", "supplier": "<name>", "boxes": <int>, "tier": <0-4>}  (one supplier\'s own number)\n'
        '{"type": "total", "suppliers": ["<name>", ...], "boxes": <int>, "tier": <0-4>}  (several suppliers together)\n'
        '{"type": "difference", "more": "<name>", "less": "<name>", "boxes": <int>, "tier": <0-4>}  (X delivered N more/fewer than Y; '
        "'more' is the one with more boxes; same number = 0)\nReply with the JSON only.")}]


def question_msgs(it):
    return [{"role": "user", "content": (
        f"Suppliers: {', '.join(it['names'])}.\nQuestion: {it['question']}\n"
        'Reply with JSON only: {"suppliers": ["<names the question asks about>"], "bottles_per_box": <int, 1 if it asks for boxes>}')}]


def jobs(items):
    out = []
    for it in items:
        out += [(f"deepseek_extract2|{it['id']}", "deepseek", "extract", it), (f"deepseek_alone|{it['id']}", "deepseek", "alone", it),
                (f"sonnet_alone|{it['id']}", "sonnet", "alone", it),
                (f"deepseek_picks|{it['id']}", "deepseek", "picks", it), (f"sonnet_picks|{it['id']}", "sonnet", "picks", it),
                (f"llama8b_extract2|{it['id']}", "llama8b", "extract", it), (f"llama8b_alone|{it['id']}", "llama8b", "alone", it),
                (f"llama8b_picks|{it['id']}", "llama8b", "picks", it)]
        for k, sent in enumerate(split_sentences(it["story"])):
            out.append((f"llama8b_sent|{it['id']}|{k}", "llama8b", ("sent", sent), it))
        out.append((f"llama8b_q|{it['id']}", "llama8b", "q", it))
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
            if isinstance(kind, tuple) or kind == "q":
                msgs = sentence_msgs(kind[1], it["names"]) if isinstance(kind, tuple) else question_msgs(it)
                res = LC.call(key, MODELS[mk], msgs, 0.0, json_mode=True, max_tokens=300)
            elif kind == "extract":
                res = LC.call(key, MODELS[mk], extract_msgs(it), 0.0, reasoning=False if mk == "deepseek" else None,
                              json_mode=True, max_tokens=6000)
            else:
                msgs = (picks_msgs if kind == "picks" else alone_msgs)(it)
                if mk == "llama8b":
                    msgs[0]["content"] = msgs[0]["content"].replace("End your reply", "Think it through step by step, then end your reply")
                res = LC.call(key, MODELS[mk], msgs, 1.0 if mk == "sonnet" else 0.0, reasoning=None if mk == "llama8b" else True,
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


def num(text):
    m = re.findall(r"ANSWER:\s*\**\s*\$?(-?[\d,]*\.?\d+)", text or "")
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def picks_answer(text, it):
    """Executor on the LLM's chosen values for the question's suppliers."""
    m = re.findall(r"VALUES:\s*(\{.*\})", text or "")
    if not m:
        return None
    try:
        d = {str(k).strip().lower(): float(v) for k, v in json.loads(m[-1]).items()}
    except Exception:  # noqa: BLE001
        return None
    w = it["w"]
    try:
        return w["target"]["mult"] * sum(d[it["names"][x].lower()] for x in w["target"]["qs"])
    except KeyError:
        return None


def parse_json(text):
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", t, flags=re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except Exception:  # noqa: BLE001
            return None


def sentencewise(it, res):
    d = {"reports": [], "totals": [], "differences": [], "question": None}
    n = len(split_sentences(it["story"]))
    for k in range(n):
        g = res.get(f"llama8b_sent|{it['id']}|{k}")
        j = parse_json(g["text"]) if g else None
        if not isinstance(j, dict):
            continue
        t = j.get("type")
        if t == "report":
            d["reports"].append(j)
        elif t == "total":
            d["totals"].append(j)
        elif t == "difference":
            d["differences"].append(j)
    g = res.get(f"llama8b_q|{it['id']}")
    d["question"] = parse_json(g["text"]) if g else None
    cost = sum(res[f"llama8b_sent|{it['id']}|{k}"]["cost"] for k in range(n) if f"llama8b_sent|{it['id']}|{k}" in res) + (g["cost"] if g else 0)
    return d, {"cost": cost, "latency": max([res[f"llama8b_sent|{it['id']}|{k}"]["latency"] for k in range(n) if f"llama8b_sent|{it['id']}|{k}" in res] or [0])}


def to_world(d, names):
    """LLM extraction -> world dict in the generator's format (only what the text states)."""
    if not d:
        return None
    idx = {n.lower(): i for i, n in enumerate(names)}
    Q = len(names)
    reports, checks = [], []
    for r in d.get("reports", []) or []:
        try:
            q = idx[str(r["supplier"]).strip().lower()]; reports.append((q, int(r["boxes"]), max(0, min(4, int(r["tier"])))))
        except Exception:  # noqa: BLE001
            continue
    for c in d.get("totals", []) or []:
        try:
            qs = [idx[str(s).strip().lower()] for s in c["suppliers"]]
            checks.append({"kind": "sum", "qs": qs, "value": int(c["boxes"]), "tier": max(0, min(4, int(c["tier"])))})
        except Exception:  # noqa: BLE001
            continue
    for c in d.get("differences", []) or []:
        try:
            qs = [idx[str(c["more"]).strip().lower()], idx[str(c["less"]).strip().lower()]]
            checks.append({"kind": "diff", "qs": qs, "value": int(c["boxes"]), "tier": max(0, min(4, int(c["tier"])))})
        except Exception:  # noqa: BLE001
            continue
    cands = [sorted({v for q2, v, _ in reports if q2 == q}) or [0] for q in range(Q)]
    try:
        tq = sorted({idx[str(s).strip().lower()] for s in d["question"]["suppliers"]}); mult = int(d["question"]["bottles_per_box"])
    except Exception:  # noqa: BLE001
        return None
    return {"Q": Q, "reports": reports, "cands": cands, "checks": checks, "target": {"qs": tq, "mult": mult}}


def cmd_score(a):
    import torch
    import workspace_exp as W
    torch.set_num_threads(4)
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    models = {}
    for proc in ("liminal", "gine"):
        if proc == "liminal":
            m = W.Workspace("liminal")
        else:
            tgt = W.n_params(W.Workspace("liminal"))
            m = W.Workspace("gine", width=min(range(32, 257, 4), key=lambda w: abs(W.n_params(W.Workspace("gine", width=w)) - tgt)))
        m.load_state_dict(torch.load(ROOT / f"results/workspace/{proc}_s0/best.pt")); m.steps = 12; m.eval()
        models[proc] = m
    rows = {}

    per_item = {}

    def add(arm, it, ok, g=None):
        rows.setdefault(arm, []).append((it["size"], float(ok), g["cost"] if g else 0.0, g["latency"] if g else 0.0))
        per_item.setdefault(arm, {})[it["id"]] = float(ok)

    for it in items:
        truth = it["w"]["answer"]
        for ex_mk, ex_lab in (("deepseek", "DeepSeek"), ("llama8b", "Llama-8B"), ("llama8b_sent", "Llama-8B (sentence by sentence)")):
            if ex_mk == "llama8b_sent":
                if f"llama8b_q|{it['id']}" not in res:
                    continue
                dj, g = sentencewise(it, res)
                w2 = to_world(dj, it["names"])
            else:
                g = res.get(f"{ex_mk}_extract2|{it['id']}")
                if not g:
                    continue
                w2 = to_world(parse_json(g["text"]), it["names"])
            ok_w = w2 is not None and bool(w2["target"]["qs"])
            graph = workspace_graph(w2) if ok_w else None
            fits = ok_w and len(graph["nodes"]) <= 64 and all(len(c) <= 3 for c in w2["cands"]) and w2["Q"] <= 12
            for proc, lab in (("liminal", "LIMINAL"), ("gine", "GIN")):
                ok = False
                if fits:
                    rec = {**w2, "graph": graph, "slot": list(range(64))[:len(graph["nodes"])], "true": [c[0] for c in w2["cands"]]}
                    with torch.no_grad():
                        pk = W.picks_from(models[proc](W.collate([rec])), [rec])[0]
                    ok = execute(w2, pk) == truth
                add(f"{ex_lab} extracts -> {lab} workspace -> executor", it, ok, g)
            add(f"{ex_lab} extracts -> local vote -> executor", it, ok_w and execute(w2, local_vote(w2)) == truth, g)
            bm = bayes_map(w2) if ok_w else None
            add(f"{ex_lab} extracts -> exact Bayes -> executor", it, bm is not None and execute(w2, bm) == truth, g)
        for mk, lab in (("deepseek", "DeepSeek alone (reasoning)"), ("sonnet", "Sonnet 5.5 alone (reasoning)"),
                        ("llama8b", "Llama-8B alone (step by step)")):
            g2 = res.get(f"{mk}_alone|{it['id']}")
            if g2:
                v = num(g2["text"])
                add(lab, it, v is not None and abs(v - truth) < 0.5, g2)
        for mk, lab in (("deepseek", "DeepSeek picks values -> executor"), ("sonnet", "Sonnet 5.5 picks values -> executor"),
                        ("llama8b", "Llama-8B picks values -> executor")):
            g2 = res.get(f"{mk}_picks|{it['id']}")
            if g2:
                add(lab, it, picks_answer(g2["text"], it) == truth, g2)
        w = it["w"]
        rec = {**w, "slot": list(range(64))[:len(w["graph"]["nodes"])]}
        with torch.no_grad():
            pk = W.picks_from(models["liminal"](W.collate([rec])), [rec])[0]
        add("LIMINAL workspace on the true statements", it, execute(w, pk) == truth)
    table = {}
    for arm, rs in rows.items():
        row = {"all": float(np.mean([r[1] for r in rs])), "n": len(rs), "usd_per_1k": 1000 * float(np.mean([r[2] for r in rs])),
               "latency_s": float(np.mean([r[3] for r in rs]))}
        for sz in ("medium", "large"):
            row[sz] = float(np.mean([r[1] for r in rs if r[0] == sz]))
        table[arm] = row
        print(f"{arm:55s} all {row['all']:.3f} | 4-8 suppliers {row['medium']:.2f} | 9-12 suppliers {row['large']:.2f} | ${row['usd_per_1k']:.2f}/1k {row['latency_s']:.0f}s n={row['n']}")
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    (OUT / "per_item.json").write_text(json.dumps(per_item))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=100)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--budget", type=float, default=3.3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
