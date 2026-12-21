"""LLM alone vs LLM-as-extractor + LIMINAL, on the text reachability puzzles.

    python scripts/llm_compare.py build                       # fixed question sets
    python scripts/llm_compare.py run --max-sec 150           # resumable API calls (threaded)
    python scripts/llm_compare.py score                       # LIMINAL + tables

Question sets (300 each, drawn once and frozen):
  formal   text test split (half the sentences in unseen phrasings)
  casual   casual-speech test split (half unseen casual phrasings)
  hard     6-hop proofs, 20-24 entities, more denials (0.3) and distractors (0.5), formal
Arms
  <m>_alone        the model reads text + question, reasons, answers (DeepSeek: reasoning on;
                   also without reasoning; Llama: chain-of-thought prompt)
  <m>_extract x3   the model lists the "is a" facts the text asserts (it never sees the question),
                   3 samples at temperature 0.7; confidence = agreement across samples, or the
                   model's own stated confidence; LIMINAL (trained only on simulated noise) answers
Results in results/llm_compare/. Spend is tracked from OpenRouter's reported cost and the run
stops at --budget dollars.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pickle
import random
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.prosqa_text import article, plural  # noqa: E402
from src.data.text_noisy import generate_text_split  # noqa: E402

OUT = ROOT / "results" / "llm_compare"
TP = ROOT / "results" / "text_pipeline"
MODELS = {"deepseek": "deepseek/deepseek-v4.1-flash", "llama8b": "meta-llama/llama-3.1-8b-instruct"}
ENV = Path(os.environ.get("LIMINAL_ENV", str(Path.home() / "mnt/LIMINAL/_confidence_exp/.env")))
N_PER_SET = 300


def api_key():
    for line in open(ENV, encoding="utf-8-sig"):
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENROUTER_API_KEY in .env")


# ----------------------------------------------------------------------------- question sets

def make_question(r, rng):
    opts = [r["target"], r["neg"]]
    rng.shuffle(opts)
    n = r["names"]
    return {"question": f"Is {n[r['root']]} {article(n[opts[0]])} or {article(n[opts[1]])}?",
            "options": [n[opts[0]], n[opts[1]]], "label": 0 if opts[0] == r["target"] else 1}


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "sets.pkl").exists():
        print("[skip] sets exist")
        return
    splits = pickle.loads((TP / "splits.pkl").read_bytes())
    hard = generate_text_split(N_PER_SET, 7301, ("train", "heldB"), 0.5, "eval", hops_range=(6, 6),
                               nodes_range=(20, 24), retract_frac=0.3, distract_frac=0.5)
    sets = {}
    for name, rs in (("formal", splits["test"]), ("casual", splits["casual_test"]), ("hard", hard)):
        rng = random.Random(f"llm_compare|{name}")
        idx = sorted(rng.sample(range(len(rs)), N_PER_SET)) if len(rs) > N_PER_SET else list(range(len(rs)))
        items = []
        for i in idx:
            r = rs[i]
            q = make_question(r, rng)
            items.append({**q, "graph": r, "id": f"{name}-{i}"})
        sets[name] = items
    (OUT / "sets.pkl").write_bytes(pickle.dumps(sets))
    print({k: len(v) for k, v in sets.items()})


# ----------------------------------------------------------------------------- prompts

def facts_text(r):
    return " ".join(s["text"].rstrip(".!") + "." for s in r["sentences"])


def numbered(r):
    return "\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(r["sentences"]))


def alone_messages(item, cot):
    r = item["graph"]
    instr = ("Some statements are denied or are about unrelated relations; use only what is stated as true. "
             "'Every A is a B' means anything that is an A is also a B, and this chains.")
    ask = ("Think it through step by step, then " if cot else "") + \
        f"end your reply with a final line exactly of the form: ANSWER: <{item['options'][0]} or {item['options'][1]}>"
    return [{"role": "user", "content": f"{facts_text(r)}\n\nQuestion: {item['question']}\n{instr}\n{ask}"}]


def extract_messages(item):
    r = item["graph"]
    return [{"role": "user", "content": (
        "Below are numbered sentences. List every category-membership fact that a sentence asserts as TRUE, "
        "such as 'every A is a B', 'all As are Bs', 'A is one of the Bs' or 'Tom is a B'.\n"
        "Do NOT list claims that the sentence denies or calls false, and do NOT list other relations "
        "(likes, fears, wants to meet, taller than, etc.).\n"
        "Write each name in the singular, spelled exactly as in the text. For each fact give your "
        "confidence (0 to 1) that the sentence really asserts it.\n"
        'Reply with JSON only: {"facts": [{"sentence": 1, "member": "A", "category": "B", "confidence": 0.9}]}\n\n'
        + numbered(r))}]


# ----------------------------------------------------------------------------- API

class Spend:
    def __init__(self, path, budget):
        self.path, self.budget, self.lock = path, budget, threading.Lock()
        self.total = json.loads(path.read_text())["usd"] if path.exists() else 0.0

    def add(self, usd):
        with self.lock:
            self.total += usd
            self.path.write_text(json.dumps({"usd": self.total}))

    def over(self):
        return self.total >= self.budget


def call(key, model, messages, temperature, reasoning=None, json_mode=False, max_tokens=4000):
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "usage": {"include": True}}
    if reasoning is not None:
        body["reasoning"] = {"enabled": bool(reasoning)}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "X-Title": "LIMINAL experiment"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=170))
    msg = r["choices"][0]["message"]
    u = r.get("usage", {})
    return {"text": msg.get("content") or "", "usage": u, "cost": float(u.get("cost") or 0.0),
            "latency": time.time() - t0, "model_used": r.get("model")}


def jobs(sets):
    """(job_id, model_key, kind, item, sample) for every call in the experiment."""
    out = []
    for name, items in sets.items():
        for it in items:
            out.append((f"deepseek_alone_reason|{it['id']}", "deepseek", "alone_reason", it, 0))
            out.append((f"deepseek_alone_noreason|{it['id']}", "deepseek", "alone_noreason", it, 0))
            out.append((f"llama8b_alone|{it['id']}", "llama8b", "alone_cot", it, 0))
            for m in ("deepseek", "llama8b"):
                for k in range(3):
                    out.append((f"{m}_extract|{it['id']}|{k}", m, "extract", it, k))
    return out


def cmd_run(a):
    key = api_key()
    sets = pickle.loads((OUT / "sets.pkl").read_bytes())
    cache_p = OUT / "responses.jsonl"
    done = set()
    if cache_p.exists():
        for line in open(cache_p, encoding="utf-8"):
            try:
                done.add(json.loads(line)["job"])
            except Exception:  # noqa: BLE001
                pass
    spend = Spend(OUT / "spend.json", a.budget)
    todo = [j for j in jobs(sets) if j[0] not in done]
    if a.only:
        todo = [j for j in todo if j[0].startswith(a.only)]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}")
    lock = threading.Lock()
    t0 = time.time()

    def work(j):
        jid, mk, kind, it, k = j
        if spend.over() or (a.max_sec and time.time() - t0 > a.max_sec):
            return "skip"
        try:
            if kind == "extract":
                res = call(key, MODELS[mk], extract_messages(it), 0.7, reasoning=False if mk == "deepseek" else None,
                           json_mode=True, max_tokens=3000)
            elif kind == "alone_reason":
                res = call(key, MODELS[mk], alone_messages(it, cot=False), 0.0, reasoning=True, max_tokens=12000)
            elif kind == "alone_noreason":
                res = call(key, MODELS[mk], alone_messages(it, cot=False), 0.0, reasoning=False, max_tokens=1500)
            else:
                res = call(key, MODELS[mk], alone_messages(it, cot=True), 0.0, max_tokens=2000)
        except Exception as e:  # noqa: BLE001
            return f"err {type(e).__name__}: {str(e)[:120]}"
        spend.add(res["cost"])
        with lock:
            with open(cache_p, "a", encoding="utf-8") as f:
                f.write(json.dumps({"job": jid, **res}) + "\n")
        return "ok"

    stats = {}
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for st in ex.map(work, todo):
            key_ = st if not st.startswith("err") else "err"
            stats[key_] = stats.get(key_, 0) + 1
            if st.startswith("err") and stats["err"] <= 3:
                print(st)
    print(f"[run] {stats} spent ${spend.total:.3f} in {time.time() - t0:.0f}s")
    remaining = len(todo) - stats.get("ok", 0)
    if spend.over():
        print("[budget] stopped at budget")
        return 4
    return 3 if remaining > 0 else 0


# ----------------------------------------------------------------------------- scoring

def load_responses():
    res = {}
    for line in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(line)
        res[d["job"]] = d
    return res


def parse_answer(text, options):
    m = re.findall(r"ANSWER:\s*\**\s*(?:an?\s+)?([A-Za-z]+)", text or "", flags=re.IGNORECASE)
    cand = m[-1].lower() if m else ""
    for i, o in enumerate(options):
        if cand in (o.lower(), plural(o).lower()):
            return i
    tail = (text or "")[-200:].lower()
    hits = [i for i, o in enumerate(options) if o.lower() in tail]
    return hits[-1] if len(hits) == 1 else None


def parse_facts(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    try:
        d = json.loads(t)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", t, flags=re.DOTALL)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None
    facts = d.get("facts", d if isinstance(d, list) else [])
    out = []
    for f in facts if isinstance(facts, list) else []:
        try:
            out.append((str(f["member"]).strip(), str(f["category"]).strip(), float(f.get("confidence", 1.0))))
        except Exception:  # noqa: BLE001
            continue
    return out


def name_index(r):
    idx = {}
    for i, n in enumerate(r["names"]):
        for form in (n, plural(n)):
            idx[form.lower()] = i
    return idx


def extracted_raw(item, samples, mode):
    """Mentions for prosqa_noisy from k extraction samples.
    mode: 'agree' = fraction of samples listing the edge; 'stated' = mean stated confidence
    (0 when absent); 'union' = any sample, confidence 0.99 (no confidence information)."""
    r = item["graph"]
    idx = name_index(r)
    k = len(samples)
    seen, stated = {}, {}
    for facts in samples:
        here = set()
        for mem, cat, c in facts or []:
            a_, b_ = idx.get(mem.lower()), idx.get(cat.lower())
            if a_ is None or b_ is None or a_ == b_:
                continue
            if (a_, b_) in here:
                continue
            here.add((a_, b_))
            seen[(a_, b_)] = seen.get((a_, b_), 0) + 1
            stated[(a_, b_)] = stated.get((a_, b_), 0.0) + max(0.0, min(1.0, c))
    true = set(r["true_edges"])
    ment = []
    for e, cnt in seen.items():
        if mode == "agree":
            c = cnt / k
        elif mode == "stated":
            c = stated[e] / k
        else:
            c = 0.99
        ment.append((e[0], e[1], min(0.99, max(0.01, c)), e in true))
    return {"num_nodes": r["num_nodes"], "hops": r["hops"], "true_edges": list(r["true_edges"]), "mentions": ment,
            "root": r["root"], "target": r["target"],
            "neg": r["neg"], "ext": {}}


def cmd_score(a):
    import torch
    from conf_exp import acc, build, model_overrides, predict
    from src.data.prosqa_noisy import to_records
    from src.data.prosqa_official import build_official_vocab
    torch.set_num_threads(4)
    sets = pickle.loads((OUT / "sets.pkl").read_bytes())
    res = load_responses()
    prices = {}
    table, detail = {}, {}
    ckpts = [ROOT / f"results/overfit/conf_liminal_s{s}_online_e40/best.pt" for s in (0, 1)]

    def liminal_acc(raws, labels_from_items):
        accs = []
        for s, ck in enumerate(ckpts):
            recs = to_records(raws, "conf", "test", seed=s * 10 + 2)
            vocab = build_official_vocab(recs, 32)
            m = build(model_overrides("conf", "liminal", 8), vocab)
            m.load_state_dict(torch.load(ck))
            p, y = predict(m, recs, vocab)
            accs.append(acc(p, y))
        return float(np.mean(accs)), accs

    for name, items in sets.items():
        row = {}
        for arm, prefix in (("deepseek alone (reasoning)", "deepseek_alone_reason"),
                            ("deepseek alone (no reasoning)", "deepseek_alone_noreason"),
                            ("llama-8B alone (chain of thought)", "llama8b_alone")):
            got = [res.get(f"{prefix}|{it['id']}") for it in items]
            ok = [g for g in got if g]
            if not ok:
                continue
            correct = [parse_answer(g["text"], it["options"]) == it["label"] for g, it in zip(got, items) if g]
            unparsed = sum(parse_answer(g["text"], it["options"]) is None for g, it in zip(got, items) if g)
            row[arm] = {"acc": float(np.mean(correct)), "n": len(ok), "unparsed": unparsed,
                        "usd_per_q": float(np.mean([g["cost"] for g in ok])),
                        "latency_s": float(np.mean([g["latency"] for g in ok])),
                        "out_tokens": float(np.mean([g["usage"].get("completion_tokens", 0) for g in ok]))}
        for m in ("deepseek", "llama8b"):
            samples, costs, lats = [], [], []
            for it in items:
                ss = [res.get(f"{m}_extract|{it['id']}|{k}") for k in range(3)]
                if not all(ss):
                    samples = None
                    break
                samples.append([parse_facts(s_["text"]) for s_ in ss])
                costs.append(sum(s_["cost"] for s_ in ss))
                lats.append(max(s_["latency"] for s_ in ss))
            if samples is None:
                continue
            fails = sum(f is None for smp in samples for f in smp)
            for mode, label in (("agree", "3 samples, confidence = agreement"),
                                ("stated", "3 samples, confidence = stated"),
                                ("union", "3 samples, no confidence")):
                raws = [extracted_raw(it, smp, mode) for it, smp in zip(items, samples)]
                # Labels for LIMINAL come from prosqa_noisy.to_records (its own option order);
                # accuracy is about picking the target, so it is comparable to the LLM arms.
                acc_, per = liminal_acc(raws, items)
                rec = np.mean([len({(s, d) for s, d, c, t in r_["mentions"] if t and c >= 0.5}) / len(r_["true_edges"]) for r_ in raws])
                fal = np.mean([sum(1 for s, d, c, t in r_["mentions"] if not t and c >= 0.5) for r_ in raws])
                row[f"{'deepseek' if m == 'deepseek' else 'llama-8B'} extracts → LIMINAL ({label})"] = {
                    "acc": acc_, "per_seed": per, "usd_per_q": float(np.mean(costs)), "latency_s": float(np.mean(lats)),
                    "edge_recall@0.5": float(rec), "false_edges@0.5": float(fal), "json_failures": fails}
            # first sample only (single call), no confidence
            raws = [extracted_raw(it, smp[:1], "union") for it, smp in zip(items, samples)]
            acc_, per = liminal_acc(raws, items)
            row[f"{'deepseek' if m == 'deepseek' else 'llama-8B'} extracts → LIMINAL (1 sample, no confidence)"] = {
                "acc": acc_, "per_seed": per, "usd_per_q": float(np.mean(costs)) / 3}
        table[name] = row
        print(f"\n== {name} ==")
        for k_, v in row.items():
            extra = f" recall {v['edge_recall@0.5']:.2f} false {v['false_edges@0.5']:.1f}" if "edge_recall@0.5" in v else ""
            print(f"{k_:62s} acc {v['acc']:.3f}  ${v['usd_per_q'] * 1000:.2f}/1k q{extra}")
    (OUT / "results.json").write_text(json.dumps(table, indent=2))
    sp = json.loads((OUT / "spend.json").read_text())["usd"] if (OUT / "spend.json").exists() else 0
    print(f"\nTotal spend ${sp:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--budget", type=float, default=4.5)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
