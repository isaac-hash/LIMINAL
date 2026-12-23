"""Nigerian figure check: DeepSeek alone vs DeepSeek + LIMINAL (liminal/decide) on real conflicting web claims.

    python scripts/ng_figures_check.py run      (LLM calls; cached)
    python scripts/ng_figures_check.py score
Every arm sees the same evidence for each figure: each source's value, its type and its date. The LLMs must pick the
true current value; LIMINAL decides through the API engine, with and without the prefer_recent rule. Baselines:
majority of claims, reliability-weighted vote. LLM arms run 3 times (mean reported).
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, random, re, sys, threading
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402

DATA = ROOT / "data/ng_figures/figures.json"
OUT = ROOT / "results/ng_figures"
MODELS = {"deepseek": "deepseek/deepseek-v4.1-flash", "sonnet": "anthropic/claude-sonnet-5.5"}
RUNS = 3


def figures():
    figs = json.loads(DATA.read_text())["figures"]
    for f in figs:                                   # fixed shuffle so list order carries no hint
        random.Random(f"ngfig|{f['id']}").shuffle(f["claims"])
    return figs


def fmt(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"


def msgs(f):
    lines = "\n".join(f"{i+1}. {c['source']} ({c['source_type']} source, dated {c['as_of']}): {fmt(c['value'])} {f['unit']}"
                      for i, c in enumerate(f["claims"]))
    return [{"role": "user", "content": (
        f"Today is 23 December 2026. A founder in Nigeria needs this figure for a business plan.\n\nQuestion: {f['question']}\n\n"
        f"What different sources say:\n{lines}\n\nSome of these are out of date, misquoted or about something slightly different. "
        "Decide which value is correct now, using the sources and their dates. "
        f"End with a final line exactly: ANSWER: <number in {f['unit']}, digits only>")}]


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    key = LC.api_key(); cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp)} if cp.exists() else set()
    jobs = [(f"{mk}|{f['id']}|{r}", mk, f) for f in figures() for mk in MODELS for r in range(RUNS)]
    todo = [j for j in jobs if j[0] not in done]
    lock = threading.Lock()

    def work(j):
        jid, mk, f = j
        try:
            res = LC.call(key, MODELS[mk], msgs(f), 1.0 if mk == "sonnet" else 0.6, reasoning=True, max_tokens=16000)
        except Exception as e:  # noqa: BLE001
            return f"err {e}"
        with lock, open(cp, "a") as fh:
            fh.write(json.dumps({"job": jid, **res}) + "\n")
        return "ok"
    with cf.ThreadPoolExecutor(12) as ex:
        print(Counter(ex.map(work, todo)))


def num(text):
    m = re.findall(r"ANSWER:\s*\**\s*([\d,]*\.?\d+)", text or "")
    return float(m[-1].replace(",", "")) if m else None


def ok(v, f):
    return v is not None and f["accept"][0] - 1e-9 <= v <= f["accept"][1] + 1e-9


def cmd_score(a):
    from liminal_api.decide import DecideRequest, Engine, reliability
    eng = Engine(ROOT / "models/api/decide_liminal.pt")
    res = {}
    for l in open(OUT / "responses.jsonl"):
        j = json.loads(l); res[j["job"]] = j
    rows, table = [], {}
    for f in figures():
        def decide(prefer):
            req = DecideRequest(quantities=[{"id": f["id"], "prefer_recent": prefer and f["prefer_recent"]}],
                                claims=[{**c, "quantity": f["id"]} for c in f["claims"]])
            return eng.decide(req)["decisions"][0]
        d1, d2 = decide(False), decide(True)
        maj = Counter(c["value"] for c in f["claims"]).most_common(1)[0][0]
        row = {"id": f["id"], "truth": f["truth"], "prefer_recent": f["prefer_recent"],
               "majority": maj, "weighted_vote": d1["weighted_vote_value"],
               "liminal": d1["value"], "liminal_trust": d1["trust"], "liminal_conf": d1["confidence"],
               "liminal_recent": d2["value"], "liminal_recent_trust": d2["trust"], "liminal_recent_conf": d2["confidence"]}
        for mk in MODELS:
            vals = [num(res[f"{mk}|{f['id']}|{r}"]["text"]) if f"{mk}|{f['id']}|{r}" in res else None for r in range(RUNS)]
            row[mk] = vals
            row[mk + "_cost"] = sum(res.get(f"{mk}|{f['id']}|{r}", {}).get("cost", 0) for r in range(RUNS)) / RUNS
        rows.append(row)
    figs = {f["id"]: f for f in figures()}
    arms = {"majority of sources": lambda r: [r["majority"]], "reliability-weighted vote": lambda r: [r["weighted_vote"]],
            "LIMINAL (no dates)": lambda r: [r["liminal"]], "LIMINAL + prefer_recent": lambda r: [r["liminal_recent"]],
            "DeepSeek alone (3 runs)": lambda r: r["deepseek"], "Sonnet 5.5 alone (3 runs)": lambda r: r["sonnet"]}
    for name, fn in arms.items():
        per = [sum(ok(v, figs[r["id"]]) for v in fn(r)) / len(fn(r)) for r in rows]
        table[name] = {"acc": round(sum(per) / len(per), 3), "per_figure": {r["id"]: round(p, 2) for r, p in zip(rows, per)}}
    for t in ("liminal", "liminal_recent"):
        tr = [ok(r[t], figs[r["id"]]) for r in rows if r[t + "_trust"] == "trust"]
        ch = [ok(r[t], figs[r["id"]]) for r in rows if r[t + "_trust"] != "trust"]
        table[t + "_trust_label"] = {"trust_n": len(tr), "trust_correct": sum(tr), "check_n": len(ch), "check_correct": sum(ch)}
    for mk in MODELS:
        table[mk + "_usd_per_question"] = round(sum(r[mk + "_cost"] for r in rows) / len(rows), 5)
    (OUT / "results.json").write_text(json.dumps({"table": table, "rows": rows}, indent=1))
    for k, v in table.items():
        print(k, v if not isinstance(v, dict) or "acc" not in v else f"{v['acc']:.3f}  {v['per_figure']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["run", "score"]); a = p.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)
