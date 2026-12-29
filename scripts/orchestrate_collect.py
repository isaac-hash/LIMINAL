"""Multi-agent orchestration test, step 1: collect answers.

GSM8K test (1,319 problems, MIT licence). Five cheap agents from different providers each solve every problem
independently; a stronger model (the escalation target) also solves every problem, so any escalation policy can be
scored afterwards (its cost is charged only for the items a policy escalates). An LLM judge reviews the five agent
solutions on problems where the agents disagree.

Resumable, time-budgeted: run repeatedly; exit code 3 = more to do.
  python scripts/orchestrate_collect.py --phase agents|strong|judge [--budget 160]
"""
import argparse, json, math, os, re, sys, time, random, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = os.environ.get("ORCH_DATASET", "gsm8k")      # gsm8k | math500 (numeric-answer subset)
OUT = ROOT / "results" / ("orchestrate" if DATASET == "gsm8k" else f"orchestrate_{DATASET}")
CACHE = OUT / "cache"
AGENTS = ["meta-llama/llama-3.1-8b-instruct", "mistralai/mistral-small-24b-instruct-2501", "google/gemma-3-12b-it",
          "deepseek/deepseek-v4.1-flash-1214", "microsoft/phi-4"]
STRONG = "openai/gpt-oss-120b"          # escalation target (reasoning on)
TIMEOUT = 60 if os.environ.get("ORCH_DATASET", "gsm8k") == "gsm8k" else 150
JUDGE = "deepseek/deepseek-v4.1-flash-1214"  # LLM-judge orchestrator (a common pattern: one model reviews all answers)
PROMPT = ("Solve this math word problem. Show brief working, then end with a final line of the form "
          "'Answer: <number>' (digits only, no units).\n\nProblem: {q}")


def load_env():
    for line in (ROOT / "_confidence_exp" / ".env").read_text().splitlines():
        line = line.strip().replace("\r", "")
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def questions():
    if DATASET == "math500":
        rows = [json.loads(l) for l in (ROOT / "data" / "math500" / "test.jsonl").read_text().splitlines() if l.strip()]
        qs = [{"id": "m" + r["unique_id"].replace("/", "_").replace(".json", ""), "q": r["problem"], "gold": num(r["answer"]),
               "level": r["level"]} for r in rows if re.fullmatch(r"-?\d+(\.\d+)?", r["answer"].replace(",", "").strip())]
        rng = random.Random(0); rng.shuffle(qs)
        for i, x in enumerate(qs): x["split"] = "dev" if i < 120 else "test"
        return qs
    import pandas as pd
    d = pd.read_parquet(ROOT / "data" / "gsm8k" / "test.parquet")
    qs = [{"id": f"g{i}", "q": r.question, "gold": num(r.answer.split("####")[-1])} for i, r in enumerate(d.itertuples())]
    rng = random.Random(0); rng.shuffle(qs)
    for i, x in enumerate(qs): x["split"] = "dev" if i < 400 else "test"
    return qs


def num(s):
    s = (s or "").replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m: return None
    v = float(m[-1])
    if not math.isfinite(v) or abs(v) > 1e15: return None
    return int(v) if v == int(v) else round(v, 4)


def parse(txt):
    m = re.findall(r"answer\s*[:=]\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", txt or "", re.I)
    if m: return num(m[-1])
    m = re.findall(r"\\boxed\{([^}]*)\}", txt or "")
    return num(m[-1]) if m else num(txt)


def chat(model, msgs, max_tokens, reasoning=False):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens,
            "reasoning": {"effort": "medium"} if reasoning else {"enabled": False}}
    data = json.dumps(body).encode()
    for t in range(2):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=data, method="POST",
                                         headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                                  "Content-Type": "application/json", "User-Agent": "liminal-research"})
            r = json.load(urllib.request.urlopen(req, timeout=TIMEOUT))
            u = r.get("usage") or {}
            return {"text": r["choices"][0]["message"].get("content") or "", "cost": float(u.get("cost") or 0),
                    "out_tokens": u.get("completion_tokens")}
        except Exception as e:
            err = str(e); time.sleep(3 + 5 * t)
    return {"text": "", "cost": 0.0, "error": err}


def write(f, v):
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(v)); tmp.replace(f)


def judge_prompt(x, sols):
    parts = "\n\n".join(f"--- Solution {i + 1} ---\n{s[-1500:]}" for i, s in enumerate(sols))
    return ("Several assistants solved the same math word problem and their final answers disagree. Check their "
            "working, decide which final answer is correct (you may also correct them all), and end with a final "
            f"line 'Answer: <number>'.\n\nProblem: {x['q']}\n\n{parts}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", default="agents"); ap.add_argument("--budget", type=float, default=160)
    a = ap.parse_args(); load_env(); CACHE.mkdir(parents=True, exist_ok=True); t0 = time.time()
    qs = questions(); jobs = []
    if a.phase == "agents":
        for m in AGENTS:
            for x in qs:
                f = CACHE / f"{m.replace('/', '_')}__{x['id']}.json"
                if not f.exists(): jobs.append((f, m, [{"role": "user", "content": PROMPT.format(q=x["q"])}], 700 if DATASET == "gsm8k" else 1800, False))
    elif a.phase == "strong":
        for x in qs:
            f = CACHE / f"STRONG__{x['id']}.json"
            if not f.exists(): jobs.append((f, STRONG, [{"role": "user", "content": PROMPT.format(q=x["q"])}], 4000 if DATASET == "gsm8k" else 12000, True))
    elif a.phase == "judge":
        for x in qs:
            f = CACHE / f"JUDGE__{x['id']}.json"
            if f.exists(): continue
            got = [json.loads((CACHE / f"{m.replace('/', '_')}__{x['id']}.json").read_text()) for m in AGENTS]
            if len({parse(g["text"]) for g in got}) > 1:
                jobs.append((f, JUDGE, [{"role": "user", "content": judge_prompt(x, [g["text"] for g in got])}], 900, False))
    print(f"{a.phase}: {len(jobs)} calls to do", flush=True)
    done = 0
    with ThreadPoolExecutor(24) as ex:
        futs = {}
        it = iter(jobs)
        def submit():
            j = next(it, None)
            if j and time.time() - t0 < a.budget - 40: futs[ex.submit(chat, j[1], j[2], j[3], j[4])] = j
        for _ in range(48): submit()
        while futs:
            for fu in as_completed(list(futs)):
                j = futs.pop(fu); r = fu.result()
                if r["text"]: write(j[0], r); done += 1
                submit(); break
    left = len(jobs) - done
    print(f"done {done}, left {left}, {time.time() - t0:.0f}s", flush=True)
    sys.exit(3 if left else 0)


if __name__ == "__main__":
    main()
