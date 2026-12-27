"""Phase 4 of the memory fix: LongMemEval's 78 knowledge-update questions (oracle sessions), real conversations.

    python scripts/longmemeval_ku.py --time-budget 150    # resumable; exit 3 = call again; then --report

Per question, DeepSeek (OpenRouter) does three jobs, each cached in results/longmemeval/cache/:
  alone    reads the whole history and answers (full-context baseline)
  extract  lists every mention of the thing asked about: value, session, who said it, how it was said (schema-checked,
           one retry). The memory arms all use this same extraction:
             latest_wins   newest mention
             latest_firm   newest firm statement (update / correction / fell_through), else newest passing
             liminal       memory-tuned LIMINAL (results/memory_train/s0/best.pt) with the phase-2 features
             decide1       the served liminal/decide model, same request
           Reliabilities come from the SYNTHETIC dev table (demos/agent_memory, seed 101): a transfer test.
  judge    is each arm's answer correct given the gold answer (yes/no), as LongMemEval scores with an LLM judge.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, hashlib, json, os, re, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos" / "agent_memory"))
OUT = ROOT / "results" / "longmemeval"; CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")
KINDS = ["update", "passing", "plan", "third_party", "inferred", "hypothetical", "correction", "fell_through"]
FIRM = {"update", "correction", "fell_through"}
import threading
_LOCK = threading.Lock()


def chat(msgs, max_tokens=1500):
    key = os.environ["OPENROUTER_API_KEY"]
    body = json.dumps({"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": max_tokens,
                       "reasoning": {"enabled": False}}).encode()
    for t in range(4):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, method="POST",
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=170))
            return r["choices"][0]["message"]["content"] or "", float((r.get("usage") or {}).get("cost") or 0)
        except Exception:
            time.sleep(3 + 5 * t)
    return "", 0.0


def cached(kind, q, fn):
    f = CACHE / f"{kind}_{q['question_id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    v = fn(); f.write_text(json.dumps(v)); return v


def history(q):
    out = []
    dates = q["haystack_dates"] if isinstance(q["haystack_dates"], list) else json.loads(q["haystack_dates"].replace("'", "\""))
    for i, (date, sess) in enumerate(zip(dates, q["haystack_sessions"])):
        out.append(f"=== Session {i + 1} ({date}) ===")
        out += [f"{t['role']}: {t['content']}" for t in sess]
    return "\n".join(out)


def alone(q):
    txt, c = chat([{"role": "user", "content": f"Chat history:\n{history(q)}\n\nCurrent date: {q['question_date']}\n"
                    f"Question: {q['question']}\nAnswer with the current value only, in a few words."}], 200)
    return {"answer": txt.strip(), "cost": c}


def extract(q):
    prompt = (f"Chat history:\n{history(q)}\n\nQuestion that will be asked later: {q['question']}\n\n"
              "List EVERY mention in the history of the value this question asks about, including old values, plans, "
              "guesses and corrections. For each: the value as a short canonical phrase (same wording for the same "
              "value), the session number, who said it (user or assistant), and how it was said: "
              f"{', '.join(KINDS)} ('update' = firm statement of a new or current value; 'passing' = casual mention "
              "of the current value; 'inferred' = an assistant guess; 'fell_through' = a planned change that did not "
              "happen, restating the value).\n"
              'JSON only: {"mentions": [{"value": "25:50", "session": 2, "speaker": "user", "kind": "update", '
              '"quote": "<= 15 words"}]}')
    msgs = [{"role": "user", "content": prompt}]
    cost, mentions = 0.0, None
    for attempt in range(2):
        txt, c = chat(msgs); cost += c
        m = re.search(r"\{.*\}", txt, re.S)
        errs = []
        try:
            raw = json.loads(m.group(0))["mentions"] if m else None
            assert isinstance(raw, list)
            mentions = []
            for i, x in enumerate(raw):
                if not isinstance(x, dict) or x.get("kind") not in KINDS or not str(x.get("value", "")).strip():
                    errs.append(f"mention {i + 1}: kind must be one of {KINDS} and value non-empty"); continue
                try:
                    s = int(x.get("session"))
                except (TypeError, ValueError):
                    errs.append(f"mention {i + 1}: session must be a number"); continue
                mentions.append({"value": " ".join(str(x["value"]).split()), "session": s,
                                 "speaker": x.get("speaker", "user"), "kind": x["kind"], "quote": str(x.get("quote", ""))[:200]})
        except Exception as e:
            errs.append(f"reply is not the JSON asked for ({type(e).__name__})")
        if not errs:
            break
        msgs += [{"role": "assistant", "content": txt}, {"role": "user", "content": "Fix these and reply with the whole JSON:\n" + "\n".join(errs)}]
    return {"mentions": mentions or [], "cost": cost}


def judge(q, answer):
    if not answer:
        return {"ok": False, "cost": 0.0}
    txt, c = chat([{"role": "user", "content": (
        f"Question: {q['question']}\nCorrect answer: {q['answer']}\nResponse: {answer}\n\n"
        "This is a knowledge-update question: the response is correct only if it gives the UPDATED value (it may say "
        "more, e.g. mention the old value too, as long as it gives the updated one as the answer). If the correct "
        "answer says the information is not available, the response is correct only if it says so. Reply yes or no.")}], 5)
    return {"ok": txt.strip().lower().startswith("yes"), "cost": c}


def memory_answers(q, mentions, engines, table):
    from memory.liminal_layer import features, dedupe, build_request  # noqa
    if not mentions:
        return {k: "" for k in ("latest_wins", "latest_firm", *engines)}, {}
    n_s = len(q["haystack_sessions"])
    vis = sorted([{"i": i, "value": m["value"].lower(), "shown": m["kind"], "session": m["session"] - 1, "orig": m["value"]}
                  for i, m in enumerate(mentions)], key=lambda v: (v["session"], v["i"]))
    out = {"latest_wins": vis[-1]["orig"]}
    firm = [v for v in vis if v["shown"] in FIRM]; passing = [v for v in vis if v["shown"] == "passing"]
    out["latest_firm"] = (firm or passing or vis)[-1]["orig"]
    dv = dedupe(vis); codes, claims, orig = {}, [], {}
    for v, f in zip(dv, features(dv, n_s, True)):
        codes.setdefault(v["value"], float(len(codes) + 1)); orig[codes[v["value"]]] = v["orig"]
        claims.append({"quantity": "x", "value": codes[v["value"]], "reliability": table(f), "source": f"{f[0]} s{v['session']}"})
    trust = {}
    for name, (D, E) in engines.items():
        with _LOCK:                        # an engine keeps per-request state: one request at a time
            d = E.decide(D.DecideRequest(claims=claims))["decisions"][0]
        out[name] = orig.get(d["value"], ""); trust[name] = d["trust"] == "trust"
    return out, trust


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--time-budget", type=float, default=0); ap.add_argument("--report", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    data = [x for x in json.load(open(OUT / "longmemeval_oracle.json")) if x["question_type"] == "knowledge-update"]
    from memory.world import make_users
    from memory.liminal_layer import ReliabilityTable
    from liminal_api import decide as D
    table = ReliabilityTable().fit(make_users(400, seed=101), ["city", "employer", "diet", "car", "dogs", "cats", "pets_total"], v2=True)
    kw = dict(slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True)
    engines = {"liminal": (D, D.Engine(ROOT / "results/memory_train/s0/best.pt", **kw)),
               "decide1": (D, D.Engine(ROOT / "models/api/decide_liminal.pt"))}
    arms = ["alone", "latest_wins", "latest_firm", "liminal", "decide1"]

    def one(q):
        al = cached("alone", q, lambda: alone(q)); ex = cached("extract", q, lambda: extract(q))
        ans, trust = memory_answers(q, ex["mentions"], engines, table)
        ans["alone"] = al["answer"]
        res = {"qid": q["question_id"], "abs": q["question_id"].endswith("_abs"), "n_mentions": len(ex["mentions"]),
               "answers": ans, "trust": trust, "cost": al["cost"] + ex["cost"]}
        for arm in arms:
            h = hashlib.sha1(ans[arm].encode()).hexdigest()[:10]
            j = cached(f"judge_{h}", q, lambda: judge(q, ans[arm]))
            res[arm] = j["ok"]; res["cost"] += j["cost"]
        return res

    done = {f.stem: json.loads(f.read_text()) for f in (OUT / "rows").glob("*.json")} if (OUT / "rows").exists() else {}
    (OUT / "rows").mkdir(exist_ok=True)
    todo = [q for q in data if q["question_id"] not in done]
    if not a.report and todo:
        with cf.ThreadPoolExecutor(8) as ex:
            futs = {ex.submit(one, q): q for q in todo}
            for f in cf.as_completed(futs):
                r = f.result(); (OUT / "rows" / f"{r['qid']}.json").write_text(json.dumps(r)); done[r["qid"]] = r
                if a.time_budget and time.time() - t0 > a.time_budget:
                    print(f"[pause] {len(done)}/{len(data)}", flush=True)
                    ex.shutdown(cancel_futures=True); return 3
    rows = list(done.values()); n = len(rows)
    rep = {"n": n, "cost_usd": round(sum(r["cost"] for r in rows), 4),
           "accuracy": {arm: round(sum(r[arm] for r in rows) / n, 4) for arm in arms},
           "accuracy_non_abstention": {arm: round(sum(r[arm] for r in rows if not r["abs"]) / max(1, sum(not r["abs"] for r in rows)), 4) for arm in arms},
           "no_mentions": sum(r["n_mentions"] == 0 for r in rows)}
    for name in ("liminal", "decide1"):
        tr = [r for r in rows if r["trust"].get(name)]
        rep[f"{name}_trust_lane"] = {"coverage": round(len(tr) / n, 3), "errors": sum(not r[name] for r in tr),
                                     "error_rate": round(sum(not r[name] for r in tr) / max(len(tr), 1), 4)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
