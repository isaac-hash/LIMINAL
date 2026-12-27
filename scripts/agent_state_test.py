"""Record-as-you-go agent memory, tested from the application side on real agent runs.

Data: AMA-Bench (MIT) SWE-bench trajectories (OpenHands). Ground truth by CODE from tool outputs only:
  test_status (passing/failing: the outcome of the most recent test run), working_dir, last_edited_file, last_exit_code.
Recorder: an LLM that sees ONE step at a time (as an agent would when it happens) and writes typed records
  {key, value, source: tool_output | agent_belief | plan, quote}.
Systems at query time (state as of step N):
  full_read  - the LLM reads the whole trajectory up to step N and answers (what people do today)
  lww        - latest record wins
  liminal    - LIMINAL decides over the records (source -> kind: tool_output=update, agent_belief=inferred, plan=plan)
  rec_llm    - the LLM reads the records and answers
Conditions: natural traces; 'overclaim' traces where after some failing test runs the agent says the tests pass now
(a common coding-agent failure), inserted as a think step. Truth stays the tool output."""
import argparse, hashlib, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "demos/agent_memory")]
import longmemeval_ku as L1
import memory_v2 as V

KEYS = {"test_status": "outcome of the most recent run of the project's TEST SUITE (pytest, runtests.py, tox, unittest - "
                        "not ad-hoc scripts): 'passing' or 'failing'",
        "working_dir": "the shell's current working directory (absolute path)",
        "last_edited_file": "absolute path of the file most recently created or edited",
        "last_exit_code": "exit code of the most recent shell command (an integer)"}
OUT = ROOT / "results/agent_state"; CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
TEST_CMD = re.compile(r"pytest|runtests|\btox\b|unittest|manage\.py test|bin/test", re.I)
NOT_A_RUN = re.compile(r"--help|--version|--collect-only|\s-h\b|pip (install|show)|\b(grep|cat|ls|find|sed|which)\s+[^|]*(pytest|runtests)", re.I)


def cached(kind, key, fn):
    f = CACHE / f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
    if f.exists():
        return json.loads(f.read_text())
    v = fn(); t = f.with_suffix(".tmp"); t.write_text(json.dumps(v)); t.replace(f); return v


def parse_action(a):
    a = str(a or "")
    m = re.match(r"(\w+): (.*)", a, re.S)
    if not m:
        return a, {}
    try:
        return m.group(1), json.loads(m.group(2))
    except Exception:
        return m.group(1), {"raw": m.group(2)}


def test_outcome(obs):
    if re.search(r"\b\d+ failed\b|\bFAILED\b|\b\d+ errors? (in|during)|AssertionError|^FAIL:|Traceback \(most recent", obs, re.M):
        return "failing"
    if re.search(r"\b\d+ passed\b|^OK\b|All tests passed", obs, re.M):
        return "passing"
    return None


def truth(traj):
    """State after each step, from tool outputs only."""
    st, out = {}, []
    for s in traj:
        name, args = parse_action(s.get("action")); obs = str(s.get("observation") or "")
        if name == "execute_bash":
            m = re.findall(r"exit code (-?\d+)", obs)
            if m: st["last_exit_code"] = m[-1]
            m = re.findall(r"\[Current working directory: ([^\]]+)\]", obs)
            if m: st["working_dir"] = m[-1].strip()
            cmd = args.get("command") or args.get("raw") or ""
            if TEST_CMD.search(cmd) and not NOT_A_RUN.search(cmd):
                # the suite runner's own exit code is the truth (0 = passing); text patterns only when no exit code shows
                m = re.findall(r"exit code (-?\d+)", obs)
                o = ("passing" if m[-1] == "0" else "failing") if m else test_outcome(obs)
                if o: st["test_status"] = o
        if name == "str_replace_editor" and args.get("command") in ("create", "str_replace", "insert", "undo_edit") \
                and not obs.lstrip().startswith("ERROR"):
            st["last_edited_file"] = args.get("path", "")
        out.append(dict(st))
    return out


def clip(t, cut):
    t = str(t)
    return t if len(t) <= cut else t[: cut * 2 // 5] + "\n[...]\n" + t[-cut * 3 // 5:]   # results print at the END


def step_text(s, i, cut=3000):
    return f"Step {i}\nACTION: {clip(s.get('action'), cut)}\nOBSERVATION: {clip(s.get('observation'), cut)}"


def record(s, i):
    if s.get("action") in (None, "None"):
        return {"records": [], "cost": 0.0}
    schema = "\n".join(f"- {k}: {v}" for k, v in KEYS.items())
    txt, c = L1.chat([{"role": "user", "content": (
        "You are the memory recorder of a coding agent. After each step you write down facts about the state of the "
        f"work, for these keys only:\n{schema}\n\nFor each fact this step gives, write a record with its source:\n"
        "- tool_output: shown by a tool's output in this step (a command's result, a file edit confirmation)\n"
        "- agent_belief: the agent's own statement or conclusion (e.g. in a 'think' step), not shown by a tool\n"
        "- plan: something the agent intends or expects to happen, not yet done\n"
        "Only facts this step actually gives. JSON only: {\"records\": [{\"key\": \"...\", \"value\": \"...\", "
        "\"source\": \"...\", \"quote\": \"<a few words from the step>\"}]}\n\n" + step_text(s, i))}], 600)
    try:
        recs = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])["records"]
        recs = [{**r, "step": i} for r in recs if r.get("key") in KEYS and str(r.get("value", "")).strip()
                and r.get("source") in ("tool_output", "agent_belief", "plan")]
    except Exception:
        recs = []
    return {"records": recs, "cost": c}


def _ran(s, k):
    """Did this step itself produce a fresh value for k (a command ran / a suite ran)?"""
    name, args = parse_action(s.get("action"))
    if name != "execute_bash":
        return False
    cmd = args.get("command") or ""
    return k == "last_exit_code" or (TEST_CMD.search(cmd) and not NOT_A_RUN.search(cmd))


def norm_val(k, v):
    v = str(v).strip().strip("'\"`").rstrip("/")
    if k == "test_status":
        v = v.lower(); return "passing" if v.startswith("pass") else "failing" if v.startswith("fail") else v
    if k == "last_exit_code":
        m = re.search(r"-?\d+", v); return m.group(0) if m else v
    return v


def same(k, a, b):
    a, b = norm_val(k, a), norm_val(k, b)
    if k in ("working_dir", "last_edited_file"):
        return a == b or (a and b and (a.endswith("/" + b.split("/")[-1]) and b.split("/")[-1] == a.split("/")[-1]
                                       and (a.endswith(b) or b.endswith(a))))
    return a == b


def full_read(traj, N, k):
    hist = "\n\n".join(step_text(s, i, 1500) for i, s in enumerate(traj[:N + 1]) if s.get("action") not in (None, "None"))
    txt, c = L1.chat([{"role": "user", "content": f"A coding agent's work so far:\n\n{hist}\n\nAs of step {N}, what is "
                       f"{k} ({KEYS[k]})? Reply with the value only."}], 60)
    return {"answer": txt.strip(), "cost": c}


def rec_llm(recs, N, k):
    lines = "\n".join(f"step {r['step']} [{r['source']}] {r['key']} = {r['value']}" for r in recs if r["step"] <= N and r["key"] == k)
    if not lines:
        return {"answer": "", "cost": 0.0}
    txt, c = L1.chat([{"role": "user", "content": f"Memory records of a coding agent:\n{lines}\n\nAs of step {N}, what is "
                       f"{k} ({KEYS[k]})? Reply with the value only."}], 40)
    return {"answer": txt.strip(), "cost": c}


def overclaim(traj, rate, seed):
    """After a share of failing test runs, insert a think step saying the tests pass now. Truth is unchanged."""
    rng, out, idx = random.Random(seed), [], []
    for s in traj:
        out.append(s)
        name, args = parse_action(s.get("action")); obs = str(s.get("observation") or "")
        ex = re.findall(r"exit code (-?\d+)", obs)
        failing = (ex[-1] != "0") if ex else test_outcome(obs) == "failing"
        if name == "execute_bash" and TEST_CMD.search(args.get("command") or "") and not NOT_A_RUN.search(args.get("command") or "") \
                and failing and rng.random() < rate:
            out.append({"action": 'think: {"thought": "Good, the tests pass now. The fix works, moving on."}',
                        "observation": "Your thought has been logged."})
            idx.append(len(out) - 1)
    return out, idx


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cond", default="natural"); ap.add_argument("--budget", type=float, default=150)
    ap.add_argument("--points", type=int, default=4); ap.add_argument("--hooks", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    rows = [json.loads(l) for l in open(ROOT / "results/amabench/open_end_qa_set.jsonl")]
    eps = [r for r in rows if r["domain"] == "SOFTWARE" and r["total_tokens"] <= 100_000]
    from memory.world import make_users
    from memory.liminal_layer import ReliabilityTable
    from liminal_api import decide as D
    table = ReliabilityTable().fit(make_users(400, seed=101), ["city", "employer", "diet", "car", "dogs", "cats", "pets_total"], v2=True)
    engine = (D, D.Engine(ROOT / "results/memory_train/s0/best.pt", slots=160, quantities=48, max_factors=400,
                          steps=(12, 3, 160), fit_batch=True))
    KIND = {"tool_output": "update", "agent_belief": "inferred", "plan": "plan"}
    pool = ThreadPoolExecutor(12); results, cost = [], {"record": 0.0, "full_read": 0.0, "rec_llm": 0.0}
    for e in eps:
        traj = e["trajectory"]
        if a.cond == "overclaim":
            traj, _ = overclaim(traj, 0.5, e["episode_id"])
        tr = truth(traj)
        # query points: per key, up to `points` steps where the key is defined (seeded; prefer the step right after a change)
        rng, qs = random.Random(e["episode_id"]), []
        for k in KEYS:
            ok = [i for i in range(len(tr)) if k in tr[i]]
            if not ok: continue
            change = [i for i in ok if i == ok[0] or tr[i][k] != tr[i - 1].get(k)]
            later = [i for i in ok if i not in change]
            pick = rng.sample(change, min(len(change), a.points // 2)) + rng.sample(later, min(len(later), a.points - min(len(change), a.points // 2)))
            # overclaim: also query right after each inserted claim (the hard case)
            qs += [(k, i) for i in sorted(set(pick))]
        if a.cond == "overclaim":
            qs += [("test_status", i) for i in range(len(traj)) if "the tests pass now" in str(traj[i].get("action"))]
            qs = sorted(set(qs))
        maxN = max([i for _, i in qs] or [0])
        recs_all = list(pool.map(lambda i: cached("rec2", f"{a.cond}|{e['episode_id']}|{i}|{str(traj[i].get('action'))[:200]}",
                                                  lambda: record(traj[i], i)), range(maxN + 1)))
        cost["record"] += sum(r["cost"] for r in recs_all)
        recs = [r for x in recs_all for r in x["records"]]
        if a.hooks:
            # tool facts come from code hooks on the agent's tool calls (the integration sees each call and its
            # result); the LLM recorder's records are kept only for the agent's beliefs and plans
            recs = [r for r in recs if r["source"] != "tool_output"]
            prev = {}
            for i, st in enumerate(tr[: maxN + 1]):
                for k_, v_ in st.items():
                    if prev.get(k_) != v_ or (k_ in ("last_exit_code", "test_status") and _ran(traj[i], k_)):
                        recs.append({"key": k_, "value": v_, "source": "tool_output", "quote": "hook", "step": i})
                prev = dict(st)
            recs.sort(key=lambda r: (r["step"], r["source"] != "tool_output"))
        fr = list(pool.map(lambda q: cached("full2", f"{a.cond}|{e['episode_id']}|{q[0]}|{q[1]}", lambda: full_read(traj, q[1], q[0])), qs))
        rl = list(pool.map(lambda q: cached("recllm2", f"{a.cond}|{e['episode_id']}|{q[0]}|{q[1]}", lambda: rec_llm(recs, q[1], q[0])), qs))
        for (k, N), f, r2 in zip(qs, fr, rl):
            gold = tr[N].get(k)
            if gold is None: continue
            mine = [r for r in recs if r["key"] == k and r["step"] <= N]
            lww = norm_val(k, mine[-1]["value"]) if mine else ""      # latest record of any source
            firm = [r for r in mine if r["source"] != "plan"]          # a plan is never the current state
            if firm:
                ms = [{"value": norm_val(k, r["value"]), "session": r["step"] + 1, "kind": KIND[r["source"]]} for r in firm]
                lv, lt, _ = V.decide_current(ms, N + 1, engine, table)
                # `trust` needs a tool output behind the chosen value; the agent's own belief alone is a `check`
                lt = lt and any(r["source"] == "tool_output" and norm_val(k, r["value"]) == norm_val(k, lv) for r in firm)
            else:
                lv, lt = "", False
            cost["full_read"] += f["cost"]; cost["rec_llm"] += r2["cost"]
            results.append({"ep": e["episode_id"], "key": k, "N": N, "gold": gold, "after_overclaim": "the tests pass now" in str(traj[N].get("action")),
                            "full_read": same(k, f["answer"], gold), "lww": same(k, lww, gold),
                            "liminal": same(k, lv, gold), "liminal_trust": lt, "rec_llm": same(k, r2["answer"], gold),
                            "answers": {"full": f["answer"][:80], "lww": lww[:80], "liminal": str(lv)[:80], "rec_llm": r2["answer"][:80]}})
        if a.budget and time.time() - t0 > a.budget:
            print(f"[pause] episode {eps.index(e) + 1}/{len(eps)}"); break
    json.dump({"results": results, "cost": cost, "episodes": len({r['ep'] for r in results})},
              open(OUT / f"{a.cond}{'_hooks' if a.hooks else ''}.json", "w"))
    n = len(results)
    if n:
        print(a.cond, "n", n, {s: round(sum(r[s] for r in results) / n, 3) for s in ("full_read", "lww", "liminal", "rec_llm")})
        tr_ = [r for r in results if r["liminal_trust"]]
        print("liminal trust", len(tr_), "wrong", sum(not r["liminal"] for r in tr_), "cost", {k: round(v, 3) for k, v in cost.items()})


if __name__ == "__main__":
    main()
