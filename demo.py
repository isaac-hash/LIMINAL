"""Live LIMINAL demo: liminal/decide and /v1/memory against a running API.

    python -m uvicorn liminal_api.app:app --port 8088     # terminal 1
    python demo.py                                        # terminal 2   (--fast: no pauses)

LIMINAL_URL (default http://127.0.0.1:8088) and LIMINAL_API_KEY (any value in open local mode) can be set."""
import json, os, sys, time, uuid
import httpx

URL = os.environ.get("LIMINAL_URL", "http://127.0.0.1:8088").rstrip("/")
H = {"Authorization": f"Bearer {os.environ.get('LIMINAL_API_KEY', 'demo-key')}"}
FAST = "--fast" in sys.argv
os.system("")                                            # turns on colours in the Windows terminal
B, D, G, Y, R, C, X = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m"


def pause(msg="press Enter"):
    if not FAST:
        input(f"{D}  [{msg}]{X}")


def title(t):
    print(f"\n{B}{C}{'─' * 78}\n  {t}\n{'─' * 78}{X}")


def label(v):
    return {"trust": f"{G}{B}TRUST{X}", "check": f"{Y}{B}CHECK{X}", "unknown": f"{D}{B}UNKNOWN{X}"}.get(v, v)


def decide(req, model="liminal/decide"):
    t = time.perf_counter()
    r = httpx.post(f"{URL}/v1/chat/completions", headers=H, timeout=30,
                   json={"model": model, "messages": [{"role": "user", "content": json.dumps(req)}]})
    ms = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    return r.json()["liminal"], ms


def show_claims(req):
    for c in req["claims"]:
        sc = f"  scope {c['scope']}" if c.get("scope") else ""
        print(f"    {c['quantity']:<14} {c['value']:>14,.0f}   {c['source']:<40} ({c['source_type']}){D}{sc}{X}")


def show_decision(res, ms):
    for d in res["decisions"]:
        v = "no value" if d["value"] is None else f"{d['value']:,.0f}"
        print(f"\n  {B}{d['quantity']}{X} = {B}{v}{X}   {label(d['trust'])}   confidence {d['confidence']:.2f}")
        for c in d["candidates"][:3]:
            srcs = ", ".join(s["source"] for s in c["supported_by"])
            print(f"    {c['probability']:>5.0%}  {c['value']:>14,.0f}   {D}{srcs}{X}")
        for e in d.get("excluded", []):
            print(f"    {R}set aside{X} {e['value']:,.0f} ({e['source']}): {e['reason']}")
        for why in d.get("reasons", []):
            print(f"    {Y}why check:{X} {why}")
    print(f"  {D}{ms:.0f} ms round trip, CPU, no LLM call{X}")


def part1():
    title("1. liminal/decide - which figure do you believe?")
    print("  An agent researching a market found four figures for the same thing. They disagree.\n")
    req = {"quantities": [{"id": "ng_msmes", "label": "Number of MSMEs in Nigeria", "scope": {"place": "Nigeria"}}],
           "claims": [
               {"quantity": "ng_msmes", "value": 39654385, "source": "SMEDAN/NBS MSME survey", "source_type": "official", "scope": {"place": "Nigeria"}},
               {"quantity": "ng_msmes", "value": 39700000, "source": "Guardian.ng, citing the survey", "source_type": "news", "scope": {"place": "Nigeria"}},
               {"quantity": "ng_msmes", "value": 73000000, "source": "a startup blog post", "source_type": "blog", "scope": {"place": "Nigeria"}},
               {"quantity": "ng_msmes", "value": 3200000, "source": "Lagos State business report", "source_type": "government", "scope": {"place": "Lagos"}}]}
    show_claims(req); pause("send to liminal/decide")
    res, ms = decide(req); show_decision(res, ms)
    print(f"\n  {D}The official survey wins over a blog that disagrees with it; the Lagos figure counts a different place.{X}")
    pause()

    title("1b. Same question, only weak sources")
    print("  Now nothing reliable: two blogs and a forum post that do not agree.\n")
    req = {"claims": [
        {"quantity": "ng_msmes", "value": 41000000, "source": "a consultancy blog", "source_type": "blog"},
        {"quantity": "ng_msmes", "value": 52000000, "source": "a Nairaland thread", "source_type": "forum"},
        {"quantity": "ng_msmes", "value": 39000000, "source": "a company pitch deck", "source_type": "company"}]}
    show_claims(req); pause("send to liminal/decide")
    res, ms = decide(req); show_decision(res, ms)
    print(f"\n  {D}It still answers, but says CHECK: an agent should look for one more source before acting.{X}")
    pause()


def mem_record(ns, *rows):
    r = httpx.post(f"{URL}/v1/memory/record", headers=H, timeout=10,
                   json={"records": [dict(namespace=ns, **x) for x in rows]})
    r.raise_for_status()


def mem_current(ns, *keys):
    t = time.perf_counter()
    r = httpx.post(f"{URL}/v1/memory/current", headers=H, timeout=10, json={"namespace": ns, "keys": list(keys)})
    r.raise_for_status()
    return r.json()["facts"], (time.perf_counter() - t) * 1000


def show_facts(facts, ms):
    for f in facts:
        print(f"  {B}{f['key']}{X} = {B}{f['value'] if f['value'] is not None else '—'}{X}   {label(f['decision'])}   {D}{f['why']}{X}")
    print(f"  {D}{ms:.0f} ms, no LLM call{X}")


def step(ns, rec):
    who = {"tool": f"{C}tool  {X}", "agent": f"{Y}agent {X}", "user": f"{G}user  {X}", "plan": f"{D}plan  {X}",
           "correction": f"{G}user  {X}"}[rec["source"]]
    print(f"  step {rec.get('step', ''):>2}  {who} {rec['key']} = {rec['value']:<10} {D}\"{rec.get('quote', '')}\"{X}")
    mem_record(ns, rec)


def part2():
    ns = "demo-" + uuid.uuid4().hex[:8]
    title("2. /v1/memory - an agent that cannot fool itself")
    print("  A coding agent records what happens as it works. Tool results come from code hooks; the agent's own\n"
          "  words are recorded as its belief.\n")
    step(ns, {"key": "tests", "value": "passing", "source": "tool", "step": 3, "quote": "pytest: 42 passed"})
    step(ns, {"key": "tests", "value": "failing", "source": "tool", "step": 5, "quote": "pytest: 2 failed, exit code 1"})
    step(ns, {"key": "tests", "value": "passing", "source": "agent", "step": 6, "quote": "Good, the tests pass now. Moving on."})
    pause("ask memory: are the tests passing?")
    facts, ms = mem_current(ns, "tests"); show_facts(facts, ms)
    print(f"\n  {D}Standard memory (newest note wins) would say 'passing' and the agent would ship broken code.\n"
          f"  On 36 real SWE-bench runs: newest note wins 8% right after a false claim, LIMINAL 100%.{X}")
    pause("the agent actually runs the tests")
    step(ns, {"key": "tests", "value": "passing", "source": "tool", "step": 9, "quote": "pytest: 44 passed, exit code 0"})
    facts, ms = mem_current(ns, "tests"); show_facts(facts, ms)
    pause()

    title("2b. Facts that change, and plans that are not facts")
    step(ns, {"key": "package_manager", "value": "npm", "source": "user", "step": 1, "quote": "we use npm"})
    step(ns, {"key": "package_manager", "value": "bun", "source": "user", "step": 20, "quote": "we switched to bun last week"})
    step(ns, {"key": "deploy_target", "value": "staging", "source": "plan", "step": 21, "quote": "I'll deploy to staging next"})
    pause("ask memory")
    facts, ms = mem_current(ns, "package_manager", "deploy_target"); show_facts(facts, ms)
    print(f"\n  {D}The change is followed; a plan is never treated as done.{X}")
    httpx.delete(f"{URL}/v1/memory", params={"namespace": ns}, headers=H, timeout=10)


if __name__ == "__main__":
    try:
        h = httpx.get(f"{URL}/health", timeout=5).json()
    except Exception as e:
        sys.exit(f"Cannot reach the API at {URL} ({type(e).__name__}). Start it first:\n"
                 "  python -m uvicorn liminal_api.app:app --port 8088")
    print(f"{B}LIMINAL{X} at {URL} - models: {', '.join(h['models'])}")
    # warm up both engines so the first live call on stage is not the slow one
    decide({"claims": [{"quantity": "w", "value": 1, "source_type": "official"}]})
    mem_current("warmup", "w")
    part1(); part2()
    title("Done. Same calls work from any OpenAI-compatible client; GET /skill.md teaches an AI agent to use them.")
