"""Market-size triangulation: does liminal/decide pick the right inputs when report-level market totals cross-check them?

    python scripts/triangulation_check.py offline          (LIMINAL vs vote vs exact Bayes on 400 worlds)
    python scripts/triangulation_check.py run              (DeepSeek alone on the first 100; cached)
    python scripts/triangulation_check.py score

World: customers n (2-40m), share with the problem p (0.1-0.8), annual spend s (NGN 50k-2m). Each input has 1-3 sourced
reports (tiers 90/72/59/43/29% right; a wrong report gives one of the input's 1-2 decoy values, so wrong reports can
agree). 1-3 market-size reports give n*p*s: right ones within +-10%, wrong ones off by 30-200%. The true value of every
input is among its reports. Correct = all three inputs right (so the computed market size is right).
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, itertools, json, math, random, re, sys, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "triangulation"
RATES = [0.90, 0.72, 0.59, 0.43, 0.29]
TYPES = ["official", "research", "news", "blog", "forum"]   # map to the API's tiers 90/72/59/43/29
NAMES = {"n": ("customers", "small shops in Lagos"), "p": ("share_with_problem", "share of them with the problem"),
         "s": ("annual_spend_ngn", "spend per shop per year, NGN")}


def make_world(rng):
    true = {"n": round(rng.uniform(2, 40), 1) * 1e6, "p": round(rng.uniform(0.1, 0.8), 2), "s": round(rng.uniform(50, 2000)) * 1000}
    claims = []
    for q, v in true.items():
        decoys = set()
        while len(decoys) < rng.randint(1, 2):
            f = rng.choice([rng.uniform(0.4, 0.75), rng.uniform(1.35, 2.5)])
            d = round(v * f, 2) if q == "p" else round(v * f, -3)
            if q == "p":
                d = min(d, 0.95)
            if abs(d - v) / v > 0.2:
                decoys.add(d)
        decoys = sorted(decoys)
        for _ in range(50):
            rq = []
            for _ in range(rng.randint(1, 3)):
                t = rng.randrange(5)
                rq.append({"quantity": NAMES[q][0], "value": v if rng.random() < RATES[t] else rng.choice(decoys), "tier": t})
            if any(c["value"] == v for c in rq):
                break
        claims += rq
    tam = true["n"] * true["p"] * true["s"]
    checks = []
    for _ in range(rng.randint(1, 3)):
        t = rng.randrange(5)
        if rng.random() < RATES[t]:
            val = tam * rng.uniform(0.9, 1.1)
        else:
            val = tam * rng.choice([rng.uniform(0.33, 0.7), rng.uniform(1.3, 3.0)])
        checks.append({"value": round(val, -6), "tier": t})
    return {"true": true, "claims": claims, "checks": checks, "tam": tam}


def request(w, with_checks=True):
    return {"quantities": [{"id": NAMES[q][0], "label": NAMES[q][1], "tolerance": 0.005} for q in "nps"],
            "claims": [{"quantity": c["quantity"], "value": c["value"], "source_type": TYPES[c["tier"]]} for c in w["claims"]],
            "checks": ([{"kind": "product", "quantities": [NAMES[q][0] for q in "nps"], "value": c["value"],
                         "source_type": TYPES[c["tier"]], "tolerance": 0.12} for c in w["checks"]] if with_checks else [])}


def exact_bayes(w):
    """MAP over input combinations: reports as in the generator (2 decoys assumed), checks right w.p. tier rate."""
    cands = {q: sorted({c["value"] for c in w["claims"] if c["quantity"] == NAMES[q][0]}) for q in "nps"}
    best, bl = None, -1e18
    for combo in itertools.product(*[cands[q] for q in "nps"]):
        val = dict(zip("nps", combo)); ll = 0.0
        for c in w["claims"]:
            q = next(k for k in "nps" if NAMES[k][0] == c["quantity"]); r = RATES[c["tier"]]
            ll += math.log(r) if c["value"] == val[q] else math.log((1 - r) / 2)
        prod = val["n"] * val["p"] * val["s"]
        for ch in w["checks"]:
            r = RATES[ch["tier"]]
            ll += math.log(r) if abs(prod - ch["value"]) <= 0.12 * max(prod, ch["value"]) else math.log((1 - r) / 4)
        if ll > bl:
            best, bl = val, ll
    return best


def generate(n, seed="tri"):
    rng = random.Random(seed)
    return [make_world(rng) for _ in range(n)]


def correct(val, w):
    return all(abs(val[q] - w["true"][q]) <= 1e-9 * max(1, w["true"][q]) for q in "nps")


def cmd_offline(a):
    from liminal_api.decide import DecideRequest, Engine
    import torch; torch.set_num_threads(4)
    eng = Engine(ROOT / "models/api/decide_liminal.pt")
    W = generate(400); res = {"liminal": [], "liminal_no_checks": [], "vote": [], "bayes": [], "trust": []}
    for w in W:
        for key, wc in (("liminal", True), ("liminal_no_checks", False)):
            d = {x["quantity"]: x for x in eng.decide(DecideRequest(**request(w, wc)))["decisions"]}
            val = {q: d[NAMES[q][0]]["value"] for q in "nps"}
            res[key].append(correct(val, w))
            if key == "liminal":
                res["trust"].append((all(d[NAMES[q][0]]["trust"] == "trust" for q in "nps"), correct(val, w)))
                vote = {q: d[NAMES[q][0]]["weighted_vote_value"] for q in "nps"}
                res["vote"].append(correct(vote, w))
        res["bayes"].append(correct(exact_bayes(w), w))
    OUT.mkdir(parents=True, exist_ok=True)
    tr = [ok for t, ok in res["trust"] if t]; ch = [ok for t, ok in res["trust"] if not t]
    out = {k: round(sum(v) / len(v), 3) for k, v in res.items() if k != "trust"}
    out["trust_share"] = round(len(tr) / len(res["trust"]), 3); out["acc_when_trust"] = round(sum(tr) / max(1, len(tr)), 3)
    out["acc_when_check"] = round(sum(ch) / max(1, len(ch)), 3); out["n"] = len(W)
    out["first100"] = {k: round(sum(v[:100]) / 100, 3) for k, v in res.items() if k != "trust"}
    (OUT / "offline.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def fmt(v, q):
    return f"{v:.2f}" if q == "p" else f"{v:,.0f}"


def msgs(w):
    lines = []
    for c in w["claims"]:
        q = next(k for k in "nps" if NAMES[k][0] == c["quantity"])
        lines.append(f"- {NAMES[q][1]}: {fmt(c['value'], q)} (from a {TYPES[c['tier']]} source)")
    for ch in w["checks"]:
        lines.append(f"- total market (shops x share x spend), NGN per year: {ch['value']:,.0f} (from a {TYPES[ch['tier']]} source; "
                     "market-size reports are approximate, within about 10% when right)")
    random.Random(str(w["tam"])).shuffle(lines)
    rel = "official 90%, research 72%, news 59%, blog 43%, forum 29%"
    return [{"role": "user", "content": (
        "We are sizing a market: total market = number of small shops in Lagos x share of them with the problem x spend per shop "
        "per year.\nWhat the sources say (some are wrong; wrong figures for an input tend to repeat the same few wrong values):\n"
        + "\n".join(lines) + f"\n\nHow often each kind of source is right: {rel}.\n"
        "Work out the most likely true value of each of the three inputs, using everything together, including the market-size "
        "reports as cross-checks. End with three final lines exactly:\nSHOPS: <number>\nSHARE: <decimal>\nSPEND: <number>")}]


def cmd_run(a):
    import llm_compare as LC
    OUT.mkdir(parents=True, exist_ok=True)
    key = LC.api_key(); cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp)} if cp.exists() else set()
    W = generate(400)[:100]; lock = threading.Lock()
    todo = [(f"deepseek|{i}", w) for i, w in enumerate(W) if f"deepseek|{i}" not in done]

    def work(j):
        jid, w = j
        try:
            res = LC.call(key, "deepseek/deepseek-v4.1-flash", msgs(w), 0.0, reasoning=True, max_tokens=24000)
        except Exception as e:  # noqa: BLE001
            return f"err {e}"
        with lock, open(cp, "a") as f:
            f.write(json.dumps({"job": jid, **res}) + "\n")
        return "ok"
    with cf.ThreadPoolExecutor(25) as ex:
        print({s: list(ex.map(work, todo)).count(s) for s in ("ok",)})


def cmd_score(a):
    res = {json.loads(l)["job"]: json.loads(l) for l in open(OUT / "responses.jsonl")}
    W = generate(400)[:100]; ok = []; cost = []; fin = []
    for i, w in enumerate(W):
        r = res.get(f"deepseek|{i}")
        if not r:
            continue
        t = r["text"]; val = {}
        for q, lab in (("n", "SHOPS"), ("p", "SHARE"), ("s", "SPEND")):
            m = re.findall(lab + r":\s*\**\s*([\d,]*\.?\d+)", t)
            val[q] = float(m[-1].replace(",", "")) if m else None
        fin.append(all(v is not None for v in val.values()))
        ok.append(fin[-1] and all(abs(val[q] - w["true"][q]) <= (0.005 if q == "p" else 0.001) * w["true"][q] for q in "nps"))
        cost.append(r["cost"])
    off = json.loads((OUT / "offline.json").read_text())
    out = {"deepseek_alone": round(sum(ok) / len(ok), 3), "n": len(ok), "answered": sum(fin), "usd_per_1k": round(sum(cost) / len(cost) * 1000, 2),
           "same_100_offline": off["first100"]}
    (OUT / "deepseek.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["offline", "run", "score"]); a = p.parse_args()
    {"offline": cmd_offline, "run": cmd_run, "score": cmd_score}[a.cmd](a)
