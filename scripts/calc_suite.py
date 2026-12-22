"""Hard regular arithmetic and physics: LLM alone vs LLM writing a program that a calculator runs.
LIMINAL is not involved (every figure is certain; nothing to decide).

    python scripts/calc_suite.py build | run --max-sec 100 | score
arith: 60 word problems, 30 with 20-25 operations and 30 with 35-40, three people, exact integer answers.
physics: 60 problems from 5 templates of 4-8 computational steps; correct within 1%.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, math, multiprocessing as mp, pickle, random, re, sys, threading, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402

OUT = ROOT / "results" / "calc_suite"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5"}
G = 9.8


def arith_problem(rng, n_ops):
    names = rng.sample(["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Ivy"], 3)
    v = {n: rng.randint(20, 80) for n in names}
    lines = [f"{names[0]} starts with {v[names[0]]} stamps, {names[1]} with {v[names[1]]} and {names[2]} with {v[names[2]]}."]
    ops = 0
    while ops < n_ops:
        p, q = rng.sample(names, 2)
        k = rng.choice(["buy", "give", "transfer", "double", "third", "half", "pct", "match", "sell"])
        if k == "buy":
            a, b = rng.randint(2, 6), rng.randint(3, 12); v[p] += a * b; lines.append(f"{p} buys {a} packs of {b} stamps.")
        elif k == "give" and v[p] >= 6:
            g = rng.randint(1, v[p] // 3); v[p] -= g; lines.append(f"{p} gives {g} stamps to a friend.")
        elif k == "transfer" and v[p] >= 8:
            t = rng.randint(1, v[p] // 4); v[p] -= t; v[q] += t; lines.append(f"{p} hands {t} stamps to {q}.")
        elif k == "double" and v[p] * 2 <= 4000:
            v[p] *= 2; lines.append(f"{p} doubles their collection.")
        elif k == "third" and v[p] % 3 == 0 and v[p] > 0:
            v[p] -= v[p] // 3; lines.append(f"{p} loses a third of their stamps.")
        elif k == "half" and v[p] % 2 == 0 and v[p] > 0:
            h = v[p] // 2; v[p] -= h; v[q] += h; lines.append(f"{p} gives half of their stamps to {q}.")
        elif k == "pct" and v[p] % 4 == 0 and v[p] > 0:
            v[p] += v[p] // 4; lines.append(f"A relative adds 25% more stamps to {p}'s collection.")
        elif k == "match" and v[q] > v[p]:
            lines.append(f"{p} buys exactly enough stamps to have as many as {q}."); v[p] = v[q]
        elif k == "sell":
            s = rng.choice([5, 6, 8, 10])
            if v[p] >= 3 * s:
                c = rng.randint(1, 2); v[p] -= c * s; lines.append(f"{p} sells {c} sheet{'s' if c > 1 else ''} of {s} stamps.")
            else:
                continue
        else:
            continue
        ops += 1
    if rng.random() < 0.5:
        return " ".join(lines), "How many stamps do the three of them have in total at the end?", float(sum(v.values())), "stamps"
    who = rng.choice(names)
    return " ".join(lines), f"How many stamps does {who} have at the end?", float(v[who]), "stamps"


def physics_problem(rng, kind):
    if kind == 0:
        m, M, h, L, mu, mu2 = rng.choice([1.0, 2.0, 3.0]), rng.choice([2.0, 4.0, 5.0]), rng.choice([2.0, 3.0, 5.0]), rng.choice([1.0, 2.0]), 0.2, rng.choice([0.25, 0.3, 0.4])
        v1 = math.sqrt(2 * G * h); v2 = math.sqrt(v1 ** 2 - 2 * mu * G * L); v3 = m * v2 / (m + M); d = v3 ** 2 / (2 * mu2 * G)
        s = (f"A {m} kg block is released from rest at the top of a frictionless ramp {h} m high. At the bottom it slides {L} m across a floor "
             f"with kinetic friction coefficient {mu}, then collides with and sticks to a {M} kg block at rest. The pair then slides on a "
             f"surface with friction coefficient {mu2} until it stops. Take g = 9.8 m/s^2.")
        return s, "How far does the pair slide after the collision, in metres?", d, "m"
    if kind == 1:
        V, r, R1, R2, R3, R4 = rng.choice([12, 18, 24]), rng.choice([0.5, 1.0]), rng.choice([2, 3, 4]), rng.choice([6, 10, 12]), rng.choice([2, 3, 5]), rng.choice([4, 6, 8])
        R34 = R3 + R4; Rp = R2 * R34 / (R2 + R34); I = V / (r + R1 + Rp); Vp = I * Rp; I4 = Vp / R34; P4 = I4 ** 2 * R4
        s = (f"A battery with EMF {V} V and internal resistance {r} ohm drives R1 = {R1} ohm in series with a parallel combination of two branches: "
             f"one branch is R2 = {R2} ohm, the other is R3 = {R3} ohm and R4 = {R4} ohm in series.")
        return s, "How much power is dissipated in R4, in watts?", P4, "W"
    if kind == 2:
        m1, T1, m2, c2, T2, P, t = rng.choice([0.5, 1.0, 2.0]), rng.choice([15, 20, 25]), rng.choice([0.3, 0.5, 0.8]), rng.choice([385, 450, 900]), rng.choice([80, 100, 150]), rng.choice([500, 800, 1000]), rng.choice([60, 90, 120])
        cw = 4186; Tf = (m1 * cw * T1 + m2 * c2 * T2) / (m1 * cw + m2 * c2); T3 = Tf + P * t / (m1 * cw + m2 * c2)
        s = (f"{m1} kg of water at {T1} degC is mixed in an insulated container with a {m2} kg metal block (specific heat {c2} J/kg K) at {T2} degC. "
             f"After they reach equilibrium, a {P} W heater runs for {t} s. Water's specific heat is 4186 J/kg K; ignore the container and heat losses.")
        return s, "What is the final temperature, in degrees Celsius?", T3, "degC"
    if kind == 3:
        a1, t1, t2, a3, d4 = rng.choice([1.5, 2.0, 2.5]), rng.choice([6, 8, 10]), rng.choice([20, 30, 45]), rng.choice([3.0, 4.0, 5.0]), rng.choice([40, 60])
        v = a1 * t1; d = 0.5 * a1 * t1 ** 2 + v * t2 + v ** 2 / (2 * a3)
        s = (f"A car starts from rest and accelerates at {a1} m/s^2 for {t1} s, then drives at constant speed for {t2} s, then brakes at "
             f"{a3} m/s^2 until it stops.")
        return s, "What total distance does it cover, in metres?", d, "m"
    v, th, H = rng.choice([15.0, 20.0, 25.0]), rng.choice([30, 40, 50]), rng.choice([20.0, 35.0, 50.0])
    vx, vy = v * math.cos(math.radians(th)), v * math.sin(math.radians(th))
    t = (vy + math.sqrt(vy ** 2 + 2 * G * H)) / G; vyf = vy - G * t; speed = math.sqrt(vx ** 2 + vyf ** 2)
    s = (f"A ball is thrown from a cliff {H} m above level ground at {v} m/s, {th} degrees above the horizontal. Ignore air resistance; g = 9.8 m/s^2.")
    return s, "How fast is it moving just before it hits the ground, in m/s?", speed, "m/s"


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random("calc_suite")
    items = []
    for i in range(60):
        n = rng.randint(20, 25) if i < 30 else rng.randint(35, 40)
        s, q, ans, unit = arith_problem(rng, n)
        items.append({"id": f"arith-{i}", "cat": "arith", "level": "20-25 steps" if i < 30 else "35-40 steps", "story": s, "question": q, "answer": ans, "unit": unit})
    for i in range(60):
        s, q, ans, unit = physics_problem(rng, i % 5)
        items.append({"id": f"physics-{i}", "cat": "physics", "level": ["collision", "circuit", "heat", "braking", "projectile"][i % 5], "story": s, "question": q, "answer": ans, "unit": unit})
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    for k in (45, 61, 62):
        print(items[k]["story"][:900], "\nQ:", items[k]["question"], "->", round(items[k]["answer"], 3), "\n")


def alone_msgs(it, cot):
    pre = "Think it through step by step, then end" if cot else "End"
    return [{"role": "user", "content": f"{it['story']}\n\nQuestion: {it['question']}\n{pre} your reply with a final line exactly: ANSWER: <a number, in {it['unit']}>"}]


def code_msgs(it):
    return [{"role": "user", "content": (
        f"{it['story']}\n\nQuestion: {it['question']}\n"
        "Do not calculate the numbers yourself. Write a short Python program (you may use the math module) that computes the answer "
        "step by step from the numbers in the problem and stores it in a variable named answer. A calculator will run it. "
        "Reply with only the code in one ```python block.")}]


def jobs(items):
    out = []
    for it in items:
        for mk in ("deepseek", "sonnet", "llama8b"):
            out.append((f"{mk}_alone|{it['id']}", mk, "alone", it))
            out.append((f"{mk}_code|{it['id']}", mk, "code", it))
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
            msgs = code_msgs(it) if kind == "code" else alone_msgs(it, mk == "llama8b")
            res = LC.call(key, MODELS[mk], msgs, 1.0 if mk == "sonnet" else 0.0, reasoning=None if mk == "llama8b" else True,
                          max_tokens=24000 if mk == "deepseek" else 16000 if mk == "sonnet" else 3000)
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


SAFE = {"abs": abs, "min": min, "max": max, "round": round, "sum": sum, "range": range, "int": int, "float": float,
        "pow": pow, "len": len, "print": lambda *x, **k: None, "list": list, "dict": dict, "tuple": tuple, "zip": zip,
        "enumerate": enumerate, "sorted": sorted, "map": map, "str": str, "isinstance": isinstance,
        "__import__": lambda name, *a, **k: __import__(name) if name in ("math", "fractions", "decimal") else (_ for _ in ()).throw(ImportError(name))}


def _run_code(code, q):
    try:
        env = {"__builtins__": SAFE, "math": math}
        exec(code.replace("import math", ""), env)
        q.put(float(env.get("answer")))
    except Exception:  # noqa: BLE001
        q.put(None)


def calculator(text):
    m = re.findall(r"```(?:python)?\s*(.*?)```", text or "", flags=re.S)
    if not m:
        return None
    q = mp.Queue(); p = mp.Process(target=_run_code, args=(m[-1], q)); p.start(); p.join(5)
    if p.is_alive():
        p.kill(); return None
    try:
        return q.get_nowait()
    except Exception:  # noqa: BLE001
        return None


def num(text):
    m = re.findall(r"ANSWER:\s*\**\s*\$?(-?[\d,]*\.?\d+)", text or "")
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def correct(v, it):
    if v is None:
        return False
    return abs(v - it["answer"]) < 0.5 if it["cat"] == "arith" else abs(v - it["answer"]) <= 0.01 * abs(it["answer"])


def cmd_score(a):
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    rows, per_item = {}, []
    for it in items:
        rec = {"id": it["id"], "cat": it["cat"], "level": it["level"], "story": it["story"], "question": it["question"], "answer": it["answer"]}
        for mk, lab in (("deepseek", "DeepSeek"), ("sonnet", "Sonnet 5.5"), ("llama8b", "Llama-8B")):
            g = res.get(f"{mk}_alone|{it['id']}")
            if g:
                v = num(g["text"]); rows.setdefault((f"{lab} alone", it["cat"]), []).append((it["level"], correct(v, it), g["cost"], g["latency"], v is None))
                rec[f"{lab} alone"] = v
            g = res.get(f"{mk}_code|{it['id']}")
            if g:
                v = calculator(g["text"]); rows.setdefault((f"{lab} + calculator", it["cat"]), []).append((it["level"], correct(v, it), g["cost"], g["latency"], v is None))
                rec[f"{lab} + calculator"] = v
        per_item.append(rec)
    table = {}
    for (arm, cat), rs in sorted(rows.items()):
        lv = sorted({r[0] for r in rs})
        row = {"acc": float(np.mean([r[1] for r in rs])), "n": len(rs), "no_answer": int(sum(r[4] for r in rs)),
               "usd_per_1k": 1000 * float(np.mean([r[2] for r in rs])), "latency_s": float(np.mean([r[3] for r in rs])),
               "by_level": {l: float(np.mean([r[1] for r in rs if r[0] == l])) for l in lv}}
        table.setdefault(arm, {})[cat] = row
        print(f"{arm:26s} {cat:8s} acc {row['acc']:.3f} (no answer {row['no_answer']}) ${row['usd_per_1k']:.2f}/1k {row['latency_s']:.0f}s  " + "  ".join(f"{k} {v:.2f}" for k, v in row["by_level"].items()))
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    (OUT / "per_item.json").write_text(json.dumps(per_item))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=100)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
