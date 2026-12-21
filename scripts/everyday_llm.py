"""Everyday text: LLM alone vs LLM extracts typed facts + question -> LIMINAL answers.

    python scripts/everyday_llm.py build | run --max-sec 140 | score
Sets: 150 questions with 1-4 hop chains + 150 with 5-8 hops (kinship / town / older in rotation),
rendered as casual English by src/data/everyday_text.py. Results in results/everyday_llm/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pickle
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import everyday_exp as X  # noqa: E402
from llm_compare import MODELS, Spend, api_key, call  # noqa: E402
from src.data.everyday_text import render  # noqa: E402
from src.data.everyday_world import CLASSES, GENDERS, KIN, KINDS, RELS, generate  # noqa: E402

OUT = ROOT / "results" / "everyday_llm"
CKPTS = ["results/everyday/liminal_s0_rtbal", "results/everyday/liminal_s1_rtbal"]
GINE = ["results/everyday/gine_s0_rtbal", "results/everyday/gine_s1_rtbal"]

REL_DOC2 = """parent_of: subject is the mother/father of object
child_of: subject is the son/daughter of object
spouse_of: subject is married to object
sibling_of: subject and object are siblings (brother/sister)
located_in: subject is in / at / part of object (people or things in rooms, buildings or containers; rooms in buildings; buildings in towns)
carries: subject (a person) has / is carrying object (a thing)
belongs_to: subject (a thing) belongs to / is owned by object (a person)
likes: subject likes / gets on with object
older_than: subject is older than object
younger_than: subject is younger than object (or 'not as old as')"""

REL_DOC = """parent_of: subject is a parent (mother/father) of object
spouse_of: subject is married to object
sibling_of: subject and object are siblings
in: subject (a person or thing) is located in object (a room, building or container)
part_of: subject (a room or building) is part of / located in object (a building or town)
carried_by: subject (a thing) is carried by / with object (a person)
owns: subject (a person) owns object (a thing)
likes: subject likes / gets on with object
older_than: subject is older than object
younger_than: subject is younger than object"""


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for name, hr in (("short", (1, 4)), ("long", (5, 8))):
        for i, r in enumerate(generate(150, f"llm_{name}", hr)):
            t = render(r, f"{name}{i}")
            items.append({"id": f"{name}-{i}", "set": name, "rec": r, **t})
    (OUT / "items.pkl").write_bytes(pickle.dumps(items))
    print(len(items), items[0]["question"])


def truth(it):
    r = it["rec"]
    t, v = r["answer"]
    return it["names"][v] if t == "entity" else CLASSES[v]


def alone_msgs(it, cot):
    r = it["rec"]
    if r["qtype"] == "kinship":
        fmt = "one word from: " + ", ".join(KIN)
    elif r["qtype"] == "town":
        fmt = "the town name"
    else:
        fmt = "yes or no"
    pre = "Think it through step by step, then end" if cot else "End"
    return [{"role": "user", "content": f"{it['story']}\n\nQuestion: {it['question']}\n"
             f"Assume family facts follow the usual rules (a parent's spouse is also a parent; siblings share parents). "
             f"{pre} your reply with a final line exactly: ANSWER: <{fmt}>"}]


def extract_msgs(it):
    return [{"role": "user", "content": (
        "Convert the story and question into structured facts. Do not answer the question.\n"
        f"Allowed relations (subject, relation, object):\n{REL_DOC}\n"
        "Entity kinds: person, object, container (bags, boxes, cases), room, building, town. "
        "Gender: male, female or none (none for non-people; infer people's gender from names or words like son/mother).\n"
        "Question types: kinship ('How is B related to A?' -> subject A, object B), "
        "town ('Which town is X in?' -> subject X, object null), older ('Is A older than B?' -> subject A, object B).\n"
        "Use entity names exactly as written (keep 'the'). Include every entity and every stated fact, "
        "converting each sentence to one allowed relation (e.g. 'C is P's son' -> P parent_of C; "
        "'A is not as old as B' -> A younger_than B).\n"
        'Reply with JSON only: {"entities": [{"name": "...", "kind": "...", "gender": "..."}], '
        '"facts": [{"subject": "...", "relation": "...", "object": "..."}], '
        '"question": {"type": "...", "subject": "...", "object": null}}\n\n'
        f"Story: {it['story']}\nQuestion: {it['question']}")}]


def extract2_msgs(it):
    return [{"role": "user", "content": (
        "Convert the story and question into structured facts. Do not answer the question.\n"
        f"Relations (subject, relation, object) - pick the one whose wording matches the sentence:\n{REL_DOC2}\n"
        "Entity kinds: person, object, container (bags, boxes, cases, backpacks - things other things can be put in), "
        "room, building, town. Gender: male, female, or none for non-people (infer from names or words like son/mother).\n"
        "Question types: kinship ('How is B related to A?' -> subject A, object B), "
        "town ('Which town is X in?' -> subject X, object null), older ('Is A older than B?' -> subject A, object B).\n"
        "Use entity names exactly as written (keep 'the'). One fact per sentence. Example: 'Tom is Ann's son' -> "
        "Tom child_of Ann; 'Ann has a daughter called Liz' -> Ann parent_of Liz; 'Bob has the bag with them' -> Bob carries the bag.\n"
        'Reply with JSON only: {"entities": [{"name": "...", "kind": "...", "gender": "..."}], '
        '"facts": [{"subject": "...", "relation": "...", "object": "..."}], '
        '"question": {"type": "...", "subject": "...", "object": null}}\n\n'
        f"Story: {it['story']}\nQuestion: {it['question']}")}]


def canonicalize(d):
    """Map the natural-direction schema (extract2) onto the model's relations and fix kinds by structure."""
    if not d or not isinstance(d.get("facts"), list):
        return d
    kind = {norm(e.get("name", "")): str(e.get("kind", "object")).lower() for e in d.get("entities", []) if isinstance(e, dict)}
    out = []
    for f in d["facts"]:
        if not isinstance(f, dict):
            continue
        s, r, o = f.get("subject"), str(f.get("relation", "")).strip(), f.get("object")
        if r == "child_of":
            s, r, o = o, "parent_of", s
        elif r == "carries":
            s, r, o = o, "carried_by", s
        elif r == "belongs_to":
            s, r, o = o, "owns", s
        elif r in ("located_in", "in", "part_of"):
            ks, ko = kind.get(norm(s or "")), kind.get(norm(o or ""))
            if ko == "town" and ks != "person":
                kind[norm(s)] = "building"
            if ko == "building" and ks in ("building", "object"):
                kind[norm(s)] = "room"
            if ks in ("object",) and ko in ("object", "container"):
                kind[norm(o)] = "container"
            r = "part_of" if kind.get(norm(s or "")) in ("room", "building") else "in"
        out.append({"subject": s, "relation": r, "object": o})
    for e in d.get("entities", []):
        if isinstance(e, dict) and norm(e.get("name", "")) in kind:
            e["kind"] = kind[norm(e["name"])]
    d["facts"] = out
    return d


def jobs(items):
    out = []
    for it in items:
        out += [(f"deepseek_alone|{it['id']}", "deepseek", "alone", it),
                (f"llama8b_alone|{it['id']}", "llama8b", "alone_cot", it),
                (f"deepseek_extract|{it['id']}", "deepseek", "extract", it),
                (f"llama8b_extract|{it['id']}", "llama8b", "extract", it),
                (f"deepseek_extract2|{it['id']}", "deepseek", "extract2", it),
                (f"llama8b_extract2|{it['id']}", "llama8b", "extract2", it)]
    return out


def cmd_run(a):
    key = api_key()
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    cp = OUT / "responses.jsonl"
    done = set()
    if cp.exists():
        done = {json.loads(l)["job"] for l in open(cp, encoding="utf-8")}
    spend = Spend(OUT / "spend.json", a.budget)
    todo = [j for j in jobs(items) if j[0] not in done]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}")
    lock, t0 = threading.Lock(), time.time()

    def work(j):
        jid, mk, kind, it = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return "skip"
        try:
            if kind in ("extract", "extract2"):
                res = call(key, MODELS[mk], (extract_msgs if kind == "extract" else extract2_msgs)(it), 0.0, reasoning=False if mk == "deepseek" else None,
                           json_mode=True, max_tokens=6000)
            elif kind == "alone":
                res = call(key, MODELS[mk], alone_msgs(it, False), 0.0, reasoning=True, max_tokens=16000)
            else:
                res = call(key, MODELS[mk], alone_msgs(it, True), 0.0, max_tokens=2500)
        except Exception as e:  # noqa: BLE001
            return f"err {e}"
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
                print(s[:200])
    print(f"[run] {st} spent ${spend.total:.3f}")
    return 3 if st.get("ok", 0) < len(todo) else 0


def norm(s):
    s = (s or "").strip().lower().strip(".'\" ")
    return re.sub(r"^the\s+", "", s)


def parse_alone(text, it):
    m = re.findall(r"ANSWER:\s*\**\s*([^\n*]+)", text or "")
    return norm(m[-1]) if m else None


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


def to_record(d, seed):
    """LLM extraction -> everyday_exp record. Returns (record, entity names) or None."""
    if not d or not isinstance(d.get("entities"), list):
        return None
    names, kinds, gender, idx = [], [], [], {}
    for e in d["entities"]:
        try:
            nm = norm(e["name"])
        except Exception:  # noqa: BLE001
            continue
        if not nm or nm in idx or len(names) >= 32:
            continue
        k = str(e.get("kind", "object")).lower()
        g = str(e.get("gender", "none")).lower()
        idx[nm] = len(names)
        names.append(nm)
        kinds.append(k if k in KINDS else "object")
        gender.append(g if g in GENDERS and k == "person" else ("none" if k != "person" else "male"))

    def ent(x):
        x = norm(x) if isinstance(x, str) else None
        if x is None:
            return None
        if x not in idx and len(names) < 32:
            idx[x] = len(names); names.append(x); kinds.append("object"); gender.append("none")
        return idx.get(x)

    facts = []
    for f in d.get("facts", []) or []:
        try:
            s, r, o = ent(f["subject"]), str(f["relation"]).strip(), ent(f["object"])
        except Exception:  # noqa: BLE001
            continue
        if s is not None and o is not None and r in RELS and s != o:
            facts.append((s, r, o))
    q = d.get("question") or {}
    qt = q.get("type")
    subj = ent(q.get("subject"))
    obj = ent(q.get("object")) if q.get("object") else None
    if qt not in ("kinship", "town", "older") or subj is None or (qt != "town" and obj is None):
        return None
    rng = random.Random(seed)
    perm = list(range(32)); rng.shuffle(perm)
    rec = {"kinds": kinds, "gender": gender, "facts": facts, "qtype": qt, "subj": subj, "obj": obj,
           "answer": ("class", 0), "hops": 0, "slot": perm[:len(kinds)]}
    return rec, names


def model_answer(model, rec, names):
    b = X.collate([rec])
    with torch.no_grad():
        lg = model(b)[0]
    n = X.N
    if rec["qtype"] == "town":
        lg[n:] = -1e9
    else:
        allowed = [CLASSES.index(c) for c in (KIN if rec["qtype"] == "kinship" else ["yes", "no"])]
        m = torch.full_like(lg, -1e9); m[[n + c for c in allowed]] = 0; lg = lg + m
    p = int(lg.argmax())
    if p < n:
        inv = {rec["slot"][e]: e for e in range(len(rec["kinds"]))}
        return norm(names[inv[p]]) if p in inv else None
    return CLASSES[p - n]


def load_models(paths, proc):
    ms = []
    for pth in paths:
        r = json.loads((ROOT / pth / "result.json").read_text())
        m = X.Reasoner(proc, width=r["width"] if proc == "gine" else None)
        m.load_state_dict(torch.load(ROOT / pth / "best.pt")); m.eval()
        ms.append(m)
    return ms


def cmd_score(a):
    torch.set_num_threads(4)
    items = pickle.loads((OUT / "items.pkl").read_bytes())
    res = {}
    for l in open(OUT / "responses.jsonl", encoding="utf-8"):
        d = json.loads(l); res[d["job"]] = d
    lim, gin = load_models(CKPTS, "liminal"), load_models(GINE, "gine")
    rows = {}

    def add(arm, it, ok, cost=0.0, lat=0.0):
        rows.setdefault(arm, []).append((it["set"], it["rec"]["qtype"], ok, cost, lat))

    for it in items:
        tru = norm(truth(it))
        names_true = [norm(x) for x in it["names"]]
        for s, m in enumerate(lim):
            add(f"LIMINAL on true facts (s{s})", it, model_answer(m, it["rec"], names_true) == tru)
        for mk, lab in (("deepseek", "DeepSeek"), ("llama8b", "Llama-8B")):
            g = res.get(f"{mk}_alone|{it['id']}")
            if g:
                add(f"{lab} alone" + (" (reasoning)" if mk == "deepseek" else " (step by step)"), it,
                    parse_alone(g["text"], it) == tru, g["cost"], g["latency"])
            for ver in ("", "2"):
              g = res.get(f"{mk}_extract{ver}|{it['id']}")
              if g:
                d = parse_json(g["text"])
                conv = to_record(canonicalize(d) if ver else d, it["id"])
                tag = " [v2 schema]" if ver else ""
                for s, m in enumerate(lim):
                    ok = conv is not None and model_answer(m, *conv) == tru
                    add(f"{lab} extracts{tag} -> LIMINAL (s{s})", it, ok, g["cost"], g["latency"])
                for s, m in enumerate(gin):
                    ok = conv is not None and model_answer(m, *conv) == tru
                    add(f"{lab} extracts{tag} -> GINE (s{s})", it, ok, g["cost"], g["latency"])
    table = {}
    for arm, rs in rows.items():
        row = {}
        for st in ("short", "long"):
            sel = [r for r in rs if r[0] == st]
            row[st] = float(np.mean([r[2] for r in sel])) if sel else None
            for qt in ("kinship", "town", "older"):
                s2 = [r[2] for r in sel if r[1] == qt]
                row[f"{st}_{qt}"] = float(np.mean(s2)) if s2 else None
        row["usd_per_1k"] = 1000 * float(np.mean([r[3] for r in rs]))
        row["latency_s"] = float(np.mean([r[4] for r in rs]))
        row["n"] = len(rs)
        table[arm] = row
        print(f"{arm:42s} short {row['short']:.3f} long {row['long']:.3f} | long kin {row['long_kinship']:.2f} "
              f"town {row['long_town']:.2f} older {row['long_older']:.2f} | ${row['usd_per_1k']:.2f}/1k {row['latency_s']:.1f}s n={row['n']}")
    (OUT / "results.json").write_text(json.dumps(table, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--max-sec", type=float, default=140)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--budget", type=float, default=4.0)
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
