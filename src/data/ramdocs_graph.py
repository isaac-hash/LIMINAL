"""RAMDocs -> evidence graph for LIMINAL, built by an exact executor from per-document LLM extractions.

Nodes: one per document (did it answer?) and one per candidate answer (a cluster of matching extracted answers).
Edges (with strength): doc -says-> candidate; doc -near_copy- doc (text overlap, strength = Jaccard, only > 0.3);
candidate -same_entity- candidate (strength = how similar the entities their documents are about are).
LIMINAL marks each candidate true or false; the output is every candidate it marks true.
"""
from __future__ import annotations

import json, re, string
from collections import Counter

STOP = set("a an the of and in on for to by with is was film movie song album player born american".split())


def norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def match(p, g):
    p, g = norm(p), norm(g)
    return bool(p) and bool(g) and (p in g or g in p)


def toks(t):
    return set(re.findall(r"\w+", str(t).lower()))


def jac(A, B):
    return len(A & B) / max(1, len(A | B))


def parse_json(t):
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", t or "", re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except Exception:  # noqa: BLE001
            return None


def build(r, ext):
    """ext: list (per document) of {'answer','entity'} or None."""
    qt = toks(r["question"]) | STOP
    docs = []
    for k, d in enumerate(r["documents"]):
        e = ext[k] or {}
        a = str(e.get("answer", "")).strip()
        if norm(a) in ("unknown", "", "none", "not mentioned", "not stated"):
            a = None
        ent = toks(e.get("entity", "")) - qt
        docs.append({"answer": a, "ent": ent, "toks": toks(d["text"])})
    # cluster answers
    cands = []
    for i, d in enumerate(docs):
        if d["answer"] is None:
            continue
        for c in cands:
            if any(match(d["answer"], s) for s in c["surfaces"]):
                c["docs"].append(i); c["surfaces"].append(d["answer"]); break
        else:
            cands.append({"docs": [i], "surfaces": [d["answer"]]})
    for c in cands:
        c["text"] = Counter(c["surfaces"]).most_common(1)[0][0]
        c["mentions"] = sum(norm(c["text"]) in norm(" ".join(sorted(docs[j]["toks"]))) or norm(c["text"]) in norm(r["documents"][j]["text"]) for j in range(len(docs)))
    nd = len(docs)
    nodes, edges = [], []
    for i, d in enumerate(docs):
        best = max([jac(d["toks"], o["toks"]) for j, o in enumerate(docs) if j != i] or [0.0])
        nodes.append({"kind": "doc", "feat": [1.0 if d["answer"] else 0.0, 0.0 if d["answer"] else 1.0, best, min(len(d["toks"]), 200) / 200, 0, 0, 0, 0]})
    for ci, c in enumerate(cands):
        ents = [docs[j]["ent"] for j in c["docs"]]
        n_ent = len({frozenset(e) for e in ents})
        nodes.append({"kind": "cand", "feat": [len(c["docs"]) / 4, c["mentions"] / 4, n_ent / 3, len(cands) / 4,
                                               len(c["docs"]) / max(1, sum(len(x["docs"]) for x in cands)), 0, 0, 0]})
        for j in c["docs"]:
            edges.append((j, nd + ci, "says", 1.0))
    for i in range(nd):
        for j in range(i + 1, nd):
            s = jac(docs[i]["toks"], docs[j]["toks"])
            if s > 0.3:
                edges.append((i, j, "near_copy", s))
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            s = max(jac(docs[i]["ent"], docs[j]["ent"]) if (docs[i]["ent"] or docs[j]["ent"]) else 1.0
                    for i in cands[a]["docs"] for j in cands[b]["docs"])
            edges.append((nd + a, nd + b, "rival_entity", max(s, 0.05)))
    labels = [int(any(match(c["text"], g) or any(match(s, g) for s in c["surfaces"]) for g in r["gold_answers"])) for c in cands]
    return {"nodes": nodes, "edges": edges, "cands": cands, "n_docs": nd, "labels": labels}
