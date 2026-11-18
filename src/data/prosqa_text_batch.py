"""Stage 6A: rendered ProsQA text -> tensors for the text model (src/models/text_model.py).

Phase 6A gives the model the **mention -> entity mapping by name identity**: a token is
a mention of entity k if it is one of k's surface forms (singular or plural, any case)
or one of the T3 typos the renderer recorded for k. Edges are *not* given: the model
scores every pair of mentions that share a fact sentence and has to learn which pairs
are "is a" edges, in which direction, and which are distractors.

The query roles (root, option 0, option 1) also come from name identity: the root is
the record's root entity and the options are the entities the question names, in the
question's order. ``label`` indexes that order.

Every fact sentence has exactly two mentions (checked); the question is the last
sentence of each example.
"""
from __future__ import annotations

import random
import zlib
from typing import Any

import torch

from src.data import prosqa_text as pt

BUCKETS = 4096          # hashed char-trigram table
MAX_TOK_LEN = 48        # tokens per sentence (longest template sentence is ~16)


def trigram_ids(tok: str) -> list[int]:
    """Deterministic hashed char-trigrams of the lower-cased token (crc32, not hash())."""
    t = f"#{tok.lower()}#"
    return [zlib.crc32(t[i:i + 3].encode()) % (BUCKETS - 1) + 1 for i in range(len(t) - 2)] or [0]


def _forms(names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, n in enumerate(names):
        out[n.lower()] = k
        out[pt.plural(n).lower()] = k
    return out


def encode_record(r: dict[str, Any]) -> dict[str, Any]:
    """Tokenise one rendered record and locate its mentions and candidate pairs."""
    names = r["names"]
    forms = _forms(names)
    sents = [s["text"] for s in r["sentences"]] + [r["question"]]
    typos = [{w.lower(): node for w, node in s.get("typos", {}).items()} for s in r["sentences"]] + [{}]
    toks, mentions, pairs = [], [], []
    for si, (text, ty) in enumerate(zip(sents, typos)):
        ts = pt.tokenize(text)[:MAX_TOK_LEN]
        toks.append(ts)
        ms = []
        for ti, w in enumerate(ts):
            k = forms.get(w.lower(), ty.get(w.lower()))
            if k is not None:
                ms.append((si, ti, k))
        is_q = si == len(sents) - 1
        if not is_q:
            if len(ms) != 2:
                raise ValueError(f"{r.get('id')}: fact sentence with {len(ms)} mentions: {text!r}")
            (_, _, a), (_, _, b) = ms
            if a != b:
                base = len(mentions)
                # (mention index of x, mention index of y, entity x, entity y, gold "x is a y").
                # The label is per sentence: only the "is a" sentence that asserts the edge
                # is positive, not a distractor that happens to name the same pair.
                e = r["sentences"][si]["edge"]
                e = tuple(e) if r["sentences"][si]["kind"] == "isa" and e is not None else None
                pairs.append((base, base + 1, a, b, int(e == (a, b))))
                pairs.append((base + 1, base, b, a, int(e == (b, a))))
        mentions.extend(ms)
    q_ents = []
    for si, _, k in mentions:
        if si == len(sents) - 1 and k != r["root"] and k not in q_ents:
            q_ents.append(k)
    opt_names = [names[k] for k in q_ents]
    if opt_names != r["options"]:
        raise ValueError(f"{r.get('id')}: question options {opt_names} != {r['options']}")
    indeg: dict[int, int] = {}
    for _, d in r["edges"]:
        indeg[d] = indeg.get(d, 0) + 1
    return {"id": r["id"], "hops": r.get("hops"), "toks": toks, "mentions": mentions, "pairs": pairs,
            "n_ent": len(names), "edges": [tuple(e) for e in r["edges"]], "root": r["root"],
            "opts": q_ents, "label": r["label"],
            "tied": indeg.get(r["target"], 0) == indeg.get(r["neg_target"], 0)}


def collate(batch: list[dict[str, Any]], swap_options: bool = False, rewire_seed: int | None = None
            ) -> dict[str, Any]:
    """Pack encoded records. Sentences of all examples are flattened into one batch.

    ``swap_options`` (ablation) exchanges option 0 and option 1. ``rewire_seed`` (ablation)
    replaces the first entity of every candidate pair with a random entity of the example,
    so the learned edges no longer follow the text.
    """
    sent_ids, sent_len, tri, tri_off, cap = [], [], [], [], []
    m_sent, m_tok, m_ex, m_ent = [], [], [], []
    p_ma, p_mb, p_ex, p_x, p_y, p_lab = [], [], [], [], [], []
    roots, o0, o1, labels, n_ent = [], [], [], [], []
    gold = []
    rng = random.Random(rewire_seed) if rewire_seed is not None else None
    s_base = m_base = 0
    for b, ex in enumerate(batch):
        for ts in ex["toks"]:
            sent_len.append(len(ts))
            for w in ts:
                tri_off.append(len(tri))
                tri.extend(trigram_ids(w))
                cap.append(int(w[:1].isupper()))
        for si, ti, k in ex["mentions"]:
            m_sent.append(s_base + si)
            m_tok.append(ti)
            m_ex.append(b)
            m_ent.append(k)
        for ma, mb, x, y, lab in ex["pairs"]:
            if rng is not None:
                x = rng.randrange(ex["n_ent"])
            p_ma.append(m_base + ma)
            p_mb.append(m_base + mb)
            p_ex.append(b)
            p_x.append(x)
            p_y.append(y)
            p_lab.append(lab)
        s_base += len(ex["toks"])
        m_base += len(ex["mentions"])
        a, c = ex["opts"]
        lab = ex["label"]
        if swap_options:
            a, c = c, a
        roots.append(ex["root"])
        o0.append(a)
        o1.append(c)
        labels.append(lab)
        n_ent.append(ex["n_ent"])
        gold.append(ex["edges"])
    S, L = len(sent_len), max(sent_len)
    # token position of every flattened token -> (sentence, position)
    tok_sent = torch.repeat_interleave(torch.arange(S), torch.tensor(sent_len))
    starts = torch.cumsum(torch.tensor([0] + sent_len[:-1]), 0)
    tok_pos = torch.arange(len(tri_off)) - starts[tok_sent]
    N = max(n_ent)
    gold_adj = torch.zeros(len(batch), N, N)
    for b, es in enumerate(gold):
        for s, d in es:
            gold_adj[b, d, s] = 1.0      # receiver d hears from sender s (root -> descendants)
    return {
        "tri": torch.tensor(tri), "tri_off": torch.tensor(tri_off), "cap": torch.tensor(cap),
        "tok_sent": tok_sent, "tok_pos": tok_pos, "S": S, "L": L,
        "m_sent": torch.tensor(m_sent), "m_tok": torch.tensor(m_tok), "m_ex": torch.tensor(m_ex),
        "m_ent": torch.tensor(m_ent),
        "p_ma": torch.tensor(p_ma), "p_mb": torch.tensor(p_mb), "p_ex": torch.tensor(p_ex),
        "p_x": torch.tensor(p_x), "p_y": torch.tensor(p_y), "p_lab": torch.tensor(p_lab, dtype=torch.float),
        "root": torch.tensor(roots), "opt0": torch.tensor(o0), "opt1": torch.tensor(o1),
        "label": torch.tensor(labels), "n_ent": torch.tensor(n_ent), "N": N, "gold_adj": gold_adj,
        "ids": [ex["id"] for ex in batch], "hops": [ex["hops"] for ex in batch],
        "tied": [ex["tied"] for ex in batch],
    }
