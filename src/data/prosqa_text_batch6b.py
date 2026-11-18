"""Stage 6B batching: token-level view of a rendered record, with no entity mapping.

6A (``prosqa_text_batch.collate``) gave the model the mention -> entity mapping by name
identity. 6B gives the model only:

  * the tokens of every sentence (hashed char-trigrams, capitalisation, in-sentence
    position), and which sentence is the question (the last one);
  * every ordered pair of distinct tokens inside each fact sentence, as relation
    candidates (the question sentence has none);
  * ``tok_type``: an id per distinct lower-cased token string in the batch. The model
    uses it **only to deduplicate the greedy slot seeding**, which is a speed-up: the
    model's identity vector is a function of the lower-cased trigrams alone, so tokens
    with the same lower-cased string already have identical identity vectors. It
    carries no coreference beyond exact string identity, and plurals, typos and the
    other mention forms are not grouped by it.

Everything prefixed ``g_`` / ``tp_lab`` / ``gold_adj`` / ``root`` / ``opt0`` / ``opt1``
is a **label**: used by the losses (S1 probe on mentions, optional S2) and by the
graph-quality metrics, never as model input. ``label`` indexes the question's order.
"""
from __future__ import annotations

from typing import Any

import torch

from src.data.prosqa_text_batch import collate as collate_6a


def collate_6b(batch: list[dict[str, Any]], swap_options: bool = False, rewire_seed: int | None = None
               ) -> dict[str, Any]:
    """Pack encoded records (``prosqa_text_batch.encode_record``) for the 6B model.

    ``swap_options`` and ``rewire_seed`` are evaluation ablations; for 6B they are passed
    to the model as flags (swap the learned option pointers; permute the token-pair
    relation scores across the batch) instead of editing labels.
    """
    b = collate_6a(batch)                       # tokens, trigrams, labels (gold entities unused as input)
    tok_ex, tok_rank, tok_isq, tok_type = [], [], [], []
    tp_a, tp_b, tp_lab = [], [], []
    g_tok, g_ent, g_ex = [], [], []
    types: dict[str, int] = {}
    t_base = 0
    for e, ex in enumerate(batch):
        starts, r = [], 0
        n_sent = len(ex["toks"])
        for si, ts in enumerate(ex["toks"]):
            starts.append(t_base + r)
            for w in ts:
                tok_ex.append(e)
                tok_rank.append(r)
                tok_isq.append(si == n_sent - 1)
                tok_type.append(types.setdefault(w.lower(), len(types)))
                r += 1
        # gold mention tokens (labels only)
        m_flat = [starts[si] + ti for si, ti, _ in ex["mentions"]]
        for (si, ti, k), t in zip(ex["mentions"], m_flat):
            g_tok.append(t)
            g_ent.append(k)
            g_ex.append(e)
        pos_pairs = {(m_flat[ma], m_flat[mb]) for ma, mb, _, _, lab in ex["pairs"] if lab}
        ment = set(m_flat)
        for si, ts in enumerate(ex["toks"][:-1]):        # fact sentences only
            s0, L = starts[si], len(ts)
            for i in range(L):
                for j in range(L):
                    if i == j:
                        continue
                    a, c = s0 + i, s0 + j
                    tp_a.append(a)
                    tp_b.append(c)
                    tp_lab.append(1 if (a, c) in pos_pairs else (0 if a in ment and c in ment else -1))
        t_base += r
    b.update({
        "tok_ex": torch.tensor(tok_ex), "tok_rank": torch.tensor(tok_rank),
        "tok_isq": torch.tensor(tok_isq), "tok_type": torch.tensor(tok_type),
        "Tmax": max(tok_rank) + 1 if tok_rank else 1,
        "tp_a": torch.tensor(tp_a, dtype=torch.long), "tp_b": torch.tensor(tp_b, dtype=torch.long),
        "tp_lab": torch.tensor(tp_lab, dtype=torch.float),
        "g_tok": torch.tensor(g_tok), "g_ent": torch.tensor(g_ent), "g_ex": torch.tensor(g_ex),
        "swap_options": bool(swap_options), "rewire_seed": rewire_seed,
    })
    return b
