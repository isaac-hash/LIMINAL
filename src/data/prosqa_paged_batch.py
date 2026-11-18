"""Stage 7: tensors for paged episodes (one dict per turn; all episodes in a batch share K).

Per turn ``t`` (page ``t`` of every episode):
    adj    [B, N, N]  adj[b, i, j] = 1 when "every j is an i" (receiver i hears from sender j)
    active [B, N]     1 for real slots
    key    [B, N, dk] the entity's key: a random unit vector drawn per episode. It is the
                      only thing that identifies an entity across pages (slot order is the
                      page's own shuffled order) and it is never given to the processor.
    role   [B, N]     0 none, 1 root (page 0 only), 2 option (pages with a question)
    r0     [B, N]     gold: slots reached from the root when the page starts (the root, or a
                      reached portal). Labels only (reach probe, metrics).
    gid    [B, N]     entity id inside the episode (-1 padding). Bookkeeping only.
    has_q, opt0, opt1, label, root_slot, span, hops, pivot_slot, negsrc_slot, neg_has_record
    exit   [B, N]     1 for the page's exit portals (reached or not; identical generation). With
                      ``mark_exits`` they also get role 3 ("continues on a later page"): a given cue
    need   [B, N]     gold (7B labels / metrics only): an exit portal that the root reaches
    t_star [B]        gold: message-passing steps until the page's reach set stops growing (min 1)
"""
from __future__ import annotations

import random
from typing import Any

import torch

from src.data import prosqa_paged as pp

KEY_DIM = 16


def collate_paged(eps: list[dict[str, Any]], key_gen: torch.Generator | None = None, swap_options: bool = False,
                  no_edges: bool = False, rewire_seed: int | None = None, mark_exits: bool = False) -> dict[str, Any]:
    K = eps[0]["K"]
    if any(e["K"] != K for e in eps):
        raise ValueError("all episodes in a batch must have the same number of pages")
    B = len(eps)
    keys = [torch.nn.functional.normalize(torch.randn(e["n_entities"], KEY_DIM, generator=key_gen), dim=-1)
            for e in eps]
    reach_sets = []
    for e in eps:
        reach_sets.append(set(pp._bfs(pp._adj([x for pg in e["pages"] for x in pg["edges"]]), [e["root"]])))
    turns = []
    for t in range(K):
        N = max(len(e["pages"][t]["entities"]) for e in eps)
        adj = torch.zeros(B, N, N)
        active = torch.zeros(B, N)
        key = torch.zeros(B, N, KEY_DIM)
        role = torch.zeros(B, N, dtype=torch.long)
        r0 = torch.zeros(B, N)
        gid = torch.full((B, N), -1, dtype=torch.long)
        z = lambda fill=0: torch.full((B,), fill, dtype=torch.long)  # noqa: E731
        has_q = torch.zeros(B, dtype=torch.bool)
        opt0, opt1, label, root_slot, span, hops = z(), z(), z(), z(-1), z(-1), z()
        pivot_slot, negsrc_slot = z(-1), z(-1)
        neg_has_record = torch.zeros(B, dtype=torch.bool)
        need, exit_ = torch.zeros(B, N), torch.zeros(B, N)
        t_star = z(1)
        for b, e in enumerate(eps):
            pg = e["pages"][t]
            ents = pg["entities"]
            pos = {v: i for i, v in enumerate(ents)}
            n = len(ents)
            active[b, :n] = 1
            key[b, :n] = keys[b][ents]
            gid[b, :n] = torch.tensor(ents)
            edges = [tuple(x) for x in pg["edges"]]
            if rewire_seed is not None:
                rr = random.Random(f"rewire|{rewire_seed}|{e.get('id', b)}|{t}")
                dst = [d for _, d in edges]
                rr.shuffle(dst)
                edges = [(s, d) for (s, _), d in zip(edges, dst) if s != d]
            if not no_edges:
                for s, d in edges:
                    adj[b, pos[d], pos[s]] = 1
            if pg["root"] is not None:
                root_slot[b] = pos[pg["root"]]
                role[b, pos[pg["root"]]] = 1
                r0[b, pos[pg["root"]]] = 1
            for g in pg["regions"]:
                if g["reached"]:
                    r0[b, pos[g["source"]]] = 1
            for g in pg["regions"]:
                for v in g["exits"]:
                    exit_[b, pos[v]] = 1
                    if mark_exits:
                        role[b, pos[v]] = 3
                    if v in reach_sets[b]:
                        need[b, pos[v]] = 1
            starts = [v for v in ents if r0[b, pos[v]] > 0]
            t_star[b] = max(1, max(pp._bfs(pp._adj(pg["edges"]), starts).values(), default=1))
            q = pg["question"]
            hops[b] = pg["hops"]
            if q:
                o = q["options"][::-1] if swap_options else q["options"]
                has_q[b] = True
                opt0[b], opt1[b] = pos[o[0]], pos[o[1]]
                label[b] = q["label"]            # not swapped: the swap ablation expects ~1 - acc
                role[b, pos[o[0]]] = 2
                role[b, pos[o[1]]] = 2
                span[b] = q["span"]
                pivot_slot[b] = pos[q["pivot"]]
                negsrc_slot[b] = pos.get(q["neg_source"], -1)
                neg_has_record[b] = q["neg_source_kind"] == "portal"
        turns.append({"adj": adj, "active": active, "key": key, "role": role, "r0": r0, "gid": gid,
                      "has_q": has_q, "opt0": opt0, "opt1": opt1, "label": label, "root_slot": root_slot,
                      "span": span, "hops": hops, "pivot_slot": pivot_slot, "negsrc_slot": negsrc_slot,
                      "neg_has_record": neg_has_record, "need": need, "exit": exit_, "t_star": t_star})
    return {"K": K, "B": B, "turns": turns, "ids": [e.get("id", i) for i, e in enumerate(eps)]}


def batches_by_k(eps: list[dict[str, Any]], bs: int, shuffle: bool, rng: random.Random | None = None, **kw):
    """Batches of episodes with the same K (the turn loop needs aligned pages)."""
    groups: dict[int, list[dict[str, Any]]] = {}
    for e in eps:
        groups.setdefault(e["K"], []).append(e)
    chunks = []
    for K in sorted(groups):
        g = groups[K][:]
        if shuffle:
            rng.shuffle(g)
        chunks += [g[i:i + bs] for i in range(0, len(g), bs)]
    if shuffle:
        rng.shuffle(chunks)
    for c in chunks:
        yield collate_paged(c, **kw)
