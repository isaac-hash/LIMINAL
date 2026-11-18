"""Stage 7C (mode B): the pages sit in a page store and the model fetches them.

One query per episode: the root and two options. The options' page ``O`` is found by an index
lookup on the option keys (scripted, like the key lookup of the store). The model starts on the
root page (page 0) and then chooses which page to fetch next among the *candidates*: unfetched
pages one of whose region-source keys has a record in its own store (a portal it found to be
reached and wrote). It stops when it decides it can answer. Everything else is as in 7B.

``collate_fetch`` stacks all pages of each episode ([B, K, ...]) so that a different page can be
gathered per row at every fetch turn. Options are marked (role 2) on the query page only.
"""
from __future__ import annotations

import random
from typing import Any

import torch

from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import KEY_DIM, collate_paged

MAX_SRC = 3


def eligible(eps: list[dict]) -> list[dict]:
    return [e for e in eps if any(pg["question"] and pg["question"]["span"] >= 1 for pg in e["pages"])]


def query_page(ep: dict, seed: int | str = 0) -> int:
    rng = random.Random(f"fetchq|{seed}|{ep.get('id')}|{ep['K']}|{ep['n_entities']}")
    return rng.choice([p for p, pg in enumerate(ep["pages"]) if pg["question"] and pg["question"]["span"] >= 1])


def chain_pages(ep: dict, qp: int) -> list[int]:
    """Pages from the query page back to the root page along the portals the answer depends on."""
    origin = {e: (p, g["source"]) for p, pg in enumerate(ep["pages"]) for g in pg["regions"] for e in g["exits"]}
    out, cur = [qp], ep["pages"][qp]["question"]["pivot"]
    while cur != ep["root"]:
        p, src = origin[cur]
        out.append(p)
        cur = src
    if 0 not in out:
        out.append(0)
    return out


def _pad(x: torch.Tensor, n: int, dims: tuple[int, ...]) -> torch.Tensor:
    shape = list(x.shape)
    for d in dims:
        shape[d] = n
    out = x.new_zeros(shape)
    out[tuple(slice(0, s) for s in x.shape)] = x
    return out


def collate_fetch(eps: list[dict], key_gen: torch.Generator | None = None, qseed: int | str = 0,
                  no_edges: bool = False, rewire_seed: int | None = None) -> dict[str, Any]:
    b = collate_paged(eps, key_gen=key_gen, mark_exits=True, no_edges=no_edges, rewire_seed=rewire_seed)
    B, K = b["B"], b["K"]
    N = max(t["active"].shape[1] for t in b["turns"])
    st = lambda name, dims, dtype=None: torch.stack(  # noqa: E731
        [_pad(t[name], N, dims) for t in b["turns"]], 1)
    qp = torch.tensor([query_page(e, qseed) for e in eps])
    out = {"B": B, "K": K, "ids": b["ids"], "qpage": qp,
           "adj": st("adj", (1, 2)), "active": st("active", (1,)), "key": st("key", (1,)),
           "r0": st("r0", (1,)), "need": st("need", (1,)), "exit": st("exit", (1,)),
           "t_star": torch.stack([t["t_star"] for t in b["turns"]], 1)}
    role = st("role", (1,)).clone()
    rows = torch.arange(B)
    for j in range(K):                       # options are asked about on the query page only
        role[:, j][(role[:, j] == 2) & (qp != j).unsqueeze(1)] = 0
    out["role"] = role
    tq = lambda name: torch.stack([b["turns"][int(qp[i])][name][i] for i in range(B)])  # noqa: E731
    for name in ("opt0", "opt1", "label", "span", "hops"):
        out[name] = tq(name)
    out["root_slot"] = b["turns"][0]["root_slot"]
    src_key = torch.zeros(B, K, MAX_SRC, KEY_DIM)
    src_mask = torch.zeros(B, K, MAX_SRC, dtype=torch.bool)
    chain = torch.zeros(B, K, dtype=torch.bool)
    reach_page = torch.zeros(B, K, dtype=torch.bool)
    for i, e in enumerate(eps):
        for j, pg in enumerate(e["pages"]):
            pos = {v: s for s, v in enumerate(pg["entities"])}
            r = 0
            for g in pg["regions"]:
                if g["reached"]:
                    reach_page[i, j] = True
                if g["kind"] == "portal" and r < MAX_SRC:
                    src_key[i, j, r] = b["turns"][j]["key"][i, pos[g["source"]]]
                    src_mask[i, j, r] = True
                    r += 1
        for j in chain_pages(e, int(qp[i])):
            chain[i, j] = True
    out.update(src_key=src_key, src_mask=src_mask, chain=chain, reach_page=reach_page)
    out["n_reach_pages"] = reach_page.sum(1)
    out["chain_len"] = chain.sum(1)
    return out
