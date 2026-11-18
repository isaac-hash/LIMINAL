"""Stage 7D: fact-stream view of paged episodes, for the established-architecture baselines.

A sample is one question of an episode: every fact (src, dst) of pages 0..p in stream order (page by
page, the order the generator lists them), then the query (root key, two option keys). Entities are
identified only by the episode's random unit keys, exactly as in the paged models; no model sees
page boundaries, slots or adjacency. ``merge_per_question`` builds the single-page version for the
upper bound U (all facts of pages 0..p in one graph, one slot per entity).
"""
from __future__ import annotations

import copy
import random
from typing import Any

import torch

from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import KEY_DIM

VOCAB = 1024      # entity-name vocabulary of the baselines: each episode draws distinct random ids from it


def question_pages(ep: dict) -> list[int]:
    return [p for p, pg in enumerate(ep["pages"]) if pg["question"]]


def make_samples(eps: list[dict], one_per_episode: bool = False, seed: int | str = 0) -> list[dict]:
    out = []
    for e in eps:
        qs = question_pages(e)
        if one_per_episode and qs:
            qs = [random.Random(f"stream|{seed}|{e.get('id')}|{e['n_entities']}").choice(qs)]
        for p in qs:
            q = e["pages"][p]["question"]
            facts = [tuple(x) for pg in e["pages"][:p + 1] for x in pg["edges"]]
            out.append({"id": f"{e.get('id')}:{p}", "ep": e.get("id"), "K": e["K"], "page": p, "facts": facts,
                        "root": e["root"], "options": list(q["options"]), "label": q["label"], "span": q["span"],
                        "hops": q["hops"], "n_entities": e["n_entities"], "target": q["target"], "neg": q["neg"]})
    return out


def merge_per_question(eps: list[dict], one_per_episode: bool = False, seed: int | str = 0) -> list[dict]:
    """Single-page episodes (K = 1): the facts of pages 0..p merged, the question of page p only."""
    out = []
    for e in eps:
        qs = question_pages(e)
        if one_per_episode and qs:
            qs = [random.Random(f"stream|{seed}|{e.get('id')}|{e['n_entities']}").choice(qs)]
        for p in qs:
            pgs = e["pages"][:p + 1]
            ents = sorted({v for pg in pgs for v in pg["entities"]})
            q = copy.deepcopy(e["pages"][p]["question"])
            out.append({"K": 1, "n_entities": e["n_entities"], "root": e["root"], "id": f"{e.get('id')}:{p}",
                        "pages": [{"entities": ents, "edges": [list(x) for pg in pgs for x in pg["edges"]],
                                   "root": e["root"], "question": q, "hops": e["pages"][p]["hops"], "sides": [],
                                   "regions": []}]})
    return out


def collate_stream(samples: list[dict], key_gen: torch.Generator | None = None) -> dict[str, Any]:
    B = len(samples)
    L = max(1, max(len(s["facts"]) for s in samples))
    fs, fd = torch.zeros(B, L, KEY_DIM), torch.zeros(B, L, KEY_DIM)
    fm = torch.zeros(B, L, dtype=torch.bool)
    root, opts = torch.zeros(B, KEY_DIM), torch.zeros(B, 2, KEY_DIM)
    fs_id, fd_id = torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long)
    root_id, opt_id = torch.zeros(B, dtype=torch.long), torch.zeros(B, 2, dtype=torch.long)
    rs, rd = torch.zeros(B, L), torch.zeros(B, L)        # process labels: is the fact's source / target reached from the root
    for b, s in enumerate(samples):
        idmap = torch.randperm(VOCAB, generator=key_gen)[:s["n_entities"]]
        keys = torch.nn.functional.normalize(torch.randn(s["n_entities"], KEY_DIM, generator=key_gen), dim=-1)
        n = len(s["facts"])
        if n:
            src = torch.tensor([f[0] for f in s["facts"]])
            dst = torch.tensor([f[1] for f in s["facts"]])
            fs[b, :n], fd[b, :n], fm[b, :n] = keys[src], keys[dst], True
            fs_id[b, :n], fd_id[b, :n] = idmap[src], idmap[dst]
            reach = set(pp._bfs(pp._adj([list(f) for f in s["facts"]]), [s["root"]]))
            rs[b, :n] = torch.tensor([float(f[0] in reach) for f in s["facts"]])
            rd[b, :n] = torch.tensor([float(f[1] in reach) for f in s["facts"]])
        root[b] = keys[s["root"]]
        opts[b] = keys[s["options"]]
        root_id[b], opt_id[b] = idmap[s["root"]], idmap[s["options"]]
    t = lambda k: torch.tensor([s[k] for s in samples])  # noqa: E731
    return {"B": B, "fs": fs, "fd": fd, "fm": fm, "fs_id": fs_id, "fd_id": fd_id, "root_id": root_id, "opt_id": opt_id, "reach_s": rs, "reach_d": rd, "root": root, "opts": opts, "label": t("label"), "span": t("span"),
            "hops": t("hops"), "ids": [s["id"] for s in samples]}


def batches(samples: list[dict], bs: int, shuffle: bool, rng: random.Random | None = None, **kw):
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]["facts"]))
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(chunks)
    for c in chunks:
        yield collate_stream([samples[i] for i in c], **kw)
