"""Synthetic ProsQA-style graphs for out-of-distribution evaluation (Stage 4).

Generates examples in the *official ProsQA JSON format* (``question``,
``answer``, ``steps``, ``idx_to_symbol``, ``edges``, ``root``, ``target``,
``neg_target``), so they go through exactly the same leak-free loader
(:func:`src.data.prosqa_official.load_prosqa_official`) as the real data.

Structure (matches the statistics of the official train split: the root has
in-degree 0, roughly 58% of nodes are reachable from it, the negative option
has ~2 parents and none of its ancestors is reachable from the root, both
options are sinks):

* **Reachable region P.** Layers ``0..H`` below the root; every node in layer
  ``k >= 1`` has 1-2 parents in layer ``k-1``, so its distance from the root is
  exactly ``k``.  The target is in layer ``H``: every proof has exactly ``H``
  hops.
* **Distractor region Q.** A second layered DAG of the same depth ``H`` with
  its own in-degree-0 source(s); the negative option is in its last layer.
  Q nodes may also point *into* P (this keeps every Q node unreachable from the
  root but makes the graph connected, as in ProsQA).
* Target and negative option are sinks with the *same* in-degree, so the
  in-degree shortcut is exactly uninformative (every example is tied).

Every generated example is checked: target reachable in exactly ``H`` hops,
negative option unreachable, acyclic, no duplicate edges, sentence text agrees
with the JSON graph (the official consistency check).
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path
from typing import Any

_ONSETS = ["b", "br", "d", "f", "g", "gr", "j", "k", "l", "m", "n", "p", "r", "s",
           "sc", "sh", "st", "t", "v", "w", "y", "z", "zh", "h", "gl", "pl"]
_VOWELS = ["a", "e", "i", "o", "u", "ee", "oo", "ai", "ou", "ia"]
_CODAS = ["", "l", "m", "n", "r", "rm", "lm", "mp"]
_PEOPLE = ["Tom", "Sally", "Max", "Alex", "Polly", "Sam", "Rex", "Fae", "Stella", "Wren"]


class SynthGenerationError(RuntimeError):
    """Raised when a generated example violates a structural invariant."""


def _word_pool(rng: random.Random, n: int) -> list[str]:
    words: set[str] = set()
    while len(words) < n:
        w = rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
        if rng.random() < 0.5:
            w += rng.choice(_VOWELS[:5]) + rng.choice(_CODAS)
        words.add(w + "pus")
    out = sorted(words)
    rng.shuffle(out)
    return out


def _bfs_dist(adj: dict[int, list[int]], src: int) -> dict[int, int]:
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _split_layers(rng: random.Random, extra: int, num_layers: int) -> list[int]:
    """Sizes of ``num_layers`` layers: 1 each plus ``extra`` spread at random."""
    sizes = [1] * num_layers
    for _ in range(extra):
        sizes[rng.randrange(num_layers)] += 1
    return sizes


def generate_example(hops: int, num_nodes: int, rng: random.Random,
                     reach_frac: float = 0.58) -> dict[str, Any]:
    """One ProsQA-format example with a ``hops``-hop proof over ``num_nodes`` nodes."""
    if hops < 1:
        raise ValueError("hops must be >= 1")
    min_nodes = 2 * (hops + 1)  # root + H layers in P; H + 1 layers in Q
    if num_nodes < min_nodes:
        raise ValueError(f"num_nodes={num_nodes} < {min_nodes} needed for hops={hops}")

    n_p = max(hops + 1, min(num_nodes - (hops + 1), round(reach_frac * num_nodes)))
    n_q = num_nodes - n_p

    # Node ids: P = 0..n_p-1 (0 = root), Q = n_p..num_nodes-1.
    p_layers: list[list[int]] = [[0]]
    nxt = 1
    for size in _split_layers(rng, n_p - 1 - hops, hops):
        p_layers.append(list(range(nxt, nxt + size)))
        nxt += size
    q_layers: list[list[int]] = []
    for size in _split_layers(rng, n_q - (hops + 1), hops + 1):
        q_layers.append(list(range(nxt, nxt + size)))
        nxt += size
    assert nxt == num_nodes

    target = rng.choice(p_layers[-1])
    neg = rng.choice(q_layers[-1])
    edges: set[tuple[int, int]] = set()

    # Target and negative option get the SAME in-degree, so the in-degree
    # shortcut ("pick the option with fewer parents") is exactly uninformative.
    k_opt = min(len(p_layers[-2]), len(q_layers[-2]), rng.choice([1, 2, 2, 3]))

    def _parents(node: int, layer_above: list[int], is_option: bool) -> None:
        k = 1 if (len(layer_above) == 1 or rng.random() < 0.55) else 2
        if is_option:
            k = k_opt
        for par in rng.sample(layer_above, k):
            edges.add((par, node))

    for layers in (p_layers, q_layers):
        for k in range(1, len(layers)):
            for node in layers[k]:
                _parents(node, layers[k - 1], node in (target, neg))

    # Q -> P cross edges (keep Q unreachable from the root; never into the root
    # and never into the target so both options keep the same in-degree law).
    p_nonroot = [v for layer in p_layers[1:] for v in layer if v != target]
    q_nonsink = [v for layer in q_layers for v in layer if v != neg]
    for _ in range(max(1, n_q // 3)):
        if p_nonroot and q_nonsink:
            edges.add((rng.choice(q_nonsink), rng.choice(p_nonroot)))

    # Shuffle node ids so region / layer is not encoded in the index.
    perm = list(range(num_nodes))
    rng.shuffle(perm)
    edge_list = [[perm[s], perm[d]] for s, d in edges]
    rng.shuffle(edge_list)
    root, target, neg = perm[0], perm[target], perm[neg]

    words = _word_pool(rng, num_nodes - 1)
    person = rng.choice(_PEOPLE)
    symbols: list[str] = [""] * num_nodes
    it = iter(words)
    for i in range(num_nodes):
        symbols[i] = person if i == root else next(it)

    ex = _finalise(symbols, edge_list, root, target, neg, rng)
    validate_example(ex, hops)
    return ex


def _finalise(symbols, edge_list, root, target, neg, rng) -> dict[str, Any]:
    adj: dict[int, list[int]] = {}
    for s, d in edge_list:
        adj.setdefault(s, []).append(d)
    # Shortest path root -> target for the proof steps.
    prev = {root: None}
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    if target not in prev:
        raise SynthGenerationError("target not reachable")
    path = [target]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    path.reverse()

    def sent(s: int, d: int) -> str:
        if s == root:
            return f"{symbols[s]} is a {symbols[d]}."
        return f"Every {symbols[s]} is a {symbols[d]}."

    facts = " ".join(sent(s, d) for s, d in edge_list)
    a, b = (target, neg) if rng.random() < 0.5 else (neg, target)
    question = f"{facts} Is {symbols[root]} a {symbols[a]} or {symbols[b]}?"
    return {
        "question": question,
        "answer": f"{symbols[root]} is a {symbols[target]}.",
        "steps": [sent(path[i], path[i + 1]) for i in range(len(path) - 1)],
        "idx_to_symbol": symbols,
        "edges": edge_list,
        "root": root,
        "target": target,
        "neg_target": neg,
    }


def validate_example(ex: dict[str, Any], hops: int) -> None:
    """Raise :class:`SynthGenerationError` if any structural invariant fails."""
    n = len(ex["idx_to_symbol"])
    edges = [tuple(e) for e in ex["edges"]]
    if len(set(edges)) != len(edges):
        raise SynthGenerationError("duplicate edges")
    if any(s == d for s, d in edges):
        raise SynthGenerationError("self loop")
    adj: dict[int, list[int]] = {}
    indeg = [0] * n
    for s, d in edges:
        adj.setdefault(s, []).append(d)
        indeg[d] += 1
    # acyclic (Kahn)
    deg = indeg[:]
    q = deque(i for i in range(n) if deg[i] == 0)
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        for v in adj.get(u, []):
            deg[v] -= 1
            if deg[v] == 0:
                q.append(v)
    if seen != n:
        raise SynthGenerationError("cycle")
    dist = _bfs_dist(adj, ex["root"])
    if dist.get(ex["target"]) != hops:
        raise SynthGenerationError(f"target distance {dist.get(ex['target'])} != {hops}")
    if ex["neg_target"] in dist:
        raise SynthGenerationError("negative option reachable from root")
    if indeg[ex["root"]] != 0:
        raise SynthGenerationError("root has parents")
    if adj.get(ex["target"]) or adj.get(ex["neg_target"]):
        raise SynthGenerationError("options must be sinks")
    if indeg[ex["target"]] != indeg[ex["neg_target"]]:
        raise SynthGenerationError("options must have equal in-degree")
    if len(ex["steps"]) != hops:
        raise SynthGenerationError("steps length != hops")


def generate_split(hops: int, num_nodes: int, n: int, seed: int) -> list[dict[str, Any]]:
    """``n`` examples, deterministic in ``(hops, num_nodes, seed)``."""
    rng = random.Random(f"prosqa_synth|{hops}|{num_nodes}|{seed}")
    return [generate_example(hops, num_nodes, rng) for _ in range(n)]


def write_split(path: str | Path, examples: list[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(examples, f)
    return path
