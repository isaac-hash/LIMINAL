"""Noisy, confidence-scored reachability graphs (experiment exp/confidence-edges).

Question
--------
If the edges of a ProsQA-style graph come from an imperfect extractor that
attaches a *calibrated* confidence to every edge it reports, does LIMINAL use
those confidences to answer "is <root> a <A> or a <B>?" better than it can
without them, better than a fixed threshold, and how close does it get to a
probabilistic reasoner that knows the noise model?

Generative process (all randomness from a per-example RNG)
----------------------------------------------------------
1. A clean graph G = (V, E_true) from :func:`src.data.prosqa_synth.generate_example`
   (target reachable in exactly ``hops`` hops, negative option unreachable,
   both options sinks with equal in-degree).
2. A simulated extractor (:func:`simulate_extractor`) reports each true edge
   0, 1 or 2 times (recall 0.95, 30% repeats) and adds false ordered pairs
   (uniform non-edges). True mentions get confidences with density ~ c and false
   ones density ~ (1 - c), in proportions that make P(edge true | confidence c)
   = c exactly: the confidences are calibrated by construction. Missing true
   edges can cut the real path; false pairs can create spurious root -> option
   paths.
3. The label always comes from the TRUE graph.

Input conditions (what the model is given)
------------------------------------------
* ``clean``   : the true edges, value 1 (upper bound / sanity).
* ``binary``  : every distinct mentioned pair as an edge, value 1, no confidence.
* ``thresh``  : distinct pairs with at least one mention of confidence >= 0.5, value 1.
* ``conf``    : every mention as its own relation fact, value = confidence in percent;
                the model combines repeated mentions (noisy-OR in ``_build_relation_edges``).

Facts follow the official loader's format (local names e0..e{N-1}, seeded name
permutation, relation direction already *reversed* so messages flow root ->
descendants, query facts on the root), so ``build_official_vocab`` and
``ReasoningModel`` are used unchanged.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np

from src.data.prosqa_synth import generate_example

CONDITIONS = ("clean", "binary", "thresh", "conf")
_STRIDE = 1_000_003


def _z(c_lo: float, c_hi: float) -> tuple[float, float]:
    z1 = (c_hi ** 2 - c_lo ** 2) / 2.0          # integral of c over [c_lo, c_hi]
    return z1, (c_hi - c_lo) - z1                # and of (1 - c)


def simulate_extractor(true_edges: list[tuple[int, int]], num_nodes: int, rng: random.Random,
                       recall: float = 0.95, p_double: float = 0.3,
                       c_lo: float = 0.2, c_hi: float = 0.98) -> list[tuple[int, int, float, bool]]:
    """Return mentions ``(src, dst, confidence, is_true)``, calibrated by construction.

    Each true edge is reported 0 times (prob ``1 - recall``), once, or twice
    (prob ``recall * p_double``). True mentions draw ``c`` with density
    proportional to ``c`` on [c_lo, c_hi]; false mentions (uniform non-edges) draw
    ``c`` with density proportional to ``1 - c``, and there are ``Z0/Z1`` times as
    many of them as true mentions. Then P(true | c) = c for every c.
    """
    z1, z0 = _z(c_lo, c_hi)
    true_set = set(true_edges)
    false_pairs = [(s, d) for s in range(num_nodes) for d in range(num_nodes)
                   if s != d and (s, d) not in true_set]
    out = []
    for s, d in true_edges:
        if rng.random() >= recall:
            continue
        for _ in range(2 if rng.random() < p_double else 1):
            c = math.sqrt(c_lo ** 2 + rng.random() * (c_hi ** 2 - c_lo ** 2))
            out.append((s, d, c, True))
    n_false_f = len(out) * z0 / z1
    n_false = int(n_false_f) + (1 if rng.random() < n_false_f - int(n_false_f) else 0)
    a, b = 1 - c_hi, 1 - c_lo
    for _ in range(n_false):
        s, d = rng.choice(false_pairs)
        c = 1 - math.sqrt(a ** 2 + rng.random() * (b ** 2 - a ** 2))
        out.append((s, d, c, False))
    rng.shuffle(out)
    return out


def make_raw_example(hops: int, num_nodes: int, rng: random.Random, **ext_kw) -> dict[str, Any]:
    ex = generate_example(hops, num_nodes, rng)
    true_edges = [tuple(e) for e in ex["edges"]]
    mentions = simulate_extractor(true_edges, num_nodes, rng, **ext_kw)
    return {
        "num_nodes": num_nodes,
        "hops": hops,
        "true_edges": true_edges,
        "mentions": mentions,
        "root": ex["root"],
        "target": ex["target"],
        "neg": ex["neg_target"],
        "ext": dict(ext_kw),   # extractor parameters, read by the reference reasoners
    }


def generate_raw_split(n: int, seed: int, hops_range=(3, 6), nodes_range=(16, 24),
                       **ext_kw) -> list[dict[str, Any]]:
    """``n`` raw examples, deterministic in ``(n, seed, ranges, ext_kw)``."""
    rng = random.Random(f"prosqa_noisy|{seed}|{hops_range}|{nodes_range}|{sorted(ext_kw.items())}")
    out = []
    for _ in range(n):
        h = rng.randint(*hops_range)
        nn_ = rng.randint(max(nodes_range[0], 2 * (h + 1)), nodes_range[1])
        out.append(make_raw_example(h, nn_, rng, **ext_kw))
    return out


def distort(raw: list[dict[str, Any]], power: float) -> list[dict[str, Any]]:
    """Same graphs and mentions, confidences replaced by ``c ** power`` (power < 1 = overconfident)."""
    out = []
    for r in raw:
        r2 = dict(r)
        r2["mentions"] = [(s, d, c ** power, t) for s, d, c, t in r["mentions"]]
        out.append(r2)
    return out


def observed_edges(r: dict[str, Any], condition: str) -> list[tuple[int, int, int]]:
    """Edges given to the model as ``(src, dst, value)``."""
    if condition == "clean":
        return [(s, d, 1) for s, d in r["true_edges"]]
    if condition == "binary":
        return [(s, d, 1) for s, d in sorted({(s, d) for s, d, _, _ in r["mentions"]})]
    if condition == "thresh":
        return [(s, d, 1) for s, d in sorted({(s, d) for s, d, c, _ in r["mentions"] if c >= 0.5})]
    if condition == "conf":
        return [(s, d, min(99, max(1, round(100 * c)))) for s, d, c, _ in r["mentions"]]
    raise ValueError(condition)


def to_records(raw: list[dict[str, Any]], condition: str, split: str, seed: int,
               num_slots: int = 32) -> list[dict[str, Any]]:
    """LIMINAL records (official format, relation facts already reversed)."""
    n = len(raw)
    labels = [i % 2 for i in range(n)]
    random.Random(seed * _STRIDE + 17).shuffle(labels)
    recs = []
    for idx, r in enumerate(raw):
        prng = random.Random((seed * _STRIDE + idx) * 7 + 0)
        perm = list(range(num_slots))
        prng.shuffle(perm)
        name = [f"e{perm[v]}" for v in range(r["num_nodes"])]
        facts: list[dict[str, Any]] = []
        seen: set = set()
        for s, d, val in observed_edges(r, condition):
            subj, obj = name[s], name[d]
            for f in ({"type": "entity", "entity": subj, "key": "concept", "value": 1, "op": "none"},
                      {"type": "attribute", "entity": subj, "key": "is_a", "value": 1, "op": "none"},
                      {"type": "entity", "entity": obj, "key": "concept", "value": 1, "op": "none"}):
                t = tuple(f.values())
                if t not in seen:
                    seen.add(t)
                    facts.append(f)
            # Reversed relation (entity = dst, key = src): messages flow root -> descendants,
            # exactly as train_official.reverse_relation_facts produces. Not deduplicated:
            # every mention is its own fact in the `conf` condition.
            facts.append({"type": "relation", "entity": obj, "key": subj, "value": val, "op": "none"})
        random.Random((seed * _STRIDE + idx) * 7 + 1).shuffle(facts)
        root, target, neg = name[r["root"]], name[r["target"]], name[r["neg"]]
        # The root must own a slot even if no mention touches it.
        facts.append({"type": "entity", "entity": root, "key": "concept", "value": 1, "op": "none"})
        label = labels[idx]
        opt0, opt1 = (target, neg) if label == 0 else (neg, target)
        facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": opt0})
        facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": opt1})
        recs.append({
            "id": f"noisy_{condition}_{split}_{idx}",
            "task_family": "prosqa",
            "ground_truth": label,
            "difficulty": {"num_hops": r["hops"], "dataset": "prosqa_noisy"},
            "proof_trace": [],
            "input_facts": facts,
            "meta": {"split": split, "source_index": idx, "num_nodes": r["num_nodes"],
                     "root": root, "target": target, "neg_target": neg, "options": [opt0, opt1],
                     "names": name,
                     "condition": condition},
        })
    return recs


# ---------------------------------------------------------------------------
# Reference reasoners (no learning) on the raw examples
# ---------------------------------------------------------------------------

def _reach(n: int, edges, src: int) -> set[int]:
    adj = defaultdict(list)
    for s, d in edges:
        adj[s].append(d)
    seen, stack = {src}, [src]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def bfs_decision(r: dict[str, Any], condition: str) -> float:
    """1.0 if correct, 0.0 if wrong, 0.5 if both/neither option reachable (coin flip)."""
    edges = [(s, d) for s, d, _ in observed_edges(r, condition)]
    reach = _reach(r["num_nodes"], edges, r["root"])
    a, b = r["target"] in reach, r["neg"] in reach
    return 1.0 if a and not b else 0.0 if b and not a else 0.5


def edge_posteriors(r: dict[str, Any], recall: float | None = None, p_double: float | None = None,
                    c_lo: float | None = None, c_hi: float | None = None) -> np.ndarray:
    """P(pair is a true edge | its mentions), per ordered pair, under the generative model.

    Pairs are treated as independent (the exact posterior couples them only through
    the number of false mentions). Uses the true |E_true|, which a real reasoner would
    have to estimate: a *knows-the-noise-model* reference, not a learned model.
    """
    ext = r.get("ext", {})
    recall = recall if recall is not None else ext.get("recall", 0.95)
    p_double = p_double if p_double is not None else ext.get("p_double", 0.3)
    c_lo = c_lo if c_lo is not None else ext.get("c_lo", 0.2)
    c_hi = c_hi if c_hi is not None else ext.get("c_hi", 0.98)
    z1, z0 = _z(c_lo, c_hi)
    n = r["num_nodes"]
    T = len(r["true_edges"])
    F = n * (n - 1) - T
    n_false = sum(1 for m in r["mentions"] if not m[3])  # expected value is used below
    n_true_exp = T * recall * (1 + p_double)
    lam = (n_true_exp * z0 / z1) / F                     # mentions per false pair (Poisson)
    p_k_true = {0: 1 - recall, 1: recall * (1 - p_double), 2: recall * p_double}
    log_prior = math.log(T) - math.log(F)

    def log_odds(cs: list[float]) -> float:
        k = len(cs)
        lt = math.log(max(p_k_true.get(k, 0.0), 1e-12))
        lf = -lam + k * math.log(lam) - math.lgamma(k + 1)
        lo = log_prior + lt - lf
        for c in cs:
            lo += math.log(c / z1) - math.log((1 - c) / z0)
        return lo

    del n_false
    by_pair: dict[tuple[int, int], list[float]] = defaultdict(list)
    for s, d, c, _ in r["mentions"]:
        by_pair[(s, d)].append(c)
    post = np.full((n, n), 1.0 / (1.0 + math.exp(-log_odds([]))))
    np.fill_diagonal(post, 0.0)
    for (s, d), cs in by_pair.items():
        post[s, d] = 1.0 / (1.0 + math.exp(-log_odds(cs)))
    return post


def prob_decision(r: dict[str, Any], samples: int = 2000, rng: np.random.Generator | None = None,
                  power: float | None = None) -> tuple[float, float]:
    """Monte-Carlo P(target reachable) vs P(neg reachable) under edge posteriors.

    Returns (score, p_correct): score is 1/0/0.5 as in bfs_decision; p_correct is the
    reasoner's probability for the correct option (for calibration).
    ``power``: if the confidences were distorted by c**power, the reasoner reads them
    as given (it does not know about the distortion).
    """
    rng = rng or np.random.default_rng(0)
    post = edge_posteriors(r)
    n = r["num_nodes"]
    A = rng.random((samples, n, n)) < post[None]
    reach = np.zeros((samples, n), dtype=bool)
    reach[:, r["root"]] = True
    for _ in range(n):
        new = reach | np.einsum("si,sij->sj", reach.astype(np.int32), A.astype(np.int32)).astype(bool)
        if (new == reach).all():
            break
        reach = new
    pt, pn = reach[:, r["target"]].mean(), reach[:, r["neg"]].mean()
    # P(answer = target) = P(target reach & not neg) + 0.5 * P(tie)
    both = (reach[:, r["target"]] == reach[:, r["neg"]]).mean()
    p_target = (reach[:, r["target"]] & ~reach[:, r["neg"]]).mean() + 0.5 * both
    score = 1.0 if p_target > 0.5 else 0.0 if p_target < 0.5 else 0.5
    return score, float(p_target)


def constrained_decision(r: dict[str, Any], samples: int = 20000, generator=None,
                         min_accepted: int = 20) -> tuple[float | None, int]:
    """Structure-aware reference: rejection sampling under known dataset regularities.

    Samples graphs from the independent edge posteriors (:func:`edge_posteriors`),
    with edges into the root and out of either option removed (the root has no parents
    and both options are sinks in every generated graph), and keeps only samples that are
    acyclic, give both options the same in-degree, and make exactly one option reachable
    from the root -- all properties every generated example has. The answer is the option
    reachable in most accepted samples. Returns (score in {0, 0.5, 1} or None when fewer
    than ``min_accepted`` samples survive, number accepted). Uses the generator's
    constraints but not its layer structure or parent-count law, so it is a stronger
    reference than :func:`prob_decision`, not the exact Bayes optimum.
    """
    import torch
    n = r["num_nodes"]
    root, t, g = r["root"], r["target"], r["neg"]
    post = torch.tensor(edge_posteriors(r), dtype=torch.float32)
    post[:, root] = 0
    post[t, :] = 0
    post[g, :] = 0
    A = (torch.rand((samples, n, n), generator=generator) < post).float()
    C = ((torch.eye(n).expand(samples, n, n) + A) > 0).float()
    for _ in range(5):                                     # closure for n <= 32
        C = (torch.bmm(C, C) > 0).float()
    cyclic = (torch.bmm(A, C).diagonal(dim1=1, dim2=2) > 0).any(1)
    indeg = A.sum(1)
    rt, rg = C[:, root, t] > 0, C[:, root, g] > 0
    ok = (~cyclic) & (indeg[:, t] == indeg[:, g]) & (rt ^ rg)
    k = int(ok.sum())
    if k < min_accepted:
        return None, k
    p = float(rt[ok].float().mean())
    return (1.0 if p > 0.5 else 0.0 if p < 0.5 else 0.5), k
