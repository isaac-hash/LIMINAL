"""Evaluation harness and leakage probes for the official ProsQA splits.

* :func:`evaluate_official` — accuracy, bootstrap CI, balanced accuracy and a
  per-hop breakdown for any model whose ``forward(facts, fact_mask)`` returns
  ``(logits, info)``.  Refuses the test split unless ``allow_test=True``.
* :func:`run_leakage_probes` — trivial heuristics that read only the facts
  given to the model.  Each must score within the binomial 95% band around 50%;
  anything outside is flagged.
* :func:`bfs_oracle` — graph search over the relation facts (sanity check that
  the facts determine the answer).

Probes score ties (heuristic cannot separate the two options) as 0.5, i.e. the
expected accuracy of a coin flip, and report the tie rate separately.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ReasoningDataset, Vocabulary, collate_reasoning_batch
from src.data.prosqa_official import LOCAL_NAME_RE, QUERY_KEYS

HOPS = (3, 4, 5, 6)
Z95 = 1.959963984540054


class TestSplitAccessError(RuntimeError):
    """Raised when the test split is evaluated without explicit permission."""

    __test__ = False  # not a pytest test class


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_ci(k: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (``k`` may be fractional)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def chance_band(n: int, z: float = Z95) -> tuple[float, float]:
    """95% acceptance band for the accuracy of a coin flip on ``n`` examples."""
    if n == 0:
        return (0.0, 1.0)
    half = z * math.sqrt(0.25 / n)
    return (0.5 - half, 0.5 + half)


def bootstrap_ci(correct: np.ndarray, n_resamples: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of ``correct`` (fixed seed)."""
    n = len(correct)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = correct[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def _guard_split(records: list[dict[str, Any]], split_name: str, allow_test: bool) -> None:
    """Refuse test-set evaluation unless explicitly allowed."""
    if allow_test:
        return
    if split_name == "test":
        raise TestSplitAccessError(
            "evaluate_official(split_name='test') requires allow_test=True; "
            "do not use the test split for model selection."
        )
    if any(r.get("meta", {}).get("split") == "test" or str(r.get("id", "")).startswith("prosqa_test_")
           for r in records):
        raise TestSplitAccessError(
            f"records come from the test split but split_name={split_name!r}; "
            "pass split_name='test', allow_test=True to evaluate them."
        )


def _predict(logits: torch.Tensor) -> torch.Tensor:
    """Class predictions from ``[B, C]`` (argmax) or ``[B]``/``[B, 1]`` (sign) logits."""
    if logits.dim() == 2 and logits.shape[1] > 1:
        return logits.argmax(dim=1)
    return (logits.reshape(-1) > 0).long()


def _summary(correct: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, Any]:
    """Accuracy, bootstrap CI and balanced accuracy for one subset."""
    n = int(len(correct))
    if n == 0:
        return {"acc": None, "n": 0, "ci95": [None, None], "balanced_acc": None}
    lo, hi = bootstrap_ci(correct, seed=seed)
    recalls = [float(correct[labels == c].mean()) for c in (0, 1) if (labels == c).any()]
    return {
        "acc": float(correct.mean()),
        "n": n,
        "ci95": [lo, hi],
        "balanced_acc": float(np.mean(recalls)) if recalls else None,
    }


def evaluate_official(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    vocab: Vocabulary,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    allow_test: bool = False,
    split_name: str = "valid",
) -> dict[str, Any]:
    """Evaluate ``model`` on official ProsQA records.

    Args:
        model: Module whose ``forward(facts, fact_mask)`` returns ``(logits, info)``
            (a bare logits tensor is also accepted).
        records: Output of ``load_prosqa_official``.
        vocab: Output of ``build_official_vocab``.
        device: Torch device.
        batch_size: Evaluation batch size.
        allow_test: Must be True to evaluate the test split.
        split_name: Name used in the report and for the test guard.

    Returns:
        ``{"split", "n", "accuracy", "ci95", "balanced_accuracy", "per_hop":
        {hop: {"acc", "n", "ci95", "balanced_acc"}}, "ids", "predictions",
        "labels"}``.  CIs are percentile bootstrap (1000 resamples, seed 0).

    Raises:
        TestSplitAccessError: test split without ``allow_test=True``.
    """
    _guard_split(records, split_name, allow_test)
    loader = DataLoader(
        ReasoningDataset(records, vocab),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_reasoning_batch,
    )
    was_training = model.training
    model.eval()
    preds: list[int] = []
    labels: list[int] = []
    ids: list[str] = []
    hops: list[int] = []
    nll_sum = 0.0
    try:
        with torch.no_grad():
            for batch in loader:
                out = model(batch["facts"].to(device), batch["fact_mask"].to(device))
                logits = out[0] if isinstance(out, (tuple, list)) else out
                preds.extend(_predict(logits).cpu().tolist())
                if logits.dim() == 2 and logits.shape[1] > 1:
                    nll_sum += float(torch.nn.functional.cross_entropy(
                        logits, batch["label"].to(logits.device), reduction="sum"))
                labels.extend(int(x) for x in batch["label"].tolist())
                for m in batch["metadata"]:
                    ids.append(m["id"])
                    hops.append(int(m["difficulty"].get("num_hops", -1)))
    finally:
        model.train(was_training)

    p = np.asarray(preds)
    y = np.asarray(labels)
    h = np.asarray(hops)
    correct = (p == y).astype(np.float64)
    overall = _summary(correct, y, seed=0)
    per_hop = {hop: _summary(correct[h == hop], y[h == hop], seed=0) for hop in HOPS}
    for hop in sorted(set(hops) - set(HOPS)):
        per_hop[int(hop)] = _summary(correct[h == hop], y[h == hop], seed=0)
    return {
        "split": split_name,
        "n": overall["n"],
        "accuracy": overall["acc"],
        "ci95": overall["ci95"],
        "balanced_accuracy": overall["balanced_acc"],
        "nll": nll_sum / max(1, len(labels)),
        "per_hop": per_hop,
        "ids": ids,
        "predictions": preds,
        "labels": labels,
    }


# ---------------------------------------------------------------------------
# Fact parsing for probes / oracle
# ---------------------------------------------------------------------------

def parse_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract the query and graph statistics from the facts only (no meta)."""
    root = None
    opts: list[str | None] = [None, None]
    relations: list[tuple[str, str]] = []
    has_is_a: set[str] = set()
    first_pos: dict[str, int] = {}
    total_mentions: Counter[str] = Counter()
    for pos, f in enumerate(record["input_facts"]):
        key = f["key"]
        if key in QUERY_KEYS:
            root = f["entity"]
            opts[QUERY_KEYS.index(key)] = f["op"]
            continue
        ent = f.get("name") or f["entity"]
        toks = [ent] + ([key] if f["type"] == "relation" else [])
        for t in toks:
            first_pos.setdefault(t, pos)
            total_mentions[t] += 1
        if f["type"] == "relation":
            relations.append((ent, key))
        if f["type"] == "attribute" and key == "is_a":
            has_is_a.add(ent)
    if root is None or opts[0] is None or opts[1] is None:
        raise ValueError(f"record {record.get('id')} lacks query facts")
    return {
        "root": root,
        "opts": opts,
        "relations": relations,
        "has_is_a": has_is_a,
        "first_pos": first_pos,
        "total_mentions": total_mentions,
    }


def _reachable(start: str, relations: list[tuple[str, str]], directed: bool) -> dict[str, int]:
    """BFS distances from ``start`` over relation facts."""
    adj: dict[str, list[str]] = {}
    for a, b in relations:
        adj.setdefault(a, []).append(b)
        if not directed:
            adj.setdefault(b, []).append(a)
    dist = {start: 0}
    q = deque([start])
    while q:
        x = q.popleft()
        for y in adj.get(x, []):
            if y not in dist:
                dist[y] = dist[x] + 1
                q.append(y)
    return dist


# A heuristic returns a score per option; the probe picks the option with the
# larger score (ties -> 0.5 credit).
Heuristic = Callable[[dict[str, Any], str], float]


def _local_index(tok: str) -> float:
    m = LOCAL_NAME_RE.match(tok)
    return float(m.group(1)) if m else float("nan")


PROBES: dict[str, Heuristic] = {
    "option_in_relation": lambda p, o: float(any(o in r for r in p["relations"])),
    "option_in_degree": lambda p, o: float(sum(1 for _, b in p["relations"] if b == o)),
    "option_out_degree": lambda p, o: float(sum(1 for a, _ in p["relations"] if a == o)),
    "option_total_fact_count": lambda p, o: float(p["total_mentions"][o]),
    "option_has_is_a": lambda p, o: float(o in p["has_is_a"]),
    "option_earlier_in_fact_list": lambda p, o: -float(p["first_pos"].get(o, 10**9)),
    "option_larger_local_index": lambda p, o: _local_index(o),
}


def _score_pair(s0: float, s1: float, label: int) -> tuple[float, bool]:
    """Credit for picking the larger-scoring option; (0.5, True) on a tie."""
    if s0 == s1 or (math.isnan(s0) and math.isnan(s1)):
        return 0.5, True
    pred = 0 if s0 > s1 else 1
    return float(pred == label), False


def _probe_result(credits: list[float], ties: int, informational: bool = False) -> dict[str, Any]:
    n = len(credits)
    k = float(sum(credits))
    acc = k / n if n else float("nan")
    band = chance_band(n)
    within = band[0] <= acc <= band[1]
    return {
        "acc": acc,
        "n": n,
        "ci95_wilson": list(wilson_ci(k, n)),
        "chance_band95": list(band),
        "tie_rate": ties / n if n else float("nan"),
        "within_chance_band": bool(within),
        "flagged": (not within) and not informational,
        "informational": informational,
    }


def run_leakage_probes(
    records: list[dict[str, Any]],
    majority_reference: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run every non-oracle leakage probe on ``records`` (facts only).

    Args:
        records: Records to probe.
        majority_reference: Records whose majority label defines the constant
            predictor (normally the train split); defaults to ``records``.

    Returns:
        ``{probe_name: {"acc", "n", "ci95_wilson", "chance_band95", "tie_rate",
        "within_chance_band", "flagged", "informational"}}``.  Probes marked
        ``informational`` are structural reasoning shortcuts reported for
        context and are not part of the leak check.
    """
    parsed = [parse_record(r) for r in records]
    labels = [int(r["ground_truth"]) for r in records]
    out: dict[str, dict[str, Any]] = {}

    ref = majority_reference if majority_reference is not None else records
    ref_counts = Counter(int(r["ground_truth"]) for r in ref)
    majority = max((0, 1), key=lambda c: (ref_counts[c], -c))
    out["majority_class"] = _probe_result([float(y == majority) for y in labels], 0)
    out["majority_class"]["majority_label"] = majority

    for name, h in PROBES.items():
        credits, ties = [], 0
        for p, y in zip(parsed, labels):
            c, t = _score_pair(h(p, p["opts"][0]), h(p, p["opts"][1]), y)
            credits.append(c)
            ties += t
        out[name] = _probe_result(credits, ties)

    # Informational: fact-list position restricted to examples where both
    # options have the same number of mentions.  Separates a genuine ordering
    # leak from the mechanical effect "more mentions -> earlier first mention".
    credits, ties = [], 0
    for p, y in zip(parsed, labels):
        o0, o1 = p["opts"]
        if p["total_mentions"][o0] != p["total_mentions"][o1]:
            continue
        c, t = _score_pair(-p["first_pos"].get(o0, 10**9), -p["first_pos"].get(o1, 10**9), y)
        credits.append(c)
        ties += t
    out["position_given_equal_mentions"] = _probe_result(credits, ties)

    # Informational: pick the option closer to the root when edges are treated
    # as undirected (what a direction-blind graph model could exploit).
    credits, ties = [], 0
    for p, y in zip(parsed, labels):
        dist = _reachable(p["root"], p["relations"], directed=False)
        s = [-float(dist.get(o, 10**6)) for o in p["opts"]]
        c, t = _score_pair(s[0], s[1], y)
        credits.append(c)
        ties += t
    out["undirected_closer_to_root"] = _probe_result(credits, ties, informational=True)
    return out


def bfs_oracle(
    records: list[dict[str, Any]], directed: bool = True, orient_with_is_a: bool = False
) -> dict[str, Any]:
    """Answer each query by BFS from the root over the relation facts.

    With ``directed=True`` the facts are searched as ``entity -> key`` edges.
    If the records were built with reverse relations (``bidirectional=True``)
    the reverse facts are indistinguishable from forward ones, so the directed
    search degenerates to undirected reachability and is expected to be
    ambiguous on many examples; build with ``bidirectional=False`` for the
    100% sanity check.

    ``orient_with_is_a=True`` drops a relation ``a -> b`` when ``b`` has an
    ``is_a`` attribute (an outgoing edge) and ``a`` does not: only nodes with
    outgoing edges can be edge sources, so such a fact must be a reverse fact.
    Edges between two ``is_a`` nodes stay ambiguous.  This measures how much
    direction a model could still recover from bidirectional facts.

    Returns accuracy (ties = 0.5), the count of examples where both or neither
    option is reachable, and the number of strict errors.
    """
    credits: list[float] = []
    ambiguous = 0
    errors = 0
    for r in records:
        p = parse_record(r)
        rels = p["relations"]
        if orient_with_is_a:
            isa = p["has_is_a"]
            rels = [(a, b) for a, b in rels if not (b in isa and a not in isa)]
        reach = _reachable(p["root"], rels, directed=directed)
        s0, s1 = float(p["opts"][0] in reach), float(p["opts"][1] in reach)
        c, tie = _score_pair(s0, s1, int(r["ground_truth"]))
        credits.append(c)
        ambiguous += tie
        errors += (not tie) and c == 0.0
    n = len(credits)
    return {
        "acc": float(np.mean(credits)) if n else float("nan"),
        "n": n,
        "ambiguous": ambiguous,
        "strict_errors": errors,
        "directed": directed,
        "orient_with_is_a": orient_with_is_a,
    }


# ---------------------------------------------------------------------------
# Slot-routing check against a real ReasoningModel
# ---------------------------------------------------------------------------

def check_query_slots(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    vocab: Vocabulary,
    num_slots: int,
) -> dict[str, Any]:
    """Push one batch through ``model`` and compare its slot resolution with ours.

    Checks, per example:
      * ``model._query_slots`` returns the slots of (root, opt0, opt1) computed
        from ``vocab.entities[token] % num_slots``;
      * the encoder's slot-occupancy mask marks exactly the example's nodes;
      * no two nodes of the example share a slot.

    Returns counts of matches and the first few mismatches.
    """
    batch = collate_reasoning_batch([ReasoningDataset(records, vocab)[i] for i in range(len(records))])
    facts, mask = batch["facts"], batch["fact_mask"]
    model.eval()
    with torch.no_grad():
        root_s, o0_s, o1_s = model._query_slots(facts, mask)
        _, slot_mask = model.encoder(facts, mask, return_slot_mask=True)
        logits, _ = model(facts, mask)

    def slot(tok: str) -> int:
        return vocab.entities[tok] % num_slots

    query_ok = occupancy_ok = distinct_ok = 0
    mismatches: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        p = parse_record(r)
        expected = (slot(p["root"]), slot(p["opts"][0]), slot(p["opts"][1]))
        got = (int(root_s[i]), int(o0_s[i]), int(o1_s[i]))
        query_ok += expected == got
        nodes = {f.get("name") or f["entity"] for f in r["input_facts"]}
        node_slots = {slot(t) for t in nodes}
        distinct_ok += len(node_slots) == len(nodes)
        occupied = {int(j) for j in torch.nonzero(slot_mask[i] > 0).flatten().tolist()}
        occupancy_ok += occupied == node_slots
        if expected != got and len(mismatches) < 5:
            mismatches.append({"id": r["id"], "expected": expected, "got": got})
    n = len(records)
    return {
        "n": n,
        "query_slots_match": query_ok,
        "occupied_slots_match_nodes": occupancy_ok,
        "nodes_in_distinct_slots": distinct_ok,
        "logits_shape": list(logits.shape),
        "mismatches": mismatches,
        "all_ok": query_ok == n and occupancy_ok == n and distinct_ok == n,
    }
