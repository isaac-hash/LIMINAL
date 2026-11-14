"""Leak-free loader for the official ProsQA splits (Coconut, Hao et al. 2024).

Why this module exists
----------------------
The legacy loader ``ProntoQAAdapter.load_prosqa_curriculum(dag_filtered=True)``
keeps only nodes reachable from the root plus the negative option, so the
negative option never occurs in any relation fact; the rule "pick the option
that appears in a relation" scores 100%.  It also routes concepts to slots via
``vocab_id % 16`` although ProsQA graphs have 14-28 nodes, so concepts collide.

This loader asks the question exactly as ProsQA does — "is <root> a <target>
or a <neg_target>?" over the *full* graph given in the JSON ``edges`` — with no
filtering and no depth slicing, and makes slot identity carry no information:

* every node of an example is renamed to a local token ``e{k}`` (``k <
  num_slots``) using a random permutation seeded from ``(seed, example index)``;
* :func:`build_official_vocab` registers ``e0 .. e{N-1}`` first, so
  ``vocab.entities[f"e{k}"] % N`` is a bijection onto ``range(N)`` and two nodes
  of the same example never share a slot;
* option order is a seeded shuffle of an exactly balanced label vector, and the
  non-query facts are shuffled per example;
* the JSON ``edges`` are cross-checked against the sentences of ``question``.

Record format matches ``ReasoningDataset`` / ``collate_reasoning_batch`` and the
query convention used by ``ReasoningModel._query_slots``.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from src.data.dataset import Vocabulary

TASK_PROSQA = "prosqa"
QUERY_KEYS = ("query_opt0", "query_opt1")
LOCAL_NAME_RE = re.compile(r"^e(\d+)$")

# "Every wumpus is a yimpus." / "Tom is a terpus." (one optional article).
_FACT_SENT_RE = re.compile(r"^(?:every\s+)?([a-z]+)\s+is\s+an?\s+([a-z]+)\.$", re.IGNORECASE)
# "Is Tom a lempus or scrompus?"
_QUESTION_RE = re.compile(r"^is\s+([a-z]+)\s+an?\s+([a-z]+)\s+or\s+(?:an?\s+)?([a-z]+)\?$", re.IGNORECASE)

# Seed mixing constant so (seed, idx) pairs never alias for realistic sizes.
_SEED_STRIDE = 1_000_003


class ProsQAConsistencyError(ValueError):
    """Raised when the JSON graph disagrees with the natural-language question."""


def local_name(k: int) -> str:
    """Return the local entity token for slot-candidate index ``k``."""
    return f"e{k}"


def split_name_from_path(path: str | Path) -> str:
    """Infer the split name (``train``/``valid``/``test``) from a ProsQA file name."""
    stem = Path(path).stem.lower()
    for name in ("train", "valid", "test"):
        if stem.endswith(name):
            return name
    return stem


def _example_rng(seed: int, index: int, stream: int) -> random.Random:
    """Deterministic per-example RNG, independent across ``stream`` purposes."""
    return random.Random((seed * _SEED_STRIDE + index) * 7 + stream)


def check_example_consistency(ex: dict[str, Any]) -> list[str]:
    """Compare JSON ``edges``/``root``/options with the sentences of ``question``.

    Returns a list of human-readable problems (empty when consistent).
    Comparison is case-insensitive and multiset-based (duplicate sentences or
    duplicate edges count as a mismatch).
    """
    problems: list[str] = []
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", ex["question"].strip()) if s.strip()]

    text_edges: list[tuple[str, str]] = []
    question_parts: tuple[str, str, str] | None = None
    for sent in sentences:
        m_q = _QUESTION_RE.match(sent)
        if m_q:
            question_parts = (m_q.group(1).lower(), m_q.group(2).lower(), m_q.group(3).lower())
            continue
        m = _FACT_SENT_RE.match(sent)
        if m:
            text_edges.append((m.group(1).lower(), m.group(2).lower()))
        else:
            problems.append(f"unparsed sentence: {sent!r}")

    json_edges = [(symbols[s], symbols[d]) for s, d in ex["edges"]]
    if sorted(text_edges) != sorted(json_edges):
        only_text = sorted(set(text_edges) - set(json_edges))
        only_json = sorted(set(json_edges) - set(text_edges))
        problems.append(
            f"edge mismatch: {len(text_edges)} text vs {len(json_edges)} json; "
            f"text-only={only_text[:3]} json-only={only_json[:3]}"
        )

    if question_parts is None:
        problems.append("no 'Is X a Y or Z?' question sentence found")
    else:
        q_root, q_a, q_b = question_parts
        if q_root != symbols[ex["root"]]:
            problems.append(f"question subject {q_root!r} != root {symbols[ex['root']]!r}")
        if {q_a, q_b} != {symbols[ex["target"]], symbols[ex["neg_target"]]}:
            problems.append("question options != {target, neg_target}")

    answer = ex.get("answer", "").strip().lower()
    expected = f"{symbols[ex['root']]} is a {symbols[ex['target']]}."
    if answer and answer not in (expected, expected.replace(" is a ", " is an ")):
        problems.append(f"answer {answer!r} does not name the target")
    return problems


def _build_facts(
    edges: list[tuple[str, str]], bidirectional: bool
) -> list[dict[str, Any]]:
    """Per-edge fact block, deduplicated, in edge order (shuffled later)."""
    facts: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for subj, obj in edges:
        block = [
            {"type": "entity", "entity": subj, "key": "concept", "value": 1, "op": "none"},
            {"type": "attribute", "entity": subj, "key": "is_a", "value": 1, "op": "none"},
            {"type": "entity", "entity": obj, "key": "concept", "value": 1, "op": "none"},
            {"type": "relation", "entity": subj, "key": obj, "value": 1, "op": "none"},
        ]
        if bidirectional:
            block.append({"type": "relation", "entity": obj, "key": subj, "value": 1, "op": "none"})
        for f in block:
            t = (f["type"], f["entity"], f["key"], f["value"], f["op"])
            if t not in seen:
                seen.add(t)
                facts.append(f)
    return facts


def load_prosqa_official(
    path: str | Path,
    num_slots: int = 32,
    seed: int = 0,
    max_samples: int | None = None,
    bidirectional: bool = True,
    *,
    strict_consistency: bool = True,
) -> list[dict[str, Any]]:
    """Load an official ProsQA split as leak-free LIMINAL records.

    Args:
        path: ``prosqa_{train,valid,test}.json``.
        num_slots: Number of latent slots; each example must have at most this
            many nodes (``ValueError`` otherwise).
        seed: Controls the per-example name permutation, option order and fact
            order.  Same seed -> identical records.
        max_samples: Keep only the first ``max_samples`` examples of the file.
        bidirectional: Also emit the reverse relation fact for every edge.
            NOTE: the reverse fact is indistinguishable from a forward fact, so
            with ``True`` edge direction is not recoverable from the facts.
        strict_consistency: Raise ``ProsQAConsistencyError`` if any example's
            JSON graph disagrees with its question text.  When False, the number
            of inconsistent examples is still recorded in each record's ``meta``.

    Returns:
        List of records ``{"id", "task_family", "ground_truth", "difficulty",
        "proof_trace", "input_facts", "meta"}``.  ``meta`` is never read by
        the model; it holds local names of root/target/neg_target/options and the
        source index for auditing.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of examples")
    if max_samples is not None:
        raw = raw[:max_samples]
    split = split_name_from_path(path)

    # Exactly balanced labels, assigned by a seeded shuffle (label != f(index)).
    n = len(raw)
    labels = [i % 2 for i in range(n)]
    random.Random(seed * _SEED_STRIDE + 17).shuffle(labels)

    inconsistent: list[tuple[int, list[str]]] = []
    records: list[dict[str, Any]] = []
    for idx, ex in enumerate(raw):
        problems = check_example_consistency(ex)
        if problems:
            inconsistent.append((idx, problems))

        num_nodes = len(ex["idx_to_symbol"])
        if num_nodes > num_slots:
            raise ValueError(
                f"{path.name}[{idx}] has {num_nodes} nodes > num_slots={num_slots}; "
                "nodes would collide in slots"
            )

        perm = list(range(num_slots))
        _example_rng(seed, idx, 0).shuffle(perm)
        names = [local_name(perm[node]) for node in range(num_nodes)]

        edges = [(names[s], names[d]) for s, d in ex["edges"]]
        facts = _build_facts(edges, bidirectional)
        _example_rng(seed, idx, 1).shuffle(facts)

        root, target, neg = names[ex["root"]], names[ex["target"]], names[ex["neg_target"]]
        label = labels[idx]
        opt0, opt1 = (target, neg) if label == 0 else (neg, target)
        facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": opt0})
        facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": opt1})

        records.append({
            "id": f"prosqa_{split}_{idx}",
            "task_family": TASK_PROSQA,
            "ground_truth": label,
            "difficulty": {"num_hops": len(ex["steps"]), "dataset": TASK_PROSQA},
            "proof_trace": list(ex["steps"]),
            "input_facts": facts,
            "meta": {
                "split": split,
                "source_index": idx,
                "num_nodes": num_nodes,
                "num_edges": len(ex["edges"]),
                "root": root,
                "target": target,
                "neg_target": neg,
                "options": [opt0, opt1],
                "bidirectional": bidirectional,
                "seed": seed,
            },
        })

    if inconsistent and strict_consistency:
        idx0, probs0 = inconsistent[0]
        raise ProsQAConsistencyError(
            f"{path.name}: {len(inconsistent)} examples whose edges disagree with the "
            f"question text (first: index {idx0}: {probs0[:2]})"
        )
    for r in records:
        r["meta"]["split_inconsistent_count"] = len(inconsistent)

    # 45-55% balance; for tiny odd n the exact split (|ones - n/2| = 0.5) is accepted.
    ones = sum(r["ground_truth"] for r in records)
    assert abs(ones - n / 2) <= max(0.05 * n, 0.5), f"label balance {ones}/{n} outside [0.45, 0.55]"
    return records


def count_inconsistent_examples(path: str | Path, max_samples: int | None = None) -> tuple[int, int, list[dict[str, Any]]]:
    """Return ``(n_inconsistent, n_total, first_problems)`` for a ProsQA file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if max_samples is not None:
        raw = raw[:max_samples]
    bad = []
    for idx, ex in enumerate(raw):
        p = check_example_consistency(ex)
        if p:
            bad.append({"index": idx, "problems": p})
    return len(bad), len(raw), bad[:5]


def _record_entity_tokens(record: dict[str, Any]) -> set[str]:
    """Every token that the model will interpret as a concept/slot name."""
    toks: set[str] = set()
    for f in record["input_facts"]:
        toks.add(f.get("name") or f["entity"])
        if f["type"] == "relation":
            toks.add(f["key"])
        if f["key"] in QUERY_KEYS:
            toks.add(f["op"])
    return toks


def build_official_vocab(records: list[dict[str, Any]], num_slots: int = 32) -> Vocabulary:
    """Build a vocabulary whose local names map bijectively onto the slots.

    ``e0 .. e{N-1}`` are registered first (entities, keys and ops), together
    with the fixed fact types / keys, so the vocabulary is independent of which
    records are passed and ``vocab.entities["e{k}"] % N`` covers ``range(N)``
    exactly once.  ``build_from_records`` is then run and must add nothing.

    Raises:
        AssertionError: on a non-local entity token, an out-of-range local
            name, a non-bijective slot map, or a token unknown to the schema.
    """
    vocab = Vocabulary()

    def _add(table: dict[str, int], inv: dict[int, str], token: str) -> None:
        if token not in table:
            table[token] = len(table)
            inv[table[token]] = token

    _add(vocab.fact_types, vocab.idx2fact_type, "relation")
    for key in ("concept", "is_a", *QUERY_KEYS):
        _add(vocab.keys, vocab.idx2key, key)
    for k in range(num_slots):
        name = local_name(k)
        _add(vocab.entities, vocab.idx2entity, name)
        _add(vocab.keys, vocab.idx2key, name)
        _add(vocab.ops, vocab.idx2op, name)

    sizes_before = (len(vocab.fact_types), len(vocab.entities), len(vocab.keys), len(vocab.ops))
    for r in records:
        for tok in _record_entity_tokens(r):
            m = LOCAL_NAME_RE.match(tok)
            assert m is not None, f"record {r.get('id')}: non-local entity token {tok!r}"
            assert int(m.group(1)) < num_slots, f"record {r.get('id')}: {tok!r} >= num_slots={num_slots}"
    vocab.build_from_records(records)
    sizes_after = (len(vocab.fact_types), len(vocab.entities), len(vocab.keys), len(vocab.ops))
    assert sizes_after == sizes_before, (
        f"records introduced tokens outside the official schema: {sizes_before} -> {sizes_after}"
    )

    slots = [vocab.entities[local_name(k)] % num_slots for k in range(num_slots)]
    assert sorted(slots) == list(range(num_slots)), "local names do not map bijectively onto slots"
    return vocab


def slot_of(vocab: Vocabulary, token: str, num_slots: int) -> int:
    """Slot index the model routes ``token`` to (``entity_id % num_slots``)."""
    return vocab.entities[token] % num_slots
