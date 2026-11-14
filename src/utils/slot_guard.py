"""Slot-identity guards for entity-routed latent graph models.

The graph model routes every fact into latent slot ``entity_id % N`` and
resolves relation destinations / query options through the same mapping
(see ``ReasoningModel._build_relation_edges`` and ``ReasoningModel._query_slots``).
If two distinct entities of one example share a slot, their facts are summed
into one vector and the graph the model reasons over is silently wrong.

These checks are meant to run *before* training and abort the run on failure.
Each raises ``SlotGuardError`` (a ``ValueError``) with a message naming the
first offending tokens / records, and returns a small stats dict on success.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

SPECIAL_TOKENS = ("<PAD>", "<UNK>")


class SlotGuardError(ValueError):
    """Raised when a slot-identity invariant is violated."""


def _real_entities(vocab) -> dict[str, int]:
    return {tok: idx for tok, idx in vocab.entities.items() if tok not in SPECIAL_TOKENS}


def assert_slot_bijection(vocab, num_slots: int) -> dict[str, Any]:
    """Check that every (non-special) vocab entity maps to its own slot.

    Requires ``len(entities) <= num_slots`` and ``entity_id % num_slots`` to be
    injective over the real entity tokens.  With exactly ``num_slots`` entities
    the map is a bijection onto the slots.
    """
    if num_slots <= 0:
        raise SlotGuardError(f"num_slots must be positive, got {num_slots}")
    ents = _real_entities(vocab)
    if len(ents) > num_slots:
        raise SlotGuardError(
            f"Vocabulary has {len(ents)} entity tokens but only {num_slots} slots; "
            "entity_id % num_slots cannot be injective."
        )
    slot_owner: dict[int, str] = {}
    for tok, idx in ents.items():
        slot = idx % num_slots
        if slot in slot_owner:
            raise SlotGuardError(
                f"Slot collision in vocabulary: '{slot_owner[slot]}' and '{tok}' "
                f"both map to slot {slot} (num_slots={num_slots})."
            )
        slot_owner[slot] = tok
    return {
        "num_entities": len(ents),
        "num_slots": num_slots,
        "is_bijection": len(ents) == num_slots,
    }


def _record_concepts(record: dict[str, Any]) -> tuple[set[str], list[tuple[str, str]]]:
    """Return (concept names, [(role, name)]) referenced by a record.

    Concepts are: fact subjects (``name``/``entity``), relation destinations
    (``key`` of relation facts) and query options (``op`` of query_opt* facts).
    """
    names: set[str] = set()
    refs: list[tuple[str, str]] = []
    for fact in record.get("input_facts", []):
        subj = fact.get("name") or fact.get("entity")
        if subj:
            names.add(subj)
            refs.append(("subject", subj))
        if fact.get("type") == "relation" and fact.get("key"):
            names.add(fact["key"])
            refs.append(("relation_dst", fact["key"]))
        if str(fact.get("key", "")).startswith("query_opt") and fact.get("op"):
            names.add(fact["op"])
            refs.append(("query_option", fact["op"]))
    return names, refs


def assert_no_slot_collisions(
    records: Iterable[dict[str, Any]], vocab, num_slots: int
) -> dict[str, Any]:
    """Check, per example, that distinct concepts occupy distinct slots.

    Also fails if a referenced concept is missing from ``vocab.entities``
    (it would be encoded as ``<UNK>`` and routed into the UNK slot, or dropped
    from the relation-edge / query lookup tables).
    """
    n_records = 0
    max_concepts = 0
    for record in records:
        n_records += 1
        names, refs = _record_concepts(record)
        rid = record.get("id", n_records - 1)
        slot_owner: dict[int, str] = {}
        for role, name in refs:
            if name not in vocab.entities or name in SPECIAL_TOKENS:
                raise SlotGuardError(
                    f"Record {rid!r}: {role} '{name}' is not a vocabulary entity "
                    "(would be encoded as <UNK> / have no slot)."
                )
            # Relation destinations are looked up via vocab.keys (key_to_slot)
            # and query options via vocab.ops (op_to_slot); a missing token
            # becomes <UNK> and the edge / option silently drops to slot -1/0.
            if role == "relation_dst" and name not in vocab.keys:
                raise SlotGuardError(
                    f"Record {rid!r}: relation destination '{name}' is not in vocab.keys "
                    "(edge would be dropped from E_0)."
                )
            if role == "query_option" and name not in vocab.ops:
                raise SlotGuardError(
                    f"Record {rid!r}: query option '{name}' is not in vocab.ops "
                    "(option would resolve to slot 0)."
                )
        for name in sorted(names):
            slot = vocab.entities[name] % num_slots
            if slot in slot_owner and slot_owner[slot] != name:
                raise SlotGuardError(
                    f"Record {rid!r}: entities '{slot_owner[slot]}' and '{name}' "
                    f"collide in slot {slot} (num_slots={num_slots})."
                )
            slot_owner[slot] = name
        max_concepts = max(max_concepts, len(names))
    if n_records == 0:
        raise SlotGuardError("assert_no_slot_collisions received no records.")
    return {"num_records": n_records, "max_concepts_per_record": max_concepts}


def _expected_query(record: dict[str, Any]) -> tuple[str, str, str]:
    root = opt0 = opt1 = None
    for fact in record.get("input_facts", []):
        key = fact.get("key")
        if key == "query_opt0":
            root = fact.get("name") or fact.get("entity")
            opt0 = fact.get("op")
        elif key == "query_opt1":
            opt1 = fact.get("op")
    if root is None or opt0 is None or opt1 is None:
        raise SlotGuardError(
            f"Record {record.get('id')!r} lacks query_opt0/query_opt1 facts; "
            "the model would silently fall back to slot 0."
        )
    return root, opt0, opt1


@torch.no_grad()
def assert_query_slots(model, batch: dict[str, Any], records: list[dict[str, Any]], vocab) -> dict[str, Any]:
    """Check ``model._query_slots`` resolves root / option slots as expected.

    ``records`` must be the records that produced ``batch`` in the same order.
    ``vocab`` is the Vocabulary the batch was encoded with (the model does not
    keep a reference to it).
    """
    if vocab is None:
        raise SlotGuardError("assert_query_slots requires the vocabulary used to encode the batch.")
    num_slots = model.config.latent_slots
    facts = batch["facts"]
    mask = batch["fact_mask"]
    if facts.shape[0] != len(records):
        raise SlotGuardError(
            f"Batch size {facts.shape[0]} does not match {len(records)} records."
        )
    root_s, o0_s, o1_s = model._query_slots(facts, mask)
    for i, record in enumerate(records):
        root, opt0, opt1 = _expected_query(record)
        expected = tuple(vocab.entities[n] % num_slots for n in (root, opt0, opt1))
        got = (int(root_s[i]), int(o0_s[i]), int(o1_s[i]))
        if got != expected:
            raise SlotGuardError(
                f"Record {record.get('id')!r}: model._query_slots gave {got}, "
                f"expected {expected} for (root={root}, opt0={opt0}, opt1={opt1})."
            )
        if len(set(expected)) != 3:
            raise SlotGuardError(
                f"Record {record.get('id')!r}: root/option slots are not distinct: {expected}."
            )
    return {"num_checked": len(records)}
