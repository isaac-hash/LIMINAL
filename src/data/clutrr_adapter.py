"""CLUTRR → LIMINAL fact-tuple adapter.

CLUTRR (Sinha et al., 2019) evaluates compositional relational reasoning via
kinship-chain inference.  Given a story about a fictional family, the model
must infer the implicit kinship relation between two named people by composing
a chain of stated relations.

Key evaluation design:
  - Training: chain length k = 2–3 hops
  - Testing:  chain length k = 2–10 hops  (length generalisation stress test)
  - Distractor variants add irrelevant family facts to test write-gate
    selectivity

Encoding conventions (LIMINAL fact-tuple format)
-------------------------------------------------
Each stated kinship edge  "Alice is Bob's mother"  →  two facts:
  {"type": "entity",   "entity": "alice", "key": "person",  "value": 1, "op": "none"}
  {"type": "relation", "entity": "alice", "key": "bob",     "value": 1, "op": "mother"}

The query  "What is the relation between Alice and Carol?"  →  one fact:
  {"type": "attribute", "entity": "alice", "key": "query_target", "value": 1,
   "op": "carol"}

Ground truth: integer index into the KINSHIP_RELATIONS vocabulary below.
The Vocabulary class automatically maps relation strings to indices; for
multi-class output set model.num_classes = len(KINSHIP_RELATIONS).

Usage
-----
    from src.data.clutrr_adapter import CLUTRRAdapter, load_clutrr

    # From HuggingFace (recommended):
    records = load_clutrr(split="test", min_hops=2, max_hops=5)

    # From local CSV files (CLUTRR/v1 downloaded manually):
    adapter = CLUTRRAdapter()
    records = adapter.load_from_csv("data/clutrr/", split="test", max_hops=5)

    from src.data.dataset import Vocabulary, ReasoningDataset
    vocab = Vocabulary()
    vocab.build_from_records(records)
    dataset = ReasoningDataset(records, vocab)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Kinship relation vocabulary (standard CLUTRR label set)
# ---------------------------------------------------------------------------
KINSHIP_RELATIONS: list[str] = [
    "daughter", "son", "mother", "father", "grandmother", "grandfather",
    "granddaughter", "grandson", "sister", "brother", "aunt", "uncle",
    "niece", "nephew", "wife", "husband", "mother-in-law", "father-in-law",
    "daughter-in-law", "son-in-law", "sister-in-law", "brother-in-law",
]
KINSHIP_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(KINSHIP_RELATIONS)}
IDX_TO_KINSHIP: dict[int, str] = {i: r for r, i in KINSHIP_TO_IDX.items()}

# Regex to extract simple "X is Y's [relation]" statements
_KINSHIP_RE = re.compile(
    r"([A-Z][a-z]+) is ([A-Z][a-z]+)['\u2019]s ([a-z\-]+)\b",
)
# Regex for "[X]'s [relation] is [Y]" alternative form
_ALT_KINSHIP_RE = re.compile(
    r"([A-Z][a-z]+)['\u2019]s ([a-z\-]+) is ([A-Z][a-z]+)\b",
)


def _parse_story(story: str) -> list[dict[str, Any]]:
    """Parse a CLUTRR story string into LIMINAL fact dicts.

    Tries both the primary and alternative kinship sentence patterns.
    Unknown / unparsed sentences are stored as opaque attribute facts so the
    model still receives the full information, just without structured parsing.
    """
    facts: list[dict[str, Any]] = []

    # Extract all named entities first (any capitalised word)
    entity_names = {m.lower() for m in re.findall(r"\b[A-Z][a-z]+\b", story)}
    for ent in entity_names:
        facts.append({"type": "entity", "entity": ent, "key": "person",
                      "value": 1, "op": "none"})

    # Primary pattern: "Alice is Bob's mother"
    for m in _KINSHIP_RE.finditer(story):
        subj = m.group(1).lower()
        obj  = m.group(2).lower()
        rel  = m.group(3).lower().replace("'s", "").strip()
        facts.append({"type": "relation", "entity": subj, "key": obj,
                      "value": 1, "op": rel[:16]})

    # Alternative pattern: "Alice's mother is Bob"
    for m in _ALT_KINSHIP_RE.finditer(story):
        subj = m.group(1).lower()
        rel  = m.group(2).lower().strip()
        obj  = m.group(3).lower()
        facts.append({"type": "relation", "entity": subj, "key": obj,
                      "value": 1, "op": rel[:16]})

    return facts


def _encode_query(
    query: str | None,
    entity1: str | None,
    entity2: str | None,
) -> dict[str, Any]:
    """Encode the query target pair as a single LIMINAL fact."""
    if entity1 and entity2:
        return {"type": "attribute", "entity": entity1.lower(),
                "key": "query_target", "value": 1, "op": entity2.lower()[:16]}
    if query:
        # Extract first two capitalised names from query text as fallback
        names = re.findall(r"\b[A-Z][a-z]+\b", query)
        if len(names) >= 2:
            return {"type": "attribute", "entity": names[0].lower(),
                    "key": "query_target", "value": 1, "op": names[1].lower()[:16]}
        token = re.sub(r"[^a-z0-9_]", "_", query.lower())[:32]
        return {"type": "attribute", "entity": "query", "key": token,
                "value": 1, "op": "none"}
    return {"type": "attribute", "entity": "query", "key": "target",
            "value": 1, "op": "none"}


class CLUTRRAdapter:
    """Convert CLUTRR data to LIMINAL's internal fact-tuple format.

    LIMINAL record schema produced by this adapter:
    {
        "id":           str,
        "task_family":  "clutrr",
        "ground_truth": int (index into KINSHIP_RELATIONS),
        "difficulty":   {"num_hops": int, "distractor": bool},
        "proof_trace":  list[str],   # raw story sentences for debugging
        "input_facts":  list[dict],  # LIMINAL-format facts
    }
    """

    TASK_FAMILY = "clutrr"

    # ------------------------------------------------------------------
    # HuggingFace loader (recommended)
    # ------------------------------------------------------------------

    def load_from_huggingface(
        self,
        split: str = "test",
        min_hops: int | None = None,
        max_hops: int | None = None,
        include_distractors: bool = True,
        hf_dataset_id: str = "CLUTRR/v1",
    ) -> list[dict[str, Any]]:
        """Load CLUTRR from the HuggingFace Hub.

        Requires:  pip install datasets

        Args:
            split:               "train" | "test" (CLUTRR/v1 has no validation split)
            min_hops:            Minimum chain length (inclusive).
            max_hops:            Maximum chain length (inclusive).
            include_distractors: Include distractor-fact variants (recommended).
            hf_dataset_id:       HuggingFace dataset repo ID.

        Returns:
            List of LIMINAL record dicts.
        """
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The `datasets` library is required. "
                "Install with:  pip install datasets"
            ) from e

        hf_ds = load_dataset(hf_dataset_id, split=split, trust_remote_code=True)
        records: list[dict[str, Any]] = []

        for i, ex in enumerate(hf_ds):
            num_hops = ex.get("k", ex.get("n_hops", ex.get("num_hops", None)))
            is_distractor = bool(ex.get("noise", ex.get("distractor", False)))

            if min_hops is not None and num_hops is not None and num_hops < min_hops:
                continue
            if max_hops is not None and num_hops is not None and num_hops > max_hops:
                continue
            if not include_distractors and is_distractor:
                continue

            record = self._example_to_record(ex, ex_id=f"hf_{split}_{i:06d}",
                                             num_hops=num_hops,
                                             is_distractor=is_distractor)
            if record is not None:
                records.append(record)

        return records

    # ------------------------------------------------------------------
    # CSV loader (local CLUTRR/v1 download)
    # ------------------------------------------------------------------

    def load_from_csv(
        self,
        data_dir: str | Path,
        split: str = "test",
        min_hops: int | None = None,
        max_hops: int | None = None,
    ) -> list[dict[str, Any]]:
        """Load CLUTRR from locally downloaded CSV files.

        CLUTRR/v1 CSVs are named e.g. ``data_89ks/`` with files like
        ``test_2.3.csv`` (chain length 2, 3 noise relations).

        Args:
            data_dir:  Root directory of the CLUTRR download.
            split:     "train" | "test"
            min_hops:  Minimum k.
            max_hops:  Maximum k.
        """
        import csv
        data_dir = Path(data_dir)
        records: list[dict[str, Any]] = []
        csv_files = list(data_dir.rglob(f"{split}*.csv"))

        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files matching '{split}*.csv' found in {data_dir}"
            )

        for csv_path in sorted(csv_files):
            # Infer hop count from filename (e.g. test_2.3.csv → k=2)
            k_match = re.search(r"[_\-](\d+)(?:\.\d+)?\.csv$", csv_path.name)
            k = int(k_match.group(1)) if k_match else None

            if min_hops is not None and k is not None and k < min_hops:
                continue
            if max_hops is not None and k is not None and k > max_hops:
                continue

            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row_i, row in enumerate(reader):
                    # Extract hop count k from task_name if present (e.g., 'task_1.4' -> k=4)
                    row_k = k
                    task_name = row.get("task_name", "")
                    if "." in task_name:
                        try:
                            row_k = int(task_name.split(".")[-1])
                        except ValueError:
                            pass

                    if min_hops is not None and row_k is not None and row_k < min_hops:
                        continue
                    if max_hops is not None and row_k is not None and row_k > max_hops:
                        continue

                    # Extract query entities if query is formatted as "('E1', 'E2')"
                    q_raw = row.get("query", "")
                    e1 = row.get("entity1", row.get("e1", ""))
                    e2 = row.get("entity2", row.get("e2", ""))
                    if not e1 and q_raw:
                        try:
                            import ast
                            parsed_q = ast.literal_eval(q_raw)
                            if isinstance(parsed_q, (tuple, list)) and len(parsed_q) >= 2:
                                e1, e2 = parsed_q[0], parsed_q[1]
                        except Exception:
                            pass

                    ex = {
                        "story": row.get("story", row.get("clean_story", row.get("context", ""))),
                        "query": q_raw,
                        "target": row.get("target_text", row.get("target", row.get("relation", ""))),
                        "entity1": e1,
                        "entity2": e2,
                        "proof_state": row.get("proof_state", ""),
                        "k": row_k,
                    }
                    record = self._example_to_record(
                        ex,
                        ex_id=f"{csv_path.stem}_{row_i:05d}",
                        num_hops=row_k,
                        is_distractor=False,
                    )
                    if record is not None:
                        records.append(record)

        return records

    # ------------------------------------------------------------------
    # Internal conversion
    # ------------------------------------------------------------------

    def _example_to_record(
        self,
        ex: dict[str, Any],
        ex_id: str,
        num_hops: int | None,
        is_distractor: bool,
    ) -> dict[str, Any] | None:
        """Convert one raw CLUTRR example to a LIMINAL record.

        Returns None if the relation label cannot be mapped.
        """
        story    = ex.get("story", ex.get("context", ""))
        query    = ex.get("query", "")
        entity1  = ex.get("entity1", ex.get("e1", ""))
        entity2  = ex.get("entity2", ex.get("e2", ""))
        relation = str(ex.get("target", ex.get("relation", ex.get("label", "")))).strip().lower()

        # Normalise common label variants
        relation = relation.replace("-in-law", "-in-law")  # identity; kept for clarity
        ground_truth = KINSHIP_TO_IDX.get(relation)
        if ground_truth is None:
            # Try stripping possessives and whitespace
            relation_clean = re.sub(r"[^a-z\-]", "", relation)
            ground_truth = KINSHIP_TO_IDX.get(relation_clean, None)
        if ground_truth is None:
            # Skip examples whose relation label is outside our vocabulary
            return None

        facts: list[dict[str, Any]] = []
        proof_state = ex.get("proof_state", "")
        if proof_state:
            try:
                import ast
                ps = ast.literal_eval(proof_state)
                # Parse subgoals from proof_state: [{('Jason', 'grandson', 'Lewis'): [('Jason', 'grandson', 'Scott'), ...]}]
                seen_edges = set()
                for item in ps:
                    if isinstance(item, dict):
                        for subgoals in item.values():
                            for edge in subgoals:
                                if isinstance(edge, (list, tuple)) and len(edge) >= 3:
                                    s, r, o = str(edge[0]).lower(), str(edge[1]).lower(), str(edge[2]).lower()
                                    if (s, r, o) not in seen_edges:
                                        seen_edges.add((s, r, o))
                                        facts.append({"type": "entity", "entity": s, "key": "person", "value": 1, "op": "none"})
                                        facts.append({"type": "entity", "entity": o, "key": "person", "value": 1, "op": "none"})
                                        facts.append({"type": "relation", "entity": s, "key": o, "value": 1, "op": r[:16]})
            except Exception:
                pass

        # Also parse story for any additional relational context
        story_facts = _parse_story(story)
        for sf in story_facts:
            if sf not in facts:
                facts.append(sf)

        facts.append(_encode_query(query, entity1, entity2))

        # Proof trace: story sentences
        proof_trace = [s.strip() for s in re.split(r"(?<=[.!?])\s+", story) if s.strip()]
        if query:
            proof_trace.append(query)

        return {
            "id":           ex_id,
            "task_family":  self.TASK_FAMILY,
            "ground_truth": ground_truth,
            "difficulty":   {"num_hops": num_hops, "distractor": is_distractor},
            "proof_trace":  proof_trace,
            "input_facts":  facts,
        }


# ---------------------------------------------------------------------------
# Convenience loaders
# ---------------------------------------------------------------------------

def load_clutrr(
    data_dir: str | Path | None = None,
    split: str = "test",
    min_hops: int | None = None,
    max_hops: int | None = None,
    include_distractors: bool = True,
    use_huggingface: bool = True,
) -> list[dict[str, Any]]:
    """Top-level convenience loader for CLUTRR.

    Args:
        data_dir:            Local directory for CSV files (use_huggingface=False).
        split:               "train" | "test"
        min_hops:            Minimum chain length.
        max_hops:            Maximum chain length.
        include_distractors: Include noisy distractor variants.
        use_huggingface:     Download from HuggingFace if True.

    Returns:
        List of LIMINAL record dicts.
    """
    adapter = CLUTRRAdapter()
    if use_huggingface:
        return adapter.load_from_huggingface(
            split=split,
            min_hops=min_hops,
            max_hops=max_hops,
            include_distractors=include_distractors,
        )
    if data_dir is None:
        raise ValueError("data_dir is required when use_huggingface=False")
    return adapter.load_from_csv(
        data_dir, split=split, min_hops=min_hops, max_hops=max_hops
    )

