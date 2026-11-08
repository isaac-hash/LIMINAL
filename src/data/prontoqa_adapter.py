"""ProntoQA & ProsQA → LIMINAL fact-tuple adapter.

ProntoQA (Saparov & He, 2022) generates First-Order-Logic deduction chains over
fictional ontologies.  Each example provides a set of rules and facts expressed
in controlled English, plus a True/False query.

ProsQA (Hao et al., 2024, from the Coconut repo) uses the same JSON schema but
poses queries over Directed Acyclic Graphs, requiring branching proof-search.

This adapter converts both datasets from their JSON schema into the LIMINAL
fact-tuple format:
    {"type": str, "entity": str, "key": str, "value": int, "op": str}

Encoding conventions
--------------------
Each FOL statement "X is a Y" or "Every X is a Y" is split into two facts:
  {"type": "entity",    "entity": X, "key": "is_a",   "value": 1, "op": "none"}
  {"type": "attribute", "entity": Y, "key": "concept", "value": 1, "op": "none"}

Each property "X is large/small/…" becomes:
  {"type": "attribute", "entity": X, "key": property, "value": 1, "op": "none"}

The query subject is encoded as a special "query" fact:
  {"type": "attribute", "entity": subject, "key": "query_prop", "value": 1, "op": "none"}

Ground truth: 1 = True, 0 = False.

Usage
-----
    from src.data.prontoqa_adapter import ProntoQAAdapter

    adapter = ProntoQAAdapter()

    # Load from the official generator's JSON output:
    records = adapter.load_from_json("path/to/prontoqa_test.json")

    # Or load the HuggingFace tasksource mirror (requires `datasets` library):
    records = adapter.load_from_huggingface(split="test", max_hops=3)

    # Or load ProsQA from the Coconut repo data/ directory:
    records = adapter.load_prosqa_from_json("path/to/prosqa_test.json")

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
# Regex patterns to parse the controlled-English sentences in ProntoQA/ProsQA
# ---------------------------------------------------------------------------
_IS_A_RE = re.compile(
    r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are)(?: a| an)? ([A-Za-z]+)\.",
    re.IGNORECASE,
)
_HAS_PROP_RE = re.compile(
    r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are) ([A-Za-z]+)\.",
    re.IGNORECASE,
)
_QUERY_RE = re.compile(
    r"^Is the ([A-Za-z]+) ([A-Za-z]+)\??$",
    re.IGNORECASE,
)
_NODE_EDGE_RE = re.compile(
    r"^([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)(?:\s*:\s*(.+))?$"
)


def _parse_statement(sentence: str) -> list[dict[str, Any]]:
    """Convert one controlled-English sentence to ≥1 LIMINAL fact dicts."""
    sentence = sentence.strip()
    facts: list[dict[str, Any]] = []

    # "X is a Y" / "Every X is a Y"
    m = _IS_A_RE.match(sentence)
    if m:
        subj, obj = m.group(1).lower(), m.group(2).lower()
        facts.append({"type": "entity",    "entity": subj, "key": "concept",  "value": 1, "op": "none"})
        facts.append({"type": "attribute", "entity": subj, "key": "is_a",     "value": 1, "op": "none"})
        facts.append({"type": "entity",    "entity": obj,  "key": "concept",  "value": 1, "op": "none"})
        facts.append({"type": "relation",  "entity": subj, "key": obj,        "value": 1, "op": "none"})
        return facts

    # "X is large" / "Every X is not small"
    m = _HAS_PROP_RE.match(sentence)
    if m:
        subj, prop = m.group(1).lower(), m.group(2).lower()
        facts.append({"type": "entity",    "entity": subj, "key": "concept",  "value": 1, "op": "none"})
        facts.append({"type": "attribute", "entity": subj, "key": prop,       "value": 1, "op": "none"})
        return facts

    # Directed edge for ProsQA: "A -> B" or "A -> B : label"
    m = _NODE_EDGE_RE.match(sentence)
    if m:
        src, dst = m.group(1).lower(), m.group(2).lower()
        label = (m.group(3) or "edge").strip().lower()
        facts.append({"type": "entity",   "entity": src,  "key": "node",  "value": 1, "op": "none"})
        facts.append({"type": "entity",   "entity": dst,  "key": "node",  "value": 1, "op": "none"})
        facts.append({"type": "relation", "entity": src,  "key": dst,     "value": 1, "op": label[:16]})
        return facts

    # Fallback: encode whole sentence as a single opaque attribute keyed by a
    # truncated hash so the vocabulary remains finite.
    token = re.sub(r"[^a-z0-9]", "_", sentence.lower())[:32]
    facts.append({"type": "attribute", "entity": "stmt", "key": token, "value": 1, "op": "none"})
    return facts


def _parse_query(query_text: str) -> dict[str, Any]:
    """Return a single query fact encoding the query subject and property."""
    query_text = query_text.strip().rstrip("?")
    m = _QUERY_RE.match(query_text)
    if m:
        subj = m.group(1).lower()
        prop = m.group(2).lower()
        return {"type": "attribute", "entity": subj, "key": "query_prop",
                "value": 1, "op": prop[:16]}
    # Fallback: opaque query token
    token = re.sub(r"[^a-z0-9]", "_", query_text.lower())[:32]
    return {"type": "attribute", "entity": "query", "key": token,
            "value": 1, "op": "none"}


# ---------------------------------------------------------------------------
# Adapter class
# ---------------------------------------------------------------------------
class ProntoQAAdapter:
    """Convert ProntoQA / ProsQA data to LIMINAL's internal fact-tuple format.

    The LIMINAL record schema produced by this adapter:
    {
        "id":           str,
        "task_family":  "prontoqa" | "prosqa",
        "ground_truth": int (1 = True, 0 = False),
        "difficulty":   {"num_hops": int, "dataset": str},
        "proof_trace":  list[str],   # original sentences for debugging
        "input_facts":  list[dict],  # LIMINAL-format facts
    }
    """

    TASK_PRONTOQA = "prontoqa"
    TASK_PROSQA   = "prosqa"

    # ------------------------------------------------------------------
    # JSON loaders (official generator output / Coconut repo data/)
    # ------------------------------------------------------------------

    def load_from_json(
        self,
        path: str | Path,
        max_hops: int | None = None,
        task_family: str = TASK_PRONTOQA,
        clean: bool = False,
    ) -> list[dict[str, Any]]:
        """Load ProntoQA examples from the official generator's JSON output.

        The official generator produces a dict keyed by example IDs, where
        each value has:
          - "question":    str (full problem text)
          - "answer":      "True" | "False"
          - "num_hops":    int  (depth label, present in some variants)
          - "chain":       list[str] (proof chain, present in some variants)

        Args:
            path:        Path to the JSON file (e.g. prontoqa_test.json).
            max_hops:    If set, only include examples with num_hops <= max_hops.
            task_family: Metadata label to attach (prontoqa or prosqa).

        Returns:
            List of LIMINAL record dicts.
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # The generator may output a dict {id: example} or a list of examples
        if isinstance(raw, dict):
            items = list(raw.items())
        else:
            items = [(str(i), ex) for i, ex in enumerate(raw)]

        records: list[dict[str, Any]] = []
        # Attempt to infer hop count from filename if not in dict (e.g., 2hop_... -> 2)
        fn_hops = None
        hop_match = re.search(r"(\d+)hop", path.name, re.IGNORECASE)
        if hop_match:
            fn_hops = int(hop_match.group(1))

        for ex_id, ex_entry in items:
            # Handle prompt-format generator files where test instance is inside "test_example"
            if isinstance(ex_entry, dict) and "test_example" in ex_entry:
                ex = ex_entry["test_example"]
            else:
                ex = ex_entry

            if task_family == self.TASK_PROSQA and "steps" in ex:
                num_hops = len(ex["steps"])
            else:
                num_hops = ex.get("num_hops", ex.get("depth", fn_hops))

            if max_hops is not None and num_hops is not None and num_hops > max_hops:
                continue

            facts, proof_trace = self._example_to_facts(ex, clean=clean)
            
            # Resolve ground truth label
            if task_family == self.TASK_PROSQA and "target" in ex and "idx_to_symbol" in ex:
                symbols = ex["idx_to_symbol"]
                target_idx = ex["target"]
                t_name = symbols[target_idx].lower() if isinstance(target_idx, int) else str(target_idx).lower()
                q = ex.get("question", "")
                m = re.search(r'Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?', q)
                if m:
                    root_name, opt0, opt1 = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
                    ground_truth = 0 if opt0 == t_name else 1
                    facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
                    facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
                    proof_trace.append(f"Query: Is {root_name} a {opt0} (0) or {opt1} (1)? Target={t_name}")
                else:
                    ground_truth = 0
            elif "answer" in ex:
                label_str = str(ex["answer"]).strip().lower()
                ground_truth = 1 if label_str in {"true", "1", "yes"} else 0
            elif "label" in ex:
                label_str = str(ex["label"]).strip().lower()
                ground_truth = 1 if label_str in {"true", "1", "yes"} else 0
            elif "chain_of_thought" in ex:
                # Valid deduction chain present -> 1
                ground_truth = 1
            else:
                ground_truth = 0

            records.append({
                "id":           str(ex_id),
                "task_family":  task_family,
                "ground_truth": ground_truth,
                "difficulty":   {"num_hops": num_hops, "dataset": task_family},
                "proof_trace":  proof_trace,
                "input_facts":  facts,
            })

        return records

    def load_prosqa_from_json(
        self,
        path: str | Path,
        max_hops: int | None = None,
        clean: bool = False,
    ) -> list[dict[str, Any]]:
        """Load ProsQA examples from the Coconut repo data/ directory.

        ProsQA JSON files use the same schema as ProntoQA with an additional
        "graph" key containing edge lists for the DAG structure.

        Args:
            path:     Path to the JSON file (e.g. data/prosqa_test.json).
            max_hops: If set, filter to examples with depth <= max_hops.
            clean:    If True, use deduplicated symbolic parsing without fallback keys.
        """
        return self.load_from_json(path, max_hops=max_hops,
                                   task_family=self.TASK_PROSQA,
                                   clean=clean)

    def load_prosqa_curriculum(
        self,
        path: str | Path,
        depth: int = 1,
        max_samples: int | None = None,
        seed: int = 42,
        bidirectional: bool = True,
        dag_filtered: bool = True,
    ) -> list[dict[str, Any]]:
        """Load ProsQA examples sliced to a specific hop depth curriculum stage.

        For each example with proof steps >= depth:
          - Extract intermediate target from steps[depth - 1].
          - Root entity: root of deduction.
          - Distractor: provably unreachable neg_target.
          - Options: balanced 50/50 across samples.
          - Subgraph filtering: isolates the forward DAG rooted at the question subject,
            filtering out disjoint distractor individuals while preserving the target proof.
          - Relation edges: injects bidirectional adjacency for slot-graph message passing.
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict):
            items = list(raw.items())
        else:
            items = [(str(i), ex) for i, ex in enumerate(raw)]

        records: list[dict[str, Any]] = []
        count = 0
        for ex_id, ex in items:
            steps = ex.get("steps", [])
            if len(steps) < depth:
                continue

            symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
            if not symbols:
                continue

            root_idx = ex.get("root", 0)
            neg_idx = ex.get("neg_target", 0)
            root_name = symbols[root_idx] if root_idx < len(symbols) else str(root_idx)
            neg_target_name = symbols[neg_idx] if neg_idx < len(symbols) else str(neg_idx)

            step_sent = steps[depth - 1]
            m_step = _IS_A_RE.match(step_sent)
            if m_step:
                target_name = m_step.group(2).lower()
            else:
                target_name = step_sent.split()[-1].rstrip(".").lower()

            context = ex.get("question", ex.get("context", ex.get("story", "")))
            if isinstance(context, list):
                raw_sentences = context
            elif isinstance(context, str):
                raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
            else:
                raw_sentences = []

            # Parse ontology statements
            parsed_stmts: list[tuple[str, str]] = []
            fwd_adj: dict[str, list[str]] = {}
            for sent in raw_sentences:
                if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE):
                    continue
                m = _IS_A_RE.match(sent)
                if m:
                    subj, obj = m.group(1).lower(), m.group(2).lower()
                    fwd_adj.setdefault(subj, []).append(obj)
                    parsed_stmts.append((subj, obj))

            if dag_filtered:
                # Forward reachability from root entity in the DAG
                visited = {root_name}
                q = [root_name]
                while q:
                    curr = q.pop(0)
                    for nbr in fwd_adj.get(curr, []):
                        if nbr not in visited:
                            visited.add(nbr)
                            q.append(nbr)
                relevant = visited | {neg_target_name}
            else:
                relevant = None

            facts: list[dict[str, Any]] = []
            seen = set()
            for subj, obj in parsed_stmts:
                if relevant is not None and (subj not in relevant or obj not in relevant):
                    continue
                stmt_facts = [
                    {"type": "entity",    "entity": subj, "key": "concept", "value": 1, "op": "none"},
                    {"type": "attribute", "entity": subj, "key": "is_a",    "value": 1, "op": "none"},
                    {"type": "entity",    "entity": obj,  "key": "concept", "value": 1, "op": "none"},
                    {"type": "relation",  "entity": subj, "key": obj,       "value": 1, "op": "none"},
                ]
                if bidirectional:
                    stmt_facts.append({"type": "relation", "entity": obj, "key": subj, "value": 1, "op": "none"})
                for f in stmt_facts:
                    f_tuple = (f["type"], f["entity"], f["key"], f["value"], f["op"])
                    if f_tuple not in seen:
                        seen.add(f_tuple)
                        facts.append(f)

            # Balanced 50/50 option order across all curriculum stages
            if count % 2 == 0:
                opt0, opt1 = target_name, neg_target_name
                ground_truth = 0
            else:
                opt0, opt1 = neg_target_name, target_name
                ground_truth = 1

            facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
            facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
            cur_trace = list(steps[:depth])
            cur_trace.append(f"Query: Is {root_name} a {opt0} (0) or {opt1} (1)? Target={target_name}")

            records.append({
                "id": f"{ex_id}_d{depth}",
                "task_family": self.TASK_PROSQA,
                "ground_truth": ground_truth,
                "difficulty": {"num_hops": depth, "dataset": self.TASK_PROSQA},
                "proof_trace": cur_trace,
                "input_facts": facts,
            })
            count += 1
            if max_samples is not None and count >= max_samples:
                break

        return records

    # ------------------------------------------------------------------
    # HuggingFace loader (tasksource/prontoqa mirror)
    # ------------------------------------------------------------------

    def load_from_huggingface(
        self,
        split: str = "test",
        max_hops: int | None = None,
        hf_dataset_id: str = "tasksource/prontoqa",
    ) -> list[dict[str, Any]]:
        """Load ProntoQA from the HuggingFace Hub mirror.

        Requires:  pip install datasets

        Args:
            split:          HuggingFace split name ("train", "validation", "test").
            max_hops:       Filter to at most this many hops, or None for all.
            hf_dataset_id:  HuggingFace dataset repo ID.

        Returns:
            List of LIMINAL record dicts.
        """
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The `datasets` library is required for HuggingFace loading. "
                "Install it with:  pip install datasets"
            ) from e

        hf_ds = load_dataset(hf_dataset_id, split=split, trust_remote_code=True)
        records: list[dict[str, Any]] = []

        for i, ex in enumerate(hf_ds):
            num_hops = ex.get("num_hops", ex.get("n_hops", None))
            if max_hops is not None and num_hops is not None and num_hops > max_hops:
                continue

            facts, proof_trace = self._example_to_facts(ex, clean=clean)
            label_str = str(ex.get("answer", ex.get("label", "False"))).strip().lower()
            ground_truth = 1 if label_str in {"true", "1", "yes"} else 0

            records.append({
                "id":           f"hf_{split}_{i:06d}",
                "task_family":  self.TASK_PRONTOQA,
                "ground_truth": ground_truth,
                "difficulty":   {"num_hops": num_hops, "dataset": hf_dataset_id},
                "proof_trace":  proof_trace,
                "input_facts":  facts,
            })

        return records

    # ------------------------------------------------------------------
    # Internal conversion helpers
    # ------------------------------------------------------------------

    def _example_to_facts(
        self, ex: dict[str, Any], clean: bool = False
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Extract and encode all sentences in one example to fact tuples.

        Returns:
            (facts, proof_trace) where proof_trace is the raw sentence list.
        """
        # ProsQA with explicit ontology symbols: use clean symbolic parsing when clean=True
        if clean and "idx_to_symbol" in ex:
            context = ex.get("question", ex.get("context", ex.get("story", "")))
            if isinstance(context, list):
                raw_sentences = context
            elif isinstance(context, str):
                raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
            else:
                raw_sentences = []

            facts: list[dict[str, Any]] = []
            proof_trace: list[str] = []
            seen = set()

            for sent in raw_sentences:
                if not sent:
                    continue
                # Skip the two-alternative question sentence to avoid vocabulary pollution
                if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE):
                    continue
                m = _IS_A_RE.match(sent)
                if m:
                    subj, obj = m.group(1).lower(), m.group(2).lower()
                    stmt_facts = [
                        {"type": "entity",    "entity": subj, "key": "concept", "value": 1, "op": "none"},
                        {"type": "attribute", "entity": subj, "key": "is_a",    "value": 1, "op": "none"},
                        {"type": "entity",    "entity": obj,  "key": "concept", "value": 1, "op": "none"},
                        {"type": "relation",  "entity": subj, "key": obj,       "value": 1, "op": "none"},
                    ]
                    proof_trace.append(sent)
                    for f in stmt_facts:
                        f_tuple = (f["type"], f["entity"], f["key"], f["value"], f["op"])
                        if f_tuple not in seen:
                            seen.add(f_tuple)
                            facts.append(f)
                else:
                    proof_trace.append(sent)
                    for f in _parse_statement(sent):
                        f_tuple = (f["type"], f["entity"], f["key"], f["value"], f["op"])
                        if f_tuple not in seen:
                            seen.add(f_tuple)
                            facts.append(f)

            return facts, proof_trace

        sentences: list[str] = []

        # Extract context/question text — field names vary by generator version
        context = ex.get("question", ex.get("context", ex.get("story", "")))
        if isinstance(context, list):
            sentences.extend(context)
        elif isinstance(context, str):
            # Split on period boundaries, handling edge-cases
            sentences.extend(
                s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()
            )

        # Explicit chain/proof field (present in some generator variants)
        for stmt in ex.get("chain", ex.get("proof", [])):
            if isinstance(stmt, str) and stmt.strip():
                sentences.append(stmt.strip())

        # Explicit graph edges (ProsQA)
        for edge in ex.get("graph", ex.get("edges", [])):
            if isinstance(edge, str):
                sentences.append(edge.strip())
            elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
                label = edge[2] if len(edge) > 2 else "edge"
                sentences.append(f"{edge[0]} -> {edge[1]} : {label}")

        # Query sentence (final question)
        query_text = ex.get("query", ex.get("target", ""))
        facts: list[dict[str, Any]] = []
        proof_trace: list[str] = []

        for sent in sentences:
            if not sent:
                continue
            proof_trace.append(sent)
            facts.extend(_parse_statement(sent))

        if query_text:
            proof_trace.append(str(query_text))
            facts.append(_parse_query(str(query_text)))

        return facts, proof_trace


# ---------------------------------------------------------------------------
# Convenience split-loading function
# ---------------------------------------------------------------------------

def load_prontoqa(
    data_dir: str | Path | None = None,
    split: str = "test",
    max_hops: int | None = None,
    use_huggingface: bool = True,
) -> list[dict[str, Any]]:
    """Top-level convenience wrapper for ProntoQA.

    Args:
        data_dir:        Directory containing prontoqa_*.json files.
                         Required if use_huggingface=False.
        split:           "train" | "val" | "test"
        max_hops:        Filter to at most this proof depth.
        use_huggingface: If True, download from HuggingFace Hub.

    Returns:
        List of LIMINAL record dicts ready for Vocabulary.build_from_records().
    """
    adapter = ProntoQAAdapter()
    if use_huggingface:
        hf_split = {"val": "validation"}.get(split, split)
        return adapter.load_from_huggingface(split=hf_split, max_hops=max_hops)
    if data_dir is None:
        raise ValueError("data_dir is required when use_huggingface=False")
    
    p = Path(data_dir)
    if p.is_file():
        return adapter.load_from_json(p, max_hops=max_hops)

    split_file = p / f"prontoqa_{split}.json"
    if split_file.exists():
        return adapter.load_from_json(split_file, max_hops=max_hops)

    # If pointing to generated_ood_data directory, load the canonical *hop_ProofsOnly_random_noadj.json splits
    canonical = sorted(p.glob("*hop_ProofsOnly_random_noadj.json"))
    if not canonical:
        canonical = sorted(p.glob("*ProofsOnly*.json"))
    if not canonical:
        canonical = sorted(p.glob("*.json"))

    if canonical:
        records: list[dict[str, Any]] = []
        for f in canonical:
            records.extend(adapter.load_from_json(f, max_hops=max_hops))
        return records

    raise FileNotFoundError(f"No ProntoQA JSON files found in {data_dir}")


def load_prosqa(
    data_dir: str | Path,
    split: str = "test",
    max_hops: int | None = None,
) -> list[dict[str, Any]]:
    """Top-level convenience wrapper for ProsQA (Coconut repo format).

    Args:
        data_dir:  Directory containing prosqa_*.json files (Coconut data/).
        split:     "train" | "val" | "test"
        max_hops:  Filter to at most this DAG depth.

    Returns:
        List of LIMINAL record dicts.
    """
    adapter = ProntoQAAdapter()
    path = Path(data_dir) / f"prosqa_{split}.json"
    if not path.exists():
        # Try without split suffix (some mirrors use a single file)
        path = Path(data_dir) / "prosqa.json"
    return adapter.load_prosqa_from_json(path, max_hops=max_hops)

