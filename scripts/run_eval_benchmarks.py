"""Evaluation runner for the new benchmark suite.

Runs the five workspace ablation conditions across ProntoQA, ProsQA, and CLUTRR
and writes the four diagnostic curves defined in evalution_strategy.md.

Ablation conditions
-------------------
A  internal_only   — external workspace disabled entirely
B  always_on       — write+read always active (no learned gate)
C  read_only       — write disabled, read always active
D  write_only      — write always active, read disabled
E  learned         — full LIMINAL with learned Gumbel-softmax write gate

Usage
-----
    # Run ablation A & E on ProntoQA hops 1-5, from HuggingFace:
    python scripts/run_eval_benchmarks.py \\
        --dataset prontoqa \\
        --conditions A E \\
        --max_hops 5 \\
        --checkpoint results/fair_hard_n8_lam001 \\
        --out results/eval_prontoqa/

    # Run all conditions on CLUTRR hops 2-10:
    python scripts/run_eval_benchmarks.py \\
        --dataset clutrr \\
        --conditions A B C D E \\
        --min_hops 2 --max_hops 10 \\
        --checkpoint results/fair_hard_n8_lam001 \\
        --out results/eval_clutrr/

    # ProsQA from local Coconut repo clone:
    python scripts/run_eval_benchmarks.py \\
        --dataset prosqa \\
        --data_dir path/to/coconut/data \\
        --conditions A E \\
        --checkpoint results/fair_hard_n8_lam001 \\
        --out results/eval_prosqa/
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import torch

# LIMINAL imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import load_prontoqa, load_prosqa
from src.data.clutrr_adapter import load_clutrr, KINSHIP_RELATIONS
from src.models.sequential_model import SequentialReasoningModel
from src.utils.checkpoint import load_checkpoint
from src.utils.config import (
    Config, ExternalConfig, load_config, set_seed
)
from src.utils.device import get_device

torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Ablation condition definitions
# ---------------------------------------------------------------------------
ABLATION_CONDITIONS: dict[str, dict[str, Any]] = {
    "A": {
        "label":       "internal_only",
        "description": "External workspace disabled entirely. Upper bound for pure internal representation.",
        "external_overrides": {
            "enabled":      False,
        },
    },
    "B": {
        "label":       "always_on",
        "description": "Write+read always active, no learned gate (top-K heuristic).",
        "external_overrides": {
            "enabled":      True,
            "learned_gate": False,
            "read_gate":    True,
        },
    },
    "C": {
        "label":       "read_only",
        "description": "Write disabled; read always active. Tests read interface in isolation.",
        "external_overrides": {
            "enabled":      True,
            "learned_gate": False,
            "write_top_k":  0,   # zero writes → workspace stays at init (zeros)
            "read_gate":    True,
        },
    },
    "D": {
        "label":       "write_only",
        "description": "Write always active; read disabled. Tests write interface in isolation.",
        "external_overrides": {
            "enabled":      True,
            "learned_gate": False,
            "read_gate":    False,
        },
    },
    "E": {
        "label":       "learned",
        "description": "Full LIMINAL: learned Gumbel-softmax write gate + gated read.",
        "external_overrides": {
            "enabled":      True,
            "learned_gate": True,
            "read_gate":    True,
        },
    },
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class ConditionResult:
    condition:    str          # A-E
    label:        str
    dataset:      str
    split:        str
    hop_depth:    int | None   # None = all hops pooled
    n_examples:   int
    accuracy:     float        # exact-match accuracy [0, 1]
    n_correct:    int
    num_classes:  int


@dataclass
class EvalResults:
    dataset:    str
    checkpoint: str
    per_condition: list[ConditionResult] = field(default_factory=list)

    def as_curve(self, condition: str, x_field: str = "hop_depth") -> dict[str, list]:
        """Return (x_values, accuracy_values) for plotting.

        Args:
            condition: One of "A"-"E".
            x_field:   Field to use as x-axis ("hop_depth").
        """
        rows = [r for r in self.per_condition
                if r.condition == condition and getattr(r, x_field) is not None]
        rows = sorted(rows, key=lambda r: getattr(r, x_field))
        return {
            "x":   [getattr(r, x_field) for r in rows],
            "acc": [r.accuracy for r in rows],
            "n":   [r.n_examples for r in rows],
        }


# ---------------------------------------------------------------------------
# Config patching for each ablation condition
# ---------------------------------------------------------------------------
def _patch_config(base_config: Config, condition_key: str) -> Config:
    """Return a new Config with external settings overridden for this condition."""
    overrides = ABLATION_CONDITIONS[condition_key]["external_overrides"]
    ext = base_config.external

    # Build a dict of the current ExternalConfig, apply overrides, rebuild
    ext_dict = {
        f.name: getattr(ext, f.name)
        for f in ext.__dataclass_fields__.values()
    }
    ext_dict.update(overrides)

    new_ext = ExternalConfig(**ext_dict)

    # Config is frozen — rebuild with the new ExternalConfig
    return Config(
        model=base_config.model,
        activity=base_config.activity,
        resolution=base_config.resolution,
        external=new_ext,
        persistence=base_config.persistence,
        data=base_config.data,
        training=base_config.training,
        seed=base_config.seed,
    )


# ---------------------------------------------------------------------------
# Model loader with condition patching
# ---------------------------------------------------------------------------
def _load_model_for_condition(
    checkpoint_dir: Path,
    config: Config,
    vocab: Vocabulary,
    condition_key: str,
    device: torch.device,
) -> SequentialReasoningModel:
    """Load checkpoint weights into a model configured for condition_key."""
    patched = _patch_config(config, condition_key)

    model = SequentialReasoningModel(
        config=patched.model,
        vocab=vocab,
        activity_config=patched.activity,
        resolution_config=patched.resolution,
        persistence_config=patched.persistence,
        external_config=patched.external if patched.external.enabled else None,
    ).to(device)

    # Load weights — use strict=False so condition-disabled sub-modules
    # gracefully skip missing or unexpected keys
    load_checkpoint(checkpoint_dir, model, strict=False)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def _evaluate_records(
    records: list[dict[str, Any]],
    model: SequentialReasoningModel,
    vocab: Vocabulary,
    batch_size: int,
    device: torch.device,
    num_classes: int,
) -> tuple[int, int]:
    """Run inference on records; return (n_correct, n_total)."""
    from torch.utils.data import DataLoader
    dataset = ReasoningDataset(records, vocab)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_reasoning_batch,
        num_workers=0,
    )

    n_correct = 0
    n_total   = 0

    for batch in loader:
        facts     = batch["facts"].to(device)         # [B, max_facts, 5]
        fact_mask = batch["fact_mask"].to(device)     # [B, max_facts]
        labels    = batch["label"].to(device)         # [B]

        # SequentialReasoningModel expects [B, turns, facts, 5].
        # Single-turn: unsqueeze turn dimension.
        facts_seq     = facts.unsqueeze(1)            # [B, 1, max_facts, 5]
        fact_mask_seq = fact_mask.unsqueeze(1)        # [B, 1, max_facts]
        turn_mask     = torch.ones((facts.shape[0], 1), device=device)

        logits, _ = model(facts_seq, fact_mask_seq, turn_mask)
        # logits: [B, 1, num_classes] → [B, num_classes]
        logits = logits[:, 0, :]

        preds = logits.argmax(dim=-1)                 # [B]
        # Labels may be long or float; cast to long for comparison
        labels_long = labels.long()
        n_correct += (preds == labels_long).sum().item()
        n_total   += labels_long.shape[0]

    return n_correct, n_total


# ---------------------------------------------------------------------------
# Per-hop evaluation (produces accuracy-vs-depth curves)
# ---------------------------------------------------------------------------
def _evaluate_by_hop(
    all_records: list[dict[str, Any]],
    model: SequentialReasoningModel,
    vocab: Vocabulary,
    config: Config,
    condition_key: str,
    dataset_name: str,
    split: str,
    device: torch.device,
) -> list[ConditionResult]:
    """Evaluate accuracy broken down by hop/proof depth."""
    # Group records by hop depth
    hop_groups: dict[int | None, list] = {}
    for r in all_records:
        diff = r.get("difficulty", {})
        k = diff.get("num_hops", diff.get("hop_depth", None))
        hop_groups.setdefault(k, []).append(r)

    results: list[ConditionResult] = []
    num_classes = config.model.num_classes

    for hop_val, records in sorted(hop_groups.items(), key=lambda x: (x[0] is None, x[0])):
        if not records:
            continue
        n_correct, n_total = _evaluate_records(
            records, model, vocab,
            batch_size=config.training.batch_size,
            device=device,
            num_classes=num_classes,
        )
        results.append(ConditionResult(
            condition=condition_key,
            label=ABLATION_CONDITIONS[condition_key]["label"],
            dataset=dataset_name,
            split=split,
            hop_depth=hop_val,
            n_examples=n_total,
            accuracy=n_correct / n_total if n_total > 0 else 0.0,
            n_correct=n_correct,
            num_classes=num_classes,
        ))

    return results


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def _load_dataset(
    dataset_name: str,
    split: str,
    data_dir: Path | None,
    min_hops: int | None,
    max_hops: int | None,
) -> list[dict[str, Any]]:
    name = dataset_name.lower()

    if name == "prontoqa":
        use_hf = data_dir is None
        return load_prontoqa(
            data_dir=data_dir,
            split=split,
            max_hops=max_hops,
            use_huggingface=use_hf,
        )
    if name == "prosqa":
        if data_dir is None:
            raise ValueError("--data_dir is required for ProsQA (Coconut repo data/ directory)")
        return load_prosqa(data_dir=data_dir, split=split, max_hops=max_hops)
    if name == "clutrr":
        use_hf = data_dir is None
        return load_clutrr(
            data_dir=data_dir,
            split=split,
            min_hops=min_hops,
            max_hops=max_hops,
            include_distractors=True,
            use_huggingface=use_hf,
        )
    raise ValueError(f"Unknown dataset: {dataset_name!r}. Choose from: prontoqa, prosqa, clutrr")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run workspace ablation evaluation on ProntoQA / ProsQA / CLUTRR."
    )
    parser.add_argument("--dataset",    required=True,
                        choices=["prontoqa", "prosqa", "clutrr"],
                        help="Which benchmark to evaluate on.")
    parser.add_argument("--split",      default="test",
                        help="Dataset split: train | val | test  (default: test)")
    parser.add_argument("--data_dir",   default=None,
                        help="Local data directory (required for ProsQA; "
                             "optional for others when using HuggingFace).")
    parser.add_argument("--conditions", nargs="+", default=["A", "E"],
                        choices=list(ABLATION_CONDITIONS.keys()),
                        help="Ablation conditions to run (default: A E).")
    parser.add_argument("--min_hops",   type=int, default=None,
                        help="Filter: minimum hop/proof depth.")
    parser.add_argument("--max_hops",   type=int, default=None,
                        help="Filter: maximum hop/proof depth.")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to LIMINAL checkpoint directory.")
    parser.add_argument("--config",     default=None,
                        help="Path to YAML config (defaults to <checkpoint>/config.yaml).")
    parser.add_argument("--out",        required=True,
                        help="Output directory for results JSON and curves.")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size override (default: from config).")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device       = get_device()
    checkpoint   = Path(args.checkpoint)
    out_dir      = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir     = Path(args.data_dir) if args.data_dir else None

    # Load config
    config_path = Path(args.config) if args.config else checkpoint / "config.yaml"
    if not config_path.exists():
        # Fall back to base config
        config_path = Path("configs/base.yaml")
    config = load_config(config_path)
    if args.batch_size:
        # Config is frozen — rebuild training section only
        from src.utils.config import TrainingConfig
        config = Config(
            model=config.model, activity=config.activity,
            resolution=config.resolution, external=config.external,
            persistence=config.persistence, data=config.data,
            training=TrainingConfig(**{**{
                f: getattr(config.training, f)
                for f in config.training.__dataclass_fields__
            }, "batch_size": args.batch_size}),
            seed=config.seed,
        )

    print(f"\n{'='*60}")
    print(f"  LIMINAL Benchmark Evaluation")
    print(f"  Dataset:    {args.dataset.upper()}  (split={args.split})")
    print(f"  Conditions: {args.conditions}")
    print(f"  Checkpoint: {checkpoint}")
    print(f"  Hops:       {args.min_hops} – {args.max_hops}")
    print(f"  Output:     {out_dir}")
    print(f"{'='*60}\n")

    # Load records
    print(f"[1/4] Loading {args.dataset} ({args.split}) ...")
    records = _load_dataset(
        args.dataset, args.split, data_dir,
        min_hops=args.min_hops, max_hops=args.max_hops,
    )
    print(f"      Loaded {len(records)} examples.")

    if not records:
        print("ERROR: No records loaded. Check dataset path / split / hop filters.")
        sys.exit(1)

    # For CLUTRR: override num_classes to match kinship relation count
    if args.dataset == "clutrr":
        from src.utils.config import ModelConfig
        new_model = ModelConfig(**{**{
            f: getattr(config.model, f) for f in config.model.__dataclass_fields__
        }, "num_classes": len(KINSHIP_RELATIONS)})
        config = Config(
            model=new_model, activity=config.activity,
            resolution=config.resolution, external=config.external,
            persistence=config.persistence, data=config.data,
            training=config.training, seed=config.seed,
        )

    # Load vocabulary from checkpoint if available, else build from records
    vocab_path = checkpoint / "vocab.pt"
    if vocab_path.exists():
        print(f"[2/4] Loading vocabulary from checkpoint ({vocab_path}) ...")
        vocab = torch.load(vocab_path, weights_only=False)
        vocab.build_from_records(records)
    else:
        print("[2/4] Building vocabulary from evaluation records ...")
        vocab = Vocabulary()
        vocab.build_from_records(records)
    print(f"      Vocab: {len(vocab.entities)} entities, {len(vocab.keys)} keys.")

    # Evaluate each ablation condition
    print("[3/4] Running ablation conditions ...")
    eval_results = EvalResults(dataset=args.dataset, checkpoint=str(checkpoint))

    for cond in args.conditions:
        info = ABLATION_CONDITIONS[cond]
        print(f"\n  Condition {cond}: {info['label']}")
        print(f"    {info['description']}")

        model = _load_model_for_condition(
            checkpoint, config, vocab, cond, device
        )

        hop_results = _evaluate_by_hop(
            records, model, vocab, config, cond,
            dataset_name=args.dataset,
            split=args.split,
            device=device,
        )

        for res in hop_results:
            eval_results.per_condition.append(res)
            hops_str = f"hops={res.hop_depth}" if res.hop_depth is not None else "all"
            print(f"    [{hops_str}]  acc={res.accuracy:.3f}  ({res.n_correct}/{res.n_examples})")

    # Save results
    print("\n[4/4] Saving results ...")
    results_path = out_dir / f"{args.dataset}_{args.split}_ablation.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset":    eval_results.dataset,
                "checkpoint": eval_results.checkpoint,
                "conditions": {k: v for k, v in ABLATION_CONDITIONS.items()
                               if k in args.conditions},
                "results":    [asdict(r) for r in eval_results.per_condition],
                "curves":     {
                    cond: eval_results.as_curve(cond)
                    for cond in args.conditions
                },
            },
            f, indent=2,
        )
    print(f"  Results saved → {results_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print(f"  SUMMARY — {args.dataset.upper()} ({args.split})")
    print(f"{'='*60}")
    print(f"  {'Condition':<12} {'Label':<18} {'Hops':<8} {'Acc':>7}  N")
    print(f"  {'-'*55}")
    for res in eval_results.per_condition:
        hops_str = str(res.hop_depth) if res.hop_depth is not None else "all"
        print(f"  {res.condition:<12} {res.label:<18} {hops_str:<8} "
              f"{res.accuracy:>6.1%}  {res.n_examples}")
    print(f"{'='*60}\n")

    print("Done. To plot the diagnostic curves run:")
    print(f"  python scripts/plot_eval_curves.py --results {results_path}\n")


if __name__ == "__main__":
    main()

