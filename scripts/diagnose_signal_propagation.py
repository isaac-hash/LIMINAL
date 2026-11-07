"""Phase 9 — Signal-propagation diagnostic (the test the earlier report was missing).

The Phase 8 diagnostics measured the *external workspace* (Test 1), the
*slot-wise fact similarity* (Test 2) and the *reasoning horizon* (Test 3).
All three can return "no effect" while the real failure sits one layer earlier:
if the encoder maps every example to (nearly) the same latent state, nothing
downstream can recover the answer and every intervention is guaranteed inert.

This script measures, for each stage of the pipeline, how much of the
*between-example* signal survives:

    V_0  -> h_final -> logits

For every stage it reports

    between_example_std  mean_j std_i(stage[i, j])   <- signal
    within_example_std   mean_i std_j(stage[i, j])   <- scale / nuisance variation
    snr                  within / between            <- lower is better

plus an output-level input-dependence index

    input_dependence = std_i(margin_i) / mean_i |margin_i|
    margin = logit(class 1) - logit(class 0)

An input_dependence near 0 means the model emits a *constant* prediction
regardless of the input graph — a strictly stronger (and much more damning)
diagnosis than "accuracy equals the majority-class rate".

It also reports the BFS reachability oracle accuracy: a deterministic search
over the same fact tuples the model receives.  If the oracle is ~100%, the
input encoding provably contains everything needed to answer, so any failure
is architectural rather than a data/adapter defect.

Usage
-----
    # Diagnose a stored checkpoint:
    python scripts/diagnose_signal_propagation.py --checkpoint results/prosqa_cond_B

    # Diagnose encoder *structure* (no checkpoint needed):
    python scripts/diagnose_signal_propagation.py --config configs/base.yaml \
        --encoder_routing entity --relation_edges
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import ReasoningDataset, Vocabulary, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ExternalConfig, ModelConfig, load_config, set_seed


# ---------------------------------------------------------------------------
# Stage statistics
# ---------------------------------------------------------------------------

def _stage_stats(tensor: torch.Tensor, name: str) -> dict[str, float]:
    """Between- vs within-example dispersion of a per-example representation."""
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(-1)
    flat = tensor.reshape(tensor.shape[0], -1).double()
    between = flat.std(dim=0).mean().item()
    within = flat.std(dim=1).mean().item()
    return {
        "stage": name,
        "between_example_std": between,
        "within_example_std": within,
        "snr": within / max(between, 1e-12),
        "feature_scale": flat.abs().mean().item(),
    }


def _effective_rank(tensor: torch.Tensor) -> float:
    """Participation ratio of the between-example covariance spectrum.

    ~1.0 means examples differ along a single direction (one scalar of
    variation); larger values mean the representation separates examples
    along many independent directions.
    """
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(-1)
    flat = tensor.reshape(tensor.shape[0], -1).double()
    centred = flat - flat.mean(dim=0, keepdim=True)
    if centred.shape[0] < 2:
        return 0.0
    cov = centred.T @ centred / (centred.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total = eigvals.sum()
    if total <= 0:
        return 0.0
    return float((eigvals.sum() ** 2) / (eigvals ** 2).sum().clamp(min=1e-30))



# ---------------------------------------------------------------------------
# Reachability oracle over the adapter's fact tuples
# ---------------------------------------------------------------------------

def oracle_reachability(records: list[dict[str, Any]]) -> dict[str, float]:
    """Solve ProsQA by BFS over the *same* fact tuples the model receives.

    A relation fact is ``{type: relation, entity: src, key: dst}``; the query
    options are the ``query_opt0`` / ``query_opt1`` facts on the root entity.
    """
    correct = 0
    decided = 0
    ambiguous = 0
    for record in records:
        adjacency: dict[str, set[str]] = collections.defaultdict(set)
        root = opt0 = opt1 = None
        for fact in record.get("input_facts", []):
            if fact.get("type") == "relation":
                adjacency[fact["entity"]].add(fact["key"])
            elif fact.get("key") == "query_opt0":
                root, opt0 = fact["entity"], fact["op"]
            elif fact.get("key") == "query_opt1":
                opt1 = fact["op"]

        if root is None or opt0 is None or opt1 is None:
            continue

        seen = {root}
        queue = collections.deque([root])
        while queue:
            node = queue.popleft()
            for nxt in adjacency.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)

        reach0, reach1 = opt0 in seen, opt1 in seen
        if reach0 == reach1:
            ambiguous += 1
            continue
        decided += 1
        pred = 1 if reach1 else 0
        if pred == record["ground_truth"]:
            correct += 1

    return {
        "decided": decided,
        "ambiguous": ambiguous,
        "oracle_accuracy": correct / decided if decided else 0.0,
    }


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def _build_model(args):
    """Resolve (model_cfg, ext_cfg, vocab_or_None, source_label)."""
    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        vocab = torch.load(ckpt_dir / "vocab.pt", weights_only=False)
        with open(ckpt_dir / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model_cfg = ModelConfig(**cfg["model"])
        ext_cfg = ExternalConfig(**cfg.get("external", {}))
        source = str(ckpt_dir)
    else:
        cfg = load_config(args.config)
        vocab = None  # built once the records are loaded
        model_cfg = cfg.model
        ext_cfg = cfg.external
        source = str(args.config)

    # CLI overrides re-wire the encoder without retraining: neither
    # encoder_routing nor relation_edges introduces learned parameters.
    overrides: dict[str, Any] = {}
    if args.encoder_routing:
        overrides["encoder_routing"] = args.encoder_routing
    if args.relation_edges:
        overrides["relation_edges"] = True
    if args.latent_slots:
        overrides["latent_slots"] = args.latent_slots
    if overrides:
        model_cfg = ModelConfig(**{**model_cfg.__dict__, **overrides})

    return model_cfg, ext_cfg, vocab, source



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Signal-propagation diagnostic for LIMINAL")
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint directory (best.pt + config.yaml + vocab.pt).")
    parser.add_argument("--config", default="configs/base.yaml",
                        help="Config YAML used when --checkpoint is omitted.")
    parser.add_argument("--data_dir", default="DATA/PROSQA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optionally evaluate only the first N examples.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed applied before model construction (fresh-init comparisons).")
    parser.add_argument("--encoder_routing", default=None,
                        choices=["positional", "entity", "key"],
                        help="Override the checkpoint's encoder routing.")
    parser.add_argument("--relation_edges", action="store_true",
                        help="Override: build E_0 from the input relation facts.")
    parser.add_argument("--latent_slots", type=int, default=None,
                        help="Override the number of internal slots (N).")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")

    # 1. Data ------------------------------------------------------------
    adapter = ProntoQAAdapter()
    data_path = Path(args.data_dir) / f"prosqa_{args.split}.json"
    records = adapter.load_prosqa_from_json(data_path)
    if args.limit:
        records = records[: args.limit]

    model_cfg, ext_cfg, vocab, source = _build_model(args)
    if vocab is None:
        vocab = Vocabulary()
        vocab.build_from_records(records)

    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg if getattr(ext_cfg, "enabled", False) else None,
    ).to(device)
    if args.checkpoint:
        load_checkpoint(Path(args.checkpoint), model, strict=False, device=device)
    model.eval()

    loader = DataLoader(
        ReasoningDataset(records, vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_reasoning_batch,
    )

    # 2. Forward pass, collecting per-stage representations --------------
    stages: dict[str, list[torch.Tensor]] = {
        "V_0": [], "h_final": [], "decoder_input": [], "logits": [],
    }
    preds: list[int] = []
    labels: list[int] = []

    with torch.no_grad():
        for batch in loader:
            facts = batch["facts"].to(device)
            fact_mask = batch["fact_mask"].to(device)
            logits, info = model(facts, fact_mask)
            stages["V_0"].append(info["V_0"].detach().cpu())
            stages["h_final"].append(info["h_final"].detach().cpu())
            stages["decoder_input"].append(info["decoder_input"].detach().cpu())
            stages["logits"].append(logits.detach().cpu())
            preds.extend(logits.argmax(dim=-1).tolist())
            labels.extend(batch["label"].tolist())

    stage_metrics = [
        _stage_stats(torch.cat(stages[name], dim=0), name)
        for name in ("V_0", "h_final", "decoder_input", "logits")
    ]
    V_0_all = torch.cat(stages["V_0"], dim=0)
    h_all = torch.cat(stages["h_final"], dim=0)
    logits_all = torch.cat(stages["logits"], dim=0).double()

    # 3. Output-level input dependence -----------------------------------
    margin = logits_all[:, 1] - logits_all[:, 0]
    margin_between_std = margin.std().item()
    margin_mean_abs = margin.abs().mean().item()
    input_dependence = margin_between_std / max(margin_mean_abs, 1e-12)

    label_counts = collections.Counter(labels)
    majority = max(label_counts.values()) / len(labels) if labels else 0.0
    accuracy = sum(p == y for p, y in zip(preds, labels)) / max(1, len(labels))
    pred_counts = collections.Counter(int(p) for p in preds)

    oracle = oracle_reachability(records)

    result = {
        "source": source,
        "n_examples": len(labels),
        "encoder_routing": model_cfg.encoder_routing,
        "relation_edges": bool(model_cfg.relation_edges),
        "latent_slots": model_cfg.latent_slots,
        "latent_dim": model_cfg.latent_dim,
        "reasoning_steps": model_cfg.reasoning_steps,
        "accuracy": accuracy,
        "majority_baseline": majority,
        "prediction_counts": {str(k): v for k, v in sorted(pred_counts.items())},
        "n_unique_predictions": len(pred_counts),
        "margin_between_std": margin_between_std,
        "margin_mean_abs": margin_mean_abs,
        "input_dependence": input_dependence,
        "effective_rank_logits": _effective_rank(logits_all),
        "effective_rank_h_final": _effective_rank(h_all),
        "effective_rank_V_0": _effective_rank(V_0_all),
        "stages": stage_metrics,
        "oracle": oracle,
    }

    # 4. Report ----------------------------------------------------------
    print("=" * 78)
    print("  PHASE 9 - SIGNAL PROPAGATION DIAGNOSTIC")
    print(f"  Source:    {source}")
    print(f"  Structure: routing={model_cfg.encoder_routing}  "
          f"relation_edges={model_cfg.relation_edges}  "
          f"N={model_cfg.latent_slots}  d={model_cfg.latent_dim}  T={model_cfg.reasoning_steps}")
    print(f"  Examples:  {len(labels)}  ({args.split} split)")
    print("=" * 78)

    print(f"\n{'Stage':<10} | {'between-ex std':>15} | {'within-ex std':>14} | {'SNR (lower better)':>18}")
    print("-" * 78)
    for m in stage_metrics:
        print(f"{m['stage']:<10} | {m['between_example_std']:15.3e} | "
              f"{m['within_example_std']:14.3e} | {m['snr']:18.1f}")

    print(f"\n{'Output behaviour':<34} | {'value':>14}")
    print("-" * 78)
    print(f"{'accuracy':<34} | {accuracy*100:13.2f}%")
    print(f"{'majority-class baseline':<34} | {majority*100:13.2f}%")
    print(f"{'distinct predicted classes':<34} | {len(pred_counts):14d}")
    print(f"{'prediction counts':<34} | {dict(pred_counts)}")
    print(f"{'std(margin) across examples':<34} | {margin_between_std:14.3e}")
    print(f"{'mean |margin|':<34} | {margin_mean_abs:14.3e}")
    print(f"{'input_dependence (0 = blind)':<34} | {input_dependence:14.3e}")
    print(f"{'effective rank of logits':<34} | {result['effective_rank_logits']:14.3f}")
    print(f"{'effective rank of h_final':<34} | {result['effective_rank_h_final']:14.3f}")
    print(f"{'effective rank of V_0':<34} | {result['effective_rank_V_0']:14.3f}")

    print(f"\n{'Reachability oracle (data check)':<34} | {'value':>14}")
    print("-" * 78)
    print(f"{'decided examples':<34} | {oracle['decided']:14d}")
    print(f"{'ambiguous examples':<34} | {oracle['ambiguous']:14d}")
    print(f"{'BFS oracle accuracy':<34} | {oracle['oracle_accuracy']*100:13.2f}%")

    print("\nInterpretation:")
    if input_dependence < 1e-2:
        print("  [FAIL] The output is essentially independent of the input graph.")
        print("         Not 'at the majority baseline' - the network emits a constant.")
        print("         Capacity (N, d) and reasoning depth (T) cannot fix this:")
        print("         propagating a constant yields a constant.")
    elif input_dependence < 0.1:
        print("  [WEAK] Output varies with the input, but between-example signal is an")
        print("         order of magnitude below the margin's own scale.")
    else:
        print("  [OK]   Output moves with the input; remaining errors are not caused by")
        print("         encoder wash-out.")
    if oracle["oracle_accuracy"] > 0.95:
        print(f"  The BFS oracle solves {oracle['oracle_accuracy']*100:.1f}% of the same fact")
        print("  tuples, so the input encoding provably contains the answer.")

    if args.out:
        out_path = Path(args.out)
    else:
        tag = Path(source).name
        suffix = f"__{model_cfg.encoder_routing}" + ("__rel" if model_cfg.relation_edges else "")
        out_path = Path("results/diagnostics") / f"{tag}{suffix}__signal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

