"""Train LIMINAL models on benchmark datasets (ProsQA, CLUTRR).

Supports the core ablation conditions:
  Condition A: internal_only  (no external workspace)
  Condition E: learned        (full LIMINAL with learned Gumbel write gate)

Usage:
  # Train Condition A (internal-only baseline) on ProsQA:
  python scripts/train_benchmark.py \\
      --dataset prosqa \\
      --data_dir DATA/PROSQA \\
      --condition A \\
      --epochs 10 \\
      --batch_size 32 \\
      --out results/prosqa_cond_A

  # Train Condition E (learned external workspace) on ProsQA:
  python scripts/train_benchmark.py \\
      --dataset prosqa \\
      --data_dir DATA/PROSQA \\
      --condition E \\
      --epochs 10 \\
      --batch_size 32 \\
      --out results/prosqa_cond_E
"""

import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.device import print_hardware_info
from src.utils.config import (
    Config, ModelConfig, ExternalConfig, TrainingConfig,
    load_config, set_seed
)
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.data.clutrr_adapter import load_clutrr, KINSHIP_RELATIONS
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train LIMINAL on ProsQA / CLUTRR")
    parser.add_argument("--dataset", required=True, choices=["prosqa", "clutrr"],
                        help="Benchmark dataset to train on.")
    parser.add_argument("--data_dir", required=True, help="Path to dataset directory.")
    parser.add_argument("--condition", default="A", choices=["A", "B", "E"],
                        help="Ablation condition: A (internal-only), E (learned workspace), B (always-on).")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Optionally limit number of training samples for fast iteration.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--latent_slots", type=int, default=8, help="Number of internal latent slots (N).")
    parser.add_argument("--latent_dim", type=int, default=32, help="Dimension per slot (d).")
    parser.add_argument("--reasoning_steps", type=int, default=4, help="Reasoning steps T (graph mode).")
    parser.add_argument("--num_msg_layers", type=int, default=1, help="Message-passing layers per step.")
    parser.add_argument("--external_slots", type=int, default=16, help="External workspace capacity M.")
    parser.add_argument("--record_dim", type=int, default=32, help="External record dimension d_ext.")
    parser.add_argument("--encoder_routing", default="positional", choices=["positional", "entity", "key"],
                        help="Fact->slot routing. 'entity' keeps a concept in a fixed slot across examples.")
    parser.add_argument("--relation_edges", action="store_true",
                        help="Build E_0 from the input relation facts instead of the learned edge prior.")
    parser.add_argument("--readout_mode", default="invariant", choices=["invariant", "flatten"],
                        help="'flatten' concatenates final slot states to preserve slot identity.")
    parser.add_argument("--edge_gating", action="store_true",
                        help="Gate messages by the edge-strength channel (edge-conditioned aggregation).")
    parser.add_argument("--query_readout", action="store_true",
                        help="Read out the root / option-A / option-B slots instead of pooling all slots.")
    parser.add_argument("--write_sparsity_lambda", type=float, default=0.01,
                        help="L1 coefficient on the learned write gate (Condition E only).")
    parser.add_argument("--write_sparsity_warmup_epochs", type=int, default=5,
                        help="Epochs with lambda_write=0 before the sparsity penalty applies.")
    parser.add_argument("--out", required=True, help="Checkpoint output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = print_hardware_info()
    set_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    print(f"\n{'='*60}")
    print(f"  LIMINAL Benchmark Training")
    print(f"  Dataset:    {args.dataset.upper()}")
    _cond_desc = {
        "A": "internal-only",
        "B": "always-on external workspace",
        "E": "learned external workspace",
    }[args.condition]
    print(f"  Condition:  {args.condition} ({_cond_desc})")
    print(f"  Epochs:     {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"  Structure:  N={args.latent_slots} d={args.latent_dim} T={args.reasoning_steps} "
          f"layers={args.num_msg_layers}")
    print(f"  Encoder:    routing={args.encoder_routing} relation_edges={args.relation_edges}")
    print(f"  Readout:    {args.readout_mode}")
    if args.condition in ("B", "E"):
        print(f"  External:   M={args.external_slots} d_ext={args.record_dim} "
              f"lambda_write={args.write_sparsity_lambda} warmup={args.write_sparsity_warmup_epochs}")
    print(f"  Output:     {out_dir}")
    print(f"{'='*60}\n")

    # 1. Load Train and Validation Splits
    print("[1/4] Loading dataset splits...")
    if args.dataset == "prosqa":
        adapter = ProntoQAAdapter()
        train_path = data_dir / "prosqa_train.json"
        val_path = data_dir / "prosqa_valid.json"
        if not val_path.exists():
            val_path = data_dir / "prosqa_val.json"

        train_records = adapter.load_prosqa_from_json(train_path)
        val_records = adapter.load_prosqa_from_json(val_path)
        num_classes = 2
    elif args.dataset == "clutrr":
        train_records = load_clutrr(data_dir, split="train", use_huggingface=False)
        val_records = load_clutrr(data_dir, split="validation", use_huggingface=False)
        num_classes = len(KINSHIP_RELATIONS)

    if args.max_train_samples and len(train_records) > args.max_train_samples:
        train_records = train_records[:args.max_train_samples]

    print(f"      Train: {len(train_records)} examples | Val: {len(val_records)} examples.")

    # 2. Build Vocabulary
    print("[2/4] Building vocabulary across splits...")
    vocab = Vocabulary()
    vocab.build_from_records(train_records + val_records)
    print(f"      Vocab: {len(vocab.entities)} entities, {len(vocab.keys)} keys, {len(vocab.ops)} ops.")
    torch.save(vocab, out_dir / "vocab.pt")

    # 3. Configure Model & Ablation Condition
    print(f"[3/4] Configuring condition {args.condition}...")
    model_cfg = ModelConfig(
        type="graph",
        latent_slots=args.latent_slots,
        latent_dim=args.latent_dim,
        num_classes=num_classes,
        reasoning_steps=args.reasoning_steps,
        num_msg_layers=args.num_msg_layers,
        encoder_routing=args.encoder_routing,
        relation_edges=args.relation_edges,
        readout_mode=args.readout_mode,
        edge_gating=args.edge_gating,
        query_readout=args.query_readout,
    )

    ext_cfg = ExternalConfig(
        enabled=(args.condition in ("B", "E")),
        learned_gate=(args.condition == "E"),
        write_top_k=2,
        read_gate=True,
        num_slots=args.external_slots,
        record_dim=args.record_dim,
        write_sparsity_lambda=args.write_sparsity_lambda,
        write_sparsity_warmup_epochs=args.write_sparsity_warmup_epochs,
    )

    train_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=str(out_dir),
    )

    full_cfg = Config(
        model=model_cfg,
        external=ext_cfg,
        training=train_cfg,
        seed=args.seed,
    )

    # Save active config
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump({
            "model": model_cfg.__dict__,
            "external": ext_cfg.__dict__,
            "training": train_cfg.__dict__,
            "seed": args.seed,
        }, f)

    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg if ext_cfg.enabled else None,
    ).to(device)

    # 4. DataLoaders and Trainer
    print("[4/4] Starting training loop...")
    train_loader = DataLoader(
        ReasoningDataset(train_records, vocab),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_reasoning_batch,
    )
    val_loader = DataLoader(
        ReasoningDataset(val_records, vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_reasoning_batch,
    )

    loss_fn = LossComputer(config=full_cfg)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=full_cfg,
        device=device,
    )

    metrics = trainer.train()
    print(f"\nTraining complete. Checkpoints and logs saved to: {out_dir}")


if __name__ == "__main__":
    main()

