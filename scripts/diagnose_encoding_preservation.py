"""Test 2: Encoding Preservation & Information Bottleneck Diagnostics.

Measures whether individual input facts (~382 facts per ProsQA sample)
can be distinguished and retrieved from the pooled slot representations V_0
across different slot capacities (N = 8, 16, 32, 64).

Measures:
  1. Mean Assigned-Slot Cosine Similarity: E[cos(f_i, V_0[s(i)])]
  2. Fact Distinctiveness (Contrast): cos(f_i, V_0[s(i)]) - max_{s' != s(i)} cos(f_i, V_0[s'])
  3. Slot Retrieval Top-1 Accuracy: % of facts where assigned slot has highest similarity
  4. Query Fact Contrast: Specific distinctiveness of the target query facts
  5. Off-Diagonal Pairwise Inter-Slot Cosine Similarity: E_{i != j}[cos(V_0[i], V_0[j])] for active slots
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.encoder import Encoder


def evaluate_encoding_capacity(
    records,
    vocab,
    ckpt_dir: Path,
    slot_counts=[8, 16, 32, 64],
    latent_dim: int = 32,
    routing: str = "positional",
    device: str = "cpu",
):
    dataset = ReasoningDataset(records, vocab)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

    # Checkpoint path
    ckpt_path = ckpt_dir / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = ckpt_dir / "last.pt"
    if not ckpt_path.exists():
        ckpt_path = ckpt_dir / "checkpoint.pt"

    encoder_st = None
    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder_st = {k.replace("encoder.", ""): v for k, v in st["model_state_dict"].items() if k.startswith("encoder.")}

    results = {}

    for N in slot_counts:
        encoder = Encoder(
            type_vocab_size=len(vocab.fact_types) + 2,
            entity_vocab_size=len(vocab.entities) + 2,
            key_vocab_size=len(vocab.keys) + 2,
            op_vocab_size=len(vocab.ops) + 2,
            embed_dim=16,
            latent_dim=latent_dim,
            num_slots=N,
            routing=routing,
        ).to(device)

        if encoder_st is not None:
            encoder.load_state_dict(encoder_st, strict=False)

        encoder.eval()

        assigned_cos_list = []
        contrast_list = []
        top1_hits = 0
        total_facts = 0
        query_contrast_list = []
        inter_slot_cos_list = []
        slot_active_count = 0
        total_possible_slots = 0

        with torch.no_grad():
            for batch in dataloader:
                facts = batch["facts"].to(device)         # [B, max_facts, 5]
                fact_mask = batch["fact_mask"].to(device) # [B, max_facts]
                B, max_facts, _ = facts.shape

                # Compute individual fact vectors
                type_tokens = facts[..., 0]
                entity_tokens = facts[..., 1]
                key_tokens = facts[..., 2]
                val_tokens = facts[..., 3].unsqueeze(-1).float()
                op_tokens = facts[..., 4]

                e_type = encoder.type_embed(type_tokens)
                e_entity = encoder.entity_embed(entity_tokens)
                e_key = encoder.key_embed(key_tokens)
                e_val = encoder.val_proj(val_tokens)
                e_op = encoder.op_embed(op_tokens)

                fact_repr = torch.cat([e_type, e_entity, e_key, e_val, e_op], dim=-1)
                fact_vecs = encoder.fact_mlp(fact_repr)  # [B, max_facts, latent_dim]
                fact_vecs_norm = F.normalize(fact_vecs, p=2, dim=-1)

                # Compute pooled slot vectors V_0 and slot_mask
                V_0, slot_mask = encoder(facts, fact_mask, return_slot_mask=True)  # [B, N, latent_dim], [B, N]
                V_0_norm = F.normalize(V_0, p=2, dim=-1)

                slot_active_count += int(slot_mask.sum().item())
                total_possible_slots += B * N

                # 1. Fact-to-slot similarity
                sim = torch.einsum("bmd,bnd->bmn", fact_vecs_norm, V_0_norm) # [B, max_facts, N]
                slot_idx = encoder.slot_index(facts, max_facts)              # [B, max_facts]

                for b in range(B):
                    valid_len = int(fact_mask[b].sum().item())
                    if valid_len == 0:
                        continue

                    for i in range(valid_len):
                        s_assigned = slot_idx[b, i].item()
                        s_cos = sim[b, i, s_assigned].item()

                        all_cos = sim[b, i, :]
                        other_cos = torch.cat([all_cos[:s_assigned], all_cos[s_assigned + 1:]])
                        max_other = other_cos.max().item() if len(other_cos) > 0 else 0.0

                        contrast = s_cos - max_other
                        assigned_cos_list.append(s_cos)
                        contrast_list.append(contrast)

                        if all_cos.argmax().item() == s_assigned:
                            top1_hits += 1
                        total_facts += 1

                        if i >= valid_len - 3:
                            query_contrast_list.append(contrast)

                # 2. Pairwise inter-slot cosine similarity for active slot pairs
                slot_sim = torch.einsum("bnd,bmd->bnm", V_0_norm, V_0_norm) # [B, N, N]
                eye = torch.eye(N, device=device).bool().unsqueeze(0)      # [1, N, N]
                valid_pairs = (slot_mask.unsqueeze(1) * slot_mask.unsqueeze(2)).bool() & (~eye)

                if valid_pairs.any():
                    active_cosines = slot_sim[valid_pairs]
                    inter_slot_cos_list.extend(active_cosines.tolist())

        mean_assigned = sum(assigned_cos_list) / len(assigned_cos_list) if assigned_cos_list else 0.0
        mean_contrast = sum(contrast_list) / len(contrast_list) if contrast_list else 0.0
        top1_acc = top1_hits / total_facts if total_facts > 0 else 0.0
        query_contrast = sum(query_contrast_list) / len(query_contrast_list) if query_contrast_list else 0.0
        mean_inter_slot = sum(inter_slot_cos_list) / len(inter_slot_cos_list) if inter_slot_cos_list else 0.0
        active_ratio = slot_active_count / total_possible_slots if total_possible_slots > 0 else 0.0

        results[N] = {
            "mean_assigned_cos": float(mean_assigned),
            "mean_contrast": float(mean_contrast),
            "top1_retrieval_acc": float(top1_acc),
            "query_contrast": float(query_contrast),
            "inter_slot_cosine_similarity": float(mean_inter_slot),
            "slot_mask_active_ratio": float(active_ratio),
            "facts_per_slot": 382.0 / N,
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Encoding Preservation & Information Bottleneck Diagnostics")
    parser.add_argument("--checkpoint", default="results/prosqa_cond_B", help="Path to checkpoint directory")
    parser.add_argument("--data_dir", default="DATA/PROSQA", help="Path to dataset directory")
    parser.add_argument("--split", default="test", help="Dataset split to evaluate (test/train/val)")
    parser.add_argument("--out", default=None, help="Output JSON path to save diagnostics")
    parser.add_argument("--max_samples", type=int, default=100, help="Max test samples to evaluate")
    parser.add_argument("--device", default="cpu", help="Device to run on (cpu/cuda)")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint)
    config_path = ckpt_dir / "config.yaml"
    cfg_dict = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}

    model_cfg = cfg_dict.get("model", {})
    routing = model_cfg.get("encoder_routing", "positional")
    relation_edges = bool(model_cfg.get("relation_edges", False))
    latent_dim = int(model_cfg.get("latent_dim", 32))
    model_slots = int(model_cfg.get("latent_slots", 8))

    vocab_path = ckpt_dir / "vocab.pt"
    if not vocab_path.exists():
        # Fall back to DATA/PROSQA or prosqa_cond_B if missing
        vocab_path = Path("results/prosqa_cond_B/vocab.pt")
    vocab = torch.load(vocab_path, map_location=args.device, weights_only=False)

    adapter = ProntoQAAdapter()
    data_file = Path(args.data_dir) / f"prosqa_{args.split}.json"
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")
    records = adapter.load_prosqa_from_json(data_file)[: args.max_samples]

    print("=" * 80)
    print("  TEST 2: ENCODING PRESERVATION & INFORMATION BOTTLENECK DIAGNOSTICS")
    print(f"  Checkpoint: {ckpt_dir} (routing: {routing}, relation_edges: {relation_edges}, slots: {model_slots})")
    print(f"  Samples:    {len(records)} ProsQA problems evaluated")
    print("=" * 80)

    slot_counts = [8, 16, 32, 64]
    if model_slots not in slot_counts:
        slot_counts = sorted(slot_counts + [model_slots])

    results = evaluate_encoding_capacity(
        records,
        vocab,
        ckpt_dir=ckpt_dir,
        slot_counts=slot_counts,
        latent_dim=latent_dim,
        routing=routing,
        device=args.device,
    )

    print(f"\n{'Slots (N)':<10} | {'Facts/Slot':<11} | {'Assigned Cos':<13} | {'Inter-Slot Cos':<15} | {'Contrast (ΔCos)':<16} | {'Top-1 Retr':<11}")
    print("-" * 88)
    for N in slot_counts:
        r = results[N]
        print(
            f"{N:<10} | {r['facts_per_slot']:<11.1f} | {r['mean_assigned_cos']:<13.4f} | "
            f"{r['inter_slot_cosine_similarity']:<15.4f} | {r['mean_contrast']:<16.4f} | "
            f"{r['top1_retrieval_acc'] * 100:<10.2f}%"
        )
    print("=" * 88)

    primary = results[model_slots]
    passed = primary["inter_slot_cosine_similarity"] < 0.50

    print(f"\nTarget Check (N={model_slots}):")
    print(f"  * Inter-slot Cosine Similarity: {primary['inter_slot_cosine_similarity']:.4f} (Target < 0.50 -> {'PASSED' if passed else 'NOT MET'})")
    print(f"  * Assigned Fact Cosine:         {primary['mean_assigned_cos']:.4f}")
    print(f"  * Fact Distinctiveness (ΔCos):  {primary['mean_contrast']:.4f}")
    print(f"  * Active Slot Ratio:            {primary['slot_mask_active_ratio'] * 100:.2f}%")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostic_payload = {
            "checkpoint": str(ckpt_dir),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "encoder_routing": routing,
            "relation_edges": relation_edges,
            "latent_slots": model_slots,
            "latent_dim": latent_dim,
            "samples_evaluated": len(records),
            "metrics": {
                "inter_slot_cosine_similarity": primary["inter_slot_cosine_similarity"],
                "assigned_fact_cosine_similarity": primary["mean_assigned_cos"],
                "fact_contrast": primary["mean_contrast"],
                "top1_retrieval_accuracy": primary["top1_retrieval_acc"],
                "slot_mask_active_ratio": primary["slot_mask_active_ratio"],
            },
            "pass_criteria": {
                "target_metric": "inter_slot_cosine_similarity < 0.50",
                "passed": passed,
            },
            "capacity_sweep": results,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(diagnostic_payload, f, indent=2)
        print(f"\nSaved diagnostic report to: {out_path}")


if __name__ == "__main__":
    main()
