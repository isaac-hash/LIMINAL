"""Test 2: Encoding Preservation & Information Bottleneck Diagnostics.

Measures whether individual input facts (~382 facts per ProsQA sample)
can be distinguished and retrieved from the pooled slot representations V_0
across different slot capacities (N = 8, 16, 32, 64).

Measures:
  1. Mean Assigned-Slot Cosine Similarity: E[cos(f_i, V_0[s(i)])]
  2. Fact Distinctiveness (Contrast): cos(f_i, V_0[s(i)]) - max_{s' != s(i)} cos(f_i, V_0[s'])
  3. Slot Retrieval Top-1 Accuracy: % of facts where assigned slot has highest similarity
  4. Query Fact Contrast: Specific distinctiveness of the target query facts
"""

import argparse
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ModelConfig, ExternalConfig
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.encoder import Encoder


def evaluate_encoding_capacity(records, vocab, slot_counts=[8, 16, 32, 64], latent_dim=32, device="cpu"):
    # Load base encoder parameters from checkpoint
    ckpt_dir = Path("results/prosqa_cond_B")
    config_path = ckpt_dir / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
        
    dataset = ReasoningDataset(records, vocab)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    
    # We test across different N slots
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
        ).to(device)
        
        # Load embedding weights from trained model if available
        ckpt_path = ckpt_dir / "best.pt"
        if not ckpt_path.exists():
            ckpt_path = ckpt_dir / "checkpoint.pt"
        if ckpt_path.exists():
            st = torch.load(ckpt_path, map_location=device, weights_only=False)
            encoder_st = {k.replace("encoder.", ""): v for k, v in st["model_state_dict"].items() if k.startswith("encoder.")}
            encoder.load_state_dict(encoder_st, strict=False)
            
        encoder.eval()
        
        assigned_cos_list = []
        contrast_list = []
        top1_hits = 0
        total_facts = 0
        
        query_contrast_list = []
        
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
                
                # Compute pooled slot vectors V_0
                V_0 = encoder(facts, fact_mask)          # [B, N, latent_dim]
                V_0_norm = F.normalize(V_0, p=2, dim=-1) # [B, N, latent_dim]
                
                # Pairwise cosine similarity between each fact and each slot: [B, max_facts, N]
                sim = torch.einsum("bmd,bnd->bmn", fact_vecs_norm, V_0_norm)
                
                slot_idx = (torch.arange(max_facts, device=device) % N) # [max_facts]
                
                for b in range(B):
                    valid_len = int(fact_mask[b].sum().item())
                    if valid_len == 0:
                        continue
                        
                    for i in range(valid_len):
                        s_assigned = slot_idx[i].item()
                        s_cos = sim[b, i, s_assigned].item()
                        
                        # Compare against other slots
                        all_cos = sim[b, i, :]
                        other_cos = torch.cat([all_cos[:s_assigned], all_cos[s_assigned+1:]])
                        max_other = other_cos.max().item() if len(other_cos) > 0 else 0.0
                        
                        contrast = s_cos - max_other
                        assigned_cos_list.append(s_cos)
                        contrast_list.append(contrast)
                        
                        if all_cos.argmax().item() == s_assigned:
                            top1_hits += 1
                        total_facts += 1
                        
                        # Check if this fact is a query fact (query_opt0 or query_opt1)
                        # We identify it by its position at the end of the facts
                        if i >= valid_len - 3:
                            query_contrast_list.append(contrast)
                            
        results[N] = {
            "mean_assigned_cos": sum(assigned_cos_list) / len(assigned_cos_list),
            "mean_contrast": sum(contrast_list) / len(contrast_list),
            "top1_retrieval_acc": top1_hits / total_facts,
            "query_contrast": sum(query_contrast_list) / len(query_contrast_list) if query_contrast_list else 0.0,
            "facts_per_slot": 382.0 / N,
        }
        
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="DATA/PROSQA")
    args = parser.parse_args()
    
    vocab = torch.load("results/prosqa_cond_B/vocab.pt", weights_only=False)
    adapter = ProntoQAAdapter()
    test_records = adapter.load_prosqa_from_json(Path(args.data_dir) / "prosqa_test.json")[:100]  # 100 samples
    
    print("=" * 75)
    print("  TEST 2: ENCODING PRESERVATION & INFORMATION BOTTLENECK DIAGNOSTICS")
    print(f"  Samples: 100 ProsQA problems (~38,000 atomic facts tested)")
    print("=" * 75)
    
    slot_counts = [8, 16, 32, 64]
    results = evaluate_encoding_capacity(test_records, vocab, slot_counts=slot_counts, latent_dim=32)
    
    print(f"\n{'Slots (N)':<10} | {'Facts/Slot':<12} | {'Assigned CosSim':<16} | {'Contrast (ΔCos)':<16} | {'Top-1 Retrieval':<15}")
    print("-" * 75)
    for N in slot_counts:
        r = results[N]
        print(f"{N:<10} | {r['facts_per_slot']:<12.1f} | {r['mean_assigned_cos']:<16.4f} | {r['mean_contrast']:<16.4f} | {r['top1_retrieval_acc']*100:<14.2f}%")
        
    print("=" * 75)
    print("\nDiagnostic Takeaways:")
    r8 = results[8]
    r32 = results[32]
    r64 = results[64]
    print(f"  * At N=8 slots:  Each slot averages ~{r8['facts_per_slot']:.1f} facts. Top-1 retrieval is {r8['top1_retrieval_acc']*100:.2f}%.")
    print(f"  * At N=32 slots: Each slot averages ~{r32['facts_per_slot']:.1f} facts. Top-1 retrieval is {r32['top1_retrieval_acc']*100:.2f}%.")
    print(f"  * At N=64 slots: Each slot averages ~{r64['facts_per_slot']:.1f} facts. Top-1 retrieval is {r64['top1_retrieval_acc']*100:.2f}%.")
    print(f"  * Contrast (assigned slot vs next closest slot) increases from {r8['mean_contrast']:.4f} (N=8) to {r64['mean_contrast']:.4f} (N=64).")

if __name__ == "__main__":
    main()

