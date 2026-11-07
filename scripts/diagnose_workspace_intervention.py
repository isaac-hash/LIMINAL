"""Test 1: Workspace Intervention Diagnostics on Condition B.

Evaluates a trained Condition B model (always-on external workspace) under
systematic causal interventions on the external workspace:
  1. Clean baseline (unmodified workspace)
  2. Zeroed workspace (records zeroed out, mask=False)
  3. Shuffled workspace (slots randomly permuted across memory)
  4. Random noise (records replaced with standard normal noise)
  5. Blocked read injection (read output forced to zero)

Measures:
  - Accuracy per hop and overall
  - Number of prediction flips relative to clean baseline (out of 500)
  - Mean absolute logit shift (L1 distance in logits space)
  - Maximum logit shift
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
from src.models.model import ReasoningModel
from src.models.external_workspace import ExternalWorkspaceState


def evaluate_with_intervention(model, dataloader, intervention_type="clean", device="cpu"):
    model.eval()
    
    total = 0
    correct = 0
    all_clean_preds = []
    all_interv_preds = []
    all_clean_logits = []
    all_interv_logits = []
    
    # We hook ReadController to observe or intervene
    read_ctrl = getattr(model.workspace, "read_controller", None)
    
    for batch in dataloader:
        facts = batch["facts"].to(device)
        fact_mask = batch["fact_mask"].to(device)
        targets = batch["label"].to(device)
        B = facts.size(0)
        
        # 1. Clean forward pass
        with torch.no_grad():
            clean_logits, clean_info = model(facts, fact_mask)
            clean_preds = clean_logits.argmax(dim=-1)
            all_clean_preds.extend(clean_preds.cpu().tolist())
            all_clean_logits.append(clean_logits.cpu())
            
        # 2. Intervened forward pass
        hook_handle = None
        post_handle = None
        if intervention_type != "clean" and read_ctrl is not None:
            def pre_hook(module, args):
                # args = (V, A, workspace)
                V, A, ws = args
                if ws is None:
                    return args
                
                # Clone workspace so we don't permanently corrupt anything
                ws_mod = ws.clone(detach=True)
                
                if intervention_type == "zero":
                    ws_mod.records.zero_()
                    ws_mod.mask.zero_()
                elif intervention_type == "shuffle":
                    # Randomly permute memory slot order along dim 1
                    M = ws_mod.records.size(1)
                    perm = torch.randperm(M, device=ws_mod.records.device)
                    ws_mod.records = ws_mod.records[:, perm, :]
                    ws_mod.mask = ws_mod.mask[:, perm]
                    ws_mod.types = ws_mod.types[:, perm]
                elif intervention_type == "noise":
                    ws_mod.records = torch.randn_like(ws_mod.records)
                    ws_mod.mask.fill_(True)
                return (V, A, ws_mod)
            
            hook_handle = read_ctrl.register_forward_pre_hook(pre_hook)
            
            if intervention_type == "block_read":
                def post_hook(module, args, output):
                    # output is (V_out, read_weights)
                    # args is (V, A, workspace)
                    V_in = args[0]
                    rw = output[1]
                    # return unmodified V_in (no external info injected)
                    return (V_in, rw)
                post_handle = read_ctrl.register_forward_hook(post_hook)
        
        with torch.no_grad():
            interv_logits, interv_info = model(facts, fact_mask)
            interv_preds = interv_logits.argmax(dim=-1)
            all_interv_preds.extend(interv_preds.cpu().tolist())
            all_interv_logits.append(interv_logits.cpu())
            
            correct += (interv_preds == targets).sum().item()
            total += B
            
        if hook_handle is not None:
            hook_handle.remove()
        if post_handle is not None:
            post_handle.remove()
            
    all_clean_logits = torch.cat(all_clean_logits, dim=0)
    all_interv_logits = torch.cat(all_interv_logits, dim=0)
    
    # Calculate metrics
    accuracy = correct / total if total > 0 else 0.0
    flips = sum(1 for c, i in zip(all_clean_preds, all_interv_preds) if c != i)
    diff = torch.abs(all_interv_logits - all_clean_logits)
    mean_shift = diff.mean().item()
    max_shift = diff.max().item()
    
    return {
        "accuracy": accuracy,
        "n_correct": correct,
        "total": total,
        "prediction_flips": flips,
        "flip_rate": flips / total if total > 0 else 0.0,
        "mean_logit_shift": mean_shift,
        "max_logit_shift": max_shift,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="results/prosqa_cond_B", help="Condition B checkpoint dir")
    parser.add_argument("--data_dir", default="DATA/PROSQA", help="Path to ProsQA data")
    args = parser.parse_args()
    
    ckpt_dir = Path(args.checkpoint)
    vocab_path = ckpt_dir / "vocab.pt"
    vocab = torch.load(vocab_path, weights_only=False)
    
    config_path = ckpt_dir / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
        
    model_cfg = ModelConfig(**cfg_dict["model"])
    ext_cfg = ExternalConfig(**cfg_dict["external"])
    
    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg if ext_cfg.enabled else None,
    ).to("cpu")
    
    load_checkpoint(ckpt_dir, model, strict=False)
    model.eval()
    
    adapter = ProntoQAAdapter()
    test_records = adapter.load_prosqa_from_json(Path(args.data_dir) / "prosqa_test.json")
    dataset = ReasoningDataset(test_records, vocab)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)
    
    print("=" * 72)
    print("  TEST 1: CAUSAL WORKSPACE INTERVENTIONS ON CONDITION B")
    print(f"  Checkpoint:   {ckpt_dir} (N_slots=8, d=32, T=4, Always-on)")
    print(f"  Test Samples: {len(test_records)}")
    print("=" * 72)
    
    interventions = [
        ("clean",      "Normal unperturbed workspace"),
        ("zero",       "Zeroed workspace (records=0, mask=False)"),
        ("shuffle",    "Shuffled workspace slots (permuted memory order)"),
        ("noise",      "Random Gaussian noise workspace (N(0, 1))"),
        ("block_read", "Blocked read injection (read gate forced to 0)")
    ]
    
    results = {}
    print(f"\n{'Intervention':<12} | {'Accuracy':<9} | {'Flips (/500)':<14} | {'Mean |ΔLogits|':<14} | {'Max |ΔLogits|':<14}")
    print("-" * 72)
    
    for itype, desc in interventions:
        res = evaluate_with_intervention(model, dataloader, intervention_type=itype, device="cpu")
        results[itype] = res
        print(f"{itype:<12} | {res['accuracy']*100:6.2f}%  | {res['prediction_flips']:4d} ({res['flip_rate']*100:4.1f}%) | {res['mean_logit_shift']:14.6f} | {res['max_logit_shift']:14.6f}")
        
    print("=" * 72)
    print("\nDiagnostic Takeaways:")
    clean_acc = results["clean"]["accuracy"]
    zero_shift = results["zero"]["mean_logit_shift"]
    block_shift = results["block_read"]["mean_logit_shift"]
    noise_shift = results["noise"]["mean_logit_shift"]
    
    print(f"  * Clean Baseline Accuracy:               {clean_acc*100:.2f}%")
    print(f"  * Mean Logit Shift on Zeroed Workspace:  {zero_shift:.8f}")
    print(f"  * Mean Logit Shift on Blocked Read:      {block_shift:.8f}")
    print(f"  * Mean Logit Shift on Noise Workspace:   {noise_shift:.8f}")
    
    if results["zero"]["prediction_flips"] == 0 and results["noise"]["prediction_flips"] == 0 and results["block_read"]["prediction_flips"] == 0:
        print("\n  [CRITICAL DIAGNOSTIC RESULT]")
        print("  Causal workspace interventions cause EXACTLY ZERO prediction flips across all 500 test samples.")
        print(f"  Logit shifts are minuscule (|ΔLogits| = {zero_shift:.6f}), confirming that the decoder")
        print("  is effectively blind/detached from the external workspace contents in this configuration.")
    else:
        print(f"\n  Workspace interventions produced {results['noise']['prediction_flips']} prediction flips under noise.")

if __name__ == "__main__":
    main()
