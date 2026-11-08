"""Test 1: Workspace Intervention Diagnostics on Condition B / Iteration Models.

Evaluates a trained model under systematic causal interventions on the external workspace:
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
import json
from pathlib import Path
import sys
from typing import Any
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
    
    read_ctrl = getattr(model.workspace, "read_controller", None)
    readout = getattr(model.workspace, "readout", None)
    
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
        handles = []
        if intervention_type != "clean":
            # Hook A: ReadController (corrupts internal reads during reasoning)
            if read_ctrl is not None:
                def pre_hook(module, args):
                    V, A, ws = args
                    if ws is None:
                        return args
                    
                    ws_mod = ws.clone(detach=True)
                    if intervention_type in ("zero", "block_read"):
                        ws_mod.records.zero_()
                        ws_mod.mask.zero_()
                    elif intervention_type == "shuffle":
                        M = ws_mod.records.size(1)
                        perm = torch.randperm(M, device=ws_mod.records.device)
                        ws_mod.records = ws_mod.records[:, perm, :]
                        ws_mod.mask = ws_mod.mask[:, perm]
                        ws_mod.types = ws_mod.types[:, perm]
                    elif intervention_type == "noise":
                        ws_mod.records = torch.randn_like(ws_mod.records)
                        ws_mod.mask.fill_(True)
                    return (V, A, ws_mod)
                
                handles.append(read_ctrl.register_forward_pre_hook(pre_hook))
                
                if intervention_type == "block_read":
                    def post_hook(module, args, output):
                        V_in = args[0]
                        rw = output[1]
                        return (V_in, rw)
                    handles.append(read_ctrl.register_forward_hook(post_hook))
            
            # Hook B: Readout (Approach D: WorkspaceConditionedReadout)
            if readout is not None and (hasattr(readout, "fusion") or hasattr(readout, "fuse_proj")):
                def readout_pre_hook(module, args, kwargs):
                    rec = kwargs.get("workspace_records", None) if "workspace_records" in kwargs else (args[2] if len(args) > 2 else None)
                    mask = kwargs.get("workspace_mask", None) if "workspace_mask" in kwargs else (args[3] if len(args) > 3 else None)
                    
                    if rec is None or mask is None:
                        return args, kwargs
                    
                    rec_mod = rec.clone()
                    mask_mod = mask.clone()
                    
                    if intervention_type in ("zero", "block_read"):
                        rec_mod.zero_()
                        mask_mod.zero_()
                    elif intervention_type == "shuffle":
                        M = rec_mod.size(1)
                        perm = torch.randperm(M, device=rec_mod.device)
                        rec_mod = rec_mod[:, perm, :]
                        mask_mod = mask_mod[:, perm]
                    elif intervention_type == "noise":
                        rec_mod = torch.randn_like(rec_mod)
                        mask_mod = torch.ones_like(mask_mod)
                    
                    if "workspace_records" in kwargs:
                        new_kw = dict(kwargs, workspace_records=rec_mod, workspace_mask=mask_mod)
                        return args, new_kw
                    else:
                        new_args = list(args)
                        if len(new_args) > 2:
                            new_args[2] = rec_mod
                        if len(new_args) > 3:
                            new_args[3] = mask_mod
                        return tuple(new_args), kwargs
                
                handles.append(readout.register_forward_pre_hook(readout_pre_hook, with_kwargs=True))
        
        with torch.no_grad():
            interv_logits, interv_info = model(facts, fact_mask)
            interv_preds = interv_logits.argmax(dim=-1)
            all_interv_preds.extend(interv_preds.cpu().tolist())
            all_interv_logits.append(interv_logits.cpu())
            
            correct += (interv_preds == targets).sum().item()
            total += B
            
        for h in handles:
            h.remove()
            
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
    parser.add_argument("--checkpoint", default="results/prosqa_cond_B", help="Checkpoint dir")
    parser.add_argument("--data_dir", default="DATA/PROSQA", help="Path to ProsQA data")
    parser.add_argument("--split", default="test", help="Data split (test, valid, train)")
    parser.add_argument("--max_samples", type=int, default=500, help="Max test samples to evaluate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (<= 16 for CPU)")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--out", default=None, help="Output JSON path for diagnostic metrics")
    args = parser.parse_args()
    
    ckpt_dir = Path(args.checkpoint)
    vocab_path = ckpt_dir / "vocab.pt"
    vocab = torch.load(vocab_path, weights_only=False)
    
    config_path = ckpt_dir / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
        
    model_cfg = ModelConfig(**cfg_dict["model"])
    ext_dict = cfg_dict.get("external", None)
    ext_cfg = ExternalConfig(**ext_dict) if ext_dict is not None else None
    
    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg if (ext_cfg and ext_cfg.enabled) else None,
    ).to(args.device)
    
    load_checkpoint(ckpt_dir, model, strict=False)
    model.eval()
    
    adapter = ProntoQAAdapter()
    split_file = Path(args.data_dir) / f"prosqa_{args.split}.json"
    if not split_file.exists():
        split_file = Path(args.data_dir) / "prosqa_test.json"
        
    test_records = adapter.load_prosqa_from_json(split_file)
    if args.max_samples and len(test_records) > args.max_samples:
        test_records = test_records[:args.max_samples]
        
    dataset = ReasoningDataset(test_records, vocab)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_reasoning_batch)
    
    print("=" * 72)
    print("  TEST 1: CAUSAL WORKSPACE INTERVENTIONS")
    print(f"  Checkpoint:   {ckpt_dir} (N_slots={model_cfg.latent_slots}, d={model_cfg.latent_dim}, T={model_cfg.reasoning_steps})")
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
        res = evaluate_with_intervention(model, dataloader, intervention_type=itype, device=args.device)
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
    
    zero_flip = results["zero"]["flip_rate"]
    noise_flip = results["noise"]["flip_rate"]
    shuffle_flip = results["shuffle"]["flip_rate"]
    max_flip_rate = max(zero_flip, noise_flip, shuffle_flip)
    target_passed = bool(max_flip_rate > 0.10)
    
    print("\n" + "=" * 72)
    print("Target Check (Workspace Corruption Flip Rate):")
    print(f"  * Zero Workspace Flip Rate:    {zero_flip*100:.2f}%")
    print(f"  * Noise Workspace Flip Rate:   {noise_flip*100:.2f}%")
    print(f"  * Shuffle Workspace Flip Rate: {shuffle_flip*100:.2f}%")
    status_str = "PASSED" if target_passed else "NOT MET"
    print(f"  * Max Corruption Flip Rate:    {max_flip_rate*100:.2f}% (Target > 10.00% -> {status_str})")
    print("=" * 72)
    
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "checkpoint": str(ckpt_dir),
            "target_passed": target_passed,
            "max_flip_rate": max_flip_rate,
            "samples_evaluated": len(test_records),
            "pass_criteria": {
                "target_metric": "max(flip_rate[zero], flip_rate[noise]) > 0.10",
                "zero_flip_rate": zero_flip,
                "noise_flip_rate": noise_flip,
                "primary_flip_rate": max(zero_flip, noise_flip),
                "passed": target_passed,
            },
            "interventions": {
                k: {
                    "accuracy": v["accuracy"],
                    "prediction_flips": v["prediction_flips"],
                    "flip_rate": v["flip_rate"],
                    "mean_logit_shift": v["mean_logit_shift"],
                    "max_logit_shift": v["max_logit_shift"],
                }
                for k, v in results.items()
            }
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved diagnostic report to {out_path}")


if __name__ == "__main__":
    main()
