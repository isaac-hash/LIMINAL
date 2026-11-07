"""Test 3: Reasoning Horizon Diagnostics.

Evaluates trained Condition A and Condition B models across different
reasoning step horizons T in [2, 4, 6, 8, 12] on the 500 ProsQA test samples.

Measures:
  - Accuracy overall and per hop (k = 3, 4, 5, 6)
  - Logit dynamics across step horizons
  - Whether extending steps without retraining breaks majority-class collapse
"""

import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ModelConfig, ExternalConfig
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel


def evaluate_horizon(model, dataloader, steps, device="cpu"):
    # Set reasoning steps (bypassing frozen dataclass constraint for dynamic diagnostic evaluation)
    object.__setattr__(model.workspace.config, "reasoning_steps", steps)
    model.eval()
    
    total = 0
    correct = 0
    hop_correct = {3: 0, 4: 0, 5: 0, 6: 0}
    hop_total = {3: 0, 4: 0, 5: 0, 6: 0}
    
    pred_class_counts = {0: 0, 1: 0}
    
    with torch.no_grad():
        for batch in dataloader:
            facts = batch["facts"].to(device)
            fact_mask = batch["fact_mask"].to(device)
            targets = batch["label"].to(device)
            metadata = batch["metadata"]
            
            logits, info = model(facts, fact_mask)
            preds = logits.argmax(dim=-1)
            
            for p in preds.cpu().tolist():
                pred_class_counts[p] += 1
                
            for pred, tgt, meta in zip(preds, targets, metadata):
                k = meta.get("difficulty", {}).get("num_hops", 3)
                is_corr = (pred == tgt).item()
                if is_corr:
                    correct += 1
                    hop_correct[k] = hop_correct.get(k, 0) + 1
                total += 1
                hop_total[k] = hop_total.get(k, 0) + 1
                
    acc = correct / total if total > 0 else 0.0
    return {
        "steps": steps,
        "acc": acc,
        "hop_acc": {k: hop_correct[k] / hop_total[k] if hop_total[k] > 0 else 0.0 for k in [3, 4, 5, 6]},
        "class_counts": pred_class_counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="DATA/PROSQA")
    args = parser.parse_args()
    
    vocab = torch.load("results/prosqa_cond_B/vocab.pt", weights_only=False)
    adapter = ProntoQAAdapter()
    test_records = adapter.load_prosqa_from_json(Path(args.data_dir) / "prosqa_test.json")
    dataset = ReasoningDataset(test_records, vocab)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)
    
    print("=" * 75)
    print("  TEST 3: REASONING HORIZON DIAGNOSTICS (T in [2, 4, 6, 8, 12])")
    print("  Evaluating whether varying reasoning steps alters predictive behavior")
    print("=" * 75)
    
    horizons = [2, 4, 6, 8, 12]
    
    for cond_name, ckpt_dir in [("Condition A (Internal-Only)", "results/prosqa_cond_A"),
                                ("Condition B (Always-On External)", "results/prosqa_cond_B")]:
        config_path = Path(ckpt_dir) / "config.yaml"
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
        
        print(f"\n--- {cond_name} ---")
        print(f"{'Steps (T)':<10} | {'Acc (All)':<10} | {'Hop 3':<8} | {'Hop 4':<8} | {'Hop 5':<8} | {'Hop 6':<8} | {'Pred Class (0/1)':<18}")
        print("-" * 75)
        
        for T in horizons:
            res = evaluate_horizon(model, dataloader, steps=T, device="cpu")
            h = res["hop_acc"]
            counts = f"{res['class_counts'][0]}/{res['class_counts'][1]}"
            print(f"{T:<10} | {res['acc']*100:6.2f}%    | {h[3]*100:5.1f}%  | {h[4]*100:5.1f}%  | {h[5]*100:5.1f}%  | {h[6]*100:5.1f}%  | {counts:<18}")
            
    print("=" * 75)


if __name__ == "__main__":
    main()
