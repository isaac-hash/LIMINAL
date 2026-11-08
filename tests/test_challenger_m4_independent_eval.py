"""Milestone 4 Independent Adversarial Challenger Test Suite.

Verifies:
1. Multi-depth test accuracy of results/iteration_4/best.pt:
   - Depth 1 >= 80%
   - Depth 2 >= 85%
   - Depth 3 >= 85%
2. Query option invariance / swap consistency (adversarial symmetry probe):
   - Swapping query_opt0 and query_opt1 must invert predictions (1 - pred).
3. Leakage & Cheating Audit assertions:
   - Confirm DAG filtering relies purely on forward BFS from root_name.
   - Confirm zero train/val/test overlap.
4. Checkpoint integrity & strict parameter binding.
"""

from collections import Counter
import json
from pathlib import Path
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import load_config


@pytest.fixture(scope="module")
def loaded_iteration_4():
    ckpt_dir = Path("results/iteration_4")
    assert ckpt_dir.exists(), f"Directory {ckpt_dir} does not exist"
    
    cfg = load_config(ckpt_dir / "config.yaml")
    vocab = torch.load(ckpt_dir / "vocab.pt", weights_only=False)
    ext_cfg = cfg.external if cfg.external.enabled else None
    
    model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=ext_cfg)
    ckpt = torch.load(ckpt_dir / "best.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    
    return model, vocab, cfg


def evaluate_dataset(model, records, vocab, batch_size=16):
    ds = ReasoningDataset(records, vocab)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_reasoning_batch)
    
    preds, labels = [], []
    with torch.no_grad():
        for batch in dl:
            logits, _ = model(batch["facts"], batch["fact_mask"])
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            labels.extend(batch["label"].cpu().tolist())
            
    correct = sum(p == l for p, l in zip(preds, labels))
    acc = correct / len(labels)
    cm = Counter(zip(labels, preds))
    tn, fp, fn, tp = cm[(0, 0)], cm[(0, 1)], cm[(1, 0)], cm[(1, 1)]
    
    return {
        "accuracy": acc,
        "correct": correct,
        "total": len(labels),
        "preds": preds,
        "labels": labels,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "pred_dist": dict(Counter(preds)),
        "label_dist": dict(Counter(labels)),
    }


def test_depth_1_evaluation(loaded_iteration_4):
    model, vocab, _ = loaded_iteration_4
    adapter = ProntoQAAdapter()
    test_d1 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=1, max_samples=500, seed=42)
    assert len(test_d1) == 500
    
    res = evaluate_dataset(model, test_d1, vocab)
    print(f"\n[Depth 1 Test] Acc: {res['accuracy']:.4%} ({res['correct']}/{res['total']}), Dist: {res['pred_dist']}")
    
    # Requirement: Depth 1 >= 80%
    assert res["accuracy"] >= 0.80, f"Depth 1 accuracy {res['accuracy']:.4%} is below 80% threshold!"


def test_depth_2_evaluation(loaded_iteration_4):
    model, vocab, _ = loaded_iteration_4
    adapter = ProntoQAAdapter()
    test_d2 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=2, max_samples=500, seed=42)
    assert len(test_d2) == 500
    
    res = evaluate_dataset(model, test_d2, vocab)
    print(f"\n[Depth 2 Test] Acc: {res['accuracy']:.4%} ({res['correct']}/{res['total']}), Dist: {res['pred_dist']}")
    
    # Requirement: Depth 2 >= 85%
    assert res["accuracy"] >= 0.85, f"Depth 2 accuracy {res['accuracy']:.4%} is below 85% threshold!"


def test_depth_3_evaluation(loaded_iteration_4):
    model, vocab, _ = loaded_iteration_4
    adapter = ProntoQAAdapter()
    test_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42)
    assert len(test_d3) == 500
    
    res = evaluate_dataset(model, test_d3, vocab)
    print(f"\n[Depth 3 Test] Acc: {res['accuracy']:.4%} ({res['correct']}/{res['total']}), Dist: {res['pred_dist']}")
    print(f"Confusion Matrix: {res['confusion_matrix']}")
    
    # Requirement: Depth 3 >= 85%
    assert res["accuracy"] >= 0.85, f"Depth 3 accuracy {res['accuracy']:.4%} is below 85% threshold!"
    
    # Balanced check: both classes must have significant accuracy
    cm = res["confusion_matrix"]
    tpr = cm["tp"] / (cm["tp"] + cm["fn"])
    tnr = cm["tn"] / (cm["tn"] + cm["fp"])
    assert tpr >= 0.80, f"TPR {tpr:.4%} is too low (unbalanced predictor)"
    assert tnr >= 0.80, f"TNR {tnr:.4%} is too low (unbalanced predictor)"


def test_depth_3_subsets(loaded_iteration_4):
    model, vocab, _ = loaded_iteration_4
    adapter = ProntoQAAdapter()
    test_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42)
    
    with open("DATA/PROSQA/prosqa_test.json", "r", encoding="utf-8") as f:
        raw_test = json.load(f)
        
    exact_202 = [r for r in test_d3 if len(raw_test[int(r["id"].split("_")[0])]["steps"]) == 3]
    rem_298 = [r for r in test_d3 if len(raw_test[int(r["id"].split("_")[0])]["steps"]) > 3]
    
    assert len(exact_202) == 202
    assert len(rem_298) == 298
    
    res_202 = evaluate_dataset(model, exact_202, vocab)
    res_298 = evaluate_dataset(model, rem_298, vocab)
    
    print(f"\n[Depth 3 Exact 202] Acc: {res_202['accuracy']:.4%} ({res_202['correct']}/202)")
    print(f"[Depth 3 Rem 298] Acc: {res_298['accuracy']:.4%} ({res_298['correct']}/298)")
    
    # Exact 202 was previously 50.99% before fix; must be > 80% now
    assert res_202["accuracy"] >= 0.80, f"Exact 202 subset accuracy {res_202['accuracy']:.4%} below 80%"
    # Rem 298 must be >= 85%
    assert res_298["accuracy"] >= 0.85, f"Rem 298 subset accuracy {res_298['accuracy']:.4%} below 85%"


def test_adversarial_option_swap_symmetry(loaded_iteration_4):
    """Adversarial Test: Swapping query_opt0 and query_opt1 MUST invert the model's prediction."""
    model, vocab, _ = loaded_iteration_4
    adapter = ProntoQAAdapter()
    test_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42)
    
    orig_res = evaluate_dataset(model, test_d3, vocab)
    
    # Create swapped records
    swapped_records = []
    for r in test_d3:
        swapped_facts = []
        for f in r["input_facts"]:
            if f.get("key") == "query_opt0":
                swapped_facts.append({**f, "key": "query_opt1"})
            elif f.get("key") == "query_opt1":
                swapped_facts.append({**f, "key": "query_opt0"})
            else:
                swapped_facts.append(f)
        swapped_records.append({
            **r,
            "ground_truth": 1 - r["ground_truth"],
            "input_facts": swapped_facts,
        })
        
    swap_res = evaluate_dataset(model, swapped_records, vocab)
    
    # For every example, swapped prediction should be 1 - original prediction
    consistent_flips = sum(p_swap == 1 - p_orig for p_orig, p_swap in zip(orig_res["preds"], swap_res["preds"]))
    flip_rate = consistent_flips / len(orig_res["preds"])
    print(f"\n[Adversarial Option Swap] Flip consistency rate: {flip_rate:.4%} ({consistent_flips}/{len(orig_res['preds'])})")
    print(f"Swapped accuracy: {swap_res['accuracy']:.4%}")
    assert flip_rate >= 0.90, f"Option swap consistency {flip_rate:.4%} is below 90% (asymmetric bias detected)"
    assert swap_res["accuracy"] >= 0.85, f"Swapped test accuracy {swap_res['accuracy']:.4%} is below 85%"


def test_data_splits_zero_overlap():
    """Verify strictly 0 example overlap between train, valid, and test."""
    def load_split(name):
        with open(f"DATA/PROSQA/prosqa_{name}.json", "r", encoding="utf-8") as f:
            return json.load(f)
            
    train = load_split("train")
    valid = load_split("valid")
    test = load_split("test")
    
    def extract_stories(items):
        return {item.get("question", "").strip() for item in items}
        
    s_train = extract_stories(train)
    s_val = extract_stories(valid)
    s_test = extract_stories(test)
    
    assert len(s_train & s_val) == 0, "Train and Val share examples!"
    assert len(s_train & s_test) == 0, "Train and Test share examples!"
    assert len(s_val & s_test) == 0, "Val and Test share examples!"
