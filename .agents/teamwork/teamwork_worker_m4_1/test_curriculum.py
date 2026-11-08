import json
import re
import sys
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import _IS_A_RE
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer

def extract_clean_facts_from_ex(ex: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str, str, str]:
    q = ex.get("question", "")
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", q) if s.strip()]
    facts = []
    seen = set()
    for s in sents:
        m = _IS_A_RE.match(s)
        if m:
            subj, obj = m.group(1).lower(), m.group(2).lower()
            f1 = ("entity", subj, "concept", 1, "none")
            f2 = ("relation", subj, obj, 1, "none")
            f3 = ("entity", obj, "concept", 1, "none")
            for f in (f1, f2, f3):
                if f not in seen:
                    seen.add(f)
                    facts.append({"type": f[0], "entity": f[1], "key": f[2], "value": f[3], "op": f[4]})

    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    root_name = symbols[ex["root"]]
    neg_target_name = symbols[ex["neg_target"]]
    
    # Query match
    m = re.search(r'Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?', q)
    if m:
        r_name, opt0, opt1 = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
    else:
        r_name, opt0, opt1 = root_name, "", ""
    return facts, root_name, neg_target_name, opt0, opt1

def build_prosqa_curriculum_records(json_path: Path, depth: int, max_samples: int | None = None) -> list[dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = []
    symbols_cache = None
    count = 0
    for i, ex in enumerate(data):
        steps = ex.get("steps", [])
        if len(steps) < depth:
            continue
        
        facts, root_name, neg_target, q_opt0, q_opt1 = extract_clean_facts_from_ex(ex)
        symbols = [s.lower() for s in ex["idx_to_symbol"]]
        
        # Intermediate step target
        step_text = steps[depth - 1]
        target_name = step_text.split()[-1].rstrip(".").lower()
        
        # Balanced 50/50 assignment
        if i % 2 == 0:
            opt0, opt1 = target_name, neg_target
            gt = 0
        else:
            opt0, opt1 = neg_target, target_name
            gt = 1
            
        cur_facts = list(facts)
        cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
        cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
        
        records.append({
            "id": f"{i}_d{depth}",
            "task_family": "prosqa",
            "ground_truth": gt,
            "difficulty": {"num_hops": depth, "dataset": "prosqa"},
            "proof_trace": steps[:depth],
            "input_facts": cur_facts,
        })
        count += 1
        if max_samples and count >= max_samples:
            break
            
    return records

def test_run():
    set_seed(42)
    device = torch.device("cpu")
    data_dir = Path("DATA/PROSQA")
    
    print("Loading curriculum datasets...")
    train_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=1, max_samples=3000)
    train_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=2, max_samples=3000)
    train_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=3, max_samples=3000)
    
    val_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=1, max_samples=300)
    val_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=2, max_samples=300)
    val_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=3, max_samples=300)
    
    vocab = Vocabulary()
    vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d1 + val_d2 + val_d3)
    print(f"Unified Vocab: {len(vocab.entities)} entities, {len(vocab.keys)} keys, {len(vocab.ops)} ops.")
    
    # Cumulative mixtures
    # Stage 1: 100% D1
    stage1_train = train_d1
    # Stage 2: 70% D2 + 30% D1
    n2 = int(len(train_d2) * 0.7)
    n1_s2 = int(len(train_d1) * 0.3)
    stage2_train = train_d2[:n2] + train_d1[:n1_s2]
    # Stage 3: 70% D3 + 15% D2 + 15% D1
    n3 = int(len(train_d3) * 0.7)
    n2_s3 = int(len(train_d2) * 0.15)
    n1_s3 = int(len(train_d1) * 0.15)
    stage3_train = train_d3[:n3] + train_d2[:n2_s3] + train_d1[:n1_s3]
    
    print(f"Stage 1 train: {len(stage1_train)}, Stage 2: {len(stage2_train)}, Stage 3: {len(stage3_train)}")
    
    total_epochs = 16
    stage_boundaries = (4, 8)  # 0..3 Stage 1, 4..7 Stage 2, 8..15 Stage 3 (8 epochs on Stage 3)

    model_cfg = ModelConfig(
        type="graph",
        latent_slots=16,
        latent_dim=64,
        num_classes=2,
        reasoning_steps=6,
        num_msg_layers=1,
        encoder_routing="entity",
        relation_edges=True,
        readout_mode="invariant",
        query_readout=True,
    )
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        write_top_k=2,
        read_gate=True,
        num_slots=16,
        record_dim=32,
        write_rate_target=0.20,
        write_rate_weight=1.0,
        write_entropy_weight=0.05,
        write_probe_weight=0.10,
        write_sparsity_lambda=0.0,
    )
    train_cfg = TrainingConfig(
        epochs=total_epochs,
        batch_size=16,
        lr=0.002,
        scheduler="none",
        checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
    )
    full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=42)
    
    model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=ext_cfg).to(device)
    loss_fn = LossComputer(config=full_cfg)
    
    val_loader_d1 = DataLoader(ReasoningDataset(val_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    val_loader_d2 = DataLoader(ReasoningDataset(val_d2, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    val_loader_d3 = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    
    trainer = Trainer(
        model=model,
        train_loader=DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
        val_loader=val_loader_d1,
        loss_fn=loss_fn,
        config=full_cfg,
        device=device,
    )
    
    print(f"\n--- Starting {total_epochs}-epoch Curriculum Run ---")
    for epoch in range(total_epochs):
        if epoch < stage_boundaries[0]:
            stage = 1
            if epoch == 0:
                trainer.train_loader = DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
                trainer.val_loader = val_loader_d1
        elif epoch < stage_boundaries[1]:
            stage = 2
            if epoch == stage_boundaries[0]:
                trainer.train_loader = DataLoader(ReasoningDataset(stage2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
                trainer.val_loader = val_loader_d2
        else:
            stage = 3
            if epoch == stage_boundaries[1]:
                trainer.train_loader = DataLoader(ReasoningDataset(stage3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
                trainer.val_loader = val_loader_d3
                
        trainer._update_schedules(epoch)
        train_metrics = trainer._train_epoch(epoch)
        if trainer.scheduler is not None:
            trainer.scheduler.step()
            
        acc_d1 = trainer.evaluate(val_loader_d1)["acc"]
        acc_d2 = trainer.evaluate(val_loader_d2)["acc"]
        acc_d3 = trainer.evaluate(val_loader_d3)["acc"]
        
        print(f"Epoch {epoch+1:02d}/{total_epochs} (Stage {stage}): Train loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4%} | Val D1={acc_d1:.4%}, D2={acc_d2:.4%}, D3={acc_d3:.4%}", flush=True)

if __name__ == "__main__":
    test_run()
