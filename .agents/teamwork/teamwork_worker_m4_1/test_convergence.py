import sys
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from test_curriculum import extract_clean_facts_from_ex, build_prosqa_curriculum_records
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config, set_seed
from src.training.losses import LossComputer
from src.training.trainer import Trainer

set_seed(42)
data_dir = Path("DATA/PROSQA")

# Let's slice 5000 samples for each depth
train_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=1, max_samples=5000)
train_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=2, max_samples=5000)
train_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=3, max_samples=5000)

val_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=1, max_samples=300)
val_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=2, max_samples=300)
val_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=3, max_samples=300)

test_raw = json.load(open(data_dir / "prosqa_test.json"))
test_d3 = []
for i, ex in enumerate(test_raw):
    if len(ex.get("steps", [])) != 3:
        continue
    facts, root_name, neg_target, q_opt0, q_opt1 = extract_clean_facts_from_ex(ex)
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    target_name = symbols[ex["target"]]
    gt = 0 if q_opt0 == target_name else 1
    cur_facts = list(facts)
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": q_opt0[:16]})
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": q_opt1[:16]})
    test_d3.append({
        "id": f"test_{i}",
        "task_family": "prosqa",
        "ground_truth": gt,
        "difficulty": {"num_hops": 3, "dataset": "prosqa"},
        "input_facts": cur_facts,
    })

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d1 + val_d2 + val_d3 + test_d3)

print(f"Vocab: {len(vocab.entities)} entities, {len(vocab.keys)} keys, {len(vocab.ops)} ops.")

# Test config with T=4, latent_slots=16, latent_dim=64
model_cfg = ModelConfig(
    type="graph",
    latent_slots=16,
    latent_dim=64,
    num_classes=2,
    reasoning_steps=4,
    num_msg_layers=1,
    encoder_routing="entity",
    relation_edges=True,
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
    epochs=16,
    batch_size=16,
    lr=0.003,
    scheduler="none",
    checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
)
full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=42)

model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=ext_cfg)
loss_fn = LossComputer(config=full_cfg)

val_loader_d1 = DataLoader(ReasoningDataset(val_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d2 = DataLoader(ReasoningDataset(val_d2, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d3 = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
test_loader_d3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

stage1_train = train_d1
stage2_train = train_d2[:3500] + train_d1[:1500]
stage3_train = train_d3[:3500] + train_d2[:750] + train_d1[:750]

trainer = Trainer(
    model=model,
    train_loader=DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
    val_loader=val_loader_d1,
    loss_fn=loss_fn,
    config=full_cfg,
)

print("\n--- Training ---")
for epoch in range(16):
    if epoch < 4:
        stage = 1
        if epoch == 0:
            trainer.train_loader = DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    elif epoch < 8:
        stage = 2
        if epoch == 4:
            trainer.train_loader = DataLoader(ReasoningDataset(stage2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    else:
        stage = 3
        if epoch == 8:
            trainer.train_loader = DataLoader(ReasoningDataset(stage3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)

    trainer._update_schedules(epoch)
    m = trainer._train_epoch(epoch)
    acc_d1 = trainer.evaluate(val_loader_d1)["acc"]
    acc_d2 = trainer.evaluate(val_loader_d2)["acc"]
    acc_d3 = trainer.evaluate(val_loader_d3)["acc"]
    acc_test = trainer.evaluate(test_loader_d3)["acc"]
    print(f"Ep {epoch+1:02d} (S{stage}): loss={m['loss']:.4f}, acc={m['acc']:.4%} | Val D1={acc_d1:.4%}, D2={acc_d2:.4%}, D3={acc_d3:.4%}, Test D3={acc_test:.4%}", flush=True)
