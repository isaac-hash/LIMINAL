import sys
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from test_curriculum import extract_clean_facts_from_ex, build_prosqa_curriculum_records
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config, set_seed
from src.training.losses import LossComputer
from src.training.trainer import Trainer

set_seed(42)
data_dir = Path("DATA/PROSQA")

# Load native 3-hop train records
train_raw = json.load(open(data_dir / "prosqa_train.json"))
train_native_3 = []
for i, ex in enumerate(train_raw):
    if len(ex.get("steps", [])) != 3:
        continue
    facts, root_name, neg_target, q_opt0, q_opt1 = extract_clean_facts_from_ex(ex)
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    target_name = symbols[ex["target"]]
    gt = 0 if q_opt0 == target_name else 1
    cur_facts = list(facts)
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": q_opt0[:16]})
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": q_opt1[:16]})
    train_native_3.append({
        "id": f"train3_{i}",
        "task_family": "prosqa",
        "ground_truth": gt,
        "difficulty": {"num_hops": 3, "dataset": "prosqa"},
        "input_facts": cur_facts,
    })

print(f"Native 3-hop train count: {len(train_native_3)}")

train_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=1, max_samples=3000)
train_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=2, max_samples=3000)

val_raw = json.load(open(data_dir / "prosqa_valid.json"))
val_native_3 = []
for i, ex in enumerate(val_raw):
    if len(ex.get("steps", [])) != 3:
        continue
    facts, root_name, neg_target, q_opt0, q_opt1 = extract_clean_facts_from_ex(ex)
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    target_name = symbols[ex["target"]]
    gt = 0 if q_opt0 == target_name else 1
    cur_facts = list(facts)
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": q_opt0[:16]})
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": q_opt1[:16]})
    val_native_3.append({
        "id": f"val3_{i}",
        "task_family": "prosqa",
        "ground_truth": gt,
        "difficulty": {"num_hops": 3, "dataset": "prosqa"},
        "input_facts": cur_facts,
    })

test_raw = json.load(open(data_dir / "prosqa_test.json"))
test_native_3 = []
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
    test_native_3.append({
        "id": f"test3_{i}",
        "task_family": "prosqa",
        "ground_truth": gt,
        "difficulty": {"num_hops": 3, "dataset": "prosqa"},
        "input_facts": cur_facts,
    })

print(f"Native 3-hop val: {len(val_native_3)}, test: {len(test_native_3)}")

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_native_3 + val_native_3 + test_native_3)

# Test with latent_slots=16, latent_dim=64, reasoning_steps=4 (or 5)
model_cfg = ModelConfig(
    type="graph",
    latent_slots=16,
    latent_dim=64,
    num_classes=2,
    reasoning_steps=4,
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
    epochs=12,
    batch_size=16,
    lr=0.002,
    scheduler="none",
    checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
)
full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=42)

model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=ext_cfg)
loss_fn = LossComputer(config=full_cfg)

test_loader = DataLoader(ReasoningDataset(test_native_3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader = DataLoader(ReasoningDataset(val_native_3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

def eval_loader(loader, name):
    model.eval()
    correct, total = 0, 0
    preds_all = []
    with torch.no_grad():
        for b in loader:
            logits, _ = model(b["facts"], b["fact_mask"])
            preds = logits.argmax(dim=-1)
            preds_all.extend(preds.tolist())
            correct += (preds == b["label"]).sum().item()
            total += b["label"].size(0)
    acc = correct / total
    print(f"[{name}] Acc: {acc:.4%} ({correct}/{total}) | Preds: {Counter(preds_all)}", flush=True)
    return acc

stage1_train = train_d1[:2500]
stage2_train = train_d2[:2000] + train_d1[:500]
stage3_train = train_native_3[:3500] + train_d2[:500] + train_d1[:500]

trainer = Trainer(
    model=model,
    train_loader=DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
    val_loader=val_loader,
    loss_fn=loss_fn,
    config=full_cfg,
)

print("\n--- Stage 1 (D1) 3 epochs ---")
for ep in range(3):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_loader(val_loader, "Val D3")

print("\n--- Stage 2 (D2) 3 epochs ---")
trainer.train_loader = DataLoader(ReasoningDataset(stage2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(3, 6):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_loader(val_loader, "Val D3")

print("\n--- Stage 3 (Native D3) 6 epochs ---")
trainer.train_loader = DataLoader(ReasoningDataset(stage3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(6, 12):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_loader(val_loader, "Val D3")
    eval_loader(test_loader, "Test D3")
