import sys
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from test_curriculum import build_prosqa_curriculum_records
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config, set_seed
from src.training.losses import LossComputer
from src.training.trainer import Trainer

set_seed(42)
data_dir = Path("DATA/PROSQA")

# Let's inspect native 3-hop records vs sliced records
train_3hop_raw = [x for x in json.load(open(data_dir / "prosqa_train.json")) if len(x["steps"]) == 3]
print(f"Native 3-hop train count: {len(train_3hop_raw)}")

train_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=1, max_samples=3000)
train_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=2, max_samples=3000)
train_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=3, max_samples=3000)

val_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=1, max_samples=300)
val_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=2, max_samples=300)
val_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_valid.json", depth=3, max_samples=300)

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d1 + val_d2 + val_d3)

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
    epochs=12,
    batch_size=16,
    lr=0.002,
    scheduler="none",
    checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
)
full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=42)

model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=ext_cfg)
loss_fn = LossComputer(config=full_cfg)

val_loader_d1 = DataLoader(ReasoningDataset(val_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d2 = DataLoader(ReasoningDataset(val_d2, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d3 = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

# Inspect evaluation function that prints confusion matrix
def eval_and_report(model, loader, name):
    model.eval()
    preds_all = []
    labels_all = []
    with torch.no_grad():
        for b in loader:
            logits, _ = model(b["facts"], b["fact_mask"])
            preds = logits.argmax(dim=-1)
            preds_all.extend(preds.tolist())
            labels_all.extend(b["label"].tolist())
    
    correct = sum(p == l for p, l in zip(preds_all, labels_all))
    acc = correct / len(labels_all)
    cm = Counter(zip(labels_all, preds_all)) # (true, pred)
    # cm[(0, 0)] = TN, cm[(0, 1)] = FP, cm[(1, 0)] = FN, cm[(1, 1)] = TP
    print(f"[{name}] Acc: {acc:.4%} ({correct}/{len(labels_all)}) | Preds dist: {Counter(preds_all)} | Confusion: TN={cm[(0,0)]}, FP={cm[(0,1)]}, FN={cm[(1,0)]}, TP={cm[(1,1)]}", flush=True)
    return acc

print("Evaluation of untrained model:")
eval_and_report(model, val_loader_d1, "D1")
eval_and_report(model, val_loader_d2, "D2")
eval_and_report(model, val_loader_d3, "D3")

stage1_train = train_d1
stage2_train = train_d2[:2100] + train_d1[:900]
stage3_train = train_d3[:2100] + train_d2[:450] + train_d1[:450]

trainer = Trainer(
    model=model,
    train_loader=DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
    val_loader=val_loader_d1,
    loss_fn=loss_fn,
    config=full_cfg,
)

print("\n--- Training Stage 1 (D1) ---")
for ep in range(3):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Stage 1 Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_and_report(model, val_loader_d1, "Val D1")
    eval_and_report(model, val_loader_d2, "Val D2")
    eval_and_report(model, val_loader_d3, "Val D3")

print("\n--- Training Stage 2 (D2) ---")
trainer.train_loader = DataLoader(ReasoningDataset(stage2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
trainer.val_loader = val_loader_d2
for ep in range(3, 6):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Stage 2 Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_and_report(model, val_loader_d1, "Val D1")
    eval_and_report(model, val_loader_d2, "Val D2")
    eval_and_report(model, val_loader_d3, "Val D3")

print("\n--- Training Stage 3 (D3) ---")
trainer.train_loader = DataLoader(ReasoningDataset(stage3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
trainer.val_loader = val_loader_d3
for ep in range(6, 12):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"Stage 3 Ep {ep+1}: loss={m['loss']:.4f}, acc={m['acc']:.4%}")
    eval_and_report(model, val_loader_d1, "Val D1")
    eval_and_report(model, val_loader_d2, "Val D2")
    eval_and_report(model, val_loader_d3, "Val D3")

