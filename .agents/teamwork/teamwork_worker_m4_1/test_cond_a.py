import sys
from pathlib import Path
import json
import torch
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

train_d1 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=1, max_samples=2500)
train_d2 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=2, max_samples=2500)
train_d3 = build_prosqa_curriculum_records(data_dir / "prosqa_train.json", depth=3, max_samples=2500)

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
    reasoning_steps=4,
    num_msg_layers=1,
    encoder_routing="entity",
    relation_edges=True,
    readout_mode="invariant",
    query_readout=True,
)
ext_cfg = ExternalConfig(enabled=False)
train_cfg = TrainingConfig(
    epochs=12,
    batch_size=16,
    lr=0.002,
    scheduler="none",
    checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
)
full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=42)

model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=None)
loss_fn = LossComputer(config=full_cfg)

val_loader_d1 = DataLoader(ReasoningDataset(val_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d2 = DataLoader(ReasoningDataset(val_d2, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_loader_d3 = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

stage1_train = train_d1
stage2_train = train_d2[:1750] + train_d1[:750]
stage3_train = train_d3[:1750] + train_d2[:375] + train_d1[:375]

trainer = Trainer(
    model=model,
    train_loader=DataLoader(ReasoningDataset(stage1_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
    val_loader=val_loader_d1,
    loss_fn=loss_fn,
    config=full_cfg,
)

print("\n--- Condition A Curriculum Run ---")
for epoch in range(12):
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
            
    m = trainer._train_epoch(epoch)
    acc_d1 = trainer.evaluate(val_loader_d1)["acc"]
    acc_d2 = trainer.evaluate(val_loader_d2)["acc"]
    acc_d3 = trainer.evaluate(val_loader_d3)["acc"]
    print(f"Ep {epoch+1:02d} (S{stage}): loss={m['loss']:.4f}, acc={m['acc']:.4%} | Val D1={acc_d1:.4%}, D2={acc_d2:.4%}, D3={acc_d3:.4%}", flush=True)
