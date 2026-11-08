import time
import torch
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0, ".")
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from torch.utils.data import DataLoader
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config, set_seed
from src.training.losses import LossComputer
from src.training.trainer import Trainer

set_seed(42)
adapter = ProntoQAAdapter()

# Stage 1 (D1) and Stage 2 (D2) from curriculum
d1 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=1, max_samples=3000)
d2 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=2, max_samples=3000)

# Native Depth 3 from train (7140 available)
train_all = adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_train.json", clean=True)
d3 = [r for r in train_all if r["difficulty"]["num_hops"] == 3][:3000]

v1 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=1, max_samples=200)
v2 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=2, max_samples=200)
val_all = adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_valid.json", clean=True)
v3 = [r for r in val_all if r["difficulty"]["num_hops"] == 3]

test_all = adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json", clean=True)
test_d3 = [r for r in test_all if r["difficulty"]["num_hops"] == 3]

print(f"Data sizes: D1={len(d1)}, D2={len(d2)}, D3={len(d3)} | V3={len(v3)}, Test3={len(test_d3)}")

vocab = Vocabulary()
vocab.build_from_records(d1 + d2 + d3 + v1 + v2 + v3 + test_d3)
print(f"Vocab: entities={len(vocab.entities)}, keys={len(vocab.keys)}, ops={len(vocab.ops)}")

mcfg = ModelConfig(
    type="graph",
    latent_slots=16,
    latent_dim=64,
    reasoning_steps=4,
    num_classes=2,
    encoder_routing="entity",
    relation_edges=True,
    query_readout=True,
)
ecfg = ExternalConfig(
    enabled=True,
    learned_gate=True,
    write_rate_target=0.20,
    write_rate_weight=1.0,
    write_entropy_weight=0.05,
    write_probe_weight=0.10,
    write_sparsity_lambda=0.0,
)
tcfg = TrainingConfig(
    epochs=14,
    batch_size=16,
    lr=0.002,
    scheduler="none",
    checkpoint_dir=".agents/teamwork/teamwork_worker_m4_1/test_ckpt",
)
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(cfg)

train_s1 = d1
train_s2 = d2[:2100] + d1[:900]
train_s3 = d3[:2100] + d2[:450] + d1[:450]

val_dl1 = DataLoader(ReasoningDataset(v1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_dl2 = DataLoader(ReasoningDataset(v2, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
val_dl3 = DataLoader(ReasoningDataset(v3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
test_dl3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

trainer = Trainer(
    model=model,
    train_loader=DataLoader(ReasoningDataset(train_s1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch),
    val_loader=val_dl1,
    loss_fn=loss_fn,
    config=cfg,
)

t0 = time.time()
print("Starting 14-epoch staged curriculum run (4 S1, 4 S2, 6 S3)...")
for ep in range(14):
    if ep == 4:
        print(">>> Switch to Stage 2 <<<")
        trainer.train_loader = DataLoader(ReasoningDataset(train_s2, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
        trainer.val_loader = val_dl2
    elif ep == 8:
        print(">>> Switch to Stage 3 <<<")
        trainer.train_loader = DataLoader(ReasoningDataset(train_s3, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
        trainer.val_loader = val_dl3

    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    acc1 = trainer.evaluate(val_dl1)["acc"]
    acc2 = trainer.evaluate(val_dl2)["acc"]
    acc3 = trainer.evaluate(val_dl3)["acc"]
    test_acc = trainer.evaluate(test_dl3)["acc"]
    print(f"Ep {ep+1:02d}: train_loss={m['loss']:.4f}, acc={m['acc']:.4%} | Val D1={acc1:.4%}, D2={acc2:.4%}, D3={acc3:.4%}, Test D3={test_acc:.4%}", flush=True)

print(f"Total time: {time.time()-t0:.2f}s")
