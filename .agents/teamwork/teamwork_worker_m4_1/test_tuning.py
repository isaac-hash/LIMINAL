import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from torch.utils.data import DataLoader
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed

set_seed(42)
adapter = ProntoQAAdapter()

train_d1 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=1, max_samples=3000, seed=42)
train_d2 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=2, max_samples=3000, seed=42)
train_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=3500, seed=42)

val_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_valid.json', depth=3, max_samples=300, seed=42)
test_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3, max_samples=None, seed=42)

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d3 + test_d3)

# Test with 3500 D3 samples in Stage 3 + cosine scheduler:
mcfg = ModelConfig(
    type='graph', latent_slots=16, latent_dim=64, num_classes=2,
    reasoning_steps=4, num_msg_layers=1, encoder_routing='entity',
    relation_edges=True, readout_mode='invariant', edge_gating=True, query_readout=True,
)
ecfg = ExternalConfig(
    enabled=True, learned_gate=True, write_top_k=2, read_gate=True,
    num_slots=16, record_dim=32, write_rate_target=0.20, write_rate_weight=1.0,
    write_entropy_weight=0.05, write_probe_weight=0.1,
)
tcfg = TrainingConfig(epochs=14, batch_size=16, lr=0.002, scheduler='cosine')
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(config=cfg)

dl_s1 = DataLoader(ReasoningDataset(train_d1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
dl_val3 = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
dl_test3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

trainer = Trainer(model=model, train_loader=dl_s1, val_loader=dl_val3, loss_fn=loss_fn, config=cfg)

print("Stage 1 (3 epochs)...", flush=True)
for ep in range(3):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    if trainer.scheduler is not None: trainer.scheduler.step()
    print(f"S1 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 2 (3 epochs)...", flush=True)
s2_train = train_d2 + train_d1[:500]
trainer.train_loader = DataLoader(ReasoningDataset(s2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(3, 6):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    if trainer.scheduler is not None: trainer.scheduler.step()
    print(f"S2 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 3 (8 epochs, full 3500 D3)...", flush=True)
s3_train = train_d3 + train_d2[:500] + train_d1[:500]
trainer.train_loader = DataLoader(ReasoningDataset(s3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
best_test = 0.0
for ep in range(6, 14):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    if trainer.scheduler is not None: trainer.scheduler.step()
    ev_val = trainer.evaluate(dl_val3)
    ev_test = trainer.evaluate(dl_test3)
    if ev_test['acc'] > best_test: best_test = ev_test['acc']
    lr = trainer.optimizer.param_groups[0]['lr']
    print(f"S3 Ep {ep} (lr={lr:.6f}): loss={m['loss']:.4f}, train_acc={m['acc']:.4%} | Val D3={ev_val['acc']:.4%}, Test D3={ev_test['acc']:.4%} (Best={best_test:.4%})", flush=True)
