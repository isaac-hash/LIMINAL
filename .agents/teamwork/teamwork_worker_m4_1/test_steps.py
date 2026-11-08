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
train_d1 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=1, max_samples=1500, seed=42)
train_d2 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=2, max_samples=1500, seed=42)
train_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=2500, seed=42)

val_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_valid.json', depth=3, max_samples=200, seed=42)
test_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3, max_samples=300, seed=42)

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d3 + test_d3)

mcfg = ModelConfig(
    type='graph', latent_slots=16, latent_dim=64, num_classes=2,
    reasoning_steps=6, num_msg_layers=1, encoder_routing='entity',
    relation_edges=True, readout_mode='invariant', edge_gating=True, query_readout=True,
)
ecfg = ExternalConfig(
    enabled=True, learned_gate=True, write_top_k=2, read_gate=True,
    num_slots=16, record_dim=32, write_rate_target=0.20, write_rate_weight=1.0,
    write_entropy_weight=0.05, write_probe_weight=0.1,
)
tcfg = TrainingConfig(epochs=14, batch_size=16, lr=0.002, scheduler='none')
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(config=cfg)

# Stage 1: D1 (2 epochs)
ds_s1 = DataLoader(ReasoningDataset(train_d1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
ds_val = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
ds_test = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

trainer = Trainer(model=model, train_loader=ds_s1, val_loader=ds_val, loss_fn=loss_fn, config=cfg)
print('Training Stage 1 (2 epochs)...')
for ep in range(2):
    m = trainer._train_epoch(ep)
    print(f'S1 Ep {ep}: train loss={m["loss"]:.4f}, acc={m["acc"]:.4%}')

# Stage 2: D2 (2 epochs)
s2_train = train_d2 + train_d1[:400]
trainer.train_loader = DataLoader(ReasoningDataset(s2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
print('Training Stage 2 (2 epochs)...')
for ep in range(2, 4):
    m = trainer._train_epoch(ep)
    print(f'S2 Ep {ep}: train loss={m["loss"]:.4f}, acc={m["acc"]:.4%}')

# Stage 3: D3 (6 epochs)
s3_train = train_d3 + train_d2[:300] + train_d1[:300]
trainer.train_loader = DataLoader(ReasoningDataset(s3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
print('Training Stage 3 (6 epochs)...')
for ep in range(4, 10):
    m = trainer._train_epoch(ep)
    eval_val = trainer.evaluate(ds_val)
    eval_test = trainer.evaluate(ds_test)
    print(f'S3 Ep {ep}: train loss={m["loss"]:.4f}, acc={m["acc"]:.4%} | Val D3={eval_val["acc"]:.4%}, Test D3={eval_test["acc"]:.4%}')
