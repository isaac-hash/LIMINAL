import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
import json
from torch.utils.data import DataLoader
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed

set_seed(42)
adapter = ProntoQAAdapter()

with open('DATA/PROSQA/prosqa_train.json') as f:
    raw_tr = json.load(f)
with open('DATA/PROSQA/prosqa_test.json') as f:
    raw_te = json.load(f)

cur_tr = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=10000, seed=42)
cur_te = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3, max_samples=None, seed=42)

# Filter exclusively to exact 3:
exact3_tr = [c for c in cur_tr if len(raw_tr[int(c['id'].split('_')[0])]['steps']) == 3][:3000]
exact3_te = [c for c in cur_te if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]

print(f"Exact 3 Train: {len(exact3_tr)}, Exact 3 Test: {len(exact3_te)}")

vocab = Vocabulary()
vocab.build_from_records(exact3_tr + exact3_te)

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
tcfg = TrainingConfig(epochs=6, batch_size=16, lr=0.002, scheduler='none')
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(config=cfg)

dl_tr = DataLoader(ReasoningDataset(exact3_tr, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
dl_te = DataLoader(ReasoningDataset(exact3_te, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

trainer = Trainer(model=model, train_loader=dl_tr, val_loader=dl_te, loss_fn=loss_fn, config=cfg)
print("Training exact 3 exclusively for 5 epochs...")
for ep in range(5):
    m = trainer._train_epoch(ep)
    ev = trainer.evaluate(dl_te)
    print(f"Ep {ep}: loss={m['loss']:.4f}, train_acc={m['acc']:.4%} | Test={ev['acc']:.4%}")
