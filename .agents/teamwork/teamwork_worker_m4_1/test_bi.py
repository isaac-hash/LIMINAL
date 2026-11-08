import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
import json
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed
from torch.utils.data import DataLoader

set_seed(42)
adapter = ProntoQAAdapter()

train_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=800, seed=42)
test_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3, max_samples=300, seed=42)

def make_bidirectional(records):
    new_records = []
    for r in records:
        new_facts = list(r['input_facts'])
        for f in list(r['input_facts']):
            if f['type'] == 'relation' and f['key'] != 'concept':
                new_facts.append({'type': 'relation', 'entity': f['key'], 'key': f['entity'], 'value': 1, 'op': 'none'})
        new_r = dict(r)
        new_r['input_facts'] = new_facts
        new_records.append(new_r)
    return new_records

train_bi = make_bidirectional(train_d3)
test_bi = make_bidirectional(test_d3)

vocab = Vocabulary()
vocab.build_from_records(train_bi + test_bi)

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
tcfg = TrainingConfig(epochs=4, batch_size=16, lr=0.002, scheduler='none')
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(config=cfg)

dl_tr = DataLoader(ReasoningDataset(train_bi, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
dl_te = DataLoader(ReasoningDataset(test_bi, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

trainer = Trainer(model=model, train_loader=dl_tr, val_loader=dl_te, loss_fn=loss_fn, config=cfg)
print('Starting training...')
for ep in range(4):
    m = trainer._train_epoch(ep)
    ev = trainer.evaluate(dl_te)
    print(f"Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%} | Test={ev['acc']:.4%}", flush=True)
