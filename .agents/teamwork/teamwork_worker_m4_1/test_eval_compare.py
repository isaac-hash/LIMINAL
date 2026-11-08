import sys, json, torch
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

d1 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=1, max_samples=3000)
d2 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=2, max_samples=3000)
d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=3, max_samples=3000)

v1 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=1, max_samples=200)
v2 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=2, max_samples=200)
v3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_valid.json", depth=3, max_samples=200)

# Load test both ways
test_cur = [r for r in adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3) if int(r["id"].split("_")[0]) in [i for i, x in enumerate(json.load(open("DATA/PROSQA/prosqa_test.json"))) if len(x["steps"]) == 3]]
test_json = [r for r in adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json", clean=True) if r["difficulty"]["num_hops"] == 3]

vocab = Vocabulary()
vocab.build_from_records(d1 + d2 + d3 + v1 + v2 + v3 + test_cur + test_json)

mcfg = ModelConfig(type="graph", latent_slots=16, latent_dim=64, reasoning_steps=4, num_classes=2, encoder_routing="entity", relation_edges=True, query_readout=True, edge_gating=True)
ecfg = ExternalConfig(enabled=True, learned_gate=True, write_rate_target=0.20, write_rate_weight=1.0, write_entropy_weight=0.05, write_probe_weight=0.10, write_sparsity_lambda=0.0)
tcfg = TrainingConfig(epochs=6, batch_size=16, lr=0.003, scheduler="none", checkpoint_dir="results/test_trial")
cfg = Config(model=mcfg, external=ecfg, training=tcfg, seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(cfg)

# Train on d1 (2 ep), d2 (2 ep), d3 (2 ep)
trainer = Trainer(model, DataLoader(ReasoningDataset(d1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch), DataLoader(ReasoningDataset(v1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch), loss_fn, cfg)

for ep in range(6):
    if ep == 2:
        trainer.train_loader = DataLoader(ReasoningDataset(d2[:2100] + d1[:900], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    elif ep == 4:
        trainer.train_loader = DataLoader(ReasoningDataset(d3[:2100] + d2[:450] + d1[:450], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    trainer._update_schedules(ep)
    trainer._train_epoch(ep)

dl_cur = DataLoader(ReasoningDataset(test_cur, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
dl_json = DataLoader(ReasoningDataset(test_json, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

acc_cur = trainer.evaluate(dl_cur)["acc"]
acc_json = trainer.evaluate(dl_json)["acc"]
print(f"Results: test_cur={acc_cur:.4%}, test_json={acc_json:.4%}")
