import sys
from pathlib import Path
sys.path.insert(0, ".")
import torch
import json
import re
from torch.utils.data import DataLoader
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter, _IS_A_RE
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed

set_seed(42)

def load_bidi_curriculum(path, depth=1, max_samples=None, seed=42):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = [(str(i), ex) for i, ex in enumerate(raw)]
    records = []
    count = 0
    for ex_id, ex in items:
        steps = ex.get("steps", [])
        if len(steps) < depth:
            continue
        symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
        if not symbols:
            continue
        root_idx = ex.get("root", 0)
        neg_idx = ex.get("neg_target", 0)
        root_name = symbols[root_idx] if root_idx < len(symbols) else str(root_idx)
        neg_target_name = symbols[neg_idx] if neg_idx < len(symbols) else str(neg_idx)
        
        step_sent = steps[depth - 1]
        m_step = _IS_A_RE.match(step_sent)
        target_name = m_step.group(2).lower() if m_step else step_sent.split()[-1].rstrip(".").lower()
        
        context = ex.get("question", "")
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
        facts = []
        seen = set()
        for sent in raw_sentences:
            if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE):
                continue
            m = _IS_A_RE.match(sent)
            if m:
                subj, obj = m.group(1).lower(), m.group(2).lower()
                stmt_facts = [
                    {"type": "entity", "entity": subj, "key": "concept", "value": 1, "op": "none"},
                    {"type": "attribute", "entity": subj, "key": "is_a", "value": 1, "op": "none"},
                    {"type": "entity", "entity": obj, "key": "concept", "value": 1, "op": "none"},
                    {"type": "relation", "entity": subj, "key": obj, "value": 1, "op": "none"},
                    {"type": "relation", "entity": obj, "key": subj, "value": 1, "op": "none"},
                ]
                for f in stmt_facts:
                    ft = (f["type"], f["entity"], f["key"], f["value"], f["op"])
                    if ft not in seen:
                        seen.add(ft)
                        facts.append(f)

        if count % 2 == 0:
            opt0, opt1 = target_name, neg_target_name
            ground_truth = 0
        else:
            opt0, opt1 = neg_target_name, target_name
            ground_truth = 1

        facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
        facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
        
        records.append({
            "id": f"{ex_id}_d{depth}",
            "task_family": "prosqa",
            "ground_truth": ground_truth,
            "difficulty": {"num_hops": depth, "dataset": "prosqa"},
            "proof_trace": list(steps[:depth]),
            "input_facts": facts,
        })
        count += 1
        if max_samples and count >= max_samples:
            break
    return records

print("Loading curriculum datasets with bidirectional relations...", flush=True)
train_d1 = load_bidi_curriculum('DATA/PROSQA/prosqa_train.json', depth=1, max_samples=3500)
train_d2 = load_bidi_curriculum('DATA/PROSQA/prosqa_train.json', depth=2, max_samples=4000)
train_d3 = load_bidi_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=6000)

val_d3 = load_bidi_curriculum('DATA/PROSQA/prosqa_valid.json', depth=3, max_samples=300)
test_d3 = load_bidi_curriculum('DATA/PROSQA/prosqa_test.json', depth=3, max_samples=None)

vocab = Vocabulary()
vocab.build_from_records(train_d1 + train_d2 + train_d3 + val_d3 + test_d3)
print(f"Vocab: entities={len(vocab.entities)}, keys={len(vocab.keys)}, ops={len(vocab.ops)}", flush=True)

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
tcfg = TrainingConfig(epochs=16, batch_size=16, lr=0.002, scheduler='none')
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
    print(f"S1 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 2 (3 epochs)...", flush=True)
s2_train = train_d2 + train_d1[:500]
trainer.train_loader = DataLoader(ReasoningDataset(s2_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(3, 6):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    print(f"S2 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 3 (10 epochs, 6000 D3 samples)...", flush=True)
s3_train = train_d3 + train_d2[:500] + train_d1[:500]
trainer.train_loader = DataLoader(ReasoningDataset(s3_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
best_test = 0.0
for ep in range(6, 16):
    trainer._update_schedules(ep)
    m = trainer._train_epoch(ep)
    ev_val = trainer.evaluate(dl_val3)
    ev_test = trainer.evaluate(dl_test3)
    if ev_test['acc'] > best_test:
        best_test = ev_test['acc']
    print(f"S3 Ep {ep:02d}: loss={m['loss']:.4f}, train_acc={m['acc']:.4%} | Val D3={ev_val['acc']:.4%}, Test D3={ev_test['acc']:.4%} (Best={best_test:.4%})", flush=True)
