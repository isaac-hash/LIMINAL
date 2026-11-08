import sys
sys.path.insert(0, ".")
import json
import re
from collections import Counter
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import _IS_A_RE
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed
from torch.utils.data import DataLoader

with open("DATA/PROSQA/prosqa_train.json") as f:
    raw_tr = json.load(f)
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

def build_records(raw_items, depth, max_samples=None):
    records = []
    count = 0
    for ex_id, ex in enumerate(raw_items):
        steps = ex.get("steps", [])
        if len(steps) < depth: continue
        symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
        if not symbols: continue
        root_name = symbols[ex.get("root", 0)]
        neg_target_name = symbols[ex.get("neg_target", 0)]
        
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
            gt = 0
        else:
            opt0, opt1 = neg_target_name, target_name
            gt = 1
        facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
        facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
        records.append({
            "id": f"{ex_id}_d{depth}", "task_family": "prosqa", "ground_truth": gt,
            "difficulty": {"num_hops": depth, "dataset": "prosqa"},
            "proof_trace": list(steps[:depth]), "input_facts": facts
        })
        count += 1
        if max_samples and count >= max_samples: break
    return records

set_seed(42)
d1 = build_records(raw_tr, depth=1, max_samples=3000)
d2 = build_records(raw_tr, depth=2, max_samples=3500)
d3 = build_records(raw_tr, depth=3, max_samples=4000)
test3 = build_records(raw_te, depth=3, max_samples=500)

vocab = Vocabulary()
vocab.build_from_records(d1 + d2 + d3 + test3)

mcfg = ModelConfig(type='graph', latent_slots=16, latent_dim=64, num_classes=2, reasoning_steps=4,
                   num_msg_layers=1, encoder_routing='entity', relation_edges=True,
                   readout_mode='invariant', edge_gating=True, query_readout=True)
ecfg = ExternalConfig(enabled=True, learned_gate=True, write_top_k=2, read_gate=True, num_slots=16,
                      record_dim=32, write_rate_target=0.20, write_rate_weight=1.0,
                      write_entropy_weight=0.05, write_probe_weight=0.1)
cfg = Config(model=mcfg, external=ecfg, training=TrainingConfig(epochs=12, batch_size=16, lr=0.002, scheduler='none'), seed=42)

model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
loss_fn = LossComputer(config=cfg)
dl_s1 = DataLoader(ReasoningDataset(d1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
trainer = Trainer(model=model, train_loader=dl_s1, val_loader=dl_s1, loss_fn=loss_fn, config=cfg)

for ep in range(3):
    trainer._update_schedules(ep); trainer._train_epoch(ep)
trainer.train_loader = DataLoader(ReasoningDataset(d2 + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(3, 6):
    trainer._update_schedules(ep); trainer._train_epoch(ep)
trainer.train_loader = DataLoader(ReasoningDataset(d3 + d2[:500] + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(6, 12):
    trainer._update_schedules(ep); trainer._train_epoch(ep)

model.eval()
exact202 = [r for r in test3 if len(raw_te[int(r['id'].split('_')[0])]['steps']) == 3]
rem298 = [r for r in test3 if len(raw_te[int(r['id'].split('_')[0])]['steps']) > 3]

preds_202, labels_202 = [], []
with torch.no_grad():
    for b in DataLoader(ReasoningDataset(exact202, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch):
        out, _ = model(b["facts"], b["fact_mask"])
        preds_202.extend(out.argmax(-1).tolist())
        labels_202.extend(b["label"].tolist())

preds_298, labels_298 = [], []
with torch.no_grad():
    for b in DataLoader(ReasoningDataset(rem298, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch):
        out, _ = model(b["facts"], b["fact_mask"])
        preds_298.extend(out.argmax(-1).tolist())
        labels_298.extend(b["label"].tolist())

print(f"Exact 202: Acc={sum(p==l for p,l in zip(preds_202, labels_202))/len(labels_202):.4%}")
print(f"Exact 202 Preds: {Counter(preds_202)}, Labels: {Counter(labels_202)}")
print(f"Remaining 298: Acc={sum(p==l for p,l in zip(preds_298, labels_298))/len(labels_298):.4%}")
print(f"Remaining 298 Preds: {Counter(preds_298)}, Labels: {Counter(labels_298)}")

# Compare raw training D3: how many training samples have len(steps) == 3 vs > 3?
raw_tr_3 = [ex for ex in raw_tr if len(ex.get("steps", [])) == 3]
raw_tr_more = [ex for ex in raw_tr if len(ex.get("steps", [])) > 3]
print(f"Train set: exact 3 = {len(raw_tr_3)}, more than 3 = {len(raw_tr_more)}")
