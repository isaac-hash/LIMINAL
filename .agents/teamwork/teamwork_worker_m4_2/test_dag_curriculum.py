import sys
sys.path.insert(0, ".")
import torch
import json
import re
from torch.utils.data import DataLoader
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import _IS_A_RE
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed

def load_dag_curriculum(path, depth=1, max_samples=None, seed=42, bidirectional=True):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = [(str(i), ex) for i, ex in enumerate(raw)]
    records = []
    count = 0
    for ex_id, ex in items:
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
        
        # Build DAG reachability from root
        fwd_adj = {}
        parsed_stmts = []
        for sent in raw_sentences:
            if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE):
                continue
            m = _IS_A_RE.match(sent)
            if m:
                s, o = m.group(1).lower(), m.group(2).lower()
                fwd_adj.setdefault(s, []).append(o)
                parsed_stmts.append((s, o))
                
        visited = {root_name}
        q = [root_name]
        while q:
            curr = q.pop(0)
            for nbr in fwd_adj.get(curr, []):
                if nbr not in visited:
                    visited.add(nbr)
                    q.append(nbr)
                    
        relevant = visited | {neg_target_name}
        
        facts = []
        seen = set()
        for subj, obj in parsed_stmts:
            if subj in relevant and obj in relevant:
                stmt_facts = [
                    {"type": "entity", "entity": subj, "key": "concept", "value": 1, "op": "none"},
                    {"type": "attribute", "entity": subj, "key": "is_a", "value": 1, "op": "none"},
                    {"type": "entity", "entity": obj, "key": "concept", "value": 1, "op": "none"},
                    {"type": "relation", "entity": subj, "key": obj, "value": 1, "op": "none"},
                ]
                if bidirectional:
                    stmt_facts.append({"type": "relation", "entity": obj, "key": subj, "value": 1, "op": "none"})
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

print("Loading DAG-filtered curriculum datasets...", flush=True)
set_seed(42)
d1 = load_dag_curriculum("DATA/PROSQA/prosqa_train.json", depth=1, max_samples=3000, bidirectional=True)
d2 = load_dag_curriculum("DATA/PROSQA/prosqa_train.json", depth=2, max_samples=3500, bidirectional=True)
d3 = load_dag_curriculum("DATA/PROSQA/prosqa_train.json", depth=3, max_samples=4000, bidirectional=True)
test3 = load_dag_curriculum("DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, bidirectional=True)

vocab = Vocabulary()
vocab.build_from_records(d1 + d2 + d3 + test3)
print(f"Vocab: entities={len(vocab.entities)}, keys={len(vocab.keys)}, ops={len(vocab.ops)}", flush=True)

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
dl_test = DataLoader(ReasoningDataset(test3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
trainer = Trainer(model=model, train_loader=dl_s1, val_loader=dl_test, loss_fn=loss_fn, config=cfg)

print("Stage 1 (3 epochs)...", flush=True)
for ep in range(3):
    trainer._update_schedules(ep); m = trainer._train_epoch(ep)
    print(f"S1 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 2 (3 epochs)...", flush=True)
trainer.train_loader = DataLoader(ReasoningDataset(d2 + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(3, 6):
    trainer._update_schedules(ep); m = trainer._train_epoch(ep)
    print(f"S2 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)

print("Stage 3 (6 epochs)...", flush=True)
trainer.train_loader = DataLoader(ReasoningDataset(d3 + d2[:500] + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
for ep in range(6, 12):
    trainer._update_schedules(ep); m = trainer._train_epoch(ep)
    ev = trainer.evaluate(dl_test)
    print(f"S3 Ep {ep}: loss={m['loss']:.4f}, train_acc={m['acc']:.4%} | Test D3={ev['acc']:.4%}", flush=True)

with open("DATA/PROSQA/prosqa_test.json") as f: raw_te = json.load(f)
exact202 = [r for r in test3 if len(raw_te[int(r['id'].split('_')[0])]['steps']) == 3]
rem298   = [r for r in test3 if len(raw_te[int(r['id'].split('_')[0])]['steps']) > 3]
ev_202 = trainer.evaluate(DataLoader(ReasoningDataset(exact202, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch))
ev_298 = trainer.evaluate(DataLoader(ReasoningDataset(rem298, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch))
print(f"\nFinal: All 500 Test D3={ev['acc']:.4%}, Exact 202={ev_202['acc']:.4%}, Rem 298={ev_298['acc']:.4%}", flush=True)
