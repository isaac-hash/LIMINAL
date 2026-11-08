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

def load_data(mode="directed"): # mode: "directed", "reverse", "bidirectional"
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
                    ]
                    if mode in ("directed", "bidirectional"):
                        stmt_facts.append({"type": "relation", "entity": subj, "key": obj, "value": 1, "op": "none"})
                    if mode in ("reverse", "bidirectional"):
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
        
    return build_records(raw_tr, depth=1, max_samples=2000), \
           build_records(raw_tr, depth=2, max_samples=2500), \
           build_records(raw_tr, depth=3, max_samples=3000), \
           build_records(raw_te, depth=3, max_samples=500)

for mode in ["directed", "bidirectional"]:
    set_seed(42)
    d1, d2, d3, test3 = load_data(mode=mode)
    vocab = Vocabulary()
    vocab.build_from_records(d1 + d2 + d3 + test3)
    
    mcfg = ModelConfig(type='graph', latent_slots=16, latent_dim=64, num_classes=2, reasoning_steps=4,
                       num_msg_layers=1, encoder_routing='entity', relation_edges=True,
                       readout_mode='invariant', edge_gating=True, query_readout=True)
    ecfg = ExternalConfig(enabled=True, learned_gate=True, write_top_k=2, read_gate=True, num_slots=16,
                          record_dim=32, write_rate_target=0.20, write_rate_weight=1.0,
                          write_entropy_weight=0.05, write_probe_weight=0.1)
    cfg = Config(model=mcfg, external=ecfg, training=TrainingConfig(epochs=8, batch_size=16, lr=0.002, scheduler='none'), seed=42)
    
    model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
    loss_fn = LossComputer(config=cfg)
    dl_s1 = DataLoader(ReasoningDataset(d1, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    dl_test = DataLoader(ReasoningDataset(test3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    trainer = Trainer(model=model, train_loader=dl_s1, val_loader=dl_test, loss_fn=loss_fn, config=cfg)
    
    print(f"\n===== TESTING MODE: {mode.upper()} =====", flush=True)
    # Stage 1: 2 epochs
    for ep in range(2):
        trainer._update_schedules(ep)
        m = trainer._train_epoch(ep)
        print(f"S1 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)
    # Stage 2: 2 epochs
    trainer.train_loader = DataLoader(ReasoningDataset(d2 + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    for ep in range(2, 4):
        trainer._update_schedules(ep)
        m = trainer._train_epoch(ep)
        print(f"S2 Ep {ep}: loss={m['loss']:.4f}, acc={m['acc']:.4%}", flush=True)
    # Stage 3: 4 epochs
    trainer.train_loader = DataLoader(ReasoningDataset(d3 + d2[:500] + d1[:500], vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
    for ep in range(4, 8):
        trainer._update_schedules(ep)
        m = trainer._train_epoch(ep)
        ev = trainer.evaluate(dl_test)
        print(f"S3 Ep {ep}: loss={m['loss']:.4f}, train_acc={m['acc']:.4%} | Test D3={ev['acc']:.4%}", flush=True)
