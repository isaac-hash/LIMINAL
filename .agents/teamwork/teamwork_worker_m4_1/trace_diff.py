import sys
from pathlib import Path
sys.path.insert(0, str(Path('.')))
import torch
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig

vocab = torch.load('results/iteration_4/vocab.pt', weights_only=False)
adapter = ProntoQAAdapter()

train_d3 = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_train.json', depth=3, max_samples=100, seed=42)
import json
with open('DATA/PROSQA/prosqa_train.json') as f:
    raw_tr = json.load(f)

# Find first exact 3 and first more 3 in train_d3
ex3_sample = [r for r in train_d3 if len(raw_tr[int(r['id'].split('_')[0])]['steps']) == 3][0]
mo3_sample = [r for r in train_d3 if len(raw_tr[int(r['id'].split('_')[0])]['steps']) > 3][0]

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
model = ReasoningModel(config=mcfg, vocab=vocab, external_config=ecfg)
ckpt = torch.load('results/iteration_4/best.pt', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'], strict=True)
model.eval()

def trace_sample(sample, label_name):
    print(f"\n==================== {label_name} ====================")
    idx = int(sample['id'].split('_')[0])
    raw = raw_tr[idx]
    print("Raw steps:", raw['steps'])
    print("Curriculum trace:", sample['proof_trace'][-1])
    print("Curriculum label:", sample['ground_truth'])
    
    b = collate_reasoning_batch([ReasoningDataset([sample], vocab)[0]])
    with torch.no_grad():
        root_s, opt0_s, opt1_s = model._query_slots(b['facts'], b['fact_mask'])
        print(f"Slots: root={root_s.item()}, opt0={opt0_s.item()}, opt1={opt1_s.item()}")
        
        # Run encoder
        V_0 = model.encoder(b['facts'], b['fact_mask'])
        # Run workspace
        E_0 = model._build_relation_edges(b['facts'], b['fact_mask'], V_0.dtype)
        print(f"E_0 non-zero edges count: {(E_0 > 0).sum().item()}")
        print(f"E_0 from opt0 ({opt0_s.item()}): {(E_0[0, opt0_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
        print(f"E_0 to opt0 ({opt0_s.item()}): {(E_0[0, :, opt0_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")
        print(f"E_0 from opt1 ({opt1_s.item()}): {(E_0[0, opt1_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
        print(f"E_0 to opt1 ({opt1_s.item()}): {(E_0[0, :, opt1_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")
        print(f"E_0 from root ({root_s.item()}): {(E_0[0, root_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
        print(f"E_0 to root ({root_s.item()}): {(E_0[0, :, root_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")
        
        out, _ = model(b['facts'], b['fact_mask'])
        print(f"Logits: {out.squeeze(0).tolist()}, Pred: {out.argmax(-1).item()}, Label: {b['label'].item()}")

trace_sample(ex3_sample, "TRAIN EXACT 3")
trace_sample(mo3_sample, "TRAIN MORE THAN 3")
