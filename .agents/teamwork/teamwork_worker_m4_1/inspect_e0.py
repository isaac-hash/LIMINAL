import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig

vocab = torch.load('results/iteration_4/vocab.pt', weights_only=False)
adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3)
e0 = cur[0]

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

b = collate_reasoning_batch([ReasoningDataset([e0], vocab)[0]])
with torch.no_grad():
    root_s, opt0_s, opt1_s = model._query_slots(b['facts'], b['fact_mask'])
    print(f"root_slot: {root_s.item()}, opt0_slot: {opt0_s.item()}, opt1_slot: {opt1_s.item()}")
    
    # Check slot names:
    for name, eid in vocab.entities.items():
        if eid % 16 == root_s.item():
            print(f"  slot {root_s.item()} has entity: {name}")
        if eid % 16 == opt0_s.item():
            print(f"  slot {opt0_s.item()} has entity: {name}")
        if eid % 16 == opt1_s.item():
            print(f"  slot {opt1_s.item()} has entity: {name}")

    out, info = model(b['facts'], b['fact_mask'])
    print(f"Logits: {out.tolist()}, Pred: {out.argmax().item()}, True Label: {b['label'].item()}")
