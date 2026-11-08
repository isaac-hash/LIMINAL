import sys
sys.path.insert(0, ".")
import torch
import json
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import load_config

vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
cfg = load_config("results/iteration_4/config.yaml")
model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=cfg.external)
ckpt = torch.load("results/iteration_4/best.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]
rem298   = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) > 3]

def inspect_e0(ex, name):
    b = collate_reasoning_batch([ReasoningDataset([ex], vocab)[0]])
    V_0 = model.encoder(b["facts"], b["fact_mask"])
    E_0 = model._build_relation_edges(b["facts"], b["fact_mask"], V_0.dtype)
    root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
    out, info = model(b["facts"], b["fact_mask"])
    pred = out.argmax(-1).item()
    gt = b["label"].item()
    
    print(f"\n--- {name} (id={ex['id']}, GT={gt}, Pred={pred}) ---")
    print(f"slots: root={root_s.item()}, opt0={o0_s.item()}, opt1={o1_s.item()}")
    
    # Check incoming edges to root, opt0, opt1
    # Incoming to slot S: E_0[0, S, :, 0]
    print(f"Incoming edges to root (slot {root_s.item()}): {(E_0[0, root_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
    print(f"Incoming edges to opt0 (slot {o0_s.item()}): {(E_0[0, o0_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
    print(f"Incoming edges to opt1 (slot {o1_s.item()}): {(E_0[0, o1_s.item(), :, 0] > 0).nonzero().squeeze(-1).tolist()}")
    
    # Check outgoing edges from root, opt0, opt1
    # Outgoing from slot S: E_0[0, :, S, 0]
    print(f"Outgoing edges from root (slot {root_s.item()}): {(E_0[0, :, root_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")
    print(f"Outgoing edges from opt0 (slot {o0_s.item()}): {(E_0[0, :, o0_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")
    print(f"Outgoing edges from opt1 (slot {o1_s.item()}): {(E_0[0, :, o1_s.item(), 0] > 0).nonzero().squeeze(-1).tolist()}")

inspect_e0(exact202[0], "Exact 202 Sample 0 (GT=0, Pred=1 - WRONG)")
inspect_e0(exact202[1], "Exact 202 Sample 1 (GT=0, Pred=0 - CORRECT)")
inspect_e0(rem298[0],   "Rem 298 Sample 0   (GT=1, Pred=1 - CORRECT)")
inspect_e0(rem298[1],   "Rem 298 Sample 1   (GT=1, Pred=1 - CORRECT)")
