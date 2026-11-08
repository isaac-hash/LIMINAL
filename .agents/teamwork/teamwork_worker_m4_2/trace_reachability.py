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
ex0 = cur[0] # sample 0

b = collate_reasoning_batch([ReasoningDataset([ex0], vocab)[0]])
with torch.no_grad():
    V_0 = model.encoder(b["facts"], b["fact_mask"])
    E_0 = model._build_relation_edges(b["facts"], b["fact_mask"], V_0.dtype)
    print("E_0 shape:", E_0.shape)
    
    # Check all edges in E_0
    N = 16
    edges = (E_0[0, ..., 0] > 0).nonzero().tolist()
    print(f"Total edges in sample 0: {len(edges)}")
    
    root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
    print(f"root slot: {root_s.item()}, opt0 slot: {o0_s.item()}, opt1 slot: {o1_s.item()}")
    
    # Trace reachable slots from o0_s in E_0:
    # Remember E_0[i, j] means message flows from j to i
    # So if j is target (o0_s), who does j send to?
    # j sends to i where E_0[i, j] > 0!
    # Let's find forward flow from o0_s:
    senders = {o0_s.item()}
    for step in range(1, 5):
        next_senders = set(senders)
        for s in senders:
            receivers = (E_0[0, :, s, 0] > 0).nonzero().squeeze(-1).tolist()
            if isinstance(receivers, int): receivers = [receivers]
            next_senders.update(receivers)
        print(f"Step {step} from opt0 ({o0_s.item()}): reachable slots = {sorted(next_senders)}")
        senders = next_senders
        
    print(f"Is root ({root_s.item()}) reached from opt0 ({o0_s.item()})? {root_s.item() in senders}")

    # Trace from opt1 (o1_s):
    senders = {o1_s.item()}
    for step in range(1, 5):
        next_senders = set(senders)
        for s in senders:
            receivers = (E_0[0, :, s, 0] > 0).nonzero().squeeze(-1).tolist()
            if isinstance(receivers, int): receivers = [receivers]
            next_senders.update(receivers)
        print(f"Step {step} from opt1 ({o1_s.item()}): reachable slots = {sorted(next_senders)}")
        senders = next_senders
    print(f"Is root ({root_s.item()}) reached from opt1 ({o1_s.item()})? {root_s.item() in senders}")
