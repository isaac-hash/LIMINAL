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
train_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=3, max_samples=100)
with open("DATA/PROSQA/prosqa_train.json") as f:
    raw_tr = json.load(f)

tr_exact = [c for c in train_d3 if len(raw_tr[int(c['id'].split('_')[0])]['steps']) == 3]
ex_gt1 = [c for c in tr_exact if c["ground_truth"] == 1][0]

b = collate_reasoning_batch([ReasoningDataset([ex_gt1], vocab)[0]])
with torch.no_grad():
    V_0 = model.encoder(b["facts"], b["fact_mask"])
    root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
    
    h_r = V_0[0, root_s.item()]
    h_0 = V_0[0, o0_s.item()]
    h_1 = V_0[0, o1_s.item()]
    print("--- Step 0 (V_0) ---")
    print(f"cos(root, opt0 [distractor]) = {torch.cosine_similarity(h_r, h_0, dim=0):.4f}")
    print(f"cos(root, opt1 [TARGET])     = {torch.cosine_similarity(h_r, h_1, dim=0):.4f}")
    print(f"||root - opt0 [distractor]|| = {torch.norm(h_r - h_0).item():.4f}")
    print(f"||root - opt1 [TARGET]||     = {torch.norm(h_r - h_1).item():.4f}")
    
    # What facts were routed to root_s (slot 14), o0_s (slot 12), o1_s (slot 9)?
    N = 16
    for idx, f in enumerate(ex_gt1['input_facts']):
        if 'entity' in f:
            e_id = vocab.entities.get(f['entity'])
            slot = e_id % N
            if slot in (root_s.item(), o0_s.item(), o1_s.item()):
                print(f"Fact {idx} -> Slot {slot}: {f}")
