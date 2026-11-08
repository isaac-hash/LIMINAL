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

# Find first sample in tr_exact with GT=1
ex_gt1 = [c for c in tr_exact if c["ground_truth"] == 1][0]
print(f"Sample id: {ex_gt1['id']}, GT: {ex_gt1['ground_truth']}")
print("Proof trace:", ex_gt1["proof_trace"])
print("Query facts:", [f for f in ex_gt1['input_facts'] if 'query' in f['key']])

b = collate_reasoning_batch([ReasoningDataset([ex_gt1], vocab)[0]])
with torch.no_grad():
    V_0 = model.encoder(b["facts"], b["fact_mask"])
    E_0 = model._build_relation_edges(b["facts"], b["fact_mask"], V_0.dtype)
    
    root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
    print(f"root: {root_s.item()}, opt0: {o0_s.item()}, opt1: {o1_s.item()}")
    
    V = V_0
    A = torch.ones((1, 16))
    layer = model.workspace.msg_layers[0]
    for step in range(1, 5):
        V = layer(V, E_0, A)
        h_r = V[0, root_s.item()]
        h_0 = V[0, o0_s.item()]
        h_1 = V[0, o1_s.item()]
        print(f"\n--- Step {step} ---")
        print(f"cos(root, opt0 [distractor]) = {torch.cosine_similarity(h_r, h_0, dim=0):.4f}")
        print(f"cos(root, opt1 [TARGET])     = {torch.cosine_similarity(h_r, h_1, dim=0):.4f}")
        diff0 = torch.norm(h_r - h_0).item()
        diff1 = torch.norm(h_r - h_1).item()
        print(f"||root - opt0 [distractor]|| = {diff0:.4f}, ||root - opt1 [TARGET]|| = {diff1:.4f}")
        
    decoder_input = torch.cat([h_r, h_0, h_1, h_r - h_0, h_r - h_1], dim=-1).unsqueeze(0)
    logits = model.decoder(decoder_input)
    print(f"\nDecoder logits: {logits.tolist()}, Pred: {logits.argmax(-1).item()}, GT: {ex_gt1['ground_truth']}")
