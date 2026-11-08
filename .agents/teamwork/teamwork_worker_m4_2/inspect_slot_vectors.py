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

print(f"Inspecting first 10 exact 202 samples:")
for idx, ex in enumerate(exact202[:10]):
    b = collate_reasoning_batch([ReasoningDataset([ex], vocab)[0]])
    with torch.no_grad():
        out, info = model(b["facts"], b["fact_mask"])
        pred = out.argmax(-1).item()
        gt = b["label"].item()
        q0 = [f for f in ex['input_facts'] if f['key'] == 'query_opt0'][0]
        q1 = [f for f in ex['input_facts'] if f['key'] == 'query_opt1'][0]
        root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
        
        # Check decoder input diffs
        # decoder input is [h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1]
        V_final = info["V_final"]
        h_root = V_final[0, root_s.item()]
        h_o0 = V_final[0, o0_s.item()]
        h_o1 = V_final[0, o1_s.item()]
        d0_norm = torch.norm(h_root - h_o0).item()
        d1_norm = torch.norm(h_root - h_o1).item()
        cos0 = torch.cosine_similarity(h_root, h_o0, dim=0).item()
        cos1 = torch.cosine_similarity(h_root, h_o1, dim=0).item()
        
        status = "CORRECT" if pred == gt else "WRONG"
        print(f"Sample {idx:02d} ({status}): GT={gt}, Pred={pred}, Logits=[{out[0,0]:.2f}, {out[0,1]:.2f}] | "
              f"slots=({root_s.item()},{o0_s.item()},{o1_s.item()}) | "
              f"cos(root,o0)={cos0:.3f}, cos(root,o1)={cos1:.3f} | opt0={q0['op']}, opt1={q1['op']}")
