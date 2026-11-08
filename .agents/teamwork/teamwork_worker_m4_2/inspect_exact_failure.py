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

# Find first failing exact 202
for ex in exact202:
    b = collate_reasoning_batch([ReasoningDataset([ex], vocab)[0]])
    with torch.no_grad():
        out, info = model(b["facts"], b["fact_mask"])
        pred = out.argmax(-1).item()
        gt = b["label"].item()
        if pred != gt:
            print(f"=== FAILING EXACT 202 SAMPLE (id={ex['id']}) ===")
            print(f"GT: {gt}, Pred: {pred}, Logits: {out.tolist()}")
            print(f"Proof trace: {ex['proof_trace']}")
            raw_ex = raw_te[int(ex['id'].split('_')[0])]
            print("Raw steps:", raw_ex['steps'])
            print("Raw question:", raw_ex['question'][-80:])
            print("Raw root:", raw_ex['root'], "target:", raw_ex['target'], "neg_target:", raw_ex['neg_target'])
            
            # Print query facts
            q_facts = [f for f in ex['input_facts'] if 'query' in f['key']]
            print("Query facts in input:", q_facts)
            
            root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])
            print(f"Slots: root={root_s.item()}, opt0={o0_s.item()}, opt1={o1_s.item()}")
            
            # Check relation facts involving root, opt0, opt1
            for f in ex['input_facts']:
                if f['type'] == 'relation':
                    if f['entity'] in (q_facts[0]['op'], q_facts[1]['op'], q_facts[0]['entity']) or \
                       f['key'] in (q_facts[0]['op'], q_facts[1]['op'], q_facts[0]['entity']):
                        print("  Relevant relation:", f)
            break
