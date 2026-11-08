import sys
sys.path.insert(0, ".")
import torch
import json
from src.data.dataset import Vocabulary
from src.data.prontoqa_adapter import ProntoQAAdapter

vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]
rem298   = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) > 3]

def check_aliasing(records, name):
    N = 16
    aliased_root_cases = 0
    aliased_opt0_cases = 0
    aliased_opt1_cases = 0
    for r in records:
        q0 = [f for f in r['input_facts'] if f['key'] == 'query_opt0'][0]
        q1 = [f for f in r['input_facts'] if f['key'] == 'query_opt1'][0]
        root_name = q0['entity']
        opt0_name = q0['op']
        opt1_name = q1['op']
        
        root_slot = vocab.entities.get(root_name, 0) % N
        opt0_slot = vocab.entities.get(opt0_name, 0) % N
        opt1_slot = vocab.entities.get(opt1_name, 0) % N
        
        entities_in_ex = set(f['entity'] for f in r['input_facts'] if 'entity' in f)
        
        root_aliases = [e for e in entities_in_ex if e != root_name and vocab.entities.get(e, 0) % N == root_slot]
        opt0_aliases = [e for e in entities_in_ex if e != opt0_name and vocab.entities.get(e, 0) % N == opt0_slot]
        opt1_aliases = [e for e in entities_in_ex if e != opt1_name and vocab.entities.get(e, 0) % N == opt1_slot]
        
        if root_aliases: aliased_root_cases += 1
        if opt0_aliases: aliased_opt0_cases += 1
        if opt1_aliases: aliased_opt1_cases += 1
        
    print(f"[{name}] Root slot aliased by other entity: {aliased_root_cases}/{len(records)} ({aliased_root_cases/len(records):.2%})")
    print(f"[{name}] Opt0 slot aliased by other entity: {aliased_opt0_cases}/{len(records)} ({aliased_opt0_cases/len(records):.2%})")
    print(f"[{name}] Opt1 slot aliased by other entity: {aliased_opt1_cases}/{len(records)} ({aliased_opt1_cases/len(records):.2%})")

check_aliasing(exact202, "Exact 202")
check_aliasing(rem298, "Remaining 298")
