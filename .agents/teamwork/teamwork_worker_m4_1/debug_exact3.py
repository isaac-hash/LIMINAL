import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import json
from src.data.prontoqa_adapter import ProntoQAAdapter

with open('DATA/PROSQA/prosqa_test.json') as f:
    raw = json.load(f)

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3)

# Let's check how many facts and what relations are in exact3 vs more3:
exact3_facts_len = []
more3_facts_len = []

for c in cur:
    idx = int(c['id'].split('_')[0])
    ex = raw[idx]
    if len(ex['steps']) == 3:
        exact3_facts_len.append(len(c['input_facts']))
    else:
        more3_facts_len.append(len(c['input_facts']))

print(f"Exact3 mean facts: {sum(exact3_facts_len)/len(exact3_facts_len):.1f}")
print(f"More3 mean facts: {sum(more3_facts_len)/len(more3_facts_len):.1f}")

# Check if target is in steps:
e0 = [c for c in cur if len(raw[int(c['id'].split('_')[0])]['steps']) == 3][0]
m0 = [c for c in cur if len(raw[int(c['id'].split('_')[0])]['steps']) > 3][0]

idx_e0 = int(e0['id'].split('_')[0])
idx_m0 = int(m0['id'].split('_')[0])

print("\n--- Exact 3 ---")
print("raw target index:", raw[idx_e0]['target'], "symbol:", raw[idx_e0]['idx_to_symbol'][raw[idx_e0]['target']])
print("raw neg_target index:", raw[idx_e0]['neg_target'], "symbol:", raw[idx_e0]['idx_to_symbol'][raw[idx_e0]['neg_target']])
print("raw steps:", raw[idx_e0]['steps'])
print("curriculum query trace:", e0['proof_trace'][-1])
print("curriculum facts query:", [f for f in e0['input_facts'] if 'query' in f['key']])

print("\n--- More 3 ---")
print("raw target index:", raw[idx_m0]['target'], "symbol:", raw[idx_m0]['idx_to_symbol'][raw[idx_m0]['target']])
print("raw neg_target index:", raw[idx_m0]['neg_target'], "symbol:", raw[idx_m0]['idx_to_symbol'][raw[idx_m0]['neg_target']])
print("raw steps:", raw[idx_m0]['steps'])
print("curriculum query trace:", m0['proof_trace'][-1])
print("curriculum facts query:", [f for f in m0['input_facts'] if 'query' in f['key']])
