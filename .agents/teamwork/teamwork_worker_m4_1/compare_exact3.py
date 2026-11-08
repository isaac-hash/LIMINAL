import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import json
from collections import Counter
from src.data.prontoqa_adapter import ProntoQAAdapter

with open('DATA/PROSQA/prosqa_test.json') as f:
    raw = json.load(f)

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3)

exact3 = [c for c in cur if len(raw[int(c['id'].split('_')[0])]['steps']) == 3]
more3 = [c for c in cur if len(raw[int(c['id'].split('_')[0])]['steps']) > 3]

print(f"Total: {len(cur)}, Exact 3: {len(exact3)}, More than 3: {len(more3)}")

# Compare an exact3 sample and a more3 sample:
e0 = exact3[0]
raw0 = raw[int(e0['id'].split('_')[0])]
m0 = more3[0]
raw_m0 = raw[int(m0['id'].split('_')[0])]

print("\n--- Exact 3 Sample 0 ---")
print("Raw question:", raw0['question'][-60:])
print("Raw steps:", raw0['steps'])
print("Raw root:", raw0['root'], "target:", raw0['target'], "neg_target:", raw0['neg_target'])
print("idx_to_symbol target:", raw0['idx_to_symbol'][raw0['target']], "neg_target:", raw0['idx_to_symbol'][raw0['neg_target']])
print("Curriculum trace:", e0['proof_trace'][-1])
print("Curriculum label:", e0['ground_truth'])
q_facts_e0 = [f for f in e0['input_facts'] if 'query' in f['key']]
print("Query facts in e0:", q_facts_e0)

print("\n--- More than 3 Sample 0 ---")
print("Raw question:", raw_m0['question'][-60:])
print("Raw steps:", raw_m0['steps'])
print("Raw root:", raw_m0['root'], "target:", raw_m0['target'], "neg_target:", raw_m0['neg_target'])
print("idx_to_symbol target:", raw_m0['idx_to_symbol'][raw_m0['target']], "neg_target:", raw_m0['idx_to_symbol'][raw_m0['neg_target']])
print("Curriculum trace:", m0['proof_trace'][-1])
print("Curriculum label:", m0['ground_truth'])
q_facts_m0 = [f for f in m0['input_facts'] if 'query' in f['key']]
print("Query facts in m0:", q_facts_m0)
