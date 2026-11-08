import sys
sys.path.insert(0, ".")
import json
from collections import Counter
from src.data.prontoqa_adapter import ProntoQAAdapter

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]
rem298   = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) > 3]

def get_targets(records):
    targets = []
    negs = []
    for r in records:
        q0 = [f for f in r['input_facts'] if f['key'] == 'query_opt0'][0]
        q1 = [f for f in r['input_facts'] if f['key'] == 'query_opt1'][0]
        if r['ground_truth'] == 0:
            targets.append(q0['op'])
            negs.append(q1['op'])
        else:
            targets.append(q1['op'])
            negs.append(q0['op'])
    return Counter(targets), Counter(negs)

t_202, n_202 = get_targets(exact202)
t_298, n_298 = get_targets(rem298)

print("Exact 202 targets:", t_202)
print("Exact 202 negs:", n_202)
print("Remaining 298 targets:", t_298)
print("Remaining 298 negs:", n_298)

# Check overlap of targets and negs:
exact_t_set = set(t_202.keys())
exact_n_set = set(n_202.keys())
rem_t_set = set(t_298.keys())
rem_n_set = set(n_298.keys())

print(f"\nExact targets ({len(exact_t_set)}): {sorted(exact_t_set)}")
print(f"Remaining targets ({len(rem_t_set)}): {sorted(rem_t_set)}")
print(f"Intersection of targets: {len(exact_t_set & rem_t_set)}")
print(f"Exact targets NOT in Remaining targets: {exact_t_set - rem_t_set}")
