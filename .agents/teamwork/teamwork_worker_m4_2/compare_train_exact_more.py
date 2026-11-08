import sys
sys.path.insert(0, ".")
import json
from src.data.prontoqa_adapter import ProntoQAAdapter

adapter = ProntoQAAdapter()
train_d3 = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_train.json", depth=3, max_samples=100)
with open("DATA/PROSQA/prosqa_train.json") as f:
    raw_tr = json.load(f)

tr_exact = [c for c in train_d3 if len(raw_tr[int(c['id'].split('_')[0])]['steps']) == 3]
tr_more  = [c for c in train_d3 if len(raw_tr[int(c['id'].split('_')[0])]['steps']) > 3]

e = tr_exact[0]
m = tr_more[0]

print("=== EXACT 3 TRAIN SAMPLE 0 ===")
print("id:", e["id"])
print("steps:", raw_tr[int(e['id'].split('_')[0])]['steps'])
print("raw target:", raw_tr[int(e['id'].split('_')[0])]['target'])
print("raw neg_target:", raw_tr[int(e['id'].split('_')[0])]['neg_target'])
print("symbols:", raw_tr[int(e['id'].split('_')[0])]['idx_to_symbol'])
print("ground_truth:", e["ground_truth"])
print("query facts:", [f for f in e["input_facts"] if "query" in f["key"]])

print("\n=== MORE 3 TRAIN SAMPLE 0 ===")
print("id:", m["id"])
print("steps:", raw_tr[int(m['id'].split('_')[0])]['steps'])
print("raw target:", raw_tr[int(m['id'].split('_')[0])]['target'])
print("raw neg_target:", raw_tr[int(m['id'].split('_')[0])]['neg_target'])
print("symbols:", raw_tr[int(m['id'].split('_')[0])]['idx_to_symbol'])
print("ground_truth:", m["ground_truth"])
print("query facts:", [f for f in m["input_facts"] if "query" in f["key"]])
