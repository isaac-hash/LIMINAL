import sys
sys.path.insert(0, ".")
import json
from src.data.prontoqa_adapter import ProntoQAAdapter

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) == 3]
rem298   = [c for c in cur if len(raw_te[int(c['id'].split('_')[0])]['steps']) > 3]

e = exact202[0]
r = rem298[0]

print("=== EXACT 202 ===")
print("id:", e["id"])
print("ground_truth:", e["ground_truth"])
print("proof_trace:", e["proof_trace"])
print("query facts:", [f for f in e["input_facts"] if "query" in f["key"]])

print("\n=== REMAINING 298 ===")
print("id:", r["id"])
print("ground_truth:", r["ground_truth"])
print("proof_trace:", r["proof_trace"])
print("query facts:", [f for f in r["input_facts"] if "query" in f["key"]])
