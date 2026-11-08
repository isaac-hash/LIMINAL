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

print("All 500 labels:", Counter(c["ground_truth"] for c in cur))
print("Exact 202 labels:", Counter(c["ground_truth"] for c in exact202))
print("Remaining 298 labels:", Counter(c["ground_truth"] for c in rem298))
