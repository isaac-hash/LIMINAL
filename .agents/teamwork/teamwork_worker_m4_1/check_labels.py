import sys, json, torch
sys.path.insert(0, ".")
from src.data.prontoqa_adapter import ProntoQAAdapter
from collections import Counter

raw_test = json.load(open("DATA/PROSQA/prosqa_test.json"))
test_3 = [x for x in raw_test if len(x["steps"]) == 3]

adapter = ProntoQAAdapter()
raw_recs = [r for r in adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json", clean=True) if r["difficulty"]["num_hops"] == 3]

cur_recs = [r for r in adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)]
cur_recs_native3 = []
for r in cur_recs:
    orig_id = int(r["id"].split("_")[0])
    if len(raw_test[orig_id]["steps"]) == 3:
        cur_recs_native3.append(r)

print("Native 3 test count:", len(cur_recs_native3), len(raw_recs))

for i in range(5):
    print(f"Ex {i}: raw gt={raw_recs[i]['ground_truth']}, cur gt={cur_recs_native3[i]['ground_truth']}")
    q_raw = [f for f in raw_recs[i]["input_facts"] if "query" in f.get("key", "")]
    q_cur = [f for f in cur_recs_native3[i]["input_facts"] if "query" in f.get("key", "")]
    print(f"   raw: {q_raw}")
    print(f"   cur: {q_cur}")
