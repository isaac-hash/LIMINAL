import sys
sys.path.insert(0, ".")
import json
import re
from collections import Counter

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]

# Check original question options vs target
orig_labels = []
for ex in exact202:
    q = ex["question"]
    m = re.search(r"Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?", q)
    if m:
        root, o0, o1 = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
        target = ex["idx_to_symbol"][ex["target"]].lower()
        neg = ex["idx_to_symbol"][ex["neg_target"]].lower()
        orig_lbl = 0 if o0 == target else 1
        orig_labels.append(orig_lbl)
    else:
        print("Question did not match regex:", q[-60:])

print(f"Original ProsQA labels for Exact 202: {Counter(orig_labels)}")
