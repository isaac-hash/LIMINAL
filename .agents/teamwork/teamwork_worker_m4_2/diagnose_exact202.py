import sys
sys.path.insert(0, ".")
import json
import re
from collections import Counter
from src.data.prontoqa_adapter import _IS_A_RE

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]
rem298   = [ex for ex in raw_te if len(ex.get("steps", [])) > 3]

print(f"Exact 202 count: {len(exact202)}, Remaining count: {len(rem298)}")

# Inspect properties of exact 202
print("\n--- Exact 202 sample 0 ---")
ex0 = exact202[0]
print("steps:", ex0["steps"])
print("root:", ex0["root"], "target:", ex0["target"], "neg_target:", ex0["neg_target"])
symbols0 = [s.lower() for s in ex0["idx_to_symbol"]]
print("symbols root:", symbols0[ex0["root"]], "target:", symbols0[ex0["target"]], "neg_target:", symbols0[ex0["neg_target"]])
q0 = ex0.get("question", "")
print("question end:", q0[-80:])
m0 = re.search(r"Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?", q0)
if m0:
    print(f"question parse: root={m0.group(1)}, opt0={m0.group(2)}, opt1={m0.group(3)}")
    target_name = symbols0[ex0["target"]]
    print(f"target_name={target_name}, is opt0==target? {m0.group(2).lower() == target_name}")

print("\n--- Remaining 298 sample 0 ---")
ex_r0 = rem298[0]
print("steps:", ex_r0["steps"])
print("root:", ex_r0["root"], "target:", ex_r0["target"], "neg_target:", ex_r0["neg_target"])
symbols_r0 = [s.lower() for s in ex_r0["idx_to_symbol"]]
print("symbols root:", symbols_r0[ex_r0["root"]], "target:", symbols_r0[ex_r0["target"]], "neg_target:", symbols_r0[ex_r0["neg_target"]])
q_r0 = ex_r0.get("question", "")
print("question end:", q_r0[-80:])
m_r0 = re.search(r"Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?", q_r0)
if m_r0:
    print(f"question parse: root={m_r0.group(1)}, opt0={m_r0.group(2)}, opt1={m_r0.group(3)}")
    target_name = symbols_r0[ex_r0["target"]]
    print(f"target_name={target_name}, is opt0==target? {m_r0.group(2).lower() == target_name}")
