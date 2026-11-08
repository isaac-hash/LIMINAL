import sys
from pathlib import Path
sys.path.insert(0, str(Path('.')))
import json
import re
from src.data.prontoqa_adapter import ProntoQAAdapter, _IS_A_RE

with open('DATA/PROSQA/prosqa_train.json') as f:
    raw = json.load(f)

adapter = ProntoQAAdapter()

mo3 = [ex for ex in raw if len(ex['steps']) > 3][0]
fm, _ = adapter._example_to_facts(mo3, clean=True)

symbols = [s.lower() for s in mo3['idx_to_symbol']]
step_sent = mo3['steps'][2]
m_step = _IS_A_RE.match(step_sent)
target_name = m_step.group(2).lower()
neg_target_name = symbols[mo3['neg_target']]
root_name = symbols[mo3['root']]

print(f"More 3: root={root_name}, target_name={target_name}, neg_target={neg_target_name}")
print("More 3 steps:", mo3['steps'])

target_facts = [f for f in fm if f['entity'] == target_name or f['key'] == target_name]
neg_facts = [f for f in fm if f['entity'] == neg_target_name or f['key'] == neg_target_name]

print(f"Facts mentioning target ({target_name}): {len(target_facts)}")
for f in target_facts:
    print("  ", f)
print(f"Facts mentioning neg_target ({neg_target_name}): {len(neg_facts)}")
for f in neg_facts:
    print("  ", f)
