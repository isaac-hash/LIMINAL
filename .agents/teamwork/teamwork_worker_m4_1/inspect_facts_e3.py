import sys
from pathlib import Path
sys.path.insert(0, str(Path('.')))
import json
from src.data.prontoqa_adapter import ProntoQAAdapter

with open('DATA/PROSQA/prosqa_train.json') as f:
    raw = json.load(f)

adapter = ProntoQAAdapter()

# Pick 1 Exact 3 sample and 1 More 3 sample
ex3 = [ex for ex in raw if len(ex['steps']) == 3][0]
mo3 = [ex for ex in raw if len(ex['steps']) > 3][0]

f3, _ = adapter._example_to_facts(ex3, clean=True)
fm, _ = adapter._example_to_facts(mo3, clean=True)

symbols3 = [s.lower() for s in ex3['idx_to_symbol']]
target3 = symbols3[ex3['target']]
neg_target3 = symbols3[ex3['neg_target']]
root3 = symbols3[ex3['root']]

print(f"Exact 3: root={root3}, target={target3}, neg_target={neg_target3}")
print("Exact 3 steps:", ex3['steps'])

# In Exact 3, how many facts mention target?
target_facts = [f for f in f3 if f['entity'] == target3 or f['key'] == target3]
neg_facts = [f for f in f3 if f['entity'] == neg_target3 or f['key'] == neg_target3]
root_facts = [f for f in f3 if f['entity'] == root3 or f['key'] == root3]

print(f"Facts mentioning root ({root3}): {len(root_facts)}")
print(f"Facts mentioning target ({target3}): {len(target_facts)}")
for f in target_facts:
    print("  ", f)
print(f"Facts mentioning neg_target ({neg_target3}): {len(neg_facts)}")
for f in neg_facts:
    print("  ", f)
