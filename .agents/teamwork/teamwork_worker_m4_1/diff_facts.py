import sys
from pathlib import Path
sys.path.insert(0, str(Path('.')))
import json
from src.data.prontoqa_adapter import ProntoQAAdapter

with open('DATA/PROSQA/prosqa_test.json') as f:
    raw = json.load(f)

adapter = ProntoQAAdapter()

e0 = [ex for ex in raw if len(ex['steps']) == 3][0]
m0 = [ex for ex in raw if len(ex['steps']) > 3][0]

fe0, te0 = adapter._example_to_facts(e0, clean=True)
fm0, tm0 = adapter._example_to_facts(m0, clean=True)

print("=== Exact 3 Facts (first 25) ===")
for f in fe0[:25]:
    print(" ", f)

print("\n=== More than 3 Facts (first 25) ===")
for f in fm0[:25]:
    print(" ", f)
