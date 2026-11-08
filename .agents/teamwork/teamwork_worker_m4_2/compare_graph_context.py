import sys
sys.path.insert(0, ".")
import json
import re
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter, _IS_A_RE

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]
rem298   = [ex for ex in raw_te if len(ex.get("steps", [])) > 3]

ex_exact = exact202[0]
ex_rem = rem298[0]

def inspect_ex(ex, name):
    print(f"\n================ {name} ================")
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    root = symbols[ex["root"]]
    target = symbols[ex["target"]]
    neg_target = symbols[ex["neg_target"]]
    print(f"root={root}, target={target}, neg_target={neg_target}")
    print(f"steps: {ex['steps']}")
    
    # parse all statements in question
    context = ex["question"]
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
    
    # Find all statements mentioning target or neg_target
    target_stmts = [s for s in raw_sentences if target in s.lower()]
    neg_stmts = [s for s in raw_sentences if neg_target in s.lower()]
    print(f"\nStatements mentioning target '{target}':")
    for s in target_stmts:
        print("  ", s)
    print(f"\nStatements mentioning neg_target '{neg_target}':")
    for s in neg_stmts:
        print("  ", s)

inspect_ex(ex_exact, "Exact 202 Sample 0 (target=sterpus, neg=hilpus)")
inspect_ex(ex_rem, "Remaining 298 Sample 0 (target=shumpus, d3_target=jelpus, neg=gerpus)")
