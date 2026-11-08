import sys
sys.path.insert(0, ".")
import json
import re
from src.data.prontoqa_adapter import ProntoQAAdapter

with open("DATA/PROSQA/prosqa_train.json") as f:
    raw_tr = json.load(f)

ex0 = raw_tr[0] # exact 3
ex1 = raw_tr[1] # more 3

def inspect_graph(ex, name):
    print(f"\n===== {name} =====")
    context = ex["question"]
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    root = symbols[ex["root"]]
    target = symbols[ex["target"]]
    neg = symbols[ex["neg_target"]]
    print(f"root: {root}, target: {target}, neg_target: {neg}")
    print(f"steps: {ex['steps']}")
    
    # check in-degree and out-degree of all symbols in the story
    in_edges = {s: [] for s in symbols}
    out_edges = {s: [] for s in symbols}
    for sent in raw_sentences:
        m = re.match(r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are)(?: a| an)? ([A-Za-z]+)\.", sent, re.IGNORECASE)
        if m:
            s, o = m.group(1).lower(), m.group(2).lower()
            if s in symbols and o in symbols:
                out_edges[s].append(o)
                in_edges[o].append(s)
                
    print(f"Target '{target}': in={in_edges[target]}, out={out_edges[target]}")
    print(f"Neg_target '{neg}': in={in_edges[neg]}, out={out_edges[neg]}")
    if name == "MORE 3":
        # check steps[2]
        d3_target = ex['steps'][2].split()[-1].rstrip('.').lower()
        print(f"D3_Target '{d3_target}': in={in_edges[d3_target]}, out={out_edges[d3_target]}")

inspect_graph(ex0, "EXACT 3")
inspect_graph(ex1, "MORE 3")
