import json

with open("DATA/PROSQA/prosqa_train.json") as f:
    data = json.load(f)[:10]

for i, ex in enumerate(data):
    syms = ex["idx_to_symbol"]
    r = syms[ex["root"]]
    t = syms[ex["target"]]
    n = syms[ex["neg_target"]]
    print(f"Ex {i} (len steps={len(ex['steps'])}): root={r} target={t} neg={n}")
    for s_idx, s in enumerate(ex["steps"]):
        print(f"   step[{s_idx}]: {s}")
