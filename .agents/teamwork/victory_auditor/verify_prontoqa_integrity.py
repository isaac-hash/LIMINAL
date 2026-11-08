import json
from pathlib import Path
from src.data.prontoqa_adapter import ProntoQAAdapter

adapter = ProntoQAAdapter()

# 1. Test prosqa_test.json
test_records = adapter.load_prosqa_curriculum(
    "DATA/PROSQA/prosqa_test.json", depth=3, max_samples=500, seed=42
)

print(f"Total test records: {len(test_records)}")
labels = [r["ground_truth"] for r in test_records]
print(f"Label distribution: 0={labels.count(0)}, 1={labels.count(1)}")

# 2. Check if neg_target_name added any statements
raw_path = Path("DATA/PROSQA/prosqa_test.json")
with open(raw_path, "r", encoding="utf-8") as f:
    raw = json.load(f)

if isinstance(raw, dict):
    items = list(raw.items())
else:
    items = [(str(i), ex) for i, ex in enumerate(raw)]

diff_count = 0
for ex_id, ex in items[:500]:
    symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
    root_name = symbols[ex.get("root", 0)]
    neg_target_name = symbols[ex.get("neg_target", 0)]
    
    # parse statements
    context = ex.get("question", ex.get("context", ex.get("story", "")))
    import re
    from src.data.prontoqa_adapter import _IS_A_RE
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
    
    fwd_adj = {}
    parsed_stmts = []
    for sent in raw_sentences:
        if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE):
            continue
        m = _IS_A_RE.match(sent)
        if m:
            subj, obj = m.group(1).lower(), m.group(2).lower()
            fwd_adj.setdefault(subj, []).append(obj)
            parsed_stmts.append((subj, obj))
            
    visited = {root_name}
    q = [root_name]
    while q:
        curr = q.pop(0)
        for nbr in fwd_adj.get(curr, []):
            if nbr not in visited:
                visited.add(nbr)
                q.append(nbr)
                
    relevant_visited_only = visited
    relevant_with_neg = visited | {neg_target_name}
    
    stmts_visited = [s for s in parsed_stmts if s[0] in relevant_visited_only and s[1] in relevant_visited_only]
    stmts_neg = [s for s in parsed_stmts if s[0] in relevant_with_neg and s[1] in relevant_with_neg]
    
    if stmts_visited != stmts_neg:
        diff_count += 1

print(f"Diff count between visited and visited | {{neg_target_name}}: {diff_count}")

# 3. Check train / test leakage
train_records = adapter.load_prosqa_curriculum(
    "DATA/PROSQA/prosqa_train.json", depth=3, max_samples=None, seed=42
)
train_ids = {r["id"].split("_d")[0] for r in train_records}
test_ids = {r["id"].split("_d")[0] for r in test_records}
overlap = train_ids.intersection(test_ids)
print(f"Train/Test ID overlap: {len(overlap)}")
