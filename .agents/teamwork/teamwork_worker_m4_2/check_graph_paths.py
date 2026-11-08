import sys
sys.path.insert(0, ".")
import json
import re
from collections import defaultdict, deque

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw = json.load(f)

print(f"Total test examples: {len(raw)}")
fwd_reach_count = 0
undir_reach_count = 0
undir_dist_list = []

for ex in raw[:100]:
    context = ex.get("question", "")
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]
    fwd_adj = defaultdict(list)
    undir_adj = defaultdict(list)
    for sent in raw_sentences:
        m = re.match(r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are)(?: a| an)? ([A-Za-z]+)\.", sent, re.IGNORECASE)
        if m:
            s, o = m.group(1).lower(), m.group(2).lower()
            fwd_adj[s].append(o)
            undir_adj[s].append(o)
            undir_adj[o].append(s)
            
    symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
    root = symbols[ex["root"]]
    target = symbols[ex["target"]]
    neg_target = symbols[ex["neg_target"]]
    
    # Check forward reachability from root to neg_target
    q = deque([(root, 0)])
    visited = {root}
    fwd_reach = False
    while q:
        curr, d = q.popleft()
        if curr == neg_target:
            fwd_reach = True
            break
        for nbr in fwd_adj[curr]:
            if nbr not in visited:
                visited.add(nbr)
                q.append((nbr, d+1))
    if fwd_reach: fwd_reach_count += 1
    
    # Check undirected reachability from root to neg_target
    q = deque([(root, 0)])
    visited = {root}
    undir_reach = False
    undir_dist = -1
    while q:
        curr, d = q.popleft()
        if curr == neg_target:
            undir_reach = True
            undir_dist = d
            break
        for nbr in undir_adj[curr]:
            if nbr not in visited:
                visited.add(nbr)
                q.append((nbr, d+1))
    if undir_reach:
        undir_reach_count += 1
        undir_dist_list.append(undir_dist)

print(f"Fwd reach of neg_target from root: {fwd_reach_count}/100")
print(f"Undir reach of neg_target from root: {undir_reach_count}/100")
if undir_dist_list:
    from collections import Counter
    print(f"Undir distance distribution to neg_target: {Counter(undir_dist_list)}")
