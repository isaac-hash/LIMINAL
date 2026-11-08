import sys
sys.path.insert(0, ".")
import torch
import json
import re
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

ex0 = raw_te[0]
_IS_A_RE = re.compile(r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are)(?: a| an)? ([A-Za-z]+)\.", re.I)

symbols = [s.lower() for s in ex0["idx_to_symbol"]]
root = symbols[ex0["root"]]
target = symbols[ex0["target"]]
neg = symbols[ex0["neg_target"]]

context = ex0["question"]
raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]

# Build DAG adjacency
fwd_adj = {}
for s in raw_sentences:
    m = _IS_A_RE.match(s)
    if m:
        fwd_adj.setdefault(m.group(1).lower(), []).append(m.group(2).lower())

# Reachable from root
visited = {root}
q = [root]
while q:
    curr = q.pop(0)
    for nbr in fwd_adj.get(curr, []):
        if nbr not in visited:
            visited.add(nbr)
            q.append(nbr)

print("Reachable symbols from root:", len(visited), sorted(visited))
# Also include neg_target so it's in the vocab/slots
relevant_symbols = visited | {neg}
print("Total relevant symbols:", len(relevant_symbols))

# Filter sentences to only those where subj and obj are in relevant_symbols
facts = []
seen = set()
for s in raw_sentences:
    m = _IS_A_RE.match(s)
    if m:
        subj, obj = m.group(1).lower(), m.group(2).lower()
        if subj in relevant_symbols and obj in relevant_symbols:
            stmt = [
                {"type": "entity", "entity": subj, "key": "concept", "value": 1, "op": "none"},
                {"type": "attribute", "entity": subj, "key": "is_a", "value": 1, "op": "none"},
                {"type": "entity", "entity": obj, "key": "concept", "value": 1, "op": "none"},
                {"type": "relation", "entity": subj, "key": obj, "value": 1, "op": "none"},
                {"type": "relation", "entity": obj, "key": subj, "value": 1, "op": "none"},
            ]
            for f in stmt:
                ft = (f["type"], f["entity"], f["key"], f["value"], f["op"])
                if ft not in seen:
                    seen.add(ft)
                    facts.append(f)

facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": target[:16]})
facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": neg[:16]})

rec = {"id": "ex0_clean", "ground_truth": 0, "difficulty": {"num_hops": 3, "dataset": "prosqa"}, "proof_trace": ex0["steps"], "input_facts": facts}
vocab = Vocabulary()
vocab.build_from_records([rec])

mcfg = ModelConfig(type='graph', latent_slots=16, latent_dim=64, num_classes=2, reasoning_steps=4,
                   num_msg_layers=1, encoder_routing='entity', relation_edges=True,
                   readout_mode='invariant', edge_gating=True, query_readout=True)
model = ReasoningModel(config=mcfg, vocab=vocab)
b = collate_reasoning_batch([ReasoningDataset([rec], vocab)[0]])
V_0 = model.encoder(b["facts"], b["fact_mask"])
E_0 = model._build_relation_edges(b["facts"], b["fact_mask"], V_0.dtype)
root_s, o0_s, o1_s = model._query_slots(b["facts"], b["fact_mask"])

adj = (E_0[0, ..., 0] > 0).float()
print(f"root: {root_s.item()} ({root}), target: {o0_s.item()} ({target}), neg: {o1_s.item()} ({neg})")

A_k = adj.clone()
for k in range(1, 5):
    print(f"Path length {k}:")
    print(f"  root -> target ({target}) paths: {A_k[root_s, o0_s].item():.0f}")
    print(f"  root -> neg ({neg}) paths:    {A_k[root_s, o1_s].item():.0f}")
    A_k = torch.matmul(A_k, adj)
