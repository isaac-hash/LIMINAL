import sys
sys.path.insert(0, ".")
import torch
import json
import re
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig

# Let's inspect Exact 202 with clean facts:
with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]
_IS_A_RE = re.compile(r"^(?:Every|Each|All)?\s*([A-Za-z]+) (?:is|are)(?: a| an)? ([A-Za-z]+)\.", re.I)

ex0 = exact202[0]
symbols = [s.lower() for s in ex0["idx_to_symbol"]]
root = symbols[ex0["root"]]
target = symbols[ex0["target"]]
neg = symbols[ex0["neg_target"]]

context = ex0["question"]
raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", context) if s.strip()]

# Build facts with bidirectional edges
facts = []
seen = set()
for sent in raw_sentences:
    if re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.I):
        continue
    m = _IS_A_RE.match(sent)
    if m:
        subj, obj = m.group(1).lower(), m.group(2).lower()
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

rec = {
    "id": "ex0", "ground_truth": 0, "difficulty": {"num_hops": 3, "dataset": "prosqa"},
    "proof_trace": ex0["steps"], "input_facts": facts
}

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

print(f"root: {root_s.item()} ({root})")
print(f"opt0: {o0_s.item()} ({target})")
print(f"opt1: {o1_s.item()} ({neg})")

# Trace message flow step-by-step
# Slot graph adjacency:
adj = (E_0[0, ..., 0] > 0).float()
print(f"Direct edge between root and opt0? {adj[root_s, o0_s].item() > 0 or adj[o0_s, root_s].item() > 0}")
print(f"Direct edge between root and opt1? {adj[root_s, o1_s].item() > 0 or adj[o1_s, root_s].item() > 0}")

# Powers of adjacency matrix show reachable paths of length k:
A_k = adj.clone()
for k in range(1, 5):
    print(f"Path length {k}:")
    print(f"  root -> opt0 paths: {A_k[root_s, o0_s].item():.0f}")
    print(f"  root -> opt1 paths: {A_k[root_s, o1_s].item():.0f}")
    A_k = torch.matmul(A_k, adj)
