"""Hands-on lab for docs/learn/LEARN_LIMINAL.md.

Every exercise runs the FROZEN Stage 4e model read-only (it is never trained here).

    python docs/learn/liminal_lab.py example     # Lab 1: what one ProsQA example looks like
    python docs/learn/liminal_lab.py watch       # Lab 2: watch the signal spread step by step
    python docs/learn/liminal_lab.py steps       # Lab 3: too few steps -> chance
    python docs/learn/liminal_lab.py ablate      # Lab 4: delete the edges -> chance
    python docs/learn/liminal_lab.py factory     # Lab 5: your own graph (a toy bill of materials)

Run from the repo root.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.train_official import reverse_relation_facts, set_reasoning_steps  # noqa: E402
from src.data.dataset import ReasoningDataset, collate_reasoning_batch  # noqa: E402
from src.data.prosqa_official import load_prosqa_official, local_name, slot_of  # noqa: E402
from src.models.frozen import load_frozen  # noqa: E402

FROZEN = "liminal-4e-reach-s1"
VALID = ROOT / "DATA" / "PROSQA" / "prosqa_valid.json"


def load_valid(n: int = 300):
    recs = load_prosqa_official(VALID, num_slots=32, seed=0, max_samples=n, bidirectional=False)
    return reverse_relation_facts(recs)          # same transform the model was trained with


def run(model, vocab, records):
    """Forward a list of records; returns (pred [B], info)."""
    batch = collate_reasoning_batch([ReasoningDataset(records, vocab)[i] for i in range(len(records))])
    with torch.no_grad():
        logits, info = model(batch["facts"], batch["fact_mask"])
    return logits.argmax(-1), info, batch


def accuracy(model, vocab, records) -> float:
    pred, _, batch = run(model, vocab, records)
    return (pred == batch["label"]).float().mean().item()


# --------------------------------------------------------------------------- labs
def lab_example():
    rec = load_valid(1)[0]
    m = rec["meta"]
    print("Proof (hidden from the model):", " -> ".join(rec["proof_trace"]))
    print(f"Hops: {rec['difficulty']['num_hops']}   nodes: {m['num_nodes']}   edges: {m['num_edges']}")
    print(f"Root: {m['root']}   options: {m['options']}   correct option index: {rec['ground_truth']}")
    print("\nThe relation facts the model sees, drawn in the direction the signal flows (sender ==> receiver).")
    print("(Stored reversed: entity=receiver, key=sender. Find a path from the root to an option by eye!)")
    for f in rec["input_facts"]:
        if f["type"] == "relation":
            print(f"  {f['key']:>4} ==> {f['entity']}")
    for f in rec["input_facts"]:
        if f["key"].startswith("query"):
            print(f"  query     root={f['entity']}  {f['key']}={f['op']}")


def lab_watch():
    rec = load_valid(1)[0]
    m = rec["meta"]
    model, vocab, _ = load_frozen(FROZEN, num_slots=32, reasoning_steps=8)
    pred, info, batch = run(model, vocab, [rec])
    # A slot is the entity's vocabulary id mod 32 (NOT the number in its name), so map both ways.
    slot = {local_name(k): slot_of(vocab, local_name(k), 32) for k in range(32)}
    name = {s: n for n, s in slot.items()}
    root, tgt, neg = slot[m["root"]], slot[m["target"]], slot[m["neg_target"]]
    probs = torch.sigmoid(model.reach_head(torch.stack(info["V_steps"]))).squeeze(-1)[:, 0]  # [T, N]
    truth, node = model.reach_targets(info["E_0"], torch.tensor([root]), len(info["V_steps"]))
    real = node[0]                                    # the probe is only trained on slots that are graph nodes
    print(f"Root {m['root']}  target {m['target']}  wrong option {m['neg_target']}   hops={rec['difficulty']['num_hops']}")
    print("step | nodes the probe says root's signal has reached (p>0.5)  | = BFS? | p(target) | p(wrong)")
    for t in range(probs.shape[0]):
        lit = [i for i in range(32) if real[i] and probs[t, i] > 0.5]
        bfs = [i for i in range(32) if real[i] and truth[t, 0, i] > 0]
        shown = " ".join(sorted((name[i] for i in lit if i != root), key=lambda x: int(x[1:])))
        print(f"{t + 1:>4} | {shown:<56} | {'yes' if lit == bfs else 'NO ':<6} | {probs[t, tgt]:.3f}     | {probs[t, neg]:.3f}")
    print(f"\nModel answer: option {pred.item()} = {m['options'][pred.item()]}  (correct: {m['target']})")


def lab_steps():
    recs = load_valid(300)
    by_hops: dict[int, list] = {}
    for r in recs:
        by_hops.setdefault(r["difficulty"]["num_hops"], []).append(r)
    model, vocab, _ = load_frozen(FROZEN, num_slots=32, reasoning_steps=8)
    print("hops  n   " + "  ".join(f"T={t:<3}" for t in (1, 2, 3, 4, 6, 8)))
    for h in sorted(by_hops):
        accs = []
        for t in (1, 2, 3, 4, 6, 8):
            set_reasoning_steps(model, t)
            accs.append(accuracy(model, vocab, by_hops[h]))
        print(f"{h:>4} {len(by_hops[h]):>3}   " + "  ".join(f"{a:.2f} " for a in accs))
    print("\nRead it as: accuracy jumps to ~1.0 exactly when T >= hops.")


def lab_ablate():
    recs = load_valid(300)
    model, vocab, _ = load_frozen(FROZEN, num_slots=32, reasoning_steps=8)
    no_edges = [{**r, "input_facts": [f for f in r["input_facts"] if f["type"] != "relation"]} for r in recs]
    print(f"with edges    : {accuracy(model, vocab, recs):.3f}")
    print(f"edges deleted : {accuracy(model, vocab, no_edges):.3f}   (should be ~0.5: the answer lives in the edges)")


def lab_factory():
    """A toy bill of materials. 'X -> Y' means 'X is used in Y', so the signal flows from a part upward."""
    used_in = [
        ("bolt_m6", "bracket"), ("bracket", "motor_mount"), ("motor_mount", "drive_unit"),
        ("drive_unit", "conveyor_A"), ("gasket", "pump"), ("pump", "coolant_loop"),
        ("sensor", "coolant_loop"), ("bearing", "pump"),
    ]
    names = sorted({n for e in used_in for n in e})
    local = {n: f"e{i}" for i, n in enumerate(names)}       # names must be local e0..eN
    question = ("bolt_m6", "conveyor_A", "coolant_loop")    # does bolt_m6 end up in conveyor_A or coolant_loop?
    root, opt0, opt1 = (local[x] for x in question)
    facts = []
    for a, b in used_in:  # written in the ProsQA *forward* format: "a is a b" == "a is used in b"
        facts += [
            {"type": "entity", "entity": local[a], "key": "concept", "value": 1, "op": "none"},
            {"type": "attribute", "entity": local[a], "key": "is_a", "value": 1, "op": "none"},
            {"type": "entity", "entity": local[b], "key": "concept", "value": 1, "op": "none"},
            {"type": "relation", "entity": local[a], "key": local[b], "value": 1, "op": "none"},
        ]
    facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": opt0})
    facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": opt1})
    rec = {"id": "factory", "task_family": "prosqa", "ground_truth": 0, "difficulty": {}, "proof_trace": [],
           "input_facts": facts}
    rec = reverse_relation_facts([rec])[0]  # the input contract: relations reversed, exactly as in training
    model, vocab, _ = load_frozen(FROZEN, num_slots=32, reasoning_steps=len(names))
    pred, _, _ = run(model, vocab, [rec])
    print(f"Q: is '{question[0]}' part of '{question[1]}' (option 0) or '{question[2]}' (option 1)?")
    print(f"LIMINAL says option {pred.item()} -> {question[1 + pred.item()]}   (truth: {question[1]})")
    print("Note: the model never saw factory data; it transfers because the question is pure reachability.")


LABS = {"example": lab_example, "watch": lab_watch, "steps": lab_steps, "ablate": lab_ablate,
        "factory": lab_factory}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in LABS:
        print(__doc__)
        sys.exit(1)
    LABS[sys.argv[1]]()
