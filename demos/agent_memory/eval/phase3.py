"""Phase 3: the memory-tuned model (results/memory_train/s0/best.pt) vs decide-1 and decide-2, each with the phase-2
features (echoes once, contradicted-later) and the still-current gate; the tuned rule as the bar. TEST scored once.
Run once per engine: MEMORY_MODEL=<path> [MEMORY_ENGINE=decide2] python demos/agent_memory/eval/phase3.py <name>"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import phase2 as P  # noqa: E402
from memory.world import make_users  # noqa: E402
from memory.liminal_layer import ReliabilityTable, StillCurrent  # noqa: E402

name = sys.argv[1]
dev, test = make_users(400, seed=101), make_users(600, seed=202)
t1 = ReliabilityTable().fit(dev, P.KEYS + ["pets_total"]); t2 = ReliabilityTable().fit(dev, P.KEYS + ["pets_total"], v2=True)
sc = StillCurrent().fit(dev, P.KEYS)
D, T = P.run(dev, t1, t2, sc), P.run(test, t1, t2, sc)
A = [r for r in T if r["answerable"]]
out = {"engine": name, "acc_test": round(sum(r["v2"] for r in T) / len(T), 4),
       "acc_test_answerable": round(sum(r["v2"] for r in A) / len(A), 4),
       "rule_acc_test": round(sum(r["firm"] for r in T) / len(T), 4),
       "trust_no_gate_test": P.lane(T, "v2", "v2_trust")}
for g in (0.8, 0.9, 0.93):
    out[f"gate {g}"] = {"liminal_test": P.lane(T, "v2", "v2_trust", "v2_still", g),
                        "rule_test": P.lane(T, "firm", "firm_sure", "firm_still", g),
                        "liminal_dev": P.lane(D, "v2", "v2_trust", "v2_still", g)}
f = HERE / "phase3.json"
allr = json.loads(f.read_text()) if f.exists() else {}
allr[name] = out; f.write_text(json.dumps(allr, indent=1)); print(json.dumps(out))
