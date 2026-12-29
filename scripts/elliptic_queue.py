"""Run every Elliptic config in order (cheapest first), resuming across time slices. --report prints the table."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import elliptic_bench as E
CONFIGS = [(m, f, s) for f in ("all", "local") for m in ("rf", "mlp", "gcn", "gin", "gat", "liminal") for s in (0, 1, 2)]
def tag(m, f, s): return f"{m}{'_T3' if m == 'liminal' else ''}_{f}_s{s}"
if "--report" in sys.argv:
    import statistics as st
    for f in ("all", "local"):
        print(f"\\n== {f} features ==")
        for m in ("rf", "mlp", "gcn", "gin", "gat", "liminal"):
            rs = [json.loads((E.OUT / f"{tag(m, f, s)}.json").read_text()) for s in (0, 1, 2) if (E.OUT / f"{tag(m, f, s)}.json").exists()]
            if not rs: continue
            g = lambda k, part="test": [r[part][k] for r in rs]
            ms = lambda v: f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "")
            print(f"{m:8s} n={len(rs)} params={rs[0]['params']}  test F1 {ms(g('f1'))}  P {ms(g('precision'))}  R {ms(g('recall'))}  AUC {ms(g('auc'))}  | val F1 {ms(g('f1','val'))}")
    sys.exit()
t0 = time.time(); budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150
for m, f, s in CONFIGS:
    if (E.OUT / f"{tag(m, f, s)}.json").exists(): continue
    left = budget - (time.time() - t0)
    if left < 20: break
    r = E.run(m, f, s, 400, left, 3)
    print(json.dumps({k: r[k] for k in r if k not in ("test_by_timestep",)}))
    if "paused_at_epoch" in r: break
left = [tag(*c) for c in CONFIGS if not (E.OUT / f"{tag(*c)}.json").exists()]
print(f"[{len(CONFIGS) - len(left)}/{len(CONFIGS)} done] next: {left[0] if left else 'none'}")
