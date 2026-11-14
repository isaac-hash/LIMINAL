"""Stage 4e stress checks on smoke runs: T = H exactly, T = H-1, long T, longer proofs."""
import json, sys, time
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(REPO))
from scripts.stage4_ood_eval import cell_records, slots_for  # noqa: E402
from src.evaluation.ood import load_for_ood  # noqa: E402
from src.evaluation.official_eval import evaluate_official  # noqa: E402
OUT = Path(sys.argv[1]); runs = [Path(p) for p in sys.argv[2:]]  # usage: stress_eval.py OUT.json RUN...
cells = [(h, n, T) for h, n in ((8, 32), (14, 32), (24, 64)) for T in (h - 1, h, 128)] + \
        [(h, n, T) for h, n in ((32, 96), (48, 128)) for T in (h, 2 * h)]
out, t0 = [], time.time()
for run in runs:
    vocab = torch.load(run / "vocab.pt", weights_only=False)
    for h, n, T in cells:
        recs = cell_records(h, n)
        m, v = load_for_ood(run / "best.pt", vocab, num_slots=slots_for(n), reasoning_steps=T)
        with torch.no_grad():
            acc = evaluate_official(m, recs, v, split_name="synth")["accuracy"]
        out.append({"run": run.name, "hops": h, "nodes": n, "steps": T, "acc": acc})
        print(f"{run.name[:22]} h={h} n={n} T={T} acc={acc:.3f} [{time.time()-t0:.0f}s]", flush=True)
OUT.write_text(json.dumps(out, indent=1))
