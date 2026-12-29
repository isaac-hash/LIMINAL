"""Pack the per-call cache files into one JSON (reading thousands of small files from the mounted folder is slow). Resumable."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results" / ("orchestrate" if os.environ.get("ORCH_DATASET", "gsm8k") == "gsm8k" else "orchestrate_" + os.environ["ORCH_DATASET"]); C = D / "cache"; B = D / "cache_bundle.json"
t0 = time.time(); have = json.loads(B.read_text()) if B.exists() else {}
todo = [f for f in os.listdir(C) if f.endswith(".json") and f[:-5] not in have]
for f in todo:
    if time.time() - t0 > float(sys.argv[1] if len(sys.argv) > 1 else 140): break
    d = json.loads((C / f).read_text()); have[f[:-5]] = {k: d.get(k) for k in ("text", "cost", "out_tokens")}
tmp = B.with_suffix(".tmp"); tmp.write_text(json.dumps(have)); tmp.replace(B)
left = len([f for f in todo if f[:-5] not in have]); print("bundled", len(have), "left", left); sys.exit(3 if left else 0)
