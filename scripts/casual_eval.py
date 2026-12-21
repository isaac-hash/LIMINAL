"""LIMINAL (fresh-data x40, conf) on DeBERTa-extracted casual-speech graphs. Usage: casual_eval.py <extractor_dir>"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from conf_exp import acc, build, ece, model_overrides, predict
from src.data.prosqa_noisy import bfs_decision, to_records
from src.data.prosqa_official import build_official_vocab
torch.set_num_threads(4)
d = ROOT / "results/text_pipeline" / sys.argv[1]
out = {}
for t in ("test_in", "casual_test", "casual_test_unseen"):
    raw = pickle.loads((d / f"_raw_{t}.pkl").read_bytes())
    row = {"bfs_thresh": float(np.mean([bfs_decision(r, "thresh") for r in raw]))}
    for proc in ("liminal", "gin"):
        a = []
        for s in (0, 1):
            ck = ROOT / f"results/overfit/conf_{proc}_s{s}_online_e40/best.pt"
            if not ck.exists():
                continue
            recs = to_records(raw, "conf", "test", seed=s * 10 + 2); vocab = build_official_vocab(recs, 32)
            m = build(model_overrides("conf", proc, 8), vocab); m.load_state_dict(torch.load(ck))
            p, y = predict(m, recs, vocab); a.append(acc(p, y))
        if a:
            row[proc] = float(np.mean(a))
    out[t] = row; print(t, row)
(d / "casual_eval.json").write_text(json.dumps(out, indent=1))
