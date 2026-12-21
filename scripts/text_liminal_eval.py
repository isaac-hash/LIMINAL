"""Zero-shot transfer: LIMINAL / GIN trained on simulated confidence noise, evaluated on
graphs extracted from text by the classifiers (scripts/text_extractor.py).

    python scripts/text_liminal_eval.py
Writes results/text_pipeline/transfer_eval.json.
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from conf_exp import acc, build, ece, model_overrides, predict  # noqa: E402
from src.data.prosqa_noisy import bfs_decision, to_records  # noqa: E402
from src.data.prosqa_official import build_official_vocab  # noqa: E402

TP = ROOT / "results/text_pipeline"
EXTRACTORS = {"gru_cv": "liminal_gru", "gru_ens": "liminal_gru_ens", "deberta_cv": "liminal_deberta",
              "deberta_ens": "liminal_deberta_ens"}
MODELS = [("conf", "liminal", "results/confidence_edges_v2/conf_liminal_s{s}"),
          ("thresh", "liminal", "results/confidence_edges_v2/thresh_liminal_s{s}"),
          ("conf", "gin", "results/confidence_edges_sweep/conf_gin_s{s}_lr1e-3_wd0.1"),
          ("conf", "liminal", "results/overfit/conf_liminal_s{s}_online_e40"),
          ("conf", "gin", "results/overfit/conf_gin_s{s}_online_e40")]


def main():
    torch.set_num_threads(4)
    out = {}
    for ex_name, d in EXTRACTORS.items():
        dd = TP / d
        if not (dd / "_raw_2000_400_800.pkl").exists():
            continue
        tests = {"test_heldB": pickle.loads((dd / "_raw_2000_400_800.pkl").read_bytes())["test"],
                 "test_in": pickle.loads((dd / "_raw_test_in.pkl").read_bytes())}
        for tname, raw in tests.items():
            key = f"{ex_name}/{tname}"
            out[key] = {"bfs_thresh": float(np.mean([bfs_decision(r, "thresh") for r in raw])),
                        "bfs_clean": float(np.mean([bfs_decision(r, "clean") for r in raw]))}
            for cond, proc, pat in MODELS:
                accs, eces = [], []
                for s in range(3):
                    run = ROOT / pat.format(s=s)
                    if not (run / "best.pt").exists():
                        continue
                    recs = to_records(raw, cond, "test", seed=s * 10 + 2)
                    vocab = build_official_vocab(recs, 32)
                    m = build(model_overrides(cond, proc, 8), vocab)
                    m.load_state_dict(torch.load(run / "best.pt"))
                    p, y = predict(m, recs, vocab)
                    accs.append(acc(p, y)); eces.append(ece(p, y))
                if accs:
                    out[key][f"{cond}_{proc}" + ("_online40" if "online_e40" in pat else "")] = {"acc": float(np.mean(accs)), "per_seed": accs, "ece": float(np.mean(eces))}
            print(key, json.dumps({k: (v if not isinstance(v, dict) else round(v["acc"], 3)) for k, v in out[key].items()}))
    (TP / "transfer_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
