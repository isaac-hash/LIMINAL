"""Build the model files the API serves (run once from the repo root):

    python -m liminal_api.build_models

- models/api/decide_liminal.pt: the symbolic-workspace LIMINAL (results/workspace/liminal_s0/best.pt), copied.
- models/api/documents_liminal.pt: the RAMDocs reasoner retrained on ALL 500 RAMDocs questions (both extractors),
  with the epochs and threshold chosen by cross-validation in section R. Because it has seen all of RAMDocs, it
  must not be scored on RAMDocs again; the section R test numbers come from the model trained on the dev half only.
"""
from __future__ import annotations

import json, shutil, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "models" / "api"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "results/workspace/liminal_s0/best.pt", OUT / "decide_liminal.pt")
    d2 = ROOT / "results/deep_train/liminal_s0_reach/best.pt"   # liminal/decide-2 (SUMMARY AH)
    if d2.exists():
        shutil.copy(d2, OUT / "decide2_liminal.pt")
    import ramdocs_exp as X
    torch.set_num_threads(4)
    sel = json.loads((X.OUT / "sel_liminal.json").read_text())
    G = X.graphs()
    model, _ = X.train("liminal", 7, G, sel["epochs"])
    torch.save(model.state_dict(), OUT / "documents_liminal.pt")
    mem = ROOT / "results/memory_train/s0/best.pt"   # liminal/memory (SUMMARY AS, BD); its table is versioned in git
    if mem.exists():
        shutil.copy(mem, OUT / "memory_liminal.pt")
    man = {
        "decide": {"file": "decide_liminal.pt", "source": "results/workspace/liminal_s0/best.pt",
                   "test_quantity_acc": 0.965, "steps": 12},
        "decide-2": {"file": "decide2_liminal.pt", "source": "results/deep_train/liminal_s0_reach/best.pt",
                     "trained": "shallow worlds + chains of 2-10 links, T 6-48, per-step reach probe (SUMMARY AH)",
                     "limits": {"slots": 160, "quantities": 48, "max_factors": 400, "steps": [12, 3, 160]}},
        "documents": {"file": "documents_liminal.pt", "trained_on": "RAMDocs, all 500 questions, DeepSeek + Llama-8B extractions",
                      "epochs": sel["epochs"], "threshold": sel["thr"]}}
    if (OUT / "memory_liminal.pt").exists():
        man["memory"] = {"file": "memory_liminal.pt", "source": "results/memory_train/s0/best.pt",
                         "trained": "memory worlds with correlated staleness (SUMMARY AS)"}
        man["memory-table"] = {"file": "memory_table.json"}
    import hashlib
    for m in man.values():   # the server refuses to start on a mismatch (app._verify_models)
        m["sha256"] = hashlib.sha256((OUT / m["file"]).read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("saved", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
