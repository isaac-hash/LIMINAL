"""Seed ensemble for liminal/decide-2 (SUMMARY AK): average the probabilities of the 3 reach-probe seeds.

    python scripts/ensemble_eval.py ordinary      # Nigerian figures, AP orders, study-level orders, shallow worlds
    python scripts/ensemble_eval.py chains        # 20 and 32 links, far end
"""
import json, pickle, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import calibration_vs_gine as CG  # noqa: E402
import workspace_exp as W  # noqa: E402
from liminal_api import decide as D  # noqa: E402

SEEDS = [ROOT / f"results/deep_train/liminal_s{s}_reach/best.pt" for s in (0, 1, 2)]


class Ensemble(nn.Module):
    """Returns log of the mean softmax over members; the engine's softmax then gives the mean probabilities."""
    def __init__(self, paths):
        super().__init__()
        self.members = nn.ModuleList()
        for p in paths:
            m = W.Workspace("liminal", steps=12); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); m.eval()
            self.members.append(m)
        self._steps = 12

    @property
    def steps(self):
        return self._steps

    @steps.setter
    def steps(self, t):
        self._steps = t
        for m in self.members:
            m.steps = t

    def forward(self, b):
        ps = [torch.softmax(m(b), -1) for m in self.members]
        return torch.log(torch.stack(ps).mean(0).clamp_min(1e-12))


def engines():
    v1 = D.Engine(ROOT / "models/api/decide_liminal.pt")
    s0 = D.Engine(SEEDS[0])
    ens = D.Engine(SEEDS[0]); ens.model = Ensemble(SEEDS)
    return {"decide": v1, "decide-2 (seed 0)": s0, "ensemble of 3": ens}


def ordinary():
    sets = pickle.loads((ROOT / "results/workspace/_eval.pkl").read_bytes())
    want = sys.argv[2] if len(sys.argv) > 2 else None
    for name, eng in engines().items():
        if want and not name.startswith(want):
            continue
        CG.Eng = lambda n, e=eng: e
        row = {}
        for part in ("ng", "ap", "sens_study"):
            m = CG.metrics(CG.PARTS[part]("liminal"))
            row[part] = {"acc": m["accuracy"], "trust_share": m["trust_share"], "trust_errors": m["trust_errors"], "ece": m["ece"]}
        eng.model.steps = 12
        row["shallow_answer"] = round(W.evaluate(eng.model, sets["test"][:1000])["answer_exact"], 3)
        print(name, json.dumps(row), flush=True)


def chains():
    sys.argv.append("--strong")
    import deep_chain as DC
    DC.STRONG_CHAIN = True
    eng = engines()["ensemble of 3"]
    for H, T, n in ((20, 48, 60), (32, 96, 30)):
        rng = np.random.default_rng(1000 + H); ws = [DC.world(H, rng) for _ in range(n)]
        ok = cw = 0
        for req, vals, _ in ws:
            out, _ = DC.model_out(eng, req, T); v, c = out[f"q{H}"]
            ok += v == vals[H]; cw += (v != vals[H]) and c >= 0.9
        print(f"ensemble H{H} T{T}: far-end {ok/n:.3f} confident-wrong {cw/n:.3f}", flush=True)


if __name__ == "__main__":
    {"ordinary": ordinary, "chains": chains}[sys.argv[1]]()
