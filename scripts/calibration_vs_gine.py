"""Is LIMINAL's `trust` label more trustworthy than a size-matched GINE's? (same training worlds, same engine)

    python scripts/calibration_vs_gine.py run PART      PART: synth | ap | sens_clean | sens_typical | sens_messy | sens_study | ng
    python scripts/calibration_vs_gine.py report

Models: results/workspace/liminal_s0/best.pt (= models/api/decide_liminal.pt, the production decide model) and
results/workspace/gine_s0/best.pt (GINE, ~50k params, trained on the same synthetic worlds by workspace_exp.py,
checkpoint chosen on the same validation set). Both run through liminal_api.decide.Engine, so candidate grouping,
cross-check factors, the vote fallback and the trust rule are identical; only the message-passing processor differs.

Data: synth = held-out worlds (test 4-8 quantities, test_big 9-12), raw model confidence, no engine rules.
ap = the 150 three-way-match orders (DeepSeek reads). sens_* = 600 orders per paperwork error level, perfect reading.
ng = 13 real Nigerian figures from conflicting web sources (official truth), with and without prefer-recent.

Metrics per model: accuracy; trust lane (share labelled trust, errors in it); selective risk (error among the most
confident 50/70/90%); AURC (area under the risk-coverage curve, lower = better ranking of its own mistakes); ECE
(10 bins). Paired bootstrap over worlds/orders for the differences.
"""
from __future__ import annotations

import json, pickle, random, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "demos" / "accounts_payable" / "eval"))
import workspace_exp as W  # noqa: E402
from liminal_api import decide as D  # noqa: E402

OUT = ROOT / "results" / "calibration_vs_gine"; OUT.mkdir(parents=True, exist_ok=True)
CK = {"liminal": ROOT / "results/workspace/liminal_s0/best.pt", "gine": ROOT / "results/workspace/gine_s0/best.pt"}
torch.set_num_threads(4)


def build(name):
    if name == "liminal_ln":
        import liminal_variants as LV
        m = LV.make(W, "liminal_ln", 12)
        m.load_state_dict(torch.load(CK[name], map_location="cpu", weights_only=True)); m.eval()
        return m
    if name == "liminal":
        m = W.Workspace("liminal", steps=12)
    else:
        tgt = W.n_params(W.Workspace("liminal"))
        w = min(range(32, 257, 4), key=lambda w: abs(W.n_params(W.Workspace("gine", width=w)) - tgt))
        m = W.Workspace("gine", steps=12, width=w)
    m.load_state_dict(torch.load(CK[name], map_location="cpu", weights_only=True)); m.eval()
    return m


class Eng(D.Engine):
    def __init__(self, name):     # noqa: D107 - same engine, chosen processor
        self.model = build(name)


# ---------------------------------------------------------------- items: (group, confidence, correct, trust)
def synth(name):
    m = build(name); sets = pickle.loads((ROOT / "results/workspace/_eval.pkl").read_bytes()); items = []
    with torch.no_grad():
        for split in ("test", "test_big"):
            rs = sets[split]
            for i in range(0, len(rs), 128):
                ch = rs[i:i + 128]; b = W.collate(ch)
                p = torch.softmax(m(b), -1)
                for k, r in enumerate(ch):
                    for q in range(r["Q"]):
                        n = len(r["cands"][q]); pq = p[k, q, :n]; j = int(pq.argmax())
                        items.append([f"{split}{i + k}", float(pq[j]), bool(r["cands"][q][j] == r["true"][q]), None])
    return items


def _ap_items(eng, cases, have, PM, S, tag):
    items = []
    for c in cases:
        cl = PM.claims_for(c, have)
        if not cl:
            continue
        qs = sorted({x["quantity"] for x in cl}); qty = [q for q in qs if q.startswith("qty::")]
        req = {"claims": cl, "quantities": [{"id": q, "tolerance": 0.001} for q in qs],
               "checks": [{"kind": "sum", "quantities": qty, "value": c["register"], "source": "stock register",
                           "reliability": PM.REL["register"]}] if 2 <= len(qty) <= 4 else []}
        truth = {}
        for l in c["lines"]:
            k = l["item"].split(" (")[0]; truth[f"qty::{k}"] = l["delivered"]; truth[f"price::{k}"] = l["price"]
        for d in eng.decide(D.DecideRequest(**req))["decisions"]:
            if d["quantity"] in truth:
                items.append([f"{tag}{c['id']}", d["confidence"], abs(d["value"] - truth[d["quantity"]]) < 0.5, d["trust"] == "trust"])
    return items


def ap(name):
    import standard_vs_liminal as S
    PM = S.PM
    return _ap_items(Eng(name), pickle.loads((PM.OUT / "cases.pkl").read_bytes()), PM.done(), PM, S, "ap")


def sens(name, level):
    import sensitivity as SE
    S, PM = SE.S, SE.PM
    scale, miss = SE.LEVELS[level]
    cases, have, rel = SE.make(600, scale, miss, seed=11)
    old = dict(PM.REL); PM.REL.update(rel)
    try:
        return _ap_items(Eng(name), cases, have, PM, S, level)
    finally:
        PM.REL.update(old)


def ng(name):
    eng = Eng(name); figs = json.loads((ROOT / "data/ng_figures/figures.json").read_text())["figures"]; items = []
    for f in figs:
        random.Random(f"ngfig|{f['id']}").shuffle(f["claims"])
        for prefer in (False, True):
            req = D.DecideRequest(quantities=[{"id": f["id"], "prefer_recent": prefer and f["prefer_recent"]}],
                                  claims=[{**c, "quantity": f["id"]} for c in f["claims"]])
            d = eng.decide(req)["decisions"][0]
            items.append([f"ng{f['id']}{prefer}", d["confidence"], f["accept"][0] - 1e-9 <= d["value"] <= f["accept"][1] + 1e-9,
                          d["trust"] == "trust"])
    return items


# ---------------------------------------------------------------- metrics
def metrics(items):
    conf = np.array([i[1] for i in items]); ok = np.array([i[2] for i in items], float); n = len(items)
    order = np.argsort(-conf, kind="stable"); err = 1 - ok[order]
    risk = np.cumsum(err) / np.arange(1, n + 1)
    out = {"n": n, "accuracy": round(ok.mean(), 4), "aurc": round(float(risk.mean()), 4)}
    for cov in (0.5, 0.7, 0.9):
        k = max(1, int(round(cov * n))); out[f"risk@{int(cov * 100)}"] = round(float(err[:k].mean()), 4)
    bins = np.minimum((conf * 10).astype(int), 9); ece = 0.0
    for b in range(10):
        s = bins == b
        if s.any():
            ece += s.mean() * abs(conf[s].mean() - ok[s].mean())
    out["ece"] = round(float(ece), 4)
    if items[0][3] is not None:
        t = np.array([i[3] for i in items], bool)
        out["trust_share"] = round(t.mean(), 4); out["trust_n"] = int(t.sum())
        out["trust_errors"] = int((t & (ok == 0)).sum()); out["trust_error_rate"] = round(float(1 - ok[t].mean()), 4) if t.any() else None
        out["check_accuracy"] = round(float(ok[~t].mean()), 4) if (~t).any() else None
    else:   # synthetic: the same 0.9 threshold the API uses for trust
        t = conf >= 0.9
        out["conf>=0.9_share"] = round(t.mean(), 4); out["conf>=0.9_errors"] = int((t & (ok == 0)).sum())
    return out


def paired_boot(a, b, reps=1000, seed=0):
    """a, b: items of the two models on the same quantities (same order). Bootstrap over groups."""
    groups = sorted({i[0] for i in a}); idx = {}
    for k, i in enumerate(a):
        idx.setdefault(i[0], []).append(k)
    rng = np.random.default_rng(seed); d_aurc, d_terr = [], []
    for _ in range(reps):
        ks = [k for g in rng.choice(groups, len(groups)) for k in idx[g]]
        ma, mb = metrics([a[k] for k in ks]), metrics([b[k] for k in ks])
        d_aurc.append(ma["aurc"] - mb["aurc"])
        if "trust_errors" in ma:
            d_terr.append(ma["trust_errors"] - mb["trust_errors"])
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)] if x else None
    return {"aurc_liminal_minus_gine_95ci": ci(d_aurc), "trust_errors_liminal_minus_gine_95ci": ci(d_terr)}


PARTS = {"synth": synth, "ap": ap, "ng": ng, **{f"sens_{l}": (lambda l: lambda n: sens(n, l))(l)
                                                for l in ("clean", "typical", "messy", "study")}}


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        part = sys.argv[2]
        for name in ("liminal", "gine"):
            items = PARTS[part](name)
            (OUT / f"{part}_{name}.json").write_text(json.dumps(items))
            print(part, name, json.dumps(metrics(items)), flush=True)
    else:
        rep = {}
        for part in PARTS:
            a, b = OUT / f"{part}_liminal.json", OUT / f"{part}_gine.json"
            if not (a.exists() and b.exists()):
                continue
            A, B = json.loads(a.read_text()), json.loads(b.read_text())
            assert [i[0] for i in A] == [i[0] for i in B]
            rep[part] = {"liminal": metrics(A), "gine": metrics(B), **paired_boot(A, B, reps=300 if len(A) > 20000 else 1000)}
            print(part, json.dumps(rep[part]), flush=True)
        (OUT / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
