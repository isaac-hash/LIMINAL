"""Deep-chain test: do LIMINAL and GINE carry evidence along long chains of cross-checked, conflicting figures?

    python scripts/deep_chain.py run H [--worlds 200]      # one chain length per call (H links), all T, both models
    python scripts/deep_chain.py report

World: quantities q0..qH. q0 is settled by 1-3 official claims of the true value (plus one weak decoy claim). Every
other q_k has equally strong reports for the true value and for a decoy (tier and count drawn per quantity), so
local evidence is a coin toss. Neighbours are linked by a
reliable difference check (q_k - q_{k+1} = true difference). Decoys are shifted by the same amount along the chain,
so every check fits both the true chain and the decoy chain: the only thing that breaks the tie is q0, k links away
(about 2k message-passing steps: candidate -> check -> candidate).

Both models were trained on shallow synthetic worlds (4-8 quantities, random T 6-14; workspace_exp.py) and are tested
zero-shot, through the production engine's graph builder, at T = 12 (production), 24 and 48. Slot and quantity limits
are raised for the test (both processors are slot-count agnostic). Reference: exact inference on the chain (dynamic
programming under the same likelihood: a report is right with its reliability, a check holds with its reliability).
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import workspace_exp as W  # noqa: E402
from liminal_api import decide as D  # noqa: E402
import calibration_vs_gine as CG  # noqa: E402

W.N, W.G = 160, 48            # room for long chains (shapes only; no weights depend on them)
D.N, D.G, D.MAX_FACTORS = W.N, W.G, 400
OUT = ROOT / "results" / ("deep_chain_strong" if "--strong" in sys.argv else "deep_chain"); OUT.mkdir(parents=True, exist_ok=True)
TS = (12, 24, 48)
STRONG = 0.90
STRONG_CHAIN = "--strong" in sys.argv          # variant: 3 official anchor claims and every check at the top tier


def world(H, rng):
    """Balanced local evidence: at each q_k (k >= 1) the true value and the decoy get reports of equal strength
    (same tier, same count, drawn per quantity), so only the anchor at q0 decides. Varied tiers, report counts,
    check reliabilities and anchor strength make the worlds differ for the models (they see tiers, not values)."""
    vals = [int(v) for v in rng.integers(200, 2000, H + 1)]
    delta = int(rng.choice([-1, 1]) * rng.integers(40, 160))
    claims, spec = [], []
    n_strong = 3 if STRONG_CHAIN else int(rng.integers(1, 4))
    q0 = [(STRONG, 1)] * n_strong + [(float(rng.choice([0.29, 0.43])), 0)]
    for r, t in q0:
        claims.append({"quantity": "q0", "value": vals[0] + (0 if t else delta), "reliability": r, "source": "s"})
    spec.append(q0)
    for k in range(1, H + 1):
        tier = float(rng.choice([0.43, 0.59, 0.72])); cnt = int(rng.integers(1, 3))
        rep = [(tier, 1)] * cnt + [(tier, 0)] * cnt
        for r, t in rep:
            claims.append({"quantity": f"q{k}", "value": vals[k] + (0 if t else delta), "reliability": r, "source": "s"})
        spec.append(rep)
    rng.shuffle(claims)
    crel = [0.90 if STRONG_CHAIN else float(rng.choice([0.72, 0.90])) for _ in range(H)]
    checks = [{"kind": "diff", "quantities": [f"q{k}", f"q{k + 1}"], "value": vals[k] - vals[k + 1], "tolerance": 0.0005,
               "source": "ledger", "reliability": crel[k]} for k in range(H)]
    req = {"quantities": [{"id": f"q{k}", "tolerance": 0.0005} for k in range(H + 1)], "claims": claims, "checks": checks}
    return req, vals, (spec, crel)


def exact(spec, crel):
    """Posterior that each quantity takes its true value: two states (true / decoy), exact DP along the chain."""
    def lik(rep, s):
        p = 1.0
        for r, t in rep:
            p *= r if (t == 1) == (s == 0) else (1 - r) / 2
        return p
    pair = lambda r, a, b: r if a == b else (1 - r) / 2
    H = len(crel)
    fw = [np.array([lik(spec[0], 0), lik(spec[0], 1)])]
    for k in range(1, H + 1):
        fw.append(np.array([lik(spec[k], s) * sum(fw[-1][a] * pair(crel[k - 1], a, s) for a in (0, 1)) for s in (0, 1)]))
        fw[-1] /= fw[-1].sum()
    bw = [np.ones(2)]
    for k in range(H, 0, -1):
        bw.insert(0, np.array([sum(pair(crel[k - 1], s, b) * lik(spec[k], b) * bw[0][b] for b in (0, 1)) for s in (0, 1)]))
        bw[0] /= bw[0].sum()
    return [float((f * b)[0] / (f * b).sum()) for f, b in zip(fw, bw)]


def model_out(eng, req, T):
    r = D.DecideRequest(**req)
    qs, order, groups, _ = eng._candidates(r)
    g = eng._graph(r, order, groups)
    wd = {"Q": len(order), "graph": g, "slot": list(range(len(g["nodes"]))),
          "true": [groups[q][0]["value"] for q in order], "cands": [[c["value"] for c in groups[q]] for q in order]}
    eng.model.steps = T
    with torch.no_grad():
        lg = eng.model(W.collate([wd]))[0]
    out = {}
    for qi, q in enumerate(order):
        p = torch.softmax(lg[qi, :len(groups[q])], -1)
        j = int(p.argmax()); out[q] = (groups[q][j]["value"], float(p[j]))
    return out, len(g["nodes"])


def run(H, n):
    rng = np.random.default_rng(1000 + H)
    worlds = [world(H, rng) for _ in range(n)]
    posts = [exact(*w[2]) for w in worlds]
    res = {"H": H, "worlds": n,
           "exact_acc_by_distance": [round(float(np.mean([p[k] > 0.5 for p in posts])), 3) for k in range(H + 1)],
           "exact_mean_posterior_by_distance": [round(float(np.mean([p[k] for p in posts])), 3) for k in range(H + 1)],
           "local_vote_by_distance": [1.0] + [0.5] * H}
    for name in ("liminal", "gine"):
        eng = CG.Eng(name)
        for T in TS:
            acc = np.zeros(H + 1); conf_wrong = np.zeros(H + 1); conf = np.zeros(H + 1); nodes = 0
            for req, vals, _ in worlds:
                out, nn_ = model_out(eng, req, T); nodes = max(nodes, nn_)
                for k in range(H + 1):
                    v, c = out[f"q{k}"]; ok = v == vals[k]
                    acc[k] += ok; conf[k] += c; conf_wrong[k] += (not ok) and c >= 0.9
            res[f"{name}_T{T}"] = {"acc_by_distance": [round(x / n, 3) for x in acc],
                                   "confident_wrong_by_distance": [round(x / n, 3) for x in conf_wrong],
                                   "mean_conf_by_distance": [round(x / n, 3) for x in conf], "max_nodes": nodes}
            a = res[f"{name}_T{T}"]["acc_by_distance"]
            print(f"H{H} {name} T{T}: far-end acc {a[-1]:.3f} (exact {res['exact_acc_by_distance'][-1]:.3f}), "
                  f"mean acc k>=1 {np.mean(a[1:]):.3f}, confident-wrong far end "
                  f"{res[f'{name}_T{T}']['confident_wrong_by_distance'][-1]:.3f}", flush=True)
    (OUT / f"H{H}.json").write_text(json.dumps(res, indent=1))


def report():
    rows = []
    for f in sorted(OUT.glob("H*.json"), key=lambda p: int(p.stem[1:])):
        r = json.loads(f.read_text()); H = r["H"]
        row = {"H": H, "exact_far_end": r["exact_acc_by_distance"][-1]}
        for name in ("liminal", "gine"):
            for T in TS:
                k = f"{name}_T{T}"
                row[f"{name}_T{T}_far"] = r[k]["acc_by_distance"][-1]
                row[f"{name}_T{T}_cw"] = r[k]["confident_wrong_by_distance"][-1]
        rows.append(row)
    (OUT / "report.json").write_text(json.dumps(rows, indent=1))
    hdr = ["H", "exact"] + [f"{n[0].upper()}{T}" for n in ("liminal", "gine") for T in TS]
    print("far-end accuracy (confident-wrong in brackets)\n" + " | ".join(hdr))
    for r in rows:
        cells = [str(r["H"]), f"{r['exact_far_end']:.2f}"]
        cells += [f"{r[f'{n}_T{T}_far']:.2f} ({r[f'{n}_T{T}_cw']:.2f})" for n in ("liminal", "gine") for T in TS]
        print(" | ".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n = int(sys.argv[sys.argv.index("--worlds") + 1]) if "--worlds" in sys.argv else 200
        run(int(sys.argv[2]), n)
    else:
        report()
