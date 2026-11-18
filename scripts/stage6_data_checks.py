"""Stage 6.0 data checks (PROPOSAL.md section 2): round trip, regex oracle, leakage probes, stats.

Uses train and valid only (never test). Writes
results/official/stage6_learn_graph/data_checks.json.

  1. Round trip: the generator's own inverse recovers the gold graph, root and options
     from the text (all levels; valid, a train sample, and T2 harder-grid cells).
  2. Regex oracle (X3): parses facts with ProsQA's two original templates only, then BFS.
     Expected 1.000 on T0 and to fail on the paraphrased levels.
  3. Leakage probes on the in-degree-tied valid subset (expected at chance):
       mention-count rule, and logistic regression on surface option features
       (mention counts, first/second position in the sentence, position in the text,
       question order); variant B adds root co-occurrence counts.
  4. Stats: tokens per example, distractor share, label balance.

Usage: python scripts/stage6_data_checks.py [--train-sample N]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import prosqa_text as pt  # noqa: E402
from src.data.prosqa_synth import generate_split  # noqa: E402
from scripts.stage4_ood_eval import GEN_SEED, N_PER_CELL  # noqa: E402

OUT = REPO / "results/official/stage6_learn_graph"
SYNTH_CELLS = [(6, 23), (6, 128), (14, 32), (24, 64), (48, 128)]
_T0_ISA = re.compile(r"^Every ([a-z]+) is a ([a-z]+)\.$")
_T0_PER = re.compile(r"^([A-Z][a-z]+) is a ([a-z]+)\.$")


def bfs(edges, src):
    adj = {}
    for s, d in edges:
        adj.setdefault(s, []).append(d)
    seen, q = {src}, deque([src])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def tied(r):
    indeg = {}
    for _, d in r["edges"]:
        indeg[d] = indeg.get(d, 0) + 1
    return indeg.get(r["target"], 0) == indeg.get(r["neg_target"], 0)


def round_trip(recs):
    bad = []
    for r in recs:
        p = pt.inverse_parse(r)
        ok = (not p["unmatched"] and not p["ambiguous"] and p["root"] == r["root"]
              and sorted(map(tuple, p["edges"])) == sorted(map(tuple, r["edges"]))
              and [r["names"][i] if i is not None else None for i in p["options"]] == r["options"])
        if not ok:
            bad.append(r["id"])
    return {"n": len(recs), "failures": len(bad), "first_failures": bad[:5]}


def regex_oracle(recs):
    correct = decided = 0
    for r in recs:
        facts, q = pt.split_sentences(r["text"])
        edges = []
        for s in facts:
            m = _T0_ISA.match(s) or _T0_PER.match(s)
            if m:
                a, b = pt.resolve(m.group(1), r["names"], fuzzy=False), pt.resolve(m.group(2), r["names"], fuzzy=False)
                if a is not None and b is not None:
                    edges.append((a, b))
        qm = [m for pat in pt._Q_PATTERNS for m in [pat.match(q)] if m][0]
        g = {pt._role(k): v for k, v in qm.groupdict().items()}
        root = pt.resolve(g["P"], r["names"], fuzzy=False)
        opts = [pt.resolve(g["A"], r["names"], fuzzy=False), pt.resolve(g["B"], r["names"], fuzzy=False)]
        reach = bfs(edges, root) if root is not None else set()
        hit = [o in reach for o in opts]
        if hit.count(True) == 1:
            decided += 1
            pred = hit.index(True)
        else:
            pred = 0
        correct += pred == r["label"]
    return {"acc": correct / len(recs), "decided": decided / len(recs)}


def option_features(r, with_root: bool):
    facts, _ = pt.split_sentences(r["text"])
    names_l = {}
    for i, n in enumerate(r["names"]):
        names_l[n.lower()] = i
        names_l[pt.plural(n).lower()] = i
    per_sent = []
    for s in facts:
        ents = [names_l[w.lower()] for w in re.findall(r"[A-Za-z]+", s) if w.lower() in names_l]
        per_sent.append(ents)
    feats = []
    opt_ids = [r["target"] if k == r["label"] else r["neg_target"] for k in (0, 1)]
    for o in opt_ids:
        n = first = second = rootco = 0
        pos = []
        for j, ents in enumerate(per_sent):
            if o in ents:
                n += 1
                pos.append(j / max(1, len(per_sent) - 1))
                first += ents[0] == o
                second += len(ents) > 1 and ents[1] == o
                rootco += r["root"] in ents
        f = [n, first, second, st.mean(pos) if pos else 0.0]
        if with_root:
            f.append(rootco)
        feats.append(f)
    a, b = np.array(feats[0], float), np.array(feats[1], float)
    return np.concatenate([a - b, [1.0]])


def _leak_eval(fit, ev):
    """Fit the probes on ``fit`` and score them on ``ev`` (overall and in-degree-tied subset)."""
    out = {}
    tmask = np.array([tied(r) for r in ev])
    y_fit = np.array([r["label"] for r in fit])
    y_ev = np.array([r["label"] for r in ev])
    for name, with_root in (("lr_surface", False), ("lr_surface_rootco", True)):
        X_fit = np.stack([option_features(r, with_root) for r in fit])
        X_ev = np.stack([option_features(r, with_root) for r in ev])
        clf = LogisticRegression(max_iter=2000).fit(X_fit, y_fit)
        pred = clf.predict(X_ev)
        out[name] = {"acc": float((pred == y_ev).mean()), "acc_tied": float((pred[tmask] == y_ev[tmask]).mean())}
    d_fit = np.array([option_features(r, False)[0] for r in fit])     # mentions(A) - mentions(B)
    d_ev = np.array([option_features(r, False)[0] for r in ev])
    def rule(d, sign):  # ties -> option 0 (labels are balanced)
        return np.where(sign * d < 0, 1, 0)
    sign = max((1, -1), key=lambda sg: (rule(d_fit, sg) == y_fit).mean())
    p = rule(d_ev, sign)
    out["mention_count_rule"] = {"direction": "more" if sign > 0 else "fewer", "acc": float((p == y_ev).mean()),
                                 "acc_tied": float((p[tmask] == y_ev[tmask]).mean())}
    out["n"], out["n_tied"] = len(ev), int(tmask.sum())
    return out


def leakage(train, valid):
    """Probes fitted on train and scored on valid, and (for a tighter CI on the tied subset)
    fitted on the first 80% of train and scored on the held-out last 20%."""
    k = int(0.8 * len(train))
    return {"fit_train_eval_valid": _leak_eval(train, valid),
            "fit_train80_eval_train20": _leak_eval(train[:k], train[k:])}


def stats(recs):
    toks = [len(pt.tokenize(r["text"])) for r in recs]
    dis = [sum(s["kind"] == "distractor" for s in r["sentences"]) / len(r["sentences"]) for r in recs]
    return {"tokens_mean": st.mean(toks), "tokens_max": max(toks), "distractor_share": st.mean(dis),
            "label1_share": st.mean(r["label"] for r in recs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sample", type=int, default=3000)
    args = ap.parse_args(argv)
    t0 = time.time()
    train_raw = json.loads((REPO / "DATA/PROSQA/prosqa_train.json").read_text())
    valid_raw = json.loads((REPO / "DATA/PROSQA/prosqa_valid.json").read_text())
    res = {"levels": {}, "synth_T2": {}, "train_sample": args.train_sample}
    for level in pt.LEVELS:
        tr_all = pt.render_split(train_raw, level, "train")
        va = pt.render_split(valid_raw, level, "valid")
        tr_s = tr_all[:args.train_sample]
        res["levels"][level] = {
            "round_trip_valid": round_trip(va), "round_trip_train_sample": round_trip(tr_s),
            "regex_oracle_valid": regex_oracle(va), "leakage": leakage(tr_all, va),
            "stats_valid": stats(va), "stats_train": stats(tr_all),
        }
        print(level, json.dumps(res["levels"][level]), f"[{time.time() - t0:.0f}s]", flush=True)
    for h, n in SYNTH_CELLS:
        recs = pt.render_split(generate_split(h, n, N_PER_CELL, seed=GEN_SEED), "T2", "synth")
        res["synth_T2"][f"h{h}_n{n}"] = {"round_trip": round_trip(recs), "stats": stats(recs),
                                         "regex_oracle": regex_oracle(recs)}
        print(f"synth h{h} n{n}", json.dumps(res["synth_T2"][f"h{h}_n{n}"]), f"[{time.time() - t0:.0f}s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_checks.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {(OUT / 'data_checks.json').relative_to(REPO)} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
