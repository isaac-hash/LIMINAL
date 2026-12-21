"""Phase two: text -> calibrated edge confidences, with a pretrained or a from-scratch classifier.

    python scripts/text_extractor.py data                # generate all text splits
    python scripts/text_extractor.py train --backend deberta --max-sec 150   # resumable
    python scripts/text_extractor.py train --backend gru
    python scripts/text_extractor.py extract --backend deberta              # calibrate + write raw

Everything goes to results/text_pipeline/. The classifier scores (masked sentence, ordered
pair) -> P(src is a dst). Masked strings repeat a lot (finite phrasings), so training and
inference work on unique strings and are cheap on CPU.

Splits (graphs never shared between splits)
  clf_train   1500 graphs, train templates, train names     -> classifier training
  clf_cal     300 graphs, train + heldA templates            -> temperature scaling
  liminal_*   train 2000 (train templates), valid 400 (train+heldA), test 800 (train+heldB),
              test_in 800 (train templates only, eval names)  -> LIMINAL
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.text_noisy import generate_text_split, masked_pairs, to_raw  # noqa: E402

OUT = ROOT / "results" / "text_pipeline"
SPLITS = {
    "clf_train": (1500, 7001, ("train",), 0.0, "train"),
    "clf_cal": (300, 7002, ("train", "heldA"), 0.5, "eval"),
    "train": (2000, 7101, ("train",), 0.0, "train"),
    "valid": (400, 7102, ("train", "heldA"), 0.5, "eval"),
    "test": (800, 7103, ("train", "heldB"), 0.5, "eval"),
    "test_in": (800, 7104, ("train",), 0.0, "eval"),
    # Casual speech (follow-up H): 6th field = style.
    "casual_clf_train": (1500, 7201, ("train",), 0.0, "train", "casual"),
    "casual_test": (800, 7203, ("train", "heldB"), 0.5, "eval", "casual"),
    "casual_test_unseen": (800, 7204, ("heldB",), 1.0, "eval", "casual"),
}
TRAIN_SPLITS = {"": ["clf_train"], "_mix": ["clf_train", "casual_clf_train"]}
TEST_SPLITS = ["test", "test_in", "casual_test", "casual_test_unseen"]
MODEL_DIR = ROOT / "_hf" / "deberta-v3-small"


def load_splits():
    return pickle.loads((OUT / "splits.pkl").read_bytes())


def cmd_data(a):
    OUT.mkdir(parents=True, exist_ok=True)
    data = pickle.loads((OUT / "splits.pkl").read_bytes()) if (OUT / "splits.pkl").exists() else {}
    for k, v in SPLITS.items():
        if k not in data:   # existing splits are kept byte-for-byte
            data[k] = generate_text_split(*v[:5], style=v[5] if len(v) > 5 else "formal")
    (OUT / "splits.pkl").write_bytes(pickle.dumps(data))
    stats = {}
    for k, rs in data.items():
        ps = [p for r in rs for p in masked_pairs(r)]
        stats[k] = {"graphs": len(rs), "pairs": len(ps), "unique_texts": len({p["text"] for p in ps}),
                    "pos_rate": float(np.mean([p["label"] for p in ps])),
                    "kinds": dict(Counter(p["kind"] for p in ps)), "groups": dict(Counter(p["group"] for p in ps))}
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: {kk: v[kk] for kk in ("graphs", "pairs", "unique_texts", "pos_rate")} for k, v in stats.items()}, indent=1))


def unique_labelled(rs):
    """{masked text: (label, count)}; asserts a text never has two labels."""
    lab, cnt = {}, Counter()
    for r in rs:
        for p in masked_pairs(r):
            if lab.setdefault(p["text"], p["label"]) != p["label"]:
                raise AssertionError(f"conflicting labels for {p['text']!r}")
            cnt[p["text"]] += 1
    return lab, cnt


# ----------------------------------------------------------------------------- backends

class GRUClf(nn.Module):
    def __init__(self, vocab_size, d=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d, 1)

    def forward(self, ids):
        h, _ = self.gru(self.emb(ids))
        m = (ids > 0).unsqueeze(-1).float()
        return self.out((h * m).sum(1) / m.sum(1).clamp(min=1)).squeeze(-1)


def words(t):
    import re
    return re.findall(r"[a-z]+|[^\sa-z]", t.lower())


class Backend:
    def __init__(self, name, texts_for_vocab=None, state=None):
        self.name = name
        if name == "deberta":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=1)
            # Freeze the 98M-parameter word-embedding table: the laptop sandbox has ~3 GB RAM,
            # and AdamW state for the full model does not fit. The 6 transformer layers train.
            self.model.deberta.embeddings.word_embeddings.weight.requires_grad_(False)
        else:
            if state is not None:
                self.vocab = state["vocab"]
            else:
                c = Counter(w for t in texts_for_vocab for w in words(t))
                self.vocab = {w: i + 2 for i, w in enumerate(sorted(c))}   # 0 pad, 1 unk
            self.model = GRUClf(len(self.vocab) + 2)

    def logits(self, texts):
        if self.name == "deberta":
            enc = self.tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
            return self.model(**enc).logits.squeeze(-1)
        ids = [[self.vocab.get(w, 1) for w in words(t)] for t in texts]
        L = max(len(x) for x in ids)
        t = torch.tensor([x + [0] * (L - len(x)) for x in ids])
        return self.model(t)

    def extra_state(self):
        return {"vocab": self.vocab} if self.name == "gru" else {}


def cmd_train(a, rd=None, keep=None):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    d = load_splits()
    lab, cnt = unique_labelled([r for sp in TRAIN_SPLITS[a.variant] for r in d[sp]])
    if keep is not None:
        lab = {t: v for t, v in lab.items() if t in keep}
    texts = sorted(lab)
    y = torch.tensor([float(lab[t]) for t in texts])
    rd = rd or OUT / f"clf_{a.backend}{a.variant}"
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "model.pt").exists():
        print("[skip] trained")
        return 0
    be = Backend(a.backend, texts)
    lr = 3e-5 if a.backend == "deberta" else 3e-3
    opt = torch.optim.AdamW([p for p in be.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    trainable = lambda: {k: v for k, v in be.model.state_dict().items() if "word_embeddings" not in k}  # noqa: E731
    epochs = a.epochs or (4 if a.backend == "deberta" else 30)
    bs = 16 if a.backend == "deberta" else 64
    nb = math.ceil(len(texts) / bs)
    st = {"epoch": 0, "batch": 0, "losses": []}
    ck = rd / "state.pt"
    if ck.exists():
        sv = torch.load(ck, weights_only=False)
        be.model.load_state_dict(sv["model"], strict=False); opt.load_state_dict(sv["opt"]); st = sv["st"]
        print(f"[resume] {st['epoch']}/{st['batch']}")
    t0 = time.time()
    while st["epoch"] < epochs:
        perm = torch.randperm(len(texts), generator=torch.Generator().manual_seed(a.seed * 100 + st["epoch"])).tolist()
        be.model.train()
        while st["batch"] < nb:
            if a.max_sec and time.time() - t0 > a.max_sec:
                torch.save({"model": trainable(), "opt": opt.state_dict(), "st": st}, ck)
                print(f"[pause] epoch {st['epoch']} batch {st['batch']}/{nb}")
                return 3
            idx = perm[st["batch"] * bs:(st["batch"] + 1) * bs]
            loss = F.binary_cross_entropy_with_logits(be.logits([texts[i] for i in idx]), y[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(be.model.parameters(), 1.0)
            opt.step()
            st["losses"].append(loss.item())
            st["batch"] += 1
        print(f"[epoch {st['epoch']}] loss={np.mean(st['losses'][-nb:]):.4f}")
        st["epoch"] += 1
        st["batch"] = 0
        torch.save({"model": trainable(), "opt": opt.state_dict(), "st": st}, ck)
    torch.save({"model": trainable(), **be.extra_state(), "train_unique": len(texts)}, rd / "model.pt")
    ck.unlink(missing_ok=True)
    print(f"[done] {a.backend} unique train texts={len(texts)}")
    return 0


@torch.no_grad()
def score(be, texts, cache_path, max_sec, t0):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [t for t in sorted(set(texts)) if t not in cache]
    be.model.eval()
    for i in range(0, len(todo), 64):
        if max_sec and time.time() - t0 > max_sec:
            cache_path.write_text(json.dumps(cache))
            return None
        chunk = todo[i:i + 64]
        for t, z in zip(chunk, be.logits(chunk).tolist()):
            cache[t] = z
    cache_path.write_text(json.dumps(cache))
    return cache


def fit_temperature(z, y):
    z, y = torch.tensor(z), torch.tensor(y, dtype=torch.float)
    logT = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / logT.exp() + b, y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp()), float(b)


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    e, tot = 0.0, len(p)
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (p >= lo) & (p < lo + 1 / bins) if lo < 0.9 else (p >= lo)
        if m.any():
            e += m.sum() / tot * abs(p[m].mean() - y[m].mean())
    return float(e)


def cmd_calibrate(a):
    """Template-held-out calibration: 3 folds over the training templates. For each fold,
    train on the other templates and score the held-out ones; fit (T, b) on those logits,
    which behave like logits on unseen phrasings."""
    d = load_splits()
    pairs = [p for sp in TRAIN_SPLITS[a.variant] for r in d[sp] for p in masked_pairs(r)]
    temps = sorted({p["template"] for p in pairs})
    rng = np.random.default_rng(0)
    fold = {t: int(f) for t, f in zip(temps, rng.permutation(len(temps)) % 3)}
    t0 = time.time()
    zs, ys = [], []
    for f in range(3):
        rd = OUT / f"clf_{a.backend}{a.variant}_cv{f}"
        keep = {p["text"] for p in pairs if fold[p["template"]] != f}
        if not (rd / "model.pt").exists():
            a2 = argparse.Namespace(**{**vars(a), "max_sec": max(1, a.max_sec - (time.time() - t0)) if a.max_sec else 0})
            if cmd_train(a2, rd=rd, keep=keep) == 3:
                return 3
        sv = torch.load(rd / "model.pt", weights_only=False)
        be = Backend(a.backend, state=sv)
        be.model.load_state_dict(sv["model"], strict=False)
        held = [p for p in pairs if fold[p["template"]] == f]
        cache = score(be, [p["text"] for p in held], rd / "logit_cache.json", a.max_sec, t0)
        if cache is None:
            return 3
        zs += [cache[p["text"]] for p in held]
        ys += [p["label"] for p in held]
    T, b = fit_temperature(zs, ys)
    zs, ys = np.array(zs), np.array(ys)
    pr = 1 / (1 + np.exp(-(zs / T + b)))
    res = {"T": T, "b": b, "cv_pairs": len(ys), "cv_acc@0.5": float(((pr > 0.5) == ys).mean()),
           "cv_ece_after": ece(pr, ys), "cv_ece_before": ece(1 / (1 + np.exp(-zs)), ys)}
    (OUT / f"clf_{a.backend}{a.variant}" / "calibration_cv.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return 0


def cmd_extract(a):
    torch.set_num_threads(4)
    t0 = time.time()
    d = load_splits()
    rd = OUT / f"clf_{a.backend}{a.variant}"
    sv = torch.load(rd / "model.pt", weights_only=False)
    be = Backend(a.backend, state=sv)
    be.model.load_state_dict(sv["model"], strict=False)
    all_pairs = {k: [p for r in rs for p in masked_pairs(r)] for k, rs in d.items() if k not in TRAIN_SPLITS[a.variant]}
    texts = [p["text"] for ps in all_pairs.values() for p in ps]
    cache = score(be, texts, rd / "logit_cache.json", a.max_sec, t0)
    if cache is None:
        print("[pause] scoring")
        return 3
    if a.ensemble:
        # Template-dropout ensemble: average the probabilities of the main model and the three
        # cross-validation models (each trained without a third of the templates). Disagreement
        # on unfamiliar phrasings pulls the average away from 0/1; no temperature is fitted.
        caches = [cache]
        for f in range(3):
            rdf = OUT / f"clf_{a.backend}{a.variant}_cv{f}"
            svf = torch.load(rdf / "model.pt", weights_only=False)
            bef = Backend(a.backend, state=svf)
            bef.model.load_state_dict(svf["model"], strict=False)
            cf = score(bef, texts, rdf / "logit_cache_all.json", a.max_sec, t0)
            if cf is None:
                print("[pause] scoring ensemble")
                return 3
            caches.append(cf)
        pm = {t: float(np.mean([1 / (1 + math.exp(-c[t])) for c in caches])) for t in set(texts)}
        cache = {t: math.log(max(p, 1e-6) / max(1 - p, 1e-6)) for t, p in pm.items()}
    cal = all_pairs["clf_cal"]
    cvp = rd / "calibration_cv.json"
    if a.ensemble:
        T, b = 1.0, 0.0
    elif cvp.exists():
        cv = json.loads(cvp.read_text())
        T, b = cv["T"], cv["b"]
    else:
        T, b = fit_temperature([cache[p["text"]] for p in cal], [p["label"] for p in cal])
    sig = lambda z: 1 / (1 + math.exp(-(z / T + b)))  # noqa: E731
    report = {"backend": a.backend, "temperature": T, "bias": b, "calibration": "ensemble" if a.ensemble else ("template-cv" if cvp.exists() else "clf_cal")}
    for k, ps in all_pairs.items():
        y = np.array([p["label"] for p in ps])
        raw_p = np.array([1 / (1 + math.exp(-cache[p["text"]])) for p in ps])
        cal_p = np.array([sig(cache[p["text"]]) for p in ps])
        r = {"pairs": len(ps), "acc@0.5": float(((cal_p > 0.5) == y).mean()),
             "recall@0.5": float((cal_p[y == 1] > 0.5).mean()), "precision@0.5": float(y[cal_p > 0.5].mean()) if (cal_p > 0.5).any() else None,
             "ece_raw": ece(raw_p, y), "ece_cal": ece(cal_p, y)}
        for g in ("train", "heldA", "heldB"):
            m = np.array([p["group"] == g for p in ps])
            if m.any():
                r[f"acc_{g}"] = float(((cal_p[m] > 0.5) == y[m]).mean())
        report[k] = r
    raws = {}
    for k in ("train", "valid", *TEST_SPLITS):
        out = []
        for rr in d[k]:
            probs = {}
            for p in masked_pairs(rr):
                key = (p["sent"], p["src"], p["dst"])
                probs[key] = sig(cache[p["text"]])
            out.append(to_raw(rr, probs))
        raws[k] = out
    # Extraction quality at graph level (recall of true edges at >= 0.5, false mentions >= 0.5).
    for k, rs in raws.items():
        rec = np.mean([len({(s, t) for s, t, c, ok in r["mentions"] if ok and c >= 0.5}) / len(r["true_edges"]) for r in rs])
        fal = np.mean([sum(1 for s, t, c, ok in r["mentions"] if not ok and c >= 0.5) for r in rs])
        report[k]["graph_recall@0.5"] = float(rec)
        report[k]["false_edges@0.5_per_ex"] = float(fal)
    od = OUT / f"liminal_{a.backend}{a.variant}{'_ens' if a.ensemble else ''}"
    od.mkdir(parents=True, exist_ok=True)
    (od / "_raw_2000_400_800.pkl").write_bytes(pickle.dumps({"train": raws["train"], "valid": raws["valid"], "test": raws["test"]}))
    for k in TEST_SPLITS[1:]:
        (od / f"_raw_{k}.pkl").write_bytes(pickle.dumps(raws[k]))
    (rd / f"extraction_report{'_ens' if a.ensemble else ''}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "calibrate", "extract"])
    ap.add_argument("--backend", choices=["deberta", "gru"], default="gru")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sec", type=float, default=0)
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--variant", choices=["", "_mix"], default="", help="'' = formal training text; _mix = formal + casual")
    a = ap.parse_args()
    return {"data": cmd_data, "train": cmd_train, "calibrate": cmd_calibrate, "extract": cmd_extract}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
