"""Train + evaluate one (condition, processor, seed) cell of the confidence-edges experiment.

Usage (from the repo root):
    python scripts/conf_exp.py --condition conf --processor liminal --seed 0 --out results/confidence_edges

Protocol (mirrors the official track's rules):
* train / valid / test are generated from disjoint seeds; model selection on valid only;
  test is scored once, at the end, with the selected checkpoint.
* Base recipe: configs/experiments/official_n32.yaml with aggregation=max (Stage 4c),
  fixed T=8 reasoning steps (hops <= 6), no reachability probe (its labels would come
  from the *observed* noisy graph), sparse message passing (same function, faster).
* GIN: tied GIN-max (Stage 5), width chosen by auto_width to match LIMINAL's
  processor parameter count; with confidence edges it reads E_0 as a soft weight.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import ReasoningDataset, collate_reasoning_batch  # noqa: E402
from src.data.prosqa_noisy import CONDITIONS, distort, generate_raw_split, to_records  # noqa: E402
from src.data.prosqa_official import build_official_vocab  # noqa: E402
from src.models.model import ReasoningModel  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SPLIT_SEEDS = {"train": 1000, "valid": 2000, "test": 3000}


def build(cfg_over: dict, vocab) -> ReasoningModel:
    cfg = load_config(ROOT / "configs/experiments/official_n32.yaml", {"model": cfg_over})
    m = ReasoningModel(config=cfg.model, vocab=vocab)
    if cfg.model.processor == "liminal":
        for mod in m.modules():
            if type(mod).__name__ == "MessagePassingLayer":
                mod.sparse_messages = True
    return m


def model_overrides(condition: str, processor: str, steps: int) -> dict:
    over = {"aggregation": "max", "reasoning_steps": steps, "max_reasoning_steps": 64,
            "relation_edge_value": "confidence" if condition == "conf" else "count"}
    if processor == "gin":
        from src.models.baselines import auto_width
        cfg = load_config(ROOT / "configs/experiments/official_n32.yaml", {"model": dict(over)})
        # LIMINAL processor parameter count with the same config.
        from src.models.latent_workspace import LatentWorkspace
        target = sum(p.numel() for p in LatentWorkspace(cfg.model).parameters())
        width = auto_width("gin", cfg.model.latent_dim, True, 1, target, "max")
        over.update({"processor": "gin", "processor_tied": True, "processor_width": width})
    return over


def loader(records, vocab, bs, shuffle, gen=None):
    return torch.utils.data.DataLoader(ReasoningDataset(records, vocab), batch_size=bs, shuffle=shuffle,
                                       collate_fn=collate_reasoning_batch, num_workers=0, generator=gen)


@torch.no_grad()
def predict(model, records, vocab, edge_mode: str = "normal", shuffle_seed: int = 0):
    """Returns (probs_of_label1 [n], labels [n]). edge_mode: normal | none | shuffle_conf."""
    model.eval()
    ps, ys = [], []
    g = torch.Generator().manual_seed(shuffle_seed)
    for batch in loader(records, vocab, 128, False):
        facts, mask = batch["facts"].clone(), batch["fact_mask"]
        rel = facts[..., 0] == model.relation_type_id
        if edge_mode == "none":
            mask = mask * (~rel).to(mask.dtype)
        elif edge_mode == "shuffle_conf":
            # Permute the confidence values among each example's relation facts.
            for b in range(facts.shape[0]):
                idx = rel[b].nonzero(as_tuple=True)[0]
                if idx.numel() > 1:
                    perm = idx[torch.randperm(idx.numel(), generator=g)]
                    facts[b, idx, 3] = facts[b, perm, 3]
        logits, _ = model(facts, mask)
        ps.append(torch.softmax(logits, -1)[:, 1])
        ys.append(batch["label"])
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def acc(p, y):
    return float(((p > 0.5).astype(int) == y).mean())


def ece(p, y, bins=10):
    conf = np.maximum(p, 1 - p)
    pred = (p > 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if sel.any():
            tot += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return float(tot)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--processor", choices=["liminal", "gin"], default="liminal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-valid", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/confidence_edges")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    name = f"{a.condition}_{a.processor}_s{a.seed}{a.tag}"
    run_dir = ROOT / a.out / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").exists():
        print(f"[skip] {name} already has result.json")
        return 0
    log = open(run_dir / "log.txt", "a", encoding="utf-8")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    t0 = time.time()
    # Data: same graphs/mentions for every condition and seed (data seed fixed); the
    # training seed only changes init, shuffling and name permutations.
    raw = {sp: generate_raw_split(n, SPLIT_SEEDS[sp]) for sp, n in
           (("train", a.n_train), ("valid", a.n_valid), ("test", a.n_test))}
    recs = {sp: to_records(raw[sp], a.condition, sp, seed=a.seed * 10 + i)
            for i, sp in enumerate(("train", "valid", "test"))}
    test_over = to_records(distort(raw["test"], 0.5), a.condition, "test", seed=a.seed * 10 + 2)
    test_under = to_records(distort(raw["test"], 2.0), a.condition, "test", seed=a.seed * 10 + 2)
    vocab = build_official_vocab(recs["train"] + recs["valid"] + recs["test"] + test_over + test_under, 32)
    over = model_overrides(a.condition, a.processor, a.steps)
    model = build(over, vocab)
    nparams = sum(p.numel() for p in model.parameters())
    say(f"[start] {name} params={nparams} overrides={over} data={time.time()-t0:.1f}s")

    gen = torch.Generator().manual_seed(a.seed)
    tl = loader(recs["train"], vocab, a.bs, True, gen)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = len(tl) * a.epochs
    warm = len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    best, best_ep, bad, hist = -1.0, -1, 0, []
    for ep in range(a.epochs):
        model.train()
        te = time.time()
        tot, cor, n = 0.0, 0, 0
        for batch in tl:
            logits, _ = model(batch["facts"], batch["fact_mask"])
            loss = F.cross_entropy(logits, batch["label"])
            if not torch.isfinite(loss):
                say("[abort] non-finite loss")
                return 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(batch["label"])
            cor += int((logits.argmax(-1) == batch["label"]).sum())
            n += len(batch["label"])
        pv, yv = predict(model, recs["valid"], vocab)
        va = acc(pv, yv)
        hist.append({"epoch": ep, "train_loss": tot / n, "train_acc": cor / n, "valid_acc": va,
                     "sec": round(time.time() - te, 1)})
        say(f"[epoch {ep}] loss={tot/n:.4f} train={cor/n:.4f} valid={va:.4f} ({time.time()-te:.0f}s)")
        if va > best:
            best, best_ep, bad = va, ep, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                say(f"[early stop] epoch {ep}")
                break

    # Test, once, with the selected checkpoint.
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    res = {"name": name, "condition": a.condition, "processor": a.processor, "seed": a.seed,
           "params": nparams, "overrides": over, "best_valid": best, "best_epoch": best_ep,
           "history": hist, "args": vars(a), "torch": torch.__version__,
           "python": platform.python_version(), "platform": platform.platform()}
    pt, yt = predict(model, recs["test"], vocab)
    res["test_acc"] = acc(pt, yt)
    res["test_ece"] = ece(pt, yt)
    res["test_by_hops"] = {}
    hops = np.array([r["hops"] for r in raw["test"]])
    for h in sorted(set(hops.tolist())):
        sel = hops == h
        res["test_by_hops"][str(h)] = acc(pt[sel], yt[sel])
    np.save(run_dir / "test_probs.npy", pt)
    for tag, rr in (("over", test_over), ("under", test_under)):
        p2, y2 = predict(model, rr, vocab)
        res[f"test_acc_conf_{tag}"] = acc(p2, y2)
        res[f"test_ece_conf_{tag}"] = ece(p2, y2)
    p0, y0 = predict(model, recs["test"], vocab, "none")
    res["ablation_no_edges"] = acc(p0, y0)
    if a.condition == "conf":
        ps_, ys_ = predict(model, recs["test"], vocab, "shuffle_conf", a.seed)
        res["ablation_shuffled_conf"] = acc(ps_, ys_)
    res["wall_sec"] = round(time.time() - t0, 1)
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    say(f"[test] {name} acc={res['test_acc']:.4f} ece={res['test_ece']:.4f} "
        f"over={res['test_acc_conf_over']:.4f} under={res['test_acc_conf_under']:.4f} "
        f"no_edges={res['ablation_no_edges']:.4f} shuffled={res.get('ablation_shuffled_conf')} "
        f"wall={res['wall_sec']}s")
    (run_dir / "best.pt").unlink(missing_ok=True) if os.environ.get("CONF_EXP_DROP_CKPT") else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
