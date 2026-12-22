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
import pickle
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


def build(cfg_over: dict, vocab, activity: bool = False) -> ReasoningModel:
    over = {"model": cfg_over}
    if activity:
        over["activity"] = {"enabled": True}
    cfg = load_config(ROOT / "configs/experiments/official_n32.yaml", over)
    m = ReasoningModel(config=cfg.model, vocab=vocab,
                       activity_config=cfg.activity if activity else None)
    m.activity_cfg = cfg.activity if activity else None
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


def activity_reg(model, info):
    """Phase-2 activity regularisers (sparsity + entropy) over slots that hold facts."""
    ac = getattr(model, "activity_cfg", None)
    if ac is None:
        return 0.0
    A, m = info["A_final"], info["A_0"]
    denom = m.sum().clamp(min=1.0)
    p = A.clamp(1e-6, 1 - 1e-6)
    ent = -(p * p.log() + (1 - p) * (1 - p).log())
    return ac.sparsity_lambda * (A * m).sum() / denom + ac.entropy_lambda * (ent * m).sum() / denom


@torch.no_grad()
def slot_activity(model, records, vocab):
    """Mean activity over reasoning steps per slot [n, N] and the slot mask [n, N]."""
    model.eval()
    acts, masks = [], []
    for batch in loader(records, vocab, 128, False):
        _, info = model(batch["facts"], batch["fact_mask"])
        acts.append(torch.stack(info["activity_trajectory"]).mean(0))
        masks.append(info["A_0"])
    return torch.cat(acts).numpy(), torch.cat(masks).numpy()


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
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--recall", type=float, default=None, help="extractor recall (default 0.95)")
    ap.add_argument("--c-lo", type=float, default=None,
                    help="lowest confidence (default 0.2); lower = more false mentions")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/confidence_edges")
    ap.add_argument("--tag", default="")
    ap.add_argument("--activity", action="store_true", help="enable the Phase-2 activity gate")
    # --- anti-overfitting interventions (all off by default) ---
    ap.add_argument("--online", action="store_true", help="fresh training graphs every epoch")
    ap.add_argument("--relabel", action="store_true", help="fresh slot-name permutation every epoch")
    ap.add_argument("--drop-mention", type=float, default=0.0, help="drop each mention w.p. p (train only)")
    ap.add_argument("--conf-jitter", type=float, default=0.0, help="logit-space Gaussian noise on confidences (train only)")
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay for evaluated weights (0 = off)")
    ap.add_argument("--random-t", default="", help="lo,hi reasoning steps sampled per batch (train only)")
    ap.add_argument("--msg-dropout", type=float, default=0.0, help="dropout on message/processor MLP outputs")
    ap.add_argument("--input-injection", action="store_true")
    ap.add_argument("--hops", default="", help="lo,hi proof length (default 3,6)")
    ap.add_argument("--nodes", default="", help="lo,hi graph size (default 16,24)")
    ap.add_argument("--init", default="", help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--latent-dim", type=int, default=0, help="override slot width (default 64)")
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="seconds; save state and exit 3 when exceeded (0 = no limit)")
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
    ext = {}
    if a.recall is not None:
        ext["recall"] = a.recall
    if a.c_lo is not None:
        ext["c_lo"] = a.c_lo
    shape = {}
    if a.hops:
        shape["hops_range"] = tuple(int(x) for x in a.hops.split(","))
    if a.nodes:
        shape["nodes_range"] = tuple(int(x) for x in a.nodes.split(","))
    (ROOT / a.out).mkdir(parents=True, exist_ok=True)
    cache = ROOT / a.out / f"_raw_{a.n_train}_{a.n_valid}_{a.n_test}.pkl"
    if cache.exists():
        raw = pickle.loads(cache.read_bytes())
    else:
        raw = {sp: generate_raw_split(n, SPLIT_SEEDS[sp], **shape, **ext) for sp, n in
               (("train", a.n_train), ("valid", a.n_valid), ("test", a.n_test))}
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(raw))
        os.replace(tmp, cache)
    recs = {sp: to_records(raw[sp], a.condition, sp, seed=a.seed * 10 + i)
            for i, sp in enumerate(("train", "valid", "test"))}
    test_over = to_records(distort(raw["test"], 0.5), a.condition, "test", seed=a.seed * 10 + 2)
    test_under = to_records(distort(raw["test"], 2.0), a.condition, "test", seed=a.seed * 10 + 2)
    vocab = build_official_vocab(recs["train"] + recs["valid"] + recs["test"] + test_over + test_under, 32)
    over = model_overrides(a.condition, a.processor, a.steps)
    if a.input_injection:
        over["input_injection"] = True
    if a.latent_dim:
        over["latent_dim"] = a.latent_dim
        if a.processor == "gin":   # re-match GIN's width to the wider LIMINAL processor
            from src.models.baselines import auto_width
            from src.models.latent_workspace import LatentWorkspace
            cfgl = load_config(ROOT / "configs/experiments/official_n32.yaml", {"model": {k: v for k, v in over.items() if not k.startswith("processor")}})
            tgt = sum(p.numel() for p in LatentWorkspace(cfgl.model).parameters())
            over["processor_width"] = auto_width("gin", a.latent_dim, True, 1, tgt, "max")
    model = build(over, vocab, a.activity)
    if a.init:
        model.load_state_dict(torch.load(ROOT / a.init))
    nparams = sum(p.numel() for p in model.parameters())
    say(f"[start] {name} params={nparams} overrides={over} data={time.time()-t0:.1f}s")

    # Resumable training: own batching with a per-(seed, epoch) permutation, state saved
    # every ~45 s and when the time budget runs out (exit code 3 = "call again").
    if a.msg_dropout > 0:
        for mod in model.modules():
            target = getattr(mod, "msg_mlp", None) if type(mod).__name__ == "MessagePassingLayer" else \
                (getattr(mod, "mlp", None) if type(mod).__name__ == "GINLayer" else None)
            if target is not None:
                target.register_forward_hook(lambda m, i, o: F.dropout(o, a.msg_dropout, m.training))
    ema = None
    if a.ema > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema))
    t_lo, t_hi = (int(x) for x in a.random_t.split(",")) if a.random_t else (a.steps, a.steps)

    def set_steps(T):
        for c in {id(model.config): model.config, id(model.workspace.config): model.workspace.config}.values():
            object.__setattr__(c, "reasoning_steps", int(T))

    def apply_aug(rs, rng):
        out = []
        for r in rs:
            ms = []
            for s_, d_, c_, t_ in r["mentions"]:
                if a.drop_mention and rng.random() < a.drop_mention:
                    continue
                if a.conf_jitter:
                    z = math.log(c_ / (1 - c_)) + rng.gauss(0, a.conf_jitter)
                    c_ = min(0.99, max(0.01, 1 / (1 + math.exp(-z))))
                ms.append((s_, d_, c_, t_))
            out.append({**r, "mentions": ms})
        return out

    dynamic = a.online or a.relabel or a.drop_mention > 0 or a.conf_jitter > 0
    import random as _random

    def epoch_dataset(ep):
        if not dynamic:
            return ReasoningDataset(recs["train"], vocab)
        base = generate_raw_split(a.n_train, 100_000 + ep, **shape, **ext) if a.online else raw["train"]
        if a.drop_mention > 0 or a.conf_jitter > 0:
            base = apply_aug(base, _random.Random(f"aug|{a.seed}|{ep}"))
        nseed = a.seed * 10 + (1000 * (ep + 1) if a.relabel else 0)
        return ReasoningDataset(to_records(base, a.condition, "train", seed=nseed), vocab)

    ds = ReasoningDataset(recs["train"], vocab)
    n_tr = len(ds)
    nb = math.ceil(n_tr / a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total, warm = nb * a.epochs, nb
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    st = {"epoch": 0, "batch": 0, "best": -1.0, "best_ep": -1, "bad": 0, "hist": [], "acc": [0.0, 0, 0],
          "done": False, "train_sec": 0.0}
    ck = run_dir / "state.pt"
    if ck.exists():
        saved = torch.load(ck, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        if ema is not None and "ema" in saved:
            ema.load_state_dict(saved["ema"])
        st = saved["st"]
        torch.set_rng_state(saved["rng"])
        say(f"[resume] epoch {st['epoch']} batch {st['batch']}")

    def save_state():
        tmp = run_dir / "state.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "st": st, "rng": torch.get_rng_state(),
                    "ema": ema.state_dict() if ema is not None else None}, tmp)
        os.replace(tmp, ck)

    deadline = t0 + a.time_budget if a.time_budget > 0 else float("inf")
    last_save = time.time()
    while not st["done"] and st["epoch"] < a.epochs:
        ep = st["epoch"]
        perm = torch.randperm(n_tr, generator=torch.Generator().manual_seed(a.seed * 1000 + ep)).tolist()
        ds = epoch_dataset(ep)
        tgen = _random.Random(f"T|{a.seed}|{ep}|{st['batch']}")
        model.train()
        while st["batch"] < nb:
            if time.time() > deadline:
                save_state()
                say(f"[pause] epoch {ep} batch {st['batch']}/{nb}")
                return 3
            tb = time.time()
            b = st["batch"]
            batch = collate_reasoning_batch([ds[i] for i in perm[b * a.bs:(b + 1) * a.bs]])
            set_steps(tgen.randint(t_lo, t_hi))
            try:
                logits, info_ = model(batch["facts"], batch["fact_mask"])
            finally:
                set_steps(a.steps)
            loss = F.cross_entropy(logits, batch["label"], label_smoothing=a.label_smooth) + activity_reg(model, info_)
            if not torch.isfinite(loss):
                say("[abort] non-finite loss")
                return 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            k = len(batch["label"])
            st["acc"][0] += loss.item() * k
            st["acc"][1] += int((logits.argmax(-1) == batch["label"]).sum())
            st["acc"][2] += k
            st["batch"] += 1
            st["train_sec"] += time.time() - tb
            if time.time() - last_save > 45:
                save_state()
                last_save = time.time()
        eval_model = ema.module if ema is not None else model
        pv, yv = predict(eval_model, recs["valid"], vocab)
        va = acc(pv, yv)
        tl_, tc_, tn_ = st["acc"]
        st["hist"].append({"epoch": ep, "train_loss": tl_ / tn_, "train_acc": tc_ / tn_, "valid_acc": va})
        say(f"[epoch {ep}] loss={tl_/tn_:.4f} train={tc_/tn_:.4f} valid={va:.4f}")
        st["acc"] = [0.0, 0, 0]
        st["batch"] = 0
        st["epoch"] += 1
        if va > st["best"]:
            st["best"], st["best_ep"], st["bad"] = va, ep, 0
            torch.save(eval_model.state_dict(), run_dir / "best.pt")
        else:
            st["bad"] += 1
            if st["bad"] >= a.patience:
                say(f"[early stop] epoch {ep}")
                st["done"] = True
        save_state()
        last_save = time.time()
    best, best_ep, hist = st["best"], st["best_ep"], st["hist"]

    # Test, once, with the selected checkpoint.
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    if time.time() > deadline - 25:
        say("[pause] before test")
        return 3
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
    res["train_sec"] = round(st["train_sec"], 1)
    if a.activity:
        act, msk = slot_activity(model, recs["test"], vocab)
        names = [r["meta"]["names"] for r in recs["test"]]
        np.savez_compressed(run_dir / "test_activity.npz", act=act, mask=msk)
        (run_dir / "test_slots.json").write_text(json.dumps(
            {"names": names, "entity_ids": {k: int(v) for k, v in vocab.entities.items()}}))
        res["mean_active_slots"] = float(((act > 0.5) * msk).sum(1).mean())
        res["mean_slots_with_facts"] = float(msk.sum(1).mean())
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    say(f"[test] {name} acc={res['test_acc']:.4f} ece={res['test_ece']:.4f} "
        f"over={res['test_acc_conf_over']:.4f} under={res['test_acc_conf_under']:.4f} "
        f"no_edges={res['ablation_no_edges']:.4f} shuffled={res.get('ablation_shuffled_conf')} "
        f"train_sec={res['train_sec']}")
    ck.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
