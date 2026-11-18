"""Stage 7C trainer: paged reachability in mode B (fetch pages from a page store).

Supervision (process labels from the input graph): the 7B W2 labels (reach probe, halt steps,
write selection of reached exits) + a stop label (stop once the options' page is processed) and,
unless ``--no-fetch-labels``, a fetch label (a candidate page on the root -> options chain).
Selection on valid only; never touches a test split.

Usage: python -u scripts/train_fetch.py --run-name 7C_PL_W2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_paged import EVAL_KEY_SEED, make_split  # noqa: E402
from scripts.train_text import NonFinite, lr_mult, model_config  # noqa: E402
from src.data.prosqa_fetch import collate_fetch, eligible  # noqa: E402
from src.models.budgeted_model import Ctl  # noqa: E402
from src.models.fetch_model import FetchCtl, FetchReasoner  # noqa: E402


def build(processor: str, seed: int, cap: int = 4, record_dim: int = 16) -> FetchReasoner:
    torch.manual_seed(seed)
    return FetchReasoner(model_config(), processor, record_dim=record_dim, cap=cap)


def batches(eps, bs, shuffle, rng=None, **kw):
    groups: dict[int, list] = {}
    for e in eps:
        groups.setdefault(e["K"], []).append(e)
    chunks = []
    for K in sorted(groups):
        g = groups[K][:]
        if shuffle:
            rng.shuffle(g)
        chunks += [g[i:i + bs] for i in range(0, len(g), bs)]
    if shuffle:
        rng.shuffle(chunks)
    for c in chunks:
        yield collate_fetch(c, **kw)


@torch.no_grad()
def evaluate(model: FetchReasoner, eps: list[dict], budget: str = "generous", order: str = "learned",
             bs: int = 64, **coll_kw) -> dict:
    """budget: generous (reachable pages + 1) | tight (chain + 1) | none."""
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_KEY_SEED)
    rec = defaultdict(list)
    for b in batches(eps, bs, False, key_gen=gen, **coll_kw):
        bud = {"generous": b["n_reach_pages"] + 1, "tight": b["chain_len"] + 1}.get(budget)
        fc = FetchCtl(order=order, stop="learned", budget=None if bud is None else bud.float(),
                      gen=torch.Generator().manual_seed(EVAL_KEY_SEED + 1))
        ans, info = model(b, Ctl(sel="learned", halt="learned"), fc)
        ok = (ans.argmax(-1) == b["label"]).float()
        credit = torch.where(info["ans_valid"], ok, torch.full_like(ok, 0.5))
        rec["credit"] += credit.tolist()
        rec["answered"] += info["ans_valid"].tolist()
        rec["correct_when_answered"] += [float(x) for x, v in zip(ok, info["ans_valid"]) if v]
        rec["fetch"] += info["n_fetch"].tolist()
        rec["chain"] += b["chain_len"].tolist()
        rec["reach"] += b["n_reach_pages"].tolist()
        rec["span"] += b["span"].tolist()
        rec["K"] += [b["K"]] * b["B"]
        rec["steps"] += info["steps_used"].tolist()
    span, credit = np.array(rec["span"]), np.array(rec["credit"])
    fetch, chain = np.array(rec["fetch"]), np.array(rec["chain"])
    return {"accuracy": float(credit.mean()), "n": int(len(credit)),
            "answered": float(np.mean(rec["answered"])),
            "acc_when_answered": float(np.mean(rec["correct_when_answered"])) if rec["correct_when_answered"] else None,
            "fetches_mean": float(fetch.mean()), "chain_mean": float(chain.mean()),
            "reachable_mean": float(np.mean(rec["reach"])),
            "fetch_over_chain": float(fetch.sum() / chain.sum()),
            "extra_fetches": float((fetch - chain).mean()),
            "span_ge2": {"acc": float(credit[span >= 2].mean()) if (span >= 2).any() else None, "n": int((span >= 2).sum())},
            "by_span": {int(s): float(credit[span == s].mean()) for s in sorted(set(span.tolist()))}}


def save(path: Path, model, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_fetch_model(path: Path):
    ck = torch.load(path, weights_only=False)
    a = ck["meta"]["args"]
    model = build(a["processor"], a["seed"], cap=a["cap"], record_dim=a["record_dim"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=("liminal", "gin_soft"))
    ap.add_argument("--no-fetch-labels", action="store_true", help="fetch order learned from answers only (no chain labels)")
    ap.add_argument("--cap", type=int, default=4)
    ap.add_argument("--record-dim", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-valid", type=int, default=600)
    ap.add_argument("--k-range", default="2,4")
    ap.add_argument("--h-range", default="1,8")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--jitter", type=int, default=3)
    ap.add_argument("--tf-epochs", type=float, default=2.0)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--nll-tie-rel", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results/official/stage7_workspace/phase_c")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = REPO / args.out_root / f"{args.run_name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(parents=True)
    t0 = time.time()
    train = eligible(make_split("train", args.n_train, args.k_range, args.h_range))
    valid = eligible(make_split("valid", args.n_valid, args.k_range, args.h_range))
    print(f"[data] train {len(train)} episodes with a span>=1 question, valid {len(valid)} ({time.time() - t0:.0f}s)", flush=True)
    model = build(args.processor, args.seed, cap=args.cap, record_dim=args.record_dim)
    params = model.param_groups()
    meta = {"args": vars(args), "params": params, "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=1))
    rng, step_rng = random.Random(args.seed), random.Random(args.seed + 1)
    key_gen = torch.Generator().manual_seed(args.seed + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    spe = sum(math.ceil(n / args.batch_size) for n in np.bincount([e["K"] for e in train]).tolist() if n)
    total, warm = spe * args.epochs, int(round(args.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, warm, total, args.min_lr_ratio))
    best_sel, best_epoch, bad, status, best_nll = -1.0, -1, 0, "completed", float("inf")
    print(f"[train] {run_dir.name}: params={params['total']} {params} steps/epoch={spe}", flush=True)
    for epoch in range(args.epochs):
        te = time.time()
        model.train()
        sums: dict[str, float] = defaultdict(float)
        nbat = 0
        gns = []
        tf = max(0.0, 1.0 - epoch / args.tf_epochs)
        try:
            for i, b in enumerate(batches(train, args.batch_size, True, rng, key_gen=key_gen)):
                ctl = Ctl(sel="learned", halt="gold", jitter=args.jitter, tf_prob=tf, rng=step_rng)
                fc = FetchCtl(order="learned", stop="gold", tf_prob=max(tf, 0.0), rng=step_rng)
                ans, info = model(b, ctl, fc)
                L = model.losses(info, b)
                loss = L["ce"] + L["reach"] + L["halt"] + L["gate"] + L["stop"]
                if not args.no_fetch_labels:
                    loss = loss + L["fetch"]
                if not torch.isfinite(loss):
                    raise NonFinite(f"loss {loss.item()} at epoch {epoch} step {i}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(gn):
                    raise NonFinite(f"grad norm {gn.item()} at epoch {epoch} step {i}")
                opt.step()
                sched.step()
                nbat += 1
                for k, v in L.items():
                    sums[k] += float(v.detach())
                gns.append(float(gn))
                if i % 100 == 0:
                    print(f"  ep{epoch} step {i}/{spe} " + " ".join(f"{k}={v / nbat:.4f}" for k, v in sums.items())
                          + f" [{time.time() - te:.0f}s]", flush=True)
        except NonFinite as e:
            status = f"aborted_nonfinite: {e}"
            print(f"[abort] {e}", file=sys.stderr, flush=True)
            break
        train_time = time.time() - te
        va = {c: evaluate(model, valid, c) for c in ("generous", "tight")}
        sel_score = 0.5 * (va["generous"]["accuracy"] + va["tight"]["accuracy"])
        improved = sel_score > best_sel
        entry = {"epoch": epoch, "tf_prob": tf, "train": {k: v / max(1, nbat) for k, v in sums.items()},
                 "grad_norm_mean": float(np.mean(gns)), "valid": va, "select_score": sel_score,
                 "train_time_s": train_time, "epoch_time_s": time.time() - te, "is_best": improved}
        if improved:
            best_sel, best_epoch, bad = sel_score, epoch, 0
            save(run_dir / "best.pt", model, {**meta, "epoch": epoch, "valid": va})
        else:
            bad += 1
        save(run_dir / "last.pt", model, {**meta, "epoch": epoch, "valid": va})
        with open(run_dir / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        g, t_ = va["generous"], va["tight"]
        print(f"epoch {epoch:02d} generous acc={g['accuracy']:.4f} (answered {g['answered']:.3f}, fetch/chain "
              f"{g['fetch_over_chain']:.2f}) tight acc={t_['accuracy']:.4f} (answered {t_['answered']:.3f}, "
              f"fetch/chain {t_['fetch_over_chain']:.2f}) best={best_sel:.4f}@{best_epoch} t={entry['epoch_time_s']:.0f}s",
              flush=True)
        if bad >= args.patience:
            status = f"early_stopped_at_epoch_{epoch}"
            break
    (run_dir / "summary.json").write_text(json.dumps(
        {"status": status, "best_select_score": best_sel, "best_epoch": best_epoch, "wall_s": time.time() - t0,
         "finished_utc": datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f"[done] {status}; best {best_sel:.4f} at epoch {best_epoch}; dir={run_dir}", flush=True)
    return 1 if status.startswith("aborted") or best_epoch < 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
