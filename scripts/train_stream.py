"""Stage 7D trainer for the established-architecture baselines (B3 EntNet, B4 GRU, B5 tied transformer).

Same data, optimiser, schedule, epochs and selection rule as the paged models; answers only (W0-like).
Samples are one question each (facts of pages 0..p + query). Selection on valid only; no test split.

Usage: python -u scripts/train_stream.py --arch transformer --seed 0 --run-name 7D_B5_s0
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_paged import EVAL_KEY_SEED, make_split  # noqa: E402
from scripts.train_text import NonFinite, lr_mult  # noqa: E402
from src.data.prosqa_stream import batches, make_samples  # noqa: E402
from src.models import memory_baselines as mb  # noqa: E402


@torch.no_grad()
def evaluate(model, samples: list[dict], bs: int = 32, steps: int | None = None) -> dict:
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_KEY_SEED)
    pred, lab, span = [], [], []
    for b in batches(samples, bs, False, key_gen=gen):
        lg = model(b, steps) if steps else model(b)
        pred += lg.argmax(-1).tolist()
        lab += b["label"].tolist()
        span += b["span"].tolist()
    pred, lab, span = np.array(pred), np.array(lab), np.array(span)
    ok = pred == lab
    f = lambda m: {"acc": float(ok[m].mean()) if m.any() else None, "n": int(m.sum())}  # noqa: E731
    return {"accuracy": float(ok.mean()), "n": int(len(ok)), "span0": f(span == 0), "span_ge1": f(span >= 1),
            "by_span": {int(s): f(span == s) for s in sorted(set(span.tolist()))}}


def save(path: Path, model, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_stream_model(path: Path):
    ck = torch.load(path, weights_only=False)
    a = ck["meta"]["args"]
    m = mb.build(a["arch"], a["seed"], ids=a.get("keys", "random") == "ids", edge_mask=a.get("edge_mask", False))
    miss = m.load_state_dict(ck["state_dict"], strict=False)       # older runs have no probe head
    assert not miss.unexpected_keys and all(k.startswith("probe") for k in miss.missing_keys), miss
    return m.eval(), ck["meta"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(mb.ARCHS))
    ap.add_argument("--keys", default="ids", choices=("ids", "random"),
                    help="ids: learned embedding of a random per-episode name; random: the paged models' unit keys")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="weight of the per-fact reachability probe (process labels from the input graph, like the paged models' probe)")
    ap.add_argument("--edge-mask", action="store_true", help="transformer: attend only along shared entities (adjacency given)")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-valid", type=int, default=600)
    ap.add_argument("--k-range", default="2,4")
    ap.add_argument("--h-range", default="1,8")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--random-steps", default="4,24", help="transformer: layer applications per batch")
    ap.add_argument("--eval-steps", type=int, default=12)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results/official/stage7_workspace/phase_d")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = REPO / args.out_root / f"{args.run_name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(parents=True)
    t0 = time.time()
    train = make_samples(make_split("train", args.n_train, args.k_range, args.h_range))
    valid = make_samples(make_split("valid", args.n_valid, args.k_range, args.h_range))
    print(f"[data] train {len(train)} questions, valid {len(valid)} ({time.time() - t0:.0f}s)", flush=True)
    model = mb.build(args.arch, args.seed, ids=args.keys == "ids", edge_mask=args.edge_mask)
    meta = {"args": vars(args), "params": mb.count(model), "started_utc": datetime.now(timezone.utc).isoformat()}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=1))
    lo, hi = (int(x) for x in args.random_steps.split(","))
    rng, step_rng = random.Random(args.seed), random.Random(args.seed + 1)
    key_gen = torch.Generator().manual_seed(args.seed + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    spe = math.ceil(len(train) / args.batch_size)
    total, warm = spe * args.epochs, int(round(args.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, warm, total, args.min_lr_ratio))
    best_acc, best_epoch, bad, status = -1.0, -1, 0, "completed"
    print(f"[train] {run_dir.name}: params={meta['params']} steps/epoch={spe}", flush=True)
    for epoch in range(args.epochs):
        te = time.time()
        model.train()
        nq = correct = nb = 0
        loss_sum = 0.0
        try:
            for i, b in enumerate(batches(train, args.batch_size, True, rng, key_gen=key_gen)):
                st = step_rng.randint(lo, hi) if args.arch == "transformer" else None
                out = model(b, st, aux=args.aux_weight > 0)
                lg, pr = out if args.aux_weight > 0 else (out, None)
                loss = F.cross_entropy(lg, b["label"])
                if pr is not None:
                    tgt = torch.stack([b["reach_s"], b["reach_d"]], -1)
                    m = b["fm"].unsqueeze(-1).expand_as(tgt)
                    loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(pr[m], tgt[m])
                if not torch.isfinite(loss):
                    raise NonFinite(f"loss {loss.item()} at epoch {epoch} step {i}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(gn):
                    raise NonFinite(f"grad norm {gn.item()} at epoch {epoch} step {i}")
                opt.step()
                sched.step()
                nq += b["B"]
                correct += int((lg.argmax(-1) == b["label"]).sum())
                nb += 1
                loss_sum += float(loss)
                if i % 100 == 0:
                    print(f"  ep{epoch} step {i}/{spe} ce={loss_sum / nb:.4f} acc={correct / nq:.3f} [{time.time() - te:.0f}s]",
                          flush=True)
        except NonFinite as e:
            status = f"aborted_nonfinite: {e}"
            print(f"[abort] {e}", file=sys.stderr, flush=True)
            break
        va = evaluate(model, valid, steps=args.eval_steps if args.arch == "transformer" else None)
        improved = va["accuracy"] > best_acc
        entry = {"epoch": epoch, "train_acc": correct / max(nq, 1), "train_ce": loss_sum / max(nb, 1), "valid": va,
                 "epoch_time_s": time.time() - te, "is_best": improved}
        if improved:
            best_acc, best_epoch, bad = va["accuracy"], epoch, 0
            save(run_dir / "best.pt", model, {**meta, "epoch": epoch})
        else:
            bad += 1
        with open(run_dir / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"epoch {epoch:02d} train_acc={entry['train_acc']:.4f} valid={va['accuracy']:.4f} "
              f"span>=1={va['span_ge1']['acc']} best={best_acc:.4f}@{best_epoch} t={entry['epoch_time_s']:.0f}s", flush=True)
        if bad >= args.patience:
            status = f"early_stopped_at_epoch_{epoch}"
            break
    (run_dir / "summary.json").write_text(json.dumps({"status": status, "best_valid_acc": best_acc, "best_epoch": best_epoch,
                                                      "wall_s": time.time() - t0}, indent=1))
    print(f"[done] {status}; best {best_acc:.4f} at epoch {best_epoch}; dir={run_dir}", flush=True)
    return 1 if status.startswith("aborted") or best_epoch < 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
