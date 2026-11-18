"""Stage 7 trainer: paged reachability with a key-addressed external store.

Data are generated (fixed seeds; train / valid / test streams are disjoint). Selection is
on valid only; this script never touches a test split.

Supervision: W0 = answers only; W1 = answers + per-step reach probe on every page
(process supervision: labels come from the gold graph).

Usage:
  python -u scripts/train_paged.py --run-name 7A_PL_W1 [--no-store] [--sup W1] [--lr 1e-3]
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
from scripts.train_text import NonFinite, lr_mult, model_config  # noqa: E402
from src.data.prosqa_paged import generate_split  # noqa: E402
from src.data.prosqa_paged_batch import batches_by_k  # noqa: E402
from src.models.paged_model import PagedReasoner  # noqa: E402

SUPS = ("W0", "W1")
EVAL_KEY_SEED = 20261116


def build(processor: str, seed: int, use_store: bool = True, record_dim: int = 16) -> PagedReasoner:
    torch.manual_seed(seed)
    return PagedReasoner(model_config(), processor, record_dim=record_dim, use_store=use_store)


def make_split(split: str, n: int, k: str, h: str, **kw) -> list[dict]:
    k_lo, k_hi = (int(x) for x in k.split(","))
    h_lo, h_hi = (int(x) for x in h.split(","))
    return generate_split(n, split, k_lo, k_hi, h_lo=h_lo, h_hi=h_hi, **kw)


@torch.no_grad()
def evaluate(model: PagedReasoner, eps: list[dict], steps: int, bs: int = 64, sup: str = "W1",
             read: bool = True, write: bool = True, hook_factory=None, score_turn=None, **coll_kw) -> dict:
    """Accuracy over questions, split by span. ``hook_factory(batch)`` builds a store hook
    (workspace tests). ``score_turn(batch) -> int`` restricts scoring to one turn."""
    model.eval()
    prev = model.reasoning_steps
    model.set_steps(steps)
    gen = torch.Generator().manual_seed(EVAL_KEY_SEED)
    rec = defaultdict(list)
    nll = reach = 0.0
    nb = 0
    try:
        for b in batches_by_k(eps, bs, False, key_gen=gen, **coll_kw):
            hook = hook_factory(b) if hook_factory else None
            logits, info = model(b, read=read, write=write, hook=hook)
            only = score_turn(b) if score_turn else None
            for t, (lg, pg) in enumerate(zip(logits, b["turns"])):
                if only is not None and t != only:
                    continue
                has = pg["has_q"]
                if not has.any():
                    continue
                lp = torch.log_softmax(lg[has], -1)
                rec["pred"] += lg[has].argmax(-1).tolist()
                rec["label"] += pg["label"][has].tolist()
                rec["span"] += pg["span"][has].tolist()
                rec["both"] += pg["neg_has_record"][has].tolist()
                rec["nll"] += (-lp[torch.arange(len(lp)), pg["label"][has]]).tolist()
                rec["qid"] += [f"{i}:{t}" for i, h in zip(b["ids"], has.tolist()) if h]
            if sup == "W1":
                reach += float(model.reach_loss(info, b))
                nb += 1
    finally:
        model.set_steps(prev)
    pred, lab, span = np.array(rec["pred"]), np.array(rec["label"]), np.array(rec["span"])
    both = np.array(rec["both"], dtype=bool)
    ok = pred == lab

    def acc(m):
        return {"acc": float(ok[m].mean()) if m.any() else None, "n": int(m.sum())}
    out = {"accuracy": float(ok.mean()), "n": int(len(ok)), "nll": float(np.mean(rec["nll"])),
           "span0": acc(span == 0), "span_ge1": acc(span >= 1),
           "span_ge1_both_records": acc((span >= 1) & both),
           "by_span": {int(s): acc(span == s) for s in sorted(set(span.tolist()))},
           "qid": rec["qid"], "predictions": pred.tolist(), "labels": lab.tolist(), "spans": span.tolist()}
    if nb:
        out["reach_nll"] = reach / nb
    return out


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("qid", "predictions", "labels", "spans")}


def save(path: Path, model: PagedReasoner, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_paged_model(path: Path) -> tuple[PagedReasoner, dict]:
    ck = torch.load(path, weights_only=False)
    a = ck["meta"]["args"]
    model = build(a["processor"], a["seed"], use_store=not a["no_store"], record_dim=a["record_dim"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=("liminal", "gin_soft"))
    ap.add_argument("--no-store", action="store_true", help="memoryless model (lower bound / learned leak probe)")
    ap.add_argument("--sup", default="W1", choices=SUPS)
    ap.add_argument("--record-dim", type=int, default=16)
    ap.add_argument("--detach-store", action="store_true", help="no gradient through stored payloads")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-valid", type=int, default=600)
    ap.add_argument("--k-range", default="2,4")
    ap.add_argument("--h-range", default="1,8")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--random-steps", default="4,24")
    ap.add_argument("--eval-steps", type=int, default=12)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--nll-tie-rel", type=float, default=0.1)
    ap.add_argument("--reach-weight", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results/official/stage7_workspace/phase_a")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = REPO / args.out_root / f"{args.run_name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(parents=True)
    t0 = time.time()
    train = make_split("train", args.n_train, args.k_range, args.h_range)
    valid = make_split("valid", args.n_valid, args.k_range, args.h_range)
    print(f"[data] train {len(train)} episodes / {sum(e['K'] for e in train)} pages, valid {len(valid)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    model = build(args.processor, args.seed, use_store=not args.no_store, record_dim=args.record_dim)
    params = model.param_groups()
    meta = {"args": vars(args), "params": params, "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=1))
    lo, hi = (int(x) for x in args.random_steps.split(","))
    rng, step_rng = random.Random(args.seed), random.Random(args.seed + 1)
    key_gen = torch.Generator().manual_seed(args.seed + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    spe = sum(math.ceil(n / args.batch_size) for n in
              np.bincount([e["K"] for e in train]).tolist() if n)
    total, warm = spe * args.epochs, int(round(args.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, warm, total, args.min_lr_ratio))
    reach_w = args.reach_weight if args.sup == "W1" else 0.0
    best_acc, best_sel, best_epoch, bad, status = -1.0, float("inf"), -1, 0, "completed"
    print(f"[train] {run_dir.name}: params={params['total']} (processor {params['processor']}, "
          f"store io {params['store_io']}) steps/epoch={spe}", flush=True)
    for epoch in range(args.epochs):
        te = time.time()
        model.train()
        nq = correct = nbat = 0
        sums: dict[str, float] = defaultdict(float)
        gns = []
        try:
            for i, b in enumerate(batches_by_k(train, args.batch_size, True, rng, key_gen=key_gen)):
                model.set_steps(step_rng.randint(lo, hi))
                try:
                    logits, info = model(b, detach_store=args.detach_store)
                finally:
                    model.set_steps(args.eval_steps)
                ce, c, n = model.answer_loss(logits, b)
                loss = ce
                parts = {"ce": ce}
                if reach_w > 0:
                    parts["reach"] = model.reach_loss(info, b)
                    loss = loss + reach_w * parts["reach"]
                if not torch.isfinite(loss):
                    raise NonFinite(f"loss {loss.item()} at epoch {epoch} step {i}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(gn):
                    raise NonFinite(f"grad norm {gn.item()} at epoch {epoch} step {i}")
                opt.step()
                sched.step()
                nq += int(n)
                correct += int(c)
                nbat += 1
                for k, v in parts.items():
                    sums[k] += float(v.detach())
                gns.append(float(gn))
                if i % 100 == 0:
                    print(f"  ep{epoch} step {i}/{spe} " + " ".join(f"{k}={v / nbat:.4f}" for k, v in sums.items())
                          + f" acc={correct / max(1, nq):.3f} [{time.time() - te:.0f}s]", flush=True)
        except NonFinite as e:
            status = f"aborted_nonfinite: {e}"
            print(f"[abort] {e}", file=sys.stderr, flush=True)
            break
        train_time = time.time() - te
        va = evaluate(model, valid, args.eval_steps, sup=args.sup)
        va["select_loss"] = va["nll"] + reach_w * va.get("reach_nll", 0.0)
        improved = (va["accuracy"] > best_acc
                    or (va["accuracy"] == best_acc and va["select_loss"] < best_sel * (1 - args.nll_tie_rel)))
        entry = {"epoch": epoch, "lr_end": opt.param_groups[0]["lr"], "train_acc": correct / max(1, nq),
                 "train": {k: v / max(1, nbat) for k, v in sums.items()},
                 "grad_norm_mean": float(np.mean(gns)), "grad_norm_max": float(np.max(gns)),
                 "valid": strip(va), "train_time_s": train_time, "epoch_time_s": time.time() - te,
                 "is_best": improved}
        if improved:
            best_acc, best_sel, best_epoch, bad = va["accuracy"], va["select_loss"], epoch, 0
            save(run_dir / "best.pt", model, {**meta, "epoch": epoch, "valid": strip(va)})
        else:
            bad += 1
        save(run_dir / "last.pt", model, {**meta, "epoch": epoch, "valid": strip(va)})
        with open(run_dir / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        g1, gb = va["span_ge1"]["acc"], va["span_ge1_both_records"]["acc"]
        print(f"epoch {epoch:02d} train_acc={entry['train_acc']:.4f} valid_acc={va['accuracy']:.4f} "
              f"span0={va['span0']['acc']:.4f} span>=1={g1:.4f} both_records={gb:.4f} nll={va['nll']:.3e} "
              + (f"va_reach={va['reach_nll']:.4f} " if "reach_nll" in va else "")
              + f"best={best_acc:.4f}@{best_epoch} gn={entry['grad_norm_mean']:.3f} t={entry['epoch_time_s']:.0f}s",
              flush=True)
        if bad >= args.patience:
            status = f"early_stopped_at_epoch_{epoch}"
            break
    summary = {"status": status, "best_valid_acc": best_acc, "best_epoch": best_epoch,
               "wall_s": time.time() - t0, "finished_utc": datetime.now(timezone.utc).isoformat()}
    if best_epoch >= 0:
        summary["best_valid"] = json.loads((run_dir / "epochs.jsonl").read_text().splitlines()[best_epoch])["valid"]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[done] {status}; best valid {best_acc:.4f} at epoch {best_epoch}; dir={run_dir}", flush=True)
    return 1 if status.startswith("aborted") or best_epoch < 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
