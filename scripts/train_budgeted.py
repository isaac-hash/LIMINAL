"""Stage 7B trainer: paged reachability under a record budget and a step budget.

Data are generated (fixed seeds; train / valid / test streams are disjoint). Selection is on
valid only; this script never touches a test split.

Supervision (reported separately, never mixed):
  W0  answers only. Halting: none (a fixed schedule). Write selection: from the answer loss only.
  W1  W0 + per-step reach probe + halt labels (the step at which the page's reach set stops
      growing). Write selection: from the answer loss only.
  W2  W1 + write-selection labels (an exit portal that the root reaches).
All labels come from the input graph (process supervision).

Usage: python -u scripts/train_budgeted.py --run-name 7B_PL_W2 --sup W2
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
from src.data.prosqa_paged_batch import batches_by_k  # noqa: E402
from src.models.budgeted_model import BudgetedReasoner, Ctl  # noqa: E402
from src.models.selective_base import VERSIONS, get_version  # noqa: E402

SUPS = ("W0", "W1", "W2")
SLACK = 1.25


def build(processor: str, seed: int, cap: int = 4, persist: bool = False, record_dim: int = 16,
          use_store: bool = True, version: str | None = None, send_open: bool = False) -> BudgetedReasoner:
    torch.manual_seed(seed)
    if version:          # Stage 7F selective propagation
        return get_version(version)(model_config(), processor, record_dim=record_dim, use_store=use_store, cap=cap,
                                    persist=persist, send_open=send_open)
    return BudgetedReasoner(model_config(), processor, record_dim=record_dim, use_store=use_store, cap=cap,
                            persist=persist)


def default_halt(sup: str) -> str:
    return "learned" if sup in ("W1", "W2") else "fixed"


def oracle_steps(batch) -> torch.Tensor:
    return sum(pg["t_star"] for pg in batch["turns"]).float()


def make_ctl(batch, cond: str, sup: str, steps: int = 12, gen=None, sel: str = "learned") -> Ctl:
    """Evaluation conditions: ``free`` (no step budget), ``budget`` (SLACK x oracle steps),
    ``budget_fixed`` (the same budget spent as an equal share per page: halting off)."""
    halt = default_halt(sup)
    bud = torch.ceil(oracle_steps(batch) * SLACK)
    if cond == "free":
        return Ctl(sel=sel, halt=halt, fixed_steps=steps, gen=gen)
    if cond == "budget":
        return Ctl(sel=sel, halt=halt, fixed_steps=(bud // batch["K"]).long().clamp(min=1), budget=bud, gen=gen)
    if cond == "budget_fixed":
        return Ctl(sel=sel, halt="fixed", fixed_steps=(bud // batch["K"]).long().clamp(min=1), gen=gen)
    if cond == "gold_halt":
        return Ctl(sel=sel, halt="gold", gen=gen)
    if cond.startswith("fixed:"):      # Stage 7E: the same N steps on every page, halting off
        return Ctl(sel=sel, halt="fixed", fixed_steps=int(cond.split(":")[1]), gen=gen)
    raise ValueError(cond)


@torch.no_grad()
def evaluate(model: BudgetedReasoner, eps: list[dict], sup: str, cond: str = "free", bs: int = 64,
             sel: str = "learned", read: bool = True, write: bool = True, hook_factory=None, score_turn=None,
             steps: int = 12, **coll_kw) -> dict:
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_KEY_SEED)
    rec = defaultdict(list)
    reach = halt = nll_b = 0.0
    nb = 0
    tp = fp = fn = 0
    used, orac, sends = [], [], []
    for b in batches_by_k(eps, bs, False, key_gen=gen, mark_exits=True, **coll_kw):
        ctl = make_ctl(b, cond, sup, steps, torch.Generator().manual_seed(EVAL_KEY_SEED + 1), sel)
        hook = hook_factory(b) if hook_factory else None
        logits, info = model(b, read=read, write=write, hook=hook, ctl=ctl)
        if hasattr(model, "send_open_fraction"):
            sends.append(float(model.send_open_fraction(info, b, "send")))
        used += info["steps_used"].tolist()
        orac += oracle_steps(b).tolist()
        for s_, g_ in zip(info["sel"], info["sel_gold"]):
            tp += int((s_ & g_).sum())
            fp += int((s_ & ~g_).sum())
            fn += int((~s_ & g_).sum())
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
            rec["hops"] += pg["hops"][has].tolist()
            rec["nll"] += (-lp[torch.arange(len(lp)), pg["label"][has]]).tolist()
            rec["qid"] += [f"{i}:{t}" for i, h in zip(b["ids"], has.tolist()) if h]
        if sup != "W0":
            reach += float(model.reach_loss(info, b))
            halt += float(model.halt_loss(info, b))
            nb += 1
    pred, lab, span = np.array(rec["pred"]), np.array(rec["label"]), np.array(rec["span"])
    both = np.array(rec["both"], dtype=bool)
    hops = np.array(rec["hops"])
    ok = pred == lab

    def acc(m):
        return {"acc": float(ok[m].mean()) if m.any() else None, "n": int(m.sum())}
    out = {"accuracy": float(ok.mean()), "n": int(len(ok)), "nll": float(np.mean(rec["nll"])),
           "span0": acc(span == 0), "span_ge1": acc(span >= 1),
           "span_ge1_both_records": acc((span >= 1) & both),
           "by_span": {int(s): acc(span == s) for s in sorted(set(span.tolist()))},
           "by_hops": {int(h): acc(hops == h) for h in sorted(set(hops.tolist()))},
           "steps_used_mean": float(np.mean(used)), "oracle_steps_mean": float(np.mean(orac)),
           "steps_ratio": float(np.sum(used) / np.sum(orac)),
           "sel_precision": tp / max(1, tp + fp) if (tp + fp) else None,
           "sel_recall": tp / max(1, tp + fn) if (tp + fn) else None,
           "qid": rec["qid"], "predictions": pred.tolist(), "labels": lab.tolist(), "spans": span.tolist()}
    if sends and hasattr(model, "thresholds"):
        out["thresholds"] = model.thresholds()
    if sends:
        out["send_open_fraction"] = float(np.mean(sends))
    if nb:
        out["reach_nll"], out["halt_bce"] = reach / nb, halt / nb
    return out


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("qid", "predictions", "labels", "spans")}


def save(path: Path, model, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_budgeted_model(path: Path):
    ck = torch.load(path, weights_only=False)
    a = ck["meta"]["args"]
    model = build(a["processor"], a["seed"], cap=a["cap"], persist=a["persist"], record_dim=a["record_dim"],
                  use_store=not a.get("no_store", False), version=a.get("version"),
                  send_open=a.get("send_open", False))
    if a.get("version"):
        model.tau = ck["meta"]["tau"]
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", default="liminal", choices=("liminal", "gin_soft", "hyb_raw_gru", "hyb_pair_ln"))
    ap.add_argument("--persist", action="store_true", help="B2: carry the previous page's latent state, no store")
    ap.add_argument("--no-store", action="store_true", help="L: nothing carried across pages (lower bound)")
    ap.add_argument("--merged", action="store_true",
                    help="U: all facts of pages 0..p as one page (one slot per entity); implies --no-store")
    ap.add_argument("--version", default=None, choices=tuple(VERSIONS), help="Stage 7F selective propagation")
    ap.add_argument("--send-open", action="store_true", help="7F control: send gate fixed to 1")
    ap.add_argument("--send-cost", type=float, default=0.01)
    ap.add_argument("--tau-end", type=float, default=0.3, help="7F: send temperature, geometric 1 -> tau_end")
    ap.add_argument("--sup", default="W2", choices=SUPS)
    ap.add_argument("--cap", type=int, default=4, help="record budget (store capacity and per-page writes)")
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
    ap.add_argument("--random-steps", default="4,24", help="W0 fixed-schedule training steps")
    ap.add_argument("--jitter", type=int, default=3, help="W1/W2: stop at the fixed point + randint(0, jitter)")
    ap.add_argument("--tf-epochs", type=float, default=2.0, help="W2: gold selection with prob 1 - epoch/tf_epochs")
    ap.add_argument("--eval-steps", type=int, default=12)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--nll-tie-rel", type=float, default=0.1)
    ap.add_argument("--reach-weight", type=float, default=1.0)
    ap.add_argument("--halt-weight", type=float, default=1.0)
    ap.add_argument("--gate-weight", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results/official/stage7_workspace/phase_b")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = REPO / args.out_root / f"{args.run_name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(parents=True)
    t0 = time.time()
    train = make_split("train", args.n_train, args.k_range, args.h_range)
    valid = make_split("valid", args.n_valid, args.k_range, args.h_range)
    if args.merged:
        args.no_store = True
        from src.data.prosqa_stream import merge_per_question
        train = merge_per_question(train, one_per_episode=True, seed=args.seed)
        valid = merge_per_question(valid)
    print(f"[data] train {len(train)} episodes, valid {len(valid)} ({time.time() - t0:.0f}s)", flush=True)
    model = build(args.processor, args.seed, cap=args.cap, persist=args.persist, record_dim=args.record_dim,
                  use_store=not args.no_store, version=args.version, send_open=args.send_open)
    params = model.param_groups()
    meta = {"args": vars(args), "params": params, "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=1))
    lo, hi = (int(x) for x in args.random_steps.split(","))
    rng, step_rng = random.Random(args.seed), random.Random(args.seed + 1)
    key_gen = torch.Generator().manual_seed(args.seed + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    spe = sum(math.ceil(n / args.batch_size) for n in np.bincount([e["K"] for e in train]).tolist() if n)
    total, warm = spe * args.epochs, int(round(args.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, warm, total, args.min_lr_ratio))
    proc_sup = args.sup in ("W1", "W2")
    best_sel, best_epoch, bad, status = -1.0, -1, 0, "completed"
    best_nll = float("inf")
    print(f"[train] {run_dir.name}: params={params['total']} {params} steps/epoch={spe}", flush=True)
    for epoch in range(args.epochs):
        te = time.time()
        model.train()
        if args.version:
            model.tau = meta["tau"] = args.tau_end ** (epoch / max(1, args.epochs - 1))
        nq = correct = nbat = 0
        sums: dict[str, float] = defaultdict(float)
        gns = []
        tf = max(0.0, 1.0 - epoch / args.tf_epochs) if args.sup == "W2" else 0.0
        try:
            for i, b in enumerate(batches_by_k(train, args.batch_size, True, rng, key_gen=key_gen, mark_exits=True)):
                if proc_sup:
                    ctl = Ctl(sel="learned", halt="gold", jitter=args.jitter, tf_prob=tf, rng=step_rng)
                else:
                    ctl = Ctl(sel="learned", halt="fixed", fixed_steps=step_rng.randint(lo, hi))
                logits, info = model(b, ctl=ctl)
                ce, c, n = model.answer_loss(logits, b)
                loss = ce
                parts = {"ce": ce}
                if proc_sup:
                    parts["reach"] = model.reach_loss(info, b)
                    parts["halt"] = model.halt_loss(info, b)
                    loss = loss + args.reach_weight * parts["reach"] + args.halt_weight * parts["halt"]
                if args.sup == "W2" and not args.persist and not args.no_store:
                    parts["gate"] = model.gate_loss(info, b)
                    loss = loss + args.gate_weight * parts["gate"]
                if args.version and not args.send_open:
                    parts["send"] = model.send_open_fraction(info, b)
                    loss = loss + args.send_cost * parts["send"]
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
        va = {c: evaluate(model, valid, args.sup, c, steps=args.eval_steps) for c in ("free", "budget")}
        sel_score = 0.5 * (va["free"]["accuracy"] + va["budget"]["accuracy"])
        sel_nll = va["free"]["nll"] + va["budget"]["nll"]
        improved = (sel_score > best_sel or (sel_score == best_sel and sel_nll < best_nll * (1 - args.nll_tie_rel)))
        entry = {"epoch": epoch, "lr_end": opt.param_groups[0]["lr"], "train_acc": correct / max(1, nq), "tf_prob": tf,
                 "train": {k: v / max(1, nbat) for k, v in sums.items()},
                 "grad_norm_mean": float(np.mean(gns)), "grad_norm_max": float(np.max(gns)),
                 "valid": {c: strip(v) for c, v in va.items()}, "select_score": sel_score,
                 "train_time_s": train_time, "epoch_time_s": time.time() - te, "is_best": improved}
        if improved:
            best_sel, best_nll, best_epoch, bad = sel_score, sel_nll, epoch, 0
            save(run_dir / "best.pt", model, {**meta, "epoch": epoch, "valid": entry["valid"]})
        else:
            bad += 1
        save(run_dir / "last.pt", model, {**meta, "epoch": epoch, "valid": entry["valid"]})
        with open(run_dir / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        f_, b_ = va["free"], va["budget"]
        print(f"epoch {epoch:02d} train_acc={entry['train_acc']:.4f} free={f_['accuracy']:.4f} "
              f"(span>=1 {f_['span_ge1']['acc']:.4f}, sel P/R {f_['sel_precision']}/{f_['sel_recall']}, "
              f"steps x{f_['steps_ratio']:.2f}) budget={b_['accuracy']:.4f} (steps x{b_['steps_ratio']:.2f}) "
              f"best={best_sel:.4f}@{best_epoch} gn={entry['grad_norm_mean']:.3f} t={entry['epoch_time_s']:.0f}s",
              flush=True)
        if bad >= args.patience:
            status = f"early_stopped_at_epoch_{epoch}"
            break
    summary = {"status": status, "best_select_score": best_sel, "best_epoch": best_epoch,
               "wall_s": time.time() - t0, "finished_utc": datetime.now(timezone.utc).isoformat()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[done] {status}; best select score {best_sel:.4f} at epoch {best_epoch}; dir={run_dir}", flush=True)
    return 1 if status.startswith("aborted") or best_epoch < 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
