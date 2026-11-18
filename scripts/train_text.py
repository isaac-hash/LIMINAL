"""Stage 6A trainer: text model (src/models/text_model.py) on rendered ProsQA text.

Selection on valid only. **This script never reads the test split** (test is scored
once per final run in Phase 6C, by a separate script).

Supervision levels (reported separately, never mixed):
  S0  answer only
  S1  + per-step reach probe on entity slots, labels from the gold graph (process supervision)
  S2  S1 + BCE on the relation scorer's directed pair scores, labels from the gold graph

Usage:
  python -u scripts/train_text.py --level T2 --processor liminal --sup S1 --lr 0.001 \
      --run-name NAME --out-root results/official/stage6_learn_graph/phase_a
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
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data import prosqa_text as pt  # noqa: E402
from src.data.prosqa_text_batch import collate, encode_record  # noqa: E402
from src.data.prosqa_text_batch6b import collate_6b  # noqa: E402
from src.models.text_model import TextReasoner  # noqa: E402
from src.models.text_model_6b import EntityTextReasoner  # noqa: E402
from src.utils.config import load_config  # noqa: E402

BASE_CONFIG = REPO / "configs/experiments/official_n32.yaml"
SUPS = ("S0", "S1", "S2")


class NonFinite(RuntimeError):
    pass


def model_config(max_steps: int = 64):
    return load_config(BASE_CONFIG, {"model": {"aggregation": "max", "max_reasoning_steps": max_steps,
                                               "reasoning_steps": 8}}).model


def build(processor: str, seed: int, entities: str = "given", **ent_kw):
    """entities="given": 6A model (mapping by name identity); "learned": 6B model."""
    torch.manual_seed(seed)
    if entities == "learned":
        return EntityTextReasoner(model_config(), processor, **ent_kw)
    return TextReasoner(model_config(), processor)


def collate_for(model):
    return collate_6b if getattr(model, "entities", "given") == "learned" else collate


def load_split(split: str, level: str, max_n: int | None = None, seed: int = 0) -> list[dict]:
    if split == "test":
        raise PermissionError("train_text.py never reads the test split")
    raw = json.loads((REPO / f"DATA/PROSQA/prosqa_{split}.json").read_text())
    if max_n:
        raw = raw[:max_n]
    return [encode_record(r) for r in pt.render_split(raw, level, split, seed=seed)]


def batches(recs: list[dict], bs: int, shuffle: bool, rng: random.Random | None = None, coll=collate, **kw):
    idx = list(range(len(recs)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield coll([recs[j] for j in idx[i:i + bs]], **kw)


def lr_mult(step: int, warm: int, total: int, min_ratio: float) -> float:
    if warm > 0 and step < warm:
        return (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def losses(model, logits, info, b, sup: str, reach_w: float, edge_w: float, mention_l1: float = 0.0):
    ce = F.cross_entropy(logits, b["label"])
    out = {"ce": ce}
    loss = ce
    if mention_l1 > 0 and "mu" in info:                     # 6B: label-free mention sparsity
        out["mu"] = model.mention_l1(info)
        loss = loss + mention_l1 * out["mu"]
    if sup in ("S1", "S2"):
        out["reach"] = model.reach_loss(info, b)
        loss = loss + reach_w * out["reach"]
    if sup == "S2":
        out["edge"] = model.edge_loss(info, b)
        loss = loss + edge_w * out["edge"]
    return loss, out


def _f1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-12, p + r)}


@torch.no_grad()
def evaluate(model: TextReasoner, recs: list[dict], steps: int, bs: int = 64,
             edge_source: str = "learned", sup: str = "S0", **collate_kw) -> dict[str, Any]:
    """Accuracy, NLL, in-degree-tied accuracy, per-hop accuracy, and learned-graph quality."""
    model.eval()
    old, old_src = model.reasoning_steps, model.edge_source
    model.set_steps(steps)
    model.edge_source = edge_source
    preds, labels, ids, hops, tied, nll, reach = [], [], [], [], [], [], []
    ptp = pfp = pfn = 0                       # directed candidate pairs, p > 0.5
    etp = efp = efn = 0                       # entity-level adjacency E > 0.5 vs gold
    exact_graph = 0
    ent: dict[str, int] = {}
    learned_ents = getattr(model, "entities", "given") == "learned"
    try:
        for b in batches(recs, bs, False, coll=collate_for(model), **collate_kw):
            logits, info = model(b)
            nll += F.cross_entropy(logits, b["label"], reduction="none").tolist()
            preds += logits.argmax(-1).tolist()
            labels += b["label"].tolist()
            ids += b["ids"]
            hops += b["hops"]
            tied += b["tied"]
            if sup in ("S1", "S2"):
                reach.append(float(model.reach_loss(info, b)) * len(b["ids"]))
            # 6A: mention pairs; 6B: token pairs whose tokens are both gold mentions
            plab = info.get("pair_lab", b["p_lab"])
            keep = plab >= 0
            pp = info["pair_logit"][keep] > 0
            lab = plab[keep] > 0.5
            ptp += int((pp & lab).sum())
            pfp += int((pp & ~lab).sum())
            pfn += int((~pp & lab).sum())
            Ep = info.get("E_entity", info["E_learned"]) > 0.5
            G = b["gold_adj"] > 0.5
            etp += int((Ep & G).sum())
            efp += int((Ep & ~G).sum())
            efn += int((~Ep & G).sum())
            exact_graph += int(((Ep == G).flatten(1).all(1)).sum())
            if learned_ents:
                for k, v in model.entity_stats(info, b).items():
                    ent[k] = ent.get(k, 0) + v
    finally:
        model.set_steps(old)
        model.edge_source = old_src
    preds_a, labels_a, tied_a = np.array(preds), np.array(labels), np.array(tied)
    ok = preds_a == labels_a
    per_hop = {}
    for h in sorted({x for x in hops if x is not None}):
        m = np.array([x == h for x in hops])
        per_hop[int(h)] = {"acc": float(ok[m].mean()), "n": int(m.sum())}
    out = {"accuracy": float(ok.mean()), "n": len(ok), "nll": float(np.mean(nll)),
           "acc_tied": float(ok[tied_a].mean()) if tied_a.any() else None, "n_tied": int(tied_a.sum()),
           "per_hop": per_hop, "edge_pairs": _f1(ptp, pfp, pfn), "edge_slots": _f1(etp, efp, efn),
           "graph_exact_frac": exact_graph / max(1, len(ok)),
           "ids": ids, "predictions": preds, "labels": labels}
    if reach:
        out["reach_nll"] = sum(reach) / len(ok)
    if learned_ents:
        nq = len(ok)
        out["entities"] = {
            "mentions": _f1(ent["m_tp"], ent["m_fp"], ent["m_fn"]),
            "coref_pairs": _f1(ent["c_tp"], ent["c_fp"], ent["c_fn"]),
            "binding_exact_frac": ent["bind_exact"] / nq,
            "ptr_root_acc": ent["ptr_root"] / nq, "ptr_opt0_acc": ent["ptr_opt0"] / nq,
            "ptr_opt1_acc": ent["ptr_opt1"] / nq, "ptr_opts_set_acc": ent["ptr_opts_set"] / nq,
            "roles_acc_best_relabel": max(ent[f"ptr_perm{i}"] for i in range(6)) / nq,
            "roles_best_relabel": max(range(6), key=lambda i: ent[f"ptr_perm{i}"]),
            "slots_mean": ent["n_slots"] / nq}
    return out


def save(path: Path, model: TextReasoner, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_text_model(path: Path) -> tuple[TextReasoner, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    a = meta["args"]
    model = build(a["processor"], 0, a.get("entities", "given"), **ent_kwargs(a))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, meta


def ent_kwargs(a: dict) -> dict:
    if a.get("entities", "given") != "learned":
        return {}
    return {"theta": a["theta"], "tau": a["tau"], "max_slots": a["max_slots"],
            "mentions": a.get("mentions", "learned"), "roles": a.get("roles", "learned"),
            "edge_mode": a.get("edge_mode", "soft")}


def ent_line(va: dict) -> str:
    e = va.get("entities")
    if not e:
        return ""
    return (f"ment={e['mentions']['f1']:.3f} coref={e['coref_pairs']['f1']:.3f} bind={e['binding_exact_frac']:.3f} "
            f"root={e['ptr_root_acc']:.3f} o0={e['ptr_opt0_acc']:.3f} o1={e['ptr_opt1_acc']:.3f} oset={e['ptr_opts_set_acc']:.3f} roles*={e['roles_acc_best_relabel']:.3f} "
            f"K={e['slots_mean']:.1f} ")


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("ids", "predictions", "labels")}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="T2", choices=pt.LEVELS)
    ap.add_argument("--processor", default="liminal", choices=("liminal", "gin_soft"))
    ap.add_argument("--entities", default="given", choices=("given", "learned"),
                    help="given: 6A (mapping by name identity); learned: 6B")
    ap.add_argument("--mention-l1", type=float, default=0.001, help="6B only: sparsity on mention scores")
    ap.add_argument("--theta", type=float, default=0.6, help="6B only: coreference seeding threshold")
    ap.add_argument("--tau", type=float, default=0.1, help="6B only: slot assignment temperature")
    ap.add_argument("--max-slots", type=int, default=96, help="6B only: slot cap in training")
    ap.add_argument("--roles", default="learned", choices=("learned", "given"),
                    help="6B only: given = query-role pointers from labels (intermediate rung)")
    ap.add_argument("--mentions", default="none", choices=("none", "learned"),
                    help="6B only: none = every identity cluster is a slot; learned = mu-gated (collapsed)")
    ap.add_argument("--edge-mode", default="soft", choices=("soft", "st"),
                    help="6B only: st = straight-through hard edges (Stage 6C)")
    ap.add_argument("--st-after", type=int, default=0,
                    help="with --edge-mode st: start soft, switch to straight-through hard edges at this epoch (0 = from the start)")
    ap.add_argument("--sup", default="S1", choices=SUPS)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--random-steps", default="4,24")
    ap.add_argument("--eval-steps", type=int, default=8)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--nll-tie-rel", type=float, default=0.1)
    ap.add_argument("--reach-weight", type=float, default=1.0)
    ap.add_argument("--edge-weight", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results/official/stage6_learn_graph/phase_a")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    run_dir = REPO / args.out_root / f"{args.run_name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(parents=True)
    t0 = time.time()
    train = load_split("train", args.level, args.max_train_samples)
    valid = load_split("valid", args.level)
    print(f"[data] {args.level}: train {len(train)} valid {len(valid)} ({time.time() - t0:.0f}s)", flush=True)
    model = build(args.processor, args.seed, args.entities, **ent_kwargs(vars(args)))
    coll = collate_for(model)
    m_l1 = args.mention_l1 if args.entities == "learned" else 0.0
    params = model.param_groups()
    meta = {"args": vars(args), "params": params, "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=1))
    lo, hi = (int(x) for x in args.random_steps.split(","))
    rng = random.Random(args.seed)
    step_rng = random.Random(args.seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    spe = math.ceil(len(train) / args.batch_size)
    total, warm = spe * args.epochs, int(round(args.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, warm, total, args.min_lr_ratio))
    reach_w = args.reach_weight if args.sup in ("S1", "S2") else 0.0
    best_acc, best_sel, best_epoch, bad, status = -1.0, float("inf"), -1, 0, "completed"
    print(f"[train] {run_dir.name}: params={params['total']} (processor {params['processor']}) "
          f"steps/epoch={spe}", flush=True)
    for epoch in range(args.epochs):
        if getattr(model, "edge_mode", None) is not None and args.edge_mode == "st":
            model.edge_mode = "st" if epoch >= args.st_after else "soft"
        te = time.time()
        model.train()
        n = correct = 0
        sums: dict[str, float] = {}
        gns = []
        try:
            for i, b in enumerate(batches(train, args.batch_size, True, rng, coll=coll)):
                model.set_steps(step_rng.randint(lo, hi))
                try:
                    logits, info = model(b)
                finally:
                    model.set_steps(args.eval_steps)
                loss, parts = losses(model, logits, info, b, args.sup, args.reach_weight, args.edge_weight, m_l1)
                if not torch.isfinite(loss):
                    raise NonFinite(f"loss {loss.item()} at epoch {epoch} step {i}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(gn):
                    raise NonFinite(f"grad norm {gn.item()} at epoch {epoch} step {i}")
                opt.step()
                sched.step()
                bs = len(b["ids"])
                n += bs
                correct += int((logits.argmax(-1) == b["label"]).sum())
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach()) * bs
                gns.append(float(gn))
                if i % 100 == 0:
                    print(f"  ep{epoch} step {i}/{spe} " + " ".join(f"{k}={v / n:.4f}" for k, v in sums.items())
                          + f" acc={correct / n:.3f} [{time.time() - te:.0f}s]", flush=True)
        except NonFinite as e:
            status = f"aborted_nonfinite: {e}"
            print(f"[abort] {e}", file=sys.stderr, flush=True)
            break
        train_time = time.time() - te
        va = evaluate(model, valid, args.eval_steps, sup=args.sup)
        va["select_loss"] = va["nll"] + reach_w * va.get("reach_nll", 0.0)
        improved = (va["accuracy"] > best_acc
                    or (va["accuracy"] == best_acc and va["select_loss"] < best_sel * (1 - args.nll_tie_rel)))
        entry = {"epoch": epoch, "lr_end": opt.param_groups[0]["lr"], "train_acc": correct / max(1, n),
                 "train": {k: v / max(1, n) for k, v in sums.items()},
                 "grad_norm_mean": float(np.mean(gns)), "grad_norm_max": float(np.max(gns)),
                 "valid": strip(va), "train_time_s": train_time, "epoch_time_s": time.time() - te,
                 "is_best": improved}
        if improved:
            best_acc, best_sel, best_epoch, bad = va["accuracy"], va["select_loss"], epoch, 0
            save(run_dir / "best.pt", model, {**meta, "args": {**meta["args"], "edge_mode": getattr(model, "edge_mode", "soft")}, "epoch": epoch, "valid": strip(va)})
            (run_dir / "valid_predictions_best.json").write_text(json.dumps(
                {"epoch": epoch, "ids": va["ids"], "predictions": va["predictions"], "labels": va["labels"]}))
        else:
            bad += 1
        save(run_dir / "last.pt", model, {**meta, "args": {**meta["args"], "edge_mode": getattr(model, "edge_mode", "soft")}, "epoch": epoch, "valid": strip(va)})
        with open(run_dir / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"epoch {epoch:02d} train_acc={entry['train_acc']:.4f} valid_acc={va['accuracy']:.4f} "
              f"tied={va['acc_tied']:.4f} nll={va['nll']:.3e} edgeF1={va['edge_slots']['f1']:.4f} "
              f"pairF1={va['edge_pairs']['f1']:.4f} graph_exact={va['graph_exact_frac']:.3f} "
              + (f"va_reach={va['reach_nll']:.4f} " if "reach_nll" in va else "")
              + ent_line(va)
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
