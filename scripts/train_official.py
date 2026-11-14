"""Stage 2 training on the OFFICIAL ProsQA splits (internal latent graph only).

Model selection uses the valid split only. The test split is evaluated exactly
once, at the end, on the best-valid checkpoint, and only with --final-test.

Usage:
  python scripts/train_official.py --config configs/experiments/official_n32.yaml
  python scripts/train_official.py --smoke
  python scripts/train_official.py --max-train-samples 2000 --epochs 2
  python scripts/train_official.py --seed 1 --final-test
  python scripts/train_official.py --set model.reasoning_steps=6 --set training.lr=0.002
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import ReasoningDataset, collate_reasoning_batch  # noqa: E402
from src.models.model import ReasoningModel  # noqa: E402
from src.utils.config import Config, load_config  # noqa: E402
from src.utils.slot_guard import (  # noqa: E402
    assert_no_slot_collisions,
    assert_query_slots,
    assert_slot_bijection,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments" / "official_n32.yaml"
DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "official" / "stage2_training"

OFFICIAL_DEFAULTS: dict[str, Any] = {
    "data_dir": "DATA/PROSQA",
    "train_file": "prosqa_train.json",
    "valid_file": "prosqa_valid.json",
    "test_file": "prosqa_test.json",
    "bidirectional": False,
    "relation_direction": "forward",
    "run_name": "official",
    "warmup_epochs": 1,
    "min_lr_ratio": 0.05,
    "patience": 8,
    # Relative NLL improvement needed to win an accuracy tie; < 0 disables the
    # tie-break (Stage 3 behaviour: first epoch to reach the best accuracy).
    "nll_tie_rel": -1.0,
    # Stage 4e: weight of the per-step reachability probe loss (needs
    # model.reach_probe=true); 0 = plain cross-entropy.
    "reach_weight": 0.0,
    "min_delta": 0.0,
    "eval_batch_size": 64,
}


class TestSplitAccessError(RuntimeError):
    """Raised when code tries to evaluate on test without --final-test."""


class NonFiniteLossError(RuntimeError):
    """Raised when the training loss becomes NaN/inf."""


# ---------------------------------------------------------------------------
# Small, separately testable helpers
# ---------------------------------------------------------------------------

def require_test_access(final_test: bool, split_name: str = "test") -> None:
    """Refuse any test-split evaluation unless --final-test was passed."""
    if split_name == "test" and not final_test:
        raise TestSplitAccessError(
            "Test split evaluation requested without --final-test; refusing."
        )


def seed_everything(seed: int) -> torch.Generator:
    """Seed python, numpy and torch; return a seeded generator for DataLoaders."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def make_loader(records, vocab, batch_size: int, shuffle: bool, generator: torch.Generator | None = None) -> DataLoader:
    return DataLoader(
        ReasoningDataset(records, vocab),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_reasoning_batch,
        num_workers=0,
        generator=generator,
    )


def build_model(cfg: Config, vocab) -> ReasoningModel:
    m = cfg.model
    if m.type != "graph":
        raise ValueError("train_official expects model.type == 'graph'")
    if m.reasoning_steps > m.max_reasoning_steps:
        raise ValueError(
            f"reasoning_steps={m.reasoning_steps} exceeds max_reasoning_steps={m.max_reasoning_steps}"
        )
    ext = cfg.external if cfg.external.enabled else None
    act = cfg.activity if cfg.activity.enabled else None
    res = cfg.resolution if cfg.resolution.enabled else None
    return ReasoningModel(config=m, vocab=vocab, activity_config=act,
                          resolution_config=res, external_config=ext)


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    """Linear warmup to 1.0, then cosine decay to min_ratio at total_steps."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model, cfg: Config, steps_per_epoch: int, epochs: int,
                    warmup_epochs: float, min_lr_ratio: float):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    total = max(1, steps_per_epoch * epochs)
    warm = int(round(warmup_epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_multiplier(s, warm, total, min_lr_ratio)
    )
    return opt, sched


def set_reasoning_steps(model, steps: int) -> None:
    """Change the step count of a built model in place (ModelConfig is frozen).

    The workspace reads ``config.reasoning_steps`` at every forward pass and
    shares weights across steps, so this is the only state that has to change.
    """
    for cfg in {id(model.config): model.config, id(model.workspace.config): model.workspace.config}.values():
        object.__setattr__(cfg, "reasoning_steps", int(steps))


def run_epoch(model, loader, optimizer, scheduler, grad_clip: float,
              device: str = "cpu", max_steps: int | None = None,
              step_sampler: Callable[[], int] | None = None,
              reach_weight: float = 0.0) -> dict[str, Any]:
    """One pass of training with plain cross-entropy; aborts on non-finite loss.

    ``step_sampler`` (optional) returns the number of reasoning steps to use for
    each batch (random-depth training, Stage 4b). The configured value is
    restored afterwards, so evaluation always uses ``model.reasoning_steps``.
    ``reach_weight`` > 0 adds ``reach_weight * model.reach_loss`` (Stage 4e).
    """
    if reach_weight > 0 and not getattr(model, "reach_probe", False):
        raise ValueError("reach_weight > 0 needs model.reach_probe=true")
    model.train()
    base_steps = model.config.reasoning_steps
    total_loss, correct, n = 0.0, 0, 0
    step_losses: list[float] = []
    reach_losses: list[float] = []
    grad_norms: list[float] = []
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        facts = batch["facts"].to(device)
        mask = batch["fact_mask"].to(device)
        labels = batch["label"].to(device)
        if step_sampler is not None:
            set_reasoning_steps(model, step_sampler())
        try:
            logits, info = model(facts, mask)
        finally:
            set_reasoning_steps(model, base_steps)
        loss = F.cross_entropy(logits, labels)
        if reach_weight > 0:
            rl = model.reach_loss(info, facts, mask)
            reach_losses.append(rl.item())
            loss = loss + reach_weight * rl
        if not torch.isfinite(loss):
            raise NonFiniteLossError(f"Non-finite loss {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not torch.isfinite(gn):
            raise NonFiniteLossError(f"Non-finite grad norm {gn.item()} at step {step}")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = labels.shape[0]
        step_losses.append(loss.item())
        grad_norms.append(float(gn))
        total_loss += loss.item() * bs
        correct += int((logits.argmax(-1) == labels).sum())
        n += bs
    return {
        "loss": total_loss / max(1, n),
        "acc": correct / max(1, n),
        "n": n,
        "steps": len(step_losses),
        "step_losses": step_losses,
        "reach_loss": float(np.mean(reach_losses)) if reach_losses else None,
        "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else float("nan"),
        "grad_norm_max": float(np.max(grad_norms)) if grad_norms else float("nan"),
    }


def _query_options(record) -> tuple[str | None, str | None]:
    o0 = o1 = None
    for f in record["input_facts"]:
        if f.get("key") == "query_opt0":
            o0 = f.get("op")
        elif f.get("key") == "query_opt1":
            o1 = f.get("op")
    return o0, o1


def indegree_info(records) -> dict[str, dict[str, Any]]:
    """Per record id: in-degrees of the two options from the FORWARD relation facts.

    Must be called on forward-only records (bidirectional=False, before any
    direction transform). ``tied`` marks examples where the in-degree shortcut
    (pick the lower-in-degree option) carries no information.
    """
    out = {}
    for r in records:
        if (r.get("meta") or {}).get("bidirectional"):
            raise ValueError("in-degree subsets need forward-only (bidirectional=False) records")
        o0, o1 = _query_options(r)
        indeg: dict[str, int] = {}
        for f in r["input_facts"]:
            if f.get("type") == "relation":
                indeg[f["key"]] = indeg.get(f["key"], 0) + 1
        d0, d1 = indeg.get(o0, 0), indeg.get(o1, 0)
        out[r["id"]] = {"indeg0": d0, "indeg1": d1, "tied": d0 == d1,
                        "shortcut_pred": None if d0 == d1 else (0 if d0 < d1 else 1),
                        "label": int(r["ground_truth"])}
    return out


def indegree_subset_metrics(ids, preds, labels, info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tied = [p == y for i, p, y in zip(ids, preds, labels) if info[i]["tied"]]
    untied = [p == y for i, p, y in zip(ids, preds, labels) if not info[i]["tied"]]
    return {
        "n_tied": len(tied), "acc_tied": (sum(tied) / len(tied)) if tied else None,
        "n_untied": len(untied), "acc_untied": (sum(untied) / len(untied)) if untied else None,
    }


def indegree_shortcut_baseline(info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Accuracy of 'pick the lower-in-degree option' (ties scored as 0.5)."""
    vals = list(info.values())
    untied = [v for v in vals if not v["tied"]]
    hit = sum(v["shortcut_pred"] == v["label"] for v in untied)
    n = len(vals)
    return {"n": n, "n_tied": n - len(untied),
            "acc_untied": hit / len(untied) if untied else None,
            "acc_overall_ties_half": (hit + 0.5 * (n - len(untied))) / n if n else None}


def reverse_relation_facts(records) -> list[dict]:
    """Swap subject/object of every relation fact (returns new records).

    ReasoningModel sends messages dst -> src of E_0 (receiver i aggregates
    E[i, j]), so with forward facts information flows child -> parent. Reversing
    the facts makes it flow root -> descendants, without touching model code.
    """
    out = []
    for r in records:
        r2 = dict(r)
        r2["input_facts"] = [
            {**f, "entity": f["key"], "key": f.get("name") or f["entity"]} if f.get("type") == "relation" else f
            for f in r["input_facts"]
        ]
        out.append(r2)
    return out


def make_run_dir(out_root: Path, run_name: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


@torch.no_grad()
def valid_reach_loss(model, records, vocab, batch_size: int) -> float:
    """Mean reach-probe BCE on a split at the model's configured step count (Stage 4e).

    Labels come from the input relation facts, so this uses no answer labels.
    """
    model.eval()
    tot, n = 0.0, 0
    for b in make_loader(records, vocab, batch_size, False):
        _, info = model(b["facts"], b["fact_mask"])
        tot += float(model.reach_loss(info, b["facts"], b["fact_mask"])) * len(b["label"])
        n += len(b["label"])
    return tot / max(1, n)


def save_best(path: Path, model, cfg_dict: dict, epoch: int, metrics: dict, seed: int) -> None:
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": cfg_dict,
        "epoch": epoch,
        "valid_metrics": metrics,
        "seed": seed,
    }, path)


def load_model_from_checkpoint(path: Path, vocab) -> ReasoningModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = build_model(cfg, vocab)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def final_test_eval(final_test: bool, ckpt_path: Path, vocab, test_records,
                    eval_fn: Callable, batch_size: int = 64) -> dict:
    """The single test evaluation: best-valid checkpoint, only with --final-test."""
    require_test_access(final_test, "test")
    model = load_model_from_checkpoint(ckpt_path, vocab)
    return eval_fn(model, test_records, vocab, device="cpu", batch_size=batch_size,
                   allow_test=True, split_name="test")


def config_from_dict(d: dict) -> Config:
    """Rebuild a Config from a resolved dict (written by resolve_config)."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.safe_dump(d, f)
        tmp = f.name
    try:
        return load_config(tmp)
    finally:
        os.unlink(tmp)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """Turn ['model.reasoning_steps=6', ...] into a nested dict."""
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override '{pair}' must look like section.key=value")
        key, raw = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def resolve_config(config_path: Path, overrides: dict[str, Any]) -> tuple[Config, dict[str, Any], dict[str, Any]]:
    """Return (Config, official-section dict, fully resolved dict for saving)."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    official = dict(OFFICIAL_DEFAULTS)
    official.update(raw.get("official", {}) or {})
    official.update(overrides.get("official", {}) or {})
    core_over = {k: v for k, v in overrides.items() if k != "official"}
    cfg = load_config(config_path, core_over)
    resolved = {
        "seed": cfg.seed,
        "model": asdict(cfg.model),
        "external": asdict(cfg.external),
        "activity": asdict(cfg.activity),
        "resolution": asdict(cfg.resolution),
        "training": asdict(cfg.training),
    }
    return cfg, official, resolved


def git_info() -> dict[str, Any]:
    def _run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=REPO_ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = _run("status", "--porcelain")
    return {"commit": _run("rev-parse", "HEAD"), "branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def env_info() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def run_slot_guards(model, vocab, splits: dict[str, list], num_slots: int, batch_size: int) -> dict:
    report = {"vocab": assert_slot_bijection(vocab, num_slots)}
    for name, recs in splits.items():
        report[name] = assert_no_slot_collisions(recs, vocab, num_slots)
        # Query-slot check over the whole split (cheap: no forward pass).
        n = 0
        for i in range(0, len(recs), batch_size):
            chunk = recs[i:i + batch_size]
            batch = collate_reasoning_batch([ReasoningDataset(chunk, vocab)[j] for j in range(len(chunk))])
            n += assert_query_slots(model, batch, chunk, vocab)["num_checked"]
        report[name]["query_slots_checked"] = n
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train LIMINAL on official ProsQA (stage 2)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="SECTION.KEY=VALUE", help="Config override (repeatable).")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-valid-samples", type=int, default=None,
                   help="Only for quick debugging; leave unset for model selection runs.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--smoke", action="store_true",
                   help="Tiny fast run: 256 train, 64 valid, 1 epoch, batch 16.")
    p.add_argument("--final-test", action="store_true",
                   help="After training, evaluate the best-valid checkpoint on test once.")
    p.add_argument("--train-hops", default=None,
                   help="Comma list (e.g. 3,4): train only on these hop counts; model selection "
                        "uses valid examples with these hops; other valid hops are reported as OOD only.")
    p.add_argument("--random-steps", default=None, metavar="LO,HI",
                   help="Sample reasoning steps uniformly in [LO, HI] per training batch.")
    p.add_argument("--time-only-steps", type=int, default=None,
                   help="Time this many training steps on the full train split, report s/epoch, then exit.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = parse_overrides(args.overrides)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs
    if args.smoke:
        overrides.setdefault("training", {}).update({"epochs": 1, "batch_size": 16})
        args.max_train_samples = args.max_train_samples or 256
        args.max_valid_samples = args.max_valid_samples or 64
        if args.final_test:
            raise SystemExit("--smoke and --final-test are mutually exclusive.")
    cfg, official, resolved = resolve_config(args.config, overrides)
    seed = cfg.seed
    num_slots = cfg.model.latent_slots
    gen = seed_everything(seed)

    # Contract modules (written by another stage). Import lazily so the helpers
    # above stay importable for unit tests without them.
    try:
        from src.data.prosqa_official import load_prosqa_official, build_official_vocab
        from src.evaluation.official_eval import evaluate_official
    except ImportError as e:
        print(f"[abort] official data/eval modules unavailable: {e}", file=sys.stderr)
        return 2

    data_dir = REPO_ROOT / official["data_dir"]
    load = lambda fname, max_n: load_prosqa_official(  # noqa: E731
        data_dir / fname, num_slots=num_slots, seed=seed, max_samples=max_n,
        bidirectional=official["bidirectional"])
    t0 = time.time()
    train_recs = load(official["train_file"], args.max_train_samples)
    valid_recs = load(official["valid_file"], args.max_valid_samples)
    # Test records are loaded for structural slot guards only (no labels read,
    # no forward pass) unless --final-test is given.
    test_recs = load(official["test_file"], None)
    print(f"[data] train={len(train_recs)} valid={len(valid_recs)} test={len(test_recs)} "
          f"({time.time() - t0:.1f}s)")
    valid_ood = []
    if args.train_hops:
        hop_set = {int(h) for h in args.train_hops.split(",")}
        hops_of = lambda r: r["difficulty"]["num_hops"]  # noqa: E731
        train_recs = [r for r in train_recs if hops_of(r) in hop_set]
        valid_ood = [r for r in valid_recs if hops_of(r) not in hop_set]
        valid_recs = [r for r in valid_recs if hops_of(r) in hop_set]
        if not train_recs or not valid_recs:
            raise SystemExit(f"--train-hops {args.train_hops}: empty train or selection split")
        official["train_hops"] = sorted(hop_set)
        print(f"[hops] train hops {sorted(hop_set)}: train={len(train_recs)} "
              f"valid_select={len(valid_recs)} valid_ood={len(valid_ood)} (OOD never used for selection)")
    step_sampler = None
    if args.random_steps:
        lo, hi = (int(x) for x in args.random_steps.split(","))
        if not (1 <= lo <= hi <= cfg.model.max_reasoning_steps):
            raise SystemExit(f"--random-steps {lo},{hi} must satisfy 1<=LO<=HI<=max_reasoning_steps")
        step_rng = random.Random(seed + 991)
        step_sampler = lambda: step_rng.randint(lo, hi)  # noqa: E731
        official["random_steps"] = [lo, hi]

    # In-degree shortcut bookkeeping (needs forward-only facts, computed before
    # any direction transform). Valid only; test is never inspected here.
    valid_indeg = None
    if not official["bidirectional"]:
        valid_indeg = indegree_info(valid_recs)
        print(f"[indeg] valid shortcut baseline: {indegree_shortcut_baseline(valid_indeg)}")
    direction = official["relation_direction"]
    if direction == "reversed":
        if official["bidirectional"]:
            raise SystemExit("relation_direction=reversed requires bidirectional=false")
        train_recs, valid_recs, test_recs, valid_ood = (
            reverse_relation_facts(x) for x in (train_recs, valid_recs, test_recs, valid_ood))
    elif direction != "forward":
        raise SystemExit(f"unknown relation_direction {direction!r}")

    # Vocab from train+valid only; the test guard below fails if test needs unseen tokens.
    vocab = build_official_vocab(train_recs + valid_recs + valid_ood, num_slots=num_slots)
    model = build_model(cfg, vocab)
    n_params = sum(p.numel() for p in model.parameters())

    try:
        guard_report = run_slot_guards(model, vocab, {"train": train_recs, "valid": valid_recs,
                                                      "test": test_recs}, num_slots, 256)
    except ValueError as e:
        print(f"[abort] slot guard failed: {e}", file=sys.stderr)
        return 3
    print(f"[guard] ok: {guard_report}")

    train_loader = make_loader(train_recs, vocab, cfg.training.batch_size, shuffle=True, generator=gen)
    epochs = cfg.training.epochs

    if args.time_only_steps:
        opt, sched = build_optimizer(model, cfg, len(train_loader), epochs,
                                     official["warmup_epochs"], official["min_lr_ratio"])
        run_epoch(model, train_loader, opt, sched, cfg.training.grad_clip, max_steps=2)  # warm-up
        t = time.time()
        r = run_epoch(model, train_loader, opt, sched, cfg.training.grad_clip, max_steps=args.time_only_steps)
        dt = (time.time() - t) / max(1, r["steps"])
        print(json.dumps({"sec_per_step": dt, "steps_per_epoch": len(train_loader),
                          "est_sec_per_train_epoch": dt * len(train_loader),
                          "batch_size": cfg.training.batch_size, "n_train": len(train_recs)}))
        return 0

    run_name = args.run_name or official["run_name"] + ("_smoke" if args.smoke else "")
    run_dir = make_run_dir(args.out_root, run_name)
    resolved["official"] = official
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    torch.save(vocab, run_dir / "vocab.pt")
    with open(run_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"entities": vocab.entities, "keys": vocab.keys, "ops": vocab.ops,
                   "fact_types": vocab.fact_types}, f, indent=1)
    meta = {
        "argv": sys.argv if argv is None else argv, "args": {k: str(v) for k, v in vars(args).items()},
        "seed": seed, "git": git_info(), "env": env_info(), "n_params": n_params,
        "n_train": len(train_recs), "n_valid": len(valid_recs), "n_test_loaded": len(test_recs),
        "slot_guards": guard_report,
        "valid_indegree_shortcut": indegree_shortcut_baseline(valid_indeg) if valid_indeg else None,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "loss": "plain cross-entropy (LossComputer reduces to CE with external/activity/resolution off)",
    }
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(meta), f, indent=2)

    opt, sched = build_optimizer(model, cfg, len(train_loader), epochs,
                                 official["warmup_epochs"], official["min_lr_ratio"])
    eval_bs = official["eval_batch_size"]
    log_path = run_dir / "epochs.jsonl"
    best_acc, best_epoch, best_nll, bad = -1.0, -1, float("inf"), 0
    status = "completed"
    print(f"[train] {run_dir.name}: params={n_params} epochs={epochs} steps/epoch={len(train_loader)}")
    for epoch in range(epochs):
        t = time.time()
        lr_start = opt.param_groups[0]["lr"]
        try:
            tr = run_epoch(model, train_loader, opt, sched, cfg.training.grad_clip,
                           step_sampler=step_sampler,
                           reach_weight=float(official.get("reach_weight", 0.0)))
        except NonFiniteLossError as e:
            status = f"aborted_nonfinite: {e}"
            print(f"[abort] {e}", file=sys.stderr)
            break
        train_time = time.time() - t
        model.eval()
        va_full = evaluate_official(model, valid_recs, vocab, device="cpu", batch_size=eval_bs,
                                    allow_test=False, split_name="valid")
        va = {k: v for k, v in va_full.items() if k not in ("ids", "predictions", "labels")}
        if valid_indeg is not None:
            va["indegree"] = indegree_subset_metrics(va_full["ids"], va_full["predictions"],
                                                     va_full["labels"], valid_indeg)
        reach_w = float(official.get("reach_weight", 0.0))
        if reach_w > 0:
            va["reach_nll"] = valid_reach_loss(model, valid_recs, vocab, eval_bs)
        # Tie-break score: valid NLL, plus the weighted reach-probe loss when that
        # loss is trained (otherwise a saturated valid accuracy picks an epoch
        # whose probe has barely trained).
        va["select_loss"] = (va.get("nll", float("inf"))
                             + reach_w * va.get("reach_nll", 0.0))
        if valid_ood:
            vo = evaluate_official(model, valid_ood, vocab, device="cpu", batch_size=eval_bs,
                                   allow_test=False, split_name="valid")
            va["ood"] = {"accuracy": vo["accuracy"], "n": vo["n"], "per_hop": vo.get("per_hop")}
        entry = {
            "epoch": epoch, "lr_start": lr_start, "lr_end": opt.param_groups[0]["lr"],
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "grad_norm_mean": tr["grad_norm_mean"], "grad_norm_max": tr["grad_norm_max"],
            "valid_acc": va["accuracy"], "valid": va,
            "train_time_s": train_time, "epoch_time_s": time.time() - t,
        }
        # Valid-only selection: higher accuracy wins; on an exact accuracy tie
        # (e.g. valid saturated at 1.000) the lower mean valid NLL wins, so a
        # later, better-calibrated epoch can replace the first one to saturate.
        acc_gain = va["accuracy"] > best_acc + official["min_delta"]
        nll_tie_win = (va["accuracy"] == best_acc
                       and va["select_loss"] < best_nll * (1.0 - official["nll_tie_rel"]))
        improved = acc_gain or (official["nll_tie_rel"] >= 0 and nll_tie_win)
        if improved:
            best_acc, best_epoch, best_nll, bad = va["accuracy"], epoch, va["select_loss"], 0
            save_best(run_dir / "best.pt", model, resolved, epoch, _jsonable(va), seed)
            with open(run_dir / "valid_predictions_best.json", "w", encoding="utf-8") as f:
                json.dump(_jsonable({"epoch": epoch, "ids": va_full["ids"],
                                     "predictions": va_full["predictions"],
                                     "labels": va_full["labels"]}), f)
        else:
            bad += 1
        # Last-epoch checkpoint for diagnostics only; never used for selection or test.
        save_best(run_dir / "last.pt", model, resolved, epoch, _jsonable(va), seed)
        entry["is_best"] = improved
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(entry)) + "\n")
        tied = (va.get("indegree") or {}).get("acc_tied")
        print(f"epoch {epoch:03d} loss={tr['loss']:.4f} train_acc={tr['acc']:.4f} "
              f"valid_acc={va['accuracy']:.4f} nll={va.get('nll', float('nan')):.2e} "
              + (f"ood_acc={va['ood']['accuracy']:.4f} " if valid_ood else "")
              + f"tied_acc={tied if tied is None else round(tied, 4)} best={best_acc:.4f}@{best_epoch} "
              + (f"reach={tr['reach_loss']:.4f} va_reach={va['reach_nll']:.4f} "
                 if tr.get('reach_loss') is not None else "")
              + f"gn={tr['grad_norm_mean']:.3f} lr={lr_start:.2e} t={entry['epoch_time_s']:.1f}s", flush=True)
        if bad >= official["patience"]:
            status = f"early_stopped_at_epoch_{epoch}"
            break

    summary = {"status": status, "best_valid_acc": best_acc, "best_epoch": best_epoch,
               "finished_utc": datetime.now(timezone.utc).isoformat()}

    if args.final_test:
        if best_epoch < 0:
            summary["test"] = "skipped: no best checkpoint"
        else:
            te = final_test_eval(args.final_test, run_dir / "best.pt", vocab, test_recs,
                                 evaluate_official, eval_bs)
            summary["test"] = _jsonable(te)
            with open(run_dir / "test_results.json", "w", encoding="utf-8") as f:
                json.dump(summary["test"], f, indent=2)
            print(f"[test] accuracy={te['accuracy']:.4f} (n={te.get('n')})")
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, indent=2)
    print(f"[done] {status}; best valid {best_acc:.4f} at epoch {best_epoch}; dir={run_dir}")
    return 1 if status.startswith("aborted") or best_epoch < 0 else 0


if __name__ == "__main__":
    sys.exit(main())
