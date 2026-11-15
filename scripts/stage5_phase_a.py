"""Stage 5 Phase A: LR sweep -> screening runs (seed 0) -> harder-graph eval + ablations.

Follows results/official/stage5_baselines/PROPOSAL.md. Never touches the test split
(no --final-test anywhere in Phase A). Resumable: a step whose output already
exists is skipped, so the script can be re-run after an interruption.

Usage:
  python scripts/stage5_phase_a.py all            # sweep, pick, screen, eval
  python scripts/stage5_phase_a.py sweep|pick|screen|eval
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/official/stage5_baselines"
PY = sys.executable

# id: processor, tied, layers, aggregation, width (auto_width vs LIMINAL's 38,466 processor params), reach probe
MODELS = {
    "B1": dict(processor="gin", tied=False, layers=8, agg="sum", width=36, reach=False),
    "B2": dict(processor="gin", tied=False, layers=8, agg="max", width=36, reach=False),
    "B3": dict(processor="gat", tied=False, layers=8, agg="max", width=36, reach=False),
    "B4": dict(processor="gin", tied=True, layers=8, agg="max", width=296, reach=False),
    "B5": dict(processor="gin", tied=True, layers=8, agg="max", width=296, reach=True),
    "B6": dict(processor="gin", tied=False, layers=8, agg="max", width=36, reach=True),
    "B7": dict(processor="slot_transformer", tied=False, layers=4, agg="max", width=24, reach=False),
    "B8": dict(processor="slot_transformer", tied=True, layers=4, agg="max", width=100, reach=True),
}
LRS = ["0.0003", "0.001", "0.003"]  # decimals: YAML 1.1 reads "3e-3" as a string


def train_cmd(mid: str, lr: str, seed: int, run_name: str, out_root: Path, sweep: bool) -> list[str]:
    m = MODELS[mid]
    cmd = [PY, "-u", "scripts/train_official.py", "--seed", str(seed), "--run-name", run_name,
           "--out-root", str(out_root.relative_to(REPO)),
           "--set", f"model.processor={m['processor']}",
           "--set", f"model.processor_tied={str(m['tied']).lower()}",
           "--set", f"model.processor_layers={m['layers']}",
           "--set", f"model.processor_width={m['width']}",
           "--set", f"model.aggregation={m['agg']}",
           "--set", "model.max_reasoning_steps=64",
           "--set", f"training.lr={lr}",
           "--set", "official.nll_tie_rel=0.1"]
    if m["tied"]:
        cmd += ["--random-steps", "4,24"]
    if m["reach"]:
        cmd += ["--set", "model.reach_probe=true", "--set", "official.reach_weight=1.0"]
    if sweep:
        cmd += ["--max-train-samples", "4000", "--epochs", "3"]
    else:
        cmd += ["--epochs", "6", "--set", "official.patience=3"]
    return cmd


def run_dir_for(root: Path, run_name: str) -> Path | None:
    hits = sorted(p for p in root.glob(f"{run_name}_*") if p.is_dir() and (p / "best.pt").exists()
                  and (p / "summary.json").exists())
    return hits[-1] if hits else None


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    print(f"  exit={r.returncode} {time.time() - t:.0f}s  log={log.relative_to(REPO)}", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed, see {log}")


def best_entry(run: Path) -> dict:
    rows = [json.loads(l) for l in (run / "epochs.jsonl").read_text(encoding="utf-8").splitlines() if l]
    best = [r for r in rows if r.get("is_best")]
    return best[-1]


def sweep() -> None:
    root = OUT / "lr_sweep"
    for mid in MODELS:
        for lr in LRS:
            name = f"lr_{mid}_{lr}"
            if run_dir_for(root, name):
                print(f"[sweep] {name}: done, skipping")
                continue
            print(f"[sweep] {name}", flush=True)
            run(train_cmd(mid, lr, 0, name, root, sweep=True), root / f"{name}_console.log")


def pick() -> dict:
    root = OUT / "lr_sweep"
    table, chosen = {}, {}
    for mid in MODELS:
        rows = []
        for lr in LRS:
            rd = run_dir_for(root, f"lr_{mid}_{lr}")
            if rd is None:
                raise SystemExit(f"missing sweep run lr_{mid}_{lr}")
            e = best_entry(rd)
            rows.append({"lr": lr, "valid_acc": e["valid_acc"], "select_loss": e["valid"]["select_loss"],
                         "epoch": e["epoch"], "run": rd.name})
        # higher valid accuracy first, then lower select loss (valid NLL + reach loss)
        best = sorted(rows, key=lambda r: (-r["valid_acc"], r["select_loss"]))[0]
        table[mid], chosen[mid] = rows, best["lr"]
        print(f"[pick] {mid}: " + "  ".join(f"lr={r['lr']} acc={r['valid_acc']:.4f} sel={r['select_loss']:.2e}"
                                            for r in rows) + f"  -> {best['lr']}")
    (OUT / "lr_sweep.json").write_text(json.dumps({"rule": "max valid_acc, then min valid select_loss",
                                                   "chosen": chosen, "runs": table}, indent=2))
    return chosen


def screen() -> None:
    chosen = json.loads((OUT / "lr_sweep.json").read_text())["chosen"]
    root = OUT / "screen"
    for mid in MODELS:
        name = f"screen_{mid}_seed0"
        if run_dir_for(root, name):
            print(f"[screen] {name}: done, skipping")
            continue
        print(f"[screen] {name} lr={chosen[mid]}", flush=True)
        run(train_cmd(mid, chosen[mid], 0, name, root, sweep=False), root / f"{name}_console.log")


def evaluate() -> None:
    root = OUT / "screen"
    runs = []
    for mid in MODELS:
        rd = run_dir_for(root, f"screen_{mid}_seed0")
        if rd is None:
            raise SystemExit(f"missing screening run for {mid}")
        runs.append(rd)
    out = OUT / "screening_ood_results.json"
    if not out.exists():
        run([PY, "-u", "scripts/stage5_eval.py", str(out.relative_to(REPO))] + [str(r.relative_to(REPO)) for r in runs],
            OUT / "screening_eval_console.log")
    abl = OUT / "screening_ablations.log"
    if not abl.exists():
        with open(abl, "w", encoding="utf-8") as f:
            for rd in runs:
                f.write(f"== {rd.name}\n")
                f.flush()
                subprocess.run([PY, "scripts/verify_ablations.py", str(rd.relative_to(REPO / "results/official"))],
                               cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    print(f"[eval] wrote {out.relative_to(REPO)} and {abl.relative_to(REPO)}")


def main(argv=None) -> int:
    step = (argv or sys.argv[1:] or ["all"])[0]
    t0 = time.time()
    if step in ("sweep", "all"):
        sweep()
    if step in ("pick", "all"):
        pick()
    if step in ("screen", "all"):
        screen()
    if step in ("eval", "all"):
        evaluate()
    print(f"[phase A] {step} finished in {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
