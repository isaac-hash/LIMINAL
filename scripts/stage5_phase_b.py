"""Stage 5 Phase B: seeds 1-2 for B4, B5, B7 -> official test once per final run -> grid + ablations.

Follows results/official/stage5_baselines/PROPOSAL.md (Phase B rules) and the Phase A
SUMMARY. Hyperparameters are the Phase A choices from lr_sweep.json (B4 stays at 0.003,
approved 2026-11-14). The seed-0 screening runs are the seed-0 final runs.

Test is scored with scripts/final_test_checkpoint.py, which refuses a second scoring;
a run that already has test_results.json is skipped here.

Resumable. Usage:
  python scripts/stage5_phase_b.py all          # train, test, eval
  python scripts/stage5_phase_b.py train|test|eval
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage5_phase_a import OUT, PY, run, run_dir_for, train_cmd  # noqa: E402

PHASE_B_MODELS = ("B4", "B5", "B7")
NEW_SEEDS = (1, 2)
ROOT = OUT / "phase_b"


def final_runs() -> list[Path]:
    runs = []
    for mid in PHASE_B_MODELS:
        rd = run_dir_for(OUT / "screen", f"screen_{mid}_seed0")
        if rd is None:
            raise SystemExit(f"missing seed-0 screening run for {mid}")
        runs.append(rd)
        for s in NEW_SEEDS:
            rd = run_dir_for(ROOT, f"final_{mid}_seed{s}")
            if rd is None:
                raise SystemExit(f"missing Phase B run final_{mid}_seed{s}")
            runs.append(rd)
    return runs


def train() -> None:
    chosen = json.loads((OUT / "lr_sweep.json").read_text())["chosen"]
    for mid in PHASE_B_MODELS:
        for s in NEW_SEEDS:
            name = f"final_{mid}_seed{s}"
            if run_dir_for(ROOT, name):
                print(f"[train] {name}: done, skipping")
                continue
            print(f"[train] {name} lr={chosen[mid]}", flush=True)
            run(train_cmd(mid, chosen[mid], s, name, ROOT, sweep=False), ROOT / f"{name}_console.log")


def test() -> None:
    log = OUT / "phase_b_test.log"
    with open(log, "a", encoding="utf-8") as f:
        for rd in final_runs():
            if (rd / "test_results.json").exists():
                print(f"[test] {rd.name}: already scored, skipping")
                continue
            r = subprocess.run([PY, "scripts/final_test_checkpoint.py", str(rd.relative_to(REPO)),
                                "--i-understand-this-uses-test"], cwd=REPO, capture_output=True, text=True)
            f.write(r.stdout + r.stderr)
            f.flush()
            print(r.stdout.strip() or r.stderr.strip()[-500:], flush=True)
            if r.returncode != 0:
                raise SystemExit(f"test scoring failed for {rd.name}")


def evaluate() -> None:
    runs = final_runs()
    out = OUT / "stage5_ood_results.json"
    if not out.exists():
        run([PY, "-u", "scripts/stage5_eval.py", str(out.relative_to(REPO))]
            + [str(r.relative_to(REPO)) for r in runs], OUT / "phase_b_eval_console.log")
    abl = OUT / "phase_b_ablations.log"
    if not abl.exists():
        with open(abl, "w", encoding="utf-8") as f:
            for rd in runs:
                if rd.parent.name == "screen":
                    continue  # seed 0 already in screening_ablations.log
                f.write(f"== {rd.name}\n")
                f.flush()
                subprocess.run([PY, "scripts/verify_ablations.py", str(rd.relative_to(REPO / "results/official"))],
                               cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    print(f"[eval] wrote {out.relative_to(REPO)} and {abl.relative_to(REPO)}")


def main(argv=None) -> int:
    step = (argv or sys.argv[1:] or ["all"])[0]
    t0 = time.time()
    if step in ("train", "all"):
        train()
    if step in ("test", "all"):
        test()
    if step in ("eval", "all"):
        evaluate()
    print(f"[phase B] {step} finished in {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
