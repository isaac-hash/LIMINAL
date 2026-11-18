"""Stage 6A driver: LR sweep -> trimmed grid -> eval -> gate -> (if needed) full grid -> eval.

Approved by the user on 2026-11-15: run the trimmed 6A; if it does not give what we
want, run the untrimmed grid. "What we want" is the 6A gate *for LIMINAL*: some
supervision level where P-L reaches valid >= 0.95 at T2 with learned-edge F1 >= 0.95.
If P-L misses it, the rest of the proposal's 6A grid (T0 and T1 x S0/S1/S2 x P-L/P-Gs)
is run too.

Every step is resumable: a run whose summary.json exists is skipped. Two training
jobs run at a time (8 cores, 4 torch threads each). Valid only; never test.

Usage: python -u scripts/stage6a_run.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/official/stage6_learn_graph/phase_a"
PY = sys.executable
PROCS = {"liminal": "PL", "gin_soft": "PGs"}
LRS = ["0.0003", "0.001", "0.003"]
PARALLEL = 2
GATE_ACC, GATE_F1 = 0.95, 0.95


def run_dir(name: str) -> Path | None:
    done = sorted(d for d in ROOT.glob(f"{name}_*Z") if (d / "summary.json").exists())
    return done[-1] if done else None


def train(name: str, extra: list[str]) -> Path:
    d = run_dir(name)
    if d is not None:
        print(f"[skip] {name} -> {d.name}", flush=True)
        return d
    for stale in ROOT.glob(f"{name}_*Z"):        # unfinished earlier attempt: leave it, note it
        print(f"[note] unfinished earlier attempt {stale.name} left in place", flush=True)
    log = ROOT / f"{name}_console.log"
    cmd = [PY, "-u", "scripts/train_text.py", "--run-name", name, "--out-root", str(ROOT.relative_to(REPO)), *extra]
    t = time.time()
    print(f"[start] {name}: {' '.join(extra)}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    d = run_dir(name)
    print(f"[end] {name} rc={rc} {(time.time() - t) / 60:.1f} min -> {d.name if d else 'NO SUMMARY'}", flush=True)
    if d is None:
        raise RuntimeError(f"{name} failed, see {log}")
    return d


def run_all(jobs: list[tuple[str, list[str]]]) -> dict[str, Path]:
    with ThreadPoolExecutor(PARALLEL) as ex:
        futs = {name: ex.submit(train, name, extra) for name, extra in jobs}
        return {name: f.result() for name, f in futs.items()}


def summary(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text())


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "driver_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    # 1. LR sweep at T2, S1, 4k questions x 3 epochs (as in Stage 5's sweeps)
    sweep = [(f"sweep_{tag}_lr{lr}", ["--level", "T2", "--processor", p, "--sup", "S1", "--lr", lr,
                                       "--max-train-samples", "4000", "--epochs", "3"])
             for p, tag in PROCS.items() for lr in LRS]
    dirs = run_all(sweep)
    lr_pick = {}
    for p, tag in PROCS.items():
        cands = []
        for lr in LRS:
            s = summary(dirs[f"sweep_{tag}_lr{lr}"])
            bv = s.get("best_valid", {})
            cands.append((s["best_valid_acc"], -bv.get("select_loss", float("inf")), lr))
        lr_pick[p] = max(cands)[2]
        print(f"[sweep] {tag}: " + ", ".join(f"lr {c[2]}: {c[0]:.4f}" for c in cands) + f" -> {lr_pick[p]}",
              flush=True)
    state["lr_pick"] = lr_pick
    state_path.write_text(json.dumps(state, indent=1))

    def job(level, p, sup):
        return (f"{level}_{PROCS[p]}_{sup}",
                ["--level", level, "--processor", p, "--sup", sup, "--lr", lr_pick[p], "--epochs", "6",
                 "--patience", "3"])

    # 2. trimmed grid: T2 x S0/S1/S2 x P-L/P-Gs, plus a T0 sanity run (P-L, S0)
    trimmed = [job("T2", p, s) for s in ("S0", "S1", "S2") for p in PROCS] + [job("T0", "liminal", "S0")]
    dirs = run_all(trimmed)
    evaluate([dirs[n] for n, _ in trimmed])

    gate = {}
    for s in ("S0", "S1", "S2"):
        for p, tag in PROCS.items():
            bv = summary(dirs[f"T2_{tag}_{s}"]).get("best_valid", {})
            gate[f"T2_{tag}_{s}"] = {"acc": bv.get("accuracy"), "edge_f1": (bv.get("edge_slots") or {}).get("f1"),
                                     "pass": bool(bv and bv["accuracy"] >= GATE_ACC
                                                  and bv["edge_slots"]["f1"] >= GATE_F1)}
    pl_pass = any(v["pass"] for k, v in gate.items() if "_PL_" in k)
    state.update({"gate_trimmed": gate, "pl_gate_pass": pl_pass})
    state_path.write_text(json.dumps(state, indent=1))
    print(f"[gate] {json.dumps(gate)}\n[gate] P-L passes: {pl_pass}", flush=True)

    # 3. untrimmed grid if LIMINAL missed the gate
    if not pl_pass:
        full = [job(lv, p, s) for lv in ("T0", "T1") for s in ("S0", "S1", "S2") for p in PROCS]
        full = [j for j in full if j[0] != "T0_PL_S0"]
        state["full_grid"] = [n for n, _ in full]
        state_path.write_text(json.dumps(state, indent=1))
        dirs.update(run_all(full))
        evaluate([dirs[n] for n, _ in full])
    print("ALL DONE", flush=True)
    return 0


def evaluate(runs: list[Path]) -> None:
    cmd = [PY, "-u", "scripts/stage6_eval.py", "--out", str(ROOT / "stage6a_eval.json"),
           "--runs", *map(str, runs)]
    with open(ROOT / "stage6a_eval_console.log", "a", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"[eval] {len(runs)} runs rc={rc}", flush=True)
    if rc:
        raise RuntimeError("stage6_eval failed")


if __name__ == "__main__":
    raise SystemExit(main())
