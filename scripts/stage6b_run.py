"""Stage 6B driver: LR sweep (S0 and S1) -> grid -> GIN depth control -> eval -> gate.

Approved by the user on 2026-11-15 ("Yes, start 6B"): learned entities, edges and query
roles at T2; S0 / S1 for LIMINAL (P-L) and soft GIN-max (P-Gs); an LR sweep per
processor *and* supervision level (6A picked the LR at S1 and S0 collapsed at it);
plus the training-depth control from the 6A next steps (P-Gs, S1, random T 4-48).

Model (smokes 1-4, phase_b/aborted_smokes): every identity cluster is a slot (no mention
score), role pointers learned from the question with a role-distinctness prior. If a
processor's S0 sweep never beats 0.6 (answer-only did not learn, as in the smokes), its S0
grid run uses the intermediate rung instead: learned entities and edges, query roles given
(``--roles given``), LR 0.001. That rung is reported as such.

Gate (proposal §7): some model reaches valid >= 0.95 at T2 with no given mapping.

Resumable: a run whose summary.json exists is skipped. Two jobs at a time. Valid only.
Usage: python -u scripts/stage6b_run.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/official/stage6_learn_graph/phase_b"
PY = sys.executable
PROCS = {"liminal": "PL", "gin_soft": "PGs"}
SUPS = ("S1", "S0")
LRS = ["0.0003", "0.001", "0.003"]
PARALLEL = 2
GATE_ACC = 0.95
COMMON = ["--entities", "learned", "--mentions", "none", "--level", "T2"]
S0_FLOOR = 0.6          # an S0 sweep that never beats this is "did not learn"
FALLBACK_LR = "0.001"


def run_dir(name: str) -> Path | None:
    done = sorted(d for d in ROOT.glob(f"{name}_2*Z") if (d / "summary.json").exists())  # timestamp only: "X" must not match "X_T48_..."
    return done[-1] if done else None


def train(name: str, extra: list[str]) -> Path:
    d = run_dir(name)
    if d is not None:
        print(f"[skip] {name} -> {d.name}", flush=True)
        return d
    for stale in ROOT.glob(f"{name}_*Z"):
        print(f"[note] unfinished earlier attempt {stale.name} left in place", flush=True)
    log = ROOT / f"{name}_console.log"
    cmd = [PY, "-u", "scripts/train_text.py", "--run-name", name, "--out-root", str(ROOT.relative_to(REPO)),
           *COMMON, *extra]
    t = time.time()
    print(f"[start] {name}: {' '.join(extra)}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    d = run_dir(name)
    print(f"[end] {name} rc={rc} {(time.time() - t) / 60:.1f} min -> {d.name if d else 'NO SUMMARY'}", flush=True)
    if d is None:
        raise RuntimeError(f"{name} failed, see {log}")
    return d


def run_all(jobs):
    with ThreadPoolExecutor(PARALLEL) as ex:
        futs = {name: ex.submit(train, name, extra) for name, extra in jobs}
        return {name: f.result() for name, f in futs.items()}


def summary(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text())


def evaluate(runs) -> None:
    cmd = [PY, "-u", "scripts/stage6b_eval.py", "--out", str(ROOT / "stage6b_eval.json"), "--runs", *map(str, runs)]
    with open(ROOT / "stage6b_eval_console.log", "a", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"[eval] {len(runs)} runs rc={rc}", flush=True)
    if rc:
        raise RuntimeError("stage6b_eval failed")


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "driver_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    # 1. LR sweep: 4k questions x 3 epochs, per processor and supervision level
    sweep = [(f"sweep_{tag}_{s}_lr{lr}", ["--processor", p, "--sup", s, "--lr", lr,
                                          "--max-train-samples", "4000", "--epochs", "3"])
             for s in SUPS for p, tag in PROCS.items() for lr in LRS]
    dirs = run_all(sweep)
    lr_pick = {}
    for s in SUPS:
        for p, tag in PROCS.items():
            cands = []
            for lr in LRS:
                sm = summary(dirs[f"sweep_{tag}_{s}_lr{lr}"])
                bv = sm.get("best_valid", {})
                cands.append((sm["best_valid_acc"], -bv.get("select_loss", float("inf")), lr))
            best = max(cands)
            lr_pick[f"{tag}_{s}"] = best[2]
            if s == "S0" and best[0] < S0_FLOOR:
                lr_pick[f"{tag}_{s}"] = "fallback"
            print(f"[sweep] {tag} {s}: " + ", ".join(f"lr {c[2]}: {c[0]:.4f}" for c in cands)
                  + f" -> {lr_pick[f'{tag}_{s}']}", flush=True)
    state["lr_pick"] = lr_pick
    state_path.write_text(json.dumps(state, indent=1))

    # 2. grid: T2 x S0/S1 x P-L/P-Gs, 6 epochs; 3. P-Gs S1 trained with random T 4-48
    grid = []
    for s in SUPS:
        for p, tag in PROCS.items():
            lr = lr_pick[f"{tag}_{s}"]
            if lr == "fallback":
                grid.append((f"T2_{tag}_{s}_rolesgiven", ["--processor", p, "--sup", s, "--lr", FALLBACK_LR,
                                                          "--roles", "given", "--epochs", "6", "--patience", "3"]))
            else:
                grid.append((f"T2_{tag}_{s}", ["--processor", p, "--sup", s, "--lr", lr,
                                               "--epochs", "6", "--patience", "3"]))
    grid.append(("T2_PGs_S1_T48", ["--processor", "gin_soft", "--sup", "S1", "--lr", lr_pick["PGs_S1"],
                                   "--epochs", "6", "--patience", "3", "--random-steps", "4,48"]))
    dirs = run_all(grid)
    evaluate([dirs[n] for n, _ in grid])

    gate = {}
    for n, _ in grid:
        bv = summary(dirs[n]).get("best_valid", {})
        gate[n] = {"acc": bv.get("accuracy"), "edge_f1": (bv.get("edge_slots") or {}).get("f1"),
                   "roles_given": n.endswith("_rolesgiven"),
                   "pass": bool(bv and bv["accuracy"] >= GATE_ACC and not n.endswith("_rolesgiven"))}
    state.update({"gate": gate, "gate_pass_any": any(v["pass"] for v in gate.values()),
                  "gate_pass_PL": any(v["pass"] for k, v in gate.items() if "_PL_" in k)})
    state_path.write_text(json.dumps(state, indent=1))
    print(f"[gate] {json.dumps(gate)}", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
