"""Stage 6B, trimmed finish (user decision, 2026-11-16).

The driver (scripts/stage6b_run.py) was stopped after the LR sweep and while the two S1
grid runs were training. The user cut the two answer-only (S0) full runs: the sweep had
already shown that S0 finds only the in-degree shortcut for both processors, and a full
run confirming it changes no decision.

This script finishes what is left:
  1. waits for the running T2_PL_S1 and T2_PGs_S1 (started by the driver; not restarted);
  2. as soon as one of them is done, trains the GIN depth control (P-Gs, S1, random T 4-48);
  3. evaluates the three runs (scripts/stage6b_eval.py) and writes the gate.

Valid only; never test. Usage: python -u scripts/stage6b_finish.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage6b_run import GATE_ACC, ROOT, evaluate, run_dir, summary, train  # noqa: E402

S1_RUNS = ("T2_PL_S1", "T2_PGs_S1")
POLL_S = 60


def main() -> int:
    state_path = ROOT / "driver_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state["trimmed"] = "S0 grid runs cut by the user on 2026-11-16 (sweep: in-degree shortcut only)"
    state_path.write_text(json.dumps(state, indent=1))
    while not any(run_dir(n) for n in S1_RUNS):
        time.sleep(POLL_S)
    print(f"[finish] first S1 run done: {[n for n in S1_RUNS if run_dir(n)]}", flush=True)
    lr = state["lr_pick"]["PGs_S1"]
    ctrl = train("T2_PGs_S1_T48", ["--processor", "gin_soft", "--sup", "S1", "--lr", lr, "--epochs", "6",
                                   "--patience", "3", "--random-steps", "4,48"])
    while not all(run_dir(n) for n in S1_RUNS):
        time.sleep(POLL_S)
    dirs = {n: run_dir(n) for n in S1_RUNS}
    dirs["T2_PGs_S1_T48"] = ctrl
    evaluate(list(dirs.values()))
    gate = {}
    for n, d in dirs.items():
        bv = summary(d).get("best_valid", {})
        gate[n] = {"acc": bv.get("accuracy"), "edge_f1": (bv.get("edge_slots") or {}).get("f1"),
                   "pass": bool(bv and bv["accuracy"] >= GATE_ACC)}
    state.update({"gate": gate, "gate_pass_any": any(v["pass"] for v in gate.values()),
                  "gate_pass_PL": gate["T2_PL_S1"]["pass"]})
    state_path.write_text(json.dumps(state, indent=1))
    print(f"[gate] {json.dumps(gate)}", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
