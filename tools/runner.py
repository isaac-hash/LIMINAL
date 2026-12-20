"""Job runner for the confidence-edges experiment (runs on your machine, in this folder only).

Start it once (e.g. the Run button in your IDE). It then:
* watches  queue/*.json  for job files  {"script": "scripts/x.py", "args": [...]}
* runs each job as  <this python> <script> <args>  with this folder as the working
  directory, at most MAX_PARALLEL at a time;
* writes  jobs/<job>.log  (output) and  jobs/<job>.status  ("running" / "exit <code>");
* touches  runner.heartbeat  every few seconds;
* stops when a file named  STOP  appears, or after MAX_HOURS.

Safety: only Python scripts inside this folder are run, never a shell; the
argument list is passed as-is to the script.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE, JOBS = HERE / "queue", HERE / "jobs"
MAX_PARALLEL = 2
MAX_HOURS = 16


def main() -> int:
    os.chdir(HERE)
    QUEUE.mkdir(exist_ok=True)
    JOBS.mkdir(exist_ok=True)
    (HERE / "runner.info").write_text(json.dumps({"python": sys.executable, "version": sys.version,
                                                    "pid": os.getpid(), "started": time.time()}))
    running: dict[str, subprocess.Popen] = {}
    t_end = time.time() + MAX_HOURS * 3600
    print(f"[runner] watching {QUEUE} with {sys.executable}", flush=True)
    while time.time() < t_end and not (HERE / "STOP").exists():
        (HERE / "runner.heartbeat").write_text(f"{time.time():.0f} running={sorted(running)}")
        for name, proc in list(running.items()):
            code = proc.poll()
            if code is not None:
                (JOBS / f"{name}.status").write_text(f"exit {code}")
                print(f"[runner] {name} finished with {code}", flush=True)
                del running[name]
        for jf in sorted(QUEUE.glob("*.json")):
            if len(running) >= MAX_PARALLEL:
                break
            name = jf.stem
            try:
                job = json.loads(jf.read_text(encoding="utf-8"))
                script = (HERE / job["script"]).resolve()
                if HERE not in script.parents or script.suffix != ".py" or not script.exists():
                    raise ValueError(f"refused script {job['script']!r}")
                args = [str(x) for x in job.get("args", [])]
            except Exception as e:  # noqa: BLE001
                (JOBS / f"{name}.status").write_text(f"rejected {e}")
                jf.rename(JOBS / f"{name}.rejected.json")
                continue
            jf.rename(JOBS / f"{name}.json")
            logf = open(JOBS / f"{name}.log", "w", encoding="utf-8")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            running[name] = subprocess.Popen([sys.executable, str(script), *args], cwd=HERE,
                                             stdout=logf, stderr=subprocess.STDOUT, env=env)
            (JOBS / f"{name}.status").write_text("running")
            print(f"[runner] started {name}", flush=True)
        time.sleep(5)
    for name, proc in running.items():
        proc.wait()
        (JOBS / f"{name}.status").write_text(f"exit {proc.returncode}")
    print("[runner] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
