"""IT scout launcher: the partner-scout engine with the IT config, database and reports in this folder.

    python venture/it_scout/scout_it.py run
    python venture/it_scout/scout_it.py rescore
    python venture/it_scout/scout_it.py list [--status shortlisted]
    python venture/it_scout/scout_it.py mark KEY STATUS [--notes "..."]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "partner_scout"
sys.path.insert(0, str(ENGINE))

if "--config" not in sys.argv:
    cfg = HERE / "config.yaml"
    sys.argv += ["--config", str(cfg if cfg.exists() else HERE / "config.example.yaml")]

import scout  # noqa: E402  (the shared engine; it never touches the factory scout's data)

scout.main()
