"""Copy agent memory from a SQLite file into Postgres (`python -m liminal_api.admin copy-memory`).

Safe to repeat: every row gets a fingerprint of its content (`records.origin`), and a fingerprint already in Postgres is
skipped. Rows keep their owner, their time and their order. The SQLite file is only read. One caution: a record that was
forgotten in Postgres after a copy comes back if the same file is copied again.
"""
from __future__ import annotations

import hashlib, json, sqlite3
from collections import Counter
from pathlib import Path

from liminal_api import db as DBL
from liminal_api.memory import _nfc, _setup

STORE = DBL.Store(lambda: "", _setup)
BATCH = 500


class CopyError(Exception):
    pass


def _source(path: Path) -> list[tuple]:
    """[(owner, ns, key, value, source, step, quote, ts, origin)] in the order they were recorded."""
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)       # through SQLite, so the -wal file is included
    try:
        rows = con.execute("SELECT owner, ns, key, value, source, step, quote, ts FROM records ORDER BY id").fetchall()
    except sqlite3.DatabaseError:
        raise CopyError(f"{path} is not a LIMINAL memory file") from None
    finally:
        con.close()
    seen, out = Counter(), []
    for r in rows:
        h = hashlib.sha256(json.dumps(r).encode()).hexdigest()
        seen[h] += 1                                                           # identical rows are numbered, so all are kept
        out.append((r[0], _nfc(r[1]), _nfc(r[2]), *r[3:], f"{h}:{seen[h]}"))
    return out


def copy(source: str, dry_run: bool = False) -> dict:
    if not DBL.url():
        raise CopyError("set DATABASE_URL to the Postgres database to copy into")
    path = Path(source)
    if not path.is_file():
        raise CopyError(f"no such file: {source}")
    rows = _source(path)
    try:
        with STORE.write() as c:
            for owner in sorted({r[0] for r in rows}):
                c.lock("memory|" + owner)
            have = {o for o, in c.execute("SELECT origin FROM records WHERE origin IS NOT NULL").fetchall()}
            new = [r for r in rows if r[8] not in have]
            # Order is by id, so old records must not be added after newer ones the server has already stored.
            live = {o for o, in c.execute("SELECT DISTINCT owner FROM records WHERE origin IS NULL").fetchall()}
            if clash := {r[0] for r in new} & live:
                raise CopyError(f"{len(clash)} of the keys in this file already recorded new facts in Postgres, so older ones "
                                "can no longer be put before them. Nothing was copied")
            result = {"in_file": len(rows), "already_copied": len(rows) - len(new), "copied": 0 if dry_run else len(new)}
            if dry_run:
                return {**result, "would_copy": len(new)}
            for i in range(0, len(new), BATCH):
                part = new[i:i + BATCH]
                c.execute("INSERT INTO records (owner, ns, key, value, source, step, quote, ts, origin) VALUES " +
                          ",".join(["(?,?,?,?,?,?,?,?,?)"] * len(part)), [x for r in part for x in r])
            now = {o for o, in c.execute("SELECT origin FROM records WHERE origin IS NOT NULL").fetchall()}
            if missing := sum(r[8] not in now for r in rows):
                raise CopyError(f"{missing} records did not arrive; nothing was copied")
            return {**result, "checked": len(rows)}
    except DBL.Unavailable:
        raise CopyError("cannot reach the database in DATABASE_URL") from None
