"""SQLite state: what has been seen and scored, and where each lead stands in your pipeline."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from sources import Candidate

STATUSES = ("new", "shortlisted", "contacted", "talking", "partner", "rejected")

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
  key TEXT PRIMARY KEY, name TEXT, website TEXT, source TEXT, candidate_json TEXT,
  score REAL, fit_json TEXT, first_seen TEXT, last_scored TEXT, status TEXT DEFAULT 'new', notes TEXT
);
CREATE TABLE IF NOT EXISTS pages (key TEXT, url TEXT, text TEXT, fetched TEXT, PRIMARY KEY (key, url));
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def upsert_candidate(self, c: Candidate) -> bool:
        """Insert if unseen (returns True); otherwise fill in missing fields only."""
        row = self.db.execute("SELECT * FROM companies WHERE key=?", (c.key,)).fetchone()
        if row is None:
            self.db.execute(
                "INSERT INTO companies(key,name,website,source,candidate_json,first_seen) VALUES(?,?,?,?,?,?)",
                (c.key, c.name, c.website, c.source, json.dumps(asdict(c)), now()))
            self.db.commit()
            return True
        if c.website and not row["website"]:
            self.db.execute("UPDATE companies SET website=? WHERE key=?", (c.website, c.key))
            self.db.commit()
        return False

    def candidate(self, key: str) -> Candidate:
        row = self.db.execute("SELECT candidate_json, website FROM companies WHERE key=?", (key,)).fetchone()
        c = Candidate(**json.loads(row["candidate_json"]))
        c.website = row["website"] or c.website
        return c

    def set_website(self, key: str, website: str) -> None:
        self.db.execute("UPDATE companies SET website=? WHERE key=?", (website, key))
        self.db.commit()

    def needs_scoring(self, rescore_days: float) -> list[str]:
        rows = self.db.execute("SELECT key, last_scored FROM companies WHERE status != 'rejected'").fetchall()
        due = []
        for r in rows:
            if r["last_scored"] is None:
                due.append(r["key"])
            else:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(r["last_scored"])
                if age.total_seconds() > rescore_days * 86400:
                    due.append(r["key"])
        return due

    def save_pages(self, key: str, texts: list[tuple[str, str]]) -> None:
        """Cache page text so weights can be re-tuned without re-crawling (`scout.py rescore`)."""
        self.db.execute("DELETE FROM pages WHERE key=?", (key,))
        self.db.executemany("INSERT OR REPLACE INTO pages(key,url,text,fetched) VALUES(?,?,?,?)",
                            [(key, u, t, now()) for u, t in texts])
        self.db.commit()

    def texts(self, key: str) -> list[tuple[str, str]] | None:
        rows = self.db.execute("SELECT url, text FROM pages WHERE key=? ORDER BY rowid", (key,)).fetchall()
        return [(r["url"], r["text"]) for r in rows] or None

    def keys(self) -> list[str]:
        return [r["key"] for r in self.db.execute("SELECT key FROM companies WHERE status != 'rejected'")]

    def rename(self, key: str, name: str) -> None:
        self.db.execute("UPDATE companies SET name=? WHERE key=?", (name, key))
        self.db.commit()

    def save_fit(self, key: str, score: float, fit: dict, touch: bool = True) -> None:
        if touch:
            self.db.execute("UPDATE companies SET score=?, fit_json=?, last_scored=? WHERE key=?",
                            (score, json.dumps(fit), now(), key))
        else:  # rescore from cache: keep the crawl date
            self.db.execute("UPDATE companies SET score=?, fit_json=? WHERE key=?", (score, json.dumps(fit), key))
        self.db.commit()

    def mark(self, key: str, status: str, notes: str | None = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        cur = self.db.execute("UPDATE companies SET status=?, notes=COALESCE(?, notes) WHERE key=?",
                              (status, notes, key))
        self.db.commit()
        if cur.rowcount == 0:
            raise KeyError(key)

    def ranked(self, min_score: float = 0.0) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM companies WHERE score IS NOT NULL AND score >= ? AND status != 'rejected' "
            "ORDER BY score DESC", (min_score,)).fetchall()
