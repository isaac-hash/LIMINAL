"""Where LIMINAL keeps its data: Postgres when DATABASE_URL is set, otherwise SQLite files (local use).

Code elsewhere writes one SQL dialect with `?` placeholders and uses a Store:

    with STORE.read() as c:  rows = c.execute("SELECT ... WHERE id = ?", (i,)).fetchall()
    with STORE.write() as c: ...      # one transaction: all of it is saved, or none of it

SQLite allows one writer at a time, so a write() is alone there. Postgres runs writers side by side: add `c.for_update`
to a SELECT whose row is about to change, or take `c.lock(name)` when the rows to protect do not exist yet.

  DATABASE_URL       postgres://... or postgresql://... (sslmode and other options in the URL are honoured). It holds a
                     password: it is never logged and never put in an error message.
  LIMINAL_DB_POOL    most Postgres connections this process opens (default 5; managed plans allow few)
"""
from __future__ import annotations

import atexit, contextlib, logging, os, re, sqlite3, threading
from pathlib import Path
from typing import Callable, Iterator

RECONNECT_SECONDS = 30       # how long one attempt to replace a lost connection keeps trying
WAIT_SECONDS = 10            # how long a request waits for a connection before it gets a 503


class Unavailable(Exception):
    """The database cannot be reached, or dropped the connection. Safe to show: it carries no connection details."""

    def __init__(self):
        super().__init__("the database is not reachable right now; retry in a few seconds")


def url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()


def kind() -> str:
    return "postgres" if url() else "sqlite"


def _clean(x):
    """Postgres text cannot hold NUL, and neither database can hold half a surrogate pair."""
    return x.replace("\0", "\ufffd").encode("utf-8", "replace").decode() if isinstance(x, str) else x


class Conn:
    def __init__(self, raw, pg: bool):
        self.raw, self.pg = raw, pg
        self.for_update = " FOR UPDATE" if pg else ""
        self.row_id = "id" if pg else "rowid"          # `usage` had no id column in SQLite

    def execute(self, sql: str, params=()):
        return self.raw.execute(sql.replace("?", "%s") if self.pg else sql, tuple(map(_clean, params)))

    def lock(self, name: str) -> None:
        """Until this transaction ends, no other transaction holds the same name."""
        if self.pg:
            self.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (name,))

    def create(self, sql: str) -> None:
        """CREATE TABLE / INDEX, written with SQLite's types."""
        if self.pg:
            sql = sql.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY")
            sql = re.sub(r"\bREAL\b", "DOUBLE PRECISION", sql)          # Postgres REAL has only 4 bytes
        self.execute(sql)

    def add_columns(self, table: str, columns: dict[str, str]) -> None:
        if self.pg:
            for name, typ in columns.items():
                self.create(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {typ}")
            return
        have = {row[1] for row in self.execute(f"PRAGMA table_info({table})")}
        for name, typ in columns.items():
            if name not in have:
                self.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")


# --- Postgres ---------------------------------------------------------------------------------------------------------
_pools: dict = {}
_pools_lock = threading.Lock()


def _pool(u: str):
    with _pools_lock:
        if u not in _pools:
            import psycopg
            from psycopg.conninfo import conninfo_to_dict
            from psycopg_pool import ConnectionPool
            try:
                if not re.match(r"postgres(ql)?://", u):
                    raise ValueError
                options = conninfo_to_dict(u)
            except (ValueError, psycopg.Error):
                raise RuntimeError("DATABASE_URL is not a valid postgres:// or postgresql:// URL") from None
            logging.getLogger("psycopg.pool").setLevel(logging.ERROR)   # its warnings name the database host and user
            size = max(1, int(os.environ.get("LIMINAL_DB_POOL", "5")))
            kwargs = {"autocommit": True, "prepare_threshold": None}    # no prepared statements: poolers may forbid them
            if "connect_timeout" not in options:
                kwargs["connect_timeout"] = 10
            _pools[u] = ConnectionPool(u, min_size=1, max_size=size, timeout=WAIT_SECONDS, name="liminal", kwargs=kwargs,
                                       reconnect_timeout=RECONNECT_SECONDS, check=ConnectionPool.check_connection, open=True)
        return _pools[u]


def close() -> None:
    """Give back every Postgres connection (server shutdown)."""
    with _pools_lock:
        for p in _pools.values():
            p.close()
        _pools.clear()


atexit.register(close)       # the admin commands end without a server shutdown


# --- stores -----------------------------------------------------------------------------------------------------------
class Store:
    """A set of tables: in Postgres they share one database, in SQLite each store has its own file."""

    def __init__(self, path: Callable[[], str | Path], setup: Callable[[Conn], None]):
        self._path, self._setup = path, setup
        self._ready: set[str] = set()                              # databases whose tables this process has checked
        self._idle: dict[str, list[sqlite3.Connection]] = {}
        self._lock = threading.Lock()

    def read(self) -> contextlib.AbstractContextManager[Conn]:
        return self._postgres(False) if url() else self._sqlite(False)

    def write(self) -> contextlib.AbstractContextManager[Conn]:
        return self._postgres(True) if url() else self._sqlite(True)

    @contextlib.contextmanager
    def _postgres(self, write: bool) -> Iterator[Conn]:
        import psycopg
        from psycopg_pool import PoolTimeout
        u = url()
        try:
            with _pool(u).connection() as raw:
                c = Conn(raw, True)
                if u not in self._ready:
                    with raw.transaction():
                        c.lock("liminal-schema")                   # several processes may start at once
                        self._setup(c)
                    self._ready.add(u)
                with raw.transaction() if write else contextlib.nullcontext():
                    yield c
        except (psycopg.OperationalError, PoolTimeout):
            raise Unavailable from None                            # the original error can name the host and user

    @contextlib.contextmanager
    def _sqlite(self, write: bool) -> Iterator[Conn]:
        path = Path(self._path()); p = str(path)
        with self._lock:
            if p in self._ready and not path.exists():             # the file was removed: start again
                self._ready.discard(p); self._idle.pop(p, None)
            idle = self._idle.setdefault(p, [])
            raw = idle.pop() if idle else None
        if raw is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = sqlite3.connect(p, timeout=10, isolation_level=None, check_same_thread=False)
        c = Conn(raw, False)
        try:
            if p not in self._ready:
                raw.execute("PRAGMA journal_mode=WAL")
                with _transaction(raw):
                    self._setup(c)
                self._ready.add(p)
            with _transaction(raw) if write else contextlib.nullcontext():
                yield c
        except sqlite3.Error:
            raw.close(); raise
        except BaseException:
            self._put_back(p, raw); raise
        self._put_back(p, raw)

    def _put_back(self, p: str, raw: sqlite3.Connection) -> None:
        with self._lock:
            idle = self._idle.setdefault(p, [])
            if len(idle) < 4:
                idle.append(raw); return
        raw.close()


@contextlib.contextmanager
def _transaction(raw: sqlite3.Connection):
    raw.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        if raw.in_transaction:
            raw.execute("ROLLBACK")
        raise
    raw.execute("COMMIT")
