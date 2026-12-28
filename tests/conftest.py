"""Tests use SQLite files, or Postgres when LIMINAL_TEST_DATABASE_URL is set. They EMPTY that database, so its name must
contain "test". DATABASE_URL itself is always ignored: a test run must never touch a real database.

    docker run -d --rm --name liminal-pg-test -e POSTGRES_PASSWORD=test -e POSTGRES_DB=liminal_test -p 127.0.0.1:55433:5432 postgres:16-alpine
    LIMINAL_TEST_DATABASE_URL=postgresql://postgres:test@127.0.0.1:55433/liminal_test python -m pytest -q
"""
import os

import pytest

os.environ.pop("DATABASE_URL", None)
PG = os.environ.get("LIMINAL_TEST_DATABASE_URL", "")
if PG:
    from psycopg.conninfo import conninfo_to_dict
    if "test" not in conninfo_to_dict(PG).get("dbname", ""):
        raise RuntimeError('LIMINAL_TEST_DATABASE_URL must name a database with "test" in its name: the tests empty it')
    os.environ["DATABASE_URL"] = PG


@pytest.fixture(autouse=True)
def _empty_postgres():
    if PG:
        from liminal_api import billing as B, copy_memory as M
        with B.DB.read(), M.STORE.read():
            pass
        with B.DB.write() as c:
            names = [n for n, in c.execute("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()").fetchall()]
            c.execute(f"TRUNCATE {', '.join(names)} RESTART IDENTITY CASCADE")
    yield
