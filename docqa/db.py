"""Postgres access: one shared connection pool and a schema bootstrap."""

from pathlib import Path

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from docqa.config import settings

pool = ConnectionPool(
    settings.database_url,
    min_size=1,
    max_size=10,
    kwargs={"autocommit": True, "row_factory": dict_row},
    open=False,
)


def init_schema() -> None:
    """Create application tables if missing (safe to run on every start)."""
    pool.open()
    sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with pool.connection() as conn:
        conn.execute(sql)


def fetch_all(query: str, params: tuple | dict = ()) -> list[dict]:
    with pool.connection() as conn:
        return conn.execute(query, params).fetchall()


def fetch_one(query: str, params: tuple | dict = ()) -> dict | None:
    with pool.connection() as conn:
        return conn.execute(query, params).fetchone()


def execute(query: str, params: tuple | dict = ()) -> None:
    with pool.connection() as conn:
        conn.execute(query, params)
