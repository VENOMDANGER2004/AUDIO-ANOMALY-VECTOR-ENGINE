"""PostgreSQL access: an async pool for the API, a plain connection for the worker."""
from __future__ import annotations

import logging
from pathlib import Path

import asyncpg
import psycopg
from pgvector.asyncpg import register_vector as register_async
from pgvector.psycopg import register_vector as register_sync

from .config import settings

log = logging.getLogger("engine.db")
SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
_LOCK = 7_426_001        # one process at a time applies the schema


def migrate() -> None:
    """Create or update the tables. Called on start-up by both the API and the worker."""
    with psycopg.connect(settings().database_url) as con:
        con.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
        con.execute(SCHEMA)


def connect() -> psycopg.Connection:
    con = psycopg.connect(settings().database_url, autocommit=True)
    register_sync(con)
    return con


async def pool() -> asyncpg.Pool:
    async def init(con: asyncpg.Connection) -> None:
        await register_async(con)                 # vectors travel in binary, not as text

    return await asyncpg.create_pool(
        settings().database_url, min_size=2, max_size=10, init=init, command_timeout=15,
        server_settings={"jit": "off", "hnsw.ef_search": "80", "hnsw.iterative_scan": "relaxed_order"})
