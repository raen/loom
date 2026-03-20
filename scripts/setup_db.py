"""Idempotent database setup — creates schema and optional seed data."""

from __future__ import annotations

import asyncio
import hashlib
import sys
import uuid
from pathlib import Path

# Ensure the package is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import aiosqlite

from loom.repositories.sqlite import SCHEMA_SQL

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "agent.db"


async def setup_database(db_path: Path = DEFAULT_DB_PATH, *, seed: bool = True) -> None:
    """Create schema and optionally seed with demo data."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Setting up database at: {db_path}")

    db = await aiosqlite.connect(str(db_path))
    try:
        # Pragmas
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute("PRAGMA synchronous=NORMAL")
        await db.execute("PRAGMA foreign_keys=ON")

        # Create tables (idempotent — uses IF NOT EXISTS)
        await db.executescript(SCHEMA_SQL)
        await db.commit()
        print("Schema created successfully.")

        if seed:
            await _seed(db)

    finally:
        await db.close()


async def _seed(db: aiosqlite.Connection) -> None:
    """Insert demo session if the database is empty."""
    cursor = await db.execute("SELECT COUNT(*) FROM sessions")
    row = await cursor.fetchone()
    if row and row[0] > 0:
        print("Database already contains data — skipping seed.")
        return

    import time

    session_id = str(uuid.uuid4())
    now = time.time()

    await db.execute(
        "INSERT INTO sessions (id, title, status, created_at) VALUES (?, ?, ?, ?)",
        (session_id, "Demo Session", "active", now),
    )
    await db.commit()
    print(f"Seeded demo session: {session_id}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Set up the agent database")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Database file path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument("--no-seed", action="store_true", help="Skip seed data")
    args = parser.parse_args()

    asyncio.run(setup_database(args.db, seed=not args.no_seed))
    print("Done.")


if __name__ == "__main__":
    main()
