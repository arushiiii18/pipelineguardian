"""
db.py — SQLite persistence layer for users, sessions, and password resets.

Smallest zero-dependency persistent store compatible with FastAPI and Render/local
deployments. File path is controlled via PIPELINEGUARDIAN_DB_PATH (defaulting to
<repo_root>/data/pipelineguardian.db).
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_DB_PATH = _REPO_ROOT / "data" / "pipelineguardian.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT,
    password_hash TEXT NOT NULL,
    email_verified INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at INTEGER NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_reset_token_hash ON password_reset_tokens(token_hash);
"""


def get_db_path() -> Path:
    configured = os.environ.get("PIPELINEGUARDIAN_DB_PATH", "").strip()
    target = Path(configured) if configured else _DEFAULT_DB_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "pipelineguardian.db"
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback


def _open_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    conn = sqlite3.connect(str(path), timeout=15, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = _open_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> Path:
    path = db_path or get_db_path()
    with db_session(path) as conn:
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
        except sqlite3.OperationalError:
            pass
        conn.executescript(_SCHEMA_SQL)
    return path


def _row_to_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "id": row["id"],
        "email": row["email"],
        "full_name": row["full_name"],
        "password_hash": row["password_hash"],
        "email_verified": bool(row["email_verified"]),
        "is_active": bool(row["is_active"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _row_to_user(row)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        return _row_to_user(row)


def create_user(
    *,
    email: str,
    password_hash: str,
    full_name: str | None = None,
    email_verified: bool = False,
) -> dict[str, Any]:
    now = int(time.time())
    user_id = str(uuid.uuid4())
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO users (
                id, email, full_name, password_hash, email_verified, is_active, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                user_id,
                email.strip().lower(),
                (full_name or "").strip() or None,
                password_hash,
                1 if email_verified else 0,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        user = _row_to_user(row)
        assert user is not None
        return user


def update_user_password(user_id: str, password_hash: str) -> None:
    now = int(time.time())
    with db_session() as conn:
        cur = conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (password_hash, now, user_id),
        )
        if cur.rowcount == 0:
            raise ValueError("User not found")


def create_session(*, user_id: str, token_hash: str, ttl_seconds: int) -> dict[str, Any]:
    now = int(time.time())
    expires_at = now + ttl_seconds
    session_id = str(uuid.uuid4())
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, user_id, token_hash, expires_at, revoked, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (session_id, user_id, token_hash, expires_at, now),
        )
    return {"id": session_id, "user_id": user_id, "expires_at": expires_at, "created_at": now}


def get_active_session_with_user(token_hash: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    now = int(time.time())
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT s.id AS s_id, s.expires_at AS s_expires_at, s.revoked AS s_revoked,
                   u.*
              FROM sessions s
              JOIN users u ON u.id = s.user_id
             WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        if row["s_revoked"] or row["s_expires_at"] <= now:
            return None
        user = _row_to_user(row)
        assert user is not None
        session = {"id": row["s_id"], "expires_at": row["s_expires_at"]}
        return session, user


def revoke_session_by_token_hash(token_hash: str) -> bool:
    with db_session() as conn:
        cur = conn.execute("UPDATE sessions SET revoked = 1 WHERE token_hash = ?", (token_hash,))
        return cur.rowcount > 0


def revoke_all_user_sessions(user_id: str) -> None:
    with db_session() as conn:
        conn.execute("UPDATE sessions SET revoked = 1 WHERE user_id = ?", (user_id,))


def create_reset_token(*, user_id: str, token_hash: str, ttl_seconds: int) -> int:
    now = int(time.time())
    expires_at = now + ttl_seconds
    reset_id = str(uuid.uuid4())
    with db_session() as conn:
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
        conn.execute(
            """
            INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, used, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (reset_id, user_id, token_hash, expires_at, now),
        )
    return expires_at


def consume_reset_token(token_hash: str) -> str | None:
    now = int(time.time())
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT id, user_id, expires_at, used
              FROM password_reset_tokens
             WHERE token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None or row["used"] or row["expires_at"] <= now:
            return None
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE id = ?", (row["id"],))
        return str(row["user_id"])
