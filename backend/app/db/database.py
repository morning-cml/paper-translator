"""SQLite WAL + FTS5 database manager for PaperTranslator v2."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from app.runtime_paths import default_db_path

DB_SCHEMA_VERSION = "1"
_T = TypeVar("_T")
_WAL_INIT_MAX_RETRIES = 8
_WAL_INIT_BASE_DELAY_S = 0.02


def _is_sqlite_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _retry_on_sqlite_lock(
    fn: Callable[[], _T],
    *,
    max_retries: int = _WAL_INIT_MAX_RETRIES,
    base_delay: float = _WAL_INIT_BASE_DELAY_S,
) -> _T:
    """Retry transient SQLite lock/busy errors during cold-start WAL/schema init."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_sqlite_lock_error(exc) or attempt >= max_retries:
                raise
            delay = base_delay * (2 ** min(attempt, 5)) + random.uniform(0.0, base_delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_config (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS endpoint_capabilities (
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    supports_thinking INTEGER,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (endpoint, model)
);

CREATE TABLE IF NOT EXISTS translation_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key TEXT NOT NULL UNIQUE,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    domain TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    glossary_hash TEXT NOT NULL,
    source_text TEXT NOT NULL,
    source_plain TEXT NOT NULL,
    source_fts TEXT NOT NULL,
    target_text TEXT NOT NULL,
    target_plain TEXT NOT NULL,
    target_fts TEXT NOT NULL,
    quality_score REAL NOT NULL DEFAULT 1.0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tm_lang_domain
    ON translation_memory (source_lang, target_lang, domain);
CREATE INDEX IF NOT EXISTS idx_tm_endpoint_model
    ON translation_memory (endpoint, model);

CREATE VIRTUAL TABLE IF NOT EXISTS translation_memory_fts USING fts5(
    source_fts,
    target_fts,
    content='translation_memory',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS tm_fts_ai AFTER INSERT ON translation_memory BEGIN
    INSERT INTO translation_memory_fts(rowid, source_fts, target_fts)
    VALUES (new.id, new.source_fts, new.target_fts);
END;

CREATE TRIGGER IF NOT EXISTS tm_fts_ad AFTER DELETE ON translation_memory BEGIN
    INSERT INTO translation_memory_fts(translation_memory_fts, rowid, source_fts, target_fts)
    VALUES ('delete', old.id, old.source_fts, old.target_fts);
END;

CREATE TRIGGER IF NOT EXISTS tm_fts_au AFTER UPDATE ON translation_memory BEGIN
    INSERT INTO translation_memory_fts(translation_memory_fts, rowid, source_fts, target_fts)
    VALUES ('delete', old.id, old.source_fts, old.target_fts);
    INSERT INTO translation_memory_fts(rowid, source_fts, target_fts)
    VALUES (new.id, new.source_fts, new.target_fts);
END;

CREATE TABLE IF NOT EXISTS glossary_entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_term TEXT NOT NULL,
    source_norm TEXT NOT NULL,
    target_term TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'general',
    scope TEXT NOT NULL DEFAULT 'global',
    doc_id TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT 'manual',
    user_locked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (source_norm, source_lang, target_lang, domain, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_glossary_pair_domain
    ON glossary_entries (source_lang, target_lang, domain);
CREATE INDEX IF NOT EXISTS idx_glossary_doc_pair
    ON glossary_entries (doc_id, source_lang, target_lang);

CREATE TABLE IF NOT EXISTS user_overrides (
    doc_id TEXT NOT NULL,
    block_id TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    translated_tagged_text TEXT NOT NULL,
    translated_spans_json TEXT,
    user_locked INTEGER NOT NULL DEFAULT 1,
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, block_id, target_lang)
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_path TEXT NOT NULL DEFAULT '',
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    current_stage TEXT NOT NULL DEFAULT 'init',
    total_blocks INTEGER NOT NULL DEFAULT 0,
    completed_blocks INTEGER NOT NULL DEFAULT 0,
    failed_blocks INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created
    ON jobs (status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_doc_id
    ON jobs (doc_id);

CREATE TABLE IF NOT EXISTS job_checkpoints (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    step_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, step_name)
);

CREATE TABLE IF NOT EXISTS token_ledger (
    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL DEFAULT '',
    doc_id TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    endpoint TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_job
    ON token_ledger (job_id);
CREATE INDEX IF NOT EXISTS idx_ledger_doc
    ON token_ledger (doc_id);
CREATE INDEX IF NOT EXISTS idx_ledger_stage_model
    ON token_ledger (stage, model);
"""


class WorkbenchDB:
    """Thread-safe SQLite WAL + FTS5 database handle with atomic transactions."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved_arg: str | Path = default_db_path() if db_path is None else db_path
        self.is_memory = str(resolved_arg) == ":memory:"
        self.path = Path(resolved_arg) if not self.is_memory else Path(":memory:")
        if not self.is_memory:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._tx_depth = 0
        self._closed = False

        self._conn = sqlite3.connect(
            ":memory:" if self.is_memory else str(self.path),
            timeout=30.0,
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA temp_store = MEMORY")
            if not self.is_memory:
                _retry_on_sqlite_lock(lambda: self._conn.execute("PRAGMA journal_mode = WAL"))
                _retry_on_sqlite_lock(lambda: self._conn.execute("PRAGMA synchronous = NORMAL"))

    def _init_schema(self) -> None:
        def _apply_schema() -> None:
            self._conn.executescript(_SCHEMA_SQL)
            with self.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                    ("schema_version", DB_SCHEMA_VERSION),
                )

        with self._lock:
            _retry_on_sqlite_lock(_apply_schema)

    @property
    def journal_mode(self) -> str:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    @property
    def fts5_enabled(self) -> bool:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='translation_memory_fts'"
            ).fetchone()
            return row is not None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("WorkbenchDB connection is already closed.")

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """Acquire connection for read-only queries under the internal lock."""
        with self._lock:
            self._ensure_open()
            yield self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements atomically; supports safe nested savepoints."""
        with self._lock:
            self._ensure_open()
            is_outer = self._tx_depth == 0
            savepoint_name = f"sp_{self._tx_depth}"
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE")
            else:
                self._conn.execute(f"SAVEPOINT {savepoint_name}")
            self._tx_depth += 1
            try:
                yield self._conn
            except BaseException:
                self._tx_depth -= 1
                if is_outer:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                else:
                    self._conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint_name}")
                    self._conn.execute(f"RELEASE SAVEPOINT {savepoint_name}")
                raise
            else:
                try:
                    if is_outer:
                        self._conn.execute("COMMIT")
                    else:
                        self._conn.execute(f"RELEASE SAVEPOINT {savepoint_name}")
                except BaseException:
                    if is_outer and self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
                finally:
                    self._tx_depth -= 1

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> WorkbenchDB:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ---- AppConfig DB Layer ----

    def load_config_dict(self) -> dict[str, Any]:
        with self.read() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_config").fetchall()
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[str(row["key"])] = json.loads(row["value_json"])
            except ValueError:
                continue
        return result

    def save_config_dict(self, values: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            for key, val in values.items():
                conn.execute(
                    """
                    INSERT INTO app_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(val, ensure_ascii=False), now),
                )

    # ---- Endpoint Capability Cache (#19) ----

    def get_endpoint_capability(self, endpoint: str, model: str) -> bool | None:
        """Return cached `supports_thinking` capability (True/False) or None if unknown."""
        norm_ep = endpoint.strip().rstrip("/").lower()
        norm_model = model.strip()
        with self.read() as conn:
            row = conn.execute(
                """
                SELECT supports_thinking
                FROM endpoint_capabilities
                WHERE endpoint = ? AND model = ?
                """,
                (norm_ep, norm_model),
            ).fetchone()
        if row is None or row["supports_thinking"] is None:
            return None
        return bool(row["supports_thinking"])

    def set_endpoint_capability(
        self,
        endpoint: str,
        model: str,
        *,
        supports_thinking: bool,
    ) -> None:
        norm_ep = endpoint.strip().rstrip("/").lower()
        norm_model = model.strip()
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO endpoint_capabilities (endpoint, model, supports_thinking, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(endpoint, model) DO UPDATE SET
                    supports_thinking = excluded.supports_thinking,
                    updated_at = excluded.updated_at
                """,
                (norm_ep, norm_model, 1 if supports_thinking else 0, now),
            )
