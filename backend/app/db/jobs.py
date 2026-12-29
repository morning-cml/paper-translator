"""Persistent SQLite job queue and per-stage checkpoint store."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from app.languages import normalize_lang_code

from .database import WorkbenchDB, utc_now_iso
from .models import JobCheckpoint, JobRecord, JobStage, JobStatus


class JobQueueStore:
    """Manages durable translation jobs, progress counters, and step checkpoints."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        try:
            cfg = json.loads(row["config_json"]) if row["config_json"] else {}
        except ValueError:
            cfg = {}
        return JobRecord(
            job_id=row["job_id"],
            doc_id=row["doc_id"],
            source_path=row["source_path"],
            source_lang=row["source_lang"],
            target_lang=row["target_lang"],
            domain=row["domain"],
            status=JobStatus(row["status"]),
            current_stage=JobStage(row["current_stage"]),
            total_blocks=int(row["total_blocks"]),
            completed_blocks=int(row["completed_blocks"]),
            failed_blocks=int(row["failed_blocks"]),
            config_snapshot=cfg if isinstance(cfg, dict) else {},
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> JobCheckpoint:
        payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
        return JobCheckpoint(
            job_id=row["job_id"],
            step_name=row["step_name"],
            payload=payload if isinstance(payload, dict) else {},
            updated_at=row["updated_at"],
        )

    def create_job(
        self,
        *,
        doc_id: str,
        source_lang: str,
        target_lang: str,
        domain: str = "",
        source_path: str = "",
        config_snapshot: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> JobRecord:
        jid = (job_id or f"job_{uuid.uuid4().hex[:12]}").strip()
        if not jid:
            raise ValueError("job_id must not be blank.")
        now = utc_now_iso()
        safe_cfg = dict(config_snapshot or {})
        if safe_cfg.get("api_key"):
            safe_cfg["api_key"] = "***REDACTED***"

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, doc_id, source_path, source_lang, target_lang, domain,
                    status, current_stage, total_blocks, completed_blocks, failed_blocks,
                    config_json, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, '', ?, ?)
                """,
                (
                    jid,
                    doc_id.strip(),
                    source_path,
                    normalize_lang_code(source_lang, allow_auto=True),
                    normalize_lang_code(target_lang, allow_auto=False),
                    domain.strip().lower(),
                    JobStatus.QUEUED.value,
                    JobStage.INIT.value,
                    json.dumps(safe_cfg, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
        return self._row_to_job(row)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self.db.read() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        doc_id: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(doc_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM jobs {where} ORDER BY created_at ASC LIMIT ?"
        params.append(limit)
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_job(r) for r in rows]

    def claim_next_queued(self) -> JobRecord | None:
        """Atomically claim the oldest queued job and transition it to `running`."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (JobStatus.QUEUED.value,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, started_at = COALESCE(started_at, ?), updated_at = ?
                WHERE job_id = ?
                """,
                (JobStatus.RUNNING.value, now, now, row["job_id"]),
            )
            updated = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (row["job_id"],),
            ).fetchone()
        return self._row_to_job(updated)

    def update_job(
        self,
        job_id: str,
        *,
        doc_id: str | None = None,
        source_lang: str | None = None,
        status: JobStatus | None = None,
        current_stage: JobStage | None = None,
        total_blocks: int | None = None,
        completed_blocks: int | None = None,
        failed_blocks: int | None = None,
        error_message: str | None = None,
        domain: str | None = None,
    ) -> JobRecord:
        now = utc_now_iso()
        sets = ["updated_at = ?"]
        params: list[object] = [now]

        if doc_id is not None and doc_id.strip():
            sets.append("doc_id = ?")
            params.append(doc_id.strip())
        if source_lang is not None and source_lang.strip():
            sets.append("source_lang = ?")
            params.append(normalize_lang_code(source_lang, allow_auto=True))

        if status is not None:
            sets.append("status = ?")
            params.append(status.value)
            if status == JobStatus.RUNNING:
                sets.append("started_at = COALESCE(started_at, ?)")
                params.append(now)
                sets.append("finished_at = NULL")
            elif status in {
                JobStatus.QUEUED,
                JobStatus.AWAITING_GLOSSARY_REVIEW,
                JobStatus.PAUSED,
            }:
                sets.append("finished_at = NULL")
            elif status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
                sets.append("finished_at = ?")
                params.append(now)
        if current_stage is not None:
            sets.append("current_stage = ?")
            params.append(current_stage.value)
        if total_blocks is not None:
            sets.append("total_blocks = ?")
            params.append(max(0, int(total_blocks)))
        if completed_blocks is not None:
            sets.append("completed_blocks = ?")
            params.append(max(0, int(completed_blocks)))
        if failed_blocks is not None:
            sets.append("failed_blocks = ?")
            params.append(max(0, int(failed_blocks)))
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(error_message)
        if domain is not None:
            sets.append("domain = ?")
            params.append(domain.strip().lower())

        params.append(job_id)
        with self.db.transaction() as conn:
            cur = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", params)
            if cur.rowcount == 0:
                raise KeyError(f"Job not found: {job_id!r}")
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row)

    def save_checkpoint(
        self,
        job_id: str,
        step_name: str,
        payload: dict[str, Any],
    ) -> JobCheckpoint:
        now = utc_now_iso()
        serialized = json.dumps(payload, ensure_ascii=False)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO job_checkpoints (job_id, step_name, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, step_name) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (job_id, step_name, serialized, now),
            )
            row = conn.execute(
                "SELECT * FROM job_checkpoints WHERE job_id = ? AND step_name = ?",
                (job_id, step_name),
            ).fetchone()
        return self._row_to_checkpoint(row)

    def get_checkpoint(self, job_id: str, step_name: str) -> JobCheckpoint | None:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM job_checkpoints WHERE job_id = ? AND step_name = ?",
                (job_id, step_name),
            ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self, job_id: str) -> list[JobCheckpoint]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM job_checkpoints WHERE job_id = ? ORDER BY updated_at ASC",
                (job_id,),
            ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0
