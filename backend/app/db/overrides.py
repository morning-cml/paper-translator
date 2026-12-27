"""Persistent user-locked manual translation overrides per (doc_id, block_id, target_lang)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from app.ir.models import InlineSpan
from app.languages import normalize_lang_code

from .database import WorkbenchDB, utc_now_iso
from .models import UserOverride


class UserOverrideStore:
    """Stores manual user edits that must survive re-translation and partial re-rendering."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    @staticmethod
    def _row_to_override(row: sqlite3.Row) -> UserOverride:
        spans_raw = row["translated_spans_json"]
        spans: list[InlineSpan] | None = None
        if spans_raw:
            parsed = json.loads(spans_raw)
            spans = [InlineSpan.model_validate(item) for item in parsed]
        return UserOverride(
            doc_id=row["doc_id"],
            block_id=row["block_id"],
            target_lang=row["target_lang"],
            translated_tagged_text=row["translated_tagged_text"],
            translated_spans=spans,
            user_locked=bool(row["user_locked"]),
            note=row["note"],
            updated_at=row["updated_at"],
        )

    def set_override(
        self,
        *,
        doc_id: str,
        block_id: str,
        target_lang: str,
        translated_tagged_text: str,
        translated_spans: Sequence[InlineSpan] | None = None,
        user_locked: bool = True,
        note: str = "",
    ) -> UserOverride:
        norm_doc = doc_id.strip()
        norm_block = block_id.strip()
        if not norm_doc or not norm_block:
            raise ValueError("doc_id and block_id must be non-empty.")
        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        spans_json = (
            json.dumps([sp.model_dump(mode="json") for sp in translated_spans], ensure_ascii=False)
            if translated_spans is not None
            else None
        )
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO user_overrides (
                    doc_id, block_id, target_lang,
                    translated_tagged_text, translated_spans_json,
                    user_locked, note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, block_id, target_lang) DO UPDATE SET
                    translated_tagged_text = excluded.translated_tagged_text,
                    translated_spans_json = excluded.translated_spans_json,
                    user_locked = excluded.user_locked,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_doc,
                    norm_block,
                    norm_tgt,
                    translated_tagged_text,
                    spans_json,
                    1 if user_locked else 0,
                    note.strip(),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM user_overrides
                WHERE doc_id = ? AND block_id = ? AND target_lang = ?
                """,
                (norm_doc, norm_block, norm_tgt),
            ).fetchone()
        return self._row_to_override(row)

    def get_override(
        self,
        doc_id: str,
        block_id: str,
        target_lang: str,
    ) -> UserOverride | None:
        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        with self.db.read() as conn:
            row = conn.execute(
                """
                SELECT * FROM user_overrides
                WHERE doc_id = ? AND block_id = ? AND target_lang = ?
                """,
                (doc_id.strip(), block_id.strip(), norm_tgt),
            ).fetchone()
        return self._row_to_override(row) if row is not None else None

    def list_overrides(
        self,
        doc_id: str,
        *,
        target_lang: str | None = None,
        locked_only: bool = False,
    ) -> list[UserOverride]:
        clauses = ["doc_id = ?"]
        params: list[object] = [doc_id.strip()]
        if target_lang is not None:
            clauses.append("target_lang = ?")
            params.append(normalize_lang_code(target_lang, allow_auto=False))
        if locked_only:
            clauses.append("user_locked = 1")
        sql = f"SELECT * FROM user_overrides WHERE {' AND '.join(clauses)} ORDER BY block_id"
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_override(r) for r in rows]

    def unlock_override(self, doc_id: str, block_id: str, target_lang: str) -> bool:
        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE user_overrides
                SET user_locked = 0, updated_at = ?
                WHERE doc_id = ? AND block_id = ? AND target_lang = ?
                """,
                (utc_now_iso(), doc_id.strip(), block_id.strip(), norm_tgt),
            )
            return cur.rowcount > 0

    def delete_override(self, doc_id: str, block_id: str, target_lang: str) -> bool:
        norm_tgt = normalize_lang_code(target_lang, allow_auto=False)
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                DELETE FROM user_overrides
                WHERE doc_id = ? AND block_id = ? AND target_lang = ?
                """,
                (doc_id.strip(), block_id.strip(), norm_tgt),
            )
            return cur.rowcount > 0
