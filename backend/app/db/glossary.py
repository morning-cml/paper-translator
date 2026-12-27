"""Direction-aware, multi-domain Glossary store with read-only legacy CSV import (#18)."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

from app.languages import normalize_lang_code

from .database import WorkbenchDB, utc_now_iso
from .models import GlossaryEntry, GlossaryImportReport

_WORD_BOUNDARY_CHAR_RE = re.compile(r"[A-Za-z0-9\u00c0-\u024f\u0400-\u04ff]")


def _term_pattern(term: str) -> str:
    """Build boundary-aware regex fragment for Latin, Cyrillic, and CJK terms."""
    escaped = re.escape(term)
    prefix = (
        r"(?<![A-Za-z0-9\u00c0-\u024f\u0400-\u04ff])"
        if _WORD_BOUNDARY_CHAR_RE.match(term[0])
        else ""
    )
    suffix = (
        r"(?![A-Za-z0-9\u00c0-\u024f\u0400-\u04ff])"
        if _WORD_BOUNDARY_CHAR_RE.match(term[-1])
        else ""
    )
    return f"{prefix}{escaped}{suffix}"


class GlossaryMatcher:
    """In-memory longest-first boundary-aware matcher for a fixed (source_lang, target_lang)."""

    def __init__(
        self,
        entries: Sequence[GlossaryEntry],
        *,
        source_lang: str,
        target_lang: str,
    ) -> None:
        self.source_lang = normalize_lang_code(source_lang, allow_auto=True)
        self.target_lang = normalize_lang_code(target_lang, allow_auto=False)
        self._by_norm: dict[str, GlossaryEntry] = {}

        for entry in entries:
            # Defense-in-depth #18: strictly enforce target_lang and (when explicit) source_lang
            if normalize_lang_code(entry.target_lang, allow_auto=False) != self.target_lang:
                continue
            if (
                self.source_lang != "auto"
                and normalize_lang_code(entry.source_lang, allow_auto=False) != self.source_lang
            ):
                continue
            self._by_norm[entry.source_norm] = entry

        self._sorted_terms = sorted(
            (e.source_term for e in self._by_norm.values() if e.source_term),
            key=lambda s: (-len(s), s.casefold()),
        )
        if self._sorted_terms:
            pattern = "|".join(_term_pattern(term) for term in self._sorted_terms)
            self._regex: re.Pattern[str] | None = re.compile(f"({pattern})", re.IGNORECASE)
        else:
            self._regex = None

    def __len__(self) -> int:
        return len(self._by_norm)

    @property
    def entries(self) -> list[GlossaryEntry]:
        return list(self._by_norm.values())

    def relevant_entries(self, text: str) -> list[GlossaryEntry]:
        """Return deduplicated matched GlossaryEntry objects in first-occurrence order."""
        if not self._regex or not text:
            return []
        seen: set[str] = set()
        found: list[GlossaryEntry] = []
        for match in self._regex.finditer(text):
            norm = match.group(0).strip().casefold()
            entry = self._by_norm.get(norm)
            if entry is not None and norm not in seen:
                seen.add(norm)
                found.append(entry)
        return found

    def relevant_terms(self, text: str) -> list[tuple[str, str]]:
        """Return deduplicated [(source_term, target_term)] pairs matched in `text`."""
        return [(e.source_term, e.target_term) for e in self.relevant_entries(text)]

    def prompt_block(self, texts: Sequence[str], *, limit: int = 40) -> str:
        """Render a compact glossary instruction block for a batch of source texts."""
        collected: dict[str, GlossaryEntry] = {}
        for text in texts:
            for entry in self.relevant_entries(text):
                collected.setdefault(entry.source_norm, entry)
                if len(collected) >= limit:
                    break
            if len(collected) >= limit:
                break
        if not collected:
            return ""
        lines: list[str] = []
        for entry in collected.values():
            note_suffix = f" ({entry.note})" if entry.note else ""
            lines.append(f"- {entry.source_term} -> {entry.target_term}{note_suffix}")
        return "\n".join(lines)


class GlossaryStore:
    """SQLite-backed direction-aware, domain-scoped glossary with user-lock protection."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> GlossaryEntry:
        return GlossaryEntry(
            entry_id=int(row["entry_id"]),
            source_term=row["source_term"],
            source_norm=row["source_norm"],
            target_term=row["target_term"],
            source_lang=row["source_lang"],
            target_lang=row["target_lang"],
            domain=row["domain"],
            scope=row["scope"],
            doc_id=row["doc_id"],
            note=row["note"],
            source_kind=row["source_kind"],
            user_locked=bool(row["user_locked"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_entry(
        self,
        *,
        source_term: str,
        target_term: str,
        source_lang: str,
        target_lang: str,
        domain: str = "general",
        scope: str = "global",
        doc_id: str = "",
        note: str = "",
        source_kind: str = "manual",
        user_locked: bool = False,
        respect_user_lock: bool = True,
    ) -> tuple[GlossaryEntry, str]:
        """Insert or update a glossary entry; returns `(entry, action)` where action is
        `'inserted' | 'updated' | 'skipped_locked'`.
        """
        src_clean = source_term.strip()
        tgt_clean = target_term.strip()
        if not src_clean or not tgt_clean:
            raise ValueError("Both source_term and target_term must be non-empty.")

        src_lang = normalize_lang_code(source_lang, allow_auto=False)
        tgt_lang = normalize_lang_code(target_lang, allow_auto=False)
        norm_domain = (domain or "general").strip().lower()
        norm_scope = scope.strip().lower()
        norm_doc = doc_id.strip()
        src_norm = src_clean.casefold()
        now = utc_now_iso()

        with self.db.transaction() as conn:
            existing = conn.execute(
                """
                SELECT * FROM glossary_entries
                WHERE source_norm = ? AND source_lang = ? AND target_lang = ?
                  AND domain = ? AND doc_id = ?
                """,
                (src_norm, src_lang, tgt_lang, norm_domain, norm_doc),
            ).fetchone()

            if existing is not None:
                if respect_user_lock and bool(existing["user_locked"]) and not user_locked:
                    return self._row_to_entry(existing), "skipped_locked"
                conn.execute(
                    """
                    UPDATE glossary_entries
                    SET source_term = ?, target_term = ?, scope = ?, note = ?,
                        source_kind = ?, user_locked = ?, updated_at = ?
                    WHERE entry_id = ?
                    """,
                    (
                        src_clean,
                        tgt_clean,
                        norm_scope,
                        note.strip(),
                        source_kind,
                        1 if user_locked else 0,
                        now,
                        existing["entry_id"],
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM glossary_entries WHERE entry_id = ?",
                    (existing["entry_id"],),
                ).fetchone()
                return self._row_to_entry(row), "updated"

            cur = conn.execute(
                """
                INSERT INTO glossary_entries (
                    source_term, source_norm, target_term, source_lang, target_lang,
                    domain, scope, doc_id, note, source_kind, user_locked,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    src_clean,
                    src_norm,
                    tgt_clean,
                    src_lang,
                    tgt_lang,
                    norm_domain,
                    norm_scope,
                    norm_doc,
                    note.strip(),
                    source_kind,
                    1 if user_locked else 0,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM glossary_entries WHERE entry_id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return self._row_to_entry(row), "inserted"

    def delete_entry(self, entry_id: int) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM glossary_entries WHERE entry_id = ?",
                (entry_id,),
            )
            return cur.rowcount > 0

    def list_entries(
        self,
        *,
        source_lang: str,
        target_lang: str,
        domains: Sequence[str] | None = None,
        doc_id: str | None = None,
        include_global: bool = True,
    ) -> list[GlossaryEntry]:
        """List glossary entries strictly filtered by `(source_lang, target_lang)` (#18)."""
        src_lang = normalize_lang_code(source_lang, allow_auto=True)
        tgt_lang = normalize_lang_code(target_lang, allow_auto=False)

        clauses = ["target_lang = ?"]
        params: list[object] = [tgt_lang]

        if src_lang != "auto":
            clauses.append("source_lang = ?")
            params.append(src_lang)

        if domains is not None:
            norm_domains = [d.strip().lower() for d in domains if d and d.strip()]
            if not norm_domains:
                return []
            placeholders = ",".join("?" for _ in norm_domains)
            if doc_id is not None and include_global and doc_id.strip():
                clauses.append(
                    f"((doc_id = '' AND domain IN ({placeholders})) OR doc_id = ?)"
                )
                params.extend(norm_domains)
                params.append(doc_id.strip())
            else:
                clauses.append(f"domain IN ({placeholders})")
                params.extend(norm_domains)
                if doc_id is not None:
                    clauses.append("doc_id = ?")
                    params.append(doc_id.strip())
                elif include_global:
                    clauses.append("doc_id = ''")
        elif doc_id is not None:
            norm_doc = doc_id.strip()
            if include_global and norm_doc:
                clauses.append("(doc_id = '' OR doc_id = ?)")
                params.append(norm_doc)
            else:
                clauses.append("doc_id = ?")
                params.append(norm_doc)
        elif include_global:
            clauses.append("doc_id = ''")

        sql = f"""
            SELECT * FROM glossary_entries
            WHERE {' AND '.join(clauses)}
            ORDER BY entry_id ASC
        """
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def build_matcher(
        self,
        *,
        source_lang: str,
        target_lang: str,
        domain: str | None = None,
        doc_id: str | None = None,
    ) -> GlossaryMatcher:
        """Build a resolved `GlossaryMatcher` strictly for `(source_lang, target_lang)` (#18).

        Resolution precedence (highest wins):
        1. Document-scoped `user_locked=True`
        2. Global/domain `user_locked=True`
        3. Document-scoped manual/reviewed
        4. Domain-specific static/manual (`domain == requested`)
        5. General static/manual (`domain == 'general'`)
        6. Document auto-extracted
        """
        domains: list[str] | None = None
        if domain and domain.strip():
            norm_dom = domain.strip().lower()
            domains = list(dict.fromkeys([norm_dom, "general"]))

        entries = self.list_entries(
            source_lang=source_lang,
            target_lang=target_lang,
            domains=domains,
            doc_id=doc_id,
            include_global=True,
        )

        norm_domain = (domain or "general").strip().lower()

        def _priority(e: GlossaryEntry) -> tuple[int, int, int, int]:
            is_doc = 1 if (doc_id and e.doc_id == doc_id.strip()) else 0
            is_locked = 1 if e.user_locked else 0
            is_manual = 1 if e.source_kind != "auto_extracted" else 0
            is_exact_domain = 1 if e.domain == norm_domain else 0
            # Higher tuple wins
            if is_doc and is_locked:
                tier = 6
            elif is_locked:
                tier = 5
            elif is_doc and is_manual:
                tier = 4
            elif not is_doc and is_exact_domain:
                tier = 3
            elif not is_doc:
                tier = 2
            else:
                tier = 1  # document auto_extracted
            return (tier, is_exact_domain, is_manual, e.entry_id or 0)

        resolved: dict[str, GlossaryEntry] = {}
        for entry in sorted(entries, key=_priority):
            resolved[entry.source_norm] = entry

        return GlossaryMatcher(
            list(resolved.values()),
            source_lang=source_lang,
            target_lang=target_lang,
        )

    def import_csv_readonly(
        self,
        csv_path: str | Path,
        *,
        source_lang: str = "en",
        target_lang: str = "zh",
        domain: str = "computer_science",
        source_column: str | None = None,
        target_column: str | None = None,
        note_column: str = "note",
    ) -> GlossaryImportReport:
        """Read-only CSV importer (supports legacy v1 `cs_terms.csv` and deduplicates terms).

        Never modifies or writes to `csv_path`. Respects existing `user_locked` rows.
        """
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Glossary CSV not found: {path}")

        src_lang = normalize_lang_code(source_lang, allow_auto=False)
        tgt_lang = normalize_lang_code(target_lang, allow_auto=False)
        norm_domain = (domain or "general").strip().lower()

        report = GlossaryImportReport(
            csv_path=str(path),
            source_lang=src_lang,
            target_lang=tgt_lang,
            domain=norm_domain,
        )

        deduped: dict[str, tuple[str, str, str]] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = [f.strip() for f in (reader.fieldnames or []) if f]
            src_col = source_column or (
                src_lang if src_lang in fieldnames else ("source" if "source" in fieldnames else "")
            )
            tgt_col = target_column or (
                tgt_lang if tgt_lang in fieldnames else ("target" if "target" in fieldnames else "")
            )
            if not src_col or not tgt_col:
                raise ValueError(
                    f"CSV {path} missing expected columns for ({src_lang}, {tgt_lang}); "
                    f"found headers: {fieldnames!r}."
                )

            for row in reader:
                report.total_rows += 1
                src_val = (row.get(src_col) or "").strip()
                tgt_val = (row.get(tgt_col) or "").strip()
                note_val = (row.get(note_column) or "").strip()
                if not src_val or not tgt_val:
                    report.skipped_invalid += 1
                    continue
                norm = src_val.casefold()
                if norm in deduped:
                    report.skipped_duplicates += 1
                    # Keep first entry, but fill note if first had none
                    prev_src, prev_tgt, prev_note = deduped[norm]
                    if not prev_note and note_val:
                        deduped[norm] = (prev_src, prev_tgt, note_val)
                    continue
                deduped[norm] = (src_val, tgt_val, note_val)

        report.unique_terms = len(deduped)
        with self.db.transaction():
            for src_val, tgt_val, note_val in deduped.values():
                _, action = self.upsert_entry(
                    source_term=src_val,
                    target_term=tgt_val,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    domain=norm_domain,
                    scope="domain",
                    doc_id="",
                    note=note_val,
                    source_kind="csv_import",
                    user_locked=False,
                    respect_user_lock=True,
                )
                if action == "inserted":
                    report.inserted += 1
                elif action == "updated":
                    report.updated += 1
                elif action == "skipped_locked":
                    report.skipped_locked += 1

        return report

    def bulk_upsert_document_terms(
        self,
        *,
        doc_id: str,
        source_lang: str,
        target_lang: str,
        domain: str,
        terms: Iterable[tuple[str, str, str]],
        source_kind: str = "auto_extracted",
        user_locked: bool = False,
    ) -> list[GlossaryEntry]:
        """Batch upsert document-scoped glossary terms inside a single atomic transaction."""
        saved: list[GlossaryEntry] = []
        with self.db.transaction():
            for src, tgt, note in terms:
                if not src.strip() or not tgt.strip():
                    continue
                entry, _ = self.upsert_entry(
                    source_term=src,
                    target_term=tgt,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    domain=domain,
                    scope="document",
                    doc_id=doc_id,
                    note=note,
                    source_kind=source_kind,
                    user_locked=user_locked,
                    respect_user_lock=True,
                )
                saved.append(entry)
        return saved
