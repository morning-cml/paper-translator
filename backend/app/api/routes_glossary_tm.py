"""REST routes for direction-aware Glossary CRUD/CSV import-export and SQLite FTS5 TM search."""

from __future__ import annotations

import asyncio
import csv
import io
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.api.schemas import (
    GlossaryLegacyImportRequest,
    GlossaryUpdateRequest,
    GlossaryUpsertRequest,
)
from app.api.security import require_auth, require_read_auth
from app.config import BUILTIN_CS_GLOSSARY_CSV, DEFAULT_LEGACY_GLOSSARY_CSV
from app.db.database import utc_now_iso
from app.languages import normalize_lang_code
from app.runtime_paths import builtin_cs_glossary_csv
from app.services.workbench import WorkbenchService

router = APIRouter(prefix="/api", tags=["glossary-tm"])


def get_workbench(request: Request) -> WorkbenchService:
    return request.app.state.workbench


# ------------------------------------------------------------------
# Glossary CRUD + CSV Import/Export
# ------------------------------------------------------------------


@router.get("/glossary")
async def list_glossary(
    source_lang: str = Query(default="auto"),
    target_lang: str = Query(default="zh"),
    domain: str | None = Query(default=None),
    doc_id: str | None = Query(default=None),
    include_global: bool = Query(default=True),
    q: str | None = Query(default=None),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    domains = [domain] if (domain and domain.strip() and domain.strip().lower() != "all") else None
    try:
        entries = await asyncio.to_thread(
            wb.glossary_store.list_entries,
            source_lang=source_lang,
            target_lang=target_lang,
            domains=domains,
            doc_id=doc_id,
            include_global=include_global,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    query_folded = (q or "").strip().casefold()
    if query_folded:
        entries = [
            e
            for e in entries
            if query_folded in e.source_term.casefold()
            or query_folded in e.target_term.casefold()
            or query_folded in e.note.casefold()
        ]

    return {
        "entries": [e.model_dump(mode="json") for e in entries],
        "total": len(entries),
    }


@router.post("/glossary", status_code=status.HTTP_201_CREATED)
async def upsert_glossary_term(
    body: GlossaryUpsertRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        entry, action = await asyncio.to_thread(
            wb.glossary_store.upsert_entry,
            source_term=body.source_term,
            target_term=body.target_term,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            domain=body.domain,
            scope="document" if body.doc_id.strip() else body.scope,
            doc_id=body.doc_id,
            note=body.note,
            source_kind="manual",
            user_locked=body.user_locked,
            respect_user_lock=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"entry": entry.model_dump(mode="json"), "action": action}


@router.put("/glossary/{entry_id}")
async def update_glossary_term(
    entry_id: int,
    body: GlossaryUpdateRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    def _update() -> dict[str, Any] | None:
        with wb.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM glossary_entries WHERE entry_id = ?", (entry_id,)
            ).fetchone()
        if row is None:
            return None
        cur = wb.glossary_store._row_to_entry(row)
        new_src = body.source_term.strip() if body.source_term is not None else cur.source_term
        new_tgt = body.target_term.strip() if body.target_term is not None else cur.target_term
        new_dom = body.domain.strip().lower() if body.domain is not None else cur.domain
        new_scope = body.scope.strip().lower() if body.scope is not None else cur.scope
        new_note = body.note.strip() if body.note is not None else cur.note
        new_locked = body.user_locked if body.user_locked is not None else cur.user_locked
        new_doc_id = "" if new_scope == "global" else cur.doc_id
        if not new_src or not new_tgt:
            raise ValueError("source_term and target_term must not be blank.")

        now = utc_now_iso()
        # Update cleanly inside transaction (preserving updated_at & scope/doc_id invariant)
        with wb.db.transaction() as conn:
            conn.execute(
                """
                UPDATE glossary_entries
                SET source_term = ?, source_norm = ?, target_term = ?,
                    domain = ?, scope = ?, doc_id = ?, note = ?, user_locked = ?,
                    source_kind = 'manual', updated_at = ?
                WHERE entry_id = ?
                """,
                (
                    new_src,
                    new_src.casefold(),
                    new_tgt,
                    new_dom,
                    new_scope,
                    new_doc_id,
                    new_note,
                    1 if new_locked else 0,
                    now,
                    entry_id,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM glossary_entries WHERE entry_id = ?", (entry_id,)
            ).fetchone()
        return wb.glossary_store._row_to_entry(updated).model_dump(mode="json")

    try:
        updated_entry = await asyncio.to_thread(_update)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A glossary entry with the same term, language pair, and domain already exists.",
        ) from exc
    if updated_entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Glossary entry not found."
        )
    return {"entry": updated_entry}


@router.delete("/glossary/{entry_id}")
async def delete_glossary_term(
    entry_id: int,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    deleted = await asyncio.to_thread(wb.glossary_store.delete_entry, entry_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Glossary entry not found."
        )
    return {"deleted": True, "entry_id": entry_id}


@router.post("/glossary/import-csv")
async def import_glossary_csv(
    file: UploadFile = File(...),
    source_lang: str = Form(default="en"),
    target_lang: str = Form(default="zh"),
    domain: str = Form(default="general"),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV file is empty.")

    def _run_import() -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".csv", delete=False, dir=str(wb.workspace.data_dir)
        ) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        try:
            report = wb.glossary_store.import_csv_readonly(
                tmp_path,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
            )
            return report.model_dump(mode="json")
        finally:
            tmp_path.unlink(missing_ok=True)

    try:
        report_dict = await asyncio.to_thread(_run_import)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"report": report_dict}


@router.post("/glossary/import-legacy")
async def import_legacy_cs_glossary(
    body: GlossaryLegacyImportRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    """Import starter CS glossary (legacy v1 `cs_terms.csv` if present, else bundled seed CSV)."""
    cfg = wb.load_effective_config()
    builtin_csv = builtin_cs_glossary_csv()
    if not builtin_csv.is_file():
        builtin_csv = BUILTIN_CS_GLOSSARY_CSV
    if body.use_builtin:
        candidate_csv: str | Path = builtin_csv
    elif not cfg.legacy_glossary_csv.strip():
        candidate_csv = builtin_csv
    else:
        configured = Path(cfg.legacy_glossary_csv)
        if (
            not configured.is_file()
            and (
                configured == DEFAULT_LEGACY_GLOSSARY_CSV
                or configured.name == "seed_cs_terms.csv"
            )
            and builtin_csv.is_file()
        ):
            candidate_csv = builtin_csv
        else:
            candidate_csv = configured
    try:
        safe_csv = wb.path_whitelist.require_readable(
            candidate_csv, allowed_extensions=frozenset({".csv"})
        )
        report = await asyncio.to_thread(
            wb.glossary_store.import_csv_readonly,
            safe_csv,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            domain=body.domain,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"report": report.model_dump(mode="json")}


@router.get("/glossary/export-csv")
async def export_glossary_csv(
    source_lang: str = Query(default="en"),
    target_lang: str = Query(default="zh"),
    domain: str | None = Query(default=None),
    doc_id: str | None = Query(default=None),
    include_global: bool = Query(default=True),
    _token: str = Depends(require_read_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> Response:
    domains = [domain] if (domain and domain.strip() and domain.strip().lower() != "all") else None
    entries = await asyncio.to_thread(
        wb.glossary_store.list_entries,
        source_lang=source_lang,
        target_lang=target_lang,
        domains=domains,
        doc_id=doc_id,
        include_global=include_global,
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "source",
            "target",
            "source_lang",
            "target_lang",
            "domain",
            "scope",
            "doc_id",
            "user_locked",
            "note",
        ]
    )
    for e in entries:
        writer.writerow(
            [
                e.source_term,
                e.target_term,
                e.source_lang,
                e.target_lang,
                e.domain,
                e.scope,
                e.doc_id,
                "1" if e.user_locked else "0",
                e.note,
            ]
        )
    csv_bytes = buf.getvalue().encode("utf-8-sig")
    safe_src = normalize_lang_code(source_lang, allow_auto=True)
    safe_tgt = normalize_lang_code(target_lang, allow_auto=False)
    filename = f"glossary_{safe_src}_{safe_tgt}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


# ------------------------------------------------------------------
# Translation Memory (SQLite FTS5 Fuzzy & Exact Search)
# ------------------------------------------------------------------


@router.get("/tm/stats")
async def get_tm_stats(
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    total = await asyncio.to_thread(wb.tm_store.count)
    return {
        "total_entries": total,
        "fts5_enabled": wb.db.fts5_enabled,
        "invalidated_count": wb.tm_store.invalidated_count,
    }


@router.get("/tm/search")
async def search_tm(
    q: str = Query(default=""),
    target_lang: str = Query(default="zh"),
    source_lang: str = Query(default="auto"),
    domain: str | None = Query(default=None),
    min_similarity: float = Query(default=0.25, ge=0.0, le=1.0),
    limit: int = Query(default=20, ge=1, le=100),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    cleaned = q.strip()
    if not cleaned:
        # Return most recently used TM entries when query is blank
        def _recent() -> list[dict[str, Any]]:
            with wb.db.read() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM translation_memory
                    WHERE target_lang = ?
                    ORDER BY last_used_at DESC
                    LIMIT ?
                    """,
                    (target_lang.strip().lower(), limit),
                ).fetchall()
            return [
                {
                    "similarity": 1.0,
                    "entry": wb.tm_store._row_to_entry(r).model_dump(mode="json"),
                }
                for r in rows
            ]

        items = await asyncio.to_thread(_recent)
        return {"matches": items, "total": len(items)}

    try:
        matches = await asyncio.to_thread(
            wb.tm_store.search_fuzzy,
            cleaned,
            target_lang=target_lang,
            source_lang=source_lang,
            domain=domain if (domain and domain.strip().lower() != "all") else None,
            min_similarity=min_similarity,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "matches": [
            {
                "similarity": m.similarity,
                "bm25_rank": m.bm25_rank,
                "entry": m.entry.model_dump(mode="json"),
            }
            for m in matches
        ],
        "total": len(matches),
    }


@router.delete("/tm/{cache_key}")
async def delete_tm_entry(
    cache_key: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    deleted = await asyncio.to_thread(wb.tm_store.delete, cache_key)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="TM entry not found.")
    return {"deleted": True, "cache_key": cache_key}
