"""REST & SSE routes for jobs, ingestion, block refinement, partial writeback, and artifacts."""

from __future__ import annotations

import asyncio
import contextlib
import mimetypes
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
from fastapi.responses import FileResponse, StreamingResponse

from app.api.schemas import (
    ArxivSubmitRequest,
    BlockEditRequest,
    BlockRetranslateRequest,
    BuildArtifactRequest,
    ExportArtifactRequest,
    LocalPathSubmitRequest,
    RetryFailedRequest,
    RevealArtifactRequest,
    serialize_job_bundle,
)
from app.api.security import (
    redact_secrets,
    require_auth,
    require_read_auth,
    reveal_whitelisted_file,
)
from app.db.models import JobStatus
from app.services.workbench import JobSubmissionOptions, WorkbenchService
from app.services.workspace import JobBilingualLayout
from app.tracks.latex.synctex import SyncTexIndex

router = APIRouter(prefix="/api", tags=["jobs"])


def get_workbench(request: Request) -> WorkbenchService:
    return request.app.state.workbench


# ------------------------------------------------------------------
# Live SSE Streams
# ------------------------------------------------------------------


@router.get("/events")
async def stream_global_events(
    replay: bool = Query(default=False),
    _token: str = Depends(require_read_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> StreamingResponse:
    return StreamingResponse(
        wb.event_bus.subscribe(job_id=None, replay_recent=replay),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}/events")
async def stream_job_events(
    job_id: str,
    replay: bool = Query(default=True),
    _token: str = Depends(require_read_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> StreamingResponse:
    job = await asyncio.to_thread(wb.job_store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return StreamingResponse(
        wb.event_bus.subscribe(job_id=job_id, replay_recent=replay),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# Queue Listing & Multi-Track Submission
# ------------------------------------------------------------------


@router.get("/jobs")
async def list_jobs(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    st_enum: JobStatus | None = None
    if status_filter:
        try:
            st_enum = JobStatus(status_filter)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid job status filter: {status_filter!r}",
            ) from exc

    jobs = await asyncio.to_thread(wb.job_store.list_jobs, status=st_enum, limit=limit)
    items: list[dict[str, Any]] = []
    for job in reversed(jobs):  # newest first in UI
        manifest = await asyncio.to_thread(wb.workspace.load_manifest, job.job_id)
        usage = await asyncio.to_thread(wb.ledger_store.summarize, job_id=job.job_id)
        items.append(serialize_job_bundle(job, manifest, usage))
    return {"jobs": items, "total": len(items)}


@router.post("/jobs/upload", status_code=status.HTTP_201_CREATED)
async def submit_upload_job(
    file: UploadFile = File(...),
    source_lang: str = Form(default="auto"),
    target_lang: str = Form(default="zh"),
    domain: str = Form(default="auto"),
    pause_for_glossary_review: bool = Form(default=False),
    enable_critic: bool = Form(default=False),
    bilingual_layout: JobBilingualLayout = Form(default="side_by_side"),
    output_mode: str = Form(default="dual_pdf"),
    enable_yolo: bool = Form(default=True),
    enable_ocr: bool = Form(default=True),
    enable_vlm: bool | None = Form(default=None),
    main_tex: str | None = Form(default=None),
    title: str | None = Form(default=None),
    provider: str | None = Form(default=None),
    model: str | None = Form(default=None),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) > 200 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file exceeds 200 MB limit.",
        )
    opts = JobSubmissionOptions(
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        pause_for_glossary_review=pause_for_glossary_review,
        enable_critic=enable_critic,
        bilingual_layout=bilingual_layout,
        output_mode=output_mode,
        enable_yolo=enable_yolo,
        enable_ocr=enable_ocr,
        enable_vlm=enable_vlm,
        main_tex=main_tex or None,
        title=title or None,
        provider=provider or None,
        model=model or None,
    )
    try:
        job, manifest = await wb.submit_upload(
            filename=file.filename or "document.pdf",
            payload=raw_bytes,
            options=opts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/arxiv", status_code=status.HTTP_201_CREATED)
async def submit_arxiv_job(
    body: ArxivSubmitRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    opts = JobSubmissionOptions(
        source_lang=body.source_lang,
        target_lang=body.target_lang,
        domain=body.domain,
        pause_for_glossary_review=body.pause_for_glossary_review,
        enable_critic=body.enable_critic,
        bilingual_layout=body.bilingual_layout,
        output_mode=body.output_mode,
        main_tex=body.main_tex,
        title=body.title,
        provider=body.provider,
        model=body.model,
    )
    try:
        job, manifest = await wb.submit_arxiv(arxiv_ref=body.arxiv_ref, options=opts)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/local", status_code=status.HTTP_201_CREATED)
async def submit_local_path_job(
    body: LocalPathSubmitRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    opts = JobSubmissionOptions(
        source_lang=body.source_lang,
        target_lang=body.target_lang,
        domain=body.domain,
        pause_for_glossary_review=body.pause_for_glossary_review,
        enable_critic=body.enable_critic,
        bilingual_layout=body.bilingual_layout,
        output_mode=body.output_mode,
        enable_yolo=body.enable_yolo,
        enable_ocr=body.enable_ocr,
        enable_vlm=body.enable_vlm,
        main_tex=body.main_tex,
        title=body.title,
        provider=body.provider,
        model=body.model,
    )
    try:
        job, manifest = await wb.submit_local_path(local_path=body.local_path, options=opts)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"job": serialize_job_bundle(job, manifest)}


# ------------------------------------------------------------------
# Single Job Details & Controls
# ------------------------------------------------------------------


@router.get("/jobs/{job_id}")
async def get_job_detail(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    job = await asyncio.to_thread(wb.job_store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    usage = await asyncio.to_thread(wb.ledger_store.summarize, job_id=job_id)
    bundle = serialize_job_bundle(job, manifest, usage)
    # Include stage checkpoints summary (without full stage3 block map)
    checkpoints = await asyncio.to_thread(wb.job_store.list_checkpoints, job_id)
    bundle["checkpoints"] = [cp.step_name for cp in checkpoints]
    return {"job": bundle}


@router.delete("/jobs/{job_id}")
async def delete_job(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    deleted = await wb.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return {"deleted": True, "job_id": job_id}


@router.post("/jobs/{job_id}/pause")
async def pause_job(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        job = await wb.pause_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/{job_id}/resume")
async def resume_job(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        job = await wb.resume_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        job = await wb.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/{job_id}/glossary/approve")
async def approve_glossary(
    job_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        job = await wb.approve_glossary_and_resume(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    return {"job": serialize_job_bundle(job, manifest)}


@router.post("/jobs/{job_id}/retry-failed")
async def retry_failed_blocks(
    job_id: str,
    body: RetryFailedRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        return await wb.retry_failed_blocks(
            job_id,
            model=body.model,
            instruction=body.instruction,
            rerender=body.rerender,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Block Inspection, Manual Edit & Lock, Retranslate, SyncTeX
# ------------------------------------------------------------------


@router.get("/jobs/{job_id}/blocks")
async def inspect_job_blocks(
    job_id: str,
    page_index: int | None = Query(default=None, ge=0),
    failed_only: bool = Query(default=False),
    translatable_only: bool = Query(default=False),
    q: str | None = Query(default=None),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            wb.inspect_blocks,
            job_id,
            page_index=page_index,
            failed_only=failed_only,
            translatable_only=translatable_only,
            search=q,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.patch("/jobs/{job_id}/blocks/{block_id}")
async def edit_job_block(
    job_id: str,
    block_id: str,
    body: BlockEditRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        return await wb.edit_block(
            job_id,
            block_id,
            translated_text=body.translated_text,
            is_tagged=body.is_tagged,
            user_locked=body.user_locked,
            note=body.note,
            rerender=body.rerender,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/blocks/{block_id}/retranslate")
async def retranslate_job_block(
    job_id: str,
    block_id: str,
    body: BlockRetranslateRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        return await wb.retranslate_block(
            job_id,
            block_id,
            model=body.model,
            provider=body.provider,
            instruction=body.instruction,
            temperature=body.temperature,
            lock_after=body.lock_after,
            rerender=body.rerender,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        eff_keys: list[str] = []
        with contextlib.suppress(Exception):
            eff_cfg = wb.load_effective_config()
            eff_keys = [eff_cfg.api_key, eff_cfg.vlm_api_key]
        safe_msg = redact_secrets(f"Retranslation failed: {type(exc).__name__}: {exc}", eff_keys)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=safe_msg,
        ) from exc


@router.delete("/jobs/{job_id}/blocks/{block_id}/override")
async def unlock_job_block(
    job_id: str,
    block_id: str,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        return await wb.unlock_block_override(job_id, block_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/synctex")
async def query_synctex(
    job_id: str,
    page_index: int | None = Query(default=None, ge=0),
    x: float | None = Query(default=None),
    y: float | None = Query(default=None),
    mode: str = Query(default="translated"),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    manifest = await asyncio.to_thread(wb.workspace.load_manifest, job_id)
    if manifest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    st_path = (
        manifest.bilingual_synctex_json_path
        if mode == "bilingual"
        else manifest.synctex_json_path
    )
    if not st_path or not Path(st_path).is_file():
        return {"available": False, "block_locations": {}, "inverse_hit": None}
    idx = await asyncio.to_thread(SyncTexIndex.load_json, st_path)
    inverse_hit = None
    if page_index is not None and x is not None and y is not None:
        hit = idx.inverse_search(page_index, x, y)
        if hit is not None:
            inverse_hit = hit.model_dump(mode="json")
    return {
        "available": True,
        "num_pages": idx.num_pages,
        "block_locations": {
            bid: [loc.model_dump(mode="json") for loc in locs]
            for bid, locs in idx.block_locations.items()
        },
        "inverse_hit": inverse_hit,
    }


# ------------------------------------------------------------------
# Whitelisted File Serving, Export & Safe Reveal (#29)
# ------------------------------------------------------------------


@router.get("/jobs/{job_id}/files/{artifact_kind}")
async def serve_job_artifact(
    job_id: str,
    artifact_kind: str,
    download: bool = Query(default=False),
    _token: str = Depends(require_read_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> FileResponse:
    try:
        safe_path = await wb.ensure_artifact_fresh(job_id, artifact_kind)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    media_type, _ = mimetypes.guess_type(str(safe_path))
    if safe_path.suffix.lower() == ".pdf":
        media_type = "application/pdf"
    elif safe_path.suffix.lower() in {".html", ".htm"}:
        media_type = "text/html; charset=utf-8"
    elif safe_path.suffix.lower() == ".json":
        media_type = "application/json; charset=utf-8"

    headers = {"Cache-Control": "no-store"}
    if download:
        return FileResponse(
            path=str(safe_path),
            media_type=media_type or "application/octet-stream",
            filename=safe_path.name,
            headers=headers,
        )
    return FileResponse(
        path=str(safe_path),
        media_type=media_type or "application/octet-stream",
        headers=headers,
    )


@router.post("/jobs/{job_id}/artifacts/build")
async def build_job_artifact(
    job_id: str,
    body: BuildArtifactRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    """Build or regenerate bilingual_pdf / bilingual_reflow_pdf / bilingual_html on demand."""
    try:
        job, manifest, built_path = await wb.build_artifact_on_demand(
            job_id,
            body.artifact_kind,
            bilingual_layout=body.bilingual_layout,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    usage = await asyncio.to_thread(wb.ledger_store.summarize, job_id=job_id)
    return {
        "built": True,
        "artifact_kind": body.artifact_kind,
        "filename": built_path.name,
        "job": serialize_job_bundle(job, manifest, usage),
    }


@router.post("/jobs/{job_id}/export")
async def export_job_artifact(
    job_id: str,
    body: ExportArtifactRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    try:
        exported = await wb.export_artifact_fresh(
            job_id,
            body.artifact_kind,
            custom_filename=body.filename,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    return {
        "exported": True,
        "artifact_kind": body.artifact_kind,
        "filename": exported.name,
        "path": str(exported),
        "size_bytes": exported.stat().st_size,
    }


@router.post("/jobs/{job_id}/reveal")
async def reveal_job_artifact(
    job_id: str,
    body: RevealArtifactRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    """Reveal a strictly whitelisted artifact in system file manager (never runs executables)."""
    try:
        if body.path:
            safe_path = wb.path_whitelist.require_artifact(body.path)
        elif body.artifact_kind:
            safe_path = await wb.ensure_artifact_fresh(job_id, body.artifact_kind)
            safe_path = wb.path_whitelist.require_artifact(safe_path)
        else:
            raise ValueError("Either artifact_kind or whitelisted path is required.")
        revealed = await asyncio.to_thread(reveal_whitelisted_file, safe_path, wb.path_whitelist)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    return {"revealed": True, "filename": revealed.name, "path": str(revealed)}
