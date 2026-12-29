"""REST routes for health, authentication status, layered config (#23), and token/cost ledger."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.api.schemas import ConfigUpdateRequest
from app.api.security import SecurityConfig, get_security_config, mask_api_key, require_auth
from app.config import PROVIDER_DEFAULTS, save_config_db
from app.languages import SUPPORTED_LANGUAGES
from app.services.workbench import WorkbenchService

router = APIRouter(prefix="/api", tags=["system"])


def get_workbench(request: Request) -> WorkbenchService:
    return request.app.state.workbench


def _serialize_redacted_config(wb: WorkbenchService) -> dict[str, Any]:
    cfg = wb.load_effective_config()
    raw = cfg.redacted_dict()
    has_key = bool(cfg.api_key and cfg.api_key.strip())
    raw["api_key"] = ""
    raw["api_key_set"] = has_key
    raw["api_key_masked"] = mask_api_key(cfg.api_key) if has_key else ""
    return raw


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    frontend_dist = getattr(request.app.state, "frontend_dist_dir", None)
    frontend_ready = bool(frontend_dist and (frontend_dist / "index.html").is_file())
    return {
        "status": "ok",
        "version": "0.1.0",
        "frontend_ready": frontend_ready,
    }


@router.get("/auth/status")
async def auth_status(
    _token: str = Depends(require_auth),
    security: SecurityConfig = Depends(get_security_config),
) -> dict[str, Any]:
    return {
        "authenticated": True,
        "port": security.port,
    }


@router.get("/config")
async def get_config(
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    cfg_dict = await asyncio.to_thread(_serialize_redacted_config, wb)
    return {
        "config": cfg_dict,
        "providers": {
            **PROVIDER_DEFAULTS,
            "mock": {
                "base_url": "https://mock.local/v1",
                "model": "mock-academic-v2",
                "api_key_env": "",
                "base_url_env": "",
                "model_env": "",
            },
        },
        "languages": [
            {
                "code": spec.code,
                "english_name": spec.english_name,
                "native_name": spec.display_name,
            }
            for spec in SUPPORTED_LANGUAGES
        ],
    }


@router.put("/config")
async def update_config(
    body: ConfigUpdateRequest,
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    """Update layered config in SQLite DB while strictly preserving rule #23.

    Empty string `api_key=""` or placeholder `"***REDACTED***"` NEVER clobbers
    environment variables or previously saved keys.
    """
    updates = body.model_dump(exclude_none=True, exclude={"clear_api_key"})

    # Handle secret field carefully (#23)
    raw_api_key = updates.pop("api_key", None)
    if body.clear_api_key:
        # Remove persisted api_key from DB so env fallback still works cleanly
        def _clear_db_key() -> None:
            with wb.db.transaction() as conn:
                conn.execute("DELETE FROM app_config WHERE key = 'api_key'")

        await asyncio.to_thread(_clear_db_key)
    elif isinstance(raw_api_key, str):
        cleaned = raw_api_key.strip()
        if cleaned and cleaned != "***REDACTED***":
            updates["api_key"] = cleaned

    # Never let empty strings overwrite protected fields (#23)
    clean_updates: dict[str, Any] = {}
    for k, v in updates.items():
        if isinstance(v, str) and not v.strip() and k in {
            "provider",
            "api_key",
            "base_url",
            "model",
            "source_lang",
            "target_lang",
            "domain",
            "style",
        }:
            continue
        clean_updates[k] = v

    # When switching providers without specifying base_url/model, pick the new provider's defaults
    if "provider" in clean_updates:
        new_prov = str(clean_updates["provider"]).strip().lower()
        spec = PROVIDER_DEFAULTS.get(new_prov)
        if spec is not None:
            if "base_url" not in clean_updates:
                clean_updates["base_url"] = spec["base_url"]
            if "model" not in clean_updates:
                clean_updates["model"] = spec["model"]

    def _apply() -> dict[str, Any]:
        # Prevent leaking an old provider's persisted DB API key across a provider switch (#23)
        if "provider" in clean_updates and "api_key" not in clean_updates:
            prev_db = wb.db.load_config_dict()
            prev_prov = str(prev_db.get("provider") or "").strip().lower()
            next_prov = str(clean_updates["provider"]).strip().lower()
            if prev_prov and next_prov and prev_prov != next_prov and "api_key" in prev_db:
                with wb.db.transaction() as conn:
                    conn.execute("DELETE FROM app_config WHERE key = 'api_key'")

        # Persist only updated keys directly into `app_config` (plus validate full resolved config)
        resolved = wb.load_effective_config(clean_updates)
        if clean_updates:
            wb.db.save_config_dict(clean_updates)
        else:
            save_config_db(resolved, wb.db, include_api_key=False)
        return _serialize_redacted_config(wb)

    try:
        cfg_dict = await asyncio.to_thread(_apply)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"config": cfg_dict}


@router.get("/ledger/summary")
async def get_ledger_summary(
    job_id: str | None = Query(default=None),
    doc_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    _token: str = Depends(require_auth),
    wb: WorkbenchService = Depends(get_workbench),
) -> dict[str, Any]:
    summary = await asyncio.to_thread(wb.ledger_store.summarize, job_id=job_id, doc_id=doc_id)
    # Fetch the `limit` MOST RECENT entries, then restore chronological order
    newest_entries = await asyncio.to_thread(
        wb.ledger_store.list_entries,
        job_id=job_id,
        doc_id=doc_id,
        limit=limit,
        newest_first=True,
    )
    recent_chronological = list(reversed(newest_entries))
    return {
        "summary": summary.model_dump(mode="json"),
        "recent_entries": [e.model_dump(mode="json") for e in recent_chronological],
    }
