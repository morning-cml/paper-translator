"""REST routes for health, authentication status, layered config (#23), and token/cost ledger."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.api.schemas import ConfigUpdateRequest
from app.api.security import SecurityConfig, get_security_config, mask_api_key, require_auth
from app.config import (
    DEEPSEEK_LOCKED_MODEL,
    PROVIDER_DEFAULTS,
    resolve_deepseek_flash_pricing,
    save_config_db,
)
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
    has_vlm_key = bool(cfg.vlm_api_key and cfg.vlm_api_key.strip())
    raw["vlm_api_key"] = ""
    raw["vlm_api_key_set"] = has_vlm_key
    raw["vlm_api_key_masked"] = mask_api_key(cfg.vlm_api_key) if has_vlm_key else ""
    raw.update(cfg.resolve_effective_pricing())
    return raw


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    frontend_dist = getattr(request.app.state, "frontend_dist_dir", None)
    frontend_ready = bool(frontend_dist and (frontend_dist / "index.html").is_file())
    return {
        "status": "ok",
        "version": getattr(request.app, "version", "2.0.0"),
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
        "deepseek_pricing": resolve_deepseek_flash_pricing().model_dump(mode="json"),
        "providers": {
            **PROVIDER_DEFAULTS,
            "mock": {
                "base_url": "https://mock.local/v1",
                "model": "mock-academic-v2",
                "models": ["mock-academic-v2"],
                "locked_model": False,
                "allow_custom_model": True,
                "currency": "USD",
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
    updates = body.model_dump(exclude_none=True, exclude={"clear_api_key", "clear_vlm_api_key"})

    # Handle secret fields carefully (#23)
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

    raw_vlm_key = updates.pop("vlm_api_key", None)
    if body.clear_vlm_api_key:
        def _clear_db_vlm_key() -> None:
            with wb.db.transaction() as conn:
                conn.execute("DELETE FROM app_config WHERE key = 'vlm_api_key'")

        await asyncio.to_thread(_clear_db_vlm_key)
    elif isinstance(raw_vlm_key, str):
        cleaned_vlm = raw_vlm_key.strip()
        if cleaned_vlm and cleaned_vlm != "***REDACTED***":
            updates["vlm_api_key"] = cleaned_vlm

    # Allow explicitly clearing optional VLM overrides (`vlm_provider=""`, `vlm_base_url=""`,
    # `vlm_model=""`) to fall back to the main provider while NEVER letting empty strings
    # overwrite protected main credentials/env keys (#23).
    clear_optional_vlm_keys: list[str] = []
    clean_updates: dict[str, Any] = {}
    for k, v in updates.items():
        if isinstance(v, str) and not v.strip():
            if k in {"vlm_provider", "vlm_base_url", "vlm_model"}:
                clear_optional_vlm_keys.append(k)
                continue
            if k in {
                "provider",
                "api_key",
                "vlm_api_key",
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

    # Determine whether pricing is being explicitly reset to auto or manually overridden
    reset_pricing_to_auto = body.price_manual_override is False
    if reset_pricing_to_auto:
        clean_updates["price_manual_override"] = False
        for pk in (
            "price_per_million_input",
            "price_per_million_output",
            "price_per_million_cached_input",
        ):
            clean_updates.pop(pk, None)
    elif body.price_manual_override is True or (
        "price_per_million_input" in clean_updates
        or "price_per_million_output" in clean_updates
        or "price_per_million_cached_input" in clean_updates
    ):
        clean_updates["price_manual_override"] = True

    def _apply() -> dict[str, Any]:
        prev_cfg = wb.load_effective_config()
        prev_db = wb.db.load_config_dict()
        prev_main_prov = prev_cfg.provider.strip().lower()
        prev_main_url = prev_cfg.base_url.strip().rstrip("/").lower()
        prev_vlm_conn = prev_cfg.resolve_vlm_connection()
        prev_vlm_eff_prov = str(prev_vlm_conn["provider"]).strip().lower()
        prev_vlm_eff_url = str(prev_vlm_conn["base_url"]).strip().rstrip("/").lower()

        next_main_prov = str(clean_updates.get("provider") or prev_main_prov).strip().lower()
        if next_main_prov == "deepseek":
            clean_updates["model"] = DEEPSEEK_LOCKED_MODEL
        next_main_url = (
            str(clean_updates["base_url"]).strip().rstrip("/").lower()
            if "base_url" in clean_updates
            else prev_main_url
        )

        if "vlm_provider" in clear_optional_vlm_keys:
            next_vlm_eff_prov = next_main_prov
        elif "vlm_provider" in clean_updates:
            next_vlm_eff_prov = str(clean_updates["vlm_provider"]).strip().lower()
        else:
            next_vlm_eff_prov = (prev_cfg.vlm_provider or next_main_prov).strip().lower()

        keys_to_delete: set[str] = set(clear_optional_vlm_keys)

        if reset_pricing_to_auto:
            keys_to_delete.update(
                {
                    "price_per_million_input",
                    "price_per_million_output",
                    "price_per_million_cached_input",
                }
            )
            if next_main_prov == "deepseek":
                clean_updates["price_currency"] = "CNY"

        # Prevent old provider pricing from bleeding across provider switches
        if next_main_prov != prev_main_prov:
            for pk in (
                "price_per_million_input",
                "price_per_million_output",
                "price_per_million_cached_input",
                "price_currency",
                "price_manual_override",
            ):
                if pk not in clean_updates:
                    keys_to_delete.add(pk)

        # Prevent leaking an old provider's or old host's persisted DB API key (#23)
        if (
            "api_key" not in clean_updates
            and "api_key" in prev_db
            and (
                (next_main_prov != prev_main_prov)
                or ("base_url" in clean_updates and next_main_url != prev_main_url)
            )
        ):
            keys_to_delete.add("api_key")

        # Prevent leaking VLM API keys or stale VLM base_url/model across provider or host switches
        vlm_provider_changed = next_vlm_eff_prov != prev_vlm_eff_prov
        if vlm_provider_changed:
            if "vlm_api_key" not in clean_updates and "vlm_api_key" in prev_db:
                keys_to_delete.add("vlm_api_key")
            if "vlm_base_url" not in clean_updates:
                keys_to_delete.add("vlm_base_url")
            if "vlm_model" not in clean_updates:
                keys_to_delete.add("vlm_model")

        # Also clear persisted VLM API key if VLM endpoint URL changes to a different host/endpoint
        if "vlm_api_key" not in clean_updates and "vlm_api_key" in prev_db:
            if "vlm_base_url" in clean_updates:
                next_vlm_url = str(clean_updates["vlm_base_url"]).strip().rstrip("/").lower()
            elif "vlm_base_url" in keys_to_delete:
                if next_vlm_eff_prov == next_main_prov:
                    next_vlm_url = next_main_url
                else:
                    next_spec = PROVIDER_DEFAULTS.get(
                        next_vlm_eff_prov, PROVIDER_DEFAULTS["custom"]
                    )
                    next_vlm_url = next_spec["base_url"].strip().rstrip("/").lower()
            else:
                next_vlm_url = prev_vlm_eff_url
            if next_vlm_url != prev_vlm_eff_url:
                keys_to_delete.add("vlm_api_key")

        if keys_to_delete:
            with wb.db.transaction() as conn:
                for ck in sorted(keys_to_delete):
                    conn.execute("DELETE FROM app_config WHERE key = ?", (ck,))

        # Persist only updated keys directly into `app_config` (plus validate full resolved config)
        resolved = wb.load_effective_config(clean_updates)
        if clean_updates:
            wb.db.save_config_dict(clean_updates)
        elif not keys_to_delete:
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
