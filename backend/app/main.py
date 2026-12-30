"""FastAPI application factory for PaperTranslator v2 Local Desktop Workbench.

Security & Lifecycle guarantees:
- Strictly intended for `127.0.0.1` loopback binding (enforced via `bind_local_socket`).
- Protected by `LocalSecurityMiddleware` (case-insensitive Host+port whitelist, Origin &
  Sec-Fetch-Site validation, text/plain no-cors blocking, startup random token auth).
- Serves built `frontend/dist/` directly with HttpOnly SameSite=Strict bootstrap cookie
  and authenticated-only `<meta name="workbench-token">` injection so neither pywebview
  nor --browser leaks tokens in URLs or exposes them to unauthenticated callers.
"""

from __future__ import annotations

import html
import mimetypes
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from app.api.routes_glossary_tm import router as glossary_tm_router
from app.api.routes_jobs import router as jobs_router
from app.api.routes_system import router as system_router
from app.api.schemas import TokenExchangeRequest
from app.api.security import (
    AUTH_HEADER_NAME,
    SESSION_COOKIE_NAME,
    LocalSecurityMiddleware,
    PathWhitelist,
    SecurityConfig,
    generate_startup_token,
)
from app.config import (
    BUILTIN_CS_GLOSSARY_CSV,
    DEFAULT_LEGACY_GLOSSARY_CSV,
    resolve_default_glossary_csv,
)
from app.db.database import WorkbenchDB
from app.runtime_paths import (
    builtin_cs_glossary_csv,
    user_data_dir,
)
from app.runtime_paths import frontend_dist_dir as default_frontend_dist_dir
from app.services.events import EventBus
from app.services.workbench import LLMClientFactory, WorkbenchService
from app.services.workspace import WorkbenchWorkspace
from app.tracks.pdf.fonts import FontFallbackEngine

APP_VERSION = "2.0.0"
DEFAULT_FRONTEND_DIST = default_frontend_dist_dir()
_UNSET: Any = object()


def _inject_token_meta(index_html: str, token: str) -> str:
    escaped = html.escape(token, quote=True)
    meta_tag = f'<meta name="workbench-token" content="{escaped}" />'
    idx = index_html.lower().find("</head>")
    if idx != -1:
        return f"{index_html[:idx]}    {meta_tag}\n{index_html[idx:]}"
    return f"{meta_tag}\n{index_html}"


def create_app(
    *,
    data_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    frontend_dist_dir: str | Path | None = _UNSET,
    auth_token: str | None = None,
    port: int = 8765,
    extra_allowed_hosts: Sequence[str] = (),
    extra_allowed_read_roots: Sequence[str | Path] = (),
    llm_client_factory: LLMClientFactory | None = None,
    vlm_client_factory: LLMClientFactory | None = None,
    http_client: httpx.AsyncClient | None = None,
    font_engine: FontFallbackEngine | None = None,
    config_path: str | Path | None = None,
    start_worker: bool = True,
) -> FastAPI:
    """Create a configured, self-contained FastAPI workbench application instance."""
    resolved_data_dir = user_data_dir() if data_dir is None else Path(data_dir)
    workspace = WorkbenchWorkspace(resolved_data_dir)
    resolved_db_path = (
        Path(db_path) if db_path is not None else (workspace.data_dir / "workbench.db")
    )
    db = WorkbenchDB(resolved_db_path)

    exact_readonly: list[Path] = []
    seen_readonly: set[Path] = set()
    for candidate_csv in (
        builtin_cs_glossary_csv(),
        BUILTIN_CS_GLOSSARY_CSV,
        resolve_default_glossary_csv(),
        DEFAULT_LEGACY_GLOSSARY_CSV,
    ):
        if candidate_csv.is_file():
            resolved_csv = candidate_csv.resolve()
            if resolved_csv not in seen_readonly:
                seen_readonly.add(resolved_csv)
                exact_readonly.append(resolved_csv)

    whitelist = PathWhitelist(
        read_roots=[workspace.uploads_dir, *extra_allowed_read_roots],
        artifact_roots=[workspace.outputs_dir, workspace.exports_dir],
        exact_readonly_files=exact_readonly,
    )

    security = SecurityConfig(
        auth_token=auth_token or generate_startup_token(),
        port=port,
        extra_allowed_hosts=extra_allowed_hosts,
    )
    event_bus = EventBus()
    resolved_cfg_path = (
        Path(config_path) if config_path is not None else (workspace.data_dir / "config.json")
    )
    workbench = WorkbenchService(
        db=db,
        workspace=workspace,
        path_whitelist=whitelist,
        event_bus=event_bus,
        llm_client_factory=llm_client_factory,
        vlm_client_factory=vlm_client_factory,
        http_client=http_client,
        font_engine=font_engine,
        config_path=resolved_cfg_path,
    )

    if frontend_dist_dir is _UNSET:
        dist_dir: Path | None = default_frontend_dist_dir().resolve()
    elif frontend_dist_dir is not None:
        dist_dir = Path(frontend_dist_dir).resolve()
    else:
        dist_dir = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await workbench.start(start_worker=start_worker)
        try:
            yield
        finally:
            await workbench.stop()
            db.close()

    app = FastAPI(
        title="PaperTranslator v2 Local Workbench",
        version=APP_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    app.state.security = security
    app.state.db = db
    app.state.workspace = workspace
    app.state.path_whitelist = whitelist
    app.state.event_bus = event_bus
    app.state.workbench = workbench
    app.state.frontend_dist_dir = dist_dir

    app.include_router(system_router)
    app.include_router(jobs_router)
    app.include_router(glossary_tm_router)

    # ------------------------------------------------------------------
    # Secure Session Bootstrap & Manual Token Unlock
    # ------------------------------------------------------------------

    @app.get("/auth/bootstrap")
    async def auth_bootstrap(token: str = Query(default="")) -> RedirectResponse:
        if not security.verify_token(token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized: invalid startup bootstrap token.",
            )
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=security.session_cookie_value,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return resp

    @app.post("/auth/unlock")
    async def auth_unlock(body: TokenExchangeRequest) -> JSONResponse:
        if not security.verify_token(body.token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized: invalid workbench token.",
            )
        resp = JSONResponse({"authenticated": True})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=security.session_cookie_value,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return resp

    # ------------------------------------------------------------------
    # Frontend SPA & Static Asset Serving (strictly contained in dist_dir)
    # ------------------------------------------------------------------

    def _is_authenticated_browser(request: Request) -> bool:
        return security.verify_session_cookie(
            request.cookies.get(SESSION_COOKIE_NAME)
        ) or security.verify_token(request.headers.get(AUTH_HEADER_NAME))

    @app.get("/", response_class=HTMLResponse)
    async def serve_index(request: Request) -> HTMLResponse:
        authenticated = _is_authenticated_browser(request)
        if dist_dir is not None and (dist_dir / "index.html").is_file():
            raw_html = (dist_dir / "index.html").read_text(encoding="utf-8")
            if authenticated:
                raw_html = _inject_token_meta(raw_html, security.auth_token)
            return HTMLResponse(content=raw_html, headers={"Cache-Control": "no-store"})

        placeholder = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>PaperTranslator v2 Workbench</title></head>"
            "<body><h1>PaperTranslator v2 Backend Running</h1>"
            "<p>Frontend bundle not built yet. Run <code>scripts/build_frontend.ps1</code>.</p>"
            "</body></html>"
        )
        if authenticated:
            placeholder = _inject_token_meta(placeholder, security.auth_token)
        return HTMLResponse(content=placeholder, headers={"Cache-Control": "no-store"})

    @app.get("/{asset_path:path}")
    async def serve_frontend_asset(asset_path: str, request: Request) -> Any:
        if asset_path.startswith(("api/", "auth/")) or asset_path in {"api", "auth"}:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
        if dist_dir is None or not dist_dir.is_dir():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
        if "\x00" in asset_path or ".." in Path(asset_path).parts:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden path.")

        candidate = (dist_dir / asset_path).resolve()
        try:
            in_dist = candidate.is_relative_to(dist_dir)
        except ValueError:
            in_dist = False
        if not in_dist:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden path.")

        if candidate.is_file():
            media_type, _ = mimetypes.guess_type(str(candidate))
            if candidate.suffix.lower() == ".mjs":
                media_type = "application/javascript"
            return FileResponse(path=str(candidate), media_type=media_type)

        # Fallback to SPA index for clean client-side paths without file extensions
        if "." not in Path(asset_path).name and (dist_dir / "index.html").is_file():
            return await serve_index(request)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found.")

    app.add_middleware(LocalSecurityMiddleware, security=security)
    return app
