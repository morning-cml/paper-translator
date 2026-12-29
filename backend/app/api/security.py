"""Local workbench security middleware, startup token auth, port binder, and path whitelist.

Guards v1 regressions & AGENTS.md security requirements:
- #29: Binding to 127.0.0.1 alone is NOT sufficient! Enforces:
  * Strict case-insensitive Host whitelist (including exact port) blocking DNS rebinding;
  * Strict Origin & Sec-Fetch-Site validation blocking cross-origin & no-cors attacks;
  * Blocking `text/plain` simple-request smuggling on mutating `/api/*` endpoints;
  * Cryptographically random startup token (`X-Workbench-Token`) verified in constant time;
  * Strict `PathWhitelist` for all file read/open/export/reveal operations (never allows
    path traversal, UNC shares, or executable extensions).
- #30: Direct `socket.bind()` retry loop handling Windows Hyper-V/WinNAT excluded port
  ranges (`WinError 10013`) and occupied ports with automatic ephemeral port `0` fallback.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from fastapi import Depends, HTTPException, Request, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SESSION_COOKIE_NAME = "pt_workbench_session"
AUTH_HEADER_NAME = "x-workbench-token"

DEFAULT_SAFE_READ_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".tex",
        ".gz",
        ".tgz",
        ".zip",
        ".docx",
        ".pptx",
        ".epub",
        ".md",
        ".markdown",
        ".html",
        ".htm",
        ".xhtml",
        ".srt",
        ".csv",
        ".json",
        ".txt",
    }
)

DEFAULT_SAFE_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".html",
        ".htm",
        ".docx",
        ".pptx",
        ".epub",
        ".md",
        ".srt",
        ".csv",
        ".json",
        ".gz",
        ".tex",
    }
)

_FORBIDDEN_EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe",
        ".bat",
        ".cmd",
        ".ps1",
        ".psm1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".msi",
        ".msp",
        ".scr",
        ".com",
        ".pif",
        ".lnk",
        ".reg",
        ".dll",
        ".sh",
        ".app",
    }
)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def generate_startup_token() -> str:
    """Generate a 256-bit URL-safe random startup token."""
    return secrets.token_urlsafe(32)


def derive_session_cookie_value(auth_token: str) -> str:
    """Derive an HttpOnly cookie digest bound to this server startup token."""
    return hmac.new(
        auth_token.encode("utf-8"),
        b"paper-translator-v2-session-v1",
        hashlib.sha256,
    ).hexdigest()


def bind_local_socket(
    host: str = "127.0.0.1",
    preferred_port: int = 8765,
    *,
    max_attempts: int = 32,
) -> tuple[socket.socket, int]:
    """Bind a TCP socket directly on `127.0.0.1` with Windows WinNAT/Hyper-V retry (#30).

    Directly calls `bind()` (never `connect_ex` pre-probing) so Hyper-V/WinNAT excluded
    port ranges (`WinError 10013`) and occupied ports (`EADDRINUSE`) cleanly advance to
    the next port, falling back to OS-assigned ephemeral port `0` if the range is exhausted.
    """
    if host != "127.0.0.1":
        raise ValueError(
            f"Refusing to bind local workbench server to non-loopback host {host!r}; "
            "only '127.0.0.1' is permitted."
        )

    candidates: list[int] = []
    if preferred_port > 0:
        for offset in range(max(1, max_attempts)):
            cand = preferred_port + offset
            if 1024 <= cand <= 65535:
                candidates.append(cand)
    candidates.append(0)  # Ephemeral OS fallback

    last_err: OSError | None = None
    for port in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(128)
            sock.setblocking(False)
            bound_port = int(sock.getsockname()[1])
            return sock, bound_port
        except OSError as exc:
            last_err = exc
            sock.close()
            continue

    raise OSError(f"Failed to bind local workbench socket on {host}: {last_err}")


def mask_api_key(api_key: str) -> str:
    """Return a redacted representation of an API key (never returning the full secret)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "***REDACTED***"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


_BEARER_SECRET_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-]{12,}")
_API_KEY_PREFIX_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")


def redact_secrets(text: str, secrets_to_scrub: Iterable[str] = ()) -> str:
    """Remove any known secrets or bearer tokens from strings before returning or logging."""
    result = text or ""
    for sec in secrets_to_scrub:
        s = (sec or "").strip()
        if s and len(s) >= 6:
            result = result.replace(s, "***REDACTED***")
    result = _BEARER_SECRET_RE.sub(r"\1***REDACTED***", result)
    result = _API_KEY_PREFIX_RE.sub("***REDACTED***", result)
    return result


class PathWhitelist:
    """Strict filesystem path validator preventing traversal, UNC shares, and exec abuse (#29)."""

    def __init__(
        self,
        *,
        read_roots: Sequence[str | Path] = (),
        artifact_roots: Sequence[str | Path] = (),
        exact_readonly_files: Sequence[str | Path] = (),
    ) -> None:
        self._read_roots: list[Path] = [Path(r).resolve() for r in read_roots]
        self._artifact_roots: list[Path] = [Path(r).resolve() for r in artifact_roots]
        self._exact_readonly_files: list[Path] = [Path(f).resolve() for f in exact_readonly_files]

    def add_read_root(self, root: str | Path) -> Path:
        resolved = Path(root).resolve()
        if resolved not in self._read_roots:
            self._read_roots.append(resolved)
        return resolved

    def add_artifact_root(self, root: str | Path) -> Path:
        resolved = Path(root).resolve()
        if resolved not in self._artifact_roots:
            self._artifact_roots.append(resolved)
        return resolved

    def add_exact_readonly_file(self, file_path: str | Path) -> Path:
        resolved = Path(file_path).resolve()
        if resolved not in self._exact_readonly_files:
            self._exact_readonly_files.append(resolved)
        return resolved

    @staticmethod
    def _validate_raw_path_string(raw: str | Path) -> Path:
        raw_str = str(raw or "").strip()
        if not raw_str:
            raise ValueError("Path must not be empty.")
        if "\x00" in raw_str:
            raise ValueError("Null byte in path is forbidden.")
        # Reject UNC network paths (\\server\share or //server/share) and extended device paths
        if raw_str.startswith(("\\\\", "//")):
            raise ValueError("UNC or device paths are forbidden.")
        # Reject Windows NTFS Alternate Data Streams (colon anywhere after drive prefix C:)
        after_drive = raw_str[2:] if len(raw_str) >= 2 and raw_str[1] == ":" else raw_str
        if ":" in after_drive:
            raise ValueError("Colon / alternate data stream syntax in path is forbidden.")
        candidate = Path(raw_str)
        for part in candidate.parts:
            stem = part.split(".", 1)[0].strip().lower()
            if stem in _WINDOWS_RESERVED_NAMES:
                raise ValueError(f"Reserved OS device name in path is forbidden: {part!r}")
        return candidate.resolve()

    @staticmethod
    def _is_under_any_root(resolved: Path, roots: Sequence[Path]) -> bool:
        for root in roots:
            try:
                if resolved == root or resolved.is_relative_to(root):
                    return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _check_extension(
        resolved: Path,
        allowed_extensions: frozenset[str],
    ) -> None:
        ext = resolved.suffix.lower()
        if ext in _FORBIDDEN_EXECUTABLE_EXTENSIONS:
            raise PermissionError(f"Executable extension {ext!r} is strictly forbidden.")
        if allowed_extensions and ext not in allowed_extensions:
            raise PermissionError(
                f"File extension {ext!r} is not in the allowed whitelist."
            )

    def require_readable(
        self,
        path: str | Path,
        *,
        allowed_extensions: frozenset[str] = DEFAULT_SAFE_READ_EXTENSIONS,
        allow_directory: bool = False,
    ) -> Path:
        """Validate that `path` exists inside an allowed read/artifact root or exact file list."""
        resolved = self._validate_raw_path_string(path)
        all_roots = [*self._read_roots, *self._artifact_roots]
        allowed = self._is_under_any_root(resolved, all_roots) or (
            resolved in self._exact_readonly_files
        )
        if not allowed:
            raise PermissionError(f"Access denied: path is outside whitelist ({resolved.name}).")
        if not resolved.exists():
            raise FileNotFoundError(f"Whitelisted path not found: {resolved.name}")
        if resolved.is_dir():
            if not allow_directory:
                raise PermissionError("Expected a file path, not a directory.")
            return resolved
        self._check_extension(resolved, allowed_extensions)
        return resolved

    def require_artifact(
        self,
        path: str | Path,
        *,
        allowed_extensions: frozenset[str] = DEFAULT_SAFE_ARTIFACT_EXTENSIONS,
    ) -> Path:
        """Validate that `path` is an existing non-executable artifact under `artifact_roots`."""
        resolved = self._validate_raw_path_string(path)
        if not self._is_under_any_root(resolved, self._artifact_roots):
            raise PermissionError(
                f"Access denied: artifact path is outside allowed output roots ({resolved.name})."
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact not found: {resolved.name}")
        self._check_extension(resolved, allowed_extensions)
        return resolved

    def sanitize_filename(self, filename: str, *, default_name: str = "document.pdf") -> str:
        """Strip directory components, traversal segments, and dangerous characters."""
        raw = (filename or "").replace("\\", "/").split("/")[-1].strip()
        raw = "".join(ch for ch in raw if ch >= " " and ch not in '<>:"|?*')
        raw = raw.lstrip(".")
        if not raw or raw.split(".", 1)[0].lower() in _WINDOWS_RESERVED_NAMES:
            return default_name
        return raw[:180]

    def validate_export_filename(
        self,
        filename: str,
        *,
        default_extension: str = ".pdf",
        allowed_extensions: frozenset[str] = DEFAULT_SAFE_ARTIFACT_EXTENSIONS,
    ) -> str:
        """Sanitize and validate an export filename BEFORE writing any bytes to disk (#29)."""
        clean = self.sanitize_filename(filename, default_name=f"export{default_extension}")
        if not Path(clean).suffix:
            clean = f"{clean}{default_extension}"
        self._check_extension(Path(clean), allowed_extensions)
        return clean


def reveal_whitelisted_file(path: Path, whitelist: PathWhitelist) -> Path:
    """Safely reveal a whitelisted artifact in the OS file manager without executing it (#29)."""
    safe_path = whitelist.require_artifact(path)
    if sys.platform == "win32":
        # Separate `/select,` and path argv so Windows explorer handles spaces/commas cleanly
        subprocess.Popen(["explorer.exe", "/select,", str(safe_path)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(safe_path)])
    else:
        subprocess.Popen(["xdg-open", str(safe_path.parent)])
    return safe_path


class SecurityConfig:
    """Holds dynamic runtime security parameters bound to the active loopback port."""

    def __init__(
        self,
        *,
        auth_token: str | None = None,
        port: int = 8765,
        extra_allowed_hosts: Sequence[str] = (),
    ) -> None:
        self.auth_token: str = auth_token or generate_startup_token()
        self.session_cookie_value: str = derive_session_cookie_value(self.auth_token)
        self.port: int = int(port)
        self.extra_allowed_hosts: tuple[str, ...] = tuple(
            h.strip().lower() for h in extra_allowed_hosts if h and h.strip()
        )
        self._rebuild_allowlists()

    def set_port(self, port: int) -> None:
        self.port = int(port)
        self._rebuild_allowlists()

    def _rebuild_allowlists(self) -> None:
        p = self.port
        hosts = {
            f"127.0.0.1:{p}",
            f"localhost:{p}",
            *self.extra_allowed_hosts,
        }
        origins = {
            f"http://127.0.0.1:{p}",
            f"http://localhost:{p}",
        }
        self.allowed_hosts: frozenset[str] = frozenset(hosts)
        self.allowed_origins: frozenset[str] = frozenset(origins)

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), self.auth_token)

    def verify_session_cookie(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), self.session_cookie_value)

    def is_host_allowed(self, host_header: str | None) -> bool:
        if not host_header:
            return False
        norm = host_header.strip().lower()
        return norm in self.allowed_hosts

    def is_origin_allowed(self, origin_header: str | None) -> bool:
        if origin_header is None:
            return True
        norm = origin_header.strip().lower()
        if not norm or norm == "null":
            return False
        return norm in self.allowed_origins


class LocalSecurityMiddleware:
    """Pure-ASGI security middleware (streaming/SSE-safe, zero body buffering).

    Enforces:
    1. Strict case-insensitive Host whitelist with exact port (anti DNS-rebinding #29).
    2. Strict Origin validation (rejects cross-origin & `Origin: null` #29).
    3. Blocks cross-site `Sec-Fetch-Site` requests and `text/plain` simple-request smuggling
       on mutating `/api/*` endpoints (#29).
    4. Injects strict response security headers (`X-Frame-Options`, CSP, `nosniff`, `no-referrer`).
    """

    def __init__(self, app: ASGIApp, security: SecurityConfig) -> None:
        self.app = app
        self.security = security

    @staticmethod
    async def _send_json_error(
        send: Send,
        *,
        status_code: int,
        detail: str,
    ) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
        ]
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        header_lists: dict[str, list[str]] = {}
        for k, v in scope.get("headers", ()):
            header_lists.setdefault(k.decode("latin1").lower(), []).append(v.decode("latin1"))

        hosts = header_lists.get("host", [])
        if len(hosts) != 1 or not self.security.is_host_allowed(hosts[0]):
            if scope["type"] == "http":
                await self._send_json_error(
                    send,
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: untrusted Host header.",
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        origins = header_lists.get("origin", [])
        if origins and any(not self.security.is_origin_allowed(orig) for orig in origins):
            if scope["type"] == "http":
                await self._send_json_error(
                    send,
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Forbidden: cross-origin request rejected.",
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        path: str = scope.get("path", "")
        method: str = str(scope.get("method", "GET")).upper()
        is_api = path.startswith("/api/")
        is_auth = path.startswith("/auth/")
        sec_fetch_sites = [v.strip().lower() for v in header_lists.get("sec-fetch-site", [])]
        if scope["type"] == "http" and (is_api or is_auth) and "cross-site" in sec_fetch_sites:
            await self._send_json_error(
                send,
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: cross-site request rejected.",
            )
            return

        # Block no-cors simple-request text/plain smuggling on mutating API/auth endpoints (#29)
        if scope["type"] == "http" and (is_api or is_auth) and method in _MUTATING_METHODS:
            content_types = [v.strip().lower() for v in header_lists.get("content-type", [])]
            if any(ct.startswith("text/plain") for ct in content_types):
                await self._send_json_error(
                    send,
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=(
                        "Unsupported media type: text/plain is forbidden on mutating routes."
                    ),
                )
                return
            if is_api:
                # Mutating API routes MUST carry the custom startup auth header
                # (custom headers cannot be forged via cross-origin no-cors forms or fetch).
                tokens = header_lists.get(AUTH_HEADER_NAME, [])
                if len(tokens) != 1 or not self.security.verify_token(tokens[0]):
                    await self._send_json_error(
                        send,
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Unauthorized: missing or invalid X-Workbench-Token header.",
                    )
                    return

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        is_api_or_auth = is_api or is_auth

        async def _send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                existing = {k.lower() for k, _ in headers}

                def _add(name: bytes, value: bytes) -> None:
                    if name.lower() not in existing:
                        headers.append((name, value))
                        existing.add(name.lower())

                _add(b"x-frame-options", b"DENY")
                _add(b"x-content-type-options", b"nosniff")
                _add(b"referrer-policy", b"no-referrer")
                _add(
                    b"content-security-policy",
                    (
                        b"default-src 'self'; "
                        b"script-src 'self'; "
                        b"style-src 'self' 'unsafe-inline'; "
                        b"img-src 'self' data: blob:; "
                        b"font-src 'self' data:; "
                        b"worker-src 'self' blob:; "
                        b"connect-src 'self'; "
                        b"frame-ancestors 'none'; "
                        b"base-uri 'self'; "
                        b"form-action 'self'"
                    ),
                )
                if is_api_or_auth or path == "/":
                    _add(b"cache-control", b"no-store")
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, _send_with_security_headers)


def get_security_config(request: Request) -> SecurityConfig:
    """FastAPI dependency returning the app's `SecurityConfig`."""
    return request.app.state.security


def require_auth(
    request: Request,
    security: SecurityConfig = Depends(get_security_config),
) -> str:
    """Strict header-token dependency required on all standard `/api/*` endpoints."""
    token = request.headers.get(AUTH_HEADER_NAME)
    if not security.verify_token(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: missing or invalid X-Workbench-Token header.",
        )
    return security.auth_token


def require_read_auth(
    request: Request,
    security: SecurityConfig = Depends(get_security_config),
) -> str:
    """Read-only auth dependency for SSE streams & artifact viewing/download GET endpoints.

    Accepts:
    1. `X-Workbench-Token` header (preferred for fetch & PDF.js),
    2. Signed `HttpOnly; SameSite=Strict` session cookie (for `<iframe src>` / browser download),
    3. `?token=` query parameter on GET ONLY (for native `EventSource` clients when needed).
    Never used on mutating endpoints.
    """
    if request.method.upper() != "GET":
        return require_auth(request, security)

    header_token = request.headers.get(AUTH_HEADER_NAME)
    if security.verify_token(header_token):
        return security.auth_token

    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    if security.verify_session_cookie(cookie_val):
        return security.auth_token

    query_token = request.query_params.get("token")
    if security.verify_token(query_token):
        return security.auth_token

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized: valid workbench authentication required.",
    )
