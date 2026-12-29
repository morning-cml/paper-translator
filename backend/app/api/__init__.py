"""FastAPI REST + SSE routes and local security middleware for PaperTranslator v2."""

from .security import (
    AUTH_HEADER_NAME,
    SESSION_COOKIE_NAME,
    LocalSecurityMiddleware,
    PathWhitelist,
    SecurityConfig,
    bind_local_socket,
    generate_startup_token,
    mask_api_key,
    redact_secrets,
    require_auth,
    require_read_auth,
)

__all__ = [
    "AUTH_HEADER_NAME",
    "SESSION_COOKIE_NAME",
    "LocalSecurityMiddleware",
    "PathWhitelist",
    "SecurityConfig",
    "bind_local_socket",
    "generate_startup_token",
    "mask_api_key",
    "redact_secrets",
    "require_auth",
    "require_read_auth",
]
