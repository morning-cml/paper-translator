"""Single source of truth for read-only bundle paths vs writable user data paths.

Separates:
- Read-only `bundle_root()` (`Path(sys._MEIPASS)` when frozen by PyInstaller, repo root
  from source) for bundled assets (`frontend/dist`, `backend/app/db/seed_cs_terms.csv`).
- Writable `user_data_dir()` so installing into read-only `Program Files` never fails:
    1. `PAPER_TRANSLATOR_DATA_DIR` environment variable (when non-empty)
    2. Portable mode: `<exe_dir>/data` when `portable.flag` exists next to the frozen `.exe`
    3. Frozen Windows default: `%LOCALAPPDATA%\\PaperTranslator`
       (Frozen POSIX fallback: `$XDG_DATA_HOME/PaperTranslator` or `~/.local/share/PaperTranslator`)
    4. Source checkout default: `<repo_root>/data`
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DATA_FOLDER_NAME = "PaperTranslator"
PORTABLE_FLAG_FILENAME = "portable.flag"


def is_frozen() -> bool:
    """Return True when executing from a PyInstaller-frozen binary."""
    return bool(getattr(sys, "frozen", False))


def source_repo_root() -> Path:
    """Return the repository root when running from source without shallow-path crashes."""
    here = Path(__file__).resolve()
    # Normal source path: <repo>/backend/app/runtime_paths.py -> parents[2] == <repo>
    if len(here.parents) > 2:
        return here.parents[2]
    return here.parent


def executable_dir() -> Path:
    """Return the directory containing the frozen executable (or repo root from source)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return source_repo_root()


def bundle_root() -> Path:
    """Return read-only root containing bundled static assets (`_MEIPASS` when frozen)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return source_repo_root()


def is_portable_mode() -> bool:
    """Return True when frozen and `portable.flag` sits beside the executable."""
    if not is_frozen():
        return False
    return (executable_dir() / PORTABLE_FLAG_FILENAME).is_file()


def user_data_dir() -> Path:
    """Return the writable data directory for SQLite DB, uploads, outputs, caches, and logs."""
    env_dir = (os.environ.get("PAPER_TRANSLATOR_DATA_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if is_frozen():
        if is_portable_mode():
            return (executable_dir() / "data").resolve()
        if os.name == "nt" or sys.platform == "win32":
            local_appdata = (os.environ.get("LOCALAPPDATA") or "").strip()
            if local_appdata:
                return (Path(local_appdata) / APP_DATA_FOLDER_NAME).resolve()
            return (Path.home() / "AppData" / "Local" / APP_DATA_FOLDER_NAME).resolve()
        xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
        if xdg:
            return (Path(xdg) / APP_DATA_FOLDER_NAME).resolve()
        return (Path.home() / ".local" / "share" / APP_DATA_FOLDER_NAME).resolve()

    return (source_repo_root() / "data").resolve()


def frontend_dist_dir() -> Path:
    """Return the read-only built frontend (`frontend/dist`) directory."""
    bundled = bundle_root() / "frontend" / "dist"
    if is_frozen() and not (bundled / "index.html").is_file():
        beside_exe = executable_dir() / "frontend" / "dist"
        if (beside_exe / "index.html").is_file():
            return beside_exe
    return bundled


def builtin_cs_glossary_csv() -> Path:
    """Return the read-only bundled CS starter glossary CSV path."""
    root = bundle_root()
    candidates = (
        root / "backend" / "app" / "db" / "seed_cs_terms.csv",
        root / "app" / "db" / "seed_cs_terms.csv",
        Path(__file__).resolve().parent / "db" / "seed_cs_terms.csv",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def default_config_path() -> Path:
    """Return default writable `config.json` path inside `user_data_dir()`."""
    return user_data_dir() / "config.json"


def default_db_path() -> Path:
    """Return default writable SQLite database path inside `user_data_dir()`."""
    return user_data_dir() / "workbench.db"


def default_font_dir() -> Path:
    """Return default writable optional user fonts directory inside `user_data_dir()`."""
    return user_data_dir() / "fonts"


def default_font_cache_dir() -> Path:
    """Return default writable baked font cache directory inside `user_data_dir()`."""
    return user_data_dir() / "font_cache"


def default_models_dir() -> Path:
    """Return default writable optional models directory inside `user_data_dir()`."""
    return user_data_dir() / "models"


def default_logs_dir() -> Path:
    """Return default writable logs directory inside `user_data_dir()`."""
    return user_data_dir() / "logs"


def default_log_file() -> Path:
    """Return default rotating log file path (`<user_data_dir>/logs/workbench.log`)."""
    return default_logs_dir() / "workbench.log"
