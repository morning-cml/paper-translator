"""PaperTranslator v2 lightweight desktop shell (pywebview EdgeChromium / WebView2 + --browser).

Guards:
- #29: Strictly binds `127.0.0.1`, generates random startup token, opens `/auth/bootstrap?token=...`
  so the browser/WebView2 receives an HttpOnly SameSite=Strict session cookie and redirects to `/`
  without leaving the token in the URL bar.
- #30: Direct `socket.bind()` retry loop handling Windows Hyper-V/WinNAT excluded ports with
  automatic port `0` fallback.
- #31: Windows cp936/GBK-safe ASCII terminal output via `eval.console.safe_print`, plus full
  safety when `sys.stdout` / `sys.stderr` are `None` in PyInstaller `console=False` GUI builds.
- #32: GUI event loop (`pywebview.start`) runs strictly on the main thread while uvicorn runs
  in a managed background thread with clean shutdown on window close or Ctrl+C.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import importlib
import importlib.metadata
import io
import logging
import logging.handlers
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import httpx
import uvicorn

if not getattr(sys, "frozen", False):
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    _BACKEND_DIR = _REPO_ROOT / "backend"
    for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

from app.api.security import bind_local_socket, generate_startup_token  # noqa: E402
from app.main import create_app  # noqa: E402
from app.runtime_paths import (  # noqa: E402
    builtin_cs_glossary_csv,
    bundle_root,
    executable_dir,
    is_frozen,
    is_portable_mode,
    user_data_dir,
)
from app.runtime_paths import frontend_dist_dir as default_frontend_dist_dir  # noqa: E402
from eval.console import safe_print, set_log_sink  # noqa: E402

_CLI_ATTACH_FLAGS = frozenset({"--check", "--headless", "--browser", "-h", "--help"})
_REQUIRED_RUNTIME_MODULES = (
    "pymupdf",
    "uharfbuzz",
    "fontTools.ttLib",
    "onnxruntime",
    "rapidocr_onnxruntime",
)
_LOG_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(Startup token \(X-Workbench-Token\):\s*)(\S+)"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"([?&]token=)([^&\s\"']+)"),
        r"\1[REDACTED]",
    ),
)


def _redact_log_secrets(text: str) -> str:
    """Mask ephemeral workbench auth tokens before writing log lines to disk."""
    redacted = text
    for pattern, replacement in _LOG_SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class _RedactingFormatter(logging.Formatter):
    """Log formatter that redacts live workbench tokens before persisting to file."""

    def format(self, record: logging.LogRecord) -> str:
        return _redact_log_secrets(super().format(record))


class _LogBackedStream(io.TextIOBase):
    """Fallback UTF-8 text stream when Windows `console=False` sets stdout/stderr to None."""

    encoding = "utf-8"
    _is_log_backed = True

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        self._logger = logger
        self._level = level
        self._buf = ""

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            cleaned = line.rstrip("\r")
            if cleaned.strip():
                self._logger.log(self._level, "%s", cleaned)
        return len(s)

    def flush(self) -> None:
        cleaned = self._buf.rstrip("\r\n")
        if cleaned.strip():
            self._logger.log(self._level, "%s", cleaned)
        self._buf = ""


def _maybe_attach_parent_console(raw_argv: Sequence[str]) -> list[TextIO]:
    """Attach to parent Windows console for CLI invocations of frozen `console=False` builds.

    Never replaces already-valid redirected pipes (e.g., `subprocess.run(capture_output=True)`
    or `Start-Process -RedirectStandardOutput`). Returns opened handles to close on exit.
    """
    opened: list[TextIO] = []
    if not is_frozen() or sys.platform != "win32":
        return opened
    if sys.stdout is not None and sys.stderr is not None:
        return opened
    if not any(arg in _CLI_ATTACH_FLAGS for arg in raw_argv):
        return opened

    try:
        attach_console = ctypes.windll.kernel32.AttachConsole
        if not attach_console(ctypes.c_uint(-1)):
            return opened
        if sys.stdout is None:
            fh_out = open("CONOUT$", "w", errors="replace")  # noqa: SIM115
            sys.stdout = fh_out
            opened.append(fh_out)
        if sys.stderr is None:
            fh_err = open("CONOUT$", "w", errors="replace")  # noqa: SIM115
            sys.stderr = fh_err
            opened.append(fh_err)
    except Exception:
        pass
    return opened


def _maybe_allocate_browser_console(
    *,
    is_browser_mode: bool,
    had_real_stdout: bool,
    attached_handles: list[TextIO],
) -> bool:
    """Allocate a clean console window for frozen `--browser` launched from Start Menu/Explorer.

    Without this, `console=False` builds launched via the Start Menu "Browser Mode" shortcut
    would run silently in the background with no console or window for the user to stop them.
    Never allocates a console for normal WebView2 GUI mode, `--check`, `--headless`, or piped runs.
    """
    if (
        not is_browser_mode
        or not is_frozen()
        or sys.platform != "win32"
        or had_real_stdout
        or attached_handles
    ):
        return False

    try:
        kernel32 = ctypes.windll.kernel32
        if not kernel32.AllocConsole():
            return False
        with contextlib.suppress(Exception):
            kernel32.SetConsoleTitleW("PaperTranslator v2 - Browser Mode Server")
        fh_out = open("CONOUT$", "w", errors="replace")  # noqa: SIM115
        fh_err = open("CONOUT$", "w", errors="replace")  # noqa: SIM115
        sys.stdout = fh_out
        sys.stderr = fh_err
        attached_handles.extend([fh_out, fh_err])
        return True
    except Exception:
        return False


def _install_null_safe_streams() -> tuple[TextIO | None, TextIO | None]:
    """Ensure `sys.stdout` and `sys.stderr` are never `None` in windowed GUI builds."""
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    if sys.stdout is None:
        sys.stdout = _LogBackedStream(logging.getLogger("paper_translator.stdout"), logging.INFO)
    if sys.stderr is None:
        sys.stderr = _LogBackedStream(logging.getLogger("paper_translator.stderr"), logging.ERROR)
    return orig_stdout, orig_stderr


def _setup_rotating_file_log(log_file: Path) -> logging.Handler | None:
    """Attach a UTF-8 rotating file handler to app + uvicorn loggers and `eval.console`."""
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError:
        return None

    handler.setFormatter(
        _RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)

    for uv_name in ("uvicorn", "uvicorn.error", "uvicorn.asgi"):
        uv_logger = logging.getLogger(uv_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True

    console_logger = logging.getLogger("paper_translator.console")
    set_log_sink(lambda msg: console_logger.info("%s", msg))
    return handler


def _teardown_rotating_file_log(handler: logging.Handler | None) -> None:
    set_log_sink(None)
    if handler is None:
        return
    root_logger = logging.getLogger()
    with contextlib.suppress(Exception):
        root_logger.removeHandler(handler)
    with contextlib.suppress(Exception):
        handler.flush()
        handler.close()


class LocalServerRunner:
    """Runs FastAPI/uvicorn on a pre-bound `127.0.0.1` socket in a background thread."""

    def __init__(
        self,
        *,
        data_dir: str | Path | None = None,
        frontend_dist_dir: str | Path | None = None,
        preferred_port: int = 8765,
        auth_token: str | None = None,
        log_level: str = "warning",
    ) -> None:
        resolved_data = user_data_dir() if data_dir is None else Path(data_dir)
        resolved_frontend = (
            default_frontend_dist_dir() if frontend_dist_dir is None else Path(frontend_dist_dir)
        )
        self.data_dir = resolved_data.resolve()
        self.frontend_dist_dir = resolved_frontend.resolve()
        self.auth_token = auth_token or generate_startup_token()
        self.log_level = log_level

        sock, bound_port = bind_local_socket("127.0.0.1", preferred_port=preferred_port)
        self.socket: socket.socket = sock
        self.port: int = bound_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.bootstrap_url = f"{self.base_url}/auth/bootstrap?token={self.auth_token}"

        self.app = create_app(
            data_dir=self.data_dir,
            frontend_dist_dir=self.frontend_dist_dir,
            auth_token=self.auth_token,
            port=self.port,
        )
        # `log_config=None` avoids uvicorn's default `ColourizedFormatter` calling
        # `sys.stdout.isatty()` which crashes when `sys.stdout is None` (`console=False`).
        self._config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level=self.log_level,
            access_log=False,
            log_config=None,
            use_colors=False,
        )
        self._server = uvicorn.Server(self._config)
        # Prevent uvicorn from installing signal handlers inside a worker thread
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._server.serve(sockets=[self.socket]))
        except BaseException as exc:
            self._error = exc
        finally:
            loop.close()

    def start(self, *, ready_timeout: float = 15.0) -> None:
        """Start uvicorn in a background thread and block until `/api/health` responds 200."""
        self._thread = threading.Thread(
            target=self._run_thread,
            name="paper-workbench-uvicorn",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + ready_timeout
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._error is not None:
                    raise RuntimeError(f"Local server failed to start: {self._error}")
                try:
                    resp = client.get(f"{self.base_url}/api/health")
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.08)

        self.stop()
        raise TimeoutError(
            f"Local workbench server did not become healthy on {self.base_url} "
            f"within {ready_timeout:.1f}s."
        )

    def stop(self, *, join_timeout: float = 8.0) -> None:
        """Gracefully shut down uvicorn, close the DB via lifespan, and close the socket."""
        self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        with contextlib.suppress(OSError):
            self.socket.close()


def run_check_mode(*, frontend_dist: Path, preferred_port: int) -> int:
    """Automated non-hanging smoke check for pywebview, bundled assets, security & server."""
    mode_label = "frozen" if is_frozen() else "source"
    safe_print("=== PaperTranslator v2 Desktop Launcher Check ===")
    safe_print(
        f"[INFO] Runtime mode={mode_label}, portable={is_portable_mode()}, "
        f"bundle_root={bundle_root()}, exe_dir={executable_dir()}"
    )
    safe_print(f"[INFO] Default writable user_data_dir={user_data_dir()}")

    # 1. Check pywebview importability
    try:
        webview_mod = importlib.import_module("webview")
        wv_ver = getattr(webview_mod, "__version__", None)
        if not wv_ver:
            try:
                wv_ver = importlib.metadata.version("pywebview")
            except importlib.metadata.PackageNotFoundError:
                wv_ver = "installed"
        safe_print(f"[OK] pywebview imported ({wv_ver})")
    except Exception as exc:
        safe_print(f"[FAIL] pywebview import failed: {exc}")
        return 1

    # 2. Check critical native runtime modules (DLL / binary packaging guard)
    for mod_name in _REQUIRED_RUNTIME_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            safe_print(f"[FAIL] Required runtime module {mod_name!r} failed to import: {exc}")
            return 1
    safe_print(
        f"[OK] Native runtime modules verified ({', '.join(_REQUIRED_RUNTIME_MODULES)})"
    )

    # 3. Check bundled CS starter glossary
    seed_csv = builtin_cs_glossary_csv()
    if seed_csv.is_file():
        safe_print(f"[OK] Bundled CS starter glossary ready ({seed_csv})")
    else:
        safe_print(f"[FAIL] Bundled CS starter glossary missing at {seed_csv}")
        return 1

    # 4. Check frontend production bundle
    index_file = frontend_dist / "index.html"
    if index_file.is_file():
        safe_print(f"[OK] Frontend bundle ready ({index_file})")
    elif is_frozen():
        safe_print(f"[FAIL] Bundled frontend missing at {index_file}")
        return 1
    else:
        safe_print(
            f"[WARN] Frontend bundle missing at {index_file}; run scripts/build_frontend.ps1"
        )

    # 5. Boot ephemeral local server, probe security + bootstrap + auth, and tear down cleanly
    with tempfile.TemporaryDirectory(prefix="pt_v2_check_") as tmpdir:
        runner = LocalServerRunner(
            data_dir=tmpdir,
            frontend_dist_dir=frontend_dist,
            preferred_port=preferred_port,
        )
        try:
            runner.start(ready_timeout=15.0)
            safe_print(f"[OK] Local server healthy at {runner.base_url}")

            with httpx.Client(trust_env=False, timeout=5.0, follow_redirects=False) as client:
                # 5a. Health endpoint
                h = client.get(f"{runner.base_url}/api/health")
                if h.status_code != 200 or h.json().get("status") != "ok":
                    safe_print(f"[FAIL] /api/health unexpected response: {h.status_code}")
                    return 1

                # 5b. Unauthenticated API must be rejected (401)
                unauth = client.get(f"{runner.base_url}/api/jobs")
                if unauth.status_code != 401:
                    safe_print(
                        f"[FAIL] Expected 401 for unauthenticated /api/jobs, "
                        f"got {unauth.status_code}"
                    )
                    return 1

                # 5c. Spoofed Host header must be rejected (403)
                bad_host = client.get(
                    f"{runner.base_url}/api/health",
                    headers={"Host": f"evil.example:{runner.port}"},
                )
                if bad_host.status_code != 403:
                    safe_print(f"[FAIL] Expected 403 for spoofed Host, got {bad_host.status_code}")
                    return 1

                # 5d. Cross-origin Origin header must be rejected (403)
                bad_origin = client.get(
                    f"{runner.base_url}/api/health",
                    headers={"Origin": "https://evil.example"},
                )
                if bad_origin.status_code != 403:
                    safe_print(
                        f"[FAIL] Expected 403 for cross-origin Origin, "
                        f"got {bad_origin.status_code}"
                    )
                    return 1

                # 5e. Bootstrap endpoint sets HttpOnly SameSite=Strict cookie & redirects to /
                boot = client.get(runner.bootstrap_url)
                if boot.status_code != 303 or boot.headers.get("location") != "/":
                    safe_print(f"[FAIL] /auth/bootstrap unexpected response: {boot.status_code}")
                    return 1
                cookie_hdr = boot.headers.get("set-cookie", "").lower()
                if "httponly" not in cookie_hdr or "samesite=strict" not in cookie_hdr:
                    safe_print(
                        f"[FAIL] Bootstrap cookie missing HttpOnly/SameSite=Strict: {cookie_hdr}"
                    )
                    return 1

                # 5f. Authenticated root HTML injects workbench-token meta tag
                root = client.get(f"{runner.base_url}/")
                if root.status_code != 200 or runner.auth_token not in root.text:
                    safe_print("[FAIL] Authenticated GET / did not inject workbench-token meta")
                    return 1

                # 5g. Authenticated API check
                auth_ok = client.get(
                    f"{runner.base_url}/api/auth/status",
                    headers={"X-Workbench-Token": runner.auth_token},
                )
                if auth_ok.status_code != 200 or not auth_ok.json().get("authenticated"):
                    safe_print(f"[FAIL] /api/auth/status failed: {auth_ok.status_code}")
                    return 1

            safe_print("[OK] Security gates (Host/Origin/Token/Bootstrap) verified")
        finally:
            runner.stop()
            safe_print("[OK] Server shut down cleanly")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pre_stdout = sys.stdout
    pre_stderr = sys.stderr
    had_real_stdout = pre_stdout is not None
    attached_handles = _maybe_attach_parent_console(raw_argv)
    _install_null_safe_streams()
    log_handler: logging.Handler | None = None
    prev_data_dir_env: str | None = None
    bound_data_dir_env = False
    allocated_console = False

    try:
        parser = argparse.ArgumentParser(
            description=(
                "PaperTranslator v2 Desktop Workbench Launcher (WebView2 / Browser / Headless)."
            )
        )
        parser.add_argument(
            "--port",
            type=int,
            default=8765,
            help="Preferred loopback port on 127.0.0.1 (auto-retries if occupied/excluded).",
        )
        parser.add_argument(
            "--data-dir",
            type=str,
            default=None,
            help=(
                "Local workbench data directory (SQLite DB, uploads, outputs, exports). "
                "Defaults to runtime_paths.user_data_dir()."
            ),
        )
        parser.add_argument(
            "--frontend-dist",
            type=str,
            default=None,
            help="Path to built frontend dist directory (defaults to bundled frontend/dist).",
        )
        parser.add_argument(
            "--log-file",
            type=str,
            default=None,
            help="Optional rotating log file path (defaults to <data_dir>/logs/workbench.log).",
        )
        parser.add_argument(
            "--browser",
            action="store_true",
            help="Launch in system web browser instead of native WebView2 window.",
        )
        parser.add_argument(
            "--headless",
            action="store_true",
            help="Run local workbench server without opening a window or browser.",
        )
        parser.add_argument(
            "--check",
            action="store_true",
            help="Run automated non-interactive readiness, security, and lifecycle smoke check.",
        )
        args = parser.parse_args(raw_argv)

        resolved_data_dir = (
            user_data_dir() if args.data_dir is None else Path(args.data_dir).expanduser().resolve()
        )
        # Bind explicit `--data-dir` to PAPER_TRANSLATOR_DATA_DIR for the lifetime of this run
        # so font caches, optional local fonts, YOLO models, and config.json all stay strictly
        # inside `--data-dir` instead of leaking into `%LOCALAPPDATA%\PaperTranslator`.
        if args.data_dir is not None:
            prev_data_dir_env = os.environ.get("PAPER_TRANSLATOR_DATA_DIR")
            os.environ["PAPER_TRANSLATOR_DATA_DIR"] = str(resolved_data_dir)
            bound_data_dir_env = True

        frontend_dist = (
            default_frontend_dist_dir()
            if args.frontend_dist is None
            else Path(args.frontend_dist).expanduser().resolve()
        )

        allocated_console = _maybe_allocate_browser_console(
            is_browser_mode=bool(args.browser),
            had_real_stdout=had_real_stdout,
            attached_handles=attached_handles,
        )

        # Enable rotating file log whenever running frozen GUI/server mode, console-less mode,
        # or when --log-file is explicitly supplied. Avoid writing into user_data_dir during
        # interactive/piped `--check` runs unless console output is unavailable or requested.
        should_log_to_file = bool(
            args.log_file
            or not had_real_stdout
            or (is_frozen() and not args.check)
        )
        if should_log_to_file:
            target_log = (
                Path(args.log_file).expanduser().resolve()
                if args.log_file
                else (resolved_data_dir / "logs" / "workbench.log")
            )
            log_handler = _setup_rotating_file_log(target_log)

        if args.check:
            return run_check_mode(frontend_dist=frontend_dist, preferred_port=args.port)

        stop_event = threading.Event()

        def _handle_term_signal(_signum: int, _frame: object) -> None:
            stop_event.set()

        if threading.current_thread() is threading.main_thread():
            with contextlib.suppress(ValueError, OSError, AttributeError):
                signal.signal(signal.SIGTERM, _handle_term_signal)
            if hasattr(signal, "SIGBREAK"):
                with contextlib.suppress(ValueError, OSError, AttributeError):
                    signal.signal(signal.SIGBREAK, _handle_term_signal)

        runner = LocalServerRunner(
            data_dir=resolved_data_dir,
            frontend_dist_dir=frontend_dist,
            preferred_port=args.port,
        )
        try:
            runner.start(ready_timeout=20.0)
            safe_print(f"[OK] PaperTranslator v2 backend listening on {runner.base_url}")
            safe_print(f"[INFO] Data directory: {runner.data_dir}")
            safe_print(f"[INFO] Startup token (X-Workbench-Token): {runner.auth_token}")

            if args.headless:
                safe_print(f"[INFO] Headless mode active. Bootstrap URL: {runner.bootstrap_url}")
                safe_print("[INFO] Press Ctrl+C to stop.")
                while not stop_event.is_set():
                    stop_event.wait(timeout=0.5)
                return 0

            if args.browser:
                safe_print(f"[INFO] Opening default browser: {runner.base_url}")
                webbrowser.open(runner.bootstrap_url)
                safe_print(
                    "[INFO] Close this window or press Ctrl+C to stop the local workbench server."
                )
                while not stop_event.is_set():
                    stop_event.wait(timeout=0.5)
                return 0

            # Native desktop mode via pywebview (GUI loop MUST run on main thread, #32)
            import webview

            safe_print("[INFO] Launching native Windows WebView2 window (EdgeChromium)...")
            webview.create_window(
                title="PaperTranslator v2 - Academic Translation Workbench",
                url=runner.bootstrap_url,
                width=1440,
                height=900,
                min_size=(1024, 680),
            )
            gui_backend = "edgechromium" if sys.platform == "win32" else None
            webview.start(gui=gui_backend)
        except KeyboardInterrupt:
            safe_print("[INFO] Shutdown requested via keyboard interrupt.")
        finally:
            runner.stop()
            safe_print("[OK] PaperTranslator v2 server stopped cleanly.")
        return 0
    except Exception:
        logging.getLogger("paper_translator.launcher").exception(
            "Unhandled fatal error in PaperTranslator desktop launcher"
        )
        raise
    finally:
        with contextlib.suppress(Exception):
            if sys.stdout is not None:
                sys.stdout.flush()
        with contextlib.suppress(Exception):
            if sys.stderr is not None:
                sys.stderr.flush()
        _teardown_rotating_file_log(log_handler)
        if bound_data_dir_env:
            if prev_data_dir_env is None:
                os.environ.pop("PAPER_TRANSLATOR_DATA_DIR", None)
            else:
                os.environ["PAPER_TRANSLATOR_DATA_DIR"] = prev_data_dir_env
        sys.stdout = pre_stdout
        sys.stderr = pre_stderr
        for fh in attached_handles:
            with contextlib.suppress(Exception):
                fh.close()
        if allocated_console and sys.platform == "win32":
            with contextlib.suppress(Exception):
                ctypes.windll.kernel32.FreeConsole()


if __name__ == "__main__":
    sys.exit(main())
