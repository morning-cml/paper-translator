"""PaperTranslator v2 lightweight desktop shell (pywebview EdgeChromium / WebView2 + --browser).

Guards:
- #29: Strictly binds `127.0.0.1`, generates random startup token, opens `/auth/bootstrap?token=...`
  so the browser/WebView2 receives an HttpOnly SameSite=Strict session cookie and redirects to `/`
  without leaving the token in the URL bar.
- #30: Direct `socket.bind()` retry loop handling Windows Hyper-V/WinNAT excluded ports with
  automatic port `0` fallback.
- #31: Windows cp936/GBK-safe ASCII terminal output via `eval.console.safe_print`.
- #32: GUI event loop (`pywebview.start`) runs strictly on the main thread while uvicorn runs
  in a managed background thread with clean shutdown on window close or Ctrl+C.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import importlib.metadata
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path

import httpx
import uvicorn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.api.security import bind_local_socket, generate_startup_token  # noqa: E402
from app.main import DEFAULT_FRONTEND_DIST, create_app  # noqa: E402
from eval.console import safe_print  # noqa: E402


class LocalServerRunner:
    """Runs FastAPI/uvicorn on a pre-bound `127.0.0.1` socket in a background thread."""

    def __init__(
        self,
        *,
        data_dir: str | Path = "data",
        frontend_dist_dir: str | Path = DEFAULT_FRONTEND_DIST,
        preferred_port: int = 8765,
        auth_token: str | None = None,
        log_level: str = "warning",
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.frontend_dist_dir = Path(frontend_dist_dir).resolve()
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
        self._config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level=self.log_level,
            access_log=False,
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
    """Automated non-hanging smoke check for pywebview, frontend bundle, security & server."""
    safe_print("=== PaperTranslator v2 Desktop Launcher Check ===")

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

    # 2. Check frontend production bundle
    index_file = frontend_dist / "index.html"
    if index_file.is_file():
        safe_print(f"[OK] Frontend bundle ready ({index_file})")
    else:
        safe_print(
            f"[WARN] Frontend bundle missing at {index_file}; run scripts/build_frontend.ps1"
        )

    # 3. Boot ephemeral local server, probe security + bootstrap + auth, and tear down cleanly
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
                # 3a. Health endpoint
                h = client.get(f"{runner.base_url}/api/health")
                if h.status_code != 200 or h.json().get("status") != "ok":
                    safe_print(f"[FAIL] /api/health unexpected response: {h.status_code}")
                    return 1

                # 3b. Unauthenticated API must be rejected (401)
                unauth = client.get(f"{runner.base_url}/api/jobs")
                if unauth.status_code != 401:
                    safe_print(
                        f"[FAIL] Expected 401 for unauthenticated /api/jobs, "
                        f"got {unauth.status_code}"
                    )
                    return 1

                # 3c. Spoofed Host header must be rejected (403)
                bad_host = client.get(
                    f"{runner.base_url}/api/health",
                    headers={"Host": f"evil.example:{runner.port}"},
                )
                if bad_host.status_code != 403:
                    safe_print(f"[FAIL] Expected 403 for spoofed Host, got {bad_host.status_code}")
                    return 1

                # 3d. Cross-origin Origin header must be rejected (403)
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

                # 3e. Bootstrap endpoint sets HttpOnly SameSite=Strict cookie & redirects to /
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

                # 3f. Authenticated root HTML injects workbench-token meta tag
                root = client.get(f"{runner.base_url}/")
                if root.status_code != 200 or runner.auth_token not in root.text:
                    safe_print("[FAIL] Authenticated GET / did not inject workbench-token meta")
                    return 1

                # 3g. Authenticated API check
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
    parser = argparse.ArgumentParser(
        description="PaperTranslator v2 Desktop Workbench Launcher (WebView2 / Browser / Headless)."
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
        default=str(_REPO_ROOT / "data"),
        help="Local workbench data directory (SQLite DB, uploads, outputs, exports).",
    )
    parser.add_argument(
        "--frontend-dist",
        type=str,
        default=str(DEFAULT_FRONTEND_DIST),
        help="Path to built frontend dist directory.",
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
    args = parser.parse_args(argv)

    frontend_dist = Path(args.frontend_dist).resolve()
    if args.check:
        return run_check_mode(frontend_dist=frontend_dist, preferred_port=args.port)

    runner = LocalServerRunner(
        data_dir=args.data_dir,
        frontend_dist_dir=frontend_dist,
        preferred_port=args.port,
    )
    try:
        runner.start(ready_timeout=20.0)
        safe_print(f"[OK] PaperTranslator v2 backend listening on {runner.base_url}")
        safe_print(f"[INFO] Startup token (X-Workbench-Token): {runner.auth_token}")

        if args.headless:
            safe_print(f"[INFO] Headless mode active. Bootstrap URL: {runner.bootstrap_url}")
            safe_print("[INFO] Press Ctrl+C to stop.")
            while True:
                time.sleep(0.5)

        if args.browser:
            safe_print(f"[INFO] Opening default browser: {runner.base_url}")
            webbrowser.open(runner.bootstrap_url)
            safe_print("[INFO] Press Ctrl+C to stop the local workbench server.")
            while True:
                time.sleep(0.5)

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


if __name__ == "__main__":
    sys.exit(main())
