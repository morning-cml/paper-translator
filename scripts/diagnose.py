"""One-click comprehensive diagnostics for PaperTranslator v2 (Windows GBK-safe & portable).

Audits:
1. Python environment isolation (project `.venv` or Conda `paper-workbench`, Python 3.11+,
   strictly rejecting MSYS2 / Conda base / system Python)
2. SQLite FTS5 + WAL read/write/checkpoint self-test
3. All M0-M5 Python dependencies and internal modules (including VLM & Reflow)
4. TeX Live (`xelatex`, `lualatex`, `latexmk`, `synctex`) + key LaTeX macro packages
   (reported as optional `[INFO]` if absent; required only for Track A LaTeX compilation)
5. Frontend bundle (`frontend/dist/index.html`) + optional Node.js (only needed for source builds)
6. Desktop WebView2 runtime + `pywebview`
7. GPU (`nvidia-smi`) & ONNX Runtime execution providers
8. Multi-script static fonts (zero-tofu probe across ZH/JA/KO/Latin/Cyrillic/Greek/Math)
9. Optional legacy v1 read-only assets & bundled built-in CS starter glossary
10. Disk space on workspace & temp drives
11. Live `127.0.0.1` loopback port-binding & security middleware self-test (Host/Origin/Token)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
for p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.console import safe_print  # noqa: E402
from scripts.probe_env import (  # noqa: E402
    _check_gpu,
    _check_old_repo_assets,
    _check_packages,
    _check_python_isolation,
    _check_sqlite_fts5,
    _check_webview2,
    _probe_binary,
    discover_legacy_repo,
    discover_node_dir,
    discover_texlive_bin,
)

KEY_TEX_MACROS = (
    "ctex.sty",
    "xeCJK.sty",
    "fontspec.sty",
    "booktabs.sty",
    "amsmath.sty",
    "hyperref.sty",
)

DEV_ONLY_PACKAGES: frozenset[str] = frozenset({"pytest", "pytest-asyncio", "ruff"})

MULTISCRIPT_PROBES: dict[str, tuple[str, str]] = {
    "zh": ("zh", "深度学习与学术论文翻译"),
    "ja": ("ja", "日本語の仮名と漢字の組版"),
    "ko": ("ko", "한국어 학술 논문 번역"),
    "latin": ("en", "Academic Paper résumé naïve"),
    "cyrillic": ("ru", "Научная статья и перевод"),
    "greek_math": ("en", "αβγΣΩ ≤ ≥ ≠ ≈ ± × ÷"),
}


def _check_sqlite_wal_and_fts5() -> dict[str, Any]:
    base = _check_sqlite_fts5()
    wal_ok = False
    wal_error = ""
    try:
        with tempfile.TemporaryDirectory(prefix="ptv2_diag_sql_") as td:
            db_file = Path(td) / "diag.db"
            conn = sqlite3.connect(str(db_file))
            try:
                mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()
                conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
                conn.execute("INSERT INTO t (body) VALUES ('ok')")
                conn.commit()
                row = conn.execute("SELECT body FROM t").fetchone()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                wal_ok = bool(mode and str(mode[0]).lower() == "wal" and row and row[0] == "ok")
            finally:
                conn.close()
    except Exception as exc:
        wal_error = f"{type(exc).__name__}: {exc}"

    ok = bool(base["fts5_enabled"] and wal_ok)
    return {
        "id": "sqlite_wal_fts5",
        "status": "ok" if ok else "fail",
        "summary": f"SQLite {base['sqlite_version']} (fts5={base['fts5_enabled']}, wal={wal_ok})",
        "detail": {**base, "wal_ok": wal_ok, "error": wal_error},
        "remediation": (
            ""
            if ok
            else "Ensure SQLite in the isolated Python environment has FTS5 enabled "
            "and temp directory is writable."
        ),
    }


def _check_tex_macros() -> dict[str, Any]:
    tl_bin = discover_texlive_bin()
    exe_suffix = ".exe" if os.name == "nt" else ""

    xelatex = _probe_binary(
        (tl_bin / f"xelatex{exe_suffix}") if tl_bin else None, "xelatex", "--version"
    )
    lualatex = _probe_binary(
        (tl_bin / f"lualatex{exe_suffix}") if tl_bin else None, "lualatex", "--version"
    )
    latexmk = _probe_binary(
        (tl_bin / f"latexmk{exe_suffix}") if tl_bin else None, "latexmk", "--version"
    )
    synctex = _probe_binary(
        (tl_bin / f"synctex{exe_suffix}") if tl_bin else None, "synctex", "help"
    )

    any_tex_binary = any(
        t["present"] for t in (xelatex, lualatex, latexmk, synctex)
    )
    if not any_tex_binary:
        return {
            "id": "texlive_2026",
            "status": "info",
            "summary": (
                "not installed (optional: required only for Track A arXiv/LaTeX compilation; "
                "Track B PDF & Track C formats work without TeX Live)"
            ),
            "detail": {
                "optional": True,
                "bin_dir": None,
                "xelatex": xelatex,
                "lualatex": lualatex,
                "latexmk": latexmk,
                "synctex": synctex,
                "macros": dict.fromkeys(KEY_TEX_MACROS, None),
                "missing_macros": list(KEY_TEX_MACROS),
            },
            "remediation": "",
        }

    kpse = (tl_bin / f"kpsewhich{exe_suffix}") if tl_bin else None
    kpse_cmd = str(kpse) if (kpse is not None and kpse.is_file()) else shutil.which("kpsewhich")
    found_macros: dict[str, str | None] = {}
    if kpse_cmd:
        try:
            proc = subprocess.run(
                [kpse_cmd, *KEY_TEX_MACROS],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                check=False,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            for macro in KEY_TEX_MACROS:
                hit = next((ln for ln in lines if ln.lower().endswith(macro.lower())), None)
                found_macros[macro] = hit
        except (OSError, subprocess.SubprocessError):
            for macro in KEY_TEX_MACROS:
                found_macros[macro] = None
    else:
        for macro in KEY_TEX_MACROS:
            found_macros[macro] = None

    missing_macros = [m for m, p in found_macros.items() if not p]
    core_ok = (
        latexmk["present"]
        and (xelatex["present"] or lualatex["present"])
        and synctex["present"]
    )
    status = "ok" if (core_ok and not missing_macros) else "warn"
    return {
        "id": "texlive_2026",
        "status": status,
        "summary": (
            f"xelatex={xelatex['present']}, lualatex={lualatex['present']}, "
            f"latexmk={latexmk['present']}, synctex={synctex['present']}, "
            f"macros={len(KEY_TEX_MACROS) - len(missing_macros)}/{len(KEY_TEX_MACROS)}"
        ),
        "detail": {
            "optional": True,
            "bin_dir": str(tl_bin) if tl_bin else None,
            "xelatex": xelatex,
            "lualatex": lualatex,
            "latexmk": latexmk,
            "synctex": synctex,
            "macros": found_macros,
            "missing_macros": missing_macros,
        },
        "remediation": (
            ""
            if status == "ok"
            else "TeX Live is partially installed. Install missing tools/macros "
            "(xelatex, latexmk, synctex, ctex, xeCJK, fontspec) or set "
            "PAPER_TRANSLATOR_TEXLIVE_BIN if you need Track A LaTeX compilation."
        ),
    }


def _check_frontend_node() -> dict[str, Any]:
    node_dir = discover_node_dir()
    exe_suffix = ".exe" if os.name == "nt" else ""
    node = _probe_binary(
        (node_dir / f"node{exe_suffix}") if node_dir else None, "node", "--version"
    )
    npm_name = "npm.cmd" if os.name == "nt" else "npm"
    npm_path = (node_dir / npm_name) if node_dir else None
    npm_present = bool((npm_path is not None and npm_path.is_file()) or shutil.which(npm_name))
    node_modules_ok = (_REPO_ROOT / "frontend" / "node_modules").is_dir()
    dist_index = _REPO_ROOT / "frontend" / "dist" / "index.html"
    dist_ok = dist_index.is_file()

    if dist_ok and node["present"] and npm_present:
        status = "ok"
        summary = (
            f"node={node['version']}, npm={npm_present}, "
            f"node_modules={node_modules_ok}, dist_built=True"
        )
        remediation = ""
    elif dist_ok:
        status = "ok"
        summary = (
            "dist_built=True (prebuilt frontend ready; "
            "Node.js only needed when rebuilding frontend from source)"
        )
        remediation = ""
    else:
        status = "fail"
        summary = (
            f"node={node['version'] or 'missing'}, npm={npm_present}, "
            f"node_modules={node_modules_ok}, dist_built=False"
        )
        remediation = (
            "Run .\\scripts\\build_frontend.ps1 (requires Node.js 18+) "
            "or download a Release zip with prebuilt frontend/dist."
        )

    return {
        "id": "frontend_node22",
        "status": status,
        "summary": summary,
        "detail": {
            "node": node,
            "npm_present": npm_present,
            "node_modules_exists": node_modules_ok,
            "dist_index": str(dist_index),
            "dist_exists": dist_ok,
        },
        "remediation": remediation,
    }


def _check_desktop_webview() -> dict[str, Any]:
    wv2 = _check_webview2()
    pywebview_ok = False
    try:
        import webview  # noqa: F401

        pywebview_ok = True
    except Exception:
        pywebview_ok = False

    status = "ok" if (wv2["present"] and pywebview_ok) else "warn"
    return {
        "id": "desktop_webview2",
        "status": status,
        "summary": f"WebView2={wv2['version'] or 'missing'}, pywebview={pywebview_ok}",
        "detail": {"webview2": wv2, "pywebview_installed": pywebview_ok},
        "remediation": (
            ""
            if status == "ok"
            else "Run .\\scripts\\setup.ps1 to install pywebview, or launch via "
            ".\\scripts\\run_workbench.ps1 --browser."
        ),
    }


def _check_gpu_onnx() -> dict[str, Any]:
    gpu = _check_gpu()
    providers: list[str] = []
    ort_err = ""
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
    except Exception as exc:
        ort_err = f"{type(exc).__name__}: {exc}"

    status = "ok" if providers else "fail"
    return {
        "id": "gpu_onnxruntime",
        "status": status,
        "summary": f"providers={providers}, gpu={gpu['summary'] or 'none'}",
        "detail": {"gpu": gpu, "onnx_providers": providers, "error": ort_err},
        "remediation": (
            ""
            if status == "ok"
            else "Run .\\scripts\\setup.ps1 to reinstall onnxruntime inside the isolated env."
        ),
    }


def _check_multiscript_fonts() -> dict[str, Any]:
    try:
        from app.tracks.pdf.fonts import FontFallbackEngine

        engine = FontFallbackEngine()
        available_keys = engine.available_font_keys
        tofu_by_script: dict[str, list[str]] = {}
        for label, (lang, sample) in MULTISCRIPT_PROBES.items():
            missing = engine.check_zero_tofu(sample, target_lang=lang)
            if missing:
                tofu_by_script[label] = missing
        ok = len(available_keys) >= 6 and not tofu_by_script
        return {
            "id": "multiscript_fonts",
            "status": "ok" if ok else "warn",
            "summary": (
                f"static_faces={len(available_keys)}, "
                f"scripts_zero_tofu="
                f"{len(MULTISCRIPT_PROBES) - len(tofu_by_script)}/{len(MULTISCRIPT_PROBES)}"
            ),
            "detail": {
                "available_font_keys": available_keys,
                "tofu_by_script": tofu_by_script,
            },
            "remediation": (
                ""
                if ok
                else f"Missing glyph coverage in scripts: {sorted(tofu_by_script)}. "
                "Verify Windows system static fonts or optional data/fonts/."
            ),
        }
    except Exception as exc:
        return {
            "id": "multiscript_fonts",
            "status": "fail",
            "summary": f"FontFallbackEngine error: {type(exc).__name__}",
            "detail": {"error": str(exc)},
            "remediation": "Verify fonttools, uharfbuzz, and static system fonts.",
        }


def _check_disk_space() -> dict[str, Any]:
    repo_usage = shutil.disk_usage(str(_REPO_ROOT))
    tmp_usage = shutil.disk_usage(tempfile.gettempdir())
    repo_free_gb = round(repo_usage.free / (1024**3), 2)
    tmp_free_gb = round(tmp_usage.free / (1024**3), 2)
    min_free = min(repo_free_gb, tmp_free_gb)
    if min_free >= 2.0:
        st = "ok"
    elif min_free >= 0.5:
        st = "warn"
    else:
        st = "fail"
    return {
        "id": "disk_space",
        "status": st,
        "summary": f"workspace_free={repo_free_gb:.2f} GB, temp_free={tmp_free_gb:.2f} GB",
        "detail": {"workspace_free_gb": repo_free_gb, "temp_free_gb": tmp_free_gb},
        "remediation": (
            "" if st == "ok" else "Free disk space (>= 2 GB recommended for PDF/TeX temp builds)."
        ),
    }


def _check_legacy_and_builtin_assets() -> dict[str, Any]:
    from app.config import BUILTIN_CS_GLOSSARY_CSV

    legacy_root = discover_legacy_repo()
    old = _check_old_repo_assets(legacy_root)
    builtin_csv_ok = BUILTIN_CS_GLOSSARY_CSV.is_file()
    missing_assets = [k for k, v in old["assets"].items() if not v["exists"]]

    if old["root_exists"] and not missing_assets:
        status = "ok"
        summary = (
            f"{len(old['assets'])}/{len(old['assets'])} "
            f"read-only legacy assets available (builtin_glossary={builtin_csv_ok})"
        )
    elif old["root_exists"]:
        status = "info"
        summary = (
            f"optional ({len(old['assets']) - len(missing_assets)}/{len(old['assets'])} "
            f"legacy assets found; builtin_glossary={builtin_csv_ok})"
        )
    else:
        status = "info"
        summary = (
            "optional (legacy v1 repo not present; built-in CS glossary, "
            "Windows static fonts & geometric layout active)"
        )

    return {
        "id": "legacy_assets_readonly",
        "status": status,
        "summary": summary,
        "detail": {
            "optional": True,
            "root": old["root"],
            "root_exists": old["root_exists"],
            "missing": missing_assets,
            "builtin_glossary_exists": builtin_csv_ok,
            "builtin_glossary_path": str(BUILTIN_CS_GLOSSARY_CSV),
        },
        "remediation": "",
    }


async def _run_live_security_self_test() -> dict[str, Any]:
    import httpx

    from app.api.security import AUTH_HEADER_NAME, bind_local_socket
    from app.main import create_app

    bound_port = 0
    checks: dict[str, bool] = {}
    err_detail = ""
    try:
        # 1. Verify loopback 127.0.0.1 binding (#30)
        sock, bound_port = bind_local_socket("127.0.0.1", preferred_port=0)
        try:
            sock_addr = sock.getsockname()
            checks["loopback_bind"] = sock_addr[0] == "127.0.0.1" and bound_port > 0
        finally:
            sock.close()

        # 2. Verify Host, Origin, missing token, and valid token against live FastAPI ASGI app (#29)
        with tempfile.TemporaryDirectory(prefix="ptv2_diag_sec_") as td:
            test_port = 8765
            test_token = "diag-self-test-token-256bit-value"
            app = create_app(
                data_dir=Path(td) / "data",
                auth_token=test_token,
                port=test_port,
                start_worker=False,
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url=f"http://127.0.0.1:{test_port}",
            ) as client:
                r_evil_host = await client.get(
                    "/api/health", headers={"Host": f"evil.attacker:{test_port}"}
                )
                checks["reject_untrusted_host"] = r_evil_host.status_code == 403

                r_evil_origin = await client.get(
                    "/api/health",
                    headers={
                        "Host": f"127.0.0.1:{test_port}",
                        "Origin": "https://evil.example",
                    },
                )
                checks["reject_cross_origin"] = r_evil_origin.status_code == 403

                r_no_tok = await client.get(
                    "/api/config", headers={"Host": f"127.0.0.1:{test_port}"}
                )
                checks["reject_missing_token"] = r_no_tok.status_code == 401

                r_ok = await client.get(
                    "/api/auth/status",
                    headers={
                        "Host": f"127.0.0.1:{test_port}",
                        AUTH_HEADER_NAME: test_token,
                    },
                )
                checks["accept_valid_token"] = r_ok.status_code == 200
            app.state.db.close()
    except Exception as exc:
        err_detail = f"{type(exc).__name__}: {exc}"

    ok = bool(checks) and all(checks.values()) and not err_detail
    return {
        "id": "live_loopback_security",
        "status": "ok" if ok else "fail",
        "summary": (
            f"bind_port={bound_port}, "
            f"checks_passed={sum(1 for v in checks.values() if v)}/{len(checks)}"
        ),
        "detail": {"bound_port": bound_port, "checks": checks, "error": err_detail},
        "remediation": (
            ""
            if ok
            else "Check local firewall / Hyper-V port exclusions or security middleware tests."
        ),
    }


def collect_diagnostics(*, skip_live_test: bool = False) -> dict[str, Any]:
    """Run all PaperTranslator v2 M0-M5 diagnostics and return structured JSON report."""
    checks: list[dict[str, Any]] = []

    # 1. Python isolation
    py = _check_python_isolation()
    checks.append(
        {
            "id": "python_isolation",
            "status": "ok" if py["ok"] else "fail",
            "summary": f"Python {py['version']} ({py['executable']})",
            "detail": py,
            "remediation": (
                ""
                if py["ok"]
                else "Always run via .\\scripts\\run_python.ps1 "
                "(run .\\scripts\\setup.ps1 to create .venv or Conda env 'paper-workbench')."
            ),
        }
    )

    # 2. SQLite WAL + FTS5
    checks.append(_check_sqlite_wal_and_fts5())

    # 3. M0-M5 packages & internal modules
    pkgs = _check_packages()
    for extra_mod in ("app.tracks.pdf.vlm", "app.tracks.pdf.reflow"):
        try:
            __import__(extra_mod)
            pkgs[extra_mod] = {"installed": True, "version": "ok"}
        except Exception as exc:
            pkgs[extra_mod] = {"installed": False, "version": None, "error": str(exc)}
    missing_all = [k for k, v in pkgs.items() if not v["installed"]]
    missing_core = [k for k in missing_all if k not in DEV_ONLY_PACKAGES]
    missing_dev = [k for k in missing_all if k in DEV_ONLY_PACKAGES]
    pkg_summary = f"{len(pkgs) - len(missing_all)}/{len(pkgs)} packages/modules ready"
    if not missing_core and missing_dev:
        pkg_summary += f" (optional dev tools not installed: {', '.join(missing_dev)})"
    checks.append(
        {
            "id": "python_packages",
            "status": "ok" if not missing_core else "fail",
            "summary": pkg_summary,
            "detail": {
                "missing": missing_all,
                "missing_core": missing_core,
                "missing_dev": missing_dev,
                "total": len(pkgs),
            },
            "remediation": (
                ""
                if not missing_core
                else f"Run .\\scripts\\setup.ps1 to install missing packages: "
                f"{', '.join(missing_core)}"
            ),
        }
    )

    # 4. TeX Live + key macros (optional for Track B / Track C)
    checks.append(_check_tex_macros())

    # 5. Frontend bundle + optional Node.js
    checks.append(_check_frontend_node())

    # 6. WebView2 + pywebview
    checks.append(_check_desktop_webview())

    # 7. GPU + ONNX Runtime
    checks.append(_check_gpu_onnx())

    # 8. Multi-script fonts (zero tofu)
    checks.append(_check_multiscript_fonts())

    # 9. Optional legacy v1 read-only assets + built-in starter glossary
    checks.append(_check_legacy_and_builtin_assets())

    # 10. Disk space
    checks.append(_check_disk_space())

    # 11. Live loopback security & port-binding self-test
    if skip_live_test:
        checks.append(
            {
                "id": "live_loopback_security",
                "status": "info",
                "summary": "skipped (--skip-live-test)",
                "detail": {},
                "remediation": "",
            }
        )
    else:
        checks.append(asyncio.run(_run_live_security_self_test()))

    fail_count = sum(1 for c in checks if c["status"] == "fail")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    overall_ok = fail_count == 0

    return {
        "overall_ok": overall_ok,
        "fail_count": fail_count,
        "warn_count": warn_count,
        "checks": checks,
    }


def format_diagnostics(report: dict[str, Any]) -> str:
    """Format diagnostic checks using strictly ASCII/GBK-safe status markers (#31)."""
    tag_map = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]"}
    lines = [
        "=== PaperTranslator v2 One-Click Diagnostics ===",
        f"Overall Status : {'[OK] HEALTHY' if report['overall_ok'] else '[FAIL] ACTION REQUIRED'} "
        f"(fails={report['fail_count']}, warns={report['warn_count']})",
        "",
    ]
    for chk in report["checks"]:
        tag = tag_map.get(chk["status"], "[INFO]")
        lines.append(f"  {tag} {chk['id']:24s} {chk['summary']}")
        if chk.get("remediation"):
            lines.append(f"         -> Fix: {chk['remediation']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One-click diagnostics for PaperTranslator v2.")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any critical check fails.",
    )
    ap.add_argument(
        "--skip-live-test",
        action="store_true",
        help="Skip live loopback port-binding & security middleware self-test.",
    )
    args = ap.parse_args(argv)

    report = collect_diagnostics(skip_live_test=args.skip_live_test)
    if args.json:
        safe_print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        safe_print(format_diagnostics(report))

    if args.strict and not report["overall_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
