"""Read-only environment probe for PaperTranslator v2 (Windows GBK-safe).

Verifies:
- Strict Conda environment isolation (`paper-workbench`, rejecting MSYS2/base Python)
- SQLite FTS5 capability and installed M0 Python packages
- Pre-installed local toolchains (TeX Live 2026, Node 22, Pandoc, Git, gh, GPU, Rust, WebView2)
- Read-only availability of legacy v1 benchmark PDFs, model, fonts, and glossary
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/probe_env.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.console import safe_print  # noqa: E402

EXPECTED_ENV_NAME = "paper-workbench"
DEFAULT_CONDA_ENV_PYTHON = Path(r"D:\miniconda3\envs\paper-workbench\python.exe")
DEFAULT_TEXLIVE_BIN = Path(r"C:\Users\test\texlive\2026\bin\windows")
DEFAULT_NODE22_DIR = Path(r"C:\Users\test\node22")
DEFAULT_OLD_REPO = Path(r"C:\Users\test\Desktop\create\Translation")


def _run_version(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip()
    if not output:
        return None
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for ln in lines:
        if not ln.startswith(("Initial Win CP", "I changed them")):
            return ln
    return lines[0] if lines else None


def _check_sqlite_fts5() -> dict[str, Any]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
        fts5_ok = True
    except sqlite3.OperationalError:
        fts5_ok = False
    finally:
        conn.close()
    return {
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_enabled": fts5_ok,
    }


def _check_python_isolation(executable: str | None = None) -> dict[str, Any]:
    exe_str = executable if executable is not None else sys.executable
    exe_path = Path(exe_str).resolve() if exe_str else Path("")
    lowered = str(exe_path).lower()
    is_msys2 = "msys64" in lowered or "mingw" in lowered
    is_conda_base = any(
        lowered.endswith(suffix)
        for suffix in (
            r"\miniconda3\python.exe",
            r"\anaconda3\python.exe",
            r"\miniforge3\python.exe",
            r"\mambaforge\python.exe",
        )
    )
    in_expected_env = f"{os.sep}envs{os.sep}{EXPECTED_ENV_NAME}{os.sep}".lower() in lowered
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_311 = sys.version_info[:2] == (3, 11)

    ok = in_expected_env and py_311 and not is_msys2 and not is_conda_base
    return {
        "executable": str(exe_path),
        "version": py_ver,
        "expected_env": EXPECTED_ENV_NAME,
        "in_expected_env": in_expected_env,
        "is_msys2": is_msys2,
        "is_conda_base": is_conda_base,
        "is_python_311": py_311,
        "stdout_encoding": getattr(sys.stdout, "encoding", None) or "unknown",
        "ok": ok,
    }


def _check_packages() -> dict[str, dict[str, Any]]:
    specs = [
        ("pydantic", "pydantic"),
        ("httpx", "httpx"),
        ("pymupdf", "pymupdf"),
        ("pdfplumber", "pdfplumber"),
        ("pylatexenc", "pylatexenc"),
        ("uharfbuzz", "uharfbuzz"),
        ("fonttools", "fontTools"),
        ("onnxruntime", "onnxruntime"),
        ("numpy", "numpy"),
        ("pillow", "PIL"),
        ("rapidocr", "rapidocr_onnxruntime"),
        ("python-docx", "docx"),
        ("python-pptx", "pptx"),
        ("lxml", "lxml"),
        ("beautifulsoup4", "bs4"),
        ("markdown-it-py", "markdown_it"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("python-multipart", "python_multipart"),
        ("pywebview", "webview"),
        ("pytest", "pytest"),
        ("pytest-asyncio", "pytest_asyncio"),
        ("ruff", "ruff"),
        ("app.ir", "app.ir"),
        ("app.db", "app.db"),
        ("app.brain", "app.brain"),
        ("app.tracks.latex", "app.tracks.latex"),
        ("app.tracks.pdf", "app.tracks.pdf"),
        ("app.tracks.pdf.vlm", "app.tracks.pdf.vlm"),
        ("app.tracks.pdf.reflow", "app.tracks.pdf.reflow"),
        ("app.tracks.formats", "app.tracks.formats"),
        ("app.main", "app.main"),
        ("app.services", "app.services"),
    ]
    results: dict[str, dict[str, Any]] = {}
    for label, mod_name in specs:
        if mod_name == "ruff":
            ruff_exe = Path(sys.executable).parent / "Scripts" / "ruff.exe"
            version = _run_version([str(ruff_exe), "--version"]) if ruff_exe.is_file() else None
            if version is None:
                version = _run_version([sys.executable, "-m", "ruff", "--version"])
            results[label] = {
                "installed": version is not None,
                "version": version,
            }
            continue

        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", None) or getattr(mod, "VersionBind", None)
            if version is None:
                try:
                    version = importlib.metadata.version(label)
                except importlib.metadata.PackageNotFoundError:
                    version = None
            if version is None and mod_name == "app.ir":
                version = getattr(mod, "IR_SCHEMA_VERSION", "ok")
            elif version is None and mod_name == "app.db":
                version = f"schema-v{getattr(mod, 'DB_SCHEMA_VERSION', '1')}"
            elif version is None and mod_name == "app.brain":
                version = getattr(mod, "PROMPT_VERSION", "ok")
            elif version is None and mod_name == "app.tracks.latex":
                version = getattr(mod, "TRACK_A_VERSION", "ok")
            elif version is None and mod_name == "app.tracks.pdf":
                version = getattr(mod, "TRACK_B_VERSION", "ok")
            elif version is None and mod_name in {"app.tracks.pdf.vlm", "app.tracks.pdf.reflow"}:
                version = "ok"
            elif version is None and mod_name == "app.tracks.formats":
                version = getattr(mod, "TRACK_C_VERSION", "ok")
            elif version is None and mod_name == "app.main":
                version = getattr(mod, "APP_VERSION", "ok")
            elif version is None and mod_name == "app.services":
                version = "ok"
            elif version is None and mod_name == "rapidocr_onnxruntime":
                version = "installed"
            results[label] = {"installed": True, "version": str(version) if version else "unknown"}
        except Exception as exc:
            results[label] = {"installed": False, "version": None, "error": str(exc)}
    return results


def _probe_binary(
    explicit_path: Path | None, fallback_name: str, version_arg: str
) -> dict[str, Any]:
    resolved: Path | None = None
    if explicit_path is not None and explicit_path.is_file():
        resolved = explicit_path
    else:
        found = shutil.which(fallback_name)
        if found:
            resolved = Path(found)
    if resolved is None:
        return {"present": False, "path": None, "version": None}
    version = _run_version([str(resolved), version_arg])
    return {"present": True, "path": str(resolved), "version": version}


def _version_sort_key(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in ver.split("."):
        try:
            parts.append(int(chunk))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _check_webview2() -> dict[str, Any]:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application"),
        Path(r"C:\Program Files\Microsoft\EdgeWebView\Application"),
    ]
    for base in candidates:
        if base.is_dir():
            versions = sorted(
                [p.name for p in base.iterdir() if p.is_dir() and p.name and p.name[0].isdigit()],
                key=_version_sort_key,
                reverse=True,
            )
            if versions:
                return {"present": True, "path": str(base), "version": versions[0]}
    return {"present": False, "path": None, "version": None}


def _check_gpu() -> dict[str, Any]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"present": False, "summary": None}
    summary = _run_version(
        [nvsmi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    return {"present": summary is not None, "summary": summary}


def _check_old_repo_assets(old_repo: Path) -> dict[str, Any]:
    rel_assets = {
        "benchmark_robot_peer_pdf": (
            "documents/originals/"
            "Observing a robot peer's failures facilitates students' classroom learning.pdf"
        ),
        "benchmark_music_therapy_pdf": (
            "documents/originals/1. Understanding Human-AI Collaboration "
            "in Music Therapy Through Co-Design with Therapists.pdf"
        ),
        "doclayout_yolo_onnx": "app/data/models/doclayout_yolo_docstructbench_imgsz1024.onnx",
        "font_noto_serif_sc": "app/fonts/NotoSerifSC-Regular.ttf",
        "font_noto_sans_sc_bold": "app/fonts/NotoSansSC-Bold.ttf",
        "glossary_cs_terms": "app/glossary/cs_terms.csv",
    }
    items: dict[str, dict[str, Any]] = {}
    for key, rel in rel_assets.items():
        p = old_repo / rel
        exists = p.is_file()
        items[key] = {
            "exists": exists,
            "path": str(p),
            "size_bytes": p.stat().st_size if exists else 0,
        }
    return {
        "root": str(old_repo),
        "root_exists": old_repo.is_dir(),
        "assets": items,
    }


def collect_probe_report(old_repo: Path = DEFAULT_OLD_REPO) -> dict[str, Any]:
    """Collect full read-only environment diagnostics."""
    py_info = _check_python_isolation()
    sqlite_info = _check_sqlite_fts5()
    packages = _check_packages()

    toolchains = {
        "xelatex": _probe_binary(DEFAULT_TEXLIVE_BIN / "xelatex.exe", "xelatex", "--version"),
        "lualatex": _probe_binary(DEFAULT_TEXLIVE_BIN / "lualatex.exe", "lualatex", "--version"),
        "latexmk": _probe_binary(DEFAULT_TEXLIVE_BIN / "latexmk.exe", "latexmk", "--version"),
        "synctex": _probe_binary(DEFAULT_TEXLIVE_BIN / "synctex.exe", "synctex", "help"),
        "node": _probe_binary(DEFAULT_NODE22_DIR / "node.exe", "node", "--version"),
        "pandoc": _probe_binary(None, "pandoc", "--version"),
        "git": _probe_binary(None, "git", "--version"),
        "gh": _probe_binary(None, "gh", "--version"),
        "conda": _probe_binary(Path(r"D:\miniconda3\Scripts\conda.exe"), "conda", "--version"),
        "rustc": _probe_binary(None, "rustc", "--version"),
        "cargo": _probe_binary(None, "cargo", "--version"),
    }

    gpu = _check_gpu()
    webview2 = _check_webview2()
    old_assets = _check_old_repo_assets(old_repo)
    frontend_dist_index = _REPO_ROOT / "frontend" / "dist" / "index.html"
    frontend_info = {
        "dist_exists": frontend_dist_index.is_file(),
        "dist_index": str(frontend_dist_index),
        "launcher_exists": (_REPO_ROOT / "desktop" / "launcher.py").is_file(),
    }

    m0_pkgs = ("pydantic", "pymupdf", "pdfplumber", "pytest", "pytest-asyncio", "ruff", "app.ir")
    m1_pkgs = ("httpx", "app.db", "app.brain")
    m2_pkgs = ("pylatexenc", "app.tracks.latex")
    m3_pkgs = (
        "uharfbuzz",
        "fonttools",
        "onnxruntime",
        "numpy",
        "pillow",
        "rapidocr",
        "python-docx",
        "python-pptx",
        "lxml",
        "beautifulsoup4",
        "markdown-it-py",
        "app.tracks.pdf",
        "app.tracks.formats",
    )
    m4_pkgs = (
        "fastapi",
        "uvicorn",
        "python-multipart",
        "pywebview",
        "app.main",
        "app.services",
    )
    m5_pkgs = (
        "app.tracks.pdf.vlm",
        "app.tracks.pdf.reflow",
    )
    m5_files = {
        "stress_100p": (_REPO_ROOT / "eval" / "stress_100p.py").is_file(),
        "diagnose_py": (_REPO_ROOT / "scripts" / "diagnose.py").is_file(),
        "diagnose_ps1": (_REPO_ROOT / "scripts" / "run_diagnose.ps1").is_file(),
        "package_local_ps1": (_REPO_ROOT / "scripts" / "package_local.ps1").is_file(),
        "readme_md": (_REPO_ROOT / "README.md").is_file(),
    }
    m0_pkgs_ok = all(packages[k]["installed"] for k in m0_pkgs)
    m1_pkgs_ok = all(packages[k]["installed"] for k in m1_pkgs)
    m2_pkgs_ok = all(packages[k]["installed"] for k in m2_pkgs)
    m3_pkgs_ok = all(packages[k]["installed"] for k in m3_pkgs)
    m4_pkgs_ok = all(packages[k]["installed"] for k in m4_pkgs)
    m5_pkgs_ok = all(packages[k]["installed"] for k in m5_pkgs)
    tex_ok = toolchains["latexmk"]["present"] and (
        toolchains["xelatex"]["present"] or toolchains["lualatex"]["present"]
    )
    m0_ready = py_info["ok"] and sqlite_info["fts5_enabled"] and m0_pkgs_ok
    m1_ready = m0_ready and m1_pkgs_ok
    m2_ready = m1_ready and m2_pkgs_ok and tex_ok
    m3_ready = m2_ready and m3_pkgs_ok
    m4_ready = (
        m3_ready
        and m4_pkgs_ok
        and toolchains["node"]["present"]
        and frontend_info["dist_exists"]
        and frontend_info["launcher_exists"]
    )
    m5_ready = m4_ready and m5_pkgs_ok and all(m5_files.values())

    return {
        "m0_ready": m0_ready,
        "m1_ready": m1_ready,
        "m2_ready": m2_ready,
        "m3_ready": m3_ready,
        "m4_ready": m4_ready,
        "m5_ready": m5_ready,
        "python": py_info,
        "sqlite": sqlite_info,
        "packages": packages,
        "toolchains": toolchains,
        "gpu": gpu,
        "webview2": webview2,
        "frontend": frontend_info,
        "m5_assets": m5_files,
        "old_repo_readonly": old_assets,
    }


def format_probe_report(report: dict[str, Any]) -> str:
    """Format environment probe report using strictly ASCII/GBK-safe status markers."""
    py = report["python"]
    sq = report["sqlite"]
    py_tag = "[OK]" if py["ok"] else "[FAIL]"
    sq_tag = "[OK]" if sq["fts5_enabled"] else "[FAIL]"

    lines = [
        "=== PaperTranslator v2 Environment Probe ===",
        f"Overall M0    : {'[OK] READY' if report['m0_ready'] else '[FAIL] NOT READY'}",
        f"Overall M1    : {'[OK] READY' if report.get('m1_ready') else '[FAIL] NOT READY'}",
        f"Overall M2    : {'[OK] READY' if report.get('m2_ready') else '[FAIL] NOT READY'}",
        f"Overall M3    : {'[OK] READY' if report.get('m3_ready') else '[FAIL] NOT READY'}",
        f"Overall M4    : {'[OK] READY' if report.get('m4_ready') else '[FAIL] NOT READY'}",
        f"Overall M5    : {'[OK] READY' if report.get('m5_ready') else '[FAIL] NOT READY'}",
        f"Python        : {py_tag} {py['version']} ({py['executable']})",
        (
            f"  Isolation   : in_expected_env={py['in_expected_env']}, "
            f"is_msys2={py['is_msys2']}, is_conda_base={py['is_conda_base']}, "
            f"stdout_encoding={py['stdout_encoding']}"
        ),
        f"SQLite        : {sq_tag} version={sq['sqlite_version']}, fts5={sq['fts5_enabled']}",
        "",
        "Python Packages (M0 + M1 + M2 + M3 + M4 + M5):",
    ]
    for name, info in report["packages"].items():
        tag = "[OK]" if info["installed"] else "[FAIL]"
        lines.append(f"  {tag} {name:18s} {info.get('version') or 'missing'}")

    lines.append("")
    lines.append("Local Toolchains (reused, never reinstalled):")
    for name, info in report["toolchains"].items():
        optional_tool = name in {"rustc", "cargo"}
        tag = "[OK]" if info["present"] else ("[INFO]" if optional_tool else "[WARN]")
        detail = f"{info['version']} ({info['path']})" if info["present"] else "not installed"
        lines.append(f"  {tag} {name:10s} {detail}")

    gpu = report["gpu"]
    lines.append(
        f"  {'[OK]' if gpu['present'] else '[INFO]'} {'gpu':10s} "
        f"{gpu['summary'] if gpu['present'] else 'not detected'}"
    )
    wv = report["webview2"]
    lines.append(
        f"  {'[OK]' if wv['present'] else '[WARN]'} {'webview2':10s} "
        f"{wv['version'] if wv['present'] else 'not detected'}"
    )
    fe = report.get("frontend") or {}
    lines.append(
        f"  {'[OK]' if fe.get('dist_exists') else '[WARN]'} {'frontend':10s} "
        f"{fe.get('dist_index') if fe.get('dist_exists') else 'dist not built'}"
    )

    old = report["old_repo_readonly"]
    lines.append("")
    lines.append(f"Legacy v1 Read-Only Assets ({old['root']}):")
    for name, info in old["assets"].items():
        tag = "[OK]" if info["exists"] else "[WARN]"
        size_bytes = info["size_bytes"]
        if not info["exists"]:
            size_str = "missing"
        elif size_bytes >= 1024 * 1024:
            size_str = f"{size_bytes / (1024 * 1024):.2f} MB"
        else:
            size_str = f"{size_bytes / 1024:.1f} KB"
        lines.append(f"  {tag} {name:30s} {size_str}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only environment probe for PaperTranslator v2.")
    ap.add_argument("--json", action="store_true", help="Output JSON report.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if Python isolation, SQLite FTS5, or M0 packages fail.",
    )
    args = ap.parse_args(argv)

    report = collect_probe_report()
    if args.json:
        safe_print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        safe_print(format_probe_report(report))

    if args.strict and not (
        report["m0_ready"]
        and report.get("m1_ready", False)
        and report.get("m2_ready", False)
        and report.get("m3_ready", False)
        and report.get("m4_ready", False)
        and report.get("m5_ready", False)
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
