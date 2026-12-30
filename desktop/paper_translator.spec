# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for PaperTranslator v2 Windows Desktop Workbench.

Outputs:
    dist/pyinstaller/PaperTranslator/PaperTranslator.exe  (plus `_internal/` runtime tree)

Notes:
- Built with `console=False` (clean Windows GUI executable, zero black terminal popup).
- `desktop/launcher.py` and `eval/console.py` handle `sys.stdout is None` / `sys.stderr is None`
  safely and write rotating logs to `<user_data_dir>/logs/workbench.log`.
- Read-only bundled assets (`frontend/dist`, `backend/app/db/seed_cs_terms.csv`) live inside
  `sys._MEIPASS`; writable user data lives in `%LOCALAPPDATA%\\PaperTranslator` (or
  `<exe_dir>\\data` when `portable.flag` exists, or `$PAPER_TRANSLATOR_DATA_DIR`).
- TeX Live 2026 stays external and is auto-discovered at runtime for Track A.
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821
REPO_ROOT = SPEC_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
SEED_GLOSSARY_CSV = BACKEND_DIR / "app" / "db" / "seed_cs_terms.csv"
LAUNCHER_SCRIPT = SPEC_DIR / "launcher.py"

if not (FRONTEND_DIST / "index.html").is_file():
    raise FileNotFoundError(
        f"Prebuilt frontend missing at {FRONTEND_DIST / 'index.html'}. "
        "Run .\\scripts\\build_frontend.ps1 first."
    )
if not SEED_GLOSSARY_CSV.is_file():
    raise FileNotFoundError(f"Bundled CS starter glossary missing at {SEED_GLOSSARY_CSV}.")


def _safe_collect_submodules(
    package: str,
    *,
    exclude_prefixes: tuple[str, ...] = (),
) -> list[str]:
    def _filter(name: str) -> bool:
        parts = name.split(".")
        if "tests" in parts or "test" in parts:
            return False
        return not any(name == pref or name.startswith(pref + ".") for pref in exclude_prefixes)

    return collect_submodules(package, filter=_filter)


datas: list[tuple[str, str]] = [
    (str(FRONTEND_DIST), "frontend/dist"),
    (str(SEED_GLOSSARY_CSV), "backend/app/db"),
]
datas += collect_data_files(
    "webview",
    excludes=["*.dll", "*.pyd", "*.pdb", "*.jar", "py.typed"],
)
datas += collect_data_files(
    "pythonnet",
    excludes=["*.dll", "*.xml", "py.typed"],
)
datas += collect_data_files("rapidocr_onnxruntime", excludes=["py.typed"])
datas += collect_data_files("pdfminer", excludes=["py.typed"])
datas += collect_data_files("docx", excludes=["py.typed"])
datas += collect_data_files("pptx", excludes=["py.typed"])
datas += collect_data_files("certifi")

for meta_pkg in ("pywebview", "fastapi", "uvicorn", "pydantic"):
    datas += copy_metadata(meta_pkg)

binaries: list[tuple[str, str]] = []
for lib_pkg in (
    "webview",
    "clr_loader",
    "pythonnet",
    "onnxruntime",
    "pymupdf",
    "uharfbuzz",
    "cv2",
    "shapely",
    "lxml",
    "cryptography",
    "pypdfium2",
):
    binaries += collect_dynamic_libs(lib_pkg)

hiddenimports: list[str] = [
    "eval.console",
    "clr",
    "anyio._backends._asyncio",
    "httptools",
    "h11",
    "yaml",
    "cv2",
    "pyclipper",
    "shapely",
    "certifi",
    "charset_normalizer",
    "sqlite3",
    "_sqlite3",
    "python_multipart",
    "multipart",
]

for pkg in (
    "app",
    "uvicorn",
    "webview",
    "clr_loader",
    "pythonnet",
    "rapidocr_onnxruntime",
    "onnxruntime",
    "pymupdf",
    "pdfplumber",
    "pdfminer",
    "uharfbuzz",
    "pylatexenc",
    "docx",
    "pptx",
    "lxml",
    "bs4",
    "markdown_it",
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic_core",
    "fontTools.ttLib",
    "fontTools.subset",
    "fontTools.misc",
    "fontTools.otlLib",
    "fontTools.pens",
    "fontTools.unicodedata",
):
    hiddenimports += _safe_collect_submodules(
        pkg,
        exclude_prefixes=(
            "webview.platforms.cocoa",
            "webview.platforms.gtk",
            "webview.platforms.qt",
            "webview.platforms.android",
            "fontTools.varLib.plot",
            "onnxruntime.backend",
            "onnxruntime.quantization",
            "onnxruntime.transformers",
            "onnxruntime.tools",
        ),
    )

excludes = [
    "pytest",
    "_pytest",
    "ruff",
    "tkinter",
    "_tkinter",
    "tcl",
    "tk",
    "matplotlib",
    "scipy",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "gi",
]

icon_candidate = SPEC_DIR / "icon.ico"
exe_icon = str(icon_candidate) if icon_candidate.is_file() else None

a = Analysis(
    [str(LAUNCHER_SCRIPT)],
    pathex=[str(REPO_ROOT), str(BACKEND_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PaperTranslator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=exe_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PaperTranslator",
)
