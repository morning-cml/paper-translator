"""Tests for portable environment scripts, isolation guards, diagnostics, and built-in assets."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from app.api.security import AUTH_HEADER_NAME
from app.config import BUILTIN_CS_GLOSSARY_CSV, resolve_default_glossary_csv
from app.db.database import WorkbenchDB
from app.db.glossary import GlossaryStore
from app.main import create_app
from app.tracks.pdf.fonts import FontFallbackEngine
from app.tracks.pdf.layout import DocLayoutYOLODetector, resolve_yolo_model_path
from scripts import diagnose as diagnose_mod
from scripts import probe_env as probe_mod
from scripts.probe_env import (
    _check_python_isolation,
    _version_sort_key,
    collect_probe_report,
    format_probe_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_python_isolation_classifier_rejects_msys2_and_conda_base() -> None:
    msys = _check_python_isolation(r"C:\msys64\mingw64\bin\python.exe")
    assert msys["is_msys2"] is True
    assert msys["ok"] is False

    base = _check_python_isolation(r"D:\miniconda3\python.exe")
    assert base["is_conda_base"] is True
    assert base["ok"] is False

    mforge = _check_python_isolation(r"C:\miniforge3\python.exe")
    assert mforge["is_conda_base"] is True
    assert mforge["ok"] is False

    sys_py = _check_python_isolation(
        r"C:\Users\alice\AppData\Local\Programs\Python\Python311\python.exe"
    )
    assert sys_py["in_expected_env"] is False
    assert sys_py["ok"] is False

    foreign_venv = _check_python_isolation(r"C:\other-project\.venv\Scripts\python.exe")
    assert foreign_venv["in_project_venv"] is False
    assert foreign_venv["ok"] is False

    good_conda = _check_python_isolation(r"D:\miniconda3\envs\paper-workbench\python.exe")
    assert good_conda["in_expected_env"] is True
    assert good_conda["in_conda_env"] is True
    assert good_conda["env_kind"] == "conda"
    assert good_conda["is_msys2"] is False
    assert good_conda["is_conda_base"] is False
    assert good_conda["ok"] is True

    good_venv = _check_python_isolation(
        str(_REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
        repo_root=_REPO_ROOT,
    )
    assert good_venv["in_expected_env"] is True
    assert good_venv["in_project_venv"] is True
    assert good_venv["env_kind"] == "venv"
    assert good_venv["is_msys2"] is False
    assert good_venv["is_conda_base"] is False
    assert good_venv["ok"] is True

    # Numeric version sorting ensures 159.x sorts above 99.x
    assert sorted(["99.0.0.1", "159.0.4402.78"], key=_version_sort_key, reverse=True) == [
        "159.0.4402.78",
        "99.0.0.1",
    ]

    # Missing module via `python -m <missing>` must NOT false-positive when require_zero=True
    assert (
        probe_mod._run_version(
            [sys.executable, "-m", "nonexistent_tool_xyz_123", "--version"],
            require_zero=True,
        )
        is None
    )


def test_probe_env_report_is_m0_ready_and_gbk_safe() -> None:
    report = collect_probe_report()
    assert report["python"]["ok"] is True
    assert report["sqlite"]["fts5_enabled"] is True
    assert report["m0_ready"] is True

    formatted = format_probe_report(report)
    # Must encode cleanly under Windows cp936/GBK with zero exceptions
    formatted.encode("gbk", errors="strict")
    assert "[OK]" in formatted
    for forbidden in ("✔", "✘", "✓"):
        assert forbidden not in formatted


def test_powershell_launcher_refuses_msys2_and_conda_base(tmp_path: Path) -> None:
    pwsh = shutil.which("powershell.exe") or shutil.which("powershell")
    if not pwsh:
        return
    launcher = _REPO_ROOT / "scripts" / "run_python.ps1"
    assert launcher.is_file()

    for bad_python in (
        r"C:\msys64\mingw64\bin\python.exe",
        r"D:\miniconda3\python.exe",
        "D:/miniconda3/python.exe",
        r"C:\Users\test\AppData\Local\Programs\Python\Python311\python.exe",
        r"D:\miniconda3\envs\other-env\python.exe",
        str(tmp_path / "foreign_proj" / ".venv" / "Scripts" / "python.exe"),
    ):
        env = os.environ.copy()
        env["PAPER_WORKBENCH_PYTHON"] = bad_python
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher), "-V"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        assert proc.returncode == 2, f"Expected refusal for {bad_python}, got {proc.returncode}"
        assert "[FAIL]" in proc.stderr

    # Launcher preserves caller cwd (including paths with spaces) and works with PYTHONUTF8=0
    spaced_dir = tmp_path / "dir with spaces"
    spaced_dir.mkdir()
    env_clean = os.environ.copy()
    env_clean.pop("PAPER_WORKBENCH_PYTHON", None)
    env_clean["PYTHONUTF8"] = "0"
    env_clean["PYTHONIOENCODING"] = "gbk"
    proc_cwd = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(launcher),
            "-c",
            "import os, sys; print(os.getcwd()); print(sys.executable)",
        ],
        cwd=str(spaced_dir),
        capture_output=True,
        text=True,
        encoding="gbk",
        errors="replace",
        env=env_clean,
        check=False,
    )
    assert proc_cwd.returncode == 0, proc_cwd.stderr
    lines = [ln.strip() for ln in proc_cwd.stdout.splitlines() if ln.strip()]
    assert Path(lines[0]).resolve() == spaced_dir.resolve()
    assert "paper-workbench" in lines[1].lower() or ".venv" in lines[1].lower()


def test_powershell_launcher_accepts_project_local_venv(tmp_path: Path) -> None:
    pwsh = shutil.which("powershell.exe") or shutil.which("powershell")
    if not pwsh:
        return

    fake_repo = tmp_path / "portable_repo"
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "backend").mkdir(parents=True)
    copied_launcher = fake_repo / "scripts" / "run_python.ps1"
    shutil.copy2(_REPO_ROOT / "scripts" / "run_python.ps1", copied_launcher)

    venv_dir = fake_repo / ".venv"
    venv_proc = subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert venv_proc.returncode == 0, venv_proc.stderr
    venv_py = venv_dir / "Scripts" / "python.exe"
    assert venv_py.is_file()

    # Auto-discovery prefers project-local `.venv` even without PAPER_WORKBENCH_PYTHON
    env_auto = os.environ.copy()
    env_auto.pop("PAPER_WORKBENCH_PYTHON", None)
    proc = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(copied_launcher),
            "-c",
            "import sys; print(sys.executable)",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env_auto,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_exe = proc.stdout.strip().splitlines()[-1].strip()
    assert Path(out_exe).resolve() == venv_py.resolve()

    # Defense-in-depth: a `.venv` whose pyvenv.cfg points to MSYS2 is rejected by
    # run_python.ps1, probe_env.py, AND setup.ps1!
    pyvenv_cfg = venv_dir / "pyvenv.cfg"
    pyvenv_cfg.write_text("home = C:\\msys64\\mingw64\\bin\n", encoding="utf-8")

    probe_msys = _check_python_isolation(str(venv_py), repo_root=fake_repo)
    assert probe_msys["is_msys2"] is True
    assert probe_msys["ok"] is False

    proc_msys_venv = subprocess.run(
        [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(copied_launcher), "-V"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env_auto,
        check=False,
    )
    assert proc_msys_venv.returncode == 2
    assert "[FAIL]" in proc_msys_venv.stderr

    # setup.ps1 must also refuse an existing MSYS2-backed `.venv`
    shutil.copy2(_REPO_ROOT / "scripts" / "setup.ps1", fake_repo / "scripts" / "setup.ps1")
    shutil.copy2(
        _REPO_ROOT / "backend" / "pyproject.toml",
        fake_repo / "backend" / "pyproject.toml",
    )
    (fake_repo / "frontend" / "dist").mkdir(parents=True)
    (fake_repo / "frontend" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    proc_setup_msys_venv = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(fake_repo / "scripts" / "setup.ps1"),
            "-CheckOnly",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env_auto,
        check=False,
    )
    assert proc_setup_msys_venv.returncode == 2
    assert "[FAIL]" in proc_setup_msys_venv.stderr

    # Re-create clean pyvenv.cfg and verify relative PAPER_WORKBENCH_PYTHON after Set-Location
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", "--clear", str(venv_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    proc_rel = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            (
                f"Set-Location -LiteralPath '{fake_repo}'; "
                "$env:PAPER_WORKBENCH_PYTHON = '.\\.venv\\Scripts\\python.exe'; "
                "& '.\\scripts\\run_python.ps1' -V; exit $LASTEXITCODE"
            ),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc_rel.returncode == 0, proc_rel.stderr

    # Non-`\envs\` custom CONDA_PREFIX leaf named `paper-workbench` must not crash fallback
    fake_repo_conda = tmp_path / "conda_fallback_repo"
    (fake_repo_conda / "scripts").mkdir(parents=True)
    (fake_repo_conda / "backend").mkdir(parents=True)
    shutil.copy2(
        _REPO_ROOT / "scripts" / "run_python.ps1",
        fake_repo_conda / "scripts" / "run_python.ps1",
    )
    bogus_prefix = tmp_path / "custom_prefix" / "paper-workbench"
    bogus_prefix.mkdir(parents=True)
    (bogus_prefix / "python.exe").write_bytes(b"")
    env_bogus = env_auto.copy()
    env_bogus["CONDA_PREFIX"] = str(bogus_prefix)
    proc_conda_fb = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(fake_repo_conda / "scripts" / "run_python.ps1"),
            "-V",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env_bogus,
        check=False,
    )
    assert proc_conda_fb.returncode == 0, proc_conda_fb.stderr


def test_setup_ps1_checkonly_dryrun_and_guards() -> None:
    pwsh = shutil.which("powershell.exe") or shutil.which("powershell")
    if not pwsh:
        return
    setup_script = _REPO_ROOT / "scripts" / "setup.ps1"
    assert setup_script.is_file()

    env = os.environ.copy()
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "gbk"

    # 1. -CheckOnly succeeds without modifying anything and is GBK-safe
    p_check = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(setup_script),
            "-CheckOnly",
        ],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    out_check = p_check.stdout.decode("gbk", errors="strict")
    err_check = p_check.stderr.decode("gbk", errors="replace")
    assert p_check.returncode == 0, f"setup.ps1 -CheckOnly failed:\n{out_check}\n{err_check}"
    assert "CHECK-ONLY" in out_check
    assert "[DRY-RUN]" in out_check

    # 2. -UseVenv -DryRun -Dev plans `.venv` without creating `<repo>/.venv`
    had_venv_before = (_REPO_ROOT / ".venv").exists()
    p_venv = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(setup_script),
            "-UseVenv",
            "-DryRun",
            "-Dev",
        ],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    out_venv = p_venv.stdout.decode("gbk", errors="strict")
    err_venv = p_venv.stderr.decode("gbk", errors="replace")
    assert p_venv.returncode == 0, f"setup.ps1 -UseVenv -DryRun failed:\n{out_venv}\n{err_venv}"
    assert "[dev]" in out_venv
    assert (_REPO_ROOT / ".venv").exists() == had_venv_before

    # 3. Conflicting flags -UseVenv -UseConda rejected
    p_conflict = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(setup_script),
            "-UseVenv",
            "-UseConda",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert p_conflict.returncode == 2
    assert "[FAIL]" in p_conflict.stderr

    # 4. MSYS2 -PythonPath explicitly refused BOTH with and without -UseVenv
    for extra_flags in (["-UseVenv"], []):
        p_msys = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(setup_script),
                *extra_flags,
                "-DryRun",
                "-PythonPath",
                r"C:\msys64\mingw64\bin\python.exe",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert p_msys.returncode == 2, f"Expected exit 2 for flags={extra_flags}"
        assert "[FAIL]" in p_msys.stderr

    # 5. Conflicting -UseConda and -PythonPath rejected
    p_conda_py = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(setup_script),
            "-UseConda",
            "-DryRun",
            "-PythonPath",
            sys.executable,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert p_conda_py.returncode == 2
    assert "[FAIL]" in p_conda_py.stderr


def test_package_local_quickstart_has_no_control_chars(tmp_path: Path) -> None:
    """Guard against PowerShell double-quoted here-string backtick escaping (`f/`b)."""
    pwsh = shutil.which("powershell.exe") or shutil.which("powershell")
    if not pwsh or not (_REPO_ROOT / "frontend" / "dist" / "index.html").is_file():
        return
    pkg_script = _REPO_ROOT / "scripts" / "package_local.ps1"
    out_dir = tmp_path / "bundle [test]"
    proc = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(pkg_script),
            "-OutputDir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    qs_path = out_dir / "RELEASE_QUICKSTART.txt"
    assert qs_path.is_file()
    qs_text = qs_path.read_text(encoding="utf-8")
    assert "\x0c" not in qs_text
    assert "\x08" not in qs_text
    assert "`frontend/dist/`" in qs_text
    assert "`backend/app/db/seed_cs_terms.csv`" in qs_text
    assert "`.\\scripts\\run_workbench.ps1 --browser`" in qs_text
    qs_text.encode("gbk", errors="strict")


def test_portable_probe_and_diagnose_without_legacy_repo(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PAPER_TRANSLATOR_LEGACY_REPO"] = str(tmp_path / "nonexistent_legacy_repo")
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "gbk"

    p_probe = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "probe_env.py")],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert p_probe.returncode == 0
    probe_txt = p_probe.stdout.decode("gbk", errors="strict")
    assert "[INFO] optional (legacy v1 repo not present" in probe_txt

    p_diag = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "diagnose.py"), "--json", "--skip-live-test"],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert p_diag.returncode == 0
    diag_data = json.loads(p_diag.stdout.decode("gbk", errors="strict"))
    assert diag_data["overall_ok"] is True
    assert diag_data["fail_count"] == 0
    assert diag_data["warn_count"] == 0
    by_id = {c["id"]: c for c in diag_data["checks"]}
    assert by_id["legacy_assets_readonly"]["status"] == "info"
    assert by_id["legacy_assets_readonly"]["detail"]["builtin_glossary_exists"] is True


def test_diagnose_optional_texlive_and_prebuilt_frontend_without_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing TeX Live is reported as friendly `[INFO]` (not fail) because Track B & C work
    monkeypatch.setattr(diagnose_mod, "discover_texlive_bin", lambda: None)
    monkeypatch.setattr(diagnose_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(probe_mod.shutil, "which", lambda _name: None)

    tex_chk = diagnose_mod._check_tex_macros()
    assert tex_chk["status"] == "info"
    assert "Track A" in tex_chk["summary"]
    assert "Track B" in tex_chk["summary"]

    # Missing Node.js still passes `[OK]` when prebuilt `frontend/dist/index.html` exists
    monkeypatch.setattr(diagnose_mod, "discover_node_dir", lambda: None)
    if (_REPO_ROOT / "frontend" / "dist" / "index.html").is_file():
        fe_chk = diagnose_mod._check_frontend_node()
        assert fe_chk["status"] == "ok"
        assert "prebuilt" in fe_chk["summary"].lower()


@pytest.mark.asyncio
async def test_builtin_cs_glossary_and_fallbacks_without_legacy_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PAPER_TRANSLATOR_LEGACY_REPO", str(tmp_path / "missing_legacy"))
    monkeypatch.delenv("PAPER_TRANSLATOR_YOLO_MODEL", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_FONT_DIR", raising=False)

    # 1. Built-in CS starter glossary CSV exists and is cleanly deduplicated (183 unique terms)
    assert BUILTIN_CS_GLOSSARY_CSV.is_file()
    assert resolve_default_glossary_csv() == BUILTIN_CS_GLOSSARY_CSV

    with WorkbenchDB(tmp_path / "builtin_glossary.db") as db:
        rep = GlossaryStore(db).import_csv_readonly(
            BUILTIN_CS_GLOSSARY_CSV,
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        assert rep.total_rows == 183
        assert rep.unique_terms == 183
        assert rep.inserted == 183
        assert rep.skipped_duplicates == 0

    # 2. Fonts & layout degrade gracefully with zero errors when legacy repo is absent
    engine = FontFallbackEngine(cache_dir=tmp_path / "font_cache")
    assert len(engine.available_font_keys) >= 6
    for _label, (lang, sample) in diagnose_mod.MULTISCRIPT_PROBES.items():
        assert engine.check_zero_tofu(sample, target_lang=lang) == []

    local_yolo = _REPO_ROOT / "data" / "models" / "doclayout_yolo_docstructbench_imgsz1024.onnx"
    if not local_yolo.is_file():
        assert resolve_yolo_model_path() is None
        detector = DocLayoutYOLODetector()
        assert detector.available is False
        assert detector.error is None

    # 3. FastAPI `/api/glossary/import-legacy` works out-of-the-box via bundled seed CSV
    #    AND still enforces PathWhitelist against unwhitelisted paths!
    port = 8781
    token = "test-builtin-glossary-token-256bit"
    app = create_app(
        data_dir=tmp_path / "wb_data",
        auth_token=token,
        port=port,
        start_worker=False,
    )
    headers = {"Host": f"127.0.0.1:{port}", AUTH_HEADER_NAME: token}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}"
        ) as client:
            r_ok = await client.post(
                "/api/glossary/import-legacy",
                json={"source_lang": "en", "target_lang": "zh", "domain": "computer_science"},
                headers=headers,
            )
            assert r_ok.status_code == 200, r_ok.text
            assert r_ok.json()["report"]["unique_terms"] == 183
            assert r_ok.json()["report"]["inserted"] == 183

            # Security check: unwhitelisted custom path MUST still be blocked with 403
            rogue_csv = tmp_path / "outside.csv"
            rogue_csv.write_text("en,zh,note\nfoo,bar,\n", encoding="utf-8")
            app.state.db.save_config_dict({"legacy_glossary_csv": str(rogue_csv)})
            r_forbid = await client.post(
                "/api/glossary/import-legacy",
                json={"source_lang": "en", "target_lang": "zh", "domain": "computer_science"},
                headers=headers,
            )
            assert r_forbid.status_code == 403
