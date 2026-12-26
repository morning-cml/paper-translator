"""Tests for environment probe isolation checks and GBK-safe output."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from scripts.probe_env import (
    _check_python_isolation,
    _version_sort_key,
    collect_probe_report,
    format_probe_report,
)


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

    good = _check_python_isolation(r"D:\miniconda3\envs\paper-workbench\python.exe")
    assert good["in_expected_env"] is True
    assert good["is_msys2"] is False
    assert good["is_conda_base"] is False

    # Numeric version sorting ensures 159.x sorts above 99.x
    assert sorted(["99.0.0.1", "159.0.4402.78"], key=_version_sort_key, reverse=True) == [
        "159.0.4402.78",
        "99.0.0.1",
    ]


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
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "scripts" / "run_python.ps1"
    assert launcher.is_file()

    for bad_python in (
        r"C:\msys64\mingw64\bin\python.exe",
        r"D:\miniconda3\python.exe",
        "D:/miniconda3/python.exe",
        r"C:\Users\test\AppData\Local\Programs\Python\Python311\python.exe",
        r"D:\miniconda3\envs\other-env\python.exe",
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
    assert "paper-workbench" in lines[1].lower()
