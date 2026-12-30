"""Unit tests for frozen/source runtime path isolation and console-less GUI mode safety."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import httpx
import pytest

from app import config as config_mod
from app import runtime_paths as rp
from app.api.security import AUTH_HEADER_NAME
from app.main import create_app
from app.tracks.pdf.fonts import FontFallbackEngine, get_default_font_engine
from app.tracks.pdf.layout import MODEL_FILENAME, resolve_yolo_model_path
from desktop import launcher as launcher_mod
from eval.console import encode_for_stream, safe_print, set_log_sink

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_source_mode_paths_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_DATA_DIR", raising=False)

    assert rp.is_frozen() is False
    assert rp.is_portable_mode() is False
    assert rp.bundle_root() == _REPO_ROOT.resolve()
    assert rp.user_data_dir() == (_REPO_ROOT / "data").resolve()
    assert rp.frontend_dist_dir() == (_REPO_ROOT / "frontend" / "dist").resolve()
    assert rp.builtin_cs_glossary_csv().is_file()
    assert rp.default_db_path() == (_REPO_ROOT / "data" / "workbench.db").resolve()
    assert rp.default_config_path() == (_REPO_ROOT / "data" / "config.json").resolve()
    assert rp.default_font_dir() == (_REPO_ROOT / "data" / "fonts").resolve()
    assert rp.default_font_cache_dir() == (_REPO_ROOT / "data" / "font_cache").resolve()
    assert rp.default_models_dir() == (_REPO_ROOT / "data" / "models").resolve()
    assert rp.default_log_file() == (_REPO_ROOT / "data" / "logs" / "workbench.log").resolve()

    # PAPER_TRANSLATOR_DATA_DIR overrides all writable default paths dynamically
    custom_data = tmp_path / "custom_data"
    monkeypatch.setenv("PAPER_TRANSLATOR_DATA_DIR", str(custom_data))
    assert rp.user_data_dir() == custom_data.resolve()
    assert rp.default_db_path() == (custom_data / "workbench.db").resolve()
    assert rp.default_font_cache_dir() == (custom_data / "font_cache").resolve()
    assert rp.default_models_dir() == (custom_data / "models").resolve()
    assert config_mod.AppConfig().db_path == str((custom_data / "workbench.db").resolve())


def test_frozen_mode_separates_readonly_bundle_from_localappdata_and_portable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_dir = tmp_path / "ProgramFiles" / "PaperTranslator"
    meipass_dir = install_dir / "_internal"
    (meipass_dir / "frontend" / "dist").mkdir(parents=True)
    (meipass_dir / "frontend" / "dist" / "index.html").write_text(
        "<html>ok</html>", encoding="utf-8"
    )
    (meipass_dir / "backend" / "app" / "db").mkdir(parents=True)
    bundled_csv = meipass_dir / "backend" / "app" / "db" / "seed_cs_terms.csv"
    bundled_csv.write_text("en,zh,note\nattention,注意力,\n", encoding="utf-8")

    # Even if a sibling `Translation` folder exists next to `_internal`, frozen mode must ignore it
    (install_dir / "Translation").mkdir(parents=True)

    fake_exe = install_dir / "PaperTranslator.exe"
    fake_exe.write_bytes(b"")
    local_appdata = tmp_path / "LocalAppData"
    local_appdata.mkdir()

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    monkeypatch.delenv("PAPER_TRANSLATOR_DATA_DIR", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_LEGACY_REPO", raising=False)

    # 1. Default frozen mode writes to %LOCALAPPDATA%\PaperTranslator, NEVER _MEIPASS / install_dir
    assert rp.is_frozen() is True
    assert rp.is_portable_mode() is False
    assert rp.bundle_root() == meipass_dir.resolve()
    assert rp.executable_dir() == install_dir.resolve()
    assert rp.user_data_dir() == (local_appdata / "PaperTranslator").resolve()
    assert rp.frontend_dist_dir() == (meipass_dir / "frontend" / "dist").resolve()
    assert rp.builtin_cs_glossary_csv() == bundled_csv.resolve()
    assert config_mod.discover_legacy_repo_root() is None
    assert config_mod.resolve_default_glossary_csv() == bundled_csv.resolve()

    # 2. Portable mode (`portable.flag` beside `.exe`) redirects writes to `<exe_dir>/data`
    portable_flag = install_dir / "portable.flag"
    portable_flag.write_text("", encoding="utf-8")
    assert rp.is_portable_mode() is True
    assert rp.user_data_dir() == (install_dir / "data").resolve()

    # 3. Explicit PAPER_TRANSLATOR_DATA_DIR takes highest precedence even over portable.flag
    env_override = tmp_path / "env_override_data"
    monkeypatch.setenv("PAPER_TRANSLATOR_DATA_DIR", str(env_override))
    assert rp.user_data_dir() == env_override.resolve()


def test_frozen_fonts_and_layout_never_write_into_meipass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Shallow _MEIPASS layout guards against any stale `parents[4]` assumptions
    install_dir = tmp_path / "app"
    meipass_dir = install_dir / "_internal"
    meipass_dir.mkdir(parents=True)
    fake_exe = install_dir / "PaperTranslator.exe"
    fake_exe.write_bytes(b"")
    local_appdata = tmp_path / "LocalAppData"
    local_appdata.mkdir()

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    monkeypatch.delenv("PAPER_TRANSLATOR_DATA_DIR", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_LEGACY_REPO", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_YOLO_MODEL", raising=False)
    monkeypatch.delenv("PAPER_TRANSLATOR_FONT_DIR", raising=False)

    before_install_files = list(install_dir.rglob("*"))

    # FontFallbackEngine must point cache_dir to writable user_data_dir, NEVER _MEIPASS
    engine = FontFallbackEngine()
    expected_cache = (local_appdata / "PaperTranslator" / "font_cache").resolve()
    assert engine._cache_dir == expected_cache
    assert list(install_dir.rglob("*")) == before_install_files

    # Explicit cache_dir=None must still disable disk caching cleanly
    no_cache_engine = FontFallbackEngine(cache_dir=None)
    assert no_cache_engine._cache_dir is None

    # Layout model lookup uses user_data_dir()/models without crashing
    assert resolve_yolo_model_path() is None
    user_model = local_appdata / "PaperTranslator" / "models" / MODEL_FILENAME
    user_model.parent.mkdir(parents=True, exist_ok=True)
    user_model.write_bytes(b"onnx-placeholder")
    assert resolve_yolo_model_path() == user_model.resolve()


def test_console_safe_print_handles_none_streams_and_log_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    set_log_sink(captured.append)
    try:
        assert encode_for_stream("Hello ✔ 中文", stream=None) == "Hello ✔ 中文"
        safe_print("[OK] line one ✔")
        safe_print("[ERR] line two", stream=sys.stderr)
    finally:
        set_log_sink(None)

    assert captured == ["[OK] line one ✔", "[ERR] line two"]


def test_windowed_mode_server_and_check_cli_succeed_with_none_stdio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify uvicorn and launcher `--check` never crash when sys.stdout/stderr are None."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    # 1. Direct LocalServerRunner with None stdout/stderr (guards uvicorn isatty() crash)
    runner = launcher_mod.LocalServerRunner(
        data_dir=tmp_path / "srv_data",
        preferred_port=0,
    )
    runner.start(ready_timeout=15.0)
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            resp = client.get(f"{runner.base_url}/api/health")
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["status"] == "ok"
            assert payload["version"] == "2.0.0"
    finally:
        runner.stop()

    # 2. launcher.main(["--check"]) under console=False logs cleanly to workbench.log & exits 0
    check_data_dir = tmp_path / "check_data"
    monkeypatch.delenv("PAPER_TRANSLATOR_DATA_DIR", raising=False)
    exit_code = launcher_mod.main(
        ["--check", "--port", "0", "--data-dir", str(check_data_dir)]
    )
    assert exit_code == 0
    # Restores None streams and PAPER_TRANSLATOR_DATA_DIR cleanly
    assert sys.stdout is None
    assert sys.stderr is None
    assert os.environ.get("PAPER_TRANSLATOR_DATA_DIR") is None

    log_file = check_data_dir / "logs" / "workbench.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "[OK] Security gates" in log_text
    assert "[OK] Server shut down cleanly" in log_text
    # Guard against duplicate logging via both _LOG_SINK and _LogBackedStream
    assert log_text.count("[OK] Security gates") == 1
    assert "paper_translator.stdout: [OK] Security gates" not in log_text


def test_rotating_file_log_redacts_tokens_and_avoids_duplicates(tmp_path: Path) -> None:
    """Live workbench tokens and bootstrap URLs must never be persisted in plaintext logs."""
    log_file = tmp_path / "logs" / "workbench.log"
    handler = launcher_mod._setup_rotating_file_log(log_file)
    assert handler is not None
    log_stream = launcher_mod._LogBackedStream(
        logging.getLogger("paper_translator.stdout"), logging.INFO
    )
    secret = "super_secret_256bit_token_value_12345"
    try:
        safe_print(f"[INFO] Startup token (X-Workbench-Token): {secret}", stream=log_stream)
        safe_print(
            f"[INFO] Headless mode active. Bootstrap URL: http://127.0.0.1:8765/auth/bootstrap?token={secret}",
            stream=log_stream,
        )
    finally:
        launcher_mod._teardown_rotating_file_log(handler)

    text = log_file.read_text(encoding="utf-8")
    assert secret not in text
    assert "[REDACTED]" in text
    assert text.count("Startup token (X-Workbench-Token):") == 1
    assert text.count("Bootstrap URL:") == 1


def test_default_font_engine_tracks_data_dir_override_and_create_app_loads_data_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing PAPER_TRANSLATOR_DATA_DIR re-keys global font engine & loads data config.json."""
    dir_a = tmp_path / "data_a"
    dir_b = tmp_path / "data_b"
    dir_a.mkdir()
    dir_b.mkdir()

    monkeypatch.setenv("PAPER_TRANSLATOR_DATA_DIR", str(dir_a))
    eng_a = get_default_font_engine()
    assert eng_a._cache_dir == (dir_a / "font_cache").resolve()

    monkeypatch.setenv("PAPER_TRANSLATOR_DATA_DIR", str(dir_b))
    eng_b = get_default_font_engine()
    assert eng_b is not eng_a
    assert eng_b._cache_dir == (dir_b / "font_cache").resolve()

    # create_app(data_dir=...) must load `<data_dir>/config.json` by default
    (dir_b / "config.json").write_text(
        json.dumps({"provider": "openai", "model": "gpt-4o-mini"}),
        encoding="utf-8",
    )
    app = create_app(data_dir=dir_b, port=8791, start_worker=False)
    try:
        eff = app.state.workbench.load_effective_config()
        assert eff.provider == "openai"
        assert eff.model == "gpt-4o-mini"
    finally:
        app.state.db.close()


@pytest.mark.asyncio
async def test_import_legacy_glossary_recovers_from_moved_bundled_seed_path(
    tmp_path: Path,
) -> None:
    """If DB holds a stale moved `_internal/.../seed_cs_terms.csv`, fallback to current bundle."""
    port = 8792
    token = "test-moved-seed-token-256bit"
    app = create_app(
        data_dir=tmp_path / "moved_data",
        auth_token=token,
        port=port,
        start_worker=False,
    )
    headers = {"Host": f"127.0.0.1:{port}", AUTH_HEADER_NAME: token}
    stale_seed = (
        tmp_path / "old_install" / "_internal" / "backend" / "app" / "db" / "seed_cs_terms.csv"
    )
    app.state.db.save_config_dict({"legacy_glossary_csv": str(stale_seed)})

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}"
        ) as client:
            resp = await client.post(
                "/api/glossary/import-legacy",
                json={"source_lang": "en", "target_lang": "zh", "domain": "computer_science"},
                headers=headers,
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["report"]["unique_terms"] == 183


def test_packaging_files_utf8_bom_and_inno_setup_invariants() -> None:
    """Guard static invariants on PyInstaller spec, Inno Setup script, Chinese overlay, and CI."""
    spec_path = _REPO_ROOT / "desktop" / "paper_translator.spec"
    iss_path = _REPO_ROOT / "desktop" / "installer.iss"
    isl_path = _REPO_ROOT / "desktop" / "languages" / "ChineseSimplified.isl"
    build_ps1 = _REPO_ROOT / "scripts" / "build_exe.ps1"
    workflow_yml = _REPO_ROOT / ".github" / "workflows" / "release.yml"

    for p in (spec_path, iss_path, isl_path, build_ps1, workflow_yml):
        assert p.is_file(), f"Missing packaging asset: {p}"

    # Inno Setup 6 Unicode `.iss` / `.isl` files with Chinese text MUST start with UTF-8 BOM
    assert iss_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert isl_path.read_bytes().startswith(b"\xef\xbb\xbf")

    iss_text = iss_path.read_text(encoding="utf-8-sig")
    assert "PrivilegesRequired=lowest" in iss_text
    assert "PrivilegesRequiredOverridesAllowed=dialog" in iss_text
    assert "OutputBaseFilename=PaperTranslator-{#AppVersion}-Setup" in iss_text
    assert r"languages\ChineseSimplified.isl" in iss_text
    assert r"compiler:Languages\ChineseSimplified.isl" not in iss_text
    # Start Menu shortcuts must target `{group}` so DefaultGroupName & AllowNoIcons work
    assert r'Name: "{group}\{#AppName}"' in iss_text
    assert r'Name: "{autoprograms}\{#AppName}' not in iss_text

    isl_text = isl_path.read_text(encoding="utf-8-sig")
    assert "DiskSpaceGBLabel=" in isl_text
    assert "[gb]" in isl_text
    assert "DiskSpaceGBLabel=至少需要 [mb]" not in isl_text

    # GitHub Actions workflow must NEVER pipe stdin into run_python.ps1 (hangs in PowerShell)
    wf_text = workflow_yml.read_text(encoding="utf-8")
    assert 'run_python.ps1" -' not in wf_text
    assert "run_python.ps1 -" not in wf_text
    assert '"${{ inputs.app_version }}"' not in wf_text

    # PowerShell build script must remain strictly GBK-safe
    build_ps1.read_text(encoding="utf-8").encode("gbk", errors="strict")
