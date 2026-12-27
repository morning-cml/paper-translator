"""Unit tests for layered AppConfig resolution (#23) and atomic persistence (#33)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import AppConfig, load_config, save_config_db, save_config_json
from app.db.database import WorkbenchDB


def test_empty_persisted_json_values_never_overwrite_env_vars(tmp_path: Path) -> None:
    """V1 regression #23: empty strings in config.json must never clobber env vars or defaults."""
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "api_key": "",
                "base_url": "   ",
                "model": "",
                "temperature": 0.0,
                "thinking": False,
                "proxy": "",
            }
        ),
        encoding="utf-8",
    )
    env = {
        "DEEPSEEK_API_KEY": "sk-from-env-secret",
        "DEEPSEEK_MODEL": "deepseek-reasoner",
        "DEEPSEEK_BASE_URL": "https://env.deepseek.example/v1",
    }

    cfg = load_config(config_path=cfg_file, env=env)
    assert cfg.api_key == "sk-from-env-secret"
    assert cfg.model == "deepseek-reasoner"
    assert cfg.base_url == "https://env.deepseek.example/v1"
    # Valid falsy non-string values (0.0, False) MUST still override defaults
    assert cfg.temperature == 0.0
    assert cfg.thinking is False


def test_empty_persisted_db_values_never_overwrite_json_or_env(tmp_path: Path) -> None:
    """V1 regression #23 across DB + JSON + env layers."""
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"api_key": "sk-json", "model": "deepseek-chat", "batch_size": 12}),
        encoding="utf-8",
    )
    with WorkbenchDB(":memory:") as db:
        db.save_config_dict(
            {
                "api_key": "",
                "base_url": "",
                "model": "   ",
                "batch_size": 16,
            }
        )
        cfg = load_config(
            db=db,
            config_path=cfg_file,
            env={"DEEPSEEK_API_KEY": "sk-env", "DEEPSEEK_BASE_URL": "https://env.api/v1"},
        )

    assert cfg.api_key == "sk-json"
    assert cfg.base_url == "https://env.api/v1"
    assert cfg.model == "deepseek-chat"
    assert cfg.batch_size == 16


def test_layered_precedence_explicit_over_db_over_json_over_env(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "api_key": "sk-json",
                "model": "model-json",
                "base_url": "https://json.example/v1",
                "proxy": "http://127.0.0.1:7890",
            }
        ),
        encoding="utf-8",
    )
    with WorkbenchDB(":memory:") as db:
        db.save_config_dict({"model": "model-db", "temperature": 0.4})
        cfg = load_config(
            explicit={"model": "model-explicit", "proxy": ""},
            db=db,
            config_path=cfg_file,
            env={
                "DEEPSEEK_API_KEY": "sk-env",
                "DEEPSEEK_MODEL": "model-env",
                "DEEPSEEK_BASE_URL": "https://env.example/v1",
            },
        )

    assert cfg.model == "model-explicit"
    assert cfg.temperature == 0.4
    assert cfg.api_key == "sk-json"
    assert cfg.base_url == "https://json.example/v1"
    # Non-protected optional string like `proxy` can be explicitly cleared
    assert cfg.proxy == ""


def test_provider_aware_env_and_default_selection() -> None:
    env = {
        "DEEPSEEK_API_KEY": "sk-ds",
        "OPENAI_API_KEY": "sk-openai",
    }
    cfg_openai = load_config(explicit={"provider": "openai"}, env=env)
    assert cfg_openai.provider == "openai"
    assert cfg_openai.api_key == "sk-openai"
    assert cfg_openai.base_url == "https://api.openai.com/v1"
    assert cfg_openai.model == "gpt-4o-mini"

    cfg_ds = load_config(env=env)
    assert cfg_ds.provider == "deepseek"
    assert cfg_ds.api_key == "sk-ds"
    assert cfg_ds.base_url == "https://api.deepseek.com"


def test_legacy_chinese_language_migration_and_redaction() -> None:
    cfg = load_config(
        explicit={
            "source_lang": "英文",
            "target_lang": "简体中文",
            "api_key": "sk-top-secret",
        },
        env={},
    )
    assert cfg.source_lang == "en"
    assert cfg.target_lang == "zh"

    redacted = cfg.redacted_dict()
    assert redacted["api_key"] == "***REDACTED***"
    assert "sk-top-secret" not in json.dumps(redacted)


def test_atomic_json_and_db_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.json"
    cfg = AppConfig(
        provider="openai",
        api_key="sk-secret",
        base_url="https://api.openai.com/v1/",
        model="gpt-4o-mini",
        temperature=0.15,
        refresh_tm_cache=True,
    )
    saved_path = save_config_json(cfg, cfg_path, include_api_key=False)
    assert saved_path == cfg_path
    assert cfg_path.is_file()
    # No leftover `.part` temp files
    assert list(cfg_path.parent.glob("*.part")) == []

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "refresh_tm_cache" not in raw
    assert raw["api_key"] == ""
    assert raw["base_url"] == "https://api.openai.com/v1"

    # Reloading with env key should pick up env because saved api_key was ""
    reloaded = load_config(config_path=cfg_path, env={"OPENAI_API_KEY": "sk-env-openai"})
    assert reloaded.api_key == "sk-env-openai"
    assert reloaded.refresh_tm_cache is False

    # DB persistence round-trip
    with WorkbenchDB(tmp_path / "wb.db") as db:
        save_config_db(cfg, db, include_api_key=True)
        reloaded_db = load_config(db=db, env={})
        assert reloaded_db.api_key == "sk-secret"
        assert reloaded_db.temperature == 0.15


def test_corrupt_json_file_falls_back_gracefully(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    cfg = load_config(config_path=bad_path, env={"DEEPSEEK_API_KEY": "sk-ok"})
    assert cfg.api_key == "sk-ok"

    with pytest.raises(ValueError):
        AppConfig(target_lang="auto")


def test_provider_switch_never_leaks_other_provider_key_or_endpoint(tmp_path: Path) -> None:
    """Switching providers must never leak DEEPSEEK_API_KEY or stale endpoints to OpenAI/Ollama."""
    # Env isolation: OpenAI / Ollama must NOT inherit DEEPSEEK_API_KEY
    cfg_oa = load_config(
        explicit={"provider": "openai"},
        env={"DEEPSEEK_API_KEY": "sk-ds-only"},
    )
    assert cfg_oa.provider == "openai"
    assert cfg_oa.api_key == ""
    assert cfg_oa.base_url == "https://api.openai.com/v1"

    cfg_ollama = load_config(
        explicit={"provider": "ollama"},
        env={"DEEPSEEK_API_KEY": "sk-ds-only", "OPENAI_API_KEY": "sk-oa-only"},
    )
    assert cfg_ollama.provider == "ollama"
    assert cfg_ollama.api_key == ""

    # Persisted JSON isolation: switching provider explicitly skips old provider-bound fields
    # while still inheriting provider-agnostic preferences like batch_size / temperature.
    cfg_path = tmp_path / "deepseek.json"
    save_config_json(
        AppConfig(
            provider="deepseek",
            api_key="sk-ds-saved",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            batch_size=14,
            temperature=0.35,
        ),
        cfg_path,
    )
    switched = load_config(
        config_path=cfg_path,
        explicit={"provider": "openai"},
        env={"OPENAI_API_KEY": "sk-oa-env"},
    )
    assert switched.provider == "openai"
    assert switched.api_key == "sk-oa-env"
    assert switched.base_url == "https://api.openai.com/v1"
    assert switched.model == "gpt-4o-mini"
    assert switched.batch_size == 14
    assert switched.temperature == 0.35
