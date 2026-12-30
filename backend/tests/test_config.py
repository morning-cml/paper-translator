"""Unit tests for layered AppConfig resolution (#23) and atomic persistence (#33)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.config import (
    DEEPSEEK_LOCKED_MODEL,
    PROVIDER_DEFAULTS,
    AppConfig,
    load_config,
    resolve_deepseek_flash_pricing,
    save_config_db,
    save_config_json,
)
from app.db.database import WorkbenchDB


def test_empty_persisted_json_values_never_overwrite_env_vars(tmp_path: Path) -> None:
    """V1 regression #23: empty strings in config.json must never clobber env vars or defaults."""
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "provider": "openai",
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
        "OPENAI_API_KEY": "sk-from-env-secret",
        "OPENAI_MODEL": "gpt-4.1",
        "OPENAI_BASE_URL": "https://env.openai.example/v1",
    }

    cfg = load_config(config_path=cfg_file, env=env)
    assert cfg.provider == "openai"
    assert cfg.api_key == "sk-from-env-secret"
    assert cfg.model == "gpt-4.1"
    assert cfg.base_url == "https://env.openai.example/v1"
    # Valid falsy non-string values (0.0, False) MUST still override defaults
    assert cfg.temperature == 0.0
    assert cfg.thinking is False


def test_empty_persisted_db_values_never_overwrite_json_or_env(tmp_path: Path) -> None:
    """V1 regression #23 across DB + JSON + env layers."""
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "provider": "openai",
                "api_key": "sk-json",
                "model": "gpt-4o",
                "batch_size": 12,
            }
        ),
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
            env={"OPENAI_API_KEY": "sk-env", "OPENAI_BASE_URL": "https://env.api/v1"},
        )

    assert cfg.api_key == "sk-json"
    assert cfg.base_url == "https://env.api/v1"
    assert cfg.model == "gpt-4o"
    assert cfg.batch_size == 16


def test_layered_precedence_explicit_over_db_over_json_over_env(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "provider": "openai",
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
            explicit={"provider": "openai", "model": "model-explicit", "proxy": ""},
            db=db,
            config_path=cfg_file,
            env={
                "OPENAI_API_KEY": "sk-env",
                "OPENAI_MODEL": "model-env",
                "OPENAI_BASE_URL": "https://env.example/v1",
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
    # DeepSeek CNY pricing must NEVER bleed into OpenAI
    assert switched.price_currency == "USD"
    assert switched.price_per_million_input == 0.0
    assert switched.price_per_million_output == 0.0


def test_deepseek_model_locked_to_flash_and_migrates_legacy_chat(tmp_path: Path) -> None:
    """DeepSeek is strictly locked to `deepseek-flash`; legacy `deepseek-chat` auto-migrates."""
    assert PROVIDER_DEFAULTS["deepseek"]["model"] == DEEPSEEK_LOCKED_MODEL
    assert PROVIDER_DEFAULTS["deepseek"]["locked_model"] is True
    assert PROVIDER_DEFAULTS["deepseek"]["models"] == ["deepseek-flash"]
    for prov_name, spec in PROVIDER_DEFAULTS.items():
        assert "deepseek-chat" not in spec["models"]
        if prov_name != "deepseek":
            assert spec["locked_model"] is False
            assert len(spec["models"]) >= 3

    # Legacy config.json containing obsolete deepseek-chat & 0.0 USD prices auto-migrates
    legacy_file = tmp_path / "legacy_config.json"
    legacy_file.write_text(
        json.dumps(
            {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "api_key": "sk-legacy",
                "price_per_million_input": 0.0,
                "price_per_million_output": 0.0,
                "price_currency": "USD",
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(
        config_path=legacy_file,
        env={"DEEPSEEK_MODEL": "deepseek-pro"},
        explicit={"model": "deepseek-reasoner"},
    )
    assert cfg.provider == "deepseek"
    assert cfg.model == "deepseek-flash"
    assert cfg.price_manual_override is False
    assert cfg.price_currency == "CNY"
    assert cfg.price_per_million_input in {1.0, 2.0}
    assert cfg.price_per_million_output in {4.0, 8.0}
    assert cfg.price_per_million_cached_input in {0.02, 0.04}


def test_deepseek_dynamic_beijing_time_pricing_schedule_and_fallback() -> None:
    """Verify exact Beijing-time (UTC+8) peak vs off-peak schedule and graceful fallback."""
    bj = timezone(timedelta(hours=8))
    # 2026-12-28 is Monday
    off_peak_cases = [
        datetime(2026, 12, 28, 0, 30, tzinfo=bj),  # Mon night
        datetime(2026, 12, 28, 8, 59, tzinfo=bj),  # Just before morning peak
        datetime(2026, 12, 28, 12, 0, tzinfo=bj),  # Lunch break start
        datetime(2026, 12, 28, 13, 59, tzinfo=bj),  # Lunch break end
        datetime(2026, 12, 28, 18, 0, tzinfo=bj),  # Evening off-peak start
        datetime(2026, 12, 28, 11, 0, tzinfo=UTC),  # 19:00 UTC+8
        datetime(2026, 12, 26, 10, 0, tzinfo=bj),  # Saturday morning -> off-peak
        datetime(2026, 12, 27, 15, 30, tzinfo=bj),  # Sunday afternoon -> off-peak
    ]
    for dt in off_peak_cases:
        snap = resolve_deepseek_flash_pricing(dt)
        assert snap.period == "off_peak", f"Expected off_peak for {dt}"
        assert snap.input_price == 1.0
        assert snap.output_price == 4.0
        assert snap.cached_input_price == 0.02
        assert snap.currency == "CNY"
        assert snap.concurrency_limit == 2500

    peak_cases = [
        datetime(2026, 12, 28, 9, 0, tzinfo=bj),  # Mon morning peak start
        datetime(2026, 12, 28, 11, 59, tzinfo=bj),  # Mon morning peak end
        datetime(2026, 12, 28, 14, 0, tzinfo=bj),  # Mon afternoon peak start
        datetime(2026, 12, 28, 17, 59, tzinfo=bj),  # Mon afternoon peak end
        datetime(2026, 12, 28, 2, 0, tzinfo=UTC),  # 10:00 UTC+8
        datetime(2026, 12, 25, 15, 0, tzinfo=bj),  # Friday afternoon peak
    ]
    for dt in peak_cases:
        snap = resolve_deepseek_flash_pricing(dt)
        assert snap.period == "peak", f"Expected peak for {dt}"
        assert snap.input_price == 2.0
        assert snap.output_price == 8.0
        assert snap.cached_input_price == 0.04
        assert snap.currency == "CNY"

    # Clock conversion error falls back gracefully to off-peak
    fallback = resolve_deepseek_flash_pricing("not-a-datetime")  # type: ignore[arg-type]
    assert fallback.period == "off_peak"
    assert fallback.input_price == 1.0
    assert fallback.output_price == 4.0
    assert fallback.cached_input_price == 0.02

    # Explicit manual override is honored on AppConfig
    manual_cfg = AppConfig(
        provider="deepseek",
        price_manual_override=True,
        price_per_million_input=1.75,
        price_per_million_output=6.5,
    )
    eff_manual = manual_cfg.resolve_effective_pricing(datetime(2026, 12, 28, 10, 0, tzinfo=bj))
    assert eff_manual["pricing_auto"] is False
    assert eff_manual["price_per_million_input"] == 1.75
    assert eff_manual["price_per_million_output"] == 6.5
    assert eff_manual["price_currency"] == "CNY"
