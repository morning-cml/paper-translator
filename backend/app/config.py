"""Layered application configuration with atomic persistence.

Precedence (highest -> lowest):
    1. Explicit overrides (runtime call arguments)
    2. Persisted SQLite DB settings (`app_config` table, when provided)
    3. Persisted JSON config file (`data/config.json`, when present)
    4. Environment variables (`PAPER_TRANSLATOR_*`, provider-specific `*_API_KEY`, etc.)
    5. Built-in defaults

V1 regression guards:
- #23: Empty string values (`""` or whitespace-only) or `None` persisted in JSON/DB
  MUST NEVER overwrite non-empty environment variables or required defaults.
- #33: Config JSON writes are strictly atomic (same-dir `.part` + fsync + `os.replace`).
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .languages import normalize_lang_code
from .runtime_paths import (
    builtin_cs_glossary_csv,
    bundle_root,
    default_config_path,
    default_db_path,
    is_frozen,
)

if TYPE_CHECKING:
    from .db.database import WorkbenchDB

DEFAULT_CONFIG_PATH = default_config_path()
DEFAULT_DB_PATH = default_db_path()
BUILTIN_CS_GLOSSARY_CSV = builtin_cs_glossary_csv()


def discover_legacy_repo_root() -> Path | None:
    """Locate optional read-only legacy v1 repo via env var or sibling `Translation` folder.

    Returns ``None`` when not present (normal for standalone/frozen installations).
    """
    env_override = (os.environ.get("PAPER_TRANSLATOR_LEGACY_REPO") or "").strip()
    if env_override:
        cand = Path(env_override)
        return cand if cand.is_dir() else None
    if is_frozen():
        return None
    sibling = bundle_root().parent / "Translation"
    if sibling.is_dir():
        return sibling
    return None


def resolve_default_glossary_csv() -> Path:
    """Return optional legacy v1 CSV if present, otherwise the bundled CS starter glossary."""
    legacy_root = discover_legacy_repo_root()
    if legacy_root is not None:
        legacy_csv = legacy_root / "app" / "glossary" / "cs_terms.csv"
        if legacy_csv.is_file():
            return legacy_csv
    return builtin_cs_glossary_csv()


DEFAULT_LEGACY_GLOSSARY_CSV = resolve_default_glossary_csv()

DEEPSEEK_LOCKED_MODEL = "deepseek-flash"
DEEPSEEK_CONCURRENCY_LIMIT = 2500
_BEIJING_TZ = timezone(timedelta(hours=8))


class DeepSeekPricingSnapshot(BaseModel):
    """Dynamic Beijing-time (UTC+8) pricing snapshot for `deepseek-flash` (CNY / 1M tokens)."""

    period: Literal["off_peak", "peak"]
    period_label: str
    input_price: float
    output_price: float
    cached_input_price: float
    currency: str = "CNY"
    beijing_time: str
    schedule_note: str
    concurrency_limit: int = DEEPSEEK_CONCURRENCY_LIMIT


def resolve_deepseek_flash_pricing(now: datetime | None = None) -> DeepSeekPricingSnapshot:
    """Resolve current `deepseek-flash` peak/off-peak CNY pricing via Beijing time (UTC+8).

    Official DeepSeek schedule (Beijing time):
    - Peak hours (高峰时段): Mon-Fri 09:00-12:00 and 14:00-18:00
      -> input (cache miss) 2 CNY, input (cache hit) 0.04 CNY, output 8 CNY / 1M tokens
    - Off-peak hours (空闲时段): all other weekday hours & weekends all day
      -> input (cache miss) 1 CNY, input (cache hit) 0.02 CNY, output 4 CNY / 1M tokens

    Falls back to off-peak pricing if clock conversion fails.
    """
    try:
        if now is None:
            bj_now = datetime.now(_BEIJING_TZ)
        elif now.tzinfo is None:
            bj_now = now.replace(tzinfo=_BEIJING_TZ)
        else:
            bj_now = now.astimezone(_BEIJING_TZ)

        is_weekday = bj_now.weekday() < 5
        minute_of_day = bj_now.hour * 60 + bj_now.minute
        in_morning_peak = (9 * 60) <= minute_of_day < (12 * 60)
        in_afternoon_peak = (14 * 60) <= minute_of_day < (18 * 60)
        is_peak = is_weekday and (in_morning_peak or in_afternoon_peak)
        bj_str = bj_now.strftime("%Y-%m-%d %H:%M UTC+8")
    except Exception:
        is_peak = False
        bj_str = "unavailable (fallback: off-peak)"

    if is_peak:
        return DeepSeekPricingSnapshot(
            period="peak",
            period_label="高峰时段",
            input_price=2.0,
            output_price=8.0,
            cached_input_price=0.04,
            currency="CNY",
            beijing_time=bj_str,
            schedule_note="工作日 09:00-12:00 / 14:00-18:00 (北京时间)",
            concurrency_limit=DEEPSEEK_CONCURRENCY_LIMIT,
        )
    return DeepSeekPricingSnapshot(
        period="off_peak",
        period_label="空闲时段",
        input_price=1.0,
        output_price=4.0,
        cached_input_price=0.02,
        currency="CNY",
        beijing_time=bj_str,
        schedule_note="非高峰时段及周末全天 (北京时间)",
        concurrency_limit=DEEPSEEK_CONCURRENCY_LIMIT,
    )


PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": DEEPSEEK_LOCKED_MODEL,
        "models": [DEEPSEEK_LOCKED_MODEL],
        "locked_model": True,
        "allow_custom_model": False,
        "currency": "CNY",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "model_env": "DEEPSEEK_MODEL",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "o3-mini"],
        "locked_model": False,
        "allow_custom_model": True,
        "currency": "USD",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "model_env": "OPENAI_MODEL",
    },
    "kimi": {
        "base_url": "https://api.moonshot.cn/v1",
        "model": "moonshot-v1-8k",
        "models": [
            "moonshot-v1-8k",
            "moonshot-v1-32k",
            "moonshot-v1-128k",
            "kimi-k2-0711-preview",
        ],
        "locked_model": False,
        "allow_custom_model": True,
        "currency": "CNY",
        "api_key_env": "MOONSHOT_API_KEY",
        "base_url_env": "MOONSHOT_BASE_URL",
        "model_env": "MOONSHOT_MODEL",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "models": [
            "qwen-plus",
            "qwen-turbo",
            "qwen-max",
            "qwen-long",
            "qwen2.5-72b-instruct",
        ],
        "locked_model": False,
        "allow_custom_model": True,
        "currency": "CNY",
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url_env": "DASHSCOPE_BASE_URL",
        "model_env": "DASHSCOPE_MODEL",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "models": [
            "qwen2.5:14b",
            "qwen2.5:7b",
            "qwen2.5:32b",
            "llama3.1:8b",
            "deepseek-r1:14b",
        ],
        "locked_model": False,
        "allow_custom_model": True,
        "currency": "USD",
        "api_key_env": "OLLAMA_API_KEY",
        "base_url_env": "OLLAMA_BASE_URL",
        "model_env": "OLLAMA_MODEL",
    },
    "custom": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "claude-3-7-sonnet",
            "gemini-2.5-pro",
            "qwen-plus",
        ],
        "locked_model": False,
        "allow_custom_model": True,
        "currency": "USD",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "model_env": "OPENAI_MODEL",
    },
}

# Fields bound to a specific LLM provider (must not bleed across provider switches)
_PROVIDER_BOUND_FIELDS: frozenset[str] = frozenset(
    {
        "provider",
        "api_key",
        "base_url",
        "model",
        "price_per_million_input",
        "price_per_million_output",
        "price_per_million_cached_input",
        "price_currency",
        "price_manual_override",
    }
)

# Fields bound to a specific VLM provider (must not bleed across VLM provider switches)
_VLM_PROVIDER_BOUND_FIELDS: frozenset[str] = frozenset(
    {
        "vlm_provider",
        "vlm_api_key",
        "vlm_base_url",
        "vlm_model",
    }
)

# Fields where empty strings must never clobber a non-empty lower-layer setting
_NON_EMPTY_PROTECTED_FIELDS: frozenset[str] = frozenset(
    {
        "provider",
        "api_key",
        "base_url",
        "model",
        "vlm_provider",
        "vlm_api_key",
        "vlm_base_url",
        "vlm_model",
        "source_lang",
        "target_lang",
        "domain",
        "style",
        "db_path",
    }
)


def write_text_atomic(path: str | Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically persist UTF-8 text via same-directory unique `.part` file + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        with tmp_path.open("w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


class AppConfig(BaseModel):
    """Typed runtime configuration for the translation workbench."""

    provider: str = "deepseek"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = DEEPSEEK_LOCKED_MODEL
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    thinking: bool = False
    style: str = "academic"

    source_lang: str = "auto"
    target_lang: str = "zh"
    domain: str = "auto"

    batch_size: int = Field(default=8, ge=1, le=64)
    max_concurrency: int = Field(default=6, ge=1, le=64)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1, le=10)
    max_retry_after: float = Field(default=60.0, ge=0.0)

    context_window_before: int = Field(default=2, ge=0, le=10)
    context_window_after: int = Field(default=1, ge=0, le=10)

    auto_glossary: bool = True
    auto_glossary_limit: int = Field(default=30, ge=0, le=200)
    pause_for_glossary_review: bool = False

    enable_critic: bool = False
    critic_model: str = ""
    critic_mode: str = "all"  # "all" | "flagged_only"

    # Optional VLM hard-region enhancement channel (Track B: complex tables / equations / figures)
    enable_vlm: bool = False
    vlm_provider: str = ""
    vlm_api_key: str = ""
    vlm_base_url: str = ""
    vlm_model: str = ""
    vlm_dpi: int = Field(default=220, ge=120, le=400)
    vlm_max_regions_per_doc: int = Field(default=24, ge=1, le=200)
    vlm_timeout_seconds: float = Field(default=60.0, gt=0.0)

    use_tm_cache: bool = True
    refresh_tm_cache: bool = False
    tm_fuzzy_hint_threshold: float = Field(default=0.78, ge=0.0, le=1.0)

    db_path: str = Field(default_factory=lambda: str(default_db_path()))
    legacy_glossary_csv: str = Field(
        default_factory=lambda: str(resolve_default_glossary_csv())
    )

    proxy: str = ""
    use_system_proxy: bool = True
    verify_ssl: bool = True

    price_per_million_input: float = Field(default=0.0, ge=0.0)
    price_per_million_output: float = Field(default=0.0, ge=0.0)
    price_per_million_cached_input: float | None = Field(default=None, ge=0.0)
    price_currency: str = "CNY"
    price_manual_override: bool = False

    @model_validator(mode="before")
    @classmethod
    def _apply_provider_and_pricing_policies(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        values = dict(data)
        raw_prov = values.get("provider")
        provider = (
            str(raw_prov).strip().lower()
            if isinstance(raw_prov, str) and raw_prov.strip()
            else "deepseek"
        )
        values["provider"] = provider

        # Lock DeepSeek strictly to `deepseek-flash` (auto-migrating legacy `deepseek-chat`, etc.)
        if provider == "deepseek":
            values["model"] = DEEPSEEK_LOCKED_MODEL

        has_explicit_flag = (
            "price_manual_override" in values and values["price_manual_override"] is not None
        )
        raw_in = values.get("price_per_million_input")
        raw_out = values.get("price_per_million_output")
        try:
            num_in = float(raw_in) if raw_in is not None else 0.0
        except (TypeError, ValueError):
            num_in = 0.0
        try:
            num_out = float(raw_out) if raw_out is not None else 0.0
        except (TypeError, ValueError):
            num_out = 0.0

        if has_explicit_flag:
            manual = bool(values["price_manual_override"])
        else:
            manual = (num_in > 0.0) or (num_out > 0.0)
        values["price_manual_override"] = manual

        if provider == "deepseek":
            if not manual:
                snap = resolve_deepseek_flash_pricing()
                values["price_per_million_input"] = snap.input_price
                values["price_per_million_output"] = snap.output_price
                values["price_per_million_cached_input"] = snap.cached_input_price
                values["price_currency"] = snap.currency
            else:
                cur = str(values.get("price_currency") or "").strip().upper()
                values["price_currency"] = cur or "CNY"
        else:
            cur = str(values.get("price_currency") or "").strip().upper()
            if not cur:
                spec = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["custom"])
                values["price_currency"] = str(spec.get("currency") or "USD")
            else:
                values["price_currency"] = cur

        return values

    def resolve_effective_pricing(self, now: datetime | None = None) -> dict[str, Any]:
        """Return active pricing parameters, dynamically evaluating DeepSeek Beijing-time rates."""
        if self.provider == "deepseek" and not self.price_manual_override:
            snap = resolve_deepseek_flash_pricing(now)
            return {
                "price_per_million_input": snap.input_price,
                "price_per_million_output": snap.output_price,
                "price_per_million_cached_input": snap.cached_input_price,
                "price_currency": snap.currency,
                "price_manual_override": False,
                "pricing_auto": True,
                "pricing_period": snap.period,
                "pricing_period_label": snap.period_label,
                "pricing_beijing_time": snap.beijing_time,
                "pricing_schedule_note": snap.schedule_note,
            }
        return {
            "price_per_million_input": float(self.price_per_million_input),
            "price_per_million_output": float(self.price_per_million_output),
            "price_per_million_cached_input": self.price_per_million_cached_input,
            "price_currency": self.price_currency,
            "price_manual_override": bool(self.price_manual_override),
            "pricing_auto": False,
            "pricing_period": None,
            "pricing_period_label": "",
            "pricing_beijing_time": "",
            "pricing_schedule_note": "",
        }

    @field_validator("provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        cleaned = value.strip().lower()
        return cleaned or "deepseek"

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must not be empty.")
        return cleaned

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model must not be empty.")
        return cleaned

    @field_validator("source_lang")
    @classmethod
    def _normalize_source_lang(cls, value: str) -> str:
        return normalize_lang_code(value, allow_auto=True)

    @field_validator("target_lang")
    @classmethod
    def _normalize_target_lang(cls, value: str) -> str:
        return normalize_lang_code(value, allow_auto=False)

    @field_validator("critic_mode")
    @classmethod
    def _validate_critic_mode(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in {"all", "flagged_only"}:
            raise ValueError(f"critic_mode must be 'all' or 'flagged_only', got {value!r}.")
        return cleaned

    @field_validator("vlm_provider")
    @classmethod
    def _normalize_vlm_provider(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("vlm_base_url")
    @classmethod
    def _normalize_vlm_base_url(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @field_validator("vlm_model")
    @classmethod
    def _normalize_vlm_model(cls, value: str) -> str:
        return value.strip()

    def redacted_dict(self) -> dict[str, Any]:
        """Return config dictionary with secrets masked for safe logging/DB persistence."""
        data = self.model_dump()
        if data.get("api_key"):
            data["api_key"] = "***REDACTED***"
        if data.get("vlm_api_key"):
            data["vlm_api_key"] = "***REDACTED***"
        return data

    def resolve_vlm_connection(self) -> dict[str, Any]:
        """Resolve effective VLM endpoint/model/credentials without cross-provider key leakage.

        Falls back to the main LLM config ONLY when targeting the same provider & endpoint.
        When a separate `vlm_provider` or different `vlm_base_url` is configured, main
        `api_key` is NEVER copied across providers.
        """
        eff_provider = self.vlm_provider or self.provider
        same_provider = eff_provider == self.provider
        spec = PROVIDER_DEFAULTS.get(eff_provider, PROVIDER_DEFAULTS["custom"])

        if self.vlm_base_url:
            eff_base_url = self.vlm_base_url
        elif same_provider:
            eff_base_url = self.base_url
        else:
            eff_base_url = spec["base_url"]

        same_endpoint = same_provider and (
            eff_base_url.rstrip("/").lower() == self.base_url.rstrip("/").lower()
        )

        if self.vlm_model:
            eff_model = self.vlm_model
        elif same_endpoint:
            eff_model = self.model
        else:
            eff_model = spec["model"]

        if self.vlm_api_key and self.vlm_api_key.strip():
            eff_api_key = self.vlm_api_key.strip()
        elif same_endpoint:
            eff_api_key = self.api_key
        else:
            eff_api_key = ""

        can_reuse_main_client = (
            same_endpoint
            and eff_api_key == self.api_key
            and abs(float(self.vlm_timeout_seconds) - float(self.timeout_seconds)) < 1e-6
        )

        return {
            "provider": eff_provider,
            "base_url": eff_base_url,
            "model": eff_model,
            "api_key": eff_api_key,
            "same_endpoint": same_endpoint,
            "can_reuse_main_client": can_reuse_main_client,
        }

    def generation_params(self) -> dict[str, Any]:
        """Return canonical generation parameters participating in TM cache keys."""
        return {
            "temperature": round(float(self.temperature), 4),
            "thinking": bool(self.thinking),
            "style": self.style.strip().lower(),
        }


_CONFIG_FIELDS = frozenset(AppConfig.model_fields.keys())


def _is_blank_string(value: Any) -> bool:
    return isinstance(value, str) and value.strip() == ""


def _read_json_layer(config_path: str | Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return loaded


def _first_non_empty_env(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        if not name:
            continue
        val = env.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


def _resolve_provider(
    env: Mapping[str, str],
    json_layer: Mapping[str, Any],
    db_layer: Mapping[str, Any],
    explicit_layer: Mapping[str, Any],
) -> str:
    for layer in (explicit_layer, db_layer, json_layer):
        raw = layer.get("provider")
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    env_provider = _first_non_empty_env(env, "PAPER_TRANSLATOR_PROVIDER")
    if env_provider:
        return env_provider.lower()
    return "deepseek"


def _resolve_vlm_provider(
    env: Mapping[str, str],
    json_layer: Mapping[str, Any],
    db_layer: Mapping[str, Any],
    explicit_layer: Mapping[str, Any],
) -> str:
    for layer in (explicit_layer, db_layer, json_layer):
        raw = layer.get("vlm_provider")
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    env_prov = _first_non_empty_env(env, "PAPER_TRANSLATOR_VLM_PROVIDER")
    if env_prov:
        return env_prov.lower()
    return ""


def _read_env_layer(
    env: Mapping[str, str],
    provider: str,
    *,
    vlm_provider: str = "",
) -> dict[str, Any]:
    spec = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["custom"])
    result: dict[str, Any] = {}

    if provider_val := _first_non_empty_env(env, "PAPER_TRANSLATOR_PROVIDER"):
        result["provider"] = provider_val.lower()

    api_key = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_API_KEY",
        spec["api_key_env"],
    )
    if api_key is not None:
        result["api_key"] = api_key

    base_url = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_BASE_URL",
        spec["base_url_env"],
    )
    if base_url is not None:
        result["base_url"] = base_url

    model = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_MODEL",
        spec["model_env"],
    )
    if model is not None:
        result["model"] = model

    if vlm_prov_val := _first_non_empty_env(env, "PAPER_TRANSLATOR_VLM_PROVIDER"):
        result["vlm_provider"] = vlm_prov_val.lower()

    vlm_spec = PROVIDER_DEFAULTS.get(vlm_provider) if vlm_provider else None
    vlm_api_key = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_VLM_API_KEY",
        vlm_spec["api_key_env"] if (vlm_spec and vlm_provider != provider) else "",
    )
    if vlm_api_key is not None:
        result["vlm_api_key"] = vlm_api_key

    vlm_base_url = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_VLM_BASE_URL",
        vlm_spec["base_url_env"] if (vlm_spec and vlm_provider != provider) else "",
    )
    if vlm_base_url is not None:
        result["vlm_base_url"] = vlm_base_url

    vlm_model = _first_non_empty_env(
        env,
        "PAPER_TRANSLATOR_VLM_MODEL",
        vlm_spec["model_env"] if (vlm_spec and vlm_provider != provider) else "",
    )
    if vlm_model is not None:
        result["vlm_model"] = vlm_model

    if db_path := _first_non_empty_env(env, "PAPER_TRANSLATOR_DB_PATH"):
        result["db_path"] = db_path

    if proxy := _first_non_empty_env(env, "PAPER_TRANSLATOR_PROXY"):
        result["proxy"] = proxy

    return result


def _merge_persisted_layer(
    target: dict[str, Any],
    layer: Mapping[str, Any],
    *,
    resolved_provider: str | None = None,
    resolved_vlm_provider: str | None = None,
) -> None:
    """Merge a DB or JSON layer into `target`, obeying rule #23.

    Empty strings (`""` or whitespace-only) and `None` NEVER overwrite an existing
    non-empty value from env/lower layers or required defaults.
    When a lower layer belongs to a different explicit provider than `resolved_provider`,
    provider-bound credentials/endpoints (`provider`, `api_key`, `base_url`, `model`) are
    skipped so switching providers never leaks keys or stale endpoints.
    """
    layer_provider_raw = layer.get("provider")
    layer_provider = (
        layer_provider_raw.strip().lower()
        if isinstance(layer_provider_raw, str) and layer_provider_raw.strip()
        else None
    )
    skip_provider_bound = (
        resolved_provider is not None
        and layer_provider is not None
        and layer_provider != resolved_provider
    )
    layer_vlm_provider_raw = layer.get("vlm_provider")
    layer_vlm_provider = (
        layer_vlm_provider_raw.strip().lower()
        if isinstance(layer_vlm_provider_raw, str) and layer_vlm_provider_raw.strip()
        else None
    )
    eff_layer_vlm_provider = layer_vlm_provider or layer_provider
    eff_resolved_vlm_provider = resolved_vlm_provider or resolved_provider
    skip_vlm_provider_bound = (
        bool(eff_resolved_vlm_provider)
        and (
            (
                eff_layer_vlm_provider is not None
                and eff_layer_vlm_provider != eff_resolved_vlm_provider
            )
            or (
                bool(resolved_vlm_provider)
                and layer_vlm_provider is None
                and resolved_provider is not None
                and resolved_vlm_provider != resolved_provider
            )
        )
    )
    for key, val in layer.items():
        if key not in _CONFIG_FIELDS or val is None:
            continue
        if skip_provider_bound and key in _PROVIDER_BOUND_FIELDS:
            continue
        if skip_vlm_provider_bound and key in _VLM_PROVIDER_BOUND_FIELDS:
            continue
        if _is_blank_string(val):
            # Never let persisted "" overwrite a non-empty lower-layer value or required field
            if key in _NON_EMPTY_PROTECTED_FIELDS:
                continue
            existing = target.get(key)
            if isinstance(existing, str) and existing.strip() != "":
                continue
        target[key] = val


def _merge_explicit_layer(
    target: dict[str, Any],
    layer: Mapping[str, Any],
    *,
    allow_empty_explicit: bool = False,
) -> None:
    """Merge highest-priority explicit overrides into `target`."""
    for key, val in layer.items():
        if key not in _CONFIG_FIELDS or val is None:
            continue
        if (
            not allow_empty_explicit
            and _is_blank_string(val)
            and key in _NON_EMPTY_PROTECTED_FIELDS
        ):
            continue
        target[key] = val


def load_config(
    *,
    explicit: Mapping[str, Any] | None = None,
    db: WorkbenchDB | None = None,
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_empty_explicit: bool = False,
    **overrides: Any,
) -> AppConfig:
    """Load `AppConfig` using layered precedence: `explicit > DB > JSON > env > defaults`.

    Empty persisted strings (`""`) in DB or JSON never overwrite environment variables (#23).
    """
    env_map: Mapping[str, str] = os.environ if env is None else env
    explicit_layer: dict[str, Any] = dict(explicit or {})
    explicit_layer.update(overrides)

    json_layer = _read_json_layer(config_path)
    db_layer = db.load_config_dict() if db is not None else {}

    provider = _resolve_provider(env_map, json_layer, db_layer, explicit_layer)
    vlm_provider = _resolve_vlm_provider(env_map, json_layer, db_layer, explicit_layer)
    provider_spec = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["custom"])

    # 1. Start with provider-aware defaults for base_url / model / currency
    merged: dict[str, Any] = {
        "provider": provider,
        "base_url": provider_spec["base_url"],
        "model": provider_spec["model"],
        "price_currency": str(provider_spec.get("currency") or "USD"),
    }

    # 2. Environment layer (fills in non-empty env values)
    merged.update(_read_env_layer(env_map, provider, vlm_provider=vlm_provider))

    # 3. Persisted JSON layer (non-empty values beat env; empty strings never clobber env)
    _merge_persisted_layer(
        merged,
        json_layer,
        resolved_provider=provider,
        resolved_vlm_provider=vlm_provider,
    )

    # 4. Persisted DB layer (beats JSON & env; empty strings never clobber env)
    _merge_persisted_layer(
        merged,
        db_layer,
        resolved_provider=provider,
        resolved_vlm_provider=vlm_provider,
    )

    # 5. Explicit overrides (highest priority)
    _merge_explicit_layer(merged, explicit_layer, allow_empty_explicit=allow_empty_explicit)

    return AppConfig(**merged)


def save_config_json(
    cfg: AppConfig,
    path: str | Path | None = None,
    *,
    include_api_key: bool = True,
) -> Path:
    """Atomically write configuration to JSON file (never leaves partial/corrupt files)."""
    target_path = default_config_path() if path is None else Path(path)
    data = cfg.model_dump()
    data.pop("refresh_tm_cache", None)
    if not include_api_key:
        data["api_key"] = ""
        data["vlm_api_key"] = ""
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    return write_text_atomic(target_path, payload)


def save_config_db(
    cfg: AppConfig,
    db: WorkbenchDB,
    *,
    include_api_key: bool = True,
) -> None:
    """Atomically persist configuration into the SQLite `app_config` table."""
    data = cfg.model_dump()
    data.pop("refresh_tm_cache", None)
    if not include_api_key:
        data["api_key"] = ""
        data["vlm_api_key"] = ""
    db.save_config_dict(data)
