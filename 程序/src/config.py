"""配置加载。

优先级（从高到低）：
    1. 传入的显式参数
    2. 用户数据目录的 config.json
    3. 环境变量 DEEPSEEK_API_KEY / DEEPSEEK_MODEL / DEEPSEEK_BASE_URL
    4. 内置默认值
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .paths import data_file, user_path, write_atomic_text

# config.json 必须写在**可写且跨版本保留**的位置，打包后不能落在临时解包目录
CONFIG_PATH = user_path("config.json")

@dataclass
class Config:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"
    temperature: float = 1.0
    source_lang: str = "auto"
    target_lang: str = "zh"
    output_mode: str = "translated"
    glossary_path: str = "glossary/cs_terms.csv"
    batch_size: int = 8
    max_workers: int = 8
    thinking: bool = True
    use_system_proxy: bool = True
    proxy: str = ""
    verify_ssl: bool = True
    render_backend: str = "auto"
    font_path: str = ""
    use_cache: bool = True
    refresh_cache: bool = False
    domain: str = "计算机科学"
    auto_glossary: bool = True
    auto_glossary_limit: int = 30
    save_glossary_path: str = ""
    max_pages: int = 0
    page_range: str = ""
    formula_font_pattern: str = ""
    formula_char_pattern: str = ""
    price_in: float = 0.0
    price_out: float = 0.0

    def resolved_glossary_path(self) -> Path:
        p = Path(self.glossary_path)
        if p.is_absolute():
            return p
        # 相对路径：优先用用户自己编辑过的副本，否则用随程序分发的默认术语库
        return data_file(*p.parts)

    def to_dict(self) -> dict:
        return asdict(self)


def _from_file() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"[config] 读取 config.json 失败，忽略：{exc}")
        return {}
    if not isinstance(data, dict):
        print("[config] config.json 必须是 JSON 对象，已使用默认设置。")
        return {}
    return data


def _from_env() -> dict:
    variables = {"api_key": "DEEPSEEK_API_KEY", "model": "DEEPSEEK_MODEL",
                 "base_url": "DEEPSEEK_BASE_URL"}
    return {key: value for key, name in variables.items() if (value := os.environ.get(name))}


_CONFIG_FIELDS = {field.name for field in fields(Config)}


def load_config(**overrides) -> Config:
    """显式参数优先，已保存设置次之，环境变量用于补缺。"""
    merged = _from_env()
    for settings in (_from_file(), overrides):
        merged.update({k: v for k, v in settings.items()
                       if k in _CONFIG_FIELDS and v is not None})
    _migrate_langs(merged)   # 旧 config.json 的中文语言名 → 语言代码
    return Config(**merged)


# 旧版本用中文名存语言（"英文"/"中文"），迁移到 B5 的语言代码
_LEGACY_LANG = {"英文": "en", "英语": "en", "中文": "zh", "简体中文": "zh",
                "自动": "auto", "自动检测": "auto", "日文": "ja", "日语": "ja",
                "德文": "de", "德语": "de", "法文": "fr", "法语": "fr"}


def _migrate_langs(merged: dict) -> None:
    for key in ("source_lang", "target_lang"):
        v = merged.get(key)
        if isinstance(v, str) and v in _LEGACY_LANG:
            merged[key] = _LEGACY_LANG[v]


def save_config(cfg: Config) -> None:
    """把当前配置写入 config.json（含 API Key，请勿提交到版本库）。"""
    data = cfg.to_dict()
    data.pop("refresh_cache")
    write_atomic_text(CONFIG_PATH, json.dumps(data, ensure_ascii=False, indent=2))
