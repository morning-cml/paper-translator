"""各文档格式共用的翻译阶段：术语准备、进度、取消和译文校验。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional, Tuple
from urllib.parse import urlparse

from .config import Config
from .glossary import Glossary
from .languages import is_translated, uses_pangu
from .textfix import pangu
from .translator import BaseTranslator, DeepSeekTranslator, MockTranslator, TranslatorError

ProgressCB = Callable[[str, float], None]
CancelCB = Callable[[], bool]


class CancelledError(Exception):
    """用户取消翻译。"""


class TranslationRun:
    def __init__(self, cfg: Config, *, translator=None, glossary=None,
                 mock: bool = False, progress=None, should_cancel=None):
        self.cfg = cfg
        self.translator = translator
        self.glossary = glossary
        self.mock = mock
        self.progress = progress
        self.should_cancel = should_cancel

    def report(self, message: str, fraction: float) -> None:
        if self.progress:
            self.progress(message, max(0.0, min(1.0, fraction)))

    def check_cancel(self) -> None:
        if self.should_cancel and self.should_cancel():
            raise CancelledError("已取消。")

    def translate(self, texts: list[str], doc_context: str) -> list[Optional[str]]:
        """返回与原文对应的译文，未成功翻译的片段用 None 表示。"""
        self.check_cancel()
        if not texts:
            return []

        cfg = self.cfg
        glossary = self.glossary
        if glossary is None:
            glossary = Glossary.load(cfg.resolved_glossary_path())
        translator = self.translator
        if translator is None:
            translator = make_translator(cfg, mock=self.mock, doc_context=doc_context)
        glossary = build_doc_glossary(translator, texts, glossary, cfg, self.report)
        self.check_cancel()

        if not self.mock:
            try:
                estimate = _estimate_line(translator, texts, glossary, cfg)
            except Exception:  # 成本预估失败不影响翻译
                pass
            else:
                self.report(estimate, 0.09)

        def batch_done(done: int, total: int) -> None:
            self.check_cancel()
            self.report(f"正在翻译… 第 {done}/{total} 批",
                        0.10 + 0.80 * done / max(total, 1))

        results = translator.translate_texts(texts, glossary, batch_done,
                                             should_cancel=self.should_cancel)
        self.check_cancel()
        self._report_results(translator)
        target = cfg.target_lang or "zh"
        return [(pangu(tgt) if uses_pangu(target) else tgt)
                if is_translated(src, tgt, target) else None
                for src, tgt in zip(texts, results)]

    def _report_results(self, translator) -> None:
        if hits := getattr(translator, "cache_hits", 0):
            self.report(f"持久缓存命中 {hits} 段，未重复计费", 0.90)
        if failed := getattr(translator, "failed_texts", 0):
            self.report(f"注意：{failed} 段因网络/服务错误未翻译，已保留原文。"
                        "重跑时可复用已完成的缓存。", 0.90)
        if flags := getattr(translator, "quality_flags", 0):
            fixed = getattr(translator, "quality_fixed", 0)
            self.report(f"译文自检：{flags} 段发现异常，重译修正 {fixed} 段", 0.90)
        if lost := getattr(translator, "ph_failures", 0):
            self.report(f"提示：{lost} 段占位符校验未通过，已保留原文", 0.90)


def text_context(texts: list[str], long_threshold: int = 300) -> str:
    """Word、PowerPoint、文本用首段和首个长段提供文档语境。"""
    head = texts[0][:150] if texts else ""
    body = next((text for text in texts if len(text) > long_threshold), "")
    return head + ("\n摘要节选：" + body[:250] if body else "")


def _service_client(cfg: Config, **options) -> DeepSeekTranslator:
    base_url = cfg.base_url.strip().rstrip("/")
    return DeepSeekTranslator(
        api_key=cfg.api_key or ("local" if _is_local_url(base_url) else ""),
        model=cfg.model, base_url=base_url, temperature=cfg.temperature,
        source_lang=cfg.source_lang, target_lang=cfg.target_lang,
        batch_size=cfg.batch_size, max_workers=cfg.max_workers,
        proxy=cfg.proxy, use_system_proxy=cfg.use_system_proxy,
        verify_ssl=cfg.verify_ssl, thinking=cfg.thinking, domain=cfg.domain,
        **options,
    )


def make_translator(cfg: Config, mock: bool = False,
                    doc_context: str = "") -> BaseTranslator:
    if mock:
        return MockTranslator(batch_size=cfg.batch_size, max_workers=cfg.max_workers)
    persist = None
    scope = ""
    if cfg.use_cache:
        from .paths import user_path
        from .transcache import TransCache

        # 旧缓存没有服务端点与生成设置，保留磁盘记录，改用可区分的新键。
        ctx_hash = hashlib.sha256(doc_context.encode("utf-8")).hexdigest()
        scope = json.dumps([
            "v2", cfg.base_url.strip().rstrip("/"), cfg.model,
            cfg.source_lang, cfg.target_lang, cfg.domain, cfg.temperature,
            cfg.thinking, ctx_hash,
        ], ensure_ascii=False)
        # 缓存写用户目录：打包后临时解包目录会被清空，缓存必须持久保留
        persist = TransCache(user_path("cache", "translations.json"))
    tr = _service_client(cfg, persist=persist, cache_scope=scope,
                         doc_context=doc_context)
    # 强制重译：无视旧缓存重新翻译，但把新结果写回覆盖旧的（修复坏缓存）
    tr.cache_refresh = bool(getattr(cfg, "refresh_cache", False))
    return tr


def build_doc_glossary(translator, texts, glossary: Glossary, cfg: Config,
                       report: Optional[ProgressCB] = None,
                       frac: float = 0.09) -> Glossary:
    """全文术语自动抽取 → 一次性译出 → 并入本次使用的术语库。

    对齐 BabelDOC 的 auto-extract glossary。要解决的问题很具体：静态 CSV 只有
    通用术语，而每篇论文都有自己的核心说法；它们是**逐批**送译的，同一个词
    这批译成"生成性失败"、下一批译成"有效失败"，读者在同一篇文章里看到三种
    叫法。BabelDOC 把 terminology consistency 单列为指标，人工评分 4.47 对
    PDFMathTranslate 的 3.34，差距正在这里。

    成本：抽取纯本地不花钱；译术语表**全篇只发一次请求**，且结果进持久缓存，
    重跑同一篇零额外开销。任何一步失败都原样退回旧术语库，绝不影响主流程。
    """
    if not texts or not getattr(cfg, "auto_glossary", True):
        return glossary
    if not getattr(translator, "supports_terms", False):
        return glossary          # Mock 等不具备该能力，连抽取都不必跑
    from .glossary import auto_extract_terms
    limit = int(getattr(cfg, "auto_glossary_limit", 30) or 30)
    terms = auto_extract_terms(texts, limit=limit, known=glossary.entries)
    if not terms:
        return glossary
    try:
        pairs = translator.translate_terms(terms)
    except Exception:  # noqa: BLE001 — 术语表是增强项，失败不该连累翻译
        pairs = {}
    if not pairs:
        return glossary
    if report:
        report(f"本文术语表：自动抽取并统一 {len(pairs)} 条术语"
               f"（如 {'、'.join(list(pairs)[:3])}）", frac)
    path = (getattr(cfg, "save_glossary_path", "") or "").strip()
    if path:
        _save_terms_csv(path, pairs, report, frac)
    return glossary.merged_with(pairs)


def _save_terms_csv(path: str, pairs: dict, report=None, frac: float = 0.09) -> None:
    """把自动抽取的术语表存成 CSV，格式与 glossary/cs_terms.csv 一致。

    存下来是为了**能被人接管**：机器抽的术语表未必条条精准，导出成同格式的
    CSV，用户挑一挑就能并进自己的静态库，下次连那一次请求都省了。
    """
    import csv as _csv
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["en", "zh", "note"])
            for en, zh in sorted(pairs.items()):
                w.writerow([en, zh, "auto"])
        if report:
            report(f"本文术语表已导出：{p}", frac)
    except Exception as e:  # noqa: BLE001
        if report:
            report(f"术语表导出失败（不影响翻译）：{e}", frac)


def _estimate_line(translator, texts, glossary: Glossary, cfg: Config) -> str:
    """T5：请求前成本预估（剔除缓存命中；粗估 token，可选换算金额）。"""
    todo = translator.pending_texts(texts, glossary)
    chars = sum(len(t) for t in todo)
    tok_in = int(chars / 3.6 * 1.18)          # 英文 ≈3.6 字符/词元 + 提示词开销
    tok_out = int(tok_in * 1.1)               # 中文译文略长
    line = (f"预计需请求 {len(todo)} 段（缓存命中 "
            f"{len(list(dict.fromkeys(texts))) - len(todo)} 段）"
            f"，约 {(tok_in + tok_out) / 10000:.1f} 万 tokens")
    pin, pout = getattr(cfg, "price_in", 0.0), getattr(cfg, "price_out", 0.0)
    if pin > 0 or pout > 0:
        cost = tok_in / 1e6 * pin + tok_out / 1e6 * pout
        line += f"（约 ¥{cost:.2f}）"
    return line


_KNOWN_SERVICES = {
    "api.deepseek.com": "DeepSeek",
    "api.moonshot.cn": "Kimi（月之暗面）",
    "open.bigmodel.cn": "智谱 GLM",
    "volces.com": "豆包（火山方舟）",
    "api.openai.com": "OpenAI",
}


def _is_local_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "0.0.0.0", "::1")


def service_label(base_url: str) -> str:
    """从接口地址推断服务名，用于给用户看的错误提示（"连不上 DeepSeek"）。"""
    host = (urlparse(base_url).hostname or "").lower()
    if _is_local_url(base_url):
        return "本地服务（Ollama？）"
    for key, name in _KNOWN_SERVICES.items():
        if host == key or host.endswith("." + key):
            return name
    return host or "翻译服务"


def check_connection(cfg: Config) -> Tuple[bool, str]:
    """翻译前的**必做**联通性预检：验证能连上服务、Key/模型是否可用。

    返回 (是否成功, 面向用户的中文提示)。失败信息会点名具体服务，便于用户
    立刻判断是"网络连不上"还是"Key 无效/模型不对"。
    """
    label = "翻译服务"
    try:
        label = service_label(cfg.base_url)
        if not cfg.api_key and not _is_local_url(cfg.base_url):
            return False, f"尚未填写 {label} 的 API Key，无法翻译。请先填写或勾选离线测试。"
        tr = _service_client(cfg, max_retries=1, timeout=30)
        with tr.session:
            out = tr._chat([
                {"role": "system", "content": "You are a translator."},
                {"role": "user", "content": "把 'hello' 翻译成中文，只输出译文。"},
            ])
        return True, f"✔ 已连接 {label}（模型 {cfg.model}）。返回示例：{out.strip()[:20]}"
    except TranslatorError as e:
        return False, f"✘ 无法使用 {label}：{e}"
    except Exception as e:  # noqa: BLE001
        return False, f"✘ 连接 {label} 失败：{e}"
