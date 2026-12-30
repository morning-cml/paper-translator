"""Async multi-provider LLM client (`asyncio` + `httpx.AsyncClient`) & realistic Mock client.

V1 regression guards:
- #19:
  - Endpoint/model capability cache for `supports_thinking`: HTTP 400 strips `thinking`
    without consuming retry quota (so `max_retries=1` probes succeed) and caches
    `supports_thinking=False` per `(endpoint, model)` so subsequent calls send zero 400s.
  - Respects `Retry-After` on HTTP 429 (numeric seconds and HTTP-date, capped).
  - Never blindly retries on 401, 402, 403, 404, or non-parameter 400.
  - Raises explicit `LLMResponseError` on HTTP 200 with empty body, invalid JSON,
    missing/empty `choices`, or null/blank message `content`.
  - Proper async lifecycle close (`aclose()` / `async with`).
- #20: Native `asyncio` + `httpx.AsyncClient` for immediate `Task.cancel()` interruption.
"""

from __future__ import annotations

import asyncio
import base64
import email.utils
import json
import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.config import DEEPSEEK_LOCKED_MODEL, resolve_deepseek_flash_pricing
from app.db.database import WorkbenchDB
from app.db.ledger import TokenLedgerStore

_NON_THINKING_400_HINTS = (
    "context_length_exceeded",
    "maximum context length",
    "model_not_found",
    "invalid_api_key",
    "insufficient_quota",
    "content_filter",
    "content exists risk",
    "safety",
    "moderation",
    "messages",
    "temperature",
    "max_tokens",
    "billing",
    "balance",
    "authentication",
)
_THINKING_400_HINTS = (
    "thinking",
    "unrecognized request argument",
    "unknown field",
    "unknown parameter",
    "extra_forbidden",
    "unexpected keyword",
)


class LLMClientError(Exception):
    """Base error for async LLM client failures."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMAuthError(LLMClientError):
    """Non-retryable authentication / billing / authorization failure (401/402/403)."""


class LLMRequestError(LLMClientError):
    """Non-retryable client request error (non-param 400, 404)."""


class LLMRateLimitError(LLMClientError):
    """Rate limit error (429) exhausted after retries."""


class LLMResponseError(LLMClientError):
    """HTTP 200 returned empty body, malformed JSON, missing `choices`, or null content."""


class LLMResponse(BaseModel):
    """Normalized LLM chat completion response with usage metadata."""

    content: str
    model: str
    endpoint: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    usage_estimated: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    finish_reason: str | None = None


def _snippet(text: str | None, limit: int = 240) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned[:limit]


def parse_retry_after(headers: Mapping[str, str] | httpx.Headers | None, *, cap: float) -> float:
    """Parse HTTP `Retry-After` (numeric seconds or HTTP-date) clamped to `[0, cap]`."""
    if not headers:
        return 0.0
    raw: str | None = None
    if isinstance(headers, httpx.Headers):
        raw = headers.get("retry-after")
    else:
        for k, v in headers.items():
            if k.lower() == "retry-after":
                raw = v
                break
    if not raw:
        return 0.0
    raw_s = str(raw).strip()
    try:
        seconds = float(raw_s)
        if not math.isfinite(seconds):
            return 0.0
        return min(max(0.0, seconds), max(0.0, cap))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw_s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return min(max(0.0, delta), max(0.0, cap))
    except (TypeError, ValueError):
        return 0.0


def estimate_tokens(text: str) -> int:
    """Rough conservative token estimate when provider omits `usage`."""
    if not text:
        return 0
    # CJK chars ~1-1.5 tokens, ASCII ~0.25 tokens -> char/3 gives a sane lower-middle bound
    return max(1, (len(text) + 2) // 3)


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Estimate prompt tokens across text and multimodal `image_url` message lists.

    Avoids wildly inflating estimates from base64 image payloads by applying standard
    vision tile token approximations instead of counting base64 characters.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    total += estimate_tokens(str(part.get("text") or ""))
                elif ptype == "image_url":
                    img = part.get("image_url")
                    detail = (
                        str(img.get("detail") or "high").lower()
                        if isinstance(img, dict)
                        else "high"
                    )
                    if detail == "low":
                        total += 85
                    elif detail == "high":
                        total += 765
                    else:
                        total += 512
        else:
            total += estimate_tokens(str(content))
    return max(1, total) if messages else 0


def build_vision_messages(
    *,
    prompt: str,
    image_png_bytes: bytes,
    system_prompt: str = "",
    image_detail: str = "high",
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal chat payload with base64 PNG `image_url` data URI."""
    if not image_png_bytes:
        raise ValueError("image_png_bytes must not be empty.")
    b64 = base64.b64encode(image_png_bytes).decode("ascii")
    messages: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": image_detail,
                    },
                },
            ],
        }
    )
    return messages


def _extract_choice_content(resp: httpx.Response) -> tuple[str, str | None, dict[str, Any]]:
    """Strictly parse OpenAI-compatible 200 JSON body or raise explicit `LLMResponseError`."""
    raw_text = resp.text
    if not raw_text or not raw_text.strip():
        raise LLMResponseError(
            "LLM provider returned HTTP 200 with an empty response body.",
            status_code=200,
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise LLMResponseError(
            f"LLM provider returned HTTP 200 with invalid JSON: {_snippet(raw_text)}",
            status_code=200,
        ) from exc

    if not isinstance(data, dict):
        raise LLMResponseError(
            f"LLM provider returned HTTP 200 JSON that is not an object: {_snippet(raw_text)}",
            status_code=200,
        )

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError(
            f"LLM provider returned HTTP 200 missing non-empty 'choices': {_snippet(raw_text)}",
            status_code=200,
        )

    first = choices[0]
    if not isinstance(first, dict):
        raise LLMResponseError(
            f"LLM provider returned malformed 'choices[0]': {_snippet(raw_text)}",
            status_code=200,
        )

    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMResponseError(
            f"LLM provider returned HTTP 200 missing 'choices[0].message': {_snippet(raw_text)}",
            status_code=200,
        )

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError(
            f"LLM provider returned HTTP 200 with empty or non-string content: "
            f"{_snippet(raw_text)}",
            status_code=200,
        )

    finish_reason = first.get("finish_reason")
    return content, (str(finish_reason) if finish_reason is not None else None), data


class AsyncLLMClient(ABC):
    """Abstract async LLM client contract consumed by the 4-stage translation brain."""

    provider: str = "custom"
    base_url: str = ""
    model: str = ""
    temperature: float = 0.2
    thinking: bool = False

    @abstractmethod
    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        stage: str = "translate",
        job_id: str = "",
        doc_id: str = "",
    ) -> LLMResponse:
        """Execute a single chat completion call."""

    async def chat_vision(
        self,
        *,
        prompt: str,
        image_png_bytes: bytes,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        image_detail: str = "high",
        stage: str = "vlm",
        job_id: str = "",
        doc_id: str = "",
    ) -> LLMResponse:
        """Execute an OpenAI-compatible multimodal vision chat completion call."""
        messages = build_vision_messages(
            prompt=prompt,
            image_png_bytes=image_png_bytes,
            system_prompt=system_prompt,
            image_detail=image_detail,
        )
        return await self.chat(
            messages,
            model=model,
            temperature=temperature,
            thinking=thinking,
            stage=stage,
            job_id=job_id,
            doc_id=doc_id,
        )

    async def aclose(self) -> None:
        """Release underlying HTTP resources."""
        return None

    async def __aenter__(self) -> AsyncLLMClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


class OpenAICompatibleLLMClient(AsyncLLMClient):
    """Async OpenAI-compatible client built on `httpx.AsyncClient`."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = DEEPSEEK_LOCKED_MODEL,
        provider: str = "deepseek",
        temperature: float = 0.2,
        thinking: bool = False,
        send_thinking_param: bool = True,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        max_retry_after: float = 60.0,
        base_backoff: float = 1.0,
        proxy: str = "",
        use_system_proxy: bool = True,
        verify_ssl: bool = True,
        price_per_million_input: float = 0.0,
        price_per_million_output: float = 0.0,
        price_per_million_cached_input: float | None = None,
        price_currency: str = "USD",
        auto_deepseek_pricing: bool = False,
        pricing_clock: Callable[[], datetime] | None = None,
        db: WorkbenchDB | None = None,
        ledger: TokenLedgerStore | None = None,
        capability_cache: dict[tuple[str, str], bool] | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        if (not api_key or not api_key.strip()) and self.provider != "ollama":
            raise LLMAuthError("API key is required for OpenAICompatibleLLMClient.")
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.temperature = float(temperature)
        self.thinking = bool(thinking)
        self.send_thinking_param = bool(send_thinking_param)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(1, int(max_retries))
        self.max_retry_after = max(0.0, float(max_retry_after))
        self.base_backoff = max(0.0, float(base_backoff))
        self.price_per_million_input = max(0.0, float(price_per_million_input))
        self.price_per_million_output = max(0.0, float(price_per_million_output))
        self.price_per_million_cached_input = (
            max(0.0, float(price_per_million_cached_input))
            if price_per_million_cached_input is not None
            else None
        )
        self.price_currency = price_currency
        self.auto_deepseek_pricing = bool(auto_deepseek_pricing)
        self._pricing_clock = pricing_clock
        self.db = db
        self.ledger = ledger if ledger is not None else (TokenLedgerStore(db) if db else None)
        self._capability_cache: dict[tuple[str, str], bool] = (
            capability_cache if capability_cache is not None else {}
        )
        self._sleep: Callable[[float], Awaitable[None]] = sleep_fn or asyncio.sleep

        self._owns_client = http_client is None
        self._closed = False
        if http_client is not None:
            self._client = http_client
        else:
            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self.timeout_seconds),
                "trust_env": use_system_proxy,
                "verify": verify_ssl,
            }
            if proxy and proxy.strip():
                client_kwargs["proxy"] = proxy.strip()
            if transport is not None:
                client_kwargs["transport"] = transport
            self._client = httpx.AsyncClient(**client_kwargs)

    @property
    def is_closed(self) -> bool:
        return self._closed or self._client.is_closed

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_client and not self._client.is_closed:
                await self._client.aclose()

    def _cap_key(self, model: str) -> tuple[str, str]:
        return (self.base_url.lower(), model.strip())

    def get_supports_thinking(self, model: str | None = None) -> bool | None:
        m = (model or self.model).strip()
        key = self._cap_key(m)
        if key in self._capability_cache:
            return self._capability_cache[key]
        if self.db is not None:
            persisted = self.db.get_endpoint_capability(self.base_url, m)
            if persisted is not None:
                self._capability_cache[key] = persisted
                return persisted
        return None

    def _set_supports_thinking(self, model: str, supported: bool) -> None:
        key = self._cap_key(model)
        self._capability_cache[key] = supported
        if self.db is not None:
            self.db.set_endpoint_capability(self.base_url, model, supports_thinking=supported)

    def _record_usage(
        self,
        *,
        response: LLMResponse,
        stage: str,
        job_id: str,
        doc_id: str,
    ) -> None:
        if self.ledger is None:
            return
        p_in = self.price_per_million_input
        p_out = self.price_per_million_output
        p_cached = self.price_per_million_cached_input
        currency = self.price_currency
        if self.auto_deepseek_pricing:
            now = self._pricing_clock() if self._pricing_clock is not None else None
            snap = resolve_deepseek_flash_pricing(now)
            p_in = snap.input_price
            p_out = snap.output_price
            p_cached = snap.cached_input_price
            currency = snap.currency
        self.ledger.record(
            stage=stage,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
            cached_tokens=response.cached_tokens,
            estimated=response.usage_estimated,
            price_per_million_input=p_in,
            price_per_million_output=p_out,
            price_per_million_cached_input=p_cached,
            currency=currency,
            latency_ms=response.latency_ms,
            job_id=job_id,
            doc_id=doc_id,
            provider=self.provider,
            endpoint=self.base_url,
        )

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        stage: str = "translate",
        job_id: str = "",
        doc_id: str = "",
    ) -> LLMResponse:
        if self.is_closed:
            raise LLMClientError("Cannot invoke chat() on a closed LLM client.")

        eff_model = (model or self.model).strip()
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_thinking = self.thinking if thinking is None else bool(thinking)

        url = (
            self.base_url
            if self.base_url.lower().endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": eff_model,
            "messages": list(messages),
            "temperature": eff_temp,
            "stream": False,
        }

        known_thinking = self.get_supports_thinking(eff_model)
        if self.send_thinking_param and known_thinking is not False:
            payload["thinking"] = {"type": "enabled" if eff_thinking else "disabled"}

        stripped_thinking = False
        attempt = 0
        last_err: Exception | None = None

        while attempt < self.max_retries:
            t0 = time.perf_counter()
            wait_seconds = self.base_backoff * (2**attempt)
            try:
                resp = await self._client.post(url, headers=headers, json=payload)
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = LLMClientError(f"Network error calling {url}: {exc}")
                attempt += 1
                if attempt < self.max_retries and wait_seconds > 0:
                    await self._sleep(wait_seconds)
                continue

            latency_ms = (time.perf_counter() - t0) * 1000.0
            status = resp.status_code

            if status == 200:
                content, finish_reason, data = _extract_choice_content(resp)
                if stripped_thinking:
                    self._set_supports_thinking(eff_model, False)
                elif "thinking" in payload and known_thinking is None:
                    self._set_supports_thinking(eff_model, True)

                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                prompt_toks = usage.get("prompt_tokens")
                comp_toks = usage.get("completion_tokens")
                total_toks = usage.get("total_tokens")
                estimated = False
                if not isinstance(prompt_toks, int) or not isinstance(comp_toks, int):
                    estimated = True
                    prompt_toks = estimate_messages_tokens(messages)
                    comp_toks = estimate_tokens(content)
                    total_toks = prompt_toks + comp_toks
                elif not isinstance(total_toks, int):
                    total_toks = prompt_toks + comp_toks

                cached_toks = 0
                if isinstance(usage.get("prompt_cache_hit_tokens"), int):
                    cached_toks = usage["prompt_cache_hit_tokens"]
                elif isinstance(usage.get("prompt_tokens_details"), dict):
                    maybe_cached = usage["prompt_tokens_details"].get("cached_tokens")
                    if isinstance(maybe_cached, int):
                        cached_toks = maybe_cached

                llm_resp = LLMResponse(
                    content=content,
                    model=str(data.get("model") or eff_model),
                    endpoint=self.base_url,
                    prompt_tokens=max(0, prompt_toks),
                    completion_tokens=max(0, comp_toks),
                    total_tokens=max(0, total_toks),
                    cached_tokens=max(0, cached_toks),
                    usage_estimated=estimated,
                    latency_ms=round(latency_ms, 2),
                    finish_reason=finish_reason,
                )
                self._record_usage(
                    response=llm_resp,
                    stage=stage,
                    job_id=job_id,
                    doc_id=doc_id,
                )
                return llm_resp

            body_lower = (resp.text or "").lower()

            # HTTP 400 parameter probe for `thinking` (#19):
            # Strip `thinking` and retry immediately WITHOUT burning retry quota,
            # but never retry or poison cache on confirmed endpoints or unrelated 400s.
            explicit_thinking_400 = any(hint in body_lower for hint in _THINKING_400_HINTS)
            non_thinking_400 = any(hint in body_lower for hint in _NON_THINKING_400_HINTS)
            if (
                status == 400
                and "thinking" in payload
                and not stripped_thinking
                and not non_thinking_400
                and (known_thinking is None or "thinking" in body_lower)
            ):
                payload = {k: v for k, v in payload.items() if k != "thinking"}
                stripped_thinking = True
                if explicit_thinking_400:
                    self._set_supports_thinking(eff_model, False)
                continue

            # Non-retryable client auth/billing/not-found/bad-request errors (#19)
            if status in (401, 402, 403):
                raise LLMAuthError(
                    f"HTTP {status} authentication/billing error from {self.base_url}: "
                    f"{_snippet(resp.text)}",
                    status_code=status,
                )
            if status in (400, 404):
                raise LLMRequestError(
                    f"HTTP {status} non-retryable request error from {self.base_url}: "
                    f"{_snippet(resp.text)}",
                    status_code=status,
                )

            # Retryable 429 rate-limit respecting Retry-After (#19)
            if status == 429:
                retry_after = parse_retry_after(resp.headers, cap=self.max_retry_after)
                wait_seconds = max(wait_seconds, retry_after)
                last_err = LLMRateLimitError(
                    f"HTTP 429 rate limited by {self.base_url}: {_snippet(resp.text)}",
                    status_code=429,
                )
            elif status in (408, 500, 502, 503, 504):
                last_err = LLMClientError(
                    f"HTTP {status} transient server error from {self.base_url}: "
                    f"{_snippet(resp.text)}",
                    status_code=status,
                )
            else:
                raise LLMRequestError(
                    f"HTTP {status} unexpected error from {self.base_url}: {_snippet(resp.text)}",
                    status_code=status,
                )

            attempt += 1
            if attempt < self.max_retries and wait_seconds > 0:
                await self._sleep(wait_seconds)

        if last_err is not None:
            raise last_err
        raise LLMClientError("LLM request failed after exhausting retries.")


# ---------------------------------------------------------------------------
# Realistic multi-language / inline-tag-aware Mock LLM Client (#24)
# ---------------------------------------------------------------------------

_TAG_SPLIT_RE = re.compile(
    r"(<(?:cite|fn|cmd)\b[^>]*>.*?</(?:cite|fn|cmd)\s*>|<[^>]+>)",
    re.DOTALL,
)
_BATCH_ITEM_RE = re.compile(
    r"\[\[(\d+)\]\]\s*(.*?)"
    r"(?=\n+(?:\[Section:|\[Prev context:|\[Next context:|\[\[\d+\]\])|\Z)",
    re.DOTALL,
)
_GLOSSARY_LINE_RE = re.compile(r"^\s*-\s*(.+?)\s*->\s*([^\(\n]+)", re.MULTILINE)


class MockLLMClient(AsyncLLMClient):
    """Deterministic multi-language, inline-tag-preserving mock LLM for offline integration tests.

    Unlike v1's Chinese-only equal-length filler (#24), this mock produces realistic
    target-script translations (zh, ja with Kana, ko with Hangul, en, fr, de, ru),
    preserves inline tags/IDs & numbers, honors glossary terms, and supports configurable
    latency or custom handlers for testing retries, Critic passes, and cancellation.
    """

    def __init__(
        self,
        *,
        model: str = "mock-academic-v2",
        base_url: str = "https://mock.local/v1",
        target_lang: str = "zh",
        delay_seconds: float = 0.0,
        ledger: TokenLedgerStore | None = None,
        handler: Callable[[Sequence[dict[str, Any]], str], str | Awaitable[str]] | None = None,
        vision_handler: Callable[[str, bytes, str], str | Awaitable[str]] | None = None,
    ) -> None:
        self.provider = "mock"
        self.base_url = base_url
        self.model = model
        self.target_lang = target_lang
        self.delay_seconds = delay_seconds
        self.ledger = ledger
        self.handler = handler
        self.vision_handler = vision_handler
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _extract_text_from_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return "\n".join(parts)
        return str(content or "")

    def _detect_target_from_messages(self, messages: Sequence[dict[str, Any]]) -> str:
        joined = "\n".join(self._extract_text_from_content(m.get("content", "")) for m in messages)
        for marker, code in (
            ("日本語", "ja"),
            ("한국어", "ko"),
            ("Français", "fr"),
            ("Deutsch", "de"),
            ("Русский", "ru"),
            ("简体中文", "zh"),
            ("English", "en"),
        ):
            if marker in joined:
                return code
        return self.target_lang

    def _translate_plain_piece(
        self,
        text: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> str:
        if not text.strip():
            return text

        # Preserve leading/trailing whitespace so tags stay well spaced
        lead = text[: len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()) :]
        core = text.strip()

        if not any(ch.isalpha() for ch in core):
            return text

        # Apply glossary terms inside core first (longest-first)
        applied_terms: list[str] = []
        for src_term in sorted(glossary.keys(), key=len, reverse=True):
            pat = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(src_term) + r"(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            if pat.search(core):
                applied_terms.append(glossary[src_term])

        # Preserve significant numbers (>=10 or decimal)
        nums = [
            n
            for n in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", core)
            if "." in n or len(n.replace(",", "").lstrip("0")) > 1
        ]
        num_suffix = (" " + " ".join(nums)) if nums else ""
        term_str = (" " + "、".join(dict.fromkeys(applied_terms))) if applied_terms else ""
        is_short = len(core) <= 28

        if target_lang == "zh":
            base = (
                f"{term_str.strip() or '核心概念'}{num_suffix}"
                if is_short
                else f"本文系统分析了所提方法在实验中的表现{term_str}{num_suffix}。"
            )
        elif target_lang == "ja":
            base = (
                f"{term_str.strip() or '主要な手法'}{num_suffix}"
                if is_short
                else f"本研究では提案手法の評価と分析を行います{term_str}{num_suffix}。"
            )
        elif target_lang == "ko":
            base = (
                f"{term_str.strip() or '핵심 기법'}{num_suffix}"
                if is_short
                else f"본 연구에서는 제안한 방법의 실험 결과를 분석합니다{term_str}{num_suffix}."
            )
        elif target_lang == "ru":
            base = (
                f"{term_str.strip() or 'основной метод'}{num_suffix}"
                if is_short
                else f"В исследовании анализируется предложенный метод{term_str}{num_suffix}."
            )
        elif target_lang == "fr":
            base = (
                f"{term_str.strip() or 'méthode clé'}{num_suffix}"
                if is_short
                else f"Cette étude analyse la méthode proposée{term_str}{num_suffix}."
            )
        elif target_lang == "de":
            base = (
                f"{term_str.strip() or 'Kernmethode'}{num_suffix}"
                if is_short
                else f"Diese Studie analysiert die vorgeschlagene Methode{term_str}{num_suffix}."
            )
        else:  # en and other Latin languages
            base = (
                f"{term_str.strip() or 'key concept'}{num_suffix}"
                if is_short
                else (
                    f"This study systematically analyzes the proposed method"
                    f"{term_str}{num_suffix}."
                )
            )

        return f"{lead}{base}{trail}"

    def _translate_tagged(
        self,
        tagged: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> str:
        pieces = _TAG_SPLIT_RE.split(tagged)
        out: list[str] = []
        for piece in pieces:
            if not piece:
                continue
            if piece.startswith("<") and piece.endswith(">"):
                out.append(piece)
            else:
                out.append(self._translate_plain_piece(piece, target_lang, glossary))
        return "".join(out)

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        stage: str = "translate",
        job_id: str = "",
        doc_id: str = "",
    ) -> LLMResponse:
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)

        eff_model = (model or self.model).strip()
        self.calls.append(
            {
                "stage": stage,
                "model": eff_model,
                "messages": list(messages),
                "job_id": job_id,
                "doc_id": doc_id,
            }
        )

        if self.handler is not None:
            result = self.handler(messages, stage)
            content = await result if asyncio.iscoroutine(result) else str(result)
        else:
            user_msg = (
                self._extract_text_from_content(messages[-1].get("content", ""))
                if messages
                else ""
            )
            tgt_lang = self._detect_target_from_messages(messages)
            glossary = {
                m.group(1).strip().casefold(): m.group(2).strip()
                for m in _GLOSSARY_LINE_RE.finditer(user_msg)
            }
            if stage == "glossary":
                items = _BATCH_ITEM_RE.findall(user_msg)
                lines: list[str] = []
                for idx_s, term in items:
                    t_clean = term.strip()
                    if tgt_lang == "zh":
                        lines.append(f"[[{idx_s}]] {t_clean}术语")
                    elif tgt_lang == "ja":
                        lines.append(f"[[{idx_s}]] {t_clean}の用語")
                    elif tgt_lang == "ko":
                        lines.append(f"[[{idx_s}]] {t_clean} 용어")
                    else:
                        lines.append(f"[[{idx_s}]] {t_clean} ({tgt_lang})")
                content = "\n".join(lines) if lines else "[[1]] 术语"
            elif stage == "critic":
                # Extract draft translation and return polished version preserving tags
                draft_marker = "Draft translation:\n"
                if draft_marker in user_msg:
                    draft = user_msg.split(draft_marker, 1)[1].strip()
                    content = draft
                else:
                    content = self._translate_tagged(user_msg, tgt_lang, glossary)
            else:
                batch_items = _BATCH_ITEM_RE.findall(user_msg)
                if batch_items and "Segments to translate:" in user_msg:
                    segment_part = user_msg.split("Segments to translate:", 1)[1]
                    seg_items = _BATCH_ITEM_RE.findall(segment_part)
                    content = "\n".join(
                        f"[[{idx_s}]] {self._translate_tagged(seg.strip(), tgt_lang, glossary)}"
                        for idx_s, seg in seg_items
                    )
                else:
                    # Single segment translation
                    seg = user_msg.split("\n\n")[-1].strip()
                    content = self._translate_tagged(seg, tgt_lang, glossary)

        pt = estimate_messages_tokens(messages)
        ct = estimate_tokens(content)
        resp = LLMResponse(
            content=content,
            model=eff_model,
            endpoint=self.base_url,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            usage_estimated=False,
            latency_ms=1.0,
            finish_reason="stop",
        )
        if self.ledger is not None:
            self.ledger.record(
                stage=stage,
                model=resp.model,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                job_id=job_id,
                doc_id=doc_id,
                provider=self.provider,
                endpoint=self.base_url,
                latency_ms=resp.latency_ms,
            )
        return resp

    def _default_mock_vision_response(self, prompt: str, tgt_lang: str) -> str:
        low = prompt.lower()
        if "table" in low and "cells" in low:
            if tgt_lang == "zh":
                payload = {
                    "num_rows": 2,
                    "num_cols": 2,
                    "is_three_line": True,
                    "cells": [
                        {
                            "row": 0,
                            "col": 0,
                            "is_header": True,
                            "source": "Method",
                            "translated": "方法",
                        },
                        {
                            "row": 0,
                            "col": 1,
                            "is_header": True,
                            "source": "Score",
                            "translated": "得分",
                        },
                        {
                            "row": 1,
                            "col": 0,
                            "is_header": False,
                            "source": "Proposed Model",
                            "translated": "所提模型",
                        },
                        {
                            "row": 1,
                            "col": 1,
                            "is_header": False,
                            "source": "94.2",
                            "translated": "94.2",
                        },
                    ],
                }
            else:
                payload = {
                    "num_rows": 2,
                    "num_cols": 2,
                    "is_three_line": True,
                    "cells": [
                        {
                            "row": 0,
                            "col": 0,
                            "is_header": True,
                            "source": "Method",
                            "translated": f"Method ({tgt_lang})",
                        },
                        {
                            "row": 0,
                            "col": 1,
                            "is_header": True,
                            "source": "Score",
                            "translated": f"Score ({tgt_lang})",
                        },
                        {
                            "row": 1,
                            "col": 0,
                            "is_header": False,
                            "source": "Proposed Model",
                            "translated": f"Proposed Model ({tgt_lang})",
                        },
                        {
                            "row": 1,
                            "col": 1,
                            "is_header": False,
                            "source": "94.2",
                            "translated": "94.2",
                        },
                    ],
                }
            return json.dumps(payload, ensure_ascii=False)

        if "equation" in low or "latex" in low:
            desc = (
                "交叉熵损失函数定义。"
                if tgt_lang == "zh"
                else f"Cross-entropy loss definition ({tgt_lang})."
            )
            return json.dumps(
                {
                    "latex": r"\mathcal{L}(\theta) = -\sum_{i=1}^{N} y_i \log p_\theta(x_i)",
                    "description": desc,
                },
                ensure_ascii=False,
            )

        if tgt_lang == "zh":
            fig_payload = {
                "annotations": [
                    {"source": "Input Encoder", "translated": "输入编码器", "role": "label"},
                    {"source": "Attention Layer", "translated": "注意力层", "role": "label"},
                ],
                "summary": "模型整体架构示意图。",
            }
        else:
            fig_payload = {
                "annotations": [
                    {
                        "source": "Input Encoder",
                        "translated": f"Input Encoder ({tgt_lang})",
                        "role": "label",
                    },
                    {
                        "source": "Attention Layer",
                        "translated": f"Attention Layer ({tgt_lang})",
                        "role": "label",
                    },
                ],
                "summary": f"Overview diagram ({tgt_lang}).",
            }
        return json.dumps(fig_payload, ensure_ascii=False)

    async def chat_vision(
        self,
        *,
        prompt: str,
        image_png_bytes: bytes,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float | None = None,
        thinking: bool | None = None,
        image_detail: str = "high",
        stage: str = "vlm",
        job_id: str = "",
        doc_id: str = "",
    ) -> LLMResponse:
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if not image_png_bytes:
            raise ValueError("image_png_bytes must not be empty.")

        eff_model = (model or self.model).strip()
        messages = build_vision_messages(
            prompt=prompt,
            image_png_bytes=image_png_bytes,
            system_prompt=system_prompt,
            image_detail=image_detail,
        )
        self.calls.append(
            {
                "stage": stage,
                "model": eff_model,
                "prompt": prompt,
                "image_bytes_len": len(image_png_bytes),
                "image_detail": image_detail,
                "job_id": job_id,
                "doc_id": doc_id,
            }
        )

        if self.vision_handler is not None:
            result = self.vision_handler(prompt, image_png_bytes, stage)
            content = await result if asyncio.iscoroutine(result) else str(result)
        elif self.handler is not None:
            result = self.handler(messages, stage)
            content = await result if asyncio.iscoroutine(result) else str(result)
        else:
            tgt_lang = self._detect_target_from_messages(messages)
            content = self._default_mock_vision_response(prompt, tgt_lang)

        pt = estimate_messages_tokens(messages)
        ct = estimate_tokens(content)
        resp = LLMResponse(
            content=content,
            model=eff_model,
            endpoint=self.base_url,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            usage_estimated=False,
            latency_ms=1.0,
            finish_reason="stop",
        )
        if self.ledger is not None:
            self.ledger.record(
                stage=stage,
                model=resp.model,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                job_id=job_id,
                doc_id=doc_id,
                provider=self.provider,
                endpoint=self.base_url,
                latency_ms=resp.latency_ms,
            )
        return resp
