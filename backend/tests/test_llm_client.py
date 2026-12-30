"""Async HTTP tests for OpenAICompatibleLLMClient (#19, #20) using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.brain.client import (
    LLMAuthError,
    LLMClientError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponseError,
    OpenAICompatibleLLMClient,
    parse_retry_after,
)
from app.db import TokenLedgerStore, WorkbenchDB


def _ok_payload(content: str = "Translated text", *, with_usage: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    if with_usage:
        body["usage"] = {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_tokens_details": {"cached_tokens": 20},
        }
    return body


@pytest.mark.asyncio
async def test_thinking_400_stripped_without_burning_retry_quota_and_cached(
    tmp_path: Path,
) -> None:
    """V1 regression #19: 400 on `thinking` succeeds with max_retries=1 & caches per endpoint."""
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "thinking" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument supplied: thinking"}},
            )
        return httpx.Response(200, json=_ok_payload("成功"))

    with WorkbenchDB(tmp_path / "caps.db") as db:
        transport = httpx.MockTransport(handler)
        async with OpenAICompatibleLLMClient(
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            provider="openai",
            max_retries=1,  # Probe quota = 1; stripping `thinking` must NOT consume it!
            db=db,
            transport=transport,
        ) as client:
            r1 = await client.chat([{"role": "user", "content": "Hello"}])
            assert r1.content == "成功"
            assert client.get_supports_thinking("gpt-4o-mini") is False

            # Subsequent calls on same client send ZERO `thinking` params (no wasted 400!)
            r2 = await client.chat([{"role": "user", "content": "World"}])
            assert r2.content == "成功"

        assert len(seen_payloads) == 3  # Call 1 (400 with thinking -> 200 without) + Call 2 (200)
        assert "thinking" in seen_payloads[0]
        assert "thinking" not in seen_payloads[1]
        assert "thinking" not in seen_payloads[2]

        # Fresh client backed by same SQLite DB inherits cached capability -> 0 initial 400s!
        transport2 = httpx.MockTransport(handler)
        async with OpenAICompatibleLLMClient(
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            provider="openai",
            max_retries=1,
            db=db,
            transport=transport2,
        ) as client2:
            r3 = await client2.chat([{"role": "user", "content": "Third"}])
            assert r3.content == "成功"
        assert len(seen_payloads) == 4
        assert "thinking" not in seen_payloads[3]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 402, 403])
async def test_auth_billing_errors_do_not_retry(status_code: int) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"error": {"message": "denied"}})

    async with OpenAICompatibleLLMClient(
        api_key="sk-bad",
        base_url="https://api.deepseek.com",
        max_retries=4,
        base_backoff=0.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(LLMAuthError) as exc_info:
            await client.chat([{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == status_code
    assert calls == 1


@pytest.mark.asyncio
async def test_404_and_non_param_400_do_not_blindly_retry() -> None:
    calls_404 = 0

    def handler_404(_request: httpx.Request) -> httpx.Response:
        nonlocal calls_404
        calls_404 += 1
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    async with OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        max_retries=4,
        base_backoff=0.0,
        transport=httpx.MockTransport(handler_404),
    ) as client:
        with pytest.raises(LLMRequestError) as exc_info:
            await client.chat([{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == 404
    assert calls_404 == 1

    calls_400 = 0

    def handler_400(_request: httpx.Request) -> httpx.Response:
        nonlocal calls_400
        calls_400 += 1
        return httpx.Response(
            400,
            json={"error": {"message": "context_length_exceeded: maximum context length"}},
        )

    async with OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        max_retries=4,
        base_backoff=0.0,
        transport=httpx.MockTransport(handler_400),
    ) as client:
        with pytest.raises(LLMRequestError) as exc_info:
            await client.chat([{"role": "user", "content": "too long"}])
    assert exc_info.value.status_code == 400
    assert calls_400 == 1


@pytest.mark.asyncio
async def test_429_respects_retry_after_and_cap() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "12.5"}, text="rate limited")
        if attempts == 2:
            # Exceeds cap (20.0) -> must clamp to 20.0
            return httpx.Response(429, headers={"Retry-After": "120"}, text="rate limited")
        return httpx.Response(200, json=_ok_payload("recovered"))

    async with OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        max_retries=3,
        max_retry_after=20.0,
        base_backoff=1.0,
        sleep_fn=fake_sleep,
        transport=httpx.MockTransport(handler),
    ) as client:
        resp = await client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "recovered"
    assert attempts == 3
    assert sleeps == [12.5, 20.0]

    # Exhausting 429 raises LLMRateLimitError
    async with OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        max_retries=2,
        base_backoff=0.0,
        sleep_fn=fake_sleep,
        transport=httpx.MockTransport(lambda _: httpx.Response(429, headers={"Retry-After": "1"})),
    ) as client:
        with pytest.raises(LLMRateLimitError):
            await client.chat([{"role": "user", "content": "hi"}])

    # HTTP-date format Retry-After parsing
    future_dt = datetime.now(UTC) + timedelta(seconds=15)
    parsed = parse_retry_after({"Retry-After": format_datetime(future_dt, usegmt=True)}, cap=60.0)
    assert 5.0 <= parsed <= 20.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_resp",
    [
        httpx.Response(200, text=""),
        httpx.Response(200, text="   \n  "),
        httpx.Response(200, text="<html>Gateway OK</html>"),
        httpx.Response(200, json={"id": "abc"}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
    ],
)
async def test_200_empty_or_malformed_choices_raises_explicit_error(
    raw_resp: httpx.Response,
) -> None:
    """V1 regression #19: HTTP 200 with empty body or missing choices raises LLMResponseError."""
    async with OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        max_retries=2,
        transport=httpx.MockTransport(lambda _: raw_resp),
    ) as client:
        with pytest.raises(LLMResponseError) as exc_info:
            await client.chat([{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == 200


@pytest.mark.asyncio
async def test_lifecycle_close_and_immediate_task_cancel(tmp_path: Path) -> None:
    """V1 regression #19 & #20: aclose closes AsyncClient; Task.cancel interrupts immediately."""
    started = asyncio.Event()

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10.0)
        return httpx.Response(200, json=_ok_payload("late"))

    client = OpenAICompatibleLLMClient(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(slow_handler),
    )
    task = asyncio.create_task(client.chat([{"role": "user", "content": "wait"}]))
    await started.wait()

    t0 = asyncio.get_running_loop().time()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = asyncio.get_running_loop().time() - t0
    assert elapsed < 0.5  # Cancelled immediately, never waited 10s!

    assert client.is_closed is False
    await client.aclose()
    assert client.is_closed is True
    with pytest.raises(LLMClientError):
        await client.chat([{"role": "user", "content": "after close"}])

    # Token usage + ledger recording (both exact usage & estimated fallback)
    with WorkbenchDB(tmp_path / "ledger.db") as db:
        ledger = TokenLedgerStore(db)
        responses = iter(
            [
                httpx.Response(200, json=_ok_payload("ok1", with_usage=True)),
                httpx.Response(200, json=_ok_payload("ok2", with_usage=False)),
            ]
        )
        async with OpenAICompatibleLLMClient(
            api_key="sk-test",
            base_url="https://api.deepseek.com",
            model="gpt-4o-mini",
            price_per_million_input=1.0,
            price_per_million_output=2.0,
            db=db,
            ledger=ledger,
            transport=httpx.MockTransport(lambda _: next(responses)),
        ) as c2:
            r1 = await c2.chat(
                [{"role": "user", "content": "Hello"}],
                stage="translate",
                job_id="job-1",
                doc_id="doc-1",
            )
            r2 = await c2.chat(
                [{"role": "user", "content": "Second call without usage"}],
                stage="critic",
                job_id="job-1",
                doc_id="doc-1",
            )
        assert r1.usage_estimated is False
        assert r1.cached_tokens == 20
        assert r2.usage_estimated is True
        summary = ledger.summarize(job_id="job-1")
        assert summary.calls == 2
        assert summary.estimated_calls == 1
        assert summary.total_cost > 0.0


@pytest.mark.asyncio
async def test_unrelated_400_does_not_retry_or_poison_confirmed_thinking_cache(
    tmp_path: Path,
) -> None:
    """V1 regression #19: unrelated 400 (`invalid_request_error`) must not retry or poison cache."""
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(200, json=_ok_payload("ok"))
        return httpx.Response(
            400,
            json={"error": {"type": "invalid_request_error", "message": "content exists risk"}},
        )

    with WorkbenchDB(tmp_path / "cap_guard.db") as db:
        async with OpenAICompatibleLLMClient(
            api_key="sk-test",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            db=db,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.chat([{"role": "user", "content": "probe"}])
            assert client.get_supports_thinking("deepseek-chat") is True

            with pytest.raises(LLMRequestError) as exc_info:
                await client.chat([{"role": "user", "content": "flagged"}])
            assert exc_info.value.status_code == 400
            # No blind retry on confirmed endpoint, and capability remains True!
            assert len(seen_bodies) == 2
            assert client.get_supports_thinking("deepseek-chat") is True

    # Also test opaque 400 on unconfirmed endpoint where stripped retry STILL fails 400:
    # must raise LLMRequestError without poisoning endpoint_capabilities with False.
    with WorkbenchDB(tmp_path / "cap_opaque.db") as db2:
        async with OpenAICompatibleLLMClient(
            api_key="sk-test",
            base_url="https://custom.gateway/v1",
            model="custom-model",
            db=db2,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    400,
                    json={"error": {"type": "invalid_request_error", "message": "bad payload"}},
                )
            ),
        ) as client2:
            with pytest.raises(LLMRequestError):
                await client2.chat([{"role": "user", "content": "hi"}])
            assert client2.get_supports_thinking("custom-model") is None


@pytest.mark.asyncio
async def test_ollama_empty_api_key_and_case_insensitive_retry_after() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json=_ok_payload("local ok"))

    async with OpenAICompatibleLLMClient(
        api_key="",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5:14b",
        provider="ollama",
        transport=httpx.MockTransport(handler),
    ) as client:
        resp = await client.chat([{"role": "user", "content": "hello"}])
    assert resp.content == "local ok"
    assert "authorization" not in {k.lower() for k in seen_headers[0]}

    assert parse_retry_after({"RETRY-AFTER": "7.5"}, cap=60.0) == 7.5


@pytest.mark.asyncio
async def test_deepseek_auto_dynamic_pricing_records_cny_peak_and_offpeak_with_cache(
    tmp_path: Path,
) -> None:
    """Verify OpenAICompatibleLLMClient applies live Beijing-time CNY pricing + cache hits."""
    from datetime import datetime, timedelta, timezone

    bj = timezone(timedelta(hours=8))
    clock_state = {"now": datetime(2026, 12, 28, 22, 0, tzinfo=bj)}  # Mon 22:00 -> off-peak

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": "译文结果"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1_000_000,
                    "completion_tokens": 500_000,
                    "total_tokens": 1_500_000,
                    "prompt_cache_hit_tokens": 400_000,
                },
            },
        )

    with WorkbenchDB(tmp_path / "ds_pricing.db") as db:
        ledger = TokenLedgerStore(db)
        async with OpenAICompatibleLLMClient(
            api_key="sk-ds-test",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            provider="deepseek",
            auto_deepseek_pricing=True,
            pricing_clock=lambda: clock_state["now"],
            db=db,
            ledger=ledger,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.chat(
                [{"role": "user", "content": "off-peak call"}],
                stage="translate",
                job_id="job-ds",
            )
            # Advance clock into peak period (Mon 10:00 UTC+8)
            clock_state["now"] = datetime(2026, 12, 28, 10, 0, tzinfo=bj)
            await client.chat(
                [{"role": "user", "content": "peak call"}],
                stage="translate",
                job_id="job-ds",
            )

        entries = ledger.list_entries(job_id="job-ds")
        assert len(entries) == 2
        assert entries[0].currency == "CNY"
        assert entries[0].cost_usd == pytest.approx(2.608, abs=1e-8)
        assert entries[1].currency == "CNY"
        assert entries[1].cost_usd == pytest.approx(5.216, abs=1e-8)
        summary = ledger.summarize(job_id="job-ds")
        assert summary.currency == "CNY"
        assert summary.cached_tokens == 800_000
        assert summary.total_cost == pytest.approx(7.824, abs=1e-8)
