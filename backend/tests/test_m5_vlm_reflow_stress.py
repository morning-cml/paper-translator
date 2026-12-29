"""Comprehensive M5 test suite: VLM hard-region channel, reflowable bilingual PDF/HTML,
large-document stress stability, GBK-safe diagnostics, and Workbench M5 API integration.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx
import pymupdf
import pytest
from PIL import Image

from app.api.security import AUTH_HEADER_NAME
from app.brain.client import (
    MockLLMClient,
    OpenAICompatibleLLMClient,
    estimate_messages_tokens,
)
from app.brain.pipeline import TranslationBrain
from app.config import AppConfig, load_config
from app.db.database import WorkbenchDB
from app.db.ledger import TokenLedgerStore
from app.ir.enums import AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BBox,
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    PageNode,
    SectionNode,
    SourceAnchor,
    TableCell,
    TableGrid,
    TextStyle,
)
from app.main import create_app
from app.tracks.pdf.fonts import FontFallbackEngine
from app.tracks.pdf.pipeline import PdfPipelineOptions, TrackBPdfPipeline
from app.tracks.pdf.reflow import (
    ReflowPdfOptions,
    render_bilingual_html,
    render_bilingual_reflow_pdf,
    sanitize_href,
)
from app.tracks.pdf.vlm import (
    VlmEnhancementOptions,
    crop_region_png,
    enhance_pdf_ir_with_vlm,
    identify_vlm_hard_regions,
)
from eval.metrics import evaluate_links_and_toc, evaluate_text_layer_cleanliness
from eval.stress_100p import run_stress_benchmark

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sample_png_bytes(width: int = 64, height: int = 48) -> bytes:
    img = Image.new("RGB", (width, height), color=(240, 244, 250))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_hard_region_pdf(pdf_path: Path) -> Path:
    """Create a 1-page PDF with a booktabs table, display equation, and raster figure."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612.0, height=792.0)
        page.insert_text(
            pymupdf.Point(54.0, 64.0),
            "Vision Enhanced Document Test",
            fontname="hebo",
            fontsize=15.0,
        )
        page.insert_text(
            pymupdf.Point(54.0, 92.0),
            "1. Introduction",
            fontname="hebo",
            fontsize=12.0,
        )
        page.insert_text(
            pymupdf.Point(54.0, 112.0),
            "This test document evaluates complex tables, display equations, and diagrams.",
            fontname="helv",
            fontsize=10.0,
        )

        # Booktabs three-line table (y=140..210)
        page.draw_line(pymupdf.Point(54, 140), pymupdf.Point(420, 140), width=1.1)
        page.insert_text(pymupdf.Point(60, 154), "Method", fontname="hebo", fontsize=9.5)
        page.insert_text(pymupdf.Point(240, 154), "Score", fontname="hebo", fontsize=9.5)
        page.draw_line(pymupdf.Point(54, 160), pymupdf.Point(420, 160), width=0.7)
        page.insert_text(pymupdf.Point(60, 176), "Baseline", fontname="helv", fontsize=9.5)
        page.insert_text(pymupdf.Point(240, 176), "88.4", fontname="helv", fontsize=9.5)
        page.insert_text(pymupdf.Point(60, 194), "Proposed", fontname="helv", fontsize=9.5)
        page.insert_text(pymupdf.Point(240, 194), "94.2", fontname="helv", fontsize=9.5)
        page.draw_line(pymupdf.Point(54, 202), pymupdf.Point(420, 202), width=1.1)

        # Display equation region (y=240..275)
        page.insert_text(
            pymupdf.Point(120, 260),
            "L(theta) = -sum y_i log p(x_i)   (1)",
            fontname="heit",
            fontsize=11.0,
        )

        # Raster figure diagram (y=310..440)
        img_bytes = _make_sample_png_bytes(180, 110)
        page.insert_image(pymupdf.Rect(54, 310, 320, 440), stream=img_bytes)

        doc.save(str(pdf_path))
    finally:
        doc.close()
    return pdf_path


# ---------------------------------------------------------------------------
# 1. VLM Vision Client & Layered VLM Config Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vlm_vision_client_payload_ledger_and_thinking_cache(tmp_path: Path) -> None:
    db = WorkbenchDB(tmp_path / "vlm_client.db")
    ledger = TokenLedgerStore(db)
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "thinking" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument: thinking"}},
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": '{"latex": "E=mc^2", "description": "质能方程"}'},
                        "finish_reason": "stop",
                    }
                ],
                # Omit `usage` to verify sane image-aware token estimation
            },
        )

    client = OpenAICompatibleLLMClient(
        api_key="sk-test-vlm-key-123456",
        base_url="https://vlm.example.com/v1",
        model="gpt-4o-mini",
        provider="openai",
        max_retries=1,
        db=db,
        ledger=ledger,
        transport=httpx.MockTransport(handler),
    )
    try:
        png = _make_sample_png_bytes(120, 80)
        resp1 = await client.chat_vision(
            prompt="Extract equation LaTeX.",
            image_png_bytes=png,
            system_prompt="Return JSON only.",
            image_detail="high",
            stage="vlm",
            job_id="job_vlm_1",
            doc_id="doc_vlm_1",
        )
        assert '"latex"' in resp1.content
        assert resp1.usage_estimated is True
        # Must use vision tile approximation (~765 + prompt text), NOT base64 char count!
        assert 500 <= resp1.prompt_tokens <= 1500
        assert client.get_supports_thinking("gpt-4o-mini") is False

        # Validate OpenAI-compatible multimodal structure on wire
        user_msg = seen_payloads[1]["messages"][-1]
        assert isinstance(user_msg["content"], list)
        img_parts = [p for p in user_msg["content"] if p.get("type") == "image_url"]
        assert len(img_parts) == 1
        assert img_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert img_parts[0]["image_url"]["detail"] == "high"

        # Second call MUST remember supports_thinking=False and send zero 400s
        seen_before = len(seen_payloads)
        await client.chat_vision(
            prompt="Second equation.",
            image_png_bytes=png,
            stage="vlm",
            job_id="job_vlm_1",
            doc_id="doc_vlm_1",
        )
        assert len(seen_payloads) == seen_before + 1
        assert "thinking" not in seen_payloads[-1]

        summary = ledger.summarize(job_id="job_vlm_1")
        assert summary.calls == 2
        assert "vlm" in summary.by_stage
        assert summary.by_stage["vlm"]["calls"] == 2
    finally:
        await client.aclose()
        db.close()


@pytest.mark.asyncio
async def test_vlm_vision_client_rate_limit_and_immediate_cancel() -> None:
    attempts = 0
    slept: list[float] = []

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [{"message": {"content": '{"summary": "ok"}'}}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 20, "total_tokens": 820},
            },
        )

    client = OpenAICompatibleLLMClient(
        api_key="sk-test-rate-limit-9999",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        send_thinking_param=False,
        max_retries=2,
        base_backoff=0.1,
        sleep_fn=fake_sleep,
        transport=httpx.MockTransport(handler),
    )
    try:
        resp = await client.chat_vision(
            prompt="Read figure", image_png_bytes=_make_sample_png_bytes()
        )
        assert resp.total_tokens == 820
        assert slept == [3.0]
    finally:
        await client.aclose()

    # Immediate cancellation (#20)
    slow_mock = MockLLMClient(delay_seconds=5.0)
    task = asyncio.create_task(
        slow_mock.chat_vision(prompt="Slow vision", image_png_bytes=_make_sample_png_bytes())
    )
    await asyncio.sleep(0.02)
    t0 = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (time.perf_counter() - t0) < 0.5


def test_vlm_config_layering_redaction_and_provider_isolation(tmp_path: Path) -> None:
    # Default must be disabled
    default_cfg = AppConfig()
    assert default_cfg.enable_vlm is False

    # Same endpoint reuses main key, overrides vlm_model cleanly
    same_cfg = AppConfig(
        provider="openai",
        api_key="sk-main-secret-1111111",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        vlm_model="gpt-4o",
    )
    conn_same = same_cfg.resolve_vlm_connection()
    assert conn_same["same_endpoint"] is True
    assert conn_same["api_key"] == "sk-main-secret-1111111"
    assert conn_same["model"] == "gpt-4o"

    # Separate VLM provider MUST NOT leak main provider's api_key!
    diff_prov_cfg = AppConfig(
        provider="deepseek",
        api_key="sk-deepseek-secret-999999",
        vlm_provider="openai",
        vlm_model="gpt-4o",
    )
    conn_diff = diff_prov_cfg.resolve_vlm_connection()
    assert conn_diff["same_endpoint"] is False
    assert conn_diff["api_key"] == ""
    assert conn_diff["base_url"] == "https://api.openai.com/v1"

    # Separate VLM base_url MUST NOT leak main api_key either!
    diff_url_cfg = AppConfig(
        provider="openai",
        api_key="sk-main-secret-999999",
        vlm_base_url="https://custom-vlm.internal/v1",
        vlm_model="qwen-vl-max",
    )
    assert diff_url_cfg.resolve_vlm_connection()["api_key"] == ""

    # Redaction masks both api_key and vlm_api_key
    both_cfg = AppConfig(
        api_key="sk-main-1234567890",
        vlm_api_key="sk-vlm-0987654321",
    )
    redacted = both_cfg.redacted_dict()
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["vlm_api_key"] == "***REDACTED***"

    # Rule #23: persisted empty vlm_api_key="" MUST NOT overwrite PAPER_TRANSLATOR_VLM_API_KEY
    cfg_json = tmp_path / "config.json"
    cfg_json.write_text(
        json.dumps({"provider": "deepseek", "vlm_api_key": "", "enable_vlm": True}),
        encoding="utf-8",
    )
    loaded = load_config(
        config_path=cfg_json,
        env={"PAPER_TRANSLATOR_VLM_API_KEY": "sk-env-vlm-secret-7777"},
    )
    assert loaded.vlm_api_key == "sk-env-vlm-secret-7777"
    assert loaded.enable_vlm is True

    # Multimodal token estimation ignores giant base64 length
    fake_b64 = "A" * 200_000
    est = estimate_messages_tokens(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract table."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{fake_b64}",
                            "detail": "low",
                        },
                    },
                ],
            }
        ]
    )
    assert est < 200


# ---------------------------------------------------------------------------
# 2. VLM Hard-Region Cropping, Enhancement & Strict Graceful Fallback
# ---------------------------------------------------------------------------


def test_vlm_crop_region_png_normal_and_rotated_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "rotations.pdf"
    doc = pymupdf.open()
    try:
        for rot in (0, 90, 180, 270):
            pg = doc.new_page(width=400.0, height=600.0)
            pg.insert_text(pymupdf.Point(80, 120), f"Rotation {rot}", fontsize=14.0)
            pg.set_rotation(rot)
        doc.save(str(pdf_path))
    finally:
        doc.close()

    doc = pymupdf.open(str(pdf_path))
    try:
        for pno in range(4):
            pg = doc[pno]
            box = BBox(
                x0=20.0,
                y0=20.0,
                x1=min(220.0, pg.rect.width - 10),
                y1=min(180.0, pg.rect.height - 10),
            )
            png = crop_region_png(pg, box, dpi=240, max_side_px=400)
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            with Image.open(io.BytesIO(png)) as im:
                assert im.width > 10 and im.height > 10
                assert max(im.width, im.height) <= 402
    finally:
        doc.close()


@pytest.mark.asyncio
async def test_vlm_enhance_table_equation_and_figure_non_destructive(tmp_path: Path) -> None:
    pdf_path = _create_hard_region_pdf(tmp_path / "hard.pdf")
    db = WorkbenchDB(tmp_path / "vlm_enhance.db")
    ledger = TokenLedgerStore(db)

    locked_cell_block = BlockNode(
        block_id="tbl_r0c0",
        block_type=BlockType.PARAGRAPH,
        spans=[InlineSpan(span_id="tbl_r0c0_s0", text="Method")],
        translated_spans=[InlineSpan(span_id="tbl_r0c0_t0", text="人工锁定表头")],
        user_locked=True,
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=54, y0=140, x1=230, y1=160),
            )
        ],
    )
    unlocked_cell_block = BlockNode(
        block_id="tbl_r1c0",
        block_type=BlockType.PARAGRAPH,
        spans=[InlineSpan(span_id="tbl_r1c0_s0", text="Proposed")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=54, y0=162, x1=230, y1=200),
            )
        ],
    )
    tbl_block = BlockNode(
        block_id="b_tbl",
        block_type=BlockType.TABLE,
        translatable=False,
        table=TableGrid(
            num_rows=2,
            num_cols=2,
            is_three_line=True,
            cells=[
                TableCell(
                    row=0,
                    col=0,
                    is_header=True,
                    bbox=BBox(x0=54, y0=140, x1=230, y1=160),
                    blocks=[locked_cell_block],
                ),
                TableCell(
                    row=1,
                    col=0,
                    is_header=False,
                    bbox=BBox(x0=54, y0=162, x1=230, y1=200),
                    blocks=[unlocked_cell_block],
                ),
            ],
        ),
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=54, y0=140, x1=420, y1=202),
            )
        ],
        metadata={"table_source": "yolo_projection"},
    )
    eq_block = BlockNode(
        block_id="b_eq",
        block_type=BlockType.EQUATION_DISPLAY,
        translatable=False,
        spans=[InlineSpan(span_id="b_eq_s0", text="L(theta) = \ufffd")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=110, y0=240, x1=380, y1=275),
            )
        ],
    )
    doc_ir = DocumentIR(
        doc_id="doc_vlm_test",
        metadata=DocumentMetadata(
            title="VLM Test", source_lang="en", target_lang="zh", track=TrackType.PDF
        ),
        pages=[
            PageNode(
                page_index=0,
                width=612.0,
                height=792.0,
                block_ids=["b_tbl", "b_eq"],
                metadata={"figure_boxes": [(54.0, 310.0, 320.0, 440.0)]},
            )
        ],
        blocks=[tbl_block, eq_block],
    )

    mock_vlm = MockLLMClient(model="mock-vlm-v2", target_lang="zh", ledger=ledger)
    try:
        report = await enhance_pdf_ir_with_vlm(
            doc_ir,
            pdf_path,
            mock_vlm,
            options=VlmEnhancementOptions(enabled=True, target_lang="zh"),
            job_id="job_hard",
        )
        assert report.enabled is True
        assert report.tables_enhanced == 1
        assert report.equations_enhanced == 1
        assert report.figures_enhanced == 1
        assert report.fallbacks == 0

        # Locked cell MUST remain preserved verbatim
        assert tbl_block.table is not None
        r0c0 = next(c for c in tbl_block.table.cells if c.row == 0 and c.col == 0)
        assert r0c0.blocks[0].user_locked is True
        assert r0c0.blocks[0].translated_plain_text() == "人工锁定表头"
        # Unlocked cell received VLM translation
        r1c0 = next(c for c in tbl_block.table.cells if c.row == 1 and c.col == 0)
        assert r1c0.blocks[0].translated_plain_text() == "所提模型"
        assert tbl_block.metadata["vlm_enhanced"] is True

        # Display equation received LaTeX & stays non-translatable
        assert r"\mathcal{L}(\theta)" in eq_block.metadata["vlm_latex"]
        assert eq_block.translatable is False
        assert eq_block.spans[0].raw_source == eq_block.metadata["vlm_latex"]

        # Figure annotation node created non-destructively (translatable=False -> artwork intact!)
        fig_blocks = [b for b in doc_ir.blocks if b.block_type == BlockType.FIGURE]
        assert len(fig_blocks) == 1
        assert fig_blocks[0].translatable is False
        assert len(fig_blocks[0].metadata["vlm_figure_annotations"]) == 2
        assert fig_blocks[0].metadata["vlm_figure_summary"]

        # Token ledger tracked all VLM calls under stage="vlm"
        summary = ledger.summarize(job_id="job_hard")
        assert summary.by_stage["vlm"]["calls"] == 3
    finally:
        db.close()


@pytest.mark.asyncio
async def test_vlm_strict_graceful_fallback_on_errors_and_timeouts(tmp_path: Path) -> None:
    pdf_path = _create_hard_region_pdf(tmp_path / "fallback.pdf")
    secret = "sk-topsecret-vlm-key-987654321"

    eq1 = BlockNode(
        block_id="eq_bad_json",
        block_type=BlockType.EQUATION_DISPLAY,
        translatable=False,
        spans=[InlineSpan(span_id="eq1_s0", text="a + b = c")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=110, y0=240, x1=380, y1=275),
            )
        ],
    )
    eq2 = BlockNode(
        block_id="eq_timeout",
        block_type=BlockType.EQUATION_DISPLAY,
        translatable=False,
        spans=[InlineSpan(span_id="eq2_s0", text="x^2 + y^2 = r^2")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=110, y0=245, x1=380, y1=278),
            )
        ],
    )
    eq3 = BlockNode(
        block_id="eq_runtime_err",
        block_type=BlockType.EQUATION_DISPLAY,
        translatable=False,
        spans=[InlineSpan(span_id="eq3_s0", text="E = mc^2")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=110, y0=250, x1=380, y1=280),
            )
        ],
    )
    doc_ir = DocumentIR(
        doc_id="doc_fb",
        metadata=DocumentMetadata(
            title="FB", source_lang="en", target_lang="zh", track=TrackType.PDF
        ),
        pages=[
            PageNode(
                page_index=0,
                width=612.0,
                height=792.0,
                block_ids=["eq_bad_json", "eq_timeout", "eq_runtime_err"],
            )
        ],
        blocks=[eq1, eq2, eq3],
    )

    call_n = 0

    async def failing_vision(prompt: str, png: bytes, stage: str) -> str:
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return "Sorry, I cannot parse this image (not valid JSON!)"
        if call_n == 2:
            await asyncio.sleep(2.0)
            return '{"latex": "late"}'
        raise RuntimeError(f"Upstream VLM failure with leaked token {secret}")

    client = MockLLMClient(vision_handler=failing_vision)
    report = await enhance_pdf_ir_with_vlm(
        doc_ir,
        pdf_path,
        client,
        options=VlmEnhancementOptions(enabled=True, timeout_seconds=0.08),
        secrets_to_redact=[secret],
    )
    assert report.regions_processed == 3
    assert report.fallbacks == 3
    assert report.equations_enhanced == 0
    assert len(report.warnings) == 3
    # Secret MUST be scrubbed from warnings
    assert all(secret not in w for w in report.warnings)
    # Original Track B IR blocks MUST remain completely untouched
    assert "vlm_latex" not in eq1.metadata
    assert eq1.plain_text() == "a + b = c"
    assert eq2.plain_text() == "x^2 + y^2 = r^2"
    assert eq3.plain_text() == "E = mc^2"


@pytest.mark.asyncio
async def test_track_b_pipeline_vlm_disabled_by_default(tmp_path: Path) -> None:
    pdf_path = _create_hard_region_pdf(tmp_path / "default_off.pdf")
    db = WorkbenchDB(tmp_path / "default_off.db")
    try:
        cfg = AppConfig(provider="mock", model="mock-v2", source_lang="en", target_lang="zh")
        client = MockLLMClient(target_lang="zh", ledger=TokenLedgerStore(db))
        brain = TranslationBrain(db=db, config=cfg, llm_client=client)
        pipe = TrackBPdfPipeline(brain)
        res = await pipe.run(
            pdf_path,
            tmp_path / "out",
            options=PdfPipelineOptions(
                source_lang="en",
                target_lang="zh",
                enable_yolo=False,
                enable_ocr=False,
                glossary_approved=True,
            ),
        )
        assert res.vlm_report is None
        assert not any(c["stage"] == "vlm" for c in client.calls)
        assert res.bilingual_reflow_render is not None
        assert Path(res.bilingual_reflow_render.output_path).is_file()
        assert res.bilingual_html_path is not None
        assert Path(res.bilingual_html_path).is_file()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Reflowable Bilingual PDF & Enhanced HTML Tests
# ---------------------------------------------------------------------------


def _build_multiscript_rich_ir() -> DocumentIR:
    return DocumentIR(
        doc_id="doc_reflow_multi",
        metadata=DocumentMetadata(
            title="Multi-Script Scientific Evaluation",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            track=TrackType.PDF,
        ),
        sections=[
            SectionNode(
                section_id="sec_0",
                title="1 Introduction",
                level=1,
                block_ids=["b_h1", "b_p1"],
            ),
            SectionNode(
                section_id="sec_1",
                title="1.1 Multilingual Script Coverage",
                level=2,
                parent_id="sec_0",
                block_ids=["b_h2", "b_p2", "b_tbl", "b_eq", "b_fig", "b_code"],
            ),
        ],
        blocks=[
            BlockNode(
                block_id="b_title",
                block_type=BlockType.TITLE,
                spans=[InlineSpan(span_id="bt_s0", text="Unified Multi-Script Paper Translation")],
                translated_spans=[InlineSpan(span_id="bt_t0", text="统一多语种科研论文翻译系统")],
            ),
            BlockNode(
                block_id="b_h1",
                block_type=BlockType.HEADING,
                heading_level=1,
                section_id="sec_0",
                spans=[InlineSpan(span_id="h1_s0", text="1 Introduction")],
                translated_spans=[InlineSpan(span_id="h1_t0", text="1 引言")],
            ),
            BlockNode(
                block_id="b_p1",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_0",
                spans=[
                    InlineSpan(span_id="p1_s0", text="We evaluate "),
                    InlineSpan(span_id="p1_s1", text="HarfBuzz", style=TextStyle(bold=True)),
                    InlineSpan(span_id="p1_s2", text=" shaping with "),
                    InlineSpan(span_id="p1_s3", text="zero tofu", style=TextStyle(italic=True)),
                    InlineSpan(span_id="p1_s4", text=" and "),
                    InlineSpan(
                        span_id="p1_s5",
                        kind=SpanKind.LINK,
                        text="documentation",
                        href="https://example.org/docs",
                    ),
                    InlineSpan(span_id="p1_s6", text="."),
                ],
                translated_spans=[
                    InlineSpan(span_id="p1_t0", text="我们评估了 "),
                    InlineSpan(span_id="p1_t1", text="HarfBuzz", style=TextStyle(bold=True)),
                    InlineSpan(span_id="p1_t2", text=" 字形整形与 "),
                    InlineSpan(span_id="p1_t3", text="零缺字回退", style=TextStyle(italic=True)),
                    InlineSpan(span_id="p1_t4", text="，详见 "),
                    InlineSpan(
                        span_id="p1_t5",
                        kind=SpanKind.LINK,
                        text="官方文档",
                        href="https://example.org/docs",
                    ),
                    InlineSpan(span_id="p1_t6", text="。"),
                ],
            ),
            BlockNode(
                block_id="b_h2",
                block_type=BlockType.HEADING,
                heading_level=2,
                section_id="sec_1",
                spans=[InlineSpan(span_id="h2_s0", text="1.1 Multilingual Script Coverage")],
                translated_spans=[InlineSpan(span_id="h2_t0", text="1.1 多语种文字覆盖")],
            ),
            BlockNode(
                block_id="b_p2",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_1",
                spans=[
                    InlineSpan(
                        span_id="p2_s0",
                        text=(
                            "Scripts tested: Latin (café), Cyrillic (Научная статья), "
                            "Greek (αβγΣΩ)."
                        ),
                    )
                ],
                translated_spans=[
                    InlineSpan(
                        span_id="p2_t0",
                        text="支持中文简体、日本語の仮名、한국어 번역、Научная статья 与 αβγ≤≥≠。",
                    )
                ],
            ),
            BlockNode(
                block_id="b_tbl",
                block_type=BlockType.TABLE,
                section_id="sec_1",
                translatable=False,
                table=TableGrid(
                    num_rows=3,
                    num_cols=3,
                    is_three_line=True,
                    cells=[
                        TableCell(
                            row=0,
                            col=0,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="tc_00",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc00_s", text="Model")],
                                    translated_spans=[InlineSpan(span_id="tc00_t", text="模型")],
                                )
                            ],
                        ),
                        TableCell(
                            row=0,
                            col=1,
                            col_span=2,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="tc_01",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc01_s", text="Metrics")],
                                    translated_spans=[InlineSpan(span_id="tc01_t", text="指标")],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=0,
                            blocks=[
                                BlockNode(
                                    block_id="tc_10",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc10_s", text="Track A")],
                                    translated_spans=[
                                        InlineSpan(span_id="tc10_t", text="源码轨道")
                                    ],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=1,
                            blocks=[
                                BlockNode(
                                    block_id="tc_11",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc11_s", text="99.8%")],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=2,
                            blocks=[
                                BlockNode(
                                    block_id="tc_12",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc12_s", text="0.00")],
                                )
                            ],
                        ),
                        TableCell(
                            row=2,
                            col=0,
                            blocks=[
                                BlockNode(
                                    block_id="tc_20",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc20_s", text="Track B")],
                                    translated_spans=[InlineSpan(span_id="tc20_t", text="PDF轨道")],
                                )
                            ],
                        ),
                        TableCell(
                            row=2,
                            col=1,
                            blocks=[
                                BlockNode(
                                    block_id="tc_21",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc21_s", text="96.5%")],
                                )
                            ],
                        ),
                        TableCell(
                            row=2,
                            col=2,
                            blocks=[
                                BlockNode(
                                    block_id="tc_22",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="tc22_s", text="0.01")],
                                )
                            ],
                        ),
                    ],
                ),
            ),
            BlockNode(
                block_id="b_eq",
                block_type=BlockType.EQUATION_DISPLAY,
                section_id="sec_1",
                translatable=False,
                spans=[InlineSpan(span_id="eq_s0", text="L = -sum y log p")],
                metadata={
                    "vlm_latex": r"\mathcal{L} = -\sum_i y_i \log p_i",
                    "vlm_description": "负对数似然损失函数。",
                },
            ),
            BlockNode(
                block_id="b_fig",
                block_type=BlockType.FIGURE,
                section_id="sec_1",
                translatable=False,
                spans=[InlineSpan(span_id="fig_s0", text="Encoder -> Decoder")],
                metadata={
                    "vlm_figure_summary": "编解码器数据流图。",
                    "vlm_figure_annotations": [
                        {"source": "Encoder", "translated": "编码器", "role": "label"},
                        {"source": "Decoder", "translated": "解码器", "role": "label"},
                    ],
                },
            ),
            BlockNode(
                block_id="b_code",
                block_type=BlockType.CODE,
                section_id="sec_1",
                translatable=False,
                spans=[InlineSpan(span_id="code_s0", text="def shape(text):\n    return text")],
            ),
        ],
    )


def test_reflow_bilingual_pdf_multiscript_zero_tofu_toc_and_clean_text(tmp_path: Path) -> None:
    doc_ir = _build_multiscript_rich_ir()
    out_pdf = tmp_path / "reflow_multi.pdf"
    engine = FontFallbackEngine()

    report = render_bilingual_reflow_pdf(
        doc_ir,
        out_pdf,
        options=ReflowPdfOptions(source_lang="en", target_lang="zh"),
        font_engine=engine,
    )
    assert Path(report.output_path).is_file()
    assert report.pages_rendered >= 1
    assert report.tables_rendered == 1
    assert report.toc_entries_written == 2
    assert report.links_written >= 2
    assert list(tmp_path.glob("*.part")) == []

    # Clean text layer (plumber/fitz ~= 1.0, zero OOB words)
    clean = evaluate_text_layer_cleanliness(report.output_path)
    assert clean["is_clean"] is True
    assert clean["out_of_bounds_words_total"] == 0
    assert clean["max_plumber_to_fitz_char_ratio"] < 2.0

    # Clickable multi-level TOC & URI links
    lt = evaluate_links_and_toc(report.output_path)
    assert lt["integrity_ok"] is True
    assert lt["toc_valid"] == 2
    assert lt["toc_max_level"] == 2
    assert lt["links_uri"] >= 2

    # Verify extracted text preserves multi-script content + VLM LaTeX + figure annotations
    # (NFKC normalizes NBSP & CJK compatibility ideographs emitted by subset_fonts ToUnicode)
    fitz_doc = pymupdf.open(report.output_path)
    try:
        full_txt = unicodedata.normalize(
            "NFKC", "\n".join(pg.get_text("text") for pg in fitz_doc)
        )
    finally:
        fitz_doc.close()

    for expected in (
        "统一多语种科研论文翻译系统",
        "日本語の仮名",
        "한국어 번역",
        "Научная статья",
        r"\mathcal{L}",
        "编码器",
        "源码轨道",
    ):
        assert expected in full_txt


def test_reflow_bilingual_pdf_empty_and_track_c_ir(tmp_path: Path) -> None:
    # Minimal Track C (Markdown) IR with zero pages & empty blocks must still produce valid PDF
    empty_ir = DocumentIR(
        doc_id="md_empty",
        metadata=DocumentMetadata(
            title="Empty MD",
            source_lang="en",
            target_lang="zh",
            track=TrackType.MARKDOWN,
        ),
        blocks=[],
    )
    rep = render_bilingual_reflow_pdf(empty_ir, tmp_path / "empty_reflow.pdf")
    assert Path(rep.output_path).is_file()
    assert rep.pages_rendered == 1
    assert rep.toc_entries_written == 0


def test_enhanced_bilingual_html_modes_toc_print_and_xss_safety(tmp_path: Path) -> None:
    assert sanitize_href("https://example.org/a?b=1") == "https://example.org/a?b=1"
    assert sanitize_href("mailto:test@example.org") == "mailto:test@example.org"
    assert sanitize_href("#sec-1") == "#sec-1"
    assert sanitize_href("javascript:alert(1)") is None
    assert sanitize_href("  JaVaScRiPt:alert(1)") is None
    assert sanitize_href("data:text/html,<script>alert(1)</script>") is None
    assert sanitize_href("vbscript:msgbox(1)") is None

    doc_ir = _build_multiscript_rich_ir()
    # Inject hostile XSS payloads into title, heading, paragraph text, and link hrefs
    doc_ir.metadata.title = 'Paper <script>alert("title")</script>'
    doc_ir.blocks.append(
        BlockNode(
            block_id="b_xss",
            block_type=BlockType.PARAGRAPH,
            spans=[
                InlineSpan(span_id="xss_s0", text='<img src=x onerror="alert(1)">'),
                InlineSpan(
                    span_id="xss_s1",
                    kind=SpanKind.LINK,
                    text="ClickEvil",
                    href="javascript:alert('xss')",
                ),
                InlineSpan(
                    span_id="xss_s2",
                    kind=SpanKind.LINK,
                    text="ClickData",
                    href="data:text/html,<script>evil()</script>",
                ),
            ],
            translated_spans=[
                InlineSpan(span_id="xss_t0", text="<script>steal()</script> 安全转义"),
                InlineSpan(
                    span_id="xss_t1",
                    kind=SpanKind.LINK,
                    text="安全链接",
                    href="https://safe.example.org/paper",
                ),
            ],
        )
    )

    out_html = render_bilingual_html(doc_ir, tmp_path / "bilingual_xss.html")
    content = out_html.read_text(encoding="utf-8")

    # Zero inline <script> tags anywhere (pure CSS mode switcher + XSS safe!)
    assert "<script" not in content.lower()
    assert 'onerror="alert' not in content.lower()
    assert "javascript:" not in content.lower()
    assert "data:text/html" not in content.lower()
    assert "&lt;script&gt;steal()&lt;/script&gt;" in content
    assert 'href="https://safe.example.org/paper"' in content

    # Reading-mode switcher, TOC sidebar, and print CSS present
    for marker in (
        'id="mode-side"',
        'id="mode-stacked"',
        'id="mode-tr"',
        'id="mode-src"',
        'class="toc-sidebar"',
        'href="#sec-0"',
        "@media print",
        "bilingual-table three-line",
        "Figure Text Annotations (VLM)",
    ):
        assert marker in content


# ---------------------------------------------------------------------------
# 4. Large-Document Streaming / Memory / Handle Stability Test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_large_document_stress_pipeline_stability(tmp_path: Path) -> None:
    report = await run_stress_benchmark(
        num_pages=16,
        chunk_size=4,
        enable_yolo=False,
        work_dir=tmp_path / "stress_16p",
    )
    assert report["passed"] is True, f"Stress gate failed: {report['gate_checks']}"
    assert report["outputs"]["translated_pdf_pages"] == 16
    assert report["outputs"]["bilingual_pdf_pages"] == 16
    assert report["outputs"]["reflow_pdf_pages"] >= 1
    assert report["outputs"]["leftover_part_files"] == []
    assert report["quality"]["translated_text_clean"]["is_clean"] is True
    assert report["quality"]["reflow_text_clean"]["is_clean"] is True
    assert report["quality"]["links_and_toc"]["translated_broken_links"] == 0
    assert report["quality"]["links_and_toc"]["bilingual_broken_links"] == 0
    assert len(report["memory"]["chunk_profiles"]) == 4


# ---------------------------------------------------------------------------
# 5. GBK-Safe Diagnostics CLI Test
# ---------------------------------------------------------------------------


def test_diagnose_cli_gbk_safe_and_strict() -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "gbk"

    proc_text = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "diagnose.py"), "--strict"],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    stdout_text = proc_text.stdout.decode("gbk", errors="strict")
    stderr_text = proc_text.stderr.decode("gbk", errors="replace")
    assert proc_text.returncode == 0, f"diagnose --strict failed:\n{stdout_text}\n{stderr_text}"
    assert "[OK] HEALTHY" in stdout_text

    proc_json = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "diagnose.py"), "--json", "--skip-live-test"],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc_json.returncode == 0
    parsed = json.loads(proc_json.stdout.decode("gbk", errors="strict"))
    assert parsed["overall_ok"] is True
    check_ids = {c["id"] for c in parsed["checks"]}
    assert {
        "python_isolation",
        "sqlite_wal_fts5",
        "python_packages",
        "texlive_2026",
        "frontend_node22",
        "multiscript_fonts",
        "disk_space",
    }.issubset(check_ids)


# ---------------------------------------------------------------------------
# 6. Workbench API Integration: VLM Config, VLM Job & Reflowable Exports
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workbench_api_vlm_config_and_reflow_exports(tmp_path: Path) -> None:
    port = 8779
    token = "test-m5-workbench-token-256bit"
    pdf_path = _create_hard_region_pdf(tmp_path / "api_hard.pdf")

    def mock_factory(cfg: AppConfig, db: WorkbenchDB) -> MockLLMClient:
        return MockLLMClient(
            model=cfg.model or "mock-m5",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
        )

    app = create_app(
        data_dir=tmp_path / "data",
        auth_token=token,
        port=port,
        llm_client_factory=mock_factory,
        vlm_client_factory=mock_factory,
        start_worker=True,
    )
    headers = {
        "Host": f"127.0.0.1:{port}",
        AUTH_HEADER_NAME: token,
    }

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}"
        ) as client:
            # 1. Configure VLM settings via /api/config & verify secret masking + isolation
            r_put = await client.put(
                "/api/config",
                headers=headers,
                json={
                    "provider": "mock",
                    "enable_vlm": True,
                    "vlm_provider": "openai",
                    "vlm_model": "gpt-4o",
                    "vlm_api_key": "sk-vlm-super-secret-123456",
                    "vlm_dpi": 200,
                },
            )
            assert r_put.status_code == 200
            cfg_data = r_put.json()["config"]
            assert cfg_data["enable_vlm"] is True
            assert cfg_data["vlm_model"] == "gpt-4o"
            assert cfg_data["vlm_api_key"] == ""
            assert cfg_data["vlm_api_key_set"] is True
            assert "123456" not in cfg_data["vlm_api_key_masked"]

            # Switching vlm_provider clears stale vlm_api_key (no cross-provider leak)
            r_switch = await client.put(
                "/api/config",
                headers=headers,
                json={"vlm_provider": "qwen"},
            )
            assert r_switch.status_code == 200
            assert r_switch.json()["config"]["vlm_api_key_set"] is False

            # Switch back to mock VLM for deterministic offline E2E run
            await client.put(
                "/api/config",
                headers=headers,
                json={"vlm_provider": "mock", "vlm_model": "mock-vlm-e2e"},
            )

            # 2. Upload PDF with enable_vlm=true
            r_up = await client.post(
                "/api/jobs/upload",
                headers=headers,
                files={"file": ("api_hard.pdf", pdf_path.read_bytes(), "application/pdf")},
                data={
                    "source_lang": "en",
                    "target_lang": "zh",
                    "enable_yolo": "false",
                    "enable_ocr": "false",
                    "enable_vlm": "true",
                },
            )
            assert r_up.status_code == 201
            job_id = r_up.json()["job"]["job_id"]

            # Poll until completed
            job_bundle: dict[str, Any] = {}
            for _ in range(80):
                r_j = await client.get(f"/api/jobs/{job_id}", headers=headers)
                assert r_j.status_code == 200
                job_bundle = r_j.json()["job"]
                if job_bundle["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.1)

            assert job_bundle["status"] == "completed", f"Job failed: {job_bundle}"
            assert job_bundle["enable_vlm"] is True
            assert job_bundle["vlm_report"] is not None
            assert job_bundle["vlm_report"]["enabled"] is True
            assert job_bundle["vlm_report"]["regions_processed"] >= 1

            # 3. Verify `bilingual_reflow_pdf` & `bilingual_html` are first-class artifacts
            assert job_bundle["artifacts"]["bilingual_reflow_pdf"]["available"] is True
            assert job_bundle["artifacts"]["bilingual_html"]["available"] is True

            r_reflow = await client.get(
                f"/api/jobs/{job_id}/files/bilingual_reflow_pdf", headers=headers
            )
            assert r_reflow.status_code == 200
            assert r_reflow.content.startswith(b"%PDF-")

            r_html = await client.get(
                f"/api/jobs/{job_id}/files/bilingual_html", headers=headers
            )
            assert r_html.status_code == 200
            assert 'id="mode-stacked"' in r_html.text

            # 4. Export `bilingual_reflow_pdf` atomically via /export
            r_exp = await client.post(
                f"/api/jobs/{job_id}/export",
                headers=headers,
                json={"artifact_kind": "bilingual_reflow_pdf"},
            )
            assert r_exp.status_code == 200
            exp_data = r_exp.json()
            assert exp_data["exported"] is True
            assert Path(exp_data["path"]).is_file()

            # 5. Verify stage="vlm" recorded in token ledger
            r_led = await client.get(f"/api/ledger/summary?job_id={job_id}", headers=headers)
            assert r_led.status_code == 200
            assert "vlm" in r_led.json()["summary"]["by_stage"]

            # 6. Edit a block and verify partial writeback ALSO refreshes bilingual_reflow_pdf
            r_blks = await client.get(f"/api/jobs/{job_id}/blocks", headers=headers)
            assert r_blks.status_code == 200
            editable = next(b for b in r_blks.json()["blocks"] if b["translatable"])
            r_edit = await client.patch(
                f"/api/jobs/{job_id}/blocks/{editable['block_id']}",
                headers=headers,
                json={
                    "translated_text": "这是人工精修后的流式双语验证段落。",
                    "is_tagged": False,
                    "user_locked": True,
                    "rerender": True,
                },
            )
            assert r_edit.status_code == 200
            wb = r_edit.json()["writeback"]
            assert wb["bilingual_reflow_pdf_path"] is not None
            assert Path(wb["bilingual_reflow_pdf_path"]).is_file()
            fitz_reflow = pymupdf.open(wb["bilingual_reflow_pdf_path"])
            try:
                reflow_txt = unicodedata.normalize(
                    "NFKC", "\n".join(pg.get_text("text") for pg in fitz_reflow)
                )
            finally:
                fitz_reflow.close()
            assert "这是人工精修后的流式双语验证段落" in reflow_txt


# ---------------------------------------------------------------------------
# 7. Hardened Regression Guards (M5 Review Fixes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vlm_config_secret_isolation_on_clear_host_switch_and_distinct_key(
    tmp_path: Path,
) -> None:
    # 1. Distinct vlm_api_key or vlm_timeout_seconds on same endpoint MUST NOT reuse main client
    cfg_diff_key = AppConfig(
        provider="openai",
        api_key="sk-main-111111111",
        vlm_api_key="sk-separate-vlm-222222222",
        vlm_model="gpt-4o",
    )
    conn_dk = cfg_diff_key.resolve_vlm_connection()
    assert conn_dk["same_endpoint"] is True
    assert conn_dk["api_key"] == "sk-separate-vlm-222222222"
    assert conn_dk["can_reuse_main_client"] is False

    cfg_same_all = AppConfig(
        provider="openai",
        api_key="sk-main-111111111",
        timeout_seconds=60.0,
        vlm_timeout_seconds=60.0,
        vlm_model="gpt-4o",
    )
    assert cfg_same_all.resolve_vlm_connection()["can_reuse_main_client"] is True

    # 2. Layered config: DB vlm_api_key without explicit vlm_provider MUST NOT leak to other VLM
    db = WorkbenchDB(tmp_path / "layer_vlm.db")
    try:
        db.save_config_dict({"provider": "deepseek", "vlm_api_key": "sk-deepseek-vlm-999"})
        cfg_switched = load_config(db=db, explicit={"vlm_provider": "openai"})
        assert cfg_switched.vlm_api_key == ""
        assert cfg_switched.resolve_vlm_connection()["api_key"] == ""
    finally:
        db.close()

    # 3. REST /api/config transitions: clear vlm_provider, switch provider, switch host
    port = 8781
    token = "test-m5-vlm-isolation-token"
    app = create_app(data_dir=tmp_path / "data", auth_token=token, port=port, start_worker=False)
    headers = {"Host": f"127.0.0.1:{port}", AUTH_HEADER_NAME: token}
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}"
        ) as client:
            await client.put(
                "/api/config",
                headers=headers,
                json={
                    "provider": "deepseek",
                    "api_key": "sk-deepseek-main-111",
                    "vlm_provider": "openai",
                    "vlm_base_url": "https://api.openai.com/v1",
                    "vlm_model": "gpt-4o",
                    "vlm_api_key": "sk-openai-vlm-222",
                },
            )

            # 3A: Clearing vlm_provider="" MUST clear OpenAI key/url/model (no leak to DeepSeek!)
            r_clr = await client.put("/api/config", headers=headers, json={"vlm_provider": ""})
            assert r_clr.status_code == 200
            conn_a = app.state.workbench.load_effective_config().resolve_vlm_connection()
            assert conn_a["provider"] == "deepseek"
            assert conn_a["base_url"] == "https://api.deepseek.com"
            assert conn_a["api_key"] == "sk-deepseek-main-111"
            assert r_clr.json()["config"]["vlm_api_key_set"] is False

            # 3B: Switching vlm_provider openai -> qwen MUST clear stale OpenAI base_url & model
            await client.put(
                "/api/config",
                headers=headers,
                json={
                    "vlm_provider": "openai",
                    "vlm_base_url": "https://api.openai.com/v1",
                    "vlm_model": "gpt-4o",
                    "vlm_api_key": "sk-openai-vlm-222",
                },
            )
            r_sw = await client.put("/api/config", headers=headers, json={"vlm_provider": "qwen"})
            assert r_sw.status_code == 200
            conn_b = app.state.workbench.load_effective_config().resolve_vlm_connection()
            assert conn_b["provider"] == "qwen"
            assert "dashscope" in conn_b["base_url"]
            assert conn_b["model"] == "qwen-plus"
            assert conn_b["api_key"] == ""

            # 3C: Switching from empty vlm_provider (with saved key) to openai MUST clear key
            await client.put(
                "/api/config",
                headers=headers,
                json={
                    "vlm_provider": "",
                    "vlm_base_url": "",
                    "vlm_model": "",
                    "vlm_api_key": "sk-deepseek-vlm-333",
                },
            )
            await client.put("/api/config", headers=headers, json={"vlm_provider": "openai"})
            conn_c = app.state.workbench.load_effective_config().resolve_vlm_connection()
            assert conn_c["provider"] == "openai"
            assert conn_c["api_key"] == ""

            # 3D: Switching vlm_base_url to a different host MUST clear saved vlm_api_key
            await client.put(
                "/api/config",
                headers=headers,
                json={
                    "vlm_provider": "openai",
                    "vlm_base_url": "https://api.openai.com/v1",
                    "vlm_api_key": "sk-openai-vlm-444",
                },
            )
            await client.put(
                "/api/config",
                headers=headers,
                json={"vlm_base_url": "https://other-host.example/v1"},
            )
            conn_d = app.state.workbench.load_effective_config().resolve_vlm_connection()
            assert conn_d["base_url"] == "https://other-host.example/v1"
            assert conn_d["api_key"] == ""
    finally:
        app.state.db.close()


@pytest.mark.asyncio
async def test_vlm_table_preserves_user_locked_on_dim_mismatch_and_rejects_bool_coords(
    tmp_path: Path,
) -> None:
    pdf_path = _create_hard_region_pdf(tmp_path / "locked_dim.pdf")

    # 1. Edge bbox crop stays strictly inside page bounds
    doc_fitz = pymupdf.open(str(pdf_path))
    try:
        pg = doc_fitz[0]
        edge_png = crop_region_png(
            pg,
            BBox(
                x0=pg.rect.width - 0.5,
                y0=pg.rect.height - 0.5,
                x1=pg.rect.width + 10.0,
                y1=pg.rect.height + 10.0,
            ),
            padding_pt=0.0,
        )
        assert edge_png.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        doc_fitz.close()

    # 2. User-locked cell inside 1x1 table MUST NOT be wiped when VLM returns 2x2 grid
    locked_cell = BlockNode(
        block_id="c00",
        block_type=BlockType.PARAGRAPH,
        spans=[InlineSpan(span_id="s0", text="Method")],
        translated_spans=[InlineSpan(span_id="t0", text="绝对锁定内容")],
        user_locked=True,
    )
    tbl_locked = BlockNode(
        block_id="tbl_locked",
        block_type=BlockType.TABLE,
        translatable=False,
        table=TableGrid(
            num_rows=1,
            num_cols=1,
            cells=[TableCell(row=0, col=0, is_header=True, blocks=[locked_cell])],
        ),
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=54, y0=140, x1=420, y1=202),
            )
        ],
    )
    # 3. Empty/garbled table MUST be flagged by identify_vlm_hard_regions
    tbl_garbled = BlockNode(
        block_id="tbl_garbled",
        block_type=BlockType.TABLE,
        translatable=False,
        table=TableGrid(
            num_rows=2,
            num_cols=2,
            cells=[
                TableCell(
                    row=0,
                    col=0,
                    is_header=True,
                    blocks=[
                        BlockNode(
                            block_id="g00",
                            block_type=BlockType.PARAGRAPH,
                            spans=[InlineSpan(span_id="gs00", text="Head \ufffd")],
                        )
                    ],
                ),
                TableCell(row=0, col=1, is_header=True, blocks=[]),
                TableCell(row=1, col=0, blocks=[]),
                TableCell(row=1, col=1, blocks=[]),
            ],
        ),
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=54, y0=140, x1=420, y1=202),
            )
        ],
    )
    ir = DocumentIR(
        doc_id="doc_vlm_guards",
        metadata=DocumentMetadata(
            title="Guards", source_lang="en", target_lang="zh", track=TrackType.PDF
        ),
        pages=[
            PageNode(
                page_index=0,
                width=612.0,
                height=792.0,
                block_ids=["tbl_locked", "tbl_garbled"],
            )
        ],
        blocks=[tbl_locked, tbl_garbled],
    )

    cands = identify_vlm_hard_regions(
        ir, VlmEnhancementOptions(enabled=True, enhance_figures=False)
    )
    cand_ids = {c.block_id for c in cands}
    assert "tbl_locked" in cand_ids
    assert "tbl_garbled" in cand_ids

    # Return 2x2 for locked 1x1 table (must refuse!) and bool coords for garbled table (reject!)
    calls = 0

    def handler(prompt: str, png: bytes, stage: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps(
                {
                    "num_rows": 2,
                    "num_cols": 2,
                    "cells": [
                        {"row": 0, "col": 0, "is_header": True, "source": "A", "translated": "甲"},
                        {"row": 0, "col": 1, "is_header": True, "source": "B", "translated": "乙"},
                        {"row": 1, "col": 0, "is_header": False, "source": "C", "translated": "丙"},
                        {"row": 1, "col": 1, "is_header": False, "source": "D", "translated": "丁"},
                    ],
                }
            )
        return json.dumps(
            {
                "num_rows": True,
                "num_cols": 2,
                "cells": [{"row": False, "col": 0, "source": "X", "translated": "Y"}],
            }
        )

    rep = await enhance_pdf_ir_with_vlm(
        ir,
        pdf_path,
        MockLLMClient(vision_handler=handler),
        options=VlmEnhancementOptions(enabled=True, enhance_figures=False),
    )
    assert rep.tables_enhanced == 0
    assert rep.fallbacks == 2
    assert tbl_locked.table is not None
    assert tbl_locked.table.num_rows == 1
    assert tbl_locked.table.cells[0].blocks[0].translated_plain_text() == "绝对锁定内容"


def test_reflow_pdf_and_html_edge_cases_rowspan_overflow_long_token_and_fragments(
    tmp_path: Path,
) -> None:
    # 1. 9000-char unspaced token must NOT be silently truncated in reflow PDF
    long_tok = "A" * 9000 + "ENDMARKER9000"
    big_cell_text = " ".join(f"CellWord{i}" for i in range(600))
    doc_ir = DocumentIR(
        doc_id="doc_reflow_edge",
        metadata=DocumentMetadata(
            title="Reflow Edge Cases", source_lang="en", target_lang="zh", track=TrackType.HTML
        ),
        blocks=[
            BlockNode(
                block_id="b_frag",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(
                        span_id="f0", kind=SpanKind.LINK, text="InternalJump", href="#sec-0"
                    ),
                    InlineSpan(span_id="f1", text=" and "),
                    InlineSpan(
                        span_id="f2",
                        kind=SpanKind.LINK,
                        text="ExternalLink",
                        href="https://example.org/ok",
                    ),
                ],
            ),
            BlockNode(
                block_id="b_long",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="l0", text=long_tok)],
            ),
            # Table with row_span=2 AND mid-table is_header=True row (must NOT reorder rows!)
            BlockNode(
                block_id="b_tbl_span",
                block_type=BlockType.TABLE,
                translatable=False,
                table=TableGrid(
                    num_rows=4,
                    num_cols=2,
                    cells=[
                        TableCell(
                            row=0,
                            col=0,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="sp00",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps00", text="GroupHdr")],
                                )
                            ],
                        ),
                        TableCell(
                            row=0,
                            col=1,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="sp01",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps01", text="ValueHdr")],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=0,
                            row_span=2,
                            blocks=[
                                BlockNode(
                                    block_id="sp10",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps10", text="SpanGroupA " * 10)],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=1,
                            blocks=[
                                BlockNode(
                                    block_id="sp11",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps11", text="Row1Val")],
                                )
                            ],
                        ),
                        TableCell(
                            row=2,
                            col=1,
                            blocks=[
                                BlockNode(
                                    block_id="sp21",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps21", text="Row2Val")],
                                )
                            ],
                        ),
                        TableCell(
                            row=3,
                            col=0,
                            col_span=2,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="sp30",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="sps30", text="MidSubheaderRow3")],
                                )
                            ],
                        ),
                    ],
                ),
            ),
            # Oversized single table row (600 words) MUST split across pages with zero overflow
            BlockNode(
                block_id="b_tbl_big",
                block_type=BlockType.TABLE,
                translatable=False,
                table=TableGrid(
                    num_rows=2,
                    num_cols=2,
                    cells=[
                        TableCell(
                            row=0,
                            col=0,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="bg00",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="bgs00", text="BigCol")],
                                )
                            ],
                        ),
                        TableCell(
                            row=0,
                            col=1,
                            is_header=True,
                            blocks=[
                                BlockNode(
                                    block_id="bg01",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="bgs01", text="NoteCol")],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=0,
                            blocks=[
                                BlockNode(
                                    block_id="bg10",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="bgs10", text=big_cell_text)],
                                )
                            ],
                        ),
                        TableCell(
                            row=1,
                            col=1,
                            blocks=[
                                BlockNode(
                                    block_id="bg11",
                                    block_type=BlockType.PARAGRAPH,
                                    spans=[InlineSpan(span_id="bgs11", text="ShortNote")],
                                )
                            ],
                        ),
                    ],
                ),
            ),
            BlockNode(
                block_id="b_ref",
                block_type=BlockType.REFERENCE,
                translatable=False,
                spans=[InlineSpan(span_id="r0", text="[1] Author et al. 2026 UniqueRefEntry.")],
            ),
        ],
    )

    opts = ReflowPdfOptions(source_lang="en", target_lang="zh")
    rep = render_bilingual_reflow_pdf(doc_ir, tmp_path / "edge_reflow.pdf", options=opts)
    fitz_doc = pymupdf.open(rep.output_path)
    try:
        full_txt = "\n".join(p.get_text("text") for p in fitz_doc)
        assert "ENDMARKER9000" in full_txt
        assert "CellWord599" in full_txt

        # Fragment `#sec-0` must NOT create LINK_LAUNCH; only external https URI emitted
        all_links = [lk for p in fitz_doc for lk in p.get_links()]
        assert all(lk.get("kind") == pymupdf.LINK_URI for lk in all_links)
        assert all(not str(lk.get("uri") or "").startswith("#") for lk in all_links)
        assert any(lk.get("uri") == "https://example.org/ok" for lk in all_links)

        # MidSubheaderRow3 MUST appear AFTER Row2Val (never hoisted above Row1Val!)
        pos_r1 = full_txt.find("Row1Val")
        pos_r2 = full_txt.find("Row2Val")
        pos_sub = full_txt.find("MidSubheaderRow3")
        assert 0 <= pos_r1 < pos_r2 < pos_sub

        # Zero oversized table words may overflow below max_y (page_height - margin_bottom)
        max_body_y = opts.page_height - opts.margin_bottom + 4.0
        for pg in fitz_doc:
            for w in pg.get_text("words", clip=pymupdf.INFINITE_RECT()):
                if str(w[4]).startswith("CellWord"):
                    assert w[3] <= max_body_y, f"Table word overflowed bottom margin: {w}"
    finally:
        fitz_doc.close()

    # HTML: #sec-0 preserved as internal link, untranslated REFERENCE NOT duplicated twice!
    html_p = render_bilingual_html(doc_ir, tmp_path / "edge_reflow.html")
    html_txt = html_p.read_text(encoding="utf-8")
    assert 'href="#sec-0"' in html_txt
    assert html_txt.count("UniqueRefEntry") == 1


@pytest.mark.asyncio
async def test_workbench_lazy_reflow_refresh_on_large_documents(tmp_path: Path) -> None:
    port = 8783
    token = "test-m5-lazy-reflow-token"
    pdf_path = _create_hard_region_pdf(tmp_path / "lazy.pdf")

    def mock_factory(cfg: AppConfig, db: WorkbenchDB) -> MockLLMClient:
        return MockLLMClient(model="mock-lazy", target_lang=cfg.target_lang)

    app = create_app(
        data_dir=tmp_path / "data",
        auth_token=token,
        port=port,
        llm_client_factory=mock_factory,
        start_worker=True,
    )
    # Force large-document lazy reflow mode (threshold = 0 pages)
    app.state.workbench.reflow_sync_max_pages = 0
    headers = {"Host": f"127.0.0.1:{port}", AUTH_HEADER_NAME: token}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}"
        ) as client:
            r_up = await client.post(
                "/api/jobs/upload",
                headers=headers,
                files={"file": ("lazy.pdf", pdf_path.read_bytes(), "application/pdf")},
                data={
                    "source_lang": "en",
                    "target_lang": "zh",
                    "enable_yolo": "false",
                    "enable_ocr": "false",
                },
            )
            assert r_up.status_code == 201
            job_id = r_up.json()["job"]["job_id"]

            for _ in range(80):
                rj = await client.get(f"/api/jobs/{job_id}", headers=headers)
                if rj.json()["job"]["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.1)
            assert rj.json()["job"]["status"] == "completed"

            # Edit 1 block: reflow PDF should be marked dirty (NOT rebuilt synchronously!)
            blks = (await client.get(f"/api/jobs/{job_id}/blocks", headers=headers)).json()[
                "blocks"
            ]
            editable = next(b for b in blks if b["translatable"])
            r_ed = await client.patch(
                f"/api/jobs/{job_id}/blocks/{editable['block_id']}",
                headers=headers,
                json={
                    "translated_text": "延迟按需刷新的大文档流式双语译文。",
                    "is_tagged": False,
                    "user_locked": True,
                    "rerender": True,
                },
            )
            assert r_ed.status_code == 200
            m_dirty = app.state.workbench.workspace.load_manifest(job_id)
            assert m_dirty is not None and m_dirty.bilingual_reflow_dirty is True

            # Fetching bilingual_reflow_pdf transparently refreshes it and clears dirty flag!
            r_get = await client.get(
                f"/api/jobs/{job_id}/files/bilingual_reflow_pdf", headers=headers
            )
            assert r_get.status_code == 200
            m_clean = app.state.workbench.workspace.load_manifest(job_id)
            assert m_clean is not None and m_clean.bilingual_reflow_dirty is False

            fitz_doc = pymupdf.open(stream=r_get.content, filetype="pdf")
            try:
                txt = unicodedata.normalize(
                    "NFKC", "\n".join(pg.get_text("text") for pg in fitz_doc)
                )
            finally:
                fitz_doc.close()
            assert "延迟按需刷新的大文档流式双语译文" in txt
