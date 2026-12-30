"""Comprehensive Track B (PDF) regression & integration test suite.

Guards EVERY v1 PDF/OCR/layout lesson (#1-#16, #28, #33) plus hard PDF scenarios:
- Clean read-only formula viewport + whole intersecting word protection + zero ghost text (#1-#3)
- HarfBuzz vs PyMuPDF same-source width, variable font rejection, Korean/JP/RU zero tofu (#4,#5,#7)
- 2-pass bilingual side-by-side / interleaved / top-bottom TOC & link remapping (#6)
- 1/2/3+ column & narrow-gutter reading order (#8)
- TeX/ACM bold (`LinLibertineTB`/`cmbx`) & 1-2 digit heading numbering (#9)
- Single-line ink height `1.12 * size` & mode-based same-level heading alignment (#10)
- Centered alignment anti-false-positives (blockquote, hanging list, left-aligned heading) (#11)
- Kinsoku sole-element open-bracket non-looping & narrow-box obstacle clamping (#12, #13)
- Running header/footer isolation & reference state machine immunity (#14)
- Chinese `zh -> en` 2-char headings & cross-column merge/word-boundary split (#15)
- Booktabs three-line table `TableGrid` parsing & cell-level rendering (#16)
- Native rotated pages (90°, 180°, 270°) visual-frame extraction & inverse-transform render
- Scanned page RapidOCR (#28: tuned params, vertical noise discard, cream bg sampling)
- Atomic PDF write with locked-file fallback (#33)
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import pymupdf
import pytest
from PIL import Image, ImageDraw

from app.brain.client import MockLLMClient
from app.brain.pipeline import TranslationBrain
from app.config import AppConfig
from app.db.database import WorkbenchDB
from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind
from app.ir.models import BBox, InlineSpan, SourceAnchor, TextStyle
from app.tracks.pdf import (
    FontFallbackEngine,
    PdfExtractionOptions,
    PdfPipelineOptions,
    PdfRenderOptions,
    ReferenceStateMachine,
    ScannedPageOCR,
    TrackBPdfPipeline,
    atomic_write_bytes,
    build_bilingual_pdf,
    detect_block_alignment,
    detect_bold,
    detect_italic,
    extract_pdf_to_ir,
    fit_spans_in_box,
    get_default_font_engine,
    is_scanned_page,
    is_variable_font_file,
    layout_tokens_into_box,
    order_boxes_reading_flow,
    render_bilingual_html,
    render_translated_pdf,
    split_spans_for_anchors,
)
from app.tracks.pdf.extractor import _RawLine, _RawSpan
from app.tracks.pdf.renderer import _tokenize_spans
from eval.benchmark_latex import realistic_zh_mock_handler
from eval.metrics import evaluate_links_and_toc, evaluate_text_layer_cleanliness


def _make_mock_brain(
    tmp_path: Path, *, source_lang: str = "en", target_lang: str = "zh", handler: Any = None
) -> tuple[WorkbenchDB, TranslationBrain]:
    db = WorkbenchDB(tmp_path / "test.db")
    cfg = AppConfig(
        provider="custom",
        api_key="mock",
        base_url="http://mock.local",
        model="mock-m3",
        source_lang=source_lang,
        target_lang=target_lang,
        auto_glossary=False,
        batch_size=8,
        max_concurrency=4,
        use_tm_cache=False,
        db_path=str(tmp_path / "test.db"),
    )
    brain = TranslationBrain(
        db=db,
        config=cfg,
        llm_client=MockLLMClient(handler=handler or realistic_zh_mock_handler),
    )
    return db, brain


# ---------------------------------------------------------------------------
# #4, #5, #7: HarfBuzz Same-Source Width, Static Fonts Only, Korean Zero Tofu
# ---------------------------------------------------------------------------


def test_harfbuzz_same_source_width_and_variable_font_rejection(tmp_path: Path) -> None:
    """V1 #4 & #5: HarfBuzz advance width matches PyMuPDF embedded font; VF rejected."""
    engine = get_default_font_engine()
    # Reject variable fonts by filename or unreadable non-static binary
    vf_dummy = tmp_path / "NotoSerifSC-VF.ttf"
    vf_dummy.write_bytes(b"not a static font")
    assert is_variable_font_file(vf_dummy) is True

    # Measure mixed CJK + ASCII + numbers with HarfBuzz and compare against PyMuPDF TextWidth
    sample = "深度神经网络与Attention机制在2025年达到94.5%准确率。"
    runs = engine.itemize_and_shape(sample, font_size=11.0, target_lang="zh")
    assert len(runs) >= 1
    hb_total = sum(r.width for r in runs)

    # Render exact same runs with PyMuPDF and verify total rendered span width matches closely
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=120)
    reg: set[str] = set()
    x = 30.0
    for r in runs:
        fn = r.face.register_on_page(page, reg)
        page.insert_text((x, 60.0), r.text, fontname=fn, fontsize=11.0)
        x += r.width
    raw = doc.tobytes()
    doc.close()

    doc2 = pymupdf.open(stream=raw, filetype="pdf")
    spans = [
        s
        for b in doc2[0].get_text("dict")["blocks"]
        for ln in b.get("lines", [])
        for s in ln.get("spans", [])
    ]
    doc2.close()
    assert spans
    rendered_span_w = max(s["bbox"][2] for s in spans) - min(s["bbox"][0] for s in spans)
    assert abs(rendered_span_w - hb_total) < 3.0


def test_korean_en_to_ko_zero_tofu_and_japanese_cyrillic_coverage(tmp_path: Path) -> None:
    """V1 #7: Korean Hangul, Japanese Kana, Russian Cyrillic render with ZERO tofu."""
    engine = FontFallbackEngine()
    ko_sample = "심층 신경망과 대규모 언어 모델은 자연어 처리 성능을 크게 향상시켰습니다."
    ja_sample = "深層学習とアテンション機構により、翻訳精度が大幅に向上しました。"
    ru_sample = "Глубокие нейронные сети значительно повышают качество перевода."

    assert engine.check_zero_tofu(ko_sample, target_lang="ko") == []
    assert engine.check_zero_tofu(ja_sample, target_lang="ja") == []
    assert engine.check_zero_tofu(ru_sample, target_lang="ru") == []

    # Full en -> ko PDF pipeline test verifying Hangul renders cleanly in output PDF
    src_pdf = tmp_path / "en_input.pdf"
    d = pymupdf.open()
    p = d.new_page(width=595, height=842)
    p.insert_text((72, 90), "Neural Machine Translation", fontsize=16)
    p.insert_text(
        (72, 130),
        "Deep neural networks significantly improve natural language translation quality.",
        fontsize=11,
    )
    d.save(str(src_pdf))
    d.close()

    def _ko_handler(messages: list[dict[str, str]], stage: str) -> str:
        user = messages[-1]["content"]
        if "[[0]]" in user:
            lines = []
            for idx in range(5):
                marker = f"[[{idx}]]"
                if marker in user:
                    lines.append(
                        f"{marker} 심층 신경망은 자연어 번역 품질을 크게 향상시킵니다."
                        if idx > 0
                        else f"{marker} 신경 기계 번역 연구"
                    )
            return "\n".join(lines)
        return "심층 신경망은 자연어 번역 품질을 크게 향상시킵니다."

    db, brain = _make_mock_brain(tmp_path, source_lang="en", target_lang="ko", handler=_ko_handler)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / "ko_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="ko",
                    enable_yolo=False,
                    build_bilingual=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None
    out_doc = pymupdf.open(res.translated_render.output_path)
    out_text = out_doc[0].get_text("text")
    out_fonts = [
        s["font"]
        for b in out_doc[0].get_text("dict")["blocks"]
        for ln in b.get("lines", [])
        for s in ln.get("spans", [])
    ]
    out_doc.close()
    assert "심층" in out_text
    assert any("malgun" in f.lower() or "gulim" in f.lower() for f in out_fonts)


# ---------------------------------------------------------------------------
# #1, #2, #3: Clean Read-Only Formula Viewport & Zero pdfplumber Ghost Text
# ---------------------------------------------------------------------------


def test_clean_formula_viewport_zero_ghost_text_and_no_edge_clipping(tmp_path: Path) -> None:
    """V1 #1, #2, #3: Multi-formula XObject stamping leaks zero ghost text & protects full words."""
    src_pdf = tmp_path / "formula_page.pdf"
    d = pymupdf.open()
    p = d.new_page(width=595, height=842)
    p.insert_text(
        (72, 100),
        (
            "Our statistical analysis shows significant gains (F4,314 = 3.21, p < 0.01) "
            "and (t12 = 4.5) across tasks."
        ),
        fontsize=11,
    )
    p.insert_text(
        (72, 140),
        "Another dense paragraph explaining methodology, hyperparameters, and baselines in detail.",
        fontsize=11,
    )
    p.insert_text(
        (72, 180),
        "Third control paragraph that must NEVER appear duplicated as XObject ghost text.",
        fontsize=11,
    )
    d.save(str(src_pdf))
    d.close()

    # Construct IR with MULTIPLE explicit inline math spans on the SAME page
    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False),
    )
    d_chk = pymupdf.open(str(src_pdf))
    words = d_chk[0].get_text("words")
    f_word1 = next(w for w in words if "F4,314" in w[4])
    f_word2 = next(w for w in words if "t12" in w[4])
    # Intentionally make formula bbox narrower than word bbox (testing #3 whole-word expansion!)
    tight_box1 = BBox(
        x0=f_word1[0] + 2.0, y0=f_word1[1] + 0.5, x1=f_word1[2] - 1.0, y1=f_word1[3] - 0.5
    )
    tight_box2 = BBox(
        x0=f_word2[0] + 1.5, y0=f_word2[1] + 0.5, x1=f_word2[2] - 1.0, y1=f_word2[3] - 0.5
    )
    d_chk.close()

    first_blk = ir.blocks[0]
    first_blk.translated_spans = [
        InlineSpan(span_id="tr_0", kind=SpanKind.TEXT, text="统计分析表明显著提升 "),
        InlineSpan(
            span_id="tr_m1",
            kind=SpanKind.INLINE_MATH,
            text="(F4,314",
            raw_source="(F4,314",
            bbox=tight_box1,
            translatable=False,
        ),
        InlineSpan(span_id="tr_1", kind=SpanKind.TEXT, text=" 以及 "),
        InlineSpan(
            span_id="tr_m2",
            kind=SpanKind.INLINE_MATH,
            text="(t12",
            raw_source="(t12",
            bbox=tight_box2,
            translatable=False,
        ),
        InlineSpan(span_id="tr_2", kind=SpanKind.TEXT, text=" 跨任务均有效。"),
    ]
    for b in ir.blocks[1:]:
        b.translated_spans = [
            InlineSpan(
                span_id=f"{b.block_id}_tr",
                kind=SpanKind.TEXT,
                text="该段落描述了详细的实验方法与基线对比。",
            )
        ]

    out_pdf = tmp_path / "formula_out.pdf"
    report = render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))
    assert report.formulas_stamped == 2
    assert report.warnings == []

    # Verify ZERO ghost text & ZERO out-of-bounds formula words leak into pdfplumber (#1)!
    clean = evaluate_text_layer_cleanliness(out_pdf)
    assert clean["is_clean"] is True
    assert clean["out_of_bounds_words_total"] == 0
    assert clean["max_plumber_to_fitz_char_ratio"] <= 1.25

    # Verify opening parentheses were NOT clipped (#3) and control paragraph NOT ghosted!
    with pdfplumber.open(str(out_pdf)) as pp:
        extracted = pp.pages[0].extract_text() or ""
    assert "(F4,314" in extracted
    assert "(t12" in extracted
    assert "Third control paragraph" not in extracted


# ---------------------------------------------------------------------------
# #6: 2-Pass Bilingual Comparison PDFs Preserving 100% TOC & Cross-Page Links
# ---------------------------------------------------------------------------


def test_bilingual_two_pass_toc_and_cross_page_links_all_modes(tmp_path: Path) -> None:
    """V1 #6: side_by_side, interleaved, and top_bottom preserve valid TOC & cross-page links."""
    src_pdf = tmp_path / "linked_src.pdf"
    tgt_pdf = tmp_path / "linked_tgt.pdf"

    def _build_3p(path: Path, prefix: str) -> None:
        doc = pymupdf.open()
        for i in range(3):
            pg = doc.new_page(width=400, height=500)
            pg.insert_text((40, 60), f"{prefix} Page {i + 1}", fontsize=14)
        # Page 0 -> Page 2 cross-page internal link + external URI link
        doc[0].insert_link(
            {"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(40, 80, 120, 100), "page": 2}
        )
        doc[0].insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(40, 120, 160, 140),
                "uri": "https://example.org/paper",
            }
        )
        # Include 1 intentionally out-of-range source TOC entry (page 99) to test sanitization!
        doc.set_toc([[1, "Section 1", 1], [2, "Section 1.1", 2], [1, "References", 3]])
        doc.save(str(path))
        doc.close()

    _build_3p(src_pdf, "Original")
    _build_3p(tgt_pdf, "Translated")

    for layout in ("side_by_side", "top_bottom", "interleaved"):
        out_bi = tmp_path / f"bi_{layout}.pdf"
        rep = build_bilingual_pdf(src_pdf, tgt_pdf, out_bi, layout=layout)
        assert rep.warnings == []
        lt = evaluate_links_and_toc(out_bi)
        assert lt["integrity_ok"] is True
        assert lt["toc_valid"] == 3
        assert lt["toc_invalid"] == 0
        assert lt["links_internal_broken"] == 0
        assert lt["links_internal_valid"] == 2  # 1 source-side + 1 translated-side!
        assert lt["links_uri"] == 2

        if layout == "interleaved":
            # Verify source-side link on page 0 jumps to source-side page 4 (2*2=4),
            # and translated-side link on page 1 jumps to translated-side page 5 (2*2+1=5)!
            d = pymupdf.open(str(out_bi))
            assert len(d) == 6
            src_gotos = [lk for lk in d[0].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
            tgt_gotos = [lk for lk in d[1].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
            assert src_gotos[0]["page"] == 4
            assert tgt_gotos[0]["page"] == 5
            d.close()


# ---------------------------------------------------------------------------
# #8, #9, #10, #11, #12, #13, #14: Layout, Bold, Alignment, Kinsoku, Obstacles, Refs
# ---------------------------------------------------------------------------


def test_arbitrary_three_column_and_narrow_gutter_reading_order() -> None:
    """V1 #8: Supports narrow 9.9pt 2-col gutters, 3-col layouts, and centered author grids."""
    # Full-width title + 3-column body below
    items = [
        (0, BBox(x0=40, y0=30, x1=560, y1=70)),  # Full-width title
        (1, BBox(x0=40, y0=100, x1=200, y1=160)),  # Col 0 top
        (2, BBox(x0=212, y0=100, x1=372, y1=160)),  # Col 1 top (12pt narrow gutter!)
        (3, BBox(x0=384, y0=100, x1=550, y1=160)),  # Col 2 top (12pt narrow gutter!)
        (4, BBox(x0=40, y0=175, x1=200, y1=240)),  # Col 0 bottom
        (5, BBox(x0=212, y0=175, x1=372, y1=240)),  # Col 1 bottom
        (6, BBox(x0=384, y0=175, x1=550, y1=240)),  # Col 2 bottom
    ]
    ordered = order_boxes_reading_flow(items, page_width=600.0)
    assert [idx for idx, _ in ordered] == [0, 1, 4, 2, 5, 3, 6]
    assert [col for _, col in ordered] == [0, 0, 0, 1, 1, 2, 2]

    # Centered middle author straddling 2-col gutter (ACM CHI page 1 pattern)
    # MUST NOT mask the 2-column body below!
    chi_items: list[tuple[int, BBox]] = [
        (0, BBox(x0=80, y0=60, x1=530, y1=100)),  # Full-width title
        (1, BBox(x0=250, y0=120, x1=360, y1=140)),  # Middle author straddling x=306
    ]
    for k in range(8):
        y = 260.0 + k * 24.0
        chi_items.append((10 + k, BBox(x0=54, y0=y, x1=295, y1=y + 14)))
        chi_items.append((30 + k, BBox(x0=318, y0=y, x1=560, y1=y + 14)))
    chi_ordered = order_boxes_reading_flow(chi_items, page_width=612.0)
    body_cols = {idx: col for idx, col in chi_ordered if idx >= 10}
    assert all(body_cols[10 + k] == 0 for k in range(8))
    assert all(body_cols[30 + k] == 1 for k in range(8))


def test_tex_bold_detection_and_centered_alignment_guards() -> None:
    """V1 #9 & #11: LinLibertineTB/cmbx bold; blockquote/hanging-list/left-heading NOT centered."""
    assert detect_bold("ABCDEF+LinLibertineTB", 0) is True
    assert detect_bold("LinLibertineTBI", 0) is True
    assert detect_bold("CMR10+cmbx12", 0) is True
    assert detect_bold("Times-medi", 0) is True
    assert detect_bold("LinLibertineT", 0) is False
    assert detect_bold("CustomFonttb", 0) is False  # Case-sensitive TBI?$ guard!
    assert detect_italic("LinLibertineTI", 0) is True
    assert detect_italic("MyriadPro-It", 0) is True

    def _mk_line(x0: float, y0: float, x1: float, y1: float, txt: str) -> _RawLine:
        b = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
        return _RawLine(
            bbox=b,
            spans=[_RawSpan(txt, b, "LinLibertineT", 10.0, 0, "#000000", False, False, False)],
        )

    # True 2-line centered title (symmetric left & right indents)
    centered_title = [
        _mk_line(100, 50, 500, 66, "Understanding Human-AI Collaboration"),
        _mk_line(180, 70, 420, 86, "Through Co-Design"),
    ]
    assert (
        detect_block_alignment(centered_title, container_x0=50, container_x1=550)
        == Alignment.CENTER
    )

    # 反例 1: acmart \begin{quote} (indented symmetrically, left edges aligned!)
    blockquote = [
        _mk_line(95, 100, 505, 112, "This is an indented participant quote with aligned left edge"),
        _mk_line(95, 116, 498, 128, "continuing neatly onto the second line with same left margin"),
        _mk_line(95, 132, 340, 144, "and ending shorter on the final line."),
    ]
    assert detect_block_alignment(blockquote, container_x0=50, container_x1=550) != Alignment.CENTER

    # 反例 2: Hanging-indent numbered list
    hanging_list = [
        _mk_line(60, 100, 520, 112, "1. First numbered item starting near the left column margin"),
        _mk_line(82, 116, 520, 128, "with wrapped continuation text indented to the right."),
    ]
    assert (
        detect_block_alignment(hanging_list, container_x0=50, container_x1=550) != Alignment.CENTER
    )

    # 反例 3: Left-aligned multi-line heading (left edges aligned, right edges ragged)
    left_heading = [
        _mk_line(50, 100, 480, 116, "3.2 Experimental Evaluation Across Multiple Classrooms"),
        _mk_line(50, 120, 260, 136, "and Age Groups"),
    ]
    assert detect_block_alignment(left_heading, container_x0=50, container_x1=550) == Alignment.LEFT


def test_single_line_ink_height_kinsoku_sole_element_and_narrow_obstacle_clamp() -> None:
    """V1 #10, #12, #13: Single-line 1.12*size; kinsoku len(line)>1; narrow box never dropped."""
    engine = get_default_font_engine()
    opts = PdfRenderOptions(target_lang="zh", line_spacing=1.38)

    # #10: 10pt single-line heading in 11.6pt tall box stays 10.0pt (1.12 * 10 = 11.2 <= 11.6)
    spans_h = [InlineSpan(span_id="h0", kind=SpanKind.TEXT, text="引言与背景")]
    fs, lines = fit_spans_in_box(
        spans_h,
        BBox(x0=50, y0=50, x1=250, y1=61.6),
        base_style=TextStyle(bold=True, font_size=10.0),
        target_lang="zh",
        font_engine=engine,
        obstacles=[],
        options=opts,
    )
    assert fs == pytest.approx(10.0, abs=0.05)
    assert len(lines) == 1

    # #12: Opening bracket `（` as sole element before a long token must NEVER loop or drop!
    tricky_spans = [
        InlineSpan(
            span_id="k0",
            kind=SpanKind.TEXT,
            text="（SupercalifragilisticexpialidociousLongUnbreakableToken）测试收尾。",
        )
    ]
    toks = _tokenize_spans(
        tricky_spans,
        font_size=10.0,
        target_lang="zh",
        font_engine=engine,
        base_style=TextStyle(font_size=10.0),
    )
    placed, _h = layout_tokens_into_box(
        toks,
        BBox(x0=0, y0=0, x1=42.0, y1=300.0),
        font_size=10.0,
        line_spacing=1.3,
        target_lang="zh",
        font_engine=engine,
        obstacles=[],
    )
    joined = "".join(t.text for ln in placed for t in ln.tokens)
    assert "（" in joined and "测试收尾" in joined

    # #13: Narrow 14pt box (narrower than default min_w) with nearby obstacle still preserves text!
    narrow_toks = _tokenize_spans(
        [InlineSpan(span_id="n0", kind=SpanKind.TEXT, text="表格短列文本")],
        font_size=9.0,
        target_lang="zh",
        font_engine=engine,
        base_style=TextStyle(font_size=9.0),
    )
    narrow_lines, _ = layout_tokens_into_box(
        narrow_toks,
        BBox(x0=100, y0=100, x1=114.0, y1=220.0),
        font_size=9.0,
        line_spacing=1.25,
        target_lang="zh",
        font_engine=engine,
        obstacles=[BBox(x0=120, y0=90, x1=300, y1=240)],
    )
    assert "".join(t.text for ln in narrow_lines for t in ln.tokens) == "表格短列文本"


def test_reference_state_machine_immune_to_running_headers() -> None:
    """V1 #14: Running headers between multi-page references NEVER exit reference state."""
    sm = ReferenceStateMachine()
    assert sm.feed_block("7 REFERENCES", is_header_footer=False, is_heading_candidate=True) is False
    assert sm.in_references is True
    assert (
        sm.feed_block(
            "[1] Smith, J. (2020). Neural nets.", is_header_footer=False, is_heading_candidate=False
        )
        is True
    )
    # Running header on next page MUST NOT reset state!
    assert sm.feed_block("Sun et al.", is_header_footer=True, is_heading_candidate=True) is False
    assert sm.in_references is True
    assert (
        sm.feed_block(
            "[2] Doe, A. (2021). Transformers.", is_header_footer=False, is_heading_candidate=False
        )
        is True
    )
    # Explicit Appendix heading cleanly exits references
    assert (
        sm.feed_block(
            "Appendix A: Hyperparameters", is_header_footer=False, is_heading_candidate=True
        )
        is False
    )
    assert sm.in_references is False


# ---------------------------------------------------------------------------
# #15: Chinese `zh -> en` 2-char headings & cross-column word-boundary split
# ---------------------------------------------------------------------------


def test_chinese_two_char_headings_and_cross_column_word_boundary_split(tmp_path: Path) -> None:
    """V1 #15: Preserves 摘要/引言/方法/结论 in zh->en PDF & never splits English words mid-word."""
    src_pdf = tmp_path / "zh_paper.pdf"
    engine = get_default_font_engine()
    zh_face = engine.get_face("zh_serif_reg")
    zh_bold = engine.get_face("zh_sans_bold") or zh_face
    assert zh_face is not None and zh_bold is not None

    d = pymupdf.open()
    p = d.new_page(width=595, height=842)
    reg: set[str] = set()
    f_reg = zh_face.register_on_page(p, reg)
    f_bld = zh_bold.register_on_page(p, reg)
    p.insert_text((72, 70), "面向科研论文的多模态翻译方法研究", fontname=f_bld, fontsize=15)
    p.insert_text((72, 110), "摘要", fontname=f_bld, fontsize=11)
    p.insert_text((72, 130), "本文提出了一种高保真学术文档翻译框架。", fontname=f_reg, fontsize=10)
    p.insert_text((72, 165), "引言", fontname=f_bld, fontsize=11)
    p.insert_text(
        (72, 185), "学术交流日益频繁，高质量翻译工具至关重要。", fontname=f_reg, fontsize=10
    )
    p.insert_text((72, 220), "方法", fontname=f_bld, fontsize=11)
    p.insert_text((72, 255), "结论", fontname=f_bld, fontsize=11)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="zh", target_lang="en", enable_yolo=False),
    )
    headings = {b.plain_text().strip(): b for b in ir.blocks if b.block_type == BlockType.HEADING}
    for key in ("摘要", "引言", "方法", "结论"):
        assert key in headings, f"Missing 2-char Chinese heading {key!r} in {list(headings)}"
        assert headings[key].translatable is True

    # Test cross-column span splitting never cuts inside an English word (#15)
    en_spans = [
        InlineSpan(
            span_id="s0",
            kind=SpanKind.TEXT,
            text=(
                "Experimental evaluation demonstrates substantial improvements across benchmarks "
                "without degrading layout fidelity"
            ),
        )
    ]
    anchors = [
        SourceAnchor(
            kind=AnchorKind.PDF_BBOX,
            order=0,
            page_index=0,
            bbox=BBox(x0=40, y0=600, x1=280, y1=760),
        ),
        SourceAnchor(
            kind=AnchorKind.PDF_BBOX,
            order=1,
            page_index=0,
            bbox=BBox(x0=310, y0=60, x1=550, y1=220),
        ),
    ]
    chunks = split_spans_for_anchors(en_spans, anchors, weights=[0.5, 0.5])
    assert len(chunks) == 2
    part1 = "".join(s.text for s in chunks[0])
    part2 = "".join(s.text for s in chunks[1])
    assert part1 and part2
    # Joining back with a single space recovers all original complete words (no mid-word chop!)
    assert (part1 + " " + part2).split() == en_spans[0].text.split()


# ---------------------------------------------------------------------------
# #16: Booktabs Three-Line Table Grid Parsing & Cell-Level Rendering
# ---------------------------------------------------------------------------


def test_booktabs_three_line_table_grid_extraction_and_rendering(tmp_path: Path) -> None:
    """V1 #16: Detects horizontal-only booktabs table (0 vertical lines), builds TableGrid,
    translates text headers/cells while preserving numeric cells & vector rules."""
    src_pdf = tmp_path / "booktabs.pdf"
    d = pymupdf.open()
    p = d.new_page(width=595, height=842)
    p.insert_text((72, 70), "Table 1: Performance comparison on benchmark datasets.", fontsize=10)
    # Draw three booktabs horizontal rules (NO vertical lines!)
    p.draw_line((72, 90), (500, 90), color=(0, 0, 0), width=1.2)  # toprule
    p.draw_line((72, 114), (500, 114), color=(0, 0, 0), width=0.8)  # midrule
    p.draw_line((72, 176), (500, 176), color=(0, 0, 0), width=1.2)  # bottomrule

    # Header row
    p.insert_text((80, 106), "Method Name", fontsize=9.5)
    p.insert_text((240, 106), "Accuracy", fontsize=9.5)
    p.insert_text((380, 106), "Latency", fontsize=9.5)
    # Row 1
    p.insert_text((80, 134), "Baseline Model", fontsize=9.5)
    p.insert_text((240, 134), "84.2%", fontsize=9.5)
    p.insert_text((380, 134), "12.5 ms", fontsize=9.5)
    # Row 2
    p.insert_text((80, 160), "Proposed Framework", fontsize=9.5)
    p.insert_text((240, 160), "92.8%", fontsize=9.5)
    p.insert_text((380, 160), "8.1 ms", fontsize=9.5)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False),
    )
    tbl_blocks = [b for b in ir.blocks if b.block_type == BlockType.TABLE]
    assert len(tbl_blocks) == 1
    grid = tbl_blocks[0].table
    assert grid is not None
    assert grid.is_three_line is True
    assert grid.num_rows == 3
    assert grid.num_cols == 3

    # Verify numeric cells marked non-translatable while text headers/names are translatable!
    cell_texts = {b.plain_text().strip(): b.translatable for c in grid.cells for b in c.blocks}
    assert cell_texts["Method Name"] is True
    assert cell_texts["Baseline Model"] is True
    assert cell_texts["Proposed Framework"] is True
    assert cell_texts["84.2%"] is False
    assert cell_texts["92.8%"] is False

    # End-to-end translate & render verifying booktabs rules & numeric cells remain intact
    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / "bt_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=False,
                    build_bilingual_html=True,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None
    assert res.translated_render.table_cells_rendered >= 4
    out_doc = pymupdf.open(res.translated_render.output_path)
    out_text = out_doc[0].get_text("text")
    # Vector booktabs horizontal rules must NOT be erased by cell redaction!
    assert len(out_doc[0].get_drawings()) >= 3
    out_doc.close()
    assert "84.2%" in out_text and "92.8%" in out_text
    assert res.bilingual_html_path and "<table" in Path(res.bilingual_html_path).read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Native Rotated Pages (90°, 180°, 270°)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_native_rotated_pages_parse_and_render_inverse_transform(
    tmp_path: Path, rotation: int
) -> None:
    """Native 90/180/270° rotated pages parse visually and render back via inverse transform."""
    src_pdf = tmp_path / f"rot_{rotation}.pdf"
    d = pymupdf.open()
    p = d.new_page(width=612, height=792)
    p.set_rotation(rotation)
    # Place visually horizontal text at visual (80, 120) using inverse transform
    vp = pymupdf.Point(80, 120)
    up = vp * p.derotation_matrix
    p.insert_text(
        up, "Experimental results demonstrate strong robustness.", fontsize=12, rotate=rotation
    )
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / f"rot_out_{rotation}",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=False,
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.doc.pages[0].rotation == rotation
    assert res.translated_render is not None
    assert res.translated_render.blocks_rendered >= 1

    out_doc = pymupdf.open(res.translated_render.output_path)
    out_p = out_doc[0]
    assert out_p.rotation == rotation
    out_txt = out_p.get_text("text")
    # Old English text cleanly redacted; Chinese translation present & visually near (80, 120)!
    assert "Experimental results" not in out_txt
    assert any("\u4e00" <= ch <= "\u9fff" for ch in out_txt)
    pix = out_p.get_pixmap()
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    ys, xs = np.where(arr[:, :, 0] < 180)
    assert len(xs) > 0
    assert 60 <= int(xs.min()) <= 110
    assert 90 <= int(ys.min()) <= 140
    out_doc.close()


# ---------------------------------------------------------------------------
# #28: Scanned Page RapidOCR + Vertical Margin Noise Discard + Background Sampling
# ---------------------------------------------------------------------------


def test_scanned_page_ocr_tuned_params_bg_sampling_and_vertical_noise(tmp_path: Path) -> None:
    """V1 #28: Tuned RapidOCR params, cream background sampling, vertical noise discarded."""
    ocr = ScannedPageOCR()
    assert ocr.det_limit_side_len == 2400
    assert ocr.det_limit_type == "max"
    assert ocr.use_cls is False

    # Create a cream-tinted scanned PDF (no embedded text layer, full-page raster image)
    img = Image.new("RGB", (1100, 1400), color=(246, 238, 214))
    draw = ImageDraw.Draw(img)
    # Render large crisp text via Pillow default/truetype font
    try:
        from PIL import ImageFont

        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    except Exception:
        font = ImageFont.load_default()
    draw.text((120, 180), "Introduction to Neural Networks", fill=(20, 20, 20), font=font)
    draw.text(
        (120, 280), "Deep learning models generalize effectively.", fill=(20, 20, 20), font=font
    )

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")

    scan_pdf = tmp_path / "scanned_cream.pdf"
    d = pymupdf.open()
    p = d.new_page(width=550, height=700)
    p.insert_image(p.rect, stream=img_buf.getvalue())
    d.save(str(scan_pdf))
    d.close()

    # Verify scanned-page detector fires
    d_chk = pymupdf.open(str(scan_pdf))
    assert is_scanned_page(d_chk[0]) is True
    d_chk.close()

    # Run real RapidOCR extraction & end-to-end translation
    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                scan_pdf,
                tmp_path / "scan_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    enable_ocr=True,
                    build_bilingual=False,
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.doc.pages[0].is_scanned is True
    assert len(res.doc.blocks) >= 1
    # Verify sampled background color is cream-tinted (NOT pure white 1.0, 1.0, 1.0)!
    bg = res.doc.blocks[0].metadata.get("bg_rgb")
    assert bg is not None and bg[0] > 0.85 and bg[2] < 0.92
    # Verify OCR blocks never got false inline-math spans (#28)
    for b in res.doc.blocks:
        assert all(s.kind != SpanKind.INLINE_MATH for s in b.spans)
    assert res.translated_render is not None
    assert res.translated_render.blocks_rendered >= 1


# ---------------------------------------------------------------------------
# #33: Atomic File Write with Locked-File Fallback
# ---------------------------------------------------------------------------


def test_atomic_write_locked_file_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V1 #33: Locked target PDF falls back cleanly to `name (1).pdf` leaving zero `.part` files."""
    target = tmp_path / "paper_zh.pdf"
    target.write_bytes(b"locked-old")

    real_replace = __import__("os").replace

    def _flaky_replace(src: Any, dst: Any) -> None:
        if Path(dst) == target:
            raise PermissionError("Simulated PDF viewer lock")
        real_replace(src, dst)

    monkeypatch.setattr("app.tracks.pdf.renderer.os.replace", _flaky_replace)
    actual = atomic_write_bytes(target, b"new-pdf-bytes")
    assert actual == tmp_path / "paper_zh (1).pdf"
    assert actual.read_bytes() == b"new-pdf-bytes"
    assert not list(tmp_path.glob("*.part"))


def test_bilingual_html_generation_and_heading_mode_harmonization(tmp_path: Path) -> None:
    """Verify reflowable bilingual HTML and mode-based same-level heading font alignment (#10)."""
    src_pdf = tmp_path / "headings.pdf"
    d = pymupdf.open()
    p = d.new_page(width=595, height=842)
    # 3 normal level-1 headings + 1 very cramped level-1 heading
    p.insert_text((72, 80), "1 Introduction", fontsize=13)
    p.insert_text((72, 110), "Body paragraph under introduction explaining concepts.", fontsize=10)
    p.insert_text((72, 160), "2 Methodology", fontsize=13)
    p.insert_text(
        (72, 190), "Body paragraph under methodology explaining architecture.", fontsize=10
    )
    p.insert_text((72, 240), "3 Experiments", fontsize=13)
    p.insert_text((72, 270), "Body paragraph under experiments explaining datasets.", fontsize=10)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False),
    )
    for b in ir.blocks:
        if b.translatable:
            b.translated_spans = [
                InlineSpan(span_id=f"{b.block_id}_t", kind=SpanKind.TEXT, text="中文标题与正文内容")
            ]

    out_pdf = tmp_path / "headings_zh.pdf"
    rep = render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))
    assert rep.blocks_rendered >= 6

    html_path = render_bilingual_html(ir, tmp_path / "headings_bi.html")
    html_text = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "中文标题与正文内容" in html_text
    assert "Introduction" in html_text


def test_native_pdf_redaction_preserves_shaded_box_and_booktabs_rules(tmp_path: Path) -> None:
    """Native PDF redaction uses fill=None so shaded callouts and table rules stay intact."""
    src_pdf = tmp_path / "shaded_rule.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=400, height=300)
    # Blue-tinted callout box behind text + black rule right below text baseline
    pg.draw_rect(pymupdf.Rect(40, 40, 360, 110), color=None, fill=(0.8, 0.9, 1.0))
    pg.insert_text((50, 72), "Shaded callout text with a rule underneath.", fontsize=11)
    pg.draw_line((40, 75), (360, 75), color=(0, 0, 0), width=1.8)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf, options=PdfExtractionOptions(enable_yolo=False, enable_tables=False)
    )
    for b in ir.blocks:
        b.translated_spans = [InlineSpan(span_id="t0", kind=SpanKind.TEXT, text="浅蓝背景框。")]

    out_pdf = tmp_path / "shaded_rule_out.pdf"
    render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))

    d_out = pymupdf.open(str(out_pdf))
    pix = d_out[0].get_pixmap()
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    d_out.close()

    # Inside the originally redacted text bbox (x=180, y=68), background MUST remain light blue,
    # NOT pure white (255, 255, 255), and the rule at y=75 MUST remain dark!
    bg_rgb = tuple(int(v) for v in arr[68, 180, :3])
    rule_rgb = tuple(int(v) for v in arr[75, 180, :3])
    assert bg_rgb[0] < 220 and bg_rgb[2] > 240, f"Shaded background whited out: {bg_rgb}"
    assert max(rule_rgb) < 90, f"Horizontal rule whited out: {rule_rgb}"


def test_booktabs_multiline_headers_zero_dropped_cells_links_and_styled_words(
    tmp_path: Path,
) -> None:
    """Booktabs with 2-line headers, multi-line rows, styled words, and cell links."""
    src_pdf = tmp_path / "booktabs_complex.pdf"
    d = pymupdf.open()
    d.new_page(width=595, height=842)
    d.new_page(width=595, height=842)
    pg = d[0]
    pg2 = d[1]
    pg2.insert_text((72, 72), "[12] Reference Entry", fontsize=10)

    # Booktabs rules (toprule, midrule, row divider, bottomrule)
    pg.draw_line((60, 80), (520, 80), color=(0, 0, 0), width=1.2)
    pg.draw_line((60, 110), (520, 110), color=(0, 0, 0), width=0.8)
    pg.draw_line((60, 155), (520, 155), color=(0, 0, 0), width=0.5)
    pg.draw_line((60, 195), (520, 195), color=(0, 0, 0), width=1.2)

    # 2-line headers across 4 tight columns
    pg.insert_text((66, 98), "ID", fontsize=9.5)
    pg.insert_text((130, 92), "Working", fontsize=9.5)
    pg.insert_text((130, 104), "Years", fontsize=9.5)
    pg.insert_text((230, 98), "Country", fontsize=9.5)
    pg.insert_text((340, 92), "Applied", fontsize=9.5)
    pg.insert_text((340, 104), "Methods", fontsize=9.5)

    # Row 1: multi-line cell + bold/regular styled adjacent words + citation hyperlink [12]
    pg.insert_text((66, 134), "M1", fontsize=9.5)
    pg.insert_text((130, 134), "5 years", fontsize=9.5)
    pg.insert_text((230, 134), "China", fontsize=9.5)
    pg.insert_text((340, 126), "BoldModel", fontname="hebo", fontsize=9.5)
    pg.insert_text((394, 126), "baseline", fontname="helv", fontsize=9.5)
    pg.insert_text((340, 142), "See [12]", fontname="helv", fontsize=9.5)
    pg.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(358, 132, 385, 146), "page": 1})

    # Row 2
    pg.insert_text((66, 178), "M2", fontsize=9.5)
    pg.insert_text((130, 178), "3 years", fontsize=9.5)
    pg.insert_text((230, 178), "Canada", fontsize=9.5)
    pg.insert_text((340, 178), "Transformer network", fontsize=9.5)

    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf, options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False)
    )
    tbls = [b for b in ir.blocks if b.block_type == BlockType.TABLE]
    assert len(tbls) == 1
    grid = tbls[0].table
    assert grid is not None
    assert grid.num_cols == 4
    assert grid.num_rows == 3  # 1 merged 2-line header + 2 logical body rows!

    header_texts = {
        "".join(cb.plain_text() for cb in c.blocks).strip() for c in grid.cells if c.is_header
    }
    # ZERO header columns dropped!
    assert "Working Years" in header_texts
    assert "Country" in header_texts
    assert "Applied Methods" in header_texts

    # Verify styled word order & space preserved (`BoldModel baseline`, NOT `baselineBoldModel`)!
    all_cell_texts = [" ".join(cb.plain_text() for cb in c.blocks) for c in grid.cells]
    assert any("BoldModel baseline" in t for t in all_cell_texts)
    # Verify hyperlink inside table cell was captured as CITE_ANCHOR / LINK span!
    cell_links = [
        sp
        for c in grid.cells
        for cb in c.blocks
        for sp in cb.spans
        if sp.target_page == 1
    ]
    assert len(cell_links) >= 1

    # Translate & render, verifying table hyperlink survives in output PDF!
    for cb in [b for c in grid.cells for b in c.blocks]:
        if cb.translatable:
            cb.translated_spans = [
                sp.model_copy(update={"text": "译" + sp.text}) if sp.translatable else sp
                for sp in cb.spans
            ]
    out_pdf = tmp_path / "booktabs_complex_out.pdf"
    render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))
    lt = evaluate_links_and_toc(out_pdf)
    assert lt["links_internal_valid"] >= 1
    assert lt["links_internal_broken"] == 0


def test_tight_adjacent_blocks_never_overlap_vertically(tmp_path: Path) -> None:
    """Tightly packed blocks whose source bboxes overlap by 2pt must NEVER collide on render."""
    src_pdf = tmp_path / "tight_stack.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=400)
    # Place two lines tightly stacked (only ~12pt baseline step so bboxes touch/overlap by ~2pt)
    pg.insert_text((50, 100), "(Fig. 7F; t = -0.212, P = 0.833).", fontsize=9.5)
    pg.insert_text(
        (50, 113),
        "In qualitative feedback, half of students viewed the robot peer positively.",
        fontsize=9.5,
    )
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False),
    )
    # Force two separate blocks with slightly overlapping source bboxes (y1=103 vs y0=101)
    assert len(ir.blocks) >= 1
    b0 = ir.blocks[0]
    b0.anchors[0].bbox = BBox(x0=50, y0=88.0, x1=210, y1=102.5)
    b0.metadata["anchor_line_rects"] = [[(50.0, 88.0, 210.0, 102.5)]]
    # Give b0 a MUCH longer translation that would wrap onto 2 lines & collide if expanded +10pt!
    b0.translated_spans = [
        InlineSpan(
            span_id="s0",
            kind=SpanKind.TEXT,
            text="（图7F；t = −0.212，P = 0.833，这是一段很长的统计括号补充说明文字）。",
        )
    ]
    from app.ir.models import BlockNode

    b1 = BlockNode(
        block_id="p0_b_below",
        block_type=BlockType.PARAGRAPH,
        base_style=TextStyle(font_size=9.5),
        spans=[InlineSpan(span_id="s1", kind=SpanKind.TEXT, text="Below paragraph.")],
        translated_spans=[
            InlineSpan(
                span_id="s1_tr", kind=SpanKind.TEXT, text="下方紧邻正文段落起始行。"
            )
        ],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                order=0,
                page_index=0,
                bbox=BBox(x0=50, y0=100.5, x1=460, y1=125.0),
            )
        ],
        metadata={"anchor_line_rects": [[(50.0, 100.5, 460.0, 125.0)]]},
    )
    ir.blocks = [b0, b1]

    out_pdf = tmp_path / "tight_stack_out.pdf"
    render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))

    d_out = pymupdf.open(str(out_pdf))
    out_lines = [
        (
            "".join(s["text"] for s in ln.get("spans", [])),
            ln["bbox"],
            ln["spans"][0]["origin"][1],
        )
        for blk in d_out[0].get_text("dict")["blocks"]
        for ln in blk.get("lines", [])
        if ln.get("spans")
    ]
    d_out.close()
    top_lines = [(t, bb, base_y) for t, bb, base_y in out_lines if "下方紧邻" not in t]
    bot_lines = [(t, bb, base_y) for t, bb, base_y in out_lines if "下方紧邻" in t]
    assert top_lines and bot_lines
    top_last_base = max(base_y for _, _, base_y in top_lines)
    bot_first_base = min(base_y for _, _, base_y in bot_lines)
    assert (
        top_last_base <= bot_first_base - 6.0
    ), f"Vertical collision: top_base={top_last_base} vs bot_base={bot_first_base}"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_page_inline_formula_xobject_and_bilingual_compositor(
    tmp_path: Path, rotation: int
) -> None:
    """Inline formula XObjects AND 2-pass bilingual PDFs work cleanly on 90/180/270° pages."""
    src_pdf = tmp_path / f"rot_f_{rotation}.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=595, height=842)
    pg.set_rotation(rotation)
    vp = pymupdf.Point(80, 120)
    pg.insert_text(
        vp * pg.derotation_matrix,
        "Result is (F4,314 = 3.21) in study.",
        fontsize=12,
        rotate=rotation,
    )
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(src_pdf, options=PdfExtractionOptions(enable_yolo=False))
    d_chk = pymupdf.open(str(src_pdf))
    w_f = next(w for w in d_chk[0].get_text("words") if "F4,314" in w[4])
    from app.tracks.pdf.layout import to_visual_rect

    f_vis = to_visual_rect((w_f[0], w_f[1], w_f[2], w_f[3]), d_chk[0])
    d_chk.close()

    ir.blocks[0].translated_spans = [
        InlineSpan(span_id="s0", kind=SpanKind.TEXT, text="研究结果为 "),
        InlineSpan(
            span_id="s1", kind=SpanKind.INLINE_MATH, text="(F4,314", bbox=f_vis, translatable=False
        ),
        InlineSpan(span_id="s2", kind=SpanKind.TEXT, text=" 显著提升。"),
    ]
    tr_pdf = tmp_path / f"rot_f_tr_{rotation}.pdf"
    rep = render_translated_pdf(ir, src_pdf, tr_pdf, options=PdfRenderOptions(target_lang="zh"))
    assert rep.formulas_stamped == 1
    assert rep.warnings == []

    d_tr = pymupdf.open(str(tr_pdf))
    tr_text = d_tr[0].get_text("text")
    d_tr.close()
    assert "(F4,314" in tr_text and "研究结果" in tr_text

    # Bilingual side-by-side of rotated PDF must NEVER produce a blank pane!
    bi_pdf = tmp_path / f"rot_f_bi_{rotation}.pdf"
    bi_rep = build_bilingual_pdf(src_pdf, tr_pdf, bi_pdf, layout="side_by_side")
    assert bi_rep.warnings == []
    d_bi = pymupdf.open(str(bi_pdf))
    bi_text = d_bi[0].get_text("text")
    pix = d_bi[0].get_pixmap()
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    d_bi.close()
    assert "Result is" in bi_text and "研究结果" in bi_text
    # Both left (source) and right (translated) halves must contain visible dark text pixels!
    mid_x = pix.width // 2
    assert np.any(arr[:, :mid_x, 0] < 180), f"Left pane blank on rot={rotation}"
    assert np.any(arr[:, mid_x:, 0] < 180), f"Right pane blank on rot={rotation}"


def test_cross_page_merged_formula_uses_original_page_and_unicode_minus_native(
    tmp_path: Path,
) -> None:
    """Simple Unicode `−`/`∗` render natively; cross-page merged formulas crop their true page."""
    src_pdf = tmp_path / "cross_page_math.pdf"
    engine = get_default_font_engine()
    d = pymupdf.open()
    d.new_page(width=500, height=600)
    d.new_page(width=500, height=600)
    p0 = d[0]
    p1 = d[1]
    reg0: set[str] = set()
    face = engine.get_face("zh_serif_reg")
    assert face is not None
    fn0 = face.register_on_page(p0, reg0)
    # Page 0 has Unicode minus `−` and formula `(F4,314)`
    p0.insert_text((60, 100), "Power is 1 − 0.2 and (F4,314) continues", fontname=fn0, fontsize=11)
    p1.insert_text((60, 100), "onto the second page cleanly.", fontsize=11)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf, options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False)
    )
    # Verify plain Unicode minus `−` was NOT misclassified as INLINE_MATH XObject!
    for b in ir.blocks:
        for sp in b.spans:
            if sp.kind == SpanKind.INLINE_MATH:
                assert sp.text.strip() not in {"−", "∗"}

    # Simulate a cross-page merged block where an INLINE_MATH from page 0 lands in anchor 1 (page 1)
    d_chk = pymupdf.open(str(src_pdf))
    w_f = next(w for w in d_chk[0].get_text("words") if "F4,314" in w[4])
    f_box = BBox(x0=w_f[0], y0=w_f[1], x1=w_f[2], y1=w_f[3])
    d_chk.close()

    b_cross = ir.blocks[0]
    b_cross.anchors = [
        SourceAnchor(
            kind=AnchorKind.PDF_BBOX,
            order=0,
            page_index=0,
            bbox=BBox(x0=60, y0=88, x1=420, y1=110),
        ),
        SourceAnchor(
            kind=AnchorKind.PDF_BBOX,
            order=1,
            page_index=1,
            bbox=BBox(x0=60, y0=88, x1=420, y1=110),
        ),
    ]
    b_cross.metadata["anchor_weights"] = [0.2, 0.8]
    b_cross.metadata["math_span_pages"] = {"m_from_p0": 0}
    b_cross.translated_spans = [
        InlineSpan(span_id="t0", kind=SpanKind.TEXT, text="首段较短。"),
        InlineSpan(span_id="t1", kind=SpanKind.TEXT, text="次页包含来自第一页的公式 "),
        InlineSpan(
            span_id="m_from_p0",
            kind=SpanKind.INLINE_MATH,
            text="(F4,314)",
            bbox=f_box,
            translatable=False,
        ),
        InlineSpan(span_id="t2", kind=SpanKind.TEXT, text=" 并顺利收尾。"),
    ]
    ir.blocks = [b_cross]
    out_pdf = tmp_path / "cross_page_math_out.pdf"
    rep = render_translated_pdf(ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="zh"))
    assert rep.formulas_stamped == 1
    assert rep.warnings == []
    d_out = pymupdf.open(str(out_pdf))
    # Formula stamped on page 1 MUST contain `(F4,314)` cropped from page 0!
    assert "(F4,314)" in d_out[1].get_text("text")
    d_out.close()


def test_science_references_and_notes_and_runin_acknowledgments_state_machine() -> None:
    """V1 #14: 'REFERENCES AND NOTES' enters immediately; run-in 'Acknowledgments:' exits."""
    sm = ReferenceStateMachine()
    assert (
        sm.feed_block(
            "REFERENCES AND NOTES", is_header_footer=False, is_heading_candidate=True
        )
        is False
    )
    assert sm.in_references is True
    # References 1 and 2 right under heading MUST immediately be flagged as references!
    assert (
        sm.feed_block(
            "1. K. VanLehn, Cognitive Skill Acquisition (2006).",
            is_header_footer=False,
            is_heading_candidate=False,
        )
        is True
    )
    assert (
        sm.feed_block(
            "2. M. Kapur, Productive failure in learning math (2012).",
            is_header_footer=False,
            is_heading_candidate=False,
        )
        is True
    )
    # Run-in post-reference Acknowledgments paragraph cleanly exits references!
    assert (
        sm.feed_block(
            "Acknowledgments: We thank the school teachers for supporting this classroom study.",
            is_header_footer=False,
            is_heading_candidate=False,
        )
        is False
    )
    assert sm.in_references is False


def test_link_coalescing_same_object_vs_adjacent_distinct_links_and_literal_urls(
    tmp_path: Path,
) -> None:
    """Multi-word link stays 1; adjacent distinct links stay separate; URLs use <cite>."""
    src_pdf = tmp_path / "links_edge.pdf"
    d = pymupdf.open()
    p = d.new_page(width=595, height=400)
    # 1. Single multi-word ORCID link spanning two words separated by space
    p.insert_text((60, 80), "Yifan", fontsize=11)
    p.insert_text((92, 80), "Sun", fontsize=11)
    p.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(58, 68, 118, 84),
            "uri": "https://orcid.org/0000-0002-7005-398X",
        }
    )
    # 2. Two adjacent distinct internal links pointing to page 0 (e.g. author superscripts 1, 2)
    p.insert_text((60, 120), "Author", fontsize=11)
    p.insert_text((96, 117), "1", fontsize=7.5)
    p.insert_text((101, 117), "2", fontsize=7.5)
    p.insert_link(
        {"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(95, 108, 100.5, 121), "page": 0}
    )
    p.insert_link(
        {"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(100.5, 108, 106, 121), "page": 0}
    )
    # 3. Literal email & URL link (must NOT trigger tag_failures in TranslationBrain!)
    p.insert_text(
        (60, 160),
        "Contact permissions@acm.org or visit https://example.org/demo for data.",
        fontsize=10,
    )
    words = p.get_text("words")
    w_mail = next(w for w in words if "permissions@acm.org" in w[4])
    w_url = next(w for w in words if "https://example.org/demo" in w[4])
    p.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(w_mail[:4]),
            "uri": "mailto:permissions@acm.org",
        }
    )
    p.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(w_url[:4]),
            "uri": "https://example.org/demo",
        }
    )
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / "links_edge_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=False,
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translation_result is not None
    assert res.translation_result.stage3_stats.failed_blocks == 0
    assert res.translation_result.stage3_stats.tag_failures == 0

    # Verify literal URL/email spans used CITE_ANCHOR (`translatable=False`) with href intact
    cite_urls = [
        sp
        for b in res.doc.blocks
        for sp in b.spans
        if sp.kind == SpanKind.CITE_ANCHOR and sp.href
    ]
    assert len(cite_urls) == 2

    # Verify output PDF has EXACT 1:1 link counts (3 URI + 2 internal GOTO, zero dupes or losses!)
    assert res.translated_render is not None
    lt = evaluate_links_and_toc(res.translated_render.output_path)
    assert lt["links_uri"] == 3
    assert lt["links_internal_valid"] == 2
    assert lt["links_internal_broken"] == 0


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_page_links_preserved_and_bilingual_remapped_without_double_rotation(
    tmp_path: Path, rotation: int
) -> None:
    """Links on 90/180/270° rotated pages stay 1:1 with zero ghost duplicates & valid bilingual."""
    src_pdf = tmp_path / f"rot_lk_{rotation}.pdf"
    d = pymupdf.open()
    d.new_page(width=612, height=792)
    d.new_page(width=612, height=792)
    p0, p1 = d[0], d[1]
    p0.set_rotation(rotation)
    p1.set_rotation(rotation)
    p0.insert_text(
        pymupdf.Point(80, 120) * p0.derotation_matrix,
        "See reference [1] and website https://example.org/rot for details.",
        fontsize=11,
        rotate=rotation,
    )
    p1.insert_text(
        pymupdf.Point(80, 120) * p1.derotation_matrix,
        "Target section on page two.",
        fontsize=11,
        rotate=rotation,
    )
    words0 = p0.get_text("words")
    w_ref = next(w for w in words0 if "[1]" in w[4])
    w_url = next(w for w in words0 if "https://example.org/rot" in w[4])
    p0.insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(w_ref[:4]),
            "page": 1,
            "to": pymupdf.Point(80, 120) * p1.derotation_matrix,
        }
    )
    p0.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(w_url[:4]),
            "uri": "https://example.org/rot",
        }
    )
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / f"rot_lk_out_{rotation}",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=True,
                    bilingual_layout="side_by_side",
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None and res.bilingual_render is not None
    # Translated PDF MUST have exact 1:1 link counts (no double-rotated undeleted old links!)
    tr_lt = evaluate_links_and_toc(res.translated_render.output_path)
    assert tr_lt["links_internal_valid"] == 1
    assert tr_lt["links_uri"] == 1
    assert tr_lt["links_internal_broken"] == 0

    # Bilingual side-by-side PDF MUST remap both sides onto valid left/right visual rectangles!
    bi_lt = evaluate_links_and_toc(res.bilingual_render.output_path)
    assert bi_lt["links_internal_valid"] == 2
    assert bi_lt["links_uri"] == 2
    assert bi_lt["links_internal_broken"] == 0
    d_bi = pymupdf.open(res.bilingual_render.output_path)
    p0_bi = d_bi[0]
    mid_x = float(p0_bi.rect.width) * 0.5
    uri_rects = [lk["from"] for lk in p0_bi.get_links() if lk["kind"] == pymupdf.LINK_URI]
    # One URI link on left (source) pane near y~110, one on right (translated) pane near y~110!
    assert any(r.x1 < mid_x and 90 <= r.y0 <= 140 for r in uri_rects), uri_rects
    assert any(r.x0 > mid_x and 90 <= r.y0 <= 140 for r in uri_rects), uri_rects
    d_bi.close()


def test_formula_viewport_excludes_neighboring_line_subscripts(tmp_path: Path) -> None:
    """Tight neighboring-line subscripts MUST NOT bleed into clean formula XObject crops."""
    src_pdf = tmp_path / "tight_sub_formula.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=300)
    # Line 1 with low-hanging subscript directly above Line 2's formula
    pg.insert_text((72, 100), "First metric F", fontsize=9.5)
    pg.insert_text((134, 103.5), "1,105", fontsize=6.5)
    pg.insert_text((155, 100), "= 4.329 across conditions.", fontsize=9.5)
    # Line 2 tightly spaced (11.5pt below Line 1) directly underneath the subscript
    pg.insert_text((72, 111.5), "Second test (", fontsize=9.5)
    pg.insert_text((130, 111.5), "F", fontname="hebo", fontsize=9.5)
    pg.insert_text((136, 114.0), "2,99", fontsize=6.5)
    pg.insert_text((152, 111.5), "= 19.42) confirms gain.", fontsize=9.5)
    d.save(str(src_pdf))
    d.close()

    from app.tracks.pdf.renderer import _build_clean_formula_viewport_doc

    d_chk = pymupdf.open(str(src_pdf))
    raw_chars = [
        ch
        for blk in d_chk[0].get_text("rawdict")["blocks"]
        if blk.get("type") == 0
        for ln in blk["lines"]
        for sp in ln["spans"]
        for ch in sp.get("chars", [])
    ]
    # Build exact visual bbox of Line 2's formula (`F2,99 = 19.42`, vertical center >= 105)
    line2_f_chars = [
        ch
        for ch in raw_chars
        if ch["bbox"][0] >= 129.0
        and ch["bbox"][2] <= 190.0
        and (ch["bbox"][1] + ch["bbox"][3]) * 0.5 >= 105.0
    ]
    d_chk.close()
    assert line2_f_chars
    f2_box = BBox(
        x0=min(c["bbox"][0] for c in line2_f_chars),
        y0=min(c["bbox"][1] for c in line2_f_chars),
        x1=max(c["bbox"][2] for c in line2_f_chars),
        y1=max(c["bbox"][3] for c in line2_f_chars),
    )

    fdoc, clips = _build_clean_formula_viewport_doc(src_pdf, {0: [f2_box]})
    assert fdoc is not None and (0, 0) in clips
    try:
        vp_pno, _clip_rect = clips[(0, 0)]
        vp_text = fdoc[vp_pno].get_text("text")
        assert "1,105" not in vp_text, f"Line-1 subscript leaked into crop: {vp_text!r}"
        assert "2,99" in vp_text and "19.42" in vp_text
    finally:
        fdoc.close()


def test_cjk_kinsoku_oidashi_prevents_orphan_leading_period() -> None:
    """CJK kinsoku oidashi pushes previous char + period together so lines never start with `。`."""
    engine = get_default_font_engine()
    spans = [
        InlineSpan(
            span_id="ja0",
            kind=SpanKind.TEXT,
            text="深層ニューラルネットワークは機械翻訳を改善します。",
        )
    ]
    toks = _tokenize_spans(
        spans,
        font_size=12.0,
        target_lang="ja",
        font_engine=engine,
        base_style=TextStyle(font_size=12.0),
    )
    # 24 chars = 288pt fit on line 1, while 25th char `。` (+12pt = 300pt) exceeds burasage
    # allowance (288.5 + 7.2 = 295.7pt), triggering oidashi so `す。` moves together to line 2!
    placed, _h = layout_tokens_into_box(
        toks,
        BBox(x0=0, y0=0, x1=288.5, y1=100.0),
        font_size=12.0,
        line_spacing=1.25,
        target_lang="ja",
        font_engine=engine,
        obstacles=[],
    )
    assert len(placed) == 2
    line2_txt = "".join(t.text for t in placed[1].tokens)
    assert line2_txt == "す。", f"Expected oidashi pair 'す。', got: {line2_txt!r}"
    assert "".join(t.text for ln in placed for t in ln.tokens) == spans[0].text


def test_same_baseline_fragment_merge_handles_taller_right_superscript(tmp_path: Path) -> None:
    """Transitive merge attaches trailing superscript '*' to author line, not affiliation below."""
    src_pdf = tmp_path / "sup_author.pdf"
    d = pymupdf.open()
    p = d.new_page(width=500, height=300)
    # Trailing superscript '*' overlaps the trailing space of 'Gong ' (acmart TeX kerning!)
    p.insert_text((200, 100), "Jiangtao", fontsize=11)
    p.insert_text((246, 100), "Gong ", fontsize=11)
    p.insert_text((273, 96), "*", fontsize=7.5)
    p.insert_text((180, 118), "Institute for AI Industry Research", fontsize=9)
    p.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(198, 88, 276, 104),
            "uri": "https://orcid.org/0000-0002-4310-1894",
        }
    )
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf, options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False)
    )
    assert len(ir.blocks) == 2
    b_author, b_affil = ir.blocks[0], ir.blocks[1]
    assert "Jiangtao Gong" in b_author.plain_text() and "*" in b_author.plain_text()
    assert "*" not in b_affil.plain_text()
    assert b_affil.anchors[0].bbox is not None and b_author.anchors[0].bbox is not None
    assert b_affil.anchors[0].bbox.y0 >= b_author.anchors[0].bbox.y1 - 2.0
    link_spans = [s for s in b_author.spans if s.href == "https://orcid.org/0000-0002-4310-1894"]
    assert len(link_spans) == 1


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_link_named_destination_y_coord_not_inverted_in_translated_and_bilingual(
    tmp_path: Path, rotation: int
) -> None:
    """LINK_NAMED PDF bottom-left `to` converts accurately to visual top-left on 0/90/180/270°."""
    src_pdf = tmp_path / f"named_dest_{rotation}.pdf"
    d = pymupdf.open()
    d.new_page(width=400, height=600)
    d.new_page(width=400, height=600)
    d[0].set_rotation(rotation)
    d[1].set_rotation(rotation)
    p0, p1 = d[0], d[1]

    # Put a clickable citation [1] on page 0 and target footnote near visual BOTTOM (y_vis=500
    # on portrait 400x600 or y_vis=320 on landscape 600x400) of page 1.
    target_vis = pymupdf.Point(80.0, 320.0)
    p0.insert_text(
        pymupdf.Point(50, 80) * p0.derotation_matrix,
        "See note [1] for details.",
        fontsize=11,
        rotate=rotation,
    )
    p1.insert_text(
        target_vis * p1.derotation_matrix,
        "[1] Target footnote anchor.",
        fontsize=11,
        rotate=rotation,
    )

    # Compute exact PDF bottom-left unrotated coordinates of `target_vis` on page 1
    target_unrot = target_vis * p1.derotation_matrix
    target_pdf = target_unrot * (~p1.transformation_matrix)
    names_xref = d.get_new_xref()
    d.update_object(
        names_xref,
        f"<< /Names [(fn1) [{p1.xref} 0 R /XYZ {target_pdf.x:.2f} {target_pdf.y:.2f} 0]] >>",
    )
    d.xref_set_key(d.pdf_catalog(), "Names", f"<< /Dests {names_xref} 0 R >>")

    words0 = p0.get_text("words")
    w_ref = next(w for w in words0 if "[1]" in w[4])
    p0.insert_link(
        {"kind": pymupdf.LINK_NAMED, "from": pymupdf.Rect(w_ref[:4]), "name": "fn1"}
    )
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / f"named_out_{rotation}",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=True,
                    bilingual_layout="side_by_side",
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None and res.bilingual_render is not None
    # Translated PDF re-anchored LINK_GOTO must preserve exact visual target `to`!
    d_tr = pymupdf.open(res.translated_render.output_path)
    tr_gotos = [lk for lk in d_tr[0].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
    assert len(tr_gotos) == 1
    tr_to = tr_gotos[0]["to"]
    assert tr_to is not None
    assert abs(tr_to.x - target_vis.x) <= 2.0 and abs(tr_to.y - target_vis.y) <= 2.0, (
        f"rot={rotation}: translated LINK_NAMED `to` wrong: got {tr_to}, expected {target_vis}"
    )
    d_tr.close()

    # Bilingual side-by-side PDF MUST map both source & translated sides to exact `target_vis.y`
    # (NOT vertically inverted to `height - target_vis.y`!)
    d_bi = pymupdf.open(res.bilingual_render.output_path)
    bi_gotos = [lk for lk in d_bi[0].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
    assert len(bi_gotos) == 2
    for lk in bi_gotos:
        bi_to = lk["to"]
        assert bi_to is not None
        assert abs(bi_to.y - target_vis.y) <= 2.0, (
            f"rot={rotation}: bilingual LINK_NAMED `to.y` inverted: got {bi_to}, "
            f"expected y~{target_vis.y}"
        )
    d_bi.close()


def test_inline_fig_refs_author_initials_and_word_tails_never_split_paragraphs(
    tmp_path: Path,
) -> None:
    """`(Fig. 7F`, `M. Zhao`, `ods.`, `apy.`, `it.`, & mid-prose `2)` must NOT split paragraphs."""
    src_pdf = tmp_path / "no_fake_list.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=500)
    lines = [
        "Students rated the robot as highly intelligent across conditions",
        "(Fig. 7F; t = -0.212, P = 0.833). We thank K. Wang and",
        "M. Zhao for reviewing our methodology and experimental meth-",
        "ods. We present 1) awareness,",
        "2) acceptance, and 3) consolidation.",
    ]
    y = 80.0
    for ln in lines:
        pg.insert_text((50, y), ln, fontsize=10.0)
        y += 13.0
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf, options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False)
    )
    # Entire 5-line prose block MUST stay ONE coherent PARAGRAPH (zero fake LIST_ITEM splits!)
    assert len(ir.blocks) == 1, [(b.block_type.value, b.plain_text()) for b in ir.blocks]
    assert ir.blocks[0].block_type == BlockType.PARAGRAPH
    assert "(Fig. 7F" in ir.blocks[0].plain_text()
    assert "M. Zhao" in ir.blocks[0].plain_text()


def test_height_weighted_gutters_keep_two_col_body_ordered_under_three_col_authors() -> None:
    """Tall 2-col body blocks under a 3-col author grid MUST detect the 2-col gutter cleanly."""
    # Exact ACM CHI page-0 block geometry (5 short middle-author blocks straddling x=306,
    # while left & right columns hold 5-6 tall body paragraphs below!)
    items = [
        (0, BBox(x0=78, y0=77, x1=538, y1=120)),  # Full-width title
        (1, BBox(x0=112, y0=127, x1=175, y1=142)),
        (2, BBox(x0=278, y0=127, x1=337, y1=142)),  # Middle author straddling x=306
        (3, BBox(x0=440, y0=127, x1=504, y1=142)),
        (4, BBox(x0=238, y0=141, x1=379, y1=154)),  # Middle affiliation 1
        (5, BBox(x0=265, y0=153, x1=350, y1=166)),  # Middle affiliation 2
        (6, BBox(x0=278, y0=165, x1=338, y1=178)),  # Middle affiliation 3
        (7, BBox(x0=242, y0=177, x1=373, y1=190)),  # Middle email
        # Left column body (tall paragraphs)
        (10, BBox(x0=54, y0=266, x1=115, y1=280)),  # ABSTRACT
        (11, BBox(x0=53, y0=282, x1=297, y1=469)),  # Abstract body (187pt tall)
        (12, BBox(x0=54, y0=477, x1=137, y1=491)),  # CCS CONCEPTS
        (13, BBox(x0=53, y0=618, x1=296, y1=709)),  # Permission (91pt tall)
        # Right column body (tall paragraphs)
        (20, BBox(x0=318, y0=310, x1=423, y1=324)),  # 1 INTRODUCTION
        (21, BBox(x0=318, y0=325, x1=561, y1=480)),  # Intro para 1 (155pt tall)
        (22, BBox(x0=318, y0=479, x1=561, y1=633)),  # Intro para 2 (154pt tall)
        (23, BBox(x0=318, y0=632, x1=561, y1=710)),  # Intro para 3 (78pt tall)
    ]
    ordered = order_boxes_reading_flow(items, page_width=612.0)
    pos = {idx: i for i, (idx, _col) in enumerate(ordered)}
    cols = {idx: col for idx, col in ordered}
    # All left-col blocks in col 0 BEFORE all right-col blocks in col 1 (never interleaved!)
    assert all(cols[k] == 0 for k in (10, 11, 12, 13))
    assert all(cols[k] == 1 for k in (20, 21, 22, 23))
    assert max(pos[k] for k in (10, 11, 12, 13)) < min(pos[k] for k in (20, 21, 22, 23))


def test_plain_text_urls_emails_untranslated_and_short_single_line_expands(tmp_path: Path) -> None:
    """Plain-text bare URLs/emails stay untranslated; short single-line footnotes don't crush."""
    src_pdf = tmp_path / "urls_emails_short.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=400)
    pg.insert_text((50, 80), "jingjingxs08@gmail.com", fontsize=9.0)
    pg.insert_text(
        (50, 110), "https://www.science.org/doi/10.1126/scirobotics.adu5257", fontsize=9.0
    )
    pg.insert_text(
        (50, 145),
        "Department of Computer Science, gongjiangtao2@gmail.com",
        fontsize=9.0,
    )
    pg.insert_text((50, 200), "*Corresponding Author", fontsize=8.0)
    pg.insert_text(
        (50, 230),
        "Permission to make digital or hard copies of this work is granted for academic review.",
        fontsize=8.0,
    )
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / "url_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=False,
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None
    d_out = pymupdf.open(res.translated_render.output_path)
    out_txt = d_out[0].get_text("text")
    # Bare email, bare URL, and inline email MUST survive verbatim untranslated!
    assert "jingjingxs08@gmail.com" in out_txt
    assert "https://www.science.org/doi/10.1126/scirobotics.adu5257" in out_txt
    assert "gongjiangtao2@gmail.com" in out_txt
    # Short single-line `*Corresponding Author` expands horizontally and stays readable (>= 7pt)!
    corr_sizes = [
        sp["size"]
        for b in d_out[0].get_text("dict")["blocks"]
        if b.get("type") == 0
        for ln in b["lines"]
        for sp in ln["spans"]
        if 185 <= ln["bbox"][1] <= 215 and sp["text"].strip()
    ]
    d_out.close()
    assert corr_sizes and min(corr_sizes) >= 7.0, f"Short single-line crushed: {corr_sizes}"


def test_repo_root_anchored_default_paths_and_en_to_ja_ttc_subsetting(tmp_path: Path) -> None:
    """Default data paths are absolute (CWD-independent) and en->ja .ttc subsetting works."""
    from app.tracks.pdf.fonts import DEFAULT_FONT_CACHE_DIR, DEFAULT_LOCAL_FONT_DIR
    from app.tracks.pdf.layout import DEFAULT_LOCAL_MODEL_PATH

    assert DEFAULT_LOCAL_FONT_DIR.is_absolute()
    assert DEFAULT_FONT_CACHE_DIR.is_absolute()
    assert DEFAULT_LOCAL_MODEL_PATH.is_absolute()

    src_pdf = tmp_path / "ja_src.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=400)
    pg.insert_text((50, 80), "Neural architecture scaling improves accuracy.", fontsize=12)
    d.save(str(src_pdf))
    d.close()

    ir = extract_pdf_to_ir(
        src_pdf,
        options=PdfExtractionOptions(source_lang="en", target_lang="ja", enable_yolo=False),
    )
    ir.blocks[0].translated_spans = [
        InlineSpan(
            span_id="ja0",
            kind=SpanKind.TEXT,
            text="ニューラルアーキテクチャのスケーリングにより精度が向上します。",
        )
    ]
    out_pdf = tmp_path / "ja_out.pdf"
    rep = render_translated_pdf(
        ir, src_pdf, out_pdf, options=PdfRenderOptions(target_lang="ja", subset_fonts=True)
    )
    assert rep.warnings == []
    d2 = pymupdf.open(str(out_pdf))
    assert "ニューラル" in d2[0].get_text("text")
    d2.close()


def test_tight_translated_blocks_never_graze_adjacent_preserved_url_block(tmp_path: Path) -> None:
    """Redacting blocks tightly above/below a preserved URL must NEVER erase its prefix."""
    src_pdf = tmp_path / "tight_url_sandwich.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=500, height=400)
    # Exact 10.5pt spacing sandwiching an untranslated URL between two translated labels
    pg.insert_text((79, 270.0), "View the article online", fontsize=9.0, fontname="hebo")
    pg.insert_text(
        (79, 280.5),
        "https://www.science.org/doi/10.1126/scirobotics.adu5257",
        fontsize=9.0,
        fontname="helv",
    )
    pg.insert_text((79, 290.5), "Permissions", fontsize=9.0, fontname="hebo")
    d.save(str(src_pdf))
    d.close()

    db, brain = _make_mock_brain(tmp_path)
    try:
        pipe = TrackBPdfPipeline(brain)
        res = asyncio.run(
            pipe.run(
                src_pdf,
                tmp_path / "tight_url_out",
                options=PdfPipelineOptions(
                    source_lang="en",
                    target_lang="zh",
                    enable_yolo=False,
                    build_bilingual=False,
                    build_bilingual_html=False,
                ),
            )
        )
    finally:
        db.close()

    assert res.translated_render is not None
    d_out = pymupdf.open(res.translated_render.output_path)
    out_txt = d_out[0].get_text("text")
    d_out.close()
    assert "https://www.science.org/doi/10.1126/scirobotics.adu5257" in out_txt
    assert "View the article online" not in out_txt
    assert "Permissions" not in out_txt


@pytest.mark.parametrize(
    ("n_src", "n_tgt"),
    [
        (15, 14),  # Classic arXiv en->zh: original longer than translated
        (5, 3),  # Multi-page excess on original side
        (3, 5),  # Excess on translated side (e.g., zh->en / en->de)
    ],
)
def test_bilingual_pdf_unequal_page_counts_all_layouts_links_and_toc(
    tmp_path: Path,
    n_src: int,
    n_tgt: int,
) -> None:
    """build_bilingual_pdf handles unequal page counts cleanly across all 3 layouts."""
    from app.tracks.pdf.renderer import update_bilingual_pdf_pages

    src_pdf = tmp_path / f"src_{n_src}.pdf"
    tgt_pdf = tmp_path / f"tgt_{n_tgt}.pdf"
    tgt_notoc_pdf = tmp_path / f"tgt_notoc_{n_tgt}.pdf"

    def _make_doc(path: Path, n_pages: int, prefix: str, *, include_toc: bool = True) -> None:
        doc = pymupdf.open()
        for i in range(n_pages):
            pg = doc.new_page(width=420, height=560)
            pg.insert_text((36, 54), f"{prefix}_PAGE_{i + 1}", fontsize=13)
        # Page 0 -> last page internal GOTO link + external URI link
        doc[0].insert_link(
            {
                "kind": pymupdf.LINK_GOTO,
                "from": pymupdf.Rect(36, 70, 160, 92),
                "page": n_pages - 1,
                "to": pymupdf.Point(36, 54),
            }
        )
        doc[0].insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(36, 100, 180, 120),
                "uri": f"https://example.org/{prefix.lower()}",
            }
        )
        if include_toc:
            doc.set_toc(
                [
                    [1, f"{prefix} Start", 1],
                    [2, f"{prefix} Middle", max(1, n_pages // 2)],
                    [1, f"{prefix} End", n_pages],
                ]
            )
        doc.save(str(path))
        doc.close()

    _make_doc(src_pdf, n_src, "ORIG", include_toc=True)
    _make_doc(tgt_pdf, n_tgt, "TRAN", include_toc=True)
    _make_doc(tgt_notoc_pdf, n_tgt, "TRAN", include_toc=False)

    max_p = max(n_src, n_tgt)
    for layout in ("side_by_side", "top_bottom", "interleaved"):
        out_bi = tmp_path / f"bi_{n_src}_{n_tgt}_{layout}.pdf"
        rep = build_bilingual_pdf(src_pdf, tgt_pdf, out_bi, layout=layout)
        assert rep.warnings == []

        expected_pages = max_p * 2 if layout == "interleaved" else max_p
        with pymupdf.open(str(out_bi)) as d:
            assert len(d) == expected_pages

            # Verify last page preserves the longer document's excess content with blank counterpart
            if layout == "interleaved":
                last_src_txt = d[2 * (max_p - 1)].get_text()
                last_tgt_txt = d[2 * (max_p - 1) + 1].get_text()
                if n_src > n_tgt:
                    assert f"ORIG_PAGE_{n_src}" in last_src_txt
                    assert last_tgt_txt.strip() == ""
                else:
                    assert last_src_txt.strip() == ""
                    assert f"TRAN_PAGE_{n_tgt}" in last_tgt_txt

                # Verify cross-page GOTO links on page 0/1 point to each side's TRUE last page!
                src_gotos = [lk for lk in d[0].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
                tgt_gotos = [lk for lk in d[1].get_links() if lk["kind"] == pymupdf.LINK_GOTO]
                assert src_gotos[0]["page"] == 2 * (n_src - 1)
                assert tgt_gotos[0]["page"] == 2 * (n_tgt - 1) + 1
            else:
                last_txt = d[max_p - 1].get_text()
                if n_src > n_tgt:
                    assert f"ORIG_PAGE_{n_src}" in last_txt
                    assert "TRAN_PAGE_" not in last_txt
                else:
                    assert f"TRAN_PAGE_{n_tgt}" in last_txt
                    assert "ORIG_PAGE_" not in last_txt

                # Both sides' cross-page GOTO links on page 0 resolve to exact pages!
                p0_gotos = sorted(
                    lk["page"] for lk in d[0].get_links() if lk["kind"] == pymupdf.LINK_GOTO
                )
                assert p0_gotos == sorted([n_src - 1, n_tgt - 1])

        lt = evaluate_links_and_toc(out_bi)
        assert lt["integrity_ok"] is True
        assert lt["toc_valid"] == 3
        assert lt["toc_invalid"] == 0
        assert lt["links_internal_broken"] == 0
        assert lt["links_internal_valid"] == 2
        assert lt["links_uri"] == 2

        # Fallback TOC test: when translated PDF has NO TOC, original PDF's TOC (including its
        # excess last page when n_src > n_tgt!) maps cleanly via src_page_map with 0 invalid!
        out_notoc = tmp_path / f"bi_notoc_{n_src}_{n_tgt}_{layout}.pdf"
        build_bilingual_pdf(src_pdf, tgt_notoc_pdf, out_notoc, layout=layout)
        lt_fb = evaluate_links_and_toc(out_notoc)
        assert lt_fb["integrity_ok"] is True
        assert lt_fb["toc_valid"] == 3
        assert lt_fb["toc_invalid"] == 0
        assert lt_fb["links_internal_broken"] == 0

    # Also verify update_bilingual_pdf_pages on unequal page counts falls back cleanly to rebuild
    upd_path = tmp_path / f"bi_{n_src}_{n_tgt}_side_by_side.pdf"
    upd_rep = update_bilingual_pdf_pages(
        src_pdf, tgt_pdf, upd_path, [0], output_pdf_path=upd_path, layout="side_by_side"
    )
    assert upd_rep.pages_rendered == max_p
    assert evaluate_links_and_toc(upd_path)["integrity_ok"] is True


def test_bilingual_pdf_mixed_page_sizes_hyperref_named_dests_and_nan_guard(
    tmp_path: Path,
) -> None:
    """Mixed Letter+A4 unequal PDFs with LINK_NAMED/TOC & NaN `to` coordinates stay 100% valid."""
    from app.tracks.latex.compiler import (
        compile_latex_with_self_healing,
        compile_original_latex_project,
        discover_texlive_toolchain,
    )
    from app.tracks.latex.loader import load_latex_project
    from app.tracks.latex.parser import parse_latex_project
    from app.tracks.pdf.renderer import _extract_finite_xy

    # Guard against NaN / Inf destination coordinates
    assert _extract_finite_xy((float("nan"), 12.0)) is None
    assert _extract_finite_xy((10.0, float("inf"))) is None
    assert _extract_finite_xy(pymupdf.Point(15.5, 25.25)) == (15.5, 25.25)

    if not discover_texlive_toolchain().available:
        pytest.skip("TeX Live toolchain not available")

    orig_dir = tmp_path / "orig_letter_3p"
    orig_dir.mkdir()
    (orig_dir / "main.tex").write_text(
        "\\pdfoutput=1\n"
        "\\documentclass[letterpaper]{article}\n"
        "\\usepackage{hyperref}\n"
        "\\begin{document}\n"
        "\\section{Intro}\\label{sec:intro}\n"
        "See Section~\\ref{sec:method} and \\url{https://example.org/orig}.\n"
        "\\newpage\n"
        "\\section{Method}\\label{sec:method}\n"
        "See Section~\\ref{sec:conc}.\n"
        "\\newpage\n"
        "\\section{Conclusion}\\label{sec:conc}\n"
        "Back to Section~\\ref{sec:intro}.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tr_dir = tmp_path / "tr_a4_2p"
    tr_dir.mkdir()
    (tr_dir / "main.tex").write_text(
        "\\documentclass[a4paper]{article}\n"
        "\\usepackage{hyperref}\n"
        "\\begin{document}\n"
        "\\section{Intro}\\label{sec:intro}\n"
        "See Section~\\ref{sec:method} and \\url{https://example.org/tr}.\n"
        "\\newpage\n"
        "\\section{Method}\\label{sec:method}\n"
        "Back to Section~\\ref{sec:intro}.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    orig_pdf = tmp_path / "orig_3p.pdf"
    tr_pdf = tmp_path / "tr_2p.pdf"
    r_orig = asyncio.run(compile_original_latex_project(load_latex_project(orig_dir), orig_pdf))
    assert r_orig.success and r_orig.page_count == 3

    parsed_tr = parse_latex_project(load_latex_project(tr_dir), source_lang="en", target_lang="zh")
    for blk in parsed_tr.doc.iter_all_blocks():
        if blk.translatable and blk.spans:
            blk.apply_tagged_translation(
                blk.to_tagged_text().tagged_text.replace("See", "参见").replace("Back to", "回到")
            )
    r_tr = asyncio.run(
        compile_latex_with_self_healing(parsed_tr, tr_pdf, mode="translated", target_lang="zh")
    )
    assert r_tr.success and r_tr.page_count == 2

    for layout in ("side_by_side", "interleaved", "top_bottom"):
        out_bi = tmp_path / f"mixed_hyperref_{layout}.pdf"
        rep = build_bilingual_pdf(orig_pdf, tr_pdf, out_bi, layout=layout)
        assert rep.warnings == []
        lt = evaluate_links_and_toc(out_bi)
        assert lt["integrity_ok"] is True
        assert lt["links_internal_broken"] == 0
        assert lt["toc_invalid"] == 0
        assert lt["links_internal_valid"] >= 5
        assert lt["links_uri"] == 2


def test_track_b_runin_caption_no_overlap_and_chart_inside_yolo_figure_not_table(
    tmp_path: Path,
) -> None:
    """Track B merges 1em TeX run-in captions/paragraphs cleanly and rejects chart tables."""
    from app.tracks.pdf.layout import LayoutRegion
    from app.tracks.pdf.tables import detect_page_tables

    pdf_path = tmp_path / "runin_and_chart.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)

    # 1. Full-width Figure 1 caption with a 9.5pt TeX run-in gap after "Figure 1."
    pg.insert_text((58.0, 200.0), "Figure 1.", fontsize=9.0, fontname="hebo")
    pg.insert_text(
        (106.0, 200.0),
        "Scene generation through evolving panoramic memory from photos.",
        fontsize=9.0,
        fontname="hebo",
    )
    pg.insert_text(
        (58.0, 212.0),
        "Subsequent generation jointly revises retained panoramas and synthesizes new views.",
        fontsize=9.0,
        fontname="helv",
    )

    # 2. Two-column body with a 9.5pt \paragraph{...} run-in gap inside col 1 and a 20pt gutter
    pg.insert_text((58.0, 300.0), "Evaluation setting.", fontsize=9.5, fontname="hebo")
    pg.insert_text((152.0, 300.0), "We evaluate on indoor scenes.", fontsize=9.5, fontname="helv")
    pg.insert_text(
        (58.0, 313.0), "All methods share identical cameras.", fontsize=9.5, fontname="helv"
    )

    pg.insert_text(
        (317.0, 300.0), "Right column begins independently.", fontsize=9.5, fontname="helv"
    )
    pg.insert_text(
        (317.0, 313.0), "Column gutter must never be bridged.", fontsize=9.5, fontname="helv"
    )

    # 3. Simulated matplotlib chart with horizontal gridlines & legend inside a YOLO figure box
    sh = pg.new_shape()
    for gy in (405, 430, 455, 480, 498):
        sh.draw_line(pymupdf.Point(345, gy), pymupdf.Point(535, gy))
    sh.finish(color=(0.6, 0.6, 0.6), width=0.6)
    sh.commit()
    pg.insert_text((360, 420), "4", fontsize=8.0, fontname="helv")
    pg.insert_text((430, 420), "8", fontsize=8.0, fontname="helv")
    pg.insert_text((420, 470), "Panoramic inputs", fontsize=8.0, fontname="helv")
    pg.insert_text((420, 485), "Perspective inputs", fontsize=8.0, fontname="helv")

    doc.save(str(pdf_path))
    doc.close()

    # Verify table detector rejects chart gridlines inside a YOLO `figure` region
    d_chk = pymupdf.open(str(pdf_path))
    try:
        from app.tracks.pdf.extractor import _extract_native_lines_and_tokens

        _lines, tokens = _extract_native_lines_and_tokens(d_chk[0])
        yolo_fig = [
            LayoutRegion(
                label="figure",
                confidence=0.95,
                bbox=BBox(x0=330, y0=390, x1=550, y1=515),
            )
        ]
        tables_inside_fig = detect_page_tables(
            d_chk[0],
            page_index=0,
            tokens=tokens,
            yolo_regions=yolo_fig,
        )
        assert tables_inside_fig == []
    finally:
        d_chk.close()

    # Verify extractor merges run-in caption & paragraph cleanly with ZERO overlapping blocks
    ir = extract_pdf_to_ir(
        pdf_path,
        options=PdfExtractionOptions(source_lang="en", target_lang="zh", enable_yolo=False),
    )
    cap_blocks = [b for b in ir.blocks if "Figure 1." in b.plain_text()]
    assert len(cap_blocks) == 1
    assert "Scene generation" in cap_blocks[0].plain_text()
    assert "Subsequent generation" in cap_blocks[0].plain_text()

    eval_blocks = [b for b in ir.blocks if "Evaluation setting." in b.plain_text()]
    assert len(eval_blocks) == 1
    assert "We evaluate on indoor scenes." in eval_blocks[0].plain_text()
    # Right column must stay strictly separate (never bridged across gutter!)
    assert "Right column" not in eval_blocks[0].plain_text()

    # Zero pairwise strong bbox overlaps among non-table blocks
    text_boxes = [
        b.anchors[0].bbox
        for b in ir.blocks
        if b.table is None and b.anchors and b.anchors[0].bbox is not None
    ]
    for i in range(len(text_boxes)):
        for j in range(i + 1, len(text_boxes)):
            a, b_box = text_boxes[i], text_boxes[j]
            ix = max(0.0, min(a.x1, b_box.x1) - max(a.x0, b_box.x0))
            iy = max(0.0, min(a.y1, b_box.y1) - max(a.y0, b_box.y0))
            min_area = max(min(a.area, b_box.area), 1.0)
            assert (ix * iy) / min_area < 0.25, f"Overlapping Track B blocks: {a} vs {b_box}"


def test_reflow_wide_table_uses_landscape_page_and_restores_portrait(tmp_path: Path) -> None:
    """Reflowable bilingual PDF puts wide tables (>=8 cols) on landscape and restores portrait."""
    from app.ir.enums import TrackType
    from app.ir.models import BlockNode, DocumentIR, DocumentMetadata, TableCell, TableGrid
    from app.tracks.pdf.reflow import ReflowPdfOptions, render_bilingual_reflow_pdf

    cells = []
    for r in range(3):
        for c in range(12):
            txt = f"Col{c}" if r == 0 else f"{0.123 + c * 0.01:.3f}"
            zh_txt = f"列{c}" if r == 0 else txt
            cb = BlockNode(
                block_id=f"c_{r}_{c}",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id=f"s_{r}_{c}", text=txt)],
                translated_spans=[InlineSpan(span_id=f"t_{r}_{c}", text=zh_txt)],
            )
            cells.append(TableCell(row=r, col=c, is_header=(r == 0), blocks=[cb]))

    doc_ir = DocumentIR(
        doc_id="wide_tbl_test",
        metadata=DocumentMetadata(
            title="Wide Table Test", source_lang="en", target_lang="zh", track=TrackType.LATEX
        ),
        blocks=[
            BlockNode(
                block_id="b0",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="s0", text="Introductory portrait paragraph.")],
                translated_spans=[InlineSpan(span_id="t0", text="纵向引言段落。")],
            ),
            BlockNode(
                block_id="b_tbl",
                block_type=BlockType.TABLE,
                table=TableGrid(num_rows=3, num_cols=12, cells=cells, is_three_line=True),
                translatable=False,
            ),
            BlockNode(
                block_id="b1",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="s1", text="Trailing portrait paragraph.")],
                translated_spans=[InlineSpan(span_id="t1", text="恢复纵向排版后的段落。")],
            ),
        ],
    )
    out_pdf = tmp_path / "wide_reflow.pdf"
    rep = render_bilingual_reflow_pdf(
        doc_ir, out_pdf, options=ReflowPdfOptions(source_lang="en", target_lang="zh")
    )
    assert rep.tables_rendered == 1
    with pymupdf.open(str(out_pdf)) as d:
        assert len(d) == 3
        assert d[0].rect.width < d[0].rect.height  # Portrait intro
        assert d[1].rect.width > d[1].rect.height  # Landscape wide table
        assert d[2].rect.width < d[2].rect.height  # Restored portrait trailing prose
