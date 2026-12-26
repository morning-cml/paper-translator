"""Contract and edge-case tests for Canonical Document IR models."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ir import (
    IR_SCHEMA_VERSION,
    Alignment,
    AnchorKind,
    BBox,
    BlockNode,
    BlockType,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    PageNode,
    SectionNode,
    SourceAnchor,
    SpanKind,
    TableCell,
    TableGrid,
    TextStyle,
    TrackType,
)


def _sample_document_ir() -> DocumentIR:
    """Build a realistic multi-page, multi-anchor, rich-style, three-line-table DocumentIR."""
    sec_root = SectionNode(
        section_id="sec_1",
        title="Introduction",
        level=1,
        number="1",
        child_ids=["sec_1_1"],
        block_ids=["blk_title", "blk_p1"],
        page_start=0,
        page_end=1,
    )
    sec_sub = SectionNode(
        section_id="sec_1_1",
        title="Experimental Results",
        level=2,
        number="1.1",
        parent_id="sec_1",
        block_ids=["blk_cap1", "blk_tbl1"],
        page_start=1,
        page_end=1,
    )
    pages = [
        PageNode(
            page_index=0,
            width=595.0,
            height=842.0,
            rotation=0,
            block_ids=["blk_title", "blk_p1"],
        ),
        PageNode(
            page_index=1,
            width=595.0,
            height=842.0,
            rotation=90,
            block_ids=["blk_p1", "blk_cap1", "blk_tbl1"],
        ),
    ]

    blk_title = BlockNode(
        block_id="blk_title",
        block_type=BlockType.TITLE,
        section_id="sec_1",
        reading_order=0,
        heading_level=1,
        alignment=Alignment.CENTER,
        base_style=TextStyle(bold=True, font_name="LinLibertineTB", font_size=14.0),
        spans=[
            InlineSpan(
                span_id="s_title",
                kind=SpanKind.TEXT,
                text="Observing Robot Failures",
                style=TextStyle(bold=True, font_name="LinLibertineTB", font_size=14.0),
            )
        ],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=0,
                bbox=BBox(x0=72.0, y0=60.0, x1=520.0, y1=95.0),
            )
        ],
    )

    # Cross-column & cross-page split paragraph with 2 anchors
    blk_p1 = BlockNode(
        block_id="blk_p1",
        block_type=BlockType.PARAGRAPH,
        section_id="sec_1",
        reading_order=1,
        alignment=Alignment.JUSTIFY,
        spans=[
            InlineSpan(span_id="sp_0", kind=SpanKind.TEXT, text="We evaluate "),
            InlineSpan(
                span_id="sp_1",
                kind=SpanKind.TEXT,
                text="productive failure",
                style=TextStyle(italic=True),
            ),
            InlineSpan(span_id="sp_2", kind=SpanKind.TEXT, text=" "),
            InlineSpan(
                span_id="sp_3",
                kind=SpanKind.CITE_ANCHOR,
                text="[12]",
                target_page=1,
                target_dest="ref_12",
            ),
            InlineSpan(span_id="sp_4", kind=SpanKind.TEXT, text=" with "),
            InlineSpan(
                span_id="sp_5",
                kind=SpanKind.INLINE_MATH,
                text="",
                raw_source=r"$F_{4,314} = 5.21$",
                bbox=BBox(x0=200.0, y0=400.0, x1=260.0, y1=414.0),
            ),
            InlineSpan(span_id="sp_6", kind=SpanKind.TEXT, text="."),
        ],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                order=0,
                page_index=0,
                column_index=1,
                bbox=BBox(x0=310.0, y0=700.0, x1=540.0, y1=780.0),
            ),
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                order=1,
                page_index=1,
                column_index=0,
                rotation=90,
                bbox=BBox(x0=50.0, y0=80.0, x1=280.0, y1=140.0),
            ),
        ],
    )

    blk_cap1 = BlockNode(
        block_id="blk_cap1",
        block_type=BlockType.CAPTION,
        section_id="sec_1_1",
        reading_order=2,
        spans=[InlineSpan(span_id="s_cap", kind=SpanKind.TEXT, text="Table 1. Accuracy results.")],
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=1,
                bbox=BBox(x0=50.0, y0=200.0, x1=540.0, y1=220.0),
            )
        ],
    )

    cell_hdr = BlockNode(
        block_id="blk_tbl1_c00",
        block_type=BlockType.PARAGRAPH,
        section_id="sec_1_1",
        spans=[InlineSpan(span_id="c00_s", text="Model", style=TextStyle(bold=True))],
    )
    cell_val = BlockNode(
        block_id="blk_tbl1_c10",
        block_type=BlockType.PARAGRAPH,
        section_id="sec_1_1",
        spans=[InlineSpan(span_id="c10_s", text="94.2%")],
        translatable=False,
        non_translatable_reason="numeric_only",
    )

    blk_tbl1 = BlockNode(
        block_id="blk_tbl1",
        block_type=BlockType.TABLE,
        section_id="sec_1_1",
        reading_order=3,
        table=TableGrid(
            num_rows=2,
            num_cols=2,
            is_three_line=True,
            caption_block_id="blk_cap1",
            cells=[
                TableCell(row=0, col=0, col_span=2, is_header=True, blocks=[cell_hdr]),
                TableCell(row=1, col=0, blocks=[cell_val]),
                TableCell(row=1, col=1, blocks=[]),
            ],
        ),
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                page_index=1,
                bbox=BBox(x0=50.0, y0=225.0, x1=540.0, y1=320.0),
            )
        ],
    )

    return DocumentIR(
        doc_id="doc_robot_001",
        metadata=DocumentMetadata(
            title="Observing Robot Failures",
            authors=["A. Researcher", "B. Coauthor"],
            source_lang="en",
            target_lang="zh",
            domain="education_robotics",
            track=TrackType.PDF,
            source_sha256="A" * 64,
        ),
        sections=[sec_root, sec_sub],
        pages=pages,
        blocks=[blk_title, blk_p1, blk_cap1, blk_tbl1],
    )


def test_document_ir_roundtrip_and_helpers(tmp_path: Path) -> None:
    doc = _sample_document_ir()
    assert doc.schema_version == IR_SCHEMA_VERSION
    assert doc.metadata.source_sha256 == "a" * 64  # normalized lowercase

    # Section path works for both top-level and nested table-cell blocks
    assert [s.section_id for s in doc.section_path("blk_tbl1_c00")] == ["sec_1", "sec_1_1"]
    assert len(doc.iter_all_blocks()) == 6  # 4 top-level + 2 table cell blocks

    # JSON round-trip preserves exact equality
    raw = doc.to_json()
    reloaded = DocumentIR.from_json(raw)
    assert reloaded == doc

    # Atomic save + reload leaves no .part temp file behind
    out_file = tmp_path / "ir" / "sample.ir.json"
    saved = doc.save_json_atomic(out_file)
    assert saved == out_file
    assert out_file.is_file()
    assert list(out_file.parent.glob("*.part")) == []
    assert DocumentIR.load_json(out_file) == doc


def test_bbox_validation_and_geometry() -> None:
    a = BBox(x0=0.0, y0=0.0, x1=10.0, y1=20.0)
    assert a.width == 10.0
    assert a.height == 20.0
    assert a.area == 200.0
    assert a.iou(a) == pytest.approx(1.0)
    assert a.iou(BBox(x0=20.0, y0=20.0, x1=30.0, y1=30.0)) == 0.0
    assert a.iou(BBox(x0=5.0, y0=0.0, x1=15.0, y1=20.0)) == pytest.approx(1.0 / 3.0)
    assert a.normalized(100.0, 200.0) == BBox(x0=0.0, y0=0.0, x1=0.1, y1=0.1)

    # Zero-area box is valid structurally, has IoU 0
    zero = BBox(x0=5.0, y0=5.0, x1=5.0, y1=10.0)
    assert zero.area == 0.0
    assert zero.iou(a) == 0.0

    with pytest.raises(ValidationError):
        BBox(x0=10.0, y0=0.0, x1=5.0, y1=10.0)
    with pytest.raises(ValidationError):
        BBox(x0=0.0, y0=10.0, x1=5.0, y1=5.0)
    with pytest.raises(ValidationError):
        BBox(x0=math.nan, y0=0.0, x1=1.0, y1=1.0)
    with pytest.raises(ValidationError):
        BBox(x0=0.0, y0=0.0, x1=math.inf, y1=1.0)
    with pytest.raises(ValueError):
        a.normalized(0.0, 100.0)


def test_source_anchor_validation_across_all_tracks() -> None:
    # Valid anchors across Track A, B, C
    SourceAnchor(kind=AnchorKind.PDF_BBOX, page_index=0, bbox=BBox(x0=0, y0=0, x1=1, y1=1))
    SourceAnchor(kind=AnchorKind.LATEX_SPAN, file_path="main.tex", start_line=10, end_line=12)
    SourceAnchor(
        kind=AnchorKind.LATEX_SPAN, file_path="sec/intro.tex", char_start=100, char_end=250
    )
    SourceAnchor(kind=AnchorKind.DOM_PATH, xpath_or_selector="/w:document/w:body/w:p[3]")
    SourceAnchor(kind=AnchorKind.SUBTITLE_CUE, item_index=42)

    # Invalid PDF anchor
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.PDF_BBOX, page_index=0)
    with pytest.raises(ValidationError):
        SourceAnchor(
            kind=AnchorKind.PDF_BBOX,
            page_index=0,
            bbox=BBox(x0=0, y0=0, x1=1, y1=1),
            rotation=45,
        )

    # Invalid LaTeX anchors
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.LATEX_SPAN, start_line=1, end_line=2)
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.LATEX_SPAN, file_path="main.tex")
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.LATEX_SPAN, file_path="main.tex", start_line=10, end_line=5)
    with pytest.raises(ValidationError):
        SourceAnchor(
            kind=AnchorKind.LATEX_SPAN,
            file_path="main.tex",
            start_line=10,
            end_line=10,
            start_col=20,
            end_col=5,
        )
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.LATEX_SPAN, file_path="main.tex", char_start=50, char_end=10)
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.LATEX_SPAN, file_path="main.tex", start_line=10)
    with pytest.raises(ValidationError):
        SourceAnchor(
            kind=AnchorKind.LATEX_SPAN,
            file_path="main.tex",
            start_line=10,
            end_line=12,
            char_start=5,
        )
    with pytest.raises(ValidationError):
        SourceAnchor(
            kind=AnchorKind.LATEX_SPAN,
            file_path="main.tex",
            char_start=5,
            char_end=20,
            start_col=2,
        )

    # Invalid Track C anchors
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.DOM_PATH, xpath_or_selector="   ")
    with pytest.raises(ValidationError):
        SourceAnchor(kind=AnchorKind.SUBTITLE_CUE)


def test_text_style_and_inline_span_contracts() -> None:
    st = TextStyle(bold=True, color="#1a2b3c", font_size=10.5)
    assert st.color == "#1A2B3C"

    with pytest.raises(ValidationError):
        TextStyle(color="red")
    with pytest.raises(ValidationError):
        TextStyle(font_size=0.0)
    with pytest.raises(ValidationError):
        TextStyle(font_size=math.inf)
    with pytest.raises(ValidationError):
        TextStyle(font_size=math.nan)
    with pytest.raises(ValidationError):
        TextStyle(superscript=True, subscript=True)
    with pytest.raises(ValidationError):
        PageNode(page_index=0, width=math.inf, height=842.0)
    with pytest.raises(ValidationError):
        PageNode(page_index=0, width=595.0, height=math.nan)
    with pytest.raises(ValidationError):
        InlineSpan(span_id="   ", text="blank id")

    # Default translatable behavior per SpanKind
    assert InlineSpan(span_id="s1", kind=SpanKind.TEXT, text="hi").translatable is True
    assert (
        InlineSpan(span_id="s2", kind=SpanKind.LINK, text="click", href="https://example.com").translatable
        is True
    )
    assert (
        InlineSpan(span_id="s3", kind=SpanKind.INLINE_MATH, raw_source="$x$").translatable is False
    )
    assert InlineSpan(span_id="s4", kind=SpanKind.CITE_ANCHOR, text="[1]").translatable is False
    assert InlineSpan(span_id="s5", kind=SpanKind.FOOTNOTE_REF, text="1").translatable is False
    assert (
        InlineSpan(span_id="s6", kind=SpanKind.LATEX_COMMAND, raw_source=r"\ref{a}").translatable
        is False
    )

    # Atomic math/command cannot be marked translatable
    with pytest.raises(ValidationError):
        InlineSpan(span_id="s7", kind=SpanKind.INLINE_MATH, translatable=True)
    with pytest.raises(ValidationError):
        InlineSpan(span_id="s8", kind=SpanKind.LATEX_COMMAND, translatable=True)
    # Link must specify a target
    with pytest.raises(ValidationError):
        InlineSpan(span_id="s9", kind=SpanKind.LINK, text="broken")


def test_table_grid_bounds_and_overlap_checks() -> None:
    # Empty 0x0 grid is valid
    assert TableGrid(num_rows=0, num_cols=0).cells == []

    # Out of row bounds
    with pytest.raises(ValidationError):
        TableGrid(num_rows=2, num_cols=2, cells=[TableCell(row=1, col=0, row_span=2)])
    # Out of col bounds
    with pytest.raises(ValidationError):
        TableGrid(num_rows=2, num_cols=2, cells=[TableCell(row=0, col=1, col_span=2)])
    # Overlapping merged cells
    with pytest.raises(ValidationError):
        TableGrid(
            num_rows=2,
            num_cols=2,
            cells=[
                TableCell(row=0, col=0, col_span=2),
                TableCell(row=0, col=1, col_span=1),
            ],
        )


def test_block_node_consistency_and_translation_apply() -> None:
    # Table attached to paragraph rejected
    with pytest.raises(ValidationError):
        BlockNode(
            block_id="b1",
            block_type=BlockType.PARAGRAPH,
            table=TableGrid(num_rows=1, num_cols=1),
        )
    # heading_level attached to paragraph rejected
    with pytest.raises(ValidationError):
        BlockNode(block_id="b2", block_type=BlockType.PARAGRAPH, heading_level=2)
    # Duplicate span_id rejected
    with pytest.raises(ValidationError):
        BlockNode(
            block_id="b3",
            block_type=BlockType.PARAGRAPH,
            spans=[
                InlineSpan(span_id="dup", text="a"),
                InlineSpan(span_id="dup", text="b"),
            ],
        )

    # Applying tagged translation updates translated_spans cleanly
    doc = _sample_document_ir()
    para = doc.get_block("blk_p1")
    assert para is not None
    payload = para.to_tagged_text()
    assert (
        payload.tagged_text
        == 'We evaluate <i id="1">productive failure</i> <cite id="2">[12]</cite> with <m id="3"/>.'
    )
    assert para.translated_plain_text() is None

    rebuilt = para.apply_tagged_translation(
        '我们使用 <m id="3"/> 评估<i id="1">建设性失败</i><cite id="2">[12]</cite>。'
    )
    assert len(rebuilt) == 6
    assert para.translated_plain_text() == "我们使用  评估建设性失败[12]。"
    # Verify protected math raw_source and cite target_dest survived intact
    math_span = next(s for s in rebuilt if s.kind == SpanKind.INLINE_MATH)
    cite_span = next(s for s in rebuilt if s.kind == SpanKind.CITE_ANCHOR)
    assert math_span.raw_source == r"$F_{4,314} = 5.21$"
    assert cite_span.target_dest == "ref_12"


def test_document_ir_referential_integrity_guards() -> None:
    meta = DocumentMetadata(track=TrackType.LATEX)

    # Section cycle detection (2-node cycle)
    with pytest.raises(ValidationError, match="Cycle detected"):
        DocumentIR(
            doc_id="d1",
            metadata=meta,
            sections=[
                SectionNode(section_id="a", title="A", parent_id="b"),
                SectionNode(section_id="b", title="B", parent_id="a"),
            ],
        )

    # Missing section reference on block
    with pytest.raises(ValidationError, match="missing section_id"):
        DocumentIR(
            doc_id="d2",
            metadata=meta,
            blocks=[BlockNode(block_id="b1", block_type=BlockType.PARAGRAPH, section_id="ghost")],
        )

    # Duplicate block_id between top-level and nested table cell
    with pytest.raises(ValidationError, match="Duplicate block_id"):
        DocumentIR(
            doc_id="d3",
            metadata=meta,
            blocks=[
                BlockNode(block_id="b_dup", block_type=BlockType.PARAGRAPH),
                BlockNode(
                    block_id="b_tbl",
                    block_type=BlockType.TABLE,
                    table=TableGrid(
                        num_rows=1,
                        num_cols=1,
                        cells=[
                            TableCell(
                                row=0,
                                col=0,
                                blocks=[
                                    BlockNode(block_id="b_dup", block_type=BlockType.PARAGRAPH)
                                ],
                            )
                        ],
                    ),
                ),
            ],
        )

    # PDF_BBOX anchor referencing page not in DocumentIR.pages
    with pytest.raises(ValidationError, match="missing page_index"):
        DocumentIR(
            doc_id="d4",
            metadata=DocumentMetadata(track=TrackType.PDF),
            pages=[PageNode(page_index=0, width=595, height=842)],
            blocks=[
                BlockNode(
                    block_id="b1",
                    block_type=BlockType.PARAGRAPH,
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.PDF_BBOX,
                            page_index=3,
                            bbox=BBox(x0=0, y0=0, x1=10, y1=10),
                        )
                    ],
                )
            ],
        )

    # Table referencing missing caption_block_id
    with pytest.raises(ValidationError, match="missing caption_block_id"):
        DocumentIR(
            doc_id="d5",
            metadata=meta,
            blocks=[
                BlockNode(
                    block_id="b_tbl",
                    block_type=BlockType.TABLE,
                    table=TableGrid(num_rows=0, num_cols=0, caption_block_id="no_such_cap"),
                )
            ],
        )

    # Invalid sha256 rejected
    with pytest.raises(ValidationError):
        DocumentMetadata(track=TrackType.PDF, source_sha256="not-a-sha256")

    # Whitespace-only IDs and language codes rejected
    with pytest.raises(ValidationError):
        DocumentIR(doc_id="   ", metadata=meta)
    with pytest.raises(ValidationError):
        DocumentMetadata(track=TrackType.PDF, source_lang="  ")
    with pytest.raises(ValidationError):
        BlockNode(block_id="   ", block_type=BlockType.PARAGRAPH)
    with pytest.raises(ValidationError):
        SectionNode(section_id="   ", title="T")

    # Section child_ids cycle, self-loop, duplicate child, and parent/child mismatch
    with pytest.raises(ValidationError, match="Cycle detected"):
        DocumentIR(
            doc_id="d_child_cycle",
            metadata=meta,
            sections=[
                SectionNode(section_id="a", title="A", child_ids=["b"]),
                SectionNode(section_id="b", title="B", child_ids=["a"]),
            ],
        )
    with pytest.raises(ValidationError, match="Cycle detected"):
        DocumentIR(
            doc_id="d_self_child",
            metadata=meta,
            sections=[SectionNode(section_id="a", title="A", child_ids=["a"])],
        )
    with pytest.raises(ValidationError, match="Duplicate child_id"):
        DocumentIR(
            doc_id="d_dup_child",
            metadata=meta,
            sections=[
                SectionNode(section_id="a", title="A", child_ids=["b", "b"]),
                SectionNode(section_id="b", title="B", parent_id="a"),
            ],
        )
    with pytest.raises(ValidationError, match="parent_id is"):
        DocumentIR(
            doc_id="d_parent_mismatch",
            metadata=meta,
            sections=[
                SectionNode(section_id="a", title="A", child_ids=["c"]),
                SectionNode(section_id="b", title="B"),
                SectionNode(section_id="c", title="C", parent_id="b"),
            ],
        )
    # Section page_start/page_end referencing non-existent page
    with pytest.raises(ValidationError, match="missing page_end"):
        DocumentIR(
            doc_id="d_bad_sec_page",
            metadata=DocumentMetadata(track=TrackType.PDF),
            pages=[PageNode(page_index=0, width=595, height=842)],
            sections=[SectionNode(section_id="s1", title="Intro", page_start=0, page_end=5)],
        )
