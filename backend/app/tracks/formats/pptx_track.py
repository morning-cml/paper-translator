"""Track C · PPTX parser & lossless writeback engine (`python-pptx`).

Supports:
- Slides, titles, body text frames, grouped shapes (recursive), tables (`TableGrid`),
  and speaker notes, preserving rich run styles (`bold`, `italic`, `underline`, `color`,
  `font_name`, `font_size`, `hyperlink`).
- Pure `translated` and `bilingual` writeback modes persisted atomically (#33).
"""

from __future__ import annotations

import contextlib
import copy
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn
from pptx.util import Pt

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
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
from app.languages import detect_language, should_translate_text

from .common import FormatMode, atomic_write_bytes, sha256_file

_MONO_FONTS = ("courier", "consolas", "mono", "menlo", "monaco", "fira code")


@dataclass
class _PptxParagraphBinding:
    block_id: str
    selector: str
    paragraph: Any  # pptx.text.text._Paragraph
    text_frame: Any  # pptx.text.text.TextFrame
    in_table: bool = False
    in_notes: bool = False


@dataclass
class ParsedPptxDocument:
    """Canonical `DocumentIR` plus live `python-pptx` Presentation & paragraph bindings."""

    source_path: Path
    doc: DocumentIR
    prs: Any
    bindings: dict[str, _PptxParagraphBinding] = field(default_factory=dict)


def _pptx_alignment(al: Any) -> Alignment:
    if al is None:
        return Alignment.UNKNOWN
    name = str(al).upper()
    if "CENTER" in name:
        return Alignment.CENTER
    if "RIGHT" in name:
        return Alignment.RIGHT
    if "JUSTIFY" in name:
        return Alignment.JUSTIFY
    if "LEFT" in name:
        return Alignment.LEFT
    return Alignment.UNKNOWN


def _extract_run_style(run: Any) -> TextStyle:
    font = run.font
    bold = bool(font.bold)
    italic = bool(font.italic)
    underline = bool(font.underline)
    fname = font.name if font.name else None
    mono = bool(fname and any(m in fname.lower() for m in _MONO_FONTS))
    fsize: float | None = None
    if font.size is not None:
        try:
            pts = float(font.size.pt)
            if pts > 0:
                fsize = round(pts, 2)
        except Exception:
            pass
    color_hex: str | None = None
    try:
        if font.color is not None and font.color.rgb is not None:
            color_hex = f"#{str(font.color.rgb).upper()}"
    except Exception:
        pass
    return TextStyle(
        bold=bold,
        italic=italic,
        monospace=mono,
        underline=underline,
        color=color_hex,
        font_name=fname,
        font_size=fsize,
    )


def _extract_paragraph_spans(
    paragraph: Any,
    *,
    block_id: str,
) -> tuple[list[InlineSpan], TextStyle]:
    from pptx.text.text import _Run

    spans: list[InlineSpan] = []
    seq = 0

    def _next_sid() -> str:
        nonlocal seq
        sid = f"{block_id}_s{seq}"
        seq += 1
        return sid

    def _append_text(txt: str, st: TextStyle, href: str | None) -> None:
        if not txt:
            return
        if href:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.LINK,
                    text=txt,
                    style=st,
                    href=href,
                )
            )
        elif spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == st:
            spans[-1].text += txt
        else:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.TEXT,
                    text=txt,
                    style=st,
                )
            )

    last_style = TextStyle()
    # Walk `<a:p>` XML children in exact document order so `<a:br/>` soft line breaks
    # are preserved as `"\n"` rather than concatenating adjacent runs without a break!
    for child in paragraph._p:
        if child.tag == qn("a:r"):
            run = _Run(child, paragraph)
            txt = run.text or ""
            if not txt:
                continue
            st = _extract_run_style(run)
            last_style = st
            href: str | None = None
            try:
                if run.hyperlink is not None and run.hyperlink.address:
                    href = str(run.hyperlink.address)
            except Exception:
                pass
            _append_text(txt, st, href)
        elif child.tag == qn("a:br"):
            _append_text("\n", last_style.model_copy(deep=True), None)
        elif child.tag == qn("a:fld"):
            t_el = child.find(qn("a:t"))
            if t_el is not None and t_el.text:
                _append_text(t_el.text, last_style.model_copy(deep=True), None)

    if not spans:
        raw = paragraph.text or ""
        if raw.strip():
            spans.append(
                InlineSpan(span_id=_next_sid(), kind=SpanKind.TEXT, text=raw, style=TextStyle())
            )

    if not spans:
        return [], TextStyle()
    base = spans[0].style.model_copy(deep=True)
    return spans, base


def parse_pptx_to_ir(
    pptx_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedPptxDocument:
    """Parse PPTX slides, grouped shapes, tables, and speaker notes into `DocumentIR`."""
    path = Path(pptx_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PPTX file not found: {path}")

    prs = Presentation(str(path))
    slide_w = float(prs.slide_width.pt) if prs.slide_width else 720.0
    slide_h = float(prs.slide_height.pt) if prs.slide_height else 540.0

    blocks: list[BlockNode] = []
    pages: list[PageNode] = []
    sections: list[SectionNode] = []
    bindings: dict[str, _PptxParagraphBinding] = {}
    seq = 0

    def _next_bid(prefix: str) -> str:
        nonlocal seq
        bid = f"pptx_{prefix}{seq}"
        seq += 1
        return bid

    def _collect_text_frame(
        tf: Any,
        *,
        selector_prefix: str,
        slide_idx: int,
        is_title_shape: bool = False,
        in_table: bool = False,
        in_notes: bool = False,
    ) -> list[BlockNode]:
        out: list[BlockNode] = []
        for p_i, para in enumerate(tf.paragraphs):
            bid = _next_bid("p")
            spans, base_style = _extract_paragraph_spans(para, block_id=bid)
            plain = "".join(s.text for s in spans).strip()
            if not plain:
                continue

            if is_title_shape and p_i == 0:
                btype = BlockType.TITLE if slide_idx == 0 else BlockType.HEADING
                h_lvl = 1 if slide_idx == 0 else 2
            elif in_notes:
                btype = BlockType.FOOTNOTE
                h_lvl = None
            elif para.level and para.level > 0:
                btype = BlockType.LIST_ITEM
                h_lvl = None
            else:
                btype = BlockType.PARAGRAPH
                h_lvl = None

            translatable = should_translate_text(
                plain, source_lang=source_lang, target_lang=target_lang
            )
            sel = f"{selector_prefix}/p[{p_i}]"
            blk = BlockNode(
                block_id=bid,
                block_type=btype,
                heading_level=h_lvl,
                alignment=_pptx_alignment(para.alignment),
                base_style=base_style,
                spans=spans,
                translatable=translatable,
                non_translatable_reason=None if translatable else "non_translatable",
                anchors=[
                    SourceAnchor(
                        kind=AnchorKind.DOM_PATH,
                        order=0,
                        page_index=slide_idx,
                        xpath_or_selector=sel,
                    )
                ],
                metadata={
                    "slide_index": slide_idx,
                    "in_table": in_table,
                    "in_notes": in_notes,
                },
            )
            out.append(blk)
            bindings[bid] = _PptxParagraphBinding(
                block_id=bid,
                selector=sel,
                paragraph=para,
                text_frame=tf,
                in_table=in_table,
                in_notes=in_notes,
            )
        return out

    def _walk_shapes(
        shapes: Any,
        *,
        selector_prefix: str,
        slide_idx: int,
        title_shape: Any,
        page_block_ids: list[str],
    ) -> None:
        for sh_i, shape in enumerate(shapes):
            sh_sel = f"{selector_prefix}/shape[{sh_i}]"
            # Recursive traversal of grouped shapes!
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                _walk_shapes(
                    shape.shapes,
                    selector_prefix=sh_sel,
                    slide_idx=slide_idx,
                    title_shape=title_shape,
                    page_block_ids=page_block_ids,
                )
                continue

            if shape.has_table:
                tbl = shape.table
                n_rows = len(tbl.rows)
                n_cols = len(tbl.columns)
                if n_rows > 0 and n_cols > 0:
                    seen_tc: set[Any] = set()
                    cells: list[TableCell] = []
                    for r_i in range(n_rows):
                        for c_i in range(n_cols):
                            cell = tbl.cell(r_i, c_i)
                            if cell._tc in seen_tc:
                                continue
                            seen_tc.add(cell._tc)
                            if getattr(cell, "is_spanned", False):
                                continue
                            r_span = max(1, int(getattr(cell, "span_height", 1) or 1))
                            c_span = max(1, int(getattr(cell, "span_width", 1) or 1))
                            # Clamp to grid bounds for safety
                            r_span = min(r_span, n_rows - r_i)
                            c_span = min(c_span, n_cols - c_i)
                            c_blocks = _collect_text_frame(
                                cell.text_frame,
                                selector_prefix=f"{sh_sel}/tbl/r{r_i}/c{c_i}",
                                slide_idx=slide_idx,
                                in_table=True,
                            )
                            cells.append(
                                TableCell(
                                    row=r_i,
                                    col=c_i,
                                    row_span=r_span,
                                    col_span=c_span,
                                    is_header=(r_i == 0),
                                    blocks=c_blocks,
                                )
                            )
                    tbl_bid = _next_bid("tbl")
                    tbl_blk = BlockNode(
                        block_id=tbl_bid,
                        block_type=BlockType.TABLE,
                        table=TableGrid(num_rows=n_rows, num_cols=n_cols, cells=cells),
                        translatable=False,
                        non_translatable_reason="table_container_cells_translated",
                        anchors=[
                            SourceAnchor(
                                kind=AnchorKind.DOM_PATH,
                                order=0,
                                page_index=slide_idx,
                                xpath_or_selector=f"{sh_sel}/tbl",
                            )
                        ],
                    )
                    blocks.append(tbl_blk)
                    page_block_ids.append(tbl_bid)
                continue

            if shape.has_text_frame:
                is_title = title_shape is not None and shape._element is title_shape._element
                tf_blocks = _collect_text_frame(
                    shape.text_frame,
                    selector_prefix=sh_sel,
                    slide_idx=slide_idx,
                    is_title_shape=is_title,
                )
                for b in tf_blocks:
                    blocks.append(b)
                    page_block_ids.append(b.block_id)

    doc_title: str | None = None
    for s_idx, slide in enumerate(prs.slides):
        page_block_ids: list[str] = []
        title_shape = slide.shapes.title
        _walk_shapes(
            slide.shapes,
            selector_prefix=f"slide[{s_idx}]",
            slide_idx=s_idx,
            title_shape=title_shape,
            page_block_ids=page_block_ids,
        )

        # Speaker notes (if present)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes_blocks = _collect_text_frame(
                slide.notes_slide.notes_text_frame,
                selector_prefix=f"slide[{s_idx}]/notes",
                slide_idx=s_idx,
                in_notes=True,
            )
            for nb in notes_blocks:
                blocks.append(nb)
                page_block_ids.append(nb.block_id)

        pages.append(
            PageNode(
                page_index=s_idx,
                width=slide_w,
                height=slide_h,
                block_ids=page_block_ids,
            )
        )

        slide_title_txt = (
            title_shape.text.strip()
            if (title_shape is not None and title_shape.has_text_frame and title_shape.text.strip())
            else f"Slide {s_idx + 1}"
        )
        if s_idx == 0 and doc_title is None:
            doc_title = slide_title_txt
        sec_id = f"slide_sec_{s_idx}"
        sections.append(
            SectionNode(
                section_id=sec_id,
                title=slide_title_txt,
                level=1,
                block_ids=list(page_block_ids),
                page_start=s_idx,
                page_end=s_idx,
            )
        )
        for bid in page_block_ids:
            # Attach section_id to top-level slide blocks
            for b in blocks:
                if b.block_id == bid:
                    b.section_id = sec_id
                    if b.table is not None:
                        for cell in b.table.cells:
                            for cb in cell.blocks:
                                cb.section_id = sec_id
                    break

    for idx, blk in enumerate(blocks):
        blk.reading_order = idx

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:20] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_file(path)
    doc_ir = DocumentIR(
        doc_id=f"pptx_{sha[:16]}",
        metadata=DocumentMetadata(
            title=doc_title or path.stem,
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.PPTX,
            source_path=str(path),
            source_sha256=sha,
        ),
        sections=sections,
        pages=pages,
        blocks=blocks,
    )
    return ParsedPptxDocument(source_path=path, doc=doc_ir, prs=prs, bindings=bindings)


def _apply_style_to_pptx_run(
    run: Any,
    style: TextStyle,
    *,
    explicit_bold: bool = False,
    explicit_italic: bool = False,
    explicit_underline: bool = False,
) -> None:
    """Apply span typography while preserving slide-master tri-state inheritance.

    Only writes explicit `b="0"` / `i="0"` / `u="none"` when the paragraph actually has
    explicit bold/italic/underline overrides on some run (preventing bleed from run 0),
    leaving unset attributes as `None` so slide-master/layout title formatting stays intact!
    """
    if style.bold:
        run.font.bold = True
    elif explicit_bold:
        run.font.bold = False
    if style.italic:
        run.font.italic = True
    elif explicit_italic:
        run.font.italic = False
    if style.underline:
        run.font.underline = True
    elif explicit_underline:
        run.font.underline = False
    if style.font_name or style.monospace:
        run.font.name = style.font_name or "Consolas"
    if style.font_size is not None and style.font_size > 0:
        run.font.size = Pt(style.font_size)
    if style.color and style.color.startswith("#") and len(style.color) == 7:
        with contextlib.suppress(Exception):
            run.font.color.rgb = RGBColor.from_string(style.color[1:].upper())


def _insert_bu_none_in_schema_order(pPr: Any) -> None:
    """Insert `<a:buNone/>` in valid ECMA-376 `CT_TextParagraphProperties` sequence order.

    Must precede `<a:tabLst>`, `<a:defRPr>`, and `<a:extLst>`.
    """
    from pptx.oxml import parse_xml

    for btag in ("a:buChar", "a:buAutoNum", "a:buBlip", "a:buNone"):
        old_b = pPr.find(qn(btag))
        if old_b is not None:
            pPr.remove(old_b)
    bu_none = parse_xml(
        '<a:buNone xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'
    )
    after_tags = {qn("a:tabLst"), qn("a:defRPr"), qn("a:extLst")}
    for idx, child in enumerate(pPr):
        if child.tag in after_tags:
            pPr.insert(idx, bu_none)
            return
    pPr.append(bu_none)


def _sanitize_template_rPr(rpr: Any) -> Any:
    """Deep-copy `a:rPr` while stripping hyperlink actions & per-run b/i/u so run-0 never bleeds."""
    cloned = copy.deepcopy(rpr)
    for htag in ("a:hlinkClick", "a:hlinkMouseOver"):
        for old_h in list(cloned.findall(qn(htag))):
            cloned.remove(old_h)
    for attr in ("b", "i", "u"):
        cloned.attrib.pop(attr, None)
    return cloned


def _append_pptx_line_break(paragraph: Any) -> None:
    """Insert `<a:br/>` strictly before `<a:endParaRPr>` (valid ECMA-376 `<a:p>` order)."""
    from pptx.oxml import parse_xml

    p_el = paragraph._p
    br = parse_xml('<a:br xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>')
    end_rpr = p_el.find(qn("a:endParaRPr"))
    if end_rpr is not None:
        p_el.insert(p_el.index(end_rpr), br)
    else:
        p_el.append(br)


def _emit_spans_to_pptx_paragraph(
    paragraph: Any,
    spans: list[InlineSpan],
    template_rPr: Any,
) -> None:
    """Populate a PPTX paragraph with runs & inline `<a:br/>` soft line breaks."""
    exp_bold = any(sp.style.bold for sp in spans)
    exp_italic = any(sp.style.italic for sp in spans)
    exp_underline = any(sp.style.underline for sp in spans)

    for sp in spans:
        if not sp.text:
            continue
        parts = sp.text.split("\n")
        for idx, seg in enumerate(parts):
            if idx > 0:
                _append_pptx_line_break(paragraph)
            if not seg:
                continue
            run = paragraph.add_run()
            run.text = seg
            if template_rPr is not None:
                cur_rPr = run._r.find(qn("a:rPr"))
                if cur_rPr is not None:
                    run._r.remove(cur_rPr)
                run._r.insert(0, copy.deepcopy(template_rPr))
            _apply_style_to_pptx_run(
                run,
                sp.style,
                explicit_bold=exp_bold,
                explicit_italic=exp_italic,
                explicit_underline=exp_underline,
            )
            if sp.href:
                with contextlib.suppress(Exception):
                    run.hyperlink.address = sp.href


def _replace_pptx_paragraph_runs(paragraph: Any, spans: list[InlineSpan]) -> None:
    """Replace runs inside a PPTX paragraph while preserving `a:pPr` and template `a:rPr`."""
    p_el = paragraph._p
    template_rPr: Any = None
    for r_el in list(p_el.findall(qn("a:r"))):
        if template_rPr is None:
            rpr = r_el.find(qn("a:rPr"))
            if rpr is not None:
                template_rPr = _sanitize_template_rPr(rpr)
        p_el.remove(r_el)
    for tag_name in ("a:fld", "a:br"):
        for extra in list(p_el.findall(qn(tag_name))):
            p_el.remove(extra)

    _emit_spans_to_pptx_paragraph(paragraph, spans, template_rPr)


def _insert_bilingual_pptx_paragraph(orig_paragraph: Any, spans: list[InlineSpan]) -> None:
    """Insert a bilingual translated sibling `<a:p>` directly after `orig_paragraph`."""
    from pptx.oxml import parse_xml

    orig_p_el = orig_paragraph._p
    new_p_el = copy.deepcopy(orig_p_el)
    # Remove bullet/auto-number formatting in valid OOXML schema order so markers don't double,
    # creating `<a:pPr>` at index 0 if absent so inherited slide-layout bullets are suppressed too!
    pPr = new_p_el.find(qn("a:pPr"))
    if pPr is None:
        pPr = parse_xml(
            '<a:pPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'
        )
        new_p_el.insert(0, pPr)
    _insert_bu_none_in_schema_order(pPr)

    # Capture template rPr and clear old runs/breaks on clone
    template_rPr: Any = None
    for r_el in list(new_p_el.findall(qn("a:r"))):
        if template_rPr is None:
            rpr = r_el.find(qn("a:rPr"))
            if rpr is not None:
                template_rPr = _sanitize_template_rPr(rpr)
        new_p_el.remove(r_el)
    for tag_name in ("a:fld", "a:br"):
        for extra in list(new_p_el.findall(qn(tag_name))):
            new_p_el.remove(extra)

    orig_p_el.addnext(new_p_el)
    # Use python-pptx paragraph wrapper on the newly inserted `<a:p>`
    from pptx.text.text import _Paragraph

    new_para = _Paragraph(new_p_el, orig_paragraph._parent)
    _emit_spans_to_pptx_paragraph(new_para, spans, template_rPr)


def write_pptx_from_ir(
    parsed: ParsedPptxDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Write translated or bilingual PPTX atomically without mutating the source file."""
    fresh = parse_pptx_to_ir(
        parsed.source_path,
        source_lang=parsed.doc.metadata.source_lang,
        target_lang=parsed.doc.metadata.target_lang,
    )
    translated_by_id = {
        b.block_id: b
        for b in parsed.doc.iter_all_blocks()
        if b.translatable and b.translated_spans is not None
    }

    for bid, tr_block in translated_by_id.items():
        bnd = fresh.bindings.get(bid)
        if bnd is None or tr_block.translated_spans is None:
            continue
        if not any((s.text or "").strip() for s in tr_block.translated_spans):
            continue
        if mode == "translated":
            _replace_pptx_paragraph_runs(bnd.paragraph, tr_block.translated_spans)
        elif mode == "bilingual":
            _insert_bilingual_pptx_paragraph(bnd.paragraph, tr_block.translated_spans)
        else:
            raise ValueError(f"Unsupported PPTX mode: {mode!r}")

    buf = io.BytesIO()
    fresh.prs.save(buf)
    return atomic_write_bytes(output_path, buf.getvalue())
