"""Track C · DOCX parser & lossless writeback engine (`python-docx`).

Guards v1 regressions:
- #25: Deduplicates XML elements by live element object reference (`set[Any]` holding
  the underlying lxml `_p` / `_tbl` elements), NEVER by `id(element)`.
- #26a: Inspects `is_linked_to_previous` and `_has_definition` before touching any
  section header/footer so read-only traversal never creates empty XML parts.
- #26b: Bilingual mode appends translated paragraphs by deep-copying `w:pPr` and
  explicitly stripping `w:numPr` so ordered/bulleted list numbering never doubles.
- #26c: Preserves `w:drawing`, `w:pict`, `w:object`, `w:br[@w:type='page']`, and other
  non-text run children verbatim when replacing run text.
- #26d: Full recursive support for nested tables inside table cells (`TableGrid`).
"""

from __future__ import annotations

import copy
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.shared import RGBColor
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    SectionNode,
    SourceAnchor,
    TableCell,
    TableGrid,
    TextStyle,
)
from app.languages import detect_language, should_translate_text

from .common import FormatMode, atomic_write_bytes, sha256_file

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
_MONO_FONTS = ("courier", "consolas", "mono", "menlo", "monaco", "fira code", "jetbrains")

# Tags inside a `w:r` that must NEVER be deleted when updating translated run text (#26c)
_PRESERVED_RUN_CHILD_TAGS = frozenset(
    {
        qn("w:drawing"),
        qn("w:pict"),
        qn("w:object"),
        qn("w:br"),
        qn("w:lastRenderedPageBreak"),
        qn("w:footnoteReference"),
        qn("w:endnoteReference"),
        qn("w:fldChar"),
        qn("w:instrText"),
    }
)


@dataclass
class _DocxParagraphBinding:
    block_id: str
    selector: str
    p_elem: Any  # Live CT_P lxml element
    part: Any = None  # Owning python-docx Part (document / header / footer) for hyperlink rels
    in_table: bool = False
    in_header_footer: bool = False


@dataclass
class ParsedDocxDocument:
    """Canonical `DocumentIR` plus live `python-docx` handle & element bindings."""

    source_path: Path
    doc: DocumentIR
    docx_obj: Any
    bindings: dict[str, _DocxParagraphBinding] = field(default_factory=dict)


def _docx_alignment(p: DocxParagraph) -> Alignment:
    al = p.alignment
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


def _heading_level_from_style(style_name: str | None) -> tuple[BlockType, int | None]:
    if not style_name:
        return BlockType.PARAGRAPH, None
    low = style_name.strip().lower()
    if low == "title":
        return BlockType.TITLE, 1
    if low.startswith("heading"):
        digits = "".join(ch for ch in low if ch.isdigit())
        lvl = int(digits) if digits else 1
        return BlockType.HEADING, max(1, min(6, lvl))
    if "list" in low or "bullet" in low:
        return BlockType.LIST_ITEM, None
    if "caption" in low:
        return BlockType.CAPTION, None
    if "quote" in low:
        return BlockType.QUOTE, None
    if "code" in low:
        return BlockType.CODE, None
    return BlockType.PARAGRAPH, None


def _run_style(r_elem: Any) -> TextStyle:
    """Extract rich inline `TextStyle` from a `w:r` XML element."""
    rPr = r_elem.find(qn("w:rPr"))
    if rPr is None:
        return TextStyle()

    def _flag(tag: str) -> bool:
        el = rPr.find(qn(tag))
        if el is None:
            return False
        val = el.get(qn("w:val"))
        return val is None or val.lower() not in {"0", "false", "none"}

    bold = _flag("w:b")
    italic = _flag("w:i")
    underline = _flag("w:u")
    strike = _flag("w:strike") or _flag("w:dstrike")

    vert = rPr.find(qn("w:vertAlign"))
    vert_val = vert.get(qn("w:val")).lower() if vert is not None and vert.get(qn("w:val")) else ""
    sup = vert_val == "superscript"
    sub = vert_val == "subscript"

    color_hex: str | None = None
    col_el = rPr.find(qn("w:color"))
    if col_el is not None:
        cval = (col_el.get(qn("w:val")) or "").strip()
        if len(cval) == 6 and all(c in "0123456789abcdefABCDEF" for c in cval):
            color_hex = f"#{cval.upper()}"

    font_name: str | None = None
    mono = False
    rfonts = rPr.find(qn("w:rFonts"))
    if rfonts is not None:
        font_name = (
            rfonts.get(qn("w:ascii")) or rfonts.get(qn("w:hAnsi")) or rfonts.get(qn("w:eastAsia"))
        )
        if font_name and any(m in font_name.lower() for m in _MONO_FONTS):
            mono = True

    font_size: float | None = None
    sz_el = rPr.find(qn("w:sz"))
    if sz_el is not None:
        try:
            half_pts = float(sz_el.get(qn("w:val")) or "0")
            if half_pts > 0:
                font_size = round(half_pts / 2.0, 2)
        except ValueError:
            pass

    return TextStyle(
        bold=bold,
        italic=italic,
        monospace=mono,
        underline=underline,
        strikethrough=strike,
        superscript=sup,
        subscript=sub,
        color=color_hex,
        font_name=font_name,
        font_size=font_size,
    )


# ECMA-376 CT_RPr child element XSD sequence order (Word rejects/ignores out-of-order rPr!)
_RPR_SCHEMA_ORDER: dict[str, int] = {
    qn(f"w:{name}"): idx
    for idx, name in enumerate(
        (
            "rStyle",
            "rFonts",
            "b",
            "bCs",
            "i",
            "iCs",
            "caps",
            "smallCaps",
            "strike",
            "dstrike",
            "outline",
            "shadow",
            "emboss",
            "imprint",
            "noProof",
            "snapToGrid",
            "vanish",
            "webHidden",
            "color",
            "spacing",
            "w",
            "kern",
            "position",
            "sz",
            "szCs",
            "highlight",
            "u",
            "effect",
            "bdr",
            "shd",
            "fitText",
            "vertAlign",
            "rtl",
            "cs",
            "em",
            "lang",
            "eastAsianLayout",
            "specVanish",
            "oMath",
            "rPrChange",
        )
    )
}


def _is_preserved_run_child(sub: Any) -> bool:
    """Return True for non-text media/page-break children preserved outside text runs (#26c).

    Soft line breaks (`<w:br/>` without `w:type='page'` or `'column'`) are handled inline as
    `'\\n'` in span text rather than moved to the end of the paragraph!
    """
    if sub.tag == qn("w:br"):
        return (sub.get(qn("w:type")) or "").lower() in {"page", "column"}
    return sub.tag in _PRESERVED_RUN_CHILD_TAGS


def _sort_rPr_children(rPr: Any) -> None:
    """Sort `<w:rPr>` children strictly into ECMA-376 `CT_RPr` XSD sequence order."""
    children = list(rPr)
    if len(children) <= 1:
        return
    children.sort(key=lambda el: _RPR_SCHEMA_ORDER.get(el.tag, 999))
    for ch in children:
        rPr.append(ch)


def _run_visible_text(r_elem: Any) -> str:
    parts: list[str] = []
    for child in r_elem:
        if child.tag == qn("w:t") and child.text:
            parts.append(child.text)
        elif child.tag == qn("w:tab"):
            parts.append("\t")
        elif child.tag == qn("w:br") and (child.get(qn("w:type")) or "").lower() not in {
            "page",
            "column",
        }:
            parts.append("\n")
    return "".join(parts)


def _extract_spans_from_paragraph_elem(
    p_elem: Any,
    *,
    block_id: str,
    part: Any,
) -> tuple[list[InlineSpan], TextStyle]:
    """Extract rich `InlineSpan`s (including `w:hyperlink`) from a `w:p` element."""
    spans: list[InlineSpan] = []
    counter = 0

    def _next_sid() -> str:
        nonlocal counter
        sid = f"{block_id}_s{counter}"
        counter += 1
        return sid

    for child in p_elem:
        if child.tag == qn("w:r"):
            txt = _run_visible_text(child)
            if not txt:
                continue
            st = _run_style(child)
            if spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == st:
                spans[-1].text += txt
            else:
                spans.append(
                    InlineSpan(span_id=_next_sid(), kind=SpanKind.TEXT, text=txt, style=st)
                )
        elif child.tag == qn("w:hyperlink"):
            r_id = child.get(qn("r:id"))
            anchor_attr = child.get(qn("w:anchor"))
            href: str | None = None
            if r_id and part is not None and r_id in part.rels:
                href = str(part.rels[r_id].target_ref)
            link_texts: list[str] = []
            first_style = TextStyle()
            got_style = False
            for r_sub in child.findall(qn("w:r")):
                t = _run_visible_text(r_sub)
                if t:
                    link_texts.append(t)
                    if not got_style:
                        first_style = _run_style(r_sub)
                        got_style = True
            full_link = "".join(link_texts)
            if full_link and (href or anchor_attr):
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.LINK,
                        text=full_link,
                        style=first_style,
                        href=href,
                        target_dest=anchor_attr,
                    )
                )
            elif full_link:
                spans.append(
                    InlineSpan(
                        span_id=_next_sid(),
                        kind=SpanKind.TEXT,
                        text=full_link,
                        style=first_style,
                    )
                )

    # Determine base style (common non-bold/italic default or dominant style)
    if not spans:
        return [], TextStyle()
    total_len = sum(len(s.text.strip()) for s in spans)
    if total_len == 0:
        return [], TextStyle()
    bold_all = sum(len(s.text.strip()) for s in spans if s.style.bold) >= total_len * 0.9
    italic_all = sum(len(s.text.strip()) for s in spans if s.style.italic) >= total_len * 0.9
    base = TextStyle(
        bold=bold_all,
        italic=italic_all,
        font_size=spans[0].style.font_size,
        font_name=spans[0].style.font_name,
    )
    return spans, base


def _has_list_numbering(p_elem: Any) -> bool:
    pPr = p_elem.find(qn("w:pPr"))
    return pPr is not None and pPr.find(qn("w:numPr")) is not None


def _parse_paragraph(
    p: DocxParagraph,
    *,
    block_id: str,
    selector: str,
    part: Any,
    source_lang: str,
    target_lang: str,
    in_table: bool = False,
    in_header_footer: bool = False,
) -> tuple[BlockNode | None, _DocxParagraphBinding | None]:
    spans, base_style = _extract_spans_from_paragraph_elem(p._p, block_id=block_id, part=part)
    plain = "".join(s.text for s in spans).strip()
    if not plain:
        return None, None

    style_name = p.style.name if p.style is not None else None
    btype, h_lvl = _heading_level_from_style(style_name)
    if in_header_footer:
        btype = BlockType.HEADER_FOOTER
        h_lvl = None
    elif btype == BlockType.PARAGRAPH and _has_list_numbering(p._p):
        btype = BlockType.LIST_ITEM

    translatable = btype != BlockType.CODE and should_translate_text(
        plain, source_lang=source_lang, target_lang=target_lang
    )
    blk = BlockNode(
        block_id=block_id,
        block_type=btype,
        heading_level=h_lvl,
        alignment=_docx_alignment(p),
        base_style=base_style,
        spans=spans,
        translatable=translatable,
        non_translatable_reason=None if translatable else "non_translatable",
        anchors=[
            SourceAnchor(
                kind=AnchorKind.DOM_PATH,
                order=0,
                xpath_or_selector=selector,
            )
        ],
        metadata={
            "style_name": style_name,
            "in_table": in_table,
            "in_header_footer": in_header_footer,
        },
    )
    binding = _DocxParagraphBinding(
        block_id=block_id,
        selector=selector,
        p_elem=p._p,
        part=part,
        in_table=in_table,
        in_header_footer=in_header_footer,
    )
    return blk, binding


def parse_docx_to_ir(
    docx_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedDocxDocument:
    """Parse a DOCX file into Canonical `DocumentIR` guarding v1 lessons #25 and #26."""
    path = Path(docx_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    docx_obj = DocxDocument(str(path))
    blocks: list[BlockNode] = []
    bindings: dict[str, _DocxParagraphBinding] = {}
    # V1 lesson #25: deduplicate by LIVE lxml element object, NEVER `id(elem)`!
    seen_p_elems: set[Any] = set()
    seen_tbl_elems: set[Any] = set()
    seq = 0

    def _next_bid(prefix: str = "b") -> str:
        nonlocal seq
        bid = f"docx_{prefix}{seq}"
        seq += 1
        return bid

    def _parse_table_recursive(
        tbl: DocxTable,
        *,
        selector_prefix: str,
        part: Any,
        in_header_footer: bool = False,
    ) -> BlockNode | None:
        if tbl._tbl in seen_tbl_elems:
            return None
        seen_tbl_elems.add(tbl._tbl)

        n_rows = len(tbl.rows)
        n_cols = len(tbl.columns) if n_rows > 0 else 0
        if n_rows == 0 or n_cols == 0:
            return None

        # Track seen `_tc` XML cell objects (handles merged cells without duplicates, #25!)
        seen_tc: set[Any] = set()
        cells: list[TableCell] = []

        for r_i, row in enumerate(tbl.rows):
            row_cells = row.cells
            for c_i, cell in enumerate(row_cells):
                tc = cell._tc
                if tc in seen_tc:
                    continue
                seen_tc.add(tc)

                # Compute col_span & row_span from grid repetition
                c_span = 1
                while c_i + c_span < len(row_cells) and row_cells[c_i + c_span]._tc is tc:
                    c_span += 1
                r_span = 1
                while (
                    r_i + r_span < n_rows
                    and c_i < len(tbl.rows[r_i + r_span].cells)
                    and tbl.rows[r_i + r_span].cells[c_i]._tc is tc
                ):
                    r_span += 1

                cell_blocks: list[BlockNode] = []
                # Walk direct XML children of `<w:tc>` in order (paragraphs + nested tables)
                child_p_idx = 0
                child_t_idx = 0
                for child_el in tc:
                    if isinstance(child_el, CT_P):
                        if child_el in seen_p_elems:
                            continue
                        seen_p_elems.add(child_el)
                        p_obj = DocxParagraph(child_el, cell)
                        bid = _next_bid("tc_p")
                        sel = f"{selector_prefix}/r{r_i}/c{c_i}/p{child_p_idx}"
                        child_p_idx += 1
                        blk, bnd = _parse_paragraph(
                            p_obj,
                            block_id=bid,
                            selector=sel,
                            part=part,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            in_table=True,
                            in_header_footer=in_header_footer,
                        )
                        if blk is not None and bnd is not None:
                            cell_blocks.append(blk)
                            bindings[bid] = bnd
                    elif isinstance(child_el, CT_Tbl):
                        nested_tbl = DocxTable(child_el, cell)
                        nested_sel = f"{selector_prefix}/r{r_i}/c{c_i}/tbl{child_t_idx}"
                        child_t_idx += 1
                        nested_blk = _parse_table_recursive(
                            nested_tbl,
                            selector_prefix=nested_sel,
                            part=part,
                            in_header_footer=in_header_footer,
                        )
                        if nested_blk is not None:
                            cell_blocks.append(nested_blk)

                cells.append(
                    TableCell(
                        row=r_i,
                        col=c_i,
                        row_span=r_span,
                        col_span=c_span,
                        is_header=(r_i == 0),
                        blocks=cell_blocks,
                    )
                )

        tbl_bid = _next_bid("tbl")
        grid = TableGrid(num_rows=n_rows, num_cols=n_cols, cells=cells)
        return BlockNode(
            block_id=tbl_bid,
            block_type=BlockType.TABLE,
            table=grid,
            translatable=False,
            non_translatable_reason="table_container_cells_translated",
            anchors=[
                SourceAnchor(
                    kind=AnchorKind.DOM_PATH,
                    order=0,
                    xpath_or_selector=selector_prefix,
                )
            ],
        )

    # 1. Walk body elements in true order (paragraphs and tables interleaved)
    body = docx_obj.element.body
    body_p_i = 0
    body_t_i = 0
    for child in body:
        if isinstance(child, CT_P):
            if child in seen_p_elems:
                continue
            seen_p_elems.add(child)
            p = DocxParagraph(child, docx_obj)
            bid = _next_bid("p")
            blk, bnd = _parse_paragraph(
                p,
                block_id=bid,
                selector=f"body/p[{body_p_i}]",
                part=docx_obj.part,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            body_p_i += 1
            if blk is not None and bnd is not None:
                blocks.append(blk)
                bindings[bid] = bnd
        elif isinstance(child, CT_Tbl):
            tbl = DocxTable(child, docx_obj)
            tbl_blk = _parse_table_recursive(
                tbl,
                selector_prefix=f"body/tbl[{body_t_i}]",
                part=docx_obj.part,
            )
            body_t_i += 1
            if tbl_blk is not None:
                blocks.append(tbl_blk)

    # 2. Walk section headers & footers guarding #26a (`is_linked_to_previous` & `_has_definition`)
    for s_idx, sec in enumerate(docx_obj.sections):
        hf_slots = [
            ("header", sec.header),
            ("footer", sec.footer),
            ("first_page_header", sec.first_page_header),
            ("first_page_footer", sec.first_page_footer),
            ("even_page_header", sec.even_page_header),
            ("even_page_footer", sec.even_page_footer),
        ]
        for slot_name, hf in hf_slots:
            # NEVER access paragraphs/tables on linked or undefined header/footer (#26a)!
            if hf.is_linked_to_previous:
                continue
            if not getattr(hf, "_has_definition", False):
                continue
            hf_part = hf.part
            for p_i, p in enumerate(hf.paragraphs):
                if p._p in seen_p_elems:
                    continue
                seen_p_elems.add(p._p)
                bid = _next_bid("hf_p")
                blk, bnd = _parse_paragraph(
                    p,
                    block_id=bid,
                    selector=f"sec[{s_idx}]/{slot_name}/p[{p_i}]",
                    part=hf_part,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    in_header_footer=True,
                )
                if blk is not None and bnd is not None:
                    blocks.append(blk)
                    bindings[bid] = bnd
            for t_i, tbl in enumerate(hf.tables):
                tbl_blk = _parse_table_recursive(
                    tbl,
                    selector_prefix=f"sec[{s_idx}]/{slot_name}/tbl[{t_i}]",
                    part=hf_part,
                    in_header_footer=True,
                )
                if tbl_blk is not None:
                    blocks.append(tbl_blk)

    # Build SectionNode outline & reading order
    sections: list[SectionNode] = []
    sec_stack: list[SectionNode] = []
    sec_seq = 0
    doc_title: str | None = None
    for idx, blk in enumerate(blocks):
        blk.reading_order = idx
        if blk.block_type == BlockType.TITLE and doc_title is None:
            doc_title = blk.plain_text().strip()
        if blk.block_type == BlockType.HEADING:
            lvl = blk.heading_level or 1
            while sec_stack and sec_stack[-1].level >= lvl:
                sec_stack.pop()
            parent = sec_stack[-1] if sec_stack else None
            sid = f"sec_{sec_seq}"
            sec_seq += 1
            sec_node = SectionNode(
                section_id=sid,
                title=blk.plain_text().strip(),
                level=lvl,
                parent_id=parent.section_id if parent else None,
            )
            if parent is not None:
                parent.child_ids.append(sid)
            sections.append(sec_node)
            sec_stack.append(sec_node)
        if sec_stack:
            blk.section_id = sec_stack[-1].section_id
            sec_stack[-1].block_ids.append(blk.block_id)

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:20] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_file(path)
    doc_ir = DocumentIR(
        doc_id=f"docx_{sha[:16]}",
        metadata=DocumentMetadata(
            title=doc_title or path.stem,
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.DOCX,
            source_path=str(path),
            source_sha256=sha,
        ),
        sections=sections,
        blocks=blocks,
    )
    return ParsedDocxDocument(
        source_path=path,
        doc=doc_ir,
        docx_obj=docx_obj,
        bindings=bindings,
    )


def _apply_style_to_rPr(rPr: Any, style: TextStyle) -> None:
    """Apply `InlineSpan.style` flags onto a `w:rPr` XML element."""
    if style.bold:
        rPr.append(OxmlElement("w:b"))
    if style.italic:
        rPr.append(OxmlElement("w:i"))
    if style.underline:
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rPr.append(u)
    if style.strikethrough:
        rPr.append(OxmlElement("w:strike"))
    if style.superscript or style.subscript:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), "superscript" if style.superscript else "subscript")
        rPr.append(va)
    if style.color and style.color.startswith("#") and len(style.color) == 7:
        col = OxmlElement("w:color")
        col.set(qn("w:val"), style.color[1:].upper())
        rPr.append(col)
    if style.font_name or style.monospace:
        rf = OxmlElement("w:rFonts")
        fname = style.font_name or "Consolas"
        rf.set(qn("w:ascii"), fname)
        rf.set(qn("w:hAnsi"), fname)
        rPr.append(rf)
    if style.font_size is not None and style.font_size > 0:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(round(style.font_size * 2.0))))
        rPr.append(sz)


def _make_text_run_elem(text: str, style: TextStyle, template_rPr: Any = None) -> Any:
    r_el = OxmlElement("w:r")
    if template_rPr is not None:
        rPr = copy.deepcopy(template_rPr)
        # Strip overwritten inline style & font/color/size tags so ZERO duplicate OOXML children
        # ever appear inside `w:rPr`!
        strip_tags = ["w:b", "w:bCs", "w:i", "w:iCs", "w:u", "w:strike", "w:dstrike", "w:vertAlign"]
        if style.color and style.color.startswith("#") and len(style.color) == 7:
            strip_tags.append("w:color")
        if style.font_name or style.monospace:
            strip_tags.append("w:rFonts")
        if style.font_size is not None and style.font_size > 0:
            strip_tags.extend(["w:sz", "w:szCs"])
        for tag in strip_tags:
            for old in list(rPr.findall(qn(tag))):
                rPr.remove(old)
        _apply_style_to_rPr(rPr, style)
        _sort_rPr_children(rPr)
        r_el.append(rPr)
    else:
        rPr = OxmlElement("w:rPr")
        _apply_style_to_rPr(rPr, style)
        _sort_rPr_children(rPr)
        if len(rPr) > 0:
            r_el.append(rPr)

    # Emit inline soft line breaks (`\n` -> `<w:br/>`) cleanly without pushing breaks to end
    parts = text.split("\n")
    for idx, seg in enumerate(parts):
        if idx > 0:
            r_el.append(OxmlElement("w:br"))
        if seg or len(parts) == 1:
            t_el = OxmlElement("w:t")
            if seg.startswith(" ") or seg.endswith(" ") or "  " in seg:
                t_el.set(_XML_SPACE, "preserve")
            t_el.text = seg
            r_el.append(t_el)
    return r_el


def _make_span_elem(
    sp: InlineSpan,
    *,
    style: TextStyle,
    template_rPr: Any = None,
    part: Any = None,
) -> Any:
    """Build either a plain `w:r` or a real `w:hyperlink` (external `r:id` or `w:anchor`)."""
    run_el = _make_text_run_elem(sp.text, style, template_rPr=template_rPr)
    if sp.href and part is not None:
        r_id = part.relate_to(sp.href, RT.HYPERLINK, is_external=True)
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("r:id"), r_id)
        hl.append(run_el)
        return hl
    if sp.target_dest:
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("w:anchor"), sp.target_dest)
        hl.append(run_el)
        return hl
    return run_el


def _replace_paragraph_preserving_media(
    p_elem: Any,
    spans: list[InlineSpan],
    *,
    part: Any = None,
) -> None:
    """Replace text inside `p_elem`, preserving `w:drawing`, `w:br`, and hyperlinks (#26c)."""
    # Preserve leading media/page breaks BEFORE text separately from trailing media AFTER text!
    leading_preserved_runs: list[Any] = []
    trailing_preserved_runs: list[Any] = []
    seen_visible_text = False
    template_rPr: Any = None

    for child in list(p_elem):
        if child.tag == qn("w:pPr"):
            continue
        if child.tag == qn("w:r"):
            if template_rPr is None:
                cand_rPr = child.find(qn("w:rPr"))
                if cand_rPr is not None:
                    template_rPr = copy.deepcopy(cand_rPr)
            has_text = bool(_run_visible_text(child).strip())
            kept_children = [
                copy.deepcopy(sub) for sub in child if _is_preserved_run_child(sub)
            ]
            if kept_children:
                kept_r = OxmlElement("w:r")
                orig_rPr = child.find(qn("w:rPr"))
                if orig_rPr is not None:
                    kept_r.append(copy.deepcopy(orig_rPr))
                for kc in kept_children:
                    kept_r.append(kc)
                if not seen_visible_text and not has_text:
                    leading_preserved_runs.append(kept_r)
                else:
                    trailing_preserved_runs.append(kept_r)
            if has_text:
                seen_visible_text = True
            p_elem.remove(child)
        elif child.tag == qn("w:hyperlink"):
            for sub_r in child.findall(qn("w:r")):
                has_text = bool(_run_visible_text(sub_r).strip())
                kept_children = [
                    copy.deepcopy(sub) for sub in sub_r if _is_preserved_run_child(sub)
                ]
                if kept_children:
                    kept_r = OxmlElement("w:r")
                    for kc in kept_children:
                        kept_r.append(kc)
                    if not seen_visible_text and not has_text:
                        leading_preserved_runs.append(kept_r)
                    else:
                        trailing_preserved_runs.append(kept_r)
                if has_text:
                    seen_visible_text = True
            p_elem.remove(child)

    # Re-insert leading page breaks / drawings BEFORE text runs (#26c)
    for pr in leading_preserved_runs:
        p_elem.append(pr)

    # Insert translated styled runs & reconstructed w:hyperlink elements
    for sp in spans:
        if not sp.text:
            continue
        p_elem.append(
            _make_span_elem(sp, style=sp.style, template_rPr=template_rPr, part=part)
        )

    # Re-append trailing drawings / page breaks cleanly (#26c)
    for pr in trailing_preserved_runs:
        p_elem.append(pr)


def _create_bilingual_sibling_paragraph(
    orig_p_elem: Any,
    spans: list[InlineSpan],
    *,
    part: Any = None,
) -> Any:
    """Clone `w:pPr` WITHOUT `w:numPr` or list styles (preventing double numbering, #26b)."""
    new_p = OxmlElement("w:p")
    orig_pPr = orig_p_elem.find(qn("w:pPr"))
    if orig_pPr is not None:
        cloned_pPr = copy.deepcopy(orig_pPr)
        # V1 lesson #26b: strip direct `w:numPr` AND list-numbering `w:pStyle` so ordered/bulleted
        # lists never double-number on appended bilingual paragraphs!
        numPr = cloned_pPr.find(qn("w:numPr"))
        if numPr is not None:
            cloned_pPr.remove(numPr)
        pStyle = cloned_pPr.find(qn("w:pStyle"))
        if pStyle is not None:
            sval = (pStyle.get(qn("w:val")) or "").lower()
            if "list" in sval or "bullet" in sval or "number" in sval:
                cloned_pPr.remove(pStyle)
        new_p.append(cloned_pPr)

    # Grab first run's rPr as baseline template
    template_rPr: Any = None
    first_r = orig_p_elem.find(qn("w:r"))
    if first_r is not None:
        cand = first_r.find(qn("w:rPr"))
        if cand is not None:
            template_rPr = copy.deepcopy(cand)

    for sp in spans:
        if not sp.text:
            continue
        # Subtle visual distinction in bilingual mode if color wasn't explicitly set
        st = sp.style
        if st.color is None:
            st = st.model_copy(update={"color": f"#{RGBColor(0x1F, 0x3A, 0x60)}"})
        new_p.append(_make_span_elem(sp, style=st, template_rPr=template_rPr, part=part))
    return new_p


def write_docx_from_ir(
    parsed: ParsedDocxDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Write translated or bilingual DOCX atomically without mutating the source file."""
    # Re-open a fresh clone of the source DOCX so both translated & bilingual can be emitted cleanly
    fresh = parse_docx_to_ir(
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
            _replace_paragraph_preserving_media(
                bnd.p_elem, tr_block.translated_spans, part=bnd.part
            )
        elif mode == "bilingual":
            sib = _create_bilingual_sibling_paragraph(
                bnd.p_elem, tr_block.translated_spans, part=bnd.part
            )
            bnd.p_elem.addnext(sib)
        else:
            raise ValueError(f"Unsupported DOCX mode: {mode!r}")

    buf = io.BytesIO()
    fresh.docx_obj.save(buf)
    return atomic_write_bytes(output_path, buf.getvalue())
