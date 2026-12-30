"""Native rich-text PDF extraction into Canonical DocumentIR.

Guards v1 regressions:
- #8: Arbitrary multi-column reading order via `order_boxes_reading_flow`.
- #9: TeX / ACM bold & italic detection (`LinLibertineTB`, `cmbx`, `bx\\d`, `-medi`,
  `LinLibertineTI`, `MyriadPro-It`), same-size multi-level heading depth, and strict
  1-2 digit section numbering (never matching `'2020 was...'` or `'3.14159'`).
- #11: Accurate centered alignment detection explicitly rejecting blockquotes,
  hanging-indent lists, and left-aligned multi-line headings.
- #14: Header/footer isolation before body/reference flow and reference state machine.
- #15: Preserves 2-char Chinese headings (`摘要`, `引言`, `方法`, `结论`, etc.) and
  merges cross-column continuation paragraphs with unique span ID renumbering.
- #16: Integrates `TableGrid` (booktabs three-line & ruled tables) natively into IR.
- #28: Seamless fallback to tuned RapidOCR on scanned pages (with local bg color).
"""

from __future__ import annotations

import contextlib
import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BBox,
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    PageNode,
    SectionNode,
    SourceAnchor,
    TextStyle,
)
from app.languages import count_han, detect_language, should_translate_text

from .layout import (
    DocLayoutYOLODetector,
    LayoutRegion,
    ReferenceStateMachine,
    ScannedPageOCR,
    _find_vertical_gutters,
    clamp_visual_rect,
    detect_running_header_footer_fingerprints,
    is_header_or_footer_block,
    is_scanned_page,
    named_dest_to_visual_point,
    order_boxes_reading_flow,
    rotate_dir_vector,
    to_visual_rect,
)
from .tables import (
    CellWordToken,
    DetectedTable,
    detect_page_tables,
    open_pdfplumber_safe,
)

# V1 lesson #9: TeX / ACM bold, italic, and monospace font classifiers
_BOLD_FONT_CI_RE = re.compile(
    r"(?:bold|heavy|black|demibold|semibold|extrabold|ultrabold|cmbx|bx\d|[-,_](?:medi|bold))",
    re.IGNORECASE,
)
_BOLD_FONT_CS_RE = re.compile(r"TBI?$")

_ITALIC_FONT_CI_RE = re.compile(
    r"(?:italic|oblique|slanted|cmti|cmsl|[-,_](?:ital|obl|it$))",
    re.IGNORECASE,
)
_ITALIC_FONT_CS_RE = re.compile(r"(?:TI|TBI|It)$")

_MONO_FONT_RE = re.compile(
    r"(?:Mono|Courier|Consolas|Inconsolata|Typewriter|cmtt|lmtt|ectt|tt\d|Code|TT$)",
    re.IGNORECASE,
)

# Math fonts & symbols (never run on OCR text, #28)
_MATH_FONT_RE = re.compile(
    r"(?:CMMI|CMSY|CMEX|MSBM|MSAM|MTMI|MTSY|MTEX|txsys|txmi|pxmi|pxsy|"
    r"CambriaMath|STIX|Symbol|Mathematical|EuclidMath|LMMath|NewTXMI|Asana-Math)",
    re.IGNORECASE,
)
_MATH_UNICODE_RE = re.compile(
    r"[\u2200-\u22FF\u2A00-\u2AFF\u27C0-\u27EF\u0391-\u03C9\u2190-\u21FF\u00B1\u00D7\u00F7]"
)
# Exclude simple inline operators/symbols that static fonts render natively (`−` U+2212,
# `∗` U+2217, `∙` U+2219, `∞` U+221E, `∼` U+223C, `≈` U+2248, `≠` U+2260, `≤` U+2264,
# `≥` U+2265, `⋅` U+22C5) so they are NEVER misclassified as standalone formula XObjects.
_COMPLEX_MATH_UNICODE_RE = re.compile(
    r"[\u2200-\u2211\u2213-\u2216\u2218\u221A-\u221D\u221F-\u223B"
    r"\u223D-\u2247\u2249-\u225F\u2261-\u2263\u2266-\u22C4\u22C6-\u22FF"
    r"\u2A00-\u2AFF\u27C0-\u27EF]"
)
_SIMPLE_UNICODE_MATH_SYMS = frozenset(
    "=<>+-*/±×÷≤≥≠≈~∼^_()[]{}.,;:!?|%−∗·⋅∙–—′″°∞*"
)
_STAT_FORMULA_RE = re.compile(
    r"^(?:\(?[Ftrzpχ]\s*\(?[\d.,\s]+\)?\s*[=<>≤≥]\s*[\d.\-+]+(?:\s*,\s*[pP]\s*[=<>≤≥]\s*[\d.]+)?\)?)$"
)
# Line-level multi-span statistical & algebraic inline formula matcher (e.g. F4,314 = 4.841,
# P < 0.001, η2 = 0.058, 1 − β = 0.8, N = 110, t = −0.212, κ > 0.80, α = 0.932, χ2(2) = 12.4)
_INLINE_STAT_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9\u0370-\u03FF])"
    r"(?:\*{1,3}[ \t\u00a0]*)?"
    r"(?:\d+(?:\.\d+)?[ \t\u00a0]*[+\-−×·][ \t\u00a0]*)?"
    r"[A-Za-z\u0370-\u03FF](?:[\d,]+|\([A-Za-z0-9.,\s=]+\))?"
    r"[ \t\u00a0]*[=<>≤≥≠≈±∼][ \t\u00a0]*"
    r"[+\-−±]?\d+(?:\.\d+)?(?:[eE][+\-−]?\d+)?%?"
    r"(?![A-Za-z0-9])"
)
_LINK_BOUNDARY_TRIM_CHARS = frozenset(" \t\u00a0,;")
_LINK_PUNCT_ONLY_RE = re.compile(r"^[\s\u00a0,;:.\-–—()\[\]{}]+$")
_LITERAL_URL_OR_EMAIL_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|doi:\S+|mailto:\S+|"
    r"[\w.\u200b+-]+@[\w.\u200b-]+\.[A-Za-z]{2,})$",
    re.IGNORECASE,
)
_INLINE_URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://[^\s<>\"'()\[\]{}]+|www\.[^\s<>\"'()\[\]{}]+|"
    r"(?<![\w.-])[\w.\u200b+-]+@[\w.\u200b-]+\.[A-Za-z]{2,}(?![\w.-]))",
    re.IGNORECASE,
)
_FOOTNOTE_SYMBOL_RE = re.compile(r"^[*†‡§¶#]+$")

# V1 lesson #9 & #15: Heading detection patterns
_SECTION_NUM_RE = re.compile(r"^(?P<num>[1-9]\d?(?:\.[1-9]\d?){0,3})\.?\s+(?P<title>\S.*)$")
_ROMAN_SECTION_RE = re.compile(r"^(?P<num>[IVXLCDM]{1,4})\.\s+(?P<title>[A-Z].*)$")
_ZH_STANDARD_HEADINGS = frozenset(
    {
        "摘要",
        "引言",
        "绪论",
        "背景",
        "综述",
        "方法",
        "实验",
        "结果",
        "讨论",
        "结论",
        "总结",
        "致谢",
        "附录",
        "参考文献",
        "相关工作",
        "实验结果",
        "研究方法",
        "数据分析",
    }
)
_EN_STANDARD_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "related works",
        "method",
        "methods",
        "methodology",
        "approach",
        "experiments",
        "experimental setup",
        "results",
        "evaluation",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "future work",
        "acknowledgments",
        "acknowledgements",
        "references",
        "bibliography",
        "appendix",
        "appendices",
    }
)
_CAPTION_RE = re.compile(
    r"^(?:(?:Fig(?:ure|\.)?|Table|Tab\.?|Algorithm|Listing|Equation|Eq\.?|图|表|算法)\s*"
    r"(?:[A-Z]?\d+(?:\.\d+)*|[IVX]+)\s*[:.\-–—]?)\s*",
    re.IGNORECASE,
)
# Unambiguous visual bullets vs numbered/lettered list markers.
# Strictly avoids matching `(Fig. 7F`, `Sci. Robot.`, `ods.`, `apy.`, `it.`, or author
# initials like `M. Zhao` (which previously shredded body paragraphs!).
_BULLET_LIST_RE = re.compile(r"^[•●▪■◦‣⁃]\s+\S")
_AUTHOR_INITIAL_RE = re.compile(r"^[A-Z]\.\s+[A-Z][a-z]+")
_LIST_ITEM_RE = re.compile(
    r"^(?:[•●▪■◦‣⁃\-–—*]|\((?:\d{1,2}|[a-zA-Z]|i{1,3}|iv|v|vi{1,3}|ix|x)\)|"
    r"(?:\d{1,2}|[a-zA-Z]|i{1,3}|iv|v|vi{1,3}|ix|x)[.)]|\[\d{1,3}\])\s+\S"
)
_CITE_TEXT_RE = re.compile(
    r"^(?:\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]|\(\s*[A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s*\d{4}[a-z]?\s*\)|\d{1,3})$"
)
_TERMINAL_PUNCT = frozenset({".", "!", "?", ":", ";", "。", "！", "？", "：", "；"})


def detect_bold(font_name: str, flags: int) -> bool:
    """Detect bold via PDF flags and TeX/ACM font-name conventions (#9)."""
    if flags & 16:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_BOLD_FONT_CI_RE.search(cleaned) or _BOLD_FONT_CS_RE.search(cleaned))


def detect_italic(font_name: str, flags: int) -> bool:
    """Detect italic/oblique via PDF flags and font-name conventions (#9)."""
    if flags & 2:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_ITALIC_FONT_CI_RE.search(cleaned) or _ITALIC_FONT_CS_RE.search(cleaned))


def detect_monospace(font_name: str, flags: int) -> bool:
    """Detect monospace via PDF flags and font-name conventions."""
    if flags & 8:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_MONO_FONT_RE.search(cleaned))


def _is_math_font(font_name: str) -> bool:
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_MATH_FONT_RE.search(cleaned))


def _color_int_to_hex(color_val: Any) -> str:
    try:
        ci = int(color_val) & 0xFFFFFF
        return f"#{ci:06X}"
    except (TypeError, ValueError):
        return "#000000"


@dataclass
class _RawSpan:
    text: str
    bbox: BBox
    font_name: str
    font_size: float
    flags: int
    color: str
    bold: bool
    italic: bool
    monospace: bool
    superscript: bool = False
    subscript: bool = False
    is_math: bool = False
    origin_y: float = 0.0
    link: _ResolvedLink | None = None
    char_bboxes: list[BBox] | None = None


@dataclass
class _RawLine:
    bbox: BBox
    spans: list[_RawSpan]
    dir_vec: tuple[float, float] = (1.0, 0.0)
    bg_rgb: tuple[float, float, float] | None = None

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)

    @property
    def median_font_size(self) -> float:
        sizes = [s.font_size for s in self.spans if s.text.strip() and s.font_size > 0]
        return float(median(sizes)) if sizes else 10.0


@dataclass
class _RawBlock:
    lines: list[_RawLine]
    bbox: BBox
    page_index: int
    rotation: int
    column_index: int = 0
    is_ocr: bool = False
    bg_rgb: tuple[float, float, float] | None = None
    yolo_label: str | None = None

    @property
    def text(self) -> str:
        return _join_lines_text(self.lines)

    @property
    def median_font_size(self) -> float:
        sizes = [
            s.font_size for ln in self.lines for s in ln.spans if s.text.strip() and s.font_size > 0
        ]
        return float(median(sizes)) if sizes else 10.0


@dataclass
class _ResolvedLink:
    rect: BBox
    kind: int
    href: str | None = None
    target_page: int | None = None
    target_dest: str | None = None
    to_x: float | None = None
    to_y: float | None = None
    used_by_span: bool = False


def _join_lines_text(lines: list[_RawLine]) -> str:
    parts: list[str] = []
    for ln in lines:
        t = ln.text.strip()
        if not t:
            continue
        if parts:
            prev = parts[-1]
            # Dehyphenate English word breaks across lines (e.g. "inter-" + "action")
            if (
                prev.endswith(("-", "\u00ad"))
                and len(prev) >= 3
                and prev[-2].isalpha()
                and t[0].islower()
            ):
                parts[-1] = prev[:-1] + t
                continue
            # Don't insert extra space between adjacent CJK characters
            if _is_cjk_char(prev[-1]) and _is_cjk_char(t[0]):
                parts[-1] = prev + t
                continue
            parts.append(" " + t)
        else:
            parts.append(t)
    return "".join(parts)


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7A3
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_page_links(
    page: pymupdf.Page,
    resolved_names: dict[str, Any],
    total_pages: int,
    doc_fitz: pymupdf.Document | None = None,
) -> list[_ResolvedLink]:
    """Extract and resolve all PDF hyperlinks on `page` into visual coordinates (#6)."""
    links: list[_ResolvedLink] = []
    for lk in page.get_links():
        raw_from = lk.get("from")
        if raw_from is None:
            continue
        # PyMuPDF `page.get_links()` returns `from` ALREADY in visual `page.rect` coords!
        vrect = clamp_visual_rect(raw_from, page)
        if vrect.width <= 0.5 or vrect.height <= 0.5:
            continue
        kind = int(lk.get("kind") or 0)
        if kind == pymupdf.LINK_URI:
            uri = lk.get("uri")
            if uri:
                links.append(_ResolvedLink(rect=vrect, kind=kind, href=str(uri)))
        elif kind == pymupdf.LINK_GOTO:
            tp = lk.get("page")
            if isinstance(tp, int) and 0 <= tp < total_pages:
                to_pt = lk.get("to")
                links.append(
                    _ResolvedLink(
                        rect=vrect,
                        kind=pymupdf.LINK_GOTO,
                        target_page=tp,
                        to_x=float(to_pt.x) if to_pt is not None else None,
                        to_y=float(to_pt.y) if to_pt is not None else None,
                    )
                )
        elif kind == pymupdf.LINK_NAMED:
            dest_name = lk.get("nameddest") or lk.get("name")
            tp = lk.get("page")
            raw_to_val = lk.get("to")
            if (not isinstance(tp, int) or raw_to_val is None) and dest_name and (
                dest_name in resolved_names
            ):
                info = resolved_names[dest_name]
                if isinstance(info, dict):
                    if not isinstance(tp, int):
                        tp = info.get("page")
                    if raw_to_val is None:
                        raw_to_val = info.get("to")
            to_x: float | None = None
            to_y: float | None = None
            if isinstance(tp, int) and 0 <= tp < total_pages:
                # LINK_NAMED `to` is in raw PDF bottom-left unrotated coordinates; convert
                # via target page's transformation + rotation matrix into visual top-left coords!
                if raw_to_val is not None and doc_fitz is not None:
                    vis_to = named_dest_to_visual_point(raw_to_val, doc_fitz[tp])
                    if vis_to is not None:
                        to_x, to_y = vis_to
                links.append(
                    _ResolvedLink(
                        rect=vrect,
                        kind=pymupdf.LINK_GOTO,  # Promote valid named dest to portable GOTO!
                        target_page=tp,
                        target_dest=str(dest_name) if dest_name else None,
                        to_x=to_x,
                        to_y=to_y,
                    )
                )
            elif dest_name:
                links.append(
                    _ResolvedLink(
                        rect=vrect,
                        kind=pymupdf.LINK_NAMED,
                        target_dest=str(dest_name),
                    )
                )
    return links


def detect_block_alignment(
    lines: list[_RawLine],
    *,
    container_x0: float,
    container_x1: float,
) -> Alignment:
    """Accurate alignment classification immune to v1 lesson #11 false positives.

    Explicitly rejects:
    1. Blockquotes (e.g. `acmart` `\\begin{quote}`: symmetric margins, aligned left edges),
    2. Hanging-indent numbered lists (only left edge shifts across lines),
    3. Left-aligned multi-line headings (left edges aligned, only right edges vary).
    """
    valid = [ln for ln in lines if ln.text.strip() and ln.bbox.width > 1.0]
    if not valid:
        return Alignment.LEFT

    cont_w = max(container_x1 - container_x0, 1.0)
    cont_center = (container_x0 + container_x1) * 0.5
    n = len(valid)

    if n == 1:
        b = valid[0].bbox
        left_m = b.x0 - container_x0
        right_m = container_x1 - b.x1
        # Must sit clearly inset from both edges AND be symmetrically centered
        if left_m >= 12.0 and right_m >= 12.0:
            tol = max(8.0, cont_w * 0.06)
            if abs(left_m - right_m) <= tol:
                return Alignment.CENTER
        if left_m >= cont_w * 0.35 and right_m <= 12.0:
            return Alignment.RIGHT
        return Alignment.LEFT

    # Multi-line centered strictly restricted to <= 3 lines (#11)
    if n <= 3:
        xs0 = [ln.bbox.x0 for ln in valid]
        xs1 = [ln.bbox.x1 for ln in valid]
        widths = [ln.bbox.width for ln in valid]
        centers = [(ln.bbox.x0 + ln.bbox.x1) * 0.5 for ln in valid]
        left_spread = max(xs0) - min(xs0)
        right_spread = max(xs1) - min(xs1)
        width_spread = max(widths) - min(widths)

        # Every line's center must lie close to the container center
        center_tol = max(8.0, cont_w * 0.05)
        all_centered = all(abs(c - cont_center) <= center_tol for c in centers)
        min_margin_ok = (
            min(x - container_x0 for x in xs0) >= 8.0 and min(container_x1 - x for x in xs1) >= 8.0
        )

        # Reject blockquotes & left-aligned multiline headings:
        # If lines differ in width (> 10pt), true centered lines have symmetric left & right
        # spread (left_spread ~= right_spread), whereas left-aligned & blockquotes have
        # left_spread ~ 0 and hanging lists have left_spread >> 0 while right edges don't match!
        if all_centered and min_margin_ok:
            if width_spread > 10.0:
                if (
                    left_spread >= 3.0
                    and right_spread >= 3.0
                    and abs(left_spread - right_spread)
                    <= max(6.0, 0.35 * max(left_spread, right_spread))
                ):
                    return Alignment.CENTER
            else:
                # Nearly equal-width short centered lines (e.g. centered 2-line title):
                # Reject blockquotes (typically wide >= 70% of container width)
                if max(widths) < cont_w * 0.72:
                    return Alignment.CENTER

    # Check justified body paragraph (multiple full-width lines)
    if n >= 3:
        non_last = valid[:-1]
        left_spread = max(ln.bbox.x0 for ln in non_last) - min(ln.bbox.x0 for ln in non_last)
        right_spread = max(ln.bbox.x1 for ln in non_last) - min(ln.bbox.x1 for ln in non_last)
        if left_spread <= 3.0 and right_spread <= 3.5:
            return Alignment.JUSTIFY

    return Alignment.LEFT


def _union_bboxes(boxes: list[BBox], fallback: BBox) -> BBox:
    valid = [b for b in boxes if b.width > 0.0 or b.height > 0.0]
    if not valid:
        return fallback
    return BBox(
        x0=min(b.x0 for b in valid),
        y0=min(b.y0 for b in valid),
        x1=max(b.x1 for b in valid),
        y1=max(b.y1 for b in valid),
    )


def _match_char_to_link(ch_box: BBox, page_links: list[_ResolvedLink]) -> _ResolvedLink | None:
    cx = (ch_box.x0 + ch_box.x1) * 0.5
    cy = (ch_box.y0 + ch_box.y1) * 0.5
    best: _ResolvedLink | None = None
    best_area = 1e18
    for lk in page_links:
        lr = lk.rect
        if (
            lr.x0 - 0.3 <= cx <= lr.x1 + 0.3
            and lr.y0 - 1.2 <= cy <= lr.y1 + 1.2
            and lr.area < best_area
        ):
            best_area = lr.area
            best = lk
    return best


def _slice_span_by_links(
    *,
    txt: str,
    char_boxes: list[BBox],
    span_bbox: BBox,
    page_links: list[_ResolvedLink],
) -> list[tuple[str, BBox, list[BBox], _ResolvedLink | None]]:
    """Slice a single PDF span at exact character boundaries against `page_links`.

    Prevents wide prose spans from being swallowed into a single citation link, preserves
    multiple links sharing the same PDF span, and drops spurious punctuation-only links.
    """
    if not page_links or not txt or len(char_boxes) != len(txt):
        return [(txt, span_bbox, char_boxes, None)]

    # Fast reject when span bbox does not intersect any link on the page
    candidate_links = [
        lk
        for lk in page_links
        if min(span_bbox.x1, lk.rect.x1) > max(span_bbox.x0, lk.rect.x0) - 0.5
        and min(span_bbox.y1, lk.rect.y1) > max(span_bbox.y0, lk.rect.y0) - 1.2
    ]
    if not candidate_links:
        return [(txt, span_bbox, char_boxes, None)]

    char_links: list[_ResolvedLink | None] = [
        _match_char_to_link(cb, candidate_links) for cb in char_boxes
    ]
    if not any(lk is not None for lk in char_links):
        return [(txt, span_bbox, char_boxes, None)]

    # Group contiguous characters assigned to the exact same link object
    raw_groups: list[tuple[int, int, _ResolvedLink | None]] = []
    start = 0
    cur_lk = char_links[0]
    for idx in range(1, len(char_links)):
        if char_links[idx] is not cur_lk:
            raw_groups.append((start, idx, cur_lk))
            start = idx
            cur_lk = char_links[idx]
    raw_groups.append((start, len(char_links), cur_lk))

    # Trim stray boundary spaces/commas/semicolons and drop punctuation-only link noise
    refined: list[tuple[int, int, _ResolvedLink | None]] = []
    for g0, g1, glk in raw_groups:
        if glk is None:
            refined.append((g0, g1, None))
            continue
        sub = txt[g0:g1]
        if _LINK_PUNCT_ONLY_RE.match(sub):
            refined.append((g0, g1, None))
            continue
        lo, hi = g0, g1
        while lo < hi and txt[lo] in _LINK_BOUNDARY_TRIM_CHARS:
            lo += 1
        while hi > lo and txt[hi - 1] in _LINK_BOUNDARY_TRIM_CHARS:
            hi -= 1
        if lo > g0:
            refined.append((g0, lo, None))
        if hi > lo and not _LINK_PUNCT_ONLY_RE.match(txt[lo:hi]):
            refined.append((lo, hi, glk))
        elif hi > lo:
            refined.append((lo, hi, None))
        if hi < g1:
            refined.append((hi, g1, None))

    # Coalesce adjacent `None` segments back together
    merged: list[tuple[str, BBox, list[BBox], _ResolvedLink | None]] = []
    for s0, s1, slk in refined:
        if s1 <= s0:
            continue
        seg_txt = txt[s0:s1]
        seg_cbs = char_boxes[s0:s1]
        seg_box = _union_bboxes(seg_cbs, span_bbox)
        if merged and merged[-1][3] is slk and slk is None:
            prev_t, _prev_b, prev_cbs, _ = merged[-1]
            comb_cbs = prev_cbs + seg_cbs
            merged[-1] = (prev_t + seg_txt, _union_bboxes(comb_cbs, span_bbox), comb_cbs, None)
        else:
            merged.append((seg_txt, seg_box, seg_cbs, slk))
    return merged or [(txt, span_bbox, char_boxes, None)]


def _approx_char_bboxes(text: str, bbox: BBox) -> list[BBox]:
    n = max(len(text), 1)
    step = bbox.width / n
    return [
        BBox(
            x0=bbox.x0 + i * step,
            y0=bbox.y0,
            x1=bbox.x0 + (i + 1) * step,
            y1=bbox.y1,
        )
        for i in range(len(text))
    ]


def _annotate_line_inline_formulas(spans: list[_RawSpan]) -> list[_RawSpan]:
    """Detect multi-span statistical & algebraic inline formulas using exact char bboxes.

    Operates strictly on `link is None` segments so hyperlinks/citations stay untouched,
    never flags bare standalone `−` or `∗`, and preserves exact formula character bboxes
    for clean XObject viewport stamping (v1 lessons #1-#3).
    """
    if not spans:
        return spans

    # Build character-level stream with owning span reference and exact char bbox
    chars: list[str] = []
    char_boxes: list[BBox] = []
    char_owners: list[_RawSpan] = []

    for sp in spans:
        if not sp.text:
            continue
        cbs = (
            sp.char_bboxes
            if (sp.char_bboxes is not None and len(sp.char_bboxes) == len(sp.text))
            else _approx_char_bboxes(sp.text, sp.bbox)
        )
        for ch, cb in zip(sp.text, cbs, strict=True):
            chars.append(ch)
            char_boxes.append(cb)
            char_owners.append(sp)

    if not chars:
        return spans

    line_text = "".join(chars)
    n_chars = len(chars)
    is_formula_char = [sp.is_math and sp.link is None for sp in char_owners]

    # 1. Statistical/algebraic comparisons (e.g. F4,314 = 4.841, P < 0.001, η2 = 0.058, 1 − β = 0.8)
    for m in _INLINE_STAT_EXPR_RE.finditer(line_text):
        s0, s1 = m.start(), m.end()
        # Never overlap a clickable hyperlink/citation!
        if any(char_owners[k].link is not None for k in range(s0, s1)):
            continue
        # Require at least one typographic math signal (math font, italic var, sup/sub, Greek,
        # or Unicode math operator) so plain text is never misclassified.
        has_signal = False
        for k in range(s0, s1):
            ch = chars[k]
            ow = char_owners[k]
            if (
                _is_math_font(ow.font_name)
                or ow.superscript
                or ow.subscript
                or (ow.italic and ch.isalpha())
                or (0x0370 <= ord(ch) <= 0x03FF)
                or ch in "−≤≥≠≈±∼×÷"
            ):
                has_signal = True
                break
        if has_signal:
            for k in range(s0, s1):
                is_formula_char[k] = True

    # 2. Compound TeX math-font or complex-Unicode-math expressions (excluding bare `−` / `∗`)
    k = 0
    while k < n_chars:
        ow = char_owners[k]
        ch = chars[k]
        if ow.link is not None or is_formula_char[k]:
            k += 1
            continue
        is_complex_u = bool(_COMPLEX_MATH_UNICODE_RE.match(ch))
        is_mfont = _is_math_font(ow.font_name) and not ch.isspace()
        if is_complex_u or is_mfont:
            j = k + 1
            while j < n_chars and char_owners[j].link is None and not is_formula_char[j]:
                cj = chars[j]
                oj = char_owners[j]
                if (
                    _is_math_font(oj.font_name)
                    or bool(_COMPLEX_MATH_UNICODE_RE.match(cj))
                    or oj.superscript
                    or oj.subscript
                    or cj in "0123456789.,+-−=<>≤≥≠≈±×÷()[]{}/^_|′″"
                    or (0x0370 <= ord(cj) <= 0x03FF)
                ):
                    j += 1
                elif cj in (" ", "\u00a0") and j + 1 < n_chars:
                    cn = chars[j + 1]
                    on = char_owners[j + 1]
                    if (
                        on.link is None
                        and (
                            _is_math_font(on.font_name)
                            or bool(_COMPLEX_MATH_UNICODE_RE.match(cn))
                            or (0x0370 <= ord(cn) <= 0x03FF)
                        )
                    ):
                        j += 1
                    else:
                        break
                else:
                    break
            # Trim trailing whitespace/outer punctuation not part of formula
            while j > k and chars[j - 1] in " \t\u00a0,.;:)]}":
                j -= 1
            seg = line_text[k:j].strip()
            vis_chars = [c for c in seg if not c.isspace()]
            has_complex_in_seg = bool(_COMPLEX_MATH_UNICODE_RE.search(seg))
            only_simple_syms = all(c in _SIMPLE_UNICODE_MATH_SYMS for c in vis_chars)
            if not only_simple_syms and (
                len(vis_chars) >= 2
                or (has_complex_in_seg and 1 <= len(vis_chars) <= 24)
            ):
                for idx_m in range(k, j):
                    is_formula_char[idx_m] = True
            k = max(k + 1, j)
        else:
            k += 1

    if not any(is_formula_char):
        return spans

    # Reconstruct `_RawSpan` list slicing at exact formula/owner boundaries
    out_spans: list[_RawSpan] = []
    seg_start = 0
    while seg_start < n_chars:
        cur_math = is_formula_char[seg_start]
        cur_owner = char_owners[seg_start]
        seg_end = seg_start + 1
        while seg_end < n_chars:
            if is_formula_char[seg_end] != cur_math:
                break
            if not cur_math and char_owners[seg_end] is not cur_owner:
                break
            if cur_math and char_owners[seg_end].link is not None:
                break
            seg_end += 1

        seg_txt = line_text[seg_start:seg_end]
        seg_cbs = char_boxes[seg_start:seg_end]
        seg_box = _union_bboxes(seg_cbs, cur_owner.bbox)
        out_spans.append(
            _RawSpan(
                text=seg_txt,
                bbox=seg_box,
                font_name=cur_owner.font_name,
                font_size=cur_owner.font_size,
                flags=cur_owner.flags,
                color=cur_owner.color,
                bold=cur_owner.bold,
                italic=cur_owner.italic,
                monospace=cur_owner.monospace,
                superscript=cur_owner.superscript if not cur_math else False,
                subscript=cur_owner.subscript if not cur_math else False,
                is_math=cur_math,
                origin_y=seg_box.y1,
                link=None if cur_math else cur_owner.link,
                char_bboxes=seg_cbs,
            )
        )
        seg_start = seg_end

    return out_spans


def _extract_native_lines_and_tokens(
    page: pymupdf.Page,
    *,
    page_links: list[_ResolvedLink] | None = None,
) -> tuple[list[_RawLine], list[CellWordToken]]:
    """Extract visual-space lines (with exact char-sliced links & rich styles) and table tokens."""
    rot = int(page.rotation)
    raw_dict = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_DICT)
    links_on_page = page_links or []
    lines: list[_RawLine] = []
    tokens: list[CellWordToken] = []

    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            dx, dy = ln.get("dir", (1.0, 0.0))
            vdx, vdy = rotate_dir_vector(float(dx), float(dy), rot)
            # Keep visually horizontal left-to-right text lines (ignore rotated margin labels)
            if abs(vdx) < 0.75:
                continue

            raw_spans = ln.get("spans", [])
            if not raw_spans:
                continue

            # Extract text & exact visual character bboxes for each span from rawdict
            vis_spans_pre: list[tuple[dict[str, Any], str, BBox, list[BBox]]] = []
            for sp in raw_spans:
                raw_chars = sp.get("chars") or []
                if raw_chars:
                    txt = "".join(str(c.get("c") or "") for c in raw_chars)
                    cb_list = [to_visual_rect(c["bbox"], page) for c in raw_chars]
                else:
                    txt = str(sp.get("text") or "")
                    cb_list = []
                if not txt:
                    continue
                vb = to_visual_rect(sp["bbox"], page)
                if not cb_list:
                    cb_list = _approx_char_bboxes(txt, vb)
                if vb.width <= 0.0 and not txt.isspace():
                    continue
                vis_spans_pre.append((sp, txt, vb, cb_list))

            if not vis_spans_pre:
                continue

            non_empty_sizes = [
                float(sp.get("size") or 0.0)
                for sp, txt, _vb, _cbs in vis_spans_pre
                if txt.strip() and float(sp.get("size") or 0.0) > 0
            ]
            line_med_size = float(median(non_empty_sizes)) if non_empty_sizes else 10.0

            main_ys = [
                (vb.y0 + vb.y1) * 0.5
                for sp, txt, vb, _cbs in vis_spans_pre
                if txt.strip() and float(sp.get("size") or 0.0) >= line_med_size * 0.88
            ]
            line_mid_y = (
                float(median(main_ys))
                if main_ys
                else float(median([(vb.y0 + vb.y1) * 0.5 for _, _, vb, _ in vis_spans_pre]))
            )

            parsed_spans: list[_RawSpan] = []
            for sp, txt, vb, cb_list in vis_spans_pre:
                fname = str(sp.get("font") or "")
                fsize = round(float(sp.get("size") or line_med_size), 2)
                flags = int(sp.get("flags") or 0)
                color_hex = _color_int_to_hex(sp.get("color", 0))
                bold = detect_bold(fname, flags)
                italic = detect_italic(fname, flags)
                mono = detect_monospace(fname, flags)

                # Superscript / Subscript detection
                sp_mid_y = (vb.y0 + vb.y1) * 0.5
                smaller = fsize <= line_med_size * 0.82
                is_sup = bool(flags & 1) or (
                    smaller and (line_mid_y - sp_mid_y) >= line_med_size * 0.18
                )
                is_sub = (not is_sup) and (
                    smaller and (sp_mid_y - line_mid_y) >= line_med_size * 0.16
                )

                # Slice span cleanly at exact hyperlink boundaries using char bboxes
                sliced = _slice_span_by_links(
                    txt=txt,
                    char_boxes=cb_list,
                    span_bbox=vb,
                    page_links=links_on_page,
                )
                for seg_txt, seg_box, seg_cbs, seg_lk in sliced:
                    stripped_seg = seg_txt.strip()
                    math_font = _is_math_font(fname)
                    is_simple_unicode_sym = len(stripped_seg) <= 3 and all(
                        ch in "=<>+-*/±×÷≤≥≠≈~^_()[]{}.,;:!?|%−∗·–—′″°∞"
                        or (0x0370 <= ord(ch) <= 0x03FF)
                        for ch in stripped_seg
                    )
                    has_complex_math_sym = bool(_COMPLEX_MATH_UNICODE_RE.search(stripped_seg))
                    is_math = bool(
                        seg_lk is None
                        and stripped_seg
                        and not is_simple_unicode_sym
                        and (
                            (math_font and not stripped_seg.isalpha() and len(stripped_seg) >= 4)
                            or (has_complex_math_sym and len(stripped_seg) <= 24)
                            or _STAT_FORMULA_RE.match(stripped_seg)
                        )
                    )
                    parsed_spans.append(
                        _RawSpan(
                            text=seg_txt,
                            bbox=seg_box,
                            font_name=fname,
                            font_size=fsize,
                            flags=flags,
                            color=color_hex,
                            bold=bold,
                            italic=italic,
                            monospace=mono,
                            superscript=is_sup,
                            subscript=is_sub,
                            is_math=is_math,
                            origin_y=seg_box.y1,
                            link=seg_lk,
                            char_bboxes=seg_cbs,
                        )
                    )

                # Emit word-level tokens for table parser using exact char bboxes
                stripped = txt.strip()
                if stripped:
                    style = TextStyle(
                        bold=bold,
                        italic=italic,
                        monospace=mono,
                        superscript=is_sup,
                        subscript=is_sub,
                        color=color_hex,
                        font_name=fname or None,
                        font_size=fsize if fsize > 0 else None,
                    )
                    parts = list(re.finditer(r"\S+", txt))
                    if len(parts) <= 1:
                        tokens.append(
                            CellWordToken(text=stripped, bbox=vb, style=style, font_size=fsize)
                        )
                    else:
                        for m in parts:
                            w_cbs = cb_list[m.start() : m.end()]
                            w_box = _union_bboxes(w_cbs, vb)
                            if w_box.width > 0.0:
                                tokens.append(
                                    CellWordToken(
                                        text=m.group(0),
                                        bbox=w_box,
                                        style=style,
                                        font_size=fsize,
                                    )
                                )

            if parsed_spans:
                lx0 = min(s.bbox.x0 for s in parsed_spans)
                ly0 = min(s.bbox.y0 for s in parsed_spans)
                lx1 = max(s.bbox.x1 for s in parsed_spans)
                ly1 = max(s.bbox.y1 for s in parsed_spans)
                lines.append(
                    _RawLine(
                        bbox=BBox(x0=lx0, y0=ly0, x1=lx1, y1=ly1),
                        spans=parsed_spans,
                        dir_vec=(vdx, vdy),
                    )
                )
    return lines, tokens


def _group_lines_into_blocks(
    lines: list[_RawLine],
    *,
    page_index: int,
    page_width: float,
    rotation: int,
    yolo_regions: list[LayoutRegion],
    is_ocr: bool = False,
) -> list[_RawBlock]:
    """Group visual lines into paragraph/heading/caption blocks respecting columns & YOLO."""
    if not lines:
        return []

    # First, merge visually split same-row fragments transitively (e.g. `Jiangtao` + `Gong` + `∗`,
    # where a superscript `∗` has a smaller y0 and sorts before `Jiangtao`/`Gong`).
    def _visible_x_bounds(line: _RawLine) -> tuple[float, float]:
        """Return `(x0, x1)` of visible (non-whitespace) characters in `line`."""
        vis_x0: float | None = None
        vis_x1: float | None = None
        for sp in line.spans:
            if not sp.text or not sp.text.strip():
                continue
            cbs = sp.char_bboxes
            if cbs is not None and len(cbs) == len(sp.text):
                for ch, cb in zip(sp.text, cbs, strict=True):
                    if not ch.isspace():
                        vis_x0 = cb.x0 if vis_x0 is None else min(vis_x0, cb.x0)
                        vis_x1 = cb.x1 if vis_x1 is None else max(vis_x1, cb.x1)
            else:
                vis_x0 = sp.bbox.x0 if vis_x0 is None else min(vis_x0, sp.bbox.x0)
                vis_x1 = sp.bbox.x1 if vis_x1 is None else max(vis_x1, sp.bbox.x1)
        if vis_x0 is None or vis_x1 is None:
            return line.bbox.x0, line.bbox.x1
        return vis_x0, vis_x1

    # Detect page column gutters up-front so same-line merging can safely allow
    # TeX 1em run-in heading/caption gaps (e.g. `Figure 1.  Title`, `\paragraph{...}`)
    # without EVER bridging a real multi-column gutter (#8)!
    column_splits = _find_vertical_gutters([ln.bbox for ln in lines], page_width=page_width)

    def _crosses_gutter(left_x1: float, right_x0: float) -> bool:
        return any((left_x1 <= s + 2.0 and right_x0 >= s - 2.0) for s in column_splits)

    def _is_runin_prefix(line: _RawLine) -> bool:
        txt = line.text.strip()
        if not txt or len(txt) > 64:
            return False
        if _CAPTION_RE.match(txt):
            return True
        return bool(
            txt.endswith((".", ":", "—", "–"))
            and all(s.bold or s.italic for s in line.spans if s.text.strip())
        )

    def _try_merge_pair(a: _RawLine, b: _RawLine) -> bool:
        """If `b` sits on the same baseline next to `a` (left or right), merge into `a`."""
        y_ov = min(a.bbox.y1, b.bbox.y1) - max(a.bbox.y0, b.bbox.y0)
        min_h = max(min(a.bbox.height, b.bbox.height), 1.0)
        if y_ov / min_h < 0.45:
            return False
        fs = max(a.median_font_size, b.median_font_size)
        base_max_gap = min(fs * 0.65, 6.5)
        ax0, ax1 = _visible_x_bounds(a)
        bx0, bx1 = _visible_x_bounds(b)
        gap_right = bx0 - ax1
        gap_left = ax0 - bx1
        right_limit = (
            min(fs * 1.45, 14.5)
            if (_is_runin_prefix(a) and not _crosses_gutter(ax1, bx0))
            else base_max_gap
        )
        left_limit = (
            min(fs * 1.45, 14.5)
            if (_is_runin_prefix(b) and not _crosses_gutter(bx1, ax0))
            else base_max_gap
        )
        if -2.0 <= gap_right <= right_limit and not _crosses_gutter(ax1, bx0):
            if (
                gap_right >= fs * 0.16
                and not a.text.endswith(" ")
                and not b.text.startswith(" ")
            ):
                ref_sp = a.spans[-1]
                a.spans.append(
                    _RawSpan(
                        text=" ",
                        bbox=BBox(
                            x0=a.bbox.x1,
                            y0=a.bbox.y0,
                            x1=max(a.bbox.x1, b.bbox.x0),
                            y1=a.bbox.y1,
                        ),
                        font_name=ref_sp.font_name,
                        font_size=ref_sp.font_size,
                        flags=ref_sp.flags,
                        color=ref_sp.color,
                        bold=ref_sp.bold,
                        italic=ref_sp.italic,
                        monospace=ref_sp.monospace,
                    )
                )
            a.spans.extend(b.spans)
            a.bbox = BBox(
                x0=min(a.bbox.x0, b.bbox.x0),
                y0=min(a.bbox.y0, b.bbox.y0),
                x1=max(a.bbox.x1, b.bbox.x1),
                y1=max(a.bbox.y1, b.bbox.y1),
            )
            return True
        if -2.0 <= gap_left <= left_limit and not _crosses_gutter(bx1, ax0):
            prefix_spans = list(b.spans)
            if (
                gap_left >= fs * 0.16
                and not b.text.endswith(" ")
                and not a.text.startswith(" ")
            ):
                ref_sp = b.spans[-1]
                prefix_spans.append(
                    _RawSpan(
                        text=" ",
                        bbox=BBox(
                            x0=b.bbox.x1,
                            y0=b.bbox.y0,
                            x1=max(b.bbox.x1, a.bbox.x0),
                            y1=b.bbox.y1,
                        ),
                        font_name=ref_sp.font_name,
                        font_size=ref_sp.font_size,
                        flags=ref_sp.flags,
                        color=ref_sp.color,
                        bold=ref_sp.bold,
                        italic=ref_sp.italic,
                        monospace=ref_sp.monospace,
                    )
                )
            a.spans = prefix_spans + a.spans
            a.bbox = BBox(
                x0=min(a.bbox.x0, b.bbox.x0),
                y0=min(a.bbox.y0, b.bbox.y0),
                x1=max(a.bbox.x1, b.bbox.x1),
                y1=max(a.bbox.y1, b.bbox.y1),
            )
            return True
        return False

    sorted_lines = sorted(lines, key=lambda ln: (round(ln.bbox.y0, 1), round(ln.bbox.x0, 1)))
    merged_lines: list[_RawLine] = []
    for ln in sorted_lines:
        if not ln.text.strip():
            continue
        merged_idx: int | None = None
        lo = max(0, len(merged_lines) - 8)
        for idx_p in range(len(merged_lines) - 1, lo - 1, -1):
            if _try_merge_pair(merged_lines[idx_p], ln):
                merged_idx = idx_p
                break
        if merged_idx is None:
            merged_lines.append(ln)
            merged_idx = len(merged_lines) - 1
        # Transitive coalesce: once `Jiangtao` + `Gong` widen, absorb adjacent `∗` too!
        changed = True
        while changed:
            changed = False
            lo_t = max(0, merged_idx - 8)
            hi_t = min(len(merged_lines), merged_idx + 9)
            for other_i in range(hi_t - 1, lo_t - 1, -1):
                if other_i == merged_idx:
                    continue
                if _try_merge_pair(merged_lines[merged_idx], merged_lines[other_i]):
                    merged_lines.pop(other_i)
                    if other_i < merged_idx:
                        merged_idx -= 1
                    changed = True
                    break

    # Detect multi-span statistical & algebraic inline formulas on native lines (#1-#3, #28)
    if not is_ocr:
        for mln in merged_lines:
            mln.spans = _annotate_line_inline_formulas(mln.spans)

    # Order lines in true multi-column reading order BEFORE paragraph grouping (#8)!
    ordered_pairs = order_boxes_reading_flow(
        [(i, ln.bbox) for i, ln in enumerate(merged_lines)],
        page_width=page_width,
    )

    # Assign each line to its best-matching YOLO semantic region (if any)
    def _yolo_region_idx(box: BBox) -> tuple[int | None, str | None]:
        cx = (box.x0 + box.x1) * 0.5
        cy = (box.y0 + box.y1) * 0.5
        best_i: int | None = None
        best_lbl: str | None = None
        best_area = 1e18
        for idx, reg in enumerate(yolo_regions):
            if (
                reg.bbox.x0 - 2.0 <= cx <= reg.bbox.x1 + 2.0
                and reg.bbox.y0 - 2.0 <= cy <= reg.bbox.y1 + 2.0
                and reg.bbox.area < best_area
            ):
                best_area = reg.bbox.area
                best_i = idx
                best_lbl = reg.label
        return best_i, best_lbl

    # Group consecutive lines in the same column into paragraph blocks
    blocks: list[_RawBlock] = []
    cur_lines: list[_RawLine] = []
    cur_col: int = 0
    cur_yolo_i: int | None = None
    cur_yolo_lbl: str | None = None

    def _flush_block() -> None:
        if not cur_lines:
            return
        bx0 = min(ln.bbox.x0 for ln in cur_lines)
        by0 = min(ln.bbox.y0 for ln in cur_lines)
        bx1 = max(ln.bbox.x1 for ln in cur_lines)
        by1 = max(ln.bbox.y1 for ln in cur_lines)
        bg = cur_lines[0].bg_rgb if is_ocr else None
        blocks.append(
            _RawBlock(
                lines=list(cur_lines),
                bbox=BBox(x0=bx0, y0=by0, x1=bx1, y1=by1),
                page_index=page_index,
                rotation=rotation,
                column_index=cur_col,
                is_ocr=is_ocr,
                bg_rgb=bg,
                yolo_label=cur_yolo_lbl,
            )
        )

    for line_idx, col_idx in ordered_pairs:
        ln = merged_lines[line_idx]
        y_i, y_lbl = _yolo_region_idx(ln.bbox)

        if not cur_lines:
            cur_lines = [ln]
            cur_col = col_idx
            cur_yolo_i = y_i
            cur_yolo_lbl = y_lbl
            continue

        prev = cur_lines[-1]
        v_gap = ln.bbox.y0 - prev.bbox.y1
        fs_prev = prev.median_font_size
        fs_cur = ln.median_font_size
        fs_max = max(fs_prev, fs_cur, 6.0)
        size_diff = abs(fs_cur - fs_prev) / fs_max

        # Horizontal overlap between consecutive lines
        h_ov = min(prev.bbox.x1, ln.bbox.x1) - max(prev.bbox.x0, ln.bbox.x0)
        min_w = max(min(prev.bbox.width, ln.bbox.width), 1.0)
        h_overlap_ok = h_ov > -8.0 and (
            h_ov / min_w >= 0.15 or abs(ln.bbox.x0 - prev.bbox.x0) <= 24.0
        )

        # Paragraph break heuristics:
        same_col = col_idx == cur_col
        # Allow a line with no YOLO box (`None`) to continue a `plain_text` paragraph cleanly
        # while still separating distinct semantic regions (e.g. `title` vs `plain_text`).
        same_yolo = (
            y_i == cur_yolo_i
            or (y_i is None and cur_yolo_lbl in {None, "plain_text"})
            or (cur_yolo_i is None and y_lbl in {None, "plain_text"})
        )
        if not same_col or not same_yolo:
            _flush_block()
            cur_lines = [ln]
            cur_col = col_idx
            cur_yolo_i = y_i
            cur_yolo_lbl = y_lbl
            continue

        # Detect new paragraph via vertical gap, font size, indent, or list/caption/ref start
        line_text = ln.text.strip()
        prev_text = prev.text.strip()
        is_explicit_list_start = False
        if _BULLET_LIST_RE.match(line_text):
            is_explicit_list_start = True
        elif _LIST_ITEM_RE.match(line_text) and not _AUTHOR_INITIAL_RE.match(line_text):
            # Only start a new numbered/lettered list item when preceded by sentence/colon
            # end, a noticeable vertical gap, or an indentation shift — NEVER mid-clause
            # after a comma/hyphen/non-terminal word (prevents inline `1) A,\n2) B` splits!).
            prev_ended = bool(prev_text) and (
                prev_text[-1] in _TERMINAL_PUNCT
                or prev_text.endswith((".”", '."', ".)", "?”", '?"', "!”", '!"'))
            )
            block_x0_cur = min(item.bbox.x0 for item in cur_lines)
            indent_shift = abs(ln.bbox.x0 - block_x0_cur) >= max(4.0, fs_cur * 0.45)
            if prev_ended or indent_shift or v_gap >= fs_max * 0.40:
                is_explicit_list_start = True

        new_para = False
        if (
            v_gap < -fs_max * 0.5
            or v_gap > fs_max * 0.85
            or size_diff > 0.16
            or not h_overlap_ok
            or is_explicit_list_start
            or _CAPTION_RE.match(line_text)
            or _SECTION_NUM_RE.match(line_text)
            and len(line_text) < 95
        ):
            new_para = True
        else:
            # First-line paragraph indent detection (when previous line ended a paragraph)
            block_x0 = min(item.bbox.x0 for item in cur_lines)
            indent = ln.bbox.x0 - block_x0
            if (
                indent >= max(8.0, fs_cur * 0.9)
                and len(cur_lines) >= 2
                and abs(prev.bbox.x0 - block_x0) < 4.0
                and (
                    not prev_text
                    or prev_text[-1] in _TERMINAL_PUNCT
                    or prev.bbox.x1 < max(item.bbox.x1 for item in cur_lines) - fs_cur * 1.5
                )
            ):
                new_para = True
            # Short previous line ending with terminal punctuation (paragraph break)
            block_x1 = max(item.bbox.x1 for item in cur_lines)
            if (
                len(cur_lines) >= 2
                and prev_text
                and prev_text[-1] in _TERMINAL_PUNCT
                and (block_x1 - prev.bbox.x1) >= fs_prev * 3.0
                and v_gap >= fs_max * 0.15
            ):
                new_para = True
            # Bold heading transition to regular body text (never split a Figure/Table caption
            # whose bold headline lead-in is followed by regular continuation sentences!)
            prev_all_bold = all(s.bold for s in prev.spans if s.text.strip())
            cur_all_bold = all(s.bold for s in ln.spans if s.text.strip())
            if (
                prev_all_bold != cur_all_bold
                and len(cur_lines) <= 2
                and len(prev_text) < 100
                and not _CAPTION_RE.match(cur_lines[0].text.strip())
            ):
                new_para = True

        if new_para:
            _flush_block()
            cur_lines = [ln]
            cur_col = col_idx
            cur_yolo_i = y_i
            cur_yolo_lbl = y_lbl
        else:
            cur_lines.append(ln)

    _flush_block()

    # Defensive safeguard: coalesce any two blocks on the same page whose bboxes still
    # strongly overlap (e.g. split first-line caption/run-in fragment trapped inside its
    # continuation block's bbox) so Track B never double-renders text on top of itself!
    if len(blocks) >= 2:
        coalesced: list[_RawBlock] = []
        for blk in blocks:
            merged_into_existing = False
            for target in coalesced:
                if target.column_index != blk.column_index and not (
                    target.bbox.width > page_width * 0.55 or blk.bbox.width > page_width * 0.55
                ):
                    continue
                ix = min(target.bbox.x1, blk.bbox.x1) - max(target.bbox.x0, blk.bbox.x0)
                iy = min(target.bbox.y1, blk.bbox.y1) - max(target.bbox.y0, blk.bbox.y0)
                if ix <= 2.0 or iy <= 2.0:
                    continue
                inter = ix * iy
                min_a = max(min(target.bbox.area, blk.bbox.area), 1.0)
                if inter / min_a >= 0.45:
                    comb_lines = list(target.lines) + list(blk.lines)
                    comb_lines.sort(key=lambda ln: (round(ln.bbox.y0, 1), round(ln.bbox.x0, 1)))
                    # Merge same-baseline fragments inside the coalesced block
                    dedup_lines: list[_RawLine] = []
                    for cl in comb_lines:
                        if dedup_lines:
                            prev_l = dedup_lines[-1]
                            y_ov = min(prev_l.bbox.y1, cl.bbox.y1) - max(
                                prev_l.bbox.y0, cl.bbox.y0
                            )
                            mh = max(min(prev_l.bbox.height, cl.bbox.height), 1.0)
                            if y_ov / mh >= 0.45 and cl.bbox.x0 >= prev_l.bbox.x0 - 2.0:
                                if (
                                    cl.bbox.x0 - prev_l.bbox.x1 >= 1.5
                                    and not prev_l.text.endswith(" ")
                                    and not cl.text.startswith(" ")
                                ):
                                    ref_sp = prev_l.spans[-1]
                                    prev_l.spans.append(
                                        _RawSpan(
                                            text=" ",
                                            bbox=BBox(
                                                x0=prev_l.bbox.x1,
                                                y0=prev_l.bbox.y0,
                                                x1=max(prev_l.bbox.x1, cl.bbox.x0),
                                                y1=prev_l.bbox.y1,
                                            ),
                                            font_name=ref_sp.font_name,
                                            font_size=ref_sp.font_size,
                                            flags=ref_sp.flags,
                                            color=ref_sp.color,
                                            bold=ref_sp.bold,
                                            italic=ref_sp.italic,
                                            monospace=ref_sp.monospace,
                                        )
                                    )
                                prev_l.spans.extend(cl.spans)
                                prev_l.bbox = BBox(
                                    x0=min(prev_l.bbox.x0, cl.bbox.x0),
                                    y0=min(prev_l.bbox.y0, cl.bbox.y0),
                                    x1=max(prev_l.bbox.x1, cl.bbox.x1),
                                    y1=max(prev_l.bbox.y1, cl.bbox.y1),
                                )
                                continue
                        dedup_lines.append(cl)
                    target.lines = dedup_lines
                    target.bbox = BBox(
                        x0=min(target.bbox.x0, blk.bbox.x0),
                        y0=min(target.bbox.y0, blk.bbox.y0),
                        x1=max(target.bbox.x1, blk.bbox.x1),
                        y1=max(target.bbox.y1, blk.bbox.y1),
                    )
                    if not target.yolo_label and blk.yolo_label:
                        target.yolo_label = blk.yolo_label
                    merged_into_existing = True
                    break
            if not merged_into_existing:
                coalesced.append(blk)
        blocks = coalesced

    return blocks


def _classify_block_type_and_level(
    blk: _RawBlock,
    *,
    body_font_size: float,
    is_first_page: bool,
    is_header_footer: bool,
    in_references: bool,
    page_height: float,
    first_page_max_font_size: float = 0.0,
) -> tuple[BlockType, int | None]:
    """Classify semantic `BlockType` and optional `heading_level` (1..4)."""
    if is_header_footer:
        return BlockType.HEADER_FOOTER, None
    if in_references:
        return BlockType.REFERENCE, None

    text = blk.text.strip()
    if not text:
        return BlockType.PARAGRAPH, None

    fs = blk.median_font_size
    n_lines = len(blk.lines)
    all_bold = all(s.bold for ln in blk.lines for s in ln.spans if s.text.strip())

    # 1. Explicit YOLO / pattern signals for Display Equations & Captions
    if blk.yolo_label == "isolate_formula":
        return BlockType.EQUATION_DISPLAY, None
    if not blk.is_ocr:
        math_chars = sum(len(s.text.strip()) for ln in blk.lines for s in ln.spans if s.is_math)
        total_chars = max(len(text.replace(" ", "")), 1)
        non_math_words = [
            w
            for ln in blk.lines
            for s in ln.spans
            if not s.is_math
            for w in re.findall(r"[A-Za-z]{3,}", s.text)
        ]
        if (
            math_chars / total_chars >= 0.72
            and len(non_math_words) < 2
            and n_lines <= 3
            and len(text) <= 120
        ):
            return BlockType.EQUATION_DISPLAY, None

    if blk.yolo_label in {
        "figure_caption",
        "table_caption",
        "formula_caption",
    } or _CAPTION_RE.match(text):
        return BlockType.CAPTION, None

    if blk.yolo_label == "table_footnote":
        return BlockType.FOOTNOTE, None

    # 2. Title on page 0 (largest font near top half, guarding against author names)
    title_fs_thresh = max(body_font_size * 1.32, first_page_max_font_size * 0.85)
    if (
        is_first_page
        and blk.bbox.y0 <= page_height * 0.45
        and fs >= title_fs_thresh
        and n_lines <= 4
    ):
        return BlockType.TITLE, 1

    # 3. Standard Chinese 2-char headings & English section headings (#15)
    cleaned_no_punct = text.rstrip(":：.").strip()
    if cleaned_no_punct in _ZH_STANDARD_HEADINGS and n_lines == 1:
        return BlockType.HEADING, 1
    if (
        cleaned_no_punct.lower() in _EN_STANDARD_HEADINGS
        and n_lines == 1
        and (all_bold or fs >= body_font_size * 1.02 or blk.yolo_label == "title")
    ):
        return BlockType.HEADING, 1

    # 4. Numbered section headings (strict 1-2 digit segments per v1 lesson #9)
    sec_m = _SECTION_NUM_RE.match(text)
    if sec_m and n_lines <= 2 and len(text) <= 120:
        # Exclude prose sentences like "12. Participants reported that..." (long + period)
        title_part = sec_m.group("title")
        if not (len(text) > 75 and title_part.endswith(".")) and (
            all_bold
            or fs >= body_font_size * 1.01
            or blk.yolo_label == "title"
            or count_han(title_part) >= 2
        ):
            depth = sec_m.group("num").count(".") + 1
            return BlockType.HEADING, min(depth, 4)

    rom_m = _ROMAN_SECTION_RE.match(text)
    if rom_m and n_lines <= 2 and len(text) <= 90 and (all_bold or fs >= body_font_size * 1.02):
        return BlockType.HEADING, 1

    # 5. YOLO `title` or large/bold short standalone heading
    if blk.yolo_label == "title" and n_lines <= 3 and len(text) <= 150:
        if fs >= body_font_size * 1.25:
            return BlockType.HEADING, 1
        return BlockType.HEADING, 2

    if n_lines <= 2 and len(text) <= 100 and not text.endswith((".", "。", ";", "；")):
        if fs >= body_font_size * 1.22:
            return BlockType.HEADING, 1
        if all_bold and fs >= body_font_size * 1.03 and len(text.split()) <= 14:
            return BlockType.HEADING, 2

    # 6. List item (reject author initials like "M. Zhao, ...")
    if _LIST_ITEM_RE.match(text) and not _AUTHOR_INITIAL_RE.match(text):
        return BlockType.LIST_ITEM, None

    # 7. Footnote at bottom of page (smaller font)
    if (
        blk.bbox.y0 >= page_height * 0.78
        and fs <= body_font_size * 0.86
        and n_lines <= 6
        and re.match(r"^(?:\d{1,2}|[*†‡§])\s+\S", text)
    ):
        return BlockType.FOOTNOTE, None

    # 8. Blockquote (italicized & indented on both sides)
    all_italic = all(s.italic for ln in blk.lines for s in ln.spans if s.text.strip())
    if all_italic and n_lines >= 2:
        return BlockType.QUOTE, None

    return BlockType.PARAGRAPH, None


def _build_inline_spans_for_block(
    blk: _RawBlock,
    *,
    block_id: str,
    page_links: list[_ResolvedLink],
) -> tuple[
    list[InlineSpan],
    TextStyle,
    list[tuple[float, float, float, float]],
    dict[str, list[float]],
]:
    """Convert raw styled PDF lines into canonical `InlineSpan`s, `base_style`, & link meta."""
    # Determine dominant block base_style
    non_empty = [s for ln in blk.lines for s in ln.spans if s.text.strip()]
    if not non_empty:
        return [], TextStyle(font_size=10.0), [], {}

    total_chars = sum(len(s.text.strip()) for s in non_empty)
    bold_chars = sum(len(s.text.strip()) for s in non_empty if s.bold)
    italic_chars = sum(len(s.text.strip()) for s in non_empty if s.italic)
    mono_chars = sum(len(s.text.strip()) for s in non_empty if s.monospace)
    color_counts: Counter[str] = Counter()
    for s in non_empty:
        color_counts[s.color] += len(s.text.strip())
    dominant_color = color_counts.most_common(1)[0][0] if color_counts else "#000000"
    base_fs = round(blk.median_font_size, 2)

    base_style = TextStyle(
        bold=(bold_chars >= total_chars * 0.85),
        italic=(italic_chars >= total_chars * 0.85),
        monospace=(mono_chars >= total_chars * 0.85),
        color=dominant_color,
        font_size=base_fs if base_fs > 0 else 10.0,
    )

    def _fallback_matching_link(span_bbox: BBox, txt: str) -> _ResolvedLink | None:
        if _LINK_PUNCT_ONLY_RE.match(txt):
            return None
        best: _ResolvedLink | None = None
        best_ov = 0.0
        sa = max(span_bbox.area, 1.0)
        for lk in page_links:
            ix = max(0.0, min(span_bbox.x1, lk.rect.x1) - max(span_bbox.x0, lk.rect.x0))
            iy = max(0.0, min(span_bbox.y1, lk.rect.y1) - max(span_bbox.y0, lk.rect.y0))
            ov = ix * iy
            if ov > best_ov and ov / sa >= 0.50:
                best_ov = ov
                best = lk
        return best

    # Flatten lines -> span sequence with smart dehyphenation & inter-line spacing
    flat_items: list[tuple[_RawSpan, _ResolvedLink | None]] = []
    for l_idx, ln in enumerate(blk.lines):
        if l_idx > 0 and flat_items and ln.spans:
            prev_sp = flat_items[-1][0]
            first_sp = ln.spans[0]
            pt = prev_sp.text.rstrip()
            ft = first_sp.text.lstrip()
            if (
                pt.endswith(("-", "\u00ad"))
                and len(pt) >= 3
                and prev_sp.link is None
                and not prev_sp.is_math
                and pt[-2].isalpha()
                and ft
                and ft[0].islower()
            ):
                # Dehyphenate across line break
                prev_sp = _RawSpan(
                    text=pt[:-1],
                    bbox=prev_sp.bbox,
                    font_name=prev_sp.font_name,
                    font_size=prev_sp.font_size,
                    flags=prev_sp.flags,
                    color=prev_sp.color,
                    bold=prev_sp.bold,
                    italic=prev_sp.italic,
                    monospace=prev_sp.monospace,
                    superscript=prev_sp.superscript,
                    subscript=prev_sp.subscript,
                    is_math=prev_sp.is_math,
                )
                flat_items[-1] = (prev_sp, flat_items[-1][1])
            elif (
                pt
                and ft
                and not (_is_cjk_char(pt[-1]) and _is_cjk_char(ft[0]))
                and not prev_sp.text.endswith(" ")
                and not first_sp.text.startswith(" ")
            ):
                flat_items.append(
                    (
                        _RawSpan(
                            text=" ",
                            bbox=prev_sp.bbox,
                            font_name=prev_sp.font_name,
                            font_size=base_fs,
                            flags=0,
                            color=dominant_color,
                            bold=base_style.bold,
                            italic=base_style.italic,
                            monospace=base_style.monospace,
                        ),
                        None,
                    )
                )
        for sp in ln.spans:
            if blk.is_ocr or not sp.text.strip():
                lk = None
            elif sp.link is not None:
                lk = sp.link
            elif sp.char_bboxes is None:
                # Only fall back to bbox overlap for synthetic spans lacking char-level slicing
                lk = _fallback_matching_link(sp.bbox, sp.text)
            else:
                lk = None
            flat_items.append((sp, lk))

    # Build InlineSpans, coalescing adjacent compatible TEXT spans and same-source-link spans
    spans: list[InlineSpan] = []
    span_link_objs: list[_ResolvedLink | None] = []
    bound_link_rects: list[tuple[float, float, float, float]] = []
    link_to_by_span: dict[str, list[float]] = {}
    counter = 0

    def _next_id() -> str:
        nonlocal counter
        sid = f"{block_id}_s{counter}"
        counter += 1
        return sid

    for sp, lk in flat_items:
        txt = sp.text
        if not txt:
            continue

        st = TextStyle(
            bold=sp.bold,
            italic=sp.italic,
            monospace=sp.monospace,
            superscript=sp.superscript,
            subscript=sp.subscript,
            color=sp.color,
            font_size=base_fs if base_fs > 0 else 10.0,
        )

        # Case 1: Inline math atom (only on native PDFs)
        if sp.is_math and not blk.is_ocr and lk is None:
            # Merge adjacent inline math spans on the same visual line into one clean XObject atom
            if (
                spans
                and spans[-1].kind == SpanKind.INLINE_MATH
                and spans[-1].bbox is not None
                and abs(spans[-1].bbox.y0 - sp.bbox.y0) <= base_fs * 0.8
                and sp.bbox.x0 - spans[-1].bbox.x1 <= base_fs * 0.6
            ):
                prev_m = spans[-1]
                prev_m.text += txt
                prev_m.raw_source = (prev_m.raw_source or "") + txt
                prev_m.bbox = BBox(
                    x0=min(prev_m.bbox.x0, sp.bbox.x0),
                    y0=min(prev_m.bbox.y0, sp.bbox.y0),
                    x1=max(prev_m.bbox.x1, sp.bbox.x1),
                    y1=max(prev_m.bbox.y1, sp.bbox.y1),
                )
            else:
                spans.append(
                    InlineSpan(
                        span_id=_next_id(),
                        kind=SpanKind.INLINE_MATH,
                        text=txt,
                        style=st,
                        raw_source=txt,
                        bbox=sp.bbox,
                        translatable=False,
                    )
                )
                span_link_objs.append(None)
            continue

        # Case 2: Linked span (citation anchor, literal URL/email, or translatable hyperlink)
        if lk is not None and txt.strip():
            lk.used_by_span = True
            lrect_t = lk.rect.as_tuple()
            if lrect_t not in bound_link_rects:
                bound_link_rects.append(lrect_t)
            stripped_t = txt.strip()
            is_cite = (
                bool(_CITE_TEXT_RE.match(stripped_t))
                or bool(_FOOTNOTE_SYMBOL_RE.match(stripped_t))
                or (sp.superscript and stripped_t.isdigit())
            )
            is_literal_url = bool(_LITERAL_URL_OR_EMAIL_RE.match(stripped_t))
            # Emit non-translatable literal URLs/emails as CITE_ANCHOR (`<cite>`) so they match
            # `prompts.py`'s protected-tag contract while keeping `href` for clickable URI output!
            kind = SpanKind.CITE_ANCHOR if (is_cite or is_literal_url) else SpanKind.LINK

            # Coalesce ONLY fragments belonging to the EXACT SAME source PDF link object (`lk`)!
            # - Preserves distinct adjacent links to the same page (e.g. author `1`, `2`, `†`),
            # - Absorbs intervening whitespace inside one multi-word link (e.g. ORCID author name).
            if spans and span_link_objs[-1] is lk:
                spans[-1].text += txt
                if spans[-1].bbox is not None:
                    spans[-1].bbox = BBox(
                        x0=min(spans[-1].bbox.x0, sp.bbox.x0),
                        y0=min(spans[-1].bbox.y0, sp.bbox.y0),
                        x1=max(spans[-1].bbox.x1, sp.bbox.x1),
                        y1=max(spans[-1].bbox.y1, sp.bbox.y1),
                    )
            elif (
                len(spans) >= 2
                and spans[-1].kind == SpanKind.TEXT
                and spans[-1].text.strip() == ""
                and span_link_objs[-2] is lk
            ):
                ws_text = spans.pop().text
                span_link_objs.pop()
                spans[-1].text += ws_text + txt
                if spans[-1].bbox is not None:
                    spans[-1].bbox = BBox(
                        x0=min(spans[-1].bbox.x0, sp.bbox.x0),
                        y0=min(spans[-1].bbox.y0, sp.bbox.y0),
                        x1=max(spans[-1].bbox.x1, sp.bbox.x1),
                        y1=max(spans[-1].bbox.y1, sp.bbox.y1),
                    )
            else:
                new_sid = _next_id()
                spans.append(
                    InlineSpan(
                        span_id=new_sid,
                        kind=kind,
                        text=txt,
                        style=st,
                        href=lk.href,
                        target_page=lk.target_page,
                        target_dest=lk.target_dest,
                        bbox=sp.bbox,
                        translatable=(not is_cite and not is_literal_url),
                    )
                )
                if lk.to_x is not None and lk.to_y is not None:
                    link_to_by_span[new_sid] = [round(lk.to_x, 3), round(lk.to_y, 3)]
                span_link_objs.append(lk)
            continue

        # Case 3: Normal styled text span — coalesce adjacent spans with identical style
        if spans and spans[-1].kind == SpanKind.TEXT and spans[-1].style == st:
            spans[-1].text += txt
        else:
            spans.append(
                InlineSpan(
                    span_id=_next_id(),
                    kind=SpanKind.TEXT,
                    text=txt,
                    style=st,
                    translatable=True,
                )
            )
            span_link_objs.append(None)

    # Protect bare plain-text URLs and email addresses inside TEXT spans as non-translatable
    # CITE_ANCHOR atoms (without href so no spurious PDF link annotation is synthesized!).
    protected_spans: list[InlineSpan] = []
    for sp_item in spans:
        if sp_item.kind != SpanKind.TEXT or not _INLINE_URL_OR_EMAIL_RE.search(sp_item.text):
            protected_spans.append(sp_item)
            continue
        pos = 0
        raw_t = sp_item.text
        for m in _INLINE_URL_OR_EMAIL_RE.finditer(raw_t):
            # Strip trailing sentence punctuation attached to URL/email (e.g. `foo@bar.com.`)
            m_start, m_end = m.start(), m.end()
            while m_end > m_start and raw_t[m_end - 1] in ".,;:!?":
                m_end -= 1
            if m_start > pos:
                protected_spans.append(
                    InlineSpan(
                        span_id=_next_id(),
                        kind=SpanKind.TEXT,
                        text=raw_t[pos:m_start],
                        style=sp_item.style,
                        translatable=True,
                    )
                )
            protected_spans.append(
                InlineSpan(
                    span_id=_next_id(),
                    kind=SpanKind.CITE_ANCHOR,
                    text=raw_t[m_start:m_end],
                    style=sp_item.style,
                    translatable=False,
                )
            )
            pos = m_end
        if pos < len(raw_t):
            protected_spans.append(
                InlineSpan(
                    span_id=_next_id(),
                    kind=SpanKind.TEXT,
                    text=raw_t[pos:],
                    style=sp_item.style,
                    translatable=True,
                )
            )
    spans = protected_spans

    # Trim leading/trailing whitespace on boundary spans
    if spans and spans[0].kind == SpanKind.TEXT:
        spans[0].text = spans[0].text.lstrip()
    if spans and spans[-1].kind == SpanKind.TEXT:
        spans[-1].text = spans[-1].text.rstrip()
    spans = [s for s in spans if s.text != "" or s.kind == SpanKind.INLINE_MATH]
    return spans, base_style, bound_link_rects, link_to_by_span


def _should_merge_cross_column(prev_block: BlockNode, next_block: BlockNode) -> bool:
    """Decide whether `next_block` is a cross-column/page continuation of `prev_block` (#15)."""
    if (
        prev_block.block_type != BlockType.PARAGRAPH
        or next_block.block_type != BlockType.PARAGRAPH
        or not prev_block.translatable
        or not next_block.translatable
        or prev_block.table is not None
        or next_block.table is not None
    ):
        return False
    if not prev_block.anchors or not next_block.anchors:
        return False

    a_prev = prev_block.anchors[-1]
    a_next = next_block.anchors[0]
    if a_prev.page_index is None or a_next.page_index is None:
        return False

    # Must cross either a column on the same page OR move to the immediately next page
    same_page_next_col = (
        a_prev.page_index == a_next.page_index
        and a_prev.column_index is not None
        and a_next.column_index is not None
        and a_next.column_index == a_prev.column_index + 1
    )
    next_page_first_col = a_next.page_index == a_prev.page_index + 1 and (
        a_next.column_index is None or a_next.column_index == 0
    )
    if not (same_page_next_col or next_page_first_col):
        return False

    # Check font sizes match closely
    fs1 = prev_block.base_style.font_size or 10.0
    fs2 = next_block.base_style.font_size or 10.0
    if abs(fs1 - fs2) / max(fs1, fs2, 1.0) > 0.12:
        return False

    t1 = prev_block.plain_text().strip()
    t2 = next_block.plain_text().strip()
    if len(t1) < 25 or len(t2) < 15:
        return False
    if t1[-1] in _TERMINAL_PUNCT:
        return False
    if t1.endswith((".”", '."', ".)", "?”", '?"', "!”", '!"')):
        return False
    # Next block should start like a continuation (lowercase letter, comma, or CJK non-heading)
    if t2[0].islower() or t2[0] in (",", ";", ")", "]"):
        return True
    return _is_cjk_char(t1[-1]) and _is_cjk_char(t2[0]) and not _LIST_ITEM_RE.match(t2)


def _merge_continuation_blocks(blocks: list[BlockNode]) -> tuple[list[BlockNode], dict[str, str]]:
    """Merge cross-column/cross-page split paragraphs into single multi-anchor BlockNodes (#15).

    Renumbers every `span_id` uniquely across the merged block so inline-tag IDs never collide,
    and records proportional anchor capacity weights in `metadata["anchor_weights"]`.
    Returns `(merged_blocks, removed_to_kept_id_map)`.
    """
    merged: list[BlockNode] = []
    id_remap: dict[str, str] = {}

    for blk in blocks:
        if merged and _should_merge_cross_column(merged[-1], blk):
            target = merged[-1]
            t1 = target.plain_text().rstrip()
            t2 = blk.plain_text().lstrip()

            # Compute proportional weights based on original visible text length per anchor
            prev_weights: list[float] = list(
                target.metadata.get("anchor_weights") or [float(max(len(t1), 1))]
            )
            prev_weights.append(float(max(len(t2), 1)))

            # Dehyphenate or insert clean word space at join boundary
            combined_spans = [s.model_copy(deep=True) for s in target.spans]
            next_spans = [s.model_copy(deep=True) for s in blk.spans]
            if (
                combined_spans
                and next_spans
                and combined_spans[-1].kind == SpanKind.TEXT
                and next_spans[0].kind == SpanKind.TEXT
                and combined_spans[-1].text.rstrip().endswith("-")
                and len(combined_spans[-1].text.rstrip()) >= 3
                and combined_spans[-1].text.rstrip()[-2].isalpha()
                and next_spans[0].text.lstrip()
                and next_spans[0].text.lstrip()[0].islower()
            ):
                combined_spans[-1].text = combined_spans[-1].text.rstrip()[:-1]
                next_spans[0].text = next_spans[0].text.lstrip()
            elif t1 and t2 and not (_is_cjk_char(t1[-1]) and _is_cjk_char(t2[0])):
                combined_spans.append(
                    InlineSpan(
                        span_id="_join_sp",
                        kind=SpanKind.TEXT,
                        text=" ",
                        style=target.base_style.model_copy(deep=True),
                        translatable=True,
                    )
                )
            combined_spans.extend(next_spans)

            # Unique renumbering of all span_ids across merged block (#15)
            # Also remap `math_span_pages` and `link_to_by_span` so cross-page inline formulas
            # and GOTO link destinations stay bound to their new span_ids!
            target_math_pages: dict[str, int] = dict(target.metadata.get("math_span_pages") or {})
            next_math_pages: dict[str, int] = dict(blk.metadata.get("math_span_pages") or {})
            target_link_to: dict[str, list[float]] = dict(
                target.metadata.get("link_to_by_span") or {}
            )
            next_link_to: dict[str, list[float]] = dict(blk.metadata.get("link_to_by_span") or {})
            target_default_pno = target.anchors[0].page_index if target.anchors else 0
            next_default_pno = blk.anchors[0].page_index if blk.anchors else target_default_pno
            remapped_math_pages: dict[str, int] = {}
            remapped_link_to: dict[str, list[float]] = {}
            n_target_prefix = len(combined_spans) - len(next_spans)

            for idx, sp in enumerate(combined_spans):
                old_id = sp.span_id
                new_id = f"{target.block_id}_s{idx}"
                if sp.kind == SpanKind.INLINE_MATH:
                    if idx < n_target_prefix:
                        src_p = target_math_pages.get(old_id, target_default_pno)
                    else:
                        src_p = next_math_pages.get(old_id, next_default_pno)
                    if src_p is not None:
                        remapped_math_pages[new_id] = int(src_p)
                link_src = target_link_to if idx < n_target_prefix else next_link_to
                if old_id in link_src:
                    remapped_link_to[new_id] = link_src[old_id]
                sp.span_id = new_id
            if remapped_math_pages:
                target.metadata["math_span_pages"] = remapped_math_pages
            if remapped_link_to:
                target.metadata["link_to_by_span"] = remapped_link_to

            # Append anchors in strictly increasing order
            next_order = len(target.anchors)
            for anc in blk.anchors:
                new_anc = anc.model_copy(deep=True)
                new_anc.order = next_order
                next_order += 1
                target.anchors.append(new_anc)

            target.spans = combined_spans
            target.metadata["anchor_weights"] = prev_weights
            target.metadata["merged_from_block_ids"] = [
                *target.metadata.get("merged_from_block_ids", []),
                blk.block_id,
            ]
            # Merge per-anchor line rects and bound source link rects for clean redaction/links
            prev_line_rects = list(target.metadata.get("anchor_line_rects") or [])
            next_line_rects = list(blk.metadata.get("anchor_line_rects") or [])
            target.metadata["anchor_line_rects"] = prev_line_rects + next_line_rects
            prev_lrects_by_p = dict(target.metadata.get("bound_link_rects_by_page") or {})
            next_lrects_by_p = dict(blk.metadata.get("bound_link_rects_by_page") or {})
            for p_k, rlist in next_lrects_by_p.items():
                prev_lrects_by_p.setdefault(p_k, []).extend(rlist)
            if prev_lrects_by_p:
                target.metadata["bound_link_rects_by_page"] = prev_lrects_by_p
            id_remap[blk.block_id] = target.block_id
        else:
            merged.append(blk)

    return merged, id_remap


@dataclass
class PdfExtractionOptions:
    """Configuration for Track B PDF -> Canonical DocumentIR extraction."""

    source_lang: str = "auto"
    target_lang: str = "zh"
    enable_yolo: bool = True
    yolo_model_path: str | None = None
    enable_ocr: bool = True
    force_ocr: bool = False
    enable_tables: bool = True
    merge_cross_column: bool = True
    max_pages: int | None = None


def extract_pdf_to_ir(
    pdf_path: str | Path,
    *,
    options: PdfExtractionOptions | None = None,
    yolo_detector: DocLayoutYOLODetector | None = None,
    ocr_engine: ScannedPageOCR | None = None,
) -> DocumentIR:
    """Extract a PDF into a rich Canonical `DocumentIR` (Track B)."""
    opts = options or PdfExtractionOptions()
    path = Path(pdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc_fitz = pymupdf.open(str(path))
    plumber_doc = open_pdfplumber_safe(path) if opts.enable_tables else None
    detector = (
        yolo_detector
        if yolo_detector is not None
        else (DocLayoutYOLODetector(opts.yolo_model_path) if opts.enable_yolo else None)
    )
    ocr = ocr_engine if ocr_engine is not None else (ScannedPageOCR() if opts.enable_ocr else None)

    try:
        total_pages = len(doc_fitz)
        page_limit = total_pages if opts.max_pages is None else min(total_pages, opts.max_pages)
        resolved_names = doc_fitz.resolve_names()
        source_toc = doc_fitz.get_toc(simple=True)

        # Pass 1: Per-page raw extraction (native or OCR) + YOLO + Tables + margin text collection
        per_page_data: list[dict[str, Any]] = []
        all_body_font_sizes: list[float] = []
        all_body_font_sizes_exact: list[float] = []
        page_margin_texts: list[list[str]] = []

        for pno in range(page_limit):
            page = doc_fitz[pno]
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            rot = int(page.rotation)

            scanned = opts.force_ocr or is_scanned_page(page)
            yolo_regions = detector.detect_page(page) if (detector and detector.available) else []
            page_links = _resolve_page_links(page, resolved_names, total_pages, doc_fitz=doc_fitz)

            detected_tables: list[DetectedTable] = []
            raw_lines: list[_RawLine] = []

            if scanned and ocr is not None:
                ocr_lines = ocr.ocr_page(page)
                for ol in ocr_lines:
                    raw_lines.append(
                        _RawLine(
                            bbox=ol.bbox,
                            spans=[
                                _RawSpan(
                                    text=ol.text,
                                    bbox=ol.bbox,
                                    font_name="OCR",
                                    font_size=ol.estimated_font_size,
                                    flags=0,
                                    color="#000000",
                                    bold=False,
                                    italic=False,
                                    monospace=False,
                                    is_math=False,  # Never flag math on OCR (#28)
                                )
                            ],
                            bg_rgb=ol.bg_rgb,
                        )
                    )
            else:
                raw_lines, tokens = _extract_native_lines_and_tokens(page, page_links=page_links)
                if opts.enable_tables:
                    ppage = (
                        plumber_doc.pages[pno]
                        if (plumber_doc is not None and pno < len(plumber_doc.pages))
                        else None
                    )
                    detected_tables = detect_page_tables(
                        page,
                        page_index=pno,
                        tokens=tokens,
                        yolo_regions=yolo_regions,
                        plumber_page=ppage,
                        page_links=page_links,
                    )
                    if ppage is not None:
                        with contextlib.suppress(Exception):
                            ppage.flush_cache()

            # Filter out lines whose centers fall inside reconstructed tables (table cells own them)
            table_boxes = [t.bbox for t in detected_tables]
            non_table_lines: list[_RawLine] = []
            for ln in raw_lines:
                cx = (ln.bbox.x0 + ln.bbox.x1) * 0.5
                cy = (ln.bbox.y0 + ln.bbox.y1) * 0.5
                in_table = any(
                    tb.x0 - 2.0 <= cx <= tb.x1 + 2.0 and tb.y0 - 2.0 <= cy <= tb.y1 + 2.0
                    for tb in table_boxes
                )
                if not in_table:
                    non_table_lines.append(ln)

            raw_blocks = _group_lines_into_blocks(
                non_table_lines,
                page_index=pno,
                page_width=pw,
                rotation=rot,
                yolo_regions=yolo_regions,
                is_ocr=scanned,
            )
            # Release per-character bbox lists once line/formula/block grouping finishes so
            # 100+ page extractions stay tightly bounded in RAM.
            for rb in raw_blocks:
                for ln in rb.lines:
                    for sp in ln.spans:
                        sp.char_bboxes = None

            # Collect margin texts for cross-page running header/footer fingerprinting (#14)
            margins: list[str] = []
            for rb in raw_blocks:
                if rb.bbox.y1 <= ph * 0.095 or rb.bbox.y0 >= ph * 0.905:
                    margins.append(rb.text)
                else:
                    # Gather body font size statistics (rounded & exact 2-decimal for microtype)
                    for ln in rb.lines:
                        for sp in ln.spans:
                            if sp.text.strip() and sp.font_size >= 6.0:
                                w_cnt = min(len(sp.text.strip()), 30)
                                all_body_font_sizes.extend([round(sp.font_size, 1)] * w_cnt)
                                all_body_font_sizes_exact.extend([round(sp.font_size, 2)] * w_cnt)
            page_margin_texts.append(margins)

            # Collect visual obstacle boxes (figures, tables, isolate_formulas, raster images)
            # and dedicated figure/diagram regions for optional VLM enhancement.
            obstacles: list[tuple[float, float, float, float]] = []
            figure_boxes: list[tuple[float, float, float, float]] = []
            for reg in yolo_regions:
                if reg.label in {"figure", "table", "isolate_formula"}:
                    obstacles.append(reg.bbox.as_tuple())
                if reg.label == "figure":
                    figure_boxes.append(reg.bbox.as_tuple())
            for tbl in detected_tables:
                obstacles.append(tbl.bbox.as_tuple())
            for img in page.get_images(full=True):
                try:
                    for irec in page.get_image_rects(img[0]):
                        vb = to_visual_rect(irec, page)
                        # Skip full-page background scan image so OCR blocks aren't blocked
                        if vb.area < pw * ph * 0.65 and vb.width >= 15.0 and vb.height >= 15.0:
                            obstacles.append(vb.as_tuple())
                            if vb.width >= 60.0 and vb.height >= 45.0:
                                fig_t = vb.as_tuple()
                                if not any(
                                    BBox(x0=f[0], y0=f[1], x1=f[2], y1=f[3]).iou(vb) >= 0.5
                                    for f in figure_boxes
                                ):
                                    figure_boxes.append(fig_t)
                except Exception:
                    continue

            per_page_data.append(
                {
                    "page_index": pno,
                    "width": pw,
                    "height": ph,
                    "rotation": rot,
                    "is_scanned": scanned,
                    "yolo_regions": yolo_regions,
                    "tables": detected_tables,
                    "raw_blocks": raw_blocks,
                    "links": page_links,
                    "obstacles": obstacles,
                    "figure_boxes": figure_boxes,
                }
            )

        # Global body font size (mode of body characters) & repeating header/footer fingerprints
        body_fs = (
            float(Counter(all_body_font_sizes).most_common(1)[0][0])
            if all_body_font_sizes
            else 10.0
        )
        # Exact 2-decimal modal body font size (e.g. 9.06pt on acmart) to unify pdfTeX microtype
        # +-2% font expansion jitter across body paragraphs!
        exact_body_candidates = [
            sz for sz in all_body_font_sizes_exact if abs(sz - body_fs) / max(body_fs, 1.0) <= 0.04
        ]
        body_fs_exact = (
            float(Counter(exact_body_candidates).most_common(1)[0][0])
            if exact_body_candidates
            else body_fs
        )
        repeating_hf = detect_running_header_footer_fingerprints(page_margin_texts)

        # Pass 2: Build typed BlockNodes, run Reference State Machine (#14), and build Sections
        ref_sm = ReferenceStateMachine()
        all_blocks: list[BlockNode] = []
        pages: list[PageNode] = []
        block_seq = 0

        # Measure max font size in top half of page 0 so author names aren't misclassified as TITLE
        p0_max_fs = 0.0
        if per_page_data:
            p0_h = per_page_data[0]["height"]
            p0_top_sizes = [
                rb.median_font_size
                for rb in per_page_data[0]["raw_blocks"]
                if rb.bbox.y0 <= p0_h * 0.45 and len(rb.text.strip()) >= 4
            ]
            p0_max_fs = max(p0_top_sizes, default=0.0)

        for pdata in per_page_data:
            pno = pdata["page_index"]
            pw = pdata["width"]
            ph = pdata["height"]
            rot = pdata["rotation"]
            yolo_regions: list[LayoutRegion] = pdata["yolo_regions"]
            yolo_abandon = [r.bbox for r in yolo_regions if r.label == "abandon"]
            yolo_figures = [r.bbox for r in yolo_regions if r.label == "figure"]
            page_links: list[_ResolvedLink] = pdata["links"]

            # Interleave raw text blocks and detected tables in unified visual reading order
            combined_items: list[tuple[str, Any, BBox]] = []
            for rb in pdata["raw_blocks"]:
                combined_items.append(("text", rb, rb.bbox))
            for tbl in pdata["tables"]:
                combined_items.append(("table", tbl, tbl.bbox))

            ordered_idx = order_boxes_reading_flow(
                [(i, it[2]) for i, it in enumerate(combined_items)],
                page_width=pw,
            )

            # Determine per-column x-bounds ONLY from non-spanning blocks so full-width titles
            # don't poison `col_bounds[0]` and cause false Alignment.RIGHT in right columns!
            col_bounds: dict[int, tuple[float, float]] = {}
            for idx_item, c_idx in ordered_idx:
                bx = combined_items[idx_item][2]
                if bx.width > pw * 0.58:
                    continue
                if c_idx not in col_bounds:
                    col_bounds[c_idx] = (bx.x0, bx.x1)
                else:
                    prev_x0, prev_x1 = col_bounds[c_idx]
                    col_bounds[c_idx] = (min(prev_x0, bx.x0), max(prev_x1, bx.x1))

            page_block_ids: list[str] = []

            for idx_item, col_idx in ordered_idx:
                kind, obj, bbox = combined_items[idx_item]
                bid = f"p{pno}_b{block_seq}"
                block_seq += 1

                if kind == "table":
                    tbl: DetectedTable = obj
                    ref_sm.feed_block(
                        "",
                        is_header_footer=False,
                        is_heading_candidate=False,
                        is_table=True,
                    )
                    tbl_block = BlockNode(
                        block_id=bid,
                        block_type=BlockType.TABLE,
                        reading_order=len(all_blocks),
                        table=tbl.grid,
                        translatable=False,  # Cell child blocks are individually translatable!
                        non_translatable_reason="table_container_cells_translated",
                        anchors=[
                            SourceAnchor(
                                kind=AnchorKind.PDF_BBOX,
                                order=0,
                                page_index=pno,
                                bbox=tbl.bbox,
                                column_index=col_idx,
                                rotation=rot,
                            )
                        ],
                        metadata={
                            "table_source": tbl.source,
                            "is_three_line": tbl.is_three_line,
                            "rules_y": tbl.rules_y,
                        },
                    )
                    all_blocks.append(tbl_block)
                    page_block_ids.append(bid)
                    continue

                rb: _RawBlock = obj
                rb.column_index = col_idx
                raw_text = rb.text.strip()
                if not raw_text:
                    continue

                # Check if text lies inside a YOLO figure graphic (preserve chart labels!)
                cx = (rb.bbox.x0 + rb.bbox.x1) * 0.5
                cy = (rb.bbox.y0 + rb.bbox.y1) * 0.5
                in_figure = any(
                    fg.x0 <= cx <= fg.x1 and fg.y0 <= cy <= fg.y1 for fg in yolo_figures
                ) and rb.yolo_label not in {
                    "figure_caption",
                    "table_caption",
                    "plain_text",
                    "title",
                }

                is_hf = is_header_or_footer_block(
                    raw_text,
                    rb.bbox,
                    page_height=ph,
                    page_width=pw,
                    yolo_abandon_boxes=yolo_abandon,
                    repeating_fingerprints=repeating_hf,
                    body_font_size=body_fs,
                    block_font_size=rb.median_font_size,
                )

                # Preliminary heading check for reference state machine exit
                all_bold = all(s.bold for ln in rb.lines for s in ln.spans if s.text.strip())
                is_heading_cand = (
                    not is_hf
                    and len(rb.lines) <= 2
                    and len(raw_text) <= 100
                    and (
                        all_bold
                        or rb.median_font_size >= body_fs * 1.02
                        or rb.yolo_label == "title"
                    )
                )
                is_cap = rb.yolo_label in {"figure_caption", "table_caption"} or bool(
                    _CAPTION_RE.match(raw_text)
                )

                in_ref = ref_sm.feed_block(
                    raw_text,
                    is_header_footer=is_hf,
                    is_heading_candidate=is_heading_cand,
                    is_caption=is_cap,
                )

                btype, h_level = _classify_block_type_and_level(
                    rb,
                    body_font_size=body_fs,
                    is_first_page=(pno == 0),
                    is_header_footer=is_hf,
                    in_references=in_ref,
                    page_height=ph,
                    first_page_max_font_size=p0_max_fs if pno == 0 else 0.0,
                )
                if in_figure and btype == BlockType.PARAGRAPH:
                    btype = BlockType.FIGURE

                spans, base_style, bound_link_rects, link_to_by_span = (
                    _build_inline_spans_for_block(rb, block_id=bid, page_links=page_links)
                )
                if not spans:
                    continue

                # Harmonize pdfTeX `microtype` body font-size jitter (+-2.5%, e.g. 8.88..9.06pt)
                # to the document's exact modal body size so body typography stays uniform!
                if (
                    btype in {BlockType.PARAGRAPH, BlockType.LIST_ITEM, BlockType.QUOTE}
                    and base_style.font_size is not None
                    and abs(base_style.font_size - body_fs_exact) / max(body_fs_exact, 1.0) <= 0.025
                ):
                    base_style = base_style.model_copy(update={"font_size": body_fs_exact})
                    for sp_norm in spans:
                        sp_norm.style = sp_norm.style.model_copy(
                            update={"font_size": body_fs_exact}
                        )

                # Determine alignment within column or page container (#11)
                cx0, cx1 = col_bounds.get(col_idx, (0.0, pw))
                if rb.bbox.width > pw * 0.60 or btype == BlockType.TITLE:
                    cx0, cx1 = 0.0, pw
                alignment = detect_block_alignment(rb.lines, container_x0=cx0, container_x1=cx1)
                # Academic body paragraphs/headings/lists are never right-aligned; guard against
                # narrow single-line fragments near column right edge misclassifying as RIGHT.
                if alignment == Alignment.RIGHT and btype in {
                    BlockType.PARAGRAPH,
                    BlockType.HEADING,
                    BlockType.LIST_ITEM,
                    BlockType.CAPTION,
                    BlockType.QUOTE,
                }:
                    alignment = Alignment.LEFT

                # Translatability decision
                translatable = True
                non_tr_reason: str | None = None
                if btype in {
                    BlockType.HEADER_FOOTER,
                    BlockType.REFERENCE,
                    BlockType.EQUATION_DISPLAY,
                    BlockType.FIGURE,
                }:
                    translatable = False
                    non_tr_reason = btype.value
                elif _LITERAL_URL_OR_EMAIL_RE.match(raw_text) or not any(
                    sp.translatable and (sp.text or "").strip() for sp in spans
                ):
                    translatable = False
                    non_tr_reason = "literal_url_or_email"
                elif not should_translate_text(
                    raw_text,
                    source_lang=opts.source_lang,
                    target_lang=opts.target_lang,
                ):
                    translatable = False
                    non_tr_reason = "not_translatable_by_language_or_symbols"

                line_rects = [ln.bbox.as_tuple() for ln in rb.lines]
                # Measure natural source line spacing ratio so tight templates (acmart) don't shrink
                src_line_spacing: float | None = None
                if len(rb.lines) >= 2 and base_style.font_size:
                    steps = [
                        rb.lines[k + 1].bbox.y0 - rb.lines[k].bbox.y0
                        for k in range(len(rb.lines) - 1)
                        if rb.lines[k + 1].bbox.y0 > rb.lines[k].bbox.y0 + 1.0
                    ]
                    if steps:
                        raw_ls = float(median(steps)) / max(base_style.font_size, 1.0)
                        src_line_spacing = round(max(1.16, min(1.38, raw_ls)), 3)

                node = BlockNode(
                    block_id=bid,
                    block_type=btype,
                    reading_order=len(all_blocks),
                    heading_level=h_level,
                    alignment=alignment,
                    base_style=base_style,
                    spans=spans,
                    translatable=translatable,
                    non_translatable_reason=non_tr_reason,
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.PDF_BBOX,
                            order=0,
                            page_index=pno,
                            bbox=rb.bbox,
                            column_index=col_idx,
                            rotation=rot,
                        )
                    ],
                    metadata={
                        "is_ocr": rb.is_ocr,
                        "bg_rgb": list(rb.bg_rgb) if rb.bg_rgb is not None else None,
                        "yolo_label": rb.yolo_label,
                        "anchor_line_rects": [line_rects],
                        "column_x1": round(cx1, 2),
                        "source_line_spacing": src_line_spacing,
                        "bound_link_rects_by_page": (
                            {str(pno): bound_link_rects} if bound_link_rects else {}
                        ),
                        "link_to_by_span": link_to_by_span,
                        "math_span_pages": {
                            s.span_id: pno for s in spans if s.kind == SpanKind.INLINE_MATH
                        },
                    },
                )
                all_blocks.append(node)
                page_block_ids.append(bid)

            # Record all page links (tagging which ones were bound to inline spans)
            raw_links_meta = [
                {
                    "rect": lk.rect.as_tuple(),
                    "kind": lk.kind,
                    "href": lk.href,
                    "target_page": lk.target_page,
                    "target_dest": lk.target_dest,
                    "to_x": lk.to_x,
                    "to_y": lk.to_y,
                    "bound_to_span": lk.used_by_span,
                }
                for lk in page_links
            ]
            pages.append(
                PageNode(
                    page_index=pno,
                    width=pw,
                    height=ph,
                    rotation=rot,
                    is_scanned=pdata["is_scanned"],
                    block_ids=page_block_ids,
                    metadata={
                        "obstacles": pdata["obstacles"],
                        "figure_boxes": pdata.get("figure_boxes", []),
                        "raw_links": raw_links_meta,
                        "yolo_count": len(yolo_regions),
                        "table_count": len(pdata["tables"]),
                    },
                )
            )
            # Free transient raw extraction buffers for this page promptly (100+ page memory bound)
            pdata["raw_blocks"] = []
            pdata["links"] = []
            pdata["tables"] = []
            pdata["yolo_regions"] = []

        # Pass 3: Cross-column & cross-page continuation merging (#15)
        if opts.merge_cross_column:
            all_blocks, removed_map = _merge_continuation_blocks(all_blocks)
            if removed_map:
                for page_node in pages:
                    new_ids: list[str] = []
                    seen_p: set[str] = set()
                    for bid in page_node.block_ids:
                        mapped = removed_map.get(bid, bid)
                        if mapped not in seen_p:
                            seen_p.add(mapped)
                            new_ids.append(mapped)
                    page_node.block_ids = new_ids

        # Re-assign monotonic reading_order & build hierarchical SectionNode outline
        sections: list[SectionNode] = []
        sec_stack: list[SectionNode] = []
        sec_counter = 0
        doc_title: str | None = None

        for idx, blk in enumerate(all_blocks):
            blk.reading_order = idx
            if blk.block_type == BlockType.TITLE and doc_title is None:
                doc_title = blk.plain_text().strip()

            if blk.block_type == BlockType.HEADING:
                lvl = blk.heading_level or 1
                while sec_stack and sec_stack[-1].level >= lvl:
                    sec_stack.pop()
                parent = sec_stack[-1] if sec_stack else None
                sec_id = f"sec_{sec_counter}"
                sec_counter += 1
                title_txt = blk.plain_text().strip()
                m_num = _SECTION_NUM_RE.match(title_txt)
                sec_num = m_num.group("num") if m_num else None
                p_start = blk.anchors[0].page_index if blk.anchors else None
                sec = SectionNode(
                    section_id=sec_id,
                    title=title_txt,
                    level=lvl,
                    number=sec_num,
                    parent_id=parent.section_id if parent else None,
                    page_start=p_start,
                    page_end=p_start,
                )
                if parent is not None:
                    parent.child_ids.append(sec_id)
                sections.append(sec)
                sec_stack.append(sec)

            if sec_stack:
                cur_sec = sec_stack[-1]
                blk.section_id = cur_sec.section_id
                cur_sec.block_ids.append(blk.block_id)
                p_idx = blk.anchors[-1].page_index if blk.anchors else None
                if p_idx is not None:
                    if cur_sec.page_start is None:
                        cur_sec.page_start = p_idx
                    cur_sec.page_end = max(cur_sec.page_end or p_idx, p_idx)
                if blk.table is not None:
                    for cell in blk.table.cells:
                        for cb in cell.blocks:
                            cb.section_id = cur_sec.section_id

        # Detect source language from body paragraphs when opts.source_lang == "auto"
        effective_src_lang = opts.source_lang
        if effective_src_lang == "auto":
            sample_texts = [
                b.plain_text()
                for b in all_blocks
                if b.block_type in {BlockType.TITLE, BlockType.PARAGRAPH, BlockType.HEADING}
                and b.translatable
            ][:20]
            effective_src_lang = detect_language("\n".join(sample_texts))

        sha = _sha256_file(path)
        doc_id = f"pdf_{sha[:16]}"
        return DocumentIR(
            doc_id=doc_id,
            metadata=DocumentMetadata(
                title=doc_title or path.stem,
                source_lang=effective_src_lang,
                target_lang=opts.target_lang,
                track=TrackType.PDF,
                source_path=str(path),
                source_sha256=sha,
                extra={
                    "body_font_size": body_fs,
                    "source_toc": source_toc,
                    "total_source_pages": total_pages,
                    "yolo_enabled": bool(detector and detector.available),
                    "yolo_error": detector.error if detector else None,
                    "ocr_error": ocr.error if ocr else None,
                },
            ),
            sections=sections,
            pages=pages,
            blocks=all_blocks,
        )
    finally:
        doc_fitz.close()
        if plumber_doc is not None:
            with contextlib.suppress(Exception):
                plumber_doc.close()
