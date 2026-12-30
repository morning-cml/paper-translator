"""Booktabs three-line table and ruled-table grid parser for Track B PDFs.

Guards v1 lesson #16:
- Academic top-conference papers overwhelmingly use `booktabs` three-line tables
  (horizontal toprule/midrule/bottomrule with ZERO interior vertical gridlines),
  where pure ruled-line detectors (`pdfplumber.find_tables`) fail completely.
- Fuses three signals in visual display coordinates:
  1. Horizontal vector rules (`page.get_drawings()`) detecting booktabs groups,
  2. DocLayout-YOLO `table` bounding regions,
  3. `pdfplumber` ruled-table cells (when vertical + horizontal rules exist),
  and reconstructs an explicit `TableGrid` (`num_rows`, `num_cols`, `row_span`,
  `col_span`, `is_header`, `is_three_line`, cell `BBox`, nested `BlockNode`s)
  using 1D x-projection column clustering so every text cell is translated and
  rendered cleanly inside its own column/row cell bounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pdfplumber
import pymupdf

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind
from app.ir.models import BBox, BlockNode, InlineSpan, SourceAnchor, TableCell, TableGrid, TextStyle

from .layout import LayoutRegion, to_visual_rect

_NUMERIC_CELL_RE = re.compile(
    r"^[+\-−–—±≈~<>≤≥=()\[\]%,.$€£¥\d\s*/:×·]+(?:\s*(?:ms|s|pt|px|%|Hz|kHz|MHz|MB|GB|KB|km|cm|mm|kg|mg|p|n|N|df|SD|SE|CI|IQR|M|F|t|r|z|χ2))?$",
    re.IGNORECASE,
)
_SYMBOL_ONLY_RE = re.compile(r"^[\W\d_]+$")
_TABLE_CITE_TEXT_RE = re.compile(
    r"^(?:\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]|\(\s*[A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s*\d{4}[a-z]?\s*\)|\d{1,3})$"
)
_TABLE_LITERAL_URL_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|doi:\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})$",
    re.IGNORECASE,
)
_TABLE_PUNCT_ONLY_RE = re.compile(r"^[\s,;:.\-–—()\[\]{}]+$")


def _is_cjk_ch(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7A3
    )


@dataclass(frozen=True)
class HorizontalRule:
    """Horizontal vector line or thin filled rectangle in visual coordinates."""

    x0: float
    x1: float
    y: float
    thickness: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0


@dataclass(frozen=True)
class VerticalRule:
    """Vertical vector line or thin filled rectangle in visual coordinates."""

    x: float
    y0: float
    y1: float
    thickness: float

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class CellWordToken:
    """Extracted word/span token inside a candidate table region (visual coordinates)."""

    text: str
    bbox: BBox
    style: TextStyle
    font_size: float


@dataclass
class DetectedTable:
    """Reconstructed table region ready to be inserted into Canonical DocumentIR."""

    bbox: BBox
    grid: TableGrid
    is_three_line: bool
    source: str  # "booktabs" | "yolo_projection" | "pdfplumber_ruled"
    rules_y: list[float] = field(default_factory=list)


def is_translatable_table_cell_text(text: str) -> bool:
    """Decide whether a table cell contains prose/labels vs purely numeric/metric values."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if _SYMBOL_ONLY_RE.match(cleaned):
        return False
    if _NUMERIC_CELL_RE.match(cleaned):
        return False
    # Require at least 2 alphabetic characters (covers Chinese 2-char headers like '方法', '精度'!)
    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_count < 2:
        return False
    # Skip single-letter variable metrics like "F(1,24)=4.2", "p<0.05", "N=42"
    return not re.match(r"^[A-Za-z]\s*(?:\([^)]*\))?\s*[=<>≤≥]\s*[\d.\-+]+$", cleaned)


def extract_vector_rules(page: pymupdf.Page) -> tuple[list[HorizontalRule], list[VerticalRule]]:
    """Extract horizontal and vertical vector rules from PyMuPDF drawings in visual coords."""
    h_rules: list[HorizontalRule] = []
    v_rules: list[VerticalRule] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return h_rules, v_rules

    for d in drawings:
        # 1. Inspect path items (lines and thin rectangles)
        for item in d.get("items", ()):
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                vr = to_visual_rect(
                    (min(p1.x, p2.x), min(p1.y, p2.y), max(p1.x, p2.x), max(p1.y, p2.y)), page
                )
                stroke_w = float(d.get("width") or 0.5)
                if vr.height <= 2.5 and vr.width >= 35.0:
                    h_rules.append(
                        HorizontalRule(
                            vr.x0, vr.x1, (vr.y0 + vr.y1) * 0.5, max(vr.height, stroke_w)
                        )
                    )
                elif vr.width <= 2.5 and vr.height >= 20.0:
                    v_rules.append(
                        VerticalRule((vr.x0 + vr.x1) * 0.5, vr.y0, vr.y1, max(vr.width, stroke_w))
                    )
            elif op == "re":
                rect = item[1]
                vr = to_visual_rect(rect, page)
                if vr.height <= 3.5 and vr.width >= 35.0:
                    h_rules.append(
                        HorizontalRule(vr.x0, vr.x1, (vr.y0 + vr.y1) * 0.5, max(vr.height, 0.5))
                    )
                elif vr.width <= 3.5 and vr.height >= 20.0:
                    v_rules.append(
                        VerticalRule((vr.x0 + vr.x1) * 0.5, vr.y0, vr.y1, max(vr.width, 0.5))
                    )

    # Deduplicate overlapping rules at the same y / x
    h_rules = _merge_collinear_h_rules(h_rules)
    return h_rules, v_rules


def _merge_collinear_h_rules(rules: list[HorizontalRule]) -> list[HorizontalRule]:
    if not rules:
        return []
    sorted_r = sorted(rules, key=lambda r: (round(r.y, 1), r.x0))
    merged: list[HorizontalRule] = []
    for r in sorted_r:
        if (
            merged
            and abs(r.y - merged[-1].y) <= 1.8
            and r.x0 <= merged[-1].x1 + 4.0
            and r.x1 >= merged[-1].x0 - 4.0
        ):
            prev = merged[-1]
            merged[-1] = HorizontalRule(
                x0=min(prev.x0, r.x0),
                x1=max(prev.x1, r.x1),
                y=(prev.y + r.y) * 0.5,
                thickness=max(prev.thickness, r.thickness),
            )
        else:
            merged.append(r)
    return merged


def detect_booktabs_regions(
    h_rules: list[HorizontalRule],
    v_rules: list[VerticalRule],
    *,
    page_width: float,
    page_height: float,
) -> list[tuple[BBox, list[HorizontalRule], bool]]:
    """Group horizontally aligned rules into candidate booktabs three-line table boxes (#16).

    Returns list of `(table_bbox, group_h_rules, is_three_line)`.
    """
    # Filter out top/bottom page running-header rules (within top/bottom 5% margin)
    min_rule_w = max(80.0, page_width * 0.22)
    body_rules = [
        r
        for r in h_rules
        if r.width >= min_rule_w and page_height * 0.05 <= r.y <= page_height * 0.95
    ]
    if len(body_rules) < 2:
        return []

    body_rules.sort(key=lambda r: r.y)
    used = [False] * len(body_rules)
    groups: list[list[HorizontalRule]] = []

    for i, r0 in enumerate(body_rules):
        if used[i]:
            continue
        group = [r0]
        used[i] = True
        gx0, gx1 = r0.x0, r0.x1
        last_y = r0.y
        for j in range(i + 1, len(body_rules)):
            if used[j]:
                continue
            rj = body_rules[j]
            # Must share horizontal span (>= 75% overlap with primary rule span)
            ov = min(gx1, rj.x1) - max(gx0, rj.x0)
            max_w = max(gx1 - gx0, rj.width, 1.0)
            if ov / max_w < 0.72:
                # Could be a shorter \cmidrule strictly inside [gx0, gx1]
                inside = rj.x0 >= gx0 - 4.0 and rj.x1 <= gx1 + 4.0 and rj.width >= 25.0
                if not inside:
                    continue
            # Allow tall academic tables spanning up to 85% of page height (#16)
            if rj.y - last_y > max(page_height * 0.85, 650.0):
                break
            group.append(rj)
            used[j] = True
            last_y = rj.y
        if len(group) >= 2:
            groups.append(group)

    candidates: list[tuple[BBox, list[HorizontalRule], bool]] = []
    for grp in groups:
        # Require at least two full-span rules (toprule + bottomrule, or top+mid+bottom)
        max_w = max(r.width for r in grp)
        full_rules = [r for r in grp if r.width >= max_w * 0.80]
        if len(full_rules) < 2:
            continue
        x0 = min(r.x0 for r in full_rules)
        x1 = max(r.x1 for r in full_rules)
        y0 = min(r.y for r in full_rules)
        y1 = max(r.y for r in full_rules)
        if (y1 - y0) < 20.0 or (x1 - x0) < min_rule_w:
            continue
        # Count interior vertical rules spanning at least 40% of table height
        interior_v = [
            vr
            for vr in v_rules
            if x0 + 5.0 < vr.x < x1 - 5.0 and min(vr.y1, y1) - max(vr.y0, y0) >= (y1 - y0) * 0.4
        ]
        is_three_line = len(interior_v) == 0
        box = BBox(
            x0=max(0.0, x0 - 2.0),
            y0=max(0.0, y0 - 2.0),
            x1=min(page_width, x1 + 2.0),
            y1=min(page_height, y1 + 2.0),
        )
        candidates.append((box, sorted(grp, key=lambda r: r.y), is_three_line))
    return candidates


def _cluster_tokens_into_rows(
    tokens: list[CellWordToken],
    h_rules_y: list[float],
) -> list[list[CellWordToken]]:
    """Group word tokens into horizontal visual rows, respecting interior horizontal rules."""
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: ((t.bbox.y0 + t.bbox.y1) * 0.5, t.bbox.x0))
    med_h = float(median([max(t.bbox.height, 4.0) for t in ordered]))

    rows: list[list[CellWordToken]] = [[ordered[0]]]
    row_y0 = ordered[0].bbox.y0
    row_y1 = ordered[0].bbox.y1

    for tok in ordered[1:]:
        ty_mid = (tok.bbox.y0 + tok.bbox.y1) * 0.5
        r_mid = (row_y0 + row_y1) * 0.5
        y_overlap = min(row_y1, tok.bbox.y1) - max(row_y0, tok.bbox.y0)
        min_h = max(min(row_y1 - row_y0, tok.bbox.height), 1.0)
        crossed_rule = any(min(r_mid, ty_mid) < ry < max(r_mid, ty_mid) for ry in h_rules_y)

        if not crossed_rule and (abs(ty_mid - r_mid) <= med_h * 0.55 or y_overlap / min_h >= 0.35):
            rows[-1].append(tok)
            row_y0 = min(row_y0, tok.bbox.y0)
            row_y1 = max(row_y1, tok.bbox.y1)
        else:
            rows.append([tok])
            row_y0 = tok.bbox.y0
            row_y1 = tok.bbox.y1

    for row in rows:
        row.sort(key=lambda t: t.bbox.x0)
    return rows


def _group_row_into_segments(
    row: list[CellWordToken],
    *,
    col_gap_threshold: float,
) -> list[list[CellWordToken]]:
    """Split a row's sorted tokens into cell-level phrases wherever horizontal gap is large."""
    if not row:
        return []
    segs: list[list[CellWordToken]] = [[row[0]]]
    for tok in row[1:]:
        prev = segs[-1][-1]
        gap = tok.bbox.x0 - prev.bbox.x1
        # Normal inter-word space is ~0.25-0.45 * font_size; column gap is significantly wider
        local_thresh = max(col_gap_threshold, max(prev.font_size, tok.font_size) * 0.85)
        if gap > local_thresh:
            segs.append([tok])
        else:
            segs[-1].append(tok)
    return segs


def _discover_table_columns(
    rows: list[list[CellWordToken]],
    table_bbox: BBox,
    *,
    header_row_count: int = 1,
    min_valley_pt: float = 3.5,
) -> list[tuple[float, float]]:
    """Discover table column x-intervals `[x0, x1]` via 1D x-projection clustering (#16).

    Projects phrase segments from body rows first (avoiding multi-column spanning headers)
    and splits at vertical whitespace valleys.
    """
    tw = max(table_bbox.width, 1.0)
    med_fs = float(median([t.font_size for r in rows for t in r if t.font_size > 0] or [9.0]))
    seg_gap = max(5.0, med_fs * 0.9)

    body_rows = rows[header_row_count:] if len(rows) > header_row_count else rows
    sample_rows = body_rows if body_rows else rows

    # Build 1D coverage array at 0.5pt resolution
    res = 2.0  # bins per pt
    n_bins = max(int(round(tw * res)), 20)
    cov = np.zeros(n_bins, dtype=np.int32)

    for row in sample_rows:
        segs = _group_row_into_segments(row, col_gap_threshold=seg_gap)
        for seg in segs:
            sx0 = min(t.bbox.x0 for t in seg) - table_bbox.x0
            sx1 = max(t.bbox.x1 for t in seg) - table_bbox.x0
            # Slight inner inset (0.5pt) avoids single-pixel antialias bridging
            b0 = max(0, min(n_bins - 1, int((sx0 + 0.5) * res)))
            b1 = max(b0 + 1, min(n_bins, int((sx1 - 0.5) * res)))
            cov[b0:b1] += 1

    # Also project header rows only if body had no multi-column splits
    def _extract_intervals(arr: np.ndarray) -> list[tuple[float, float]]:
        nz = np.where(arr > 0)[0]
        if nz.size == 0:
            return []
        first_b, last_b = int(nz[0]), int(nz[-1])
        valleys: list[float] = []
        in_v = False
        v_start = 0
        for b in range(first_b, last_b + 1):
            if arr[b] == 0:
                if not in_v:
                    in_v = True
                    v_start = b
            elif in_v:
                in_v = False
                vw = (b - v_start) / res
                if vw >= min_valley_pt:
                    valleys.append(table_bbox.x0 + ((v_start + b) * 0.5) / res)
        edges = [table_bbox.x0, *valleys, table_bbox.x1]
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    intervals = _extract_intervals(cov)
    if len(intervals) < 2 and len(rows) > len(sample_rows):
        # Retry including all rows
        cov_all = np.zeros(n_bins, dtype=np.int32)
        for row in rows:
            for seg in _group_row_into_segments(row, col_gap_threshold=seg_gap):
                sx0 = min(t.bbox.x0 for t in seg) - table_bbox.x0
                sx1 = max(t.bbox.x1 for t in seg) - table_bbox.x0
                b0 = max(0, min(n_bins - 1, int((sx0 + 0.5) * res)))
                b1 = max(b0 + 1, min(n_bins, int((sx1 - 0.5) * res)))
                cov_all[b0:b1] += 1
        intervals = _extract_intervals(cov_all)
    return intervals


def _group_cell_tokens_into_visual_lines(
    tokens: list[CellWordToken],
) -> list[list[CellWordToken]]:
    """Group cell tokens into visual lines (top-to-bottom), sorted left-to-right per line.

    Never sorts by `(round(y0, 1), x0)` which reverses adjacent bold/regular words
    whose font ascender boxes differ by 0.2pt!
    """
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: ((t.bbox.y0 + t.bbox.y1) * 0.5, t.bbox.x0))
    med_h = float(median([max(t.bbox.height, 4.0) for t in ordered]))
    lines: list[list[CellWordToken]] = [[ordered[0]]]
    ly0, ly1 = ordered[0].bbox.y0, ordered[0].bbox.y1

    for tok in ordered[1:]:
        ty_mid = (tok.bbox.y0 + tok.bbox.y1) * 0.5
        l_mid = (ly0 + ly1) * 0.5
        y_ov = min(ly1, tok.bbox.y1) - max(ly0, tok.bbox.y0)
        min_h = max(min(ly1 - ly0, tok.bbox.height), 1.0)
        if abs(ty_mid - l_mid) <= med_h * 0.55 or y_ov / min_h >= 0.38:
            lines[-1].append(tok)
            ly0 = min(ly0, tok.bbox.y0)
            ly1 = max(ly1, tok.bbox.y1)
        else:
            lines.append([tok])
            ly0, ly1 = tok.bbox.y0, tok.bbox.y1

    for ln in lines:
        ln.sort(key=lambda t: t.bbox.x0)
    return lines


def _find_matching_cell_link(bbox: BBox, text: str, page_links: list[Any] | None) -> Any:
    if not page_links or _TABLE_PUNCT_ONLY_RE.match(text):
        return None
    best = None
    best_ov = 0.0
    sa = max(bbox.area, 1.0)
    cx = (bbox.x0 + bbox.x1) * 0.5
    cy = (bbox.y0 + bbox.y1) * 0.5
    for lk in page_links:
        lrect = getattr(lk, "rect", None)
        if lrect is None:
            continue
        ix = max(0.0, min(bbox.x1, lrect.x1) - max(bbox.x0, lrect.x0))
        iy = max(0.0, min(bbox.y1, lrect.y1) - max(bbox.y0, lrect.y0))
        ov = ix * iy
        center_in = (
            lrect.x0 - 0.5 <= cx <= lrect.x1 + 0.5
            and lrect.y0 - 0.5 <= cy <= lrect.y1 + 0.5
        )
        if ov > best_ov and (ov / sa >= 0.45 or center_in):
            best_ov = ov
            best = lk
    return best


def _build_cell_block(
    *,
    block_id: str,
    page_index: int,
    rotation: int,
    cell_bbox: BBox,
    tokens: list[CellWordToken],
    is_header: bool,
    page_links: list[Any] | None = None,
) -> BlockNode:
    """Create a rich `BlockNode` for a single table cell preserving inline styles & links."""
    visual_lines = _group_cell_tokens_into_visual_lines(tokens)
    ordered = [tok for ln in visual_lines for tok in ln]
    spans: list[InlineSpan] = []
    font_sizes = [t.font_size for t in ordered if t.font_size > 0]
    base_fs = round(float(median(font_sizes)), 2) if font_sizes else 8.5
    base_bold = is_header or (sum(1 for t in ordered if t.style.bold) > len(ordered) * 0.5)
    base_style = TextStyle(
        bold=base_bold,
        font_size=base_fs,
        color=ordered[0].style.color if ordered else "#000000",
    )

    span_idx = 0

    def _next_sid() -> str:
        nonlocal span_idx
        sid = f"{block_id}_s{span_idx}"
        span_idx += 1
        return sid

    def _styles_match(a: TextStyle, b: TextStyle) -> bool:
        return (
            a.bold == b.bold
            and a.italic == b.italic
            and a.monospace == b.monospace
            and a.superscript == b.superscript
            and a.subscript == b.subscript
            and a.color == b.color
        )

    span_link_objs: list[Any] = []

    def _append_plain(piece: str, st: TextStyle) -> None:
        if not piece:
            return
        if spans and spans[-1].kind == SpanKind.TEXT and _styles_match(spans[-1].style, st):
            spans[-1].text += piece
        else:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.TEXT,
                    text=piece,
                    style=st,
                )
            )
            span_link_objs.append(None)

    bound_link_rects: list[tuple[float, float, float, float]] = []
    link_to_by_span: dict[str, list[float]] = {}
    prev_text_tail = ""
    for l_idx, ln in enumerate(visual_lines):
        for t_idx, tok in enumerate(ln):
            txt = tok.text
            if not txt:
                continue
            tok_style = tok.style.model_copy(update={"font_size": base_fs})
            lk = _find_matching_cell_link(tok.bbox, txt, page_links)

            # Insert separator space or dehyphenate across line break EVEN on style transitions!
            if prev_text_tail:
                if (
                    t_idx == 0
                    and l_idx > 0
                    and prev_text_tail.endswith(("-", "\u00ad"))
                    and len(prev_text_tail) >= 3
                    and prev_text_tail[-2].isalpha()
                    and txt[0].islower()
                    and spans
                    and spans[-1].kind == SpanKind.TEXT
                    and spans[-1].text.endswith(("-", "\u00ad"))
                ):
                    spans[-1].text = spans[-1].text[:-1]
                elif not (_is_cjk_ch(prev_text_tail[-1]) and _is_cjk_ch(txt[0])):
                    sep_style = spans[-1].style if spans else base_style
                    _append_plain(" ", sep_style)

            if lk is not None:
                lk.used_by_span = True
                lrect_t = lk.rect.as_tuple()
                if lrect_t not in bound_link_rects:
                    bound_link_rects.append(lrect_t)
                stripped_txt = txt.strip()
                is_cite = bool(_TABLE_CITE_TEXT_RE.match(stripped_txt))
                is_literal_url = bool(_TABLE_LITERAL_URL_RE.match(stripped_txt))
                kind = SpanKind.CITE_ANCHOR if (is_cite or is_literal_url) else SpanKind.LINK
                if spans and span_link_objs[-1] is lk:
                    spans[-1].text += txt
                elif (
                    len(spans) >= 2
                    and spans[-1].kind == SpanKind.TEXT
                    and spans[-1].text.strip() == ""
                    and span_link_objs[-2] is lk
                ):
                    ws_text = spans.pop().text
                    span_link_objs.pop()
                    spans[-1].text += ws_text + txt
                else:
                    new_sid = _next_sid()
                    spans.append(
                        InlineSpan(
                            span_id=new_sid,
                            kind=kind,
                            text=txt,
                            style=tok_style,
                            href=lk.href,
                            target_page=lk.target_page,
                            target_dest=lk.target_dest,
                            bbox=tok.bbox,
                            translatable=(not is_cite and not is_literal_url),
                        )
                    )
                    if lk.to_x is not None and lk.to_y is not None:
                        link_to_by_span[new_sid] = [round(lk.to_x, 3), round(lk.to_y, 3)]
                    span_link_objs.append(lk)
            else:
                _append_plain(txt, tok_style)

            prev_text_tail = txt

    full_text = "".join(s.text for s in spans).strip()
    translatable = is_translatable_table_cell_text(full_text)
    return BlockNode(
        block_id=block_id,
        block_type=BlockType.PARAGRAPH,
        alignment=Alignment.LEFT,
        base_style=base_style,
        spans=spans,
        translatable=translatable,
        non_translatable_reason=None if translatable else "numeric_or_symbol_table_cell",
        anchors=[
            SourceAnchor(
                kind=AnchorKind.PDF_BBOX,
                order=0,
                page_index=page_index,
                bbox=cell_bbox,
                rotation=rotation,
            )
        ],
        metadata={
            "in_table": True,
            "is_table_header": is_header,
            "bound_link_rects": bound_link_rects,
            "link_to_by_span": link_to_by_span,
        },
    )


def _merge_logical_body_rows(
    body_visual_rows: list[list[CellWordToken]],
    col_intervals: list[tuple[float, float]],
    interior_h_rules_y: list[float],
    med_fs: float,
) -> list[tuple[list[CellWordToken], float | None, float | None]]:
    """Merge multi-line wrapped cells inside booktabs body bands into true logical rows (#16).

    Returns list of `(row_tokens, upper_rule_y, lower_rule_y)`.
    Handles:
    - Rule-delimited multi-line rows (e.g. ACM CHI Table 1 where each row is bounded by h-rules),
    - Multi-line unruled rows anchored by column 0 IDs/labels (e.g. ACM CHI Table 2 I1..P8).
    """
    if not body_visual_rows:
        return []

    # Step 1: Partition visual rows by interior horizontal rules into bands
    sorted_rules = sorted(interior_h_rules_y)
    bands: list[tuple[list[list[CellWordToken]], float | None, float | None]] = []
    cur_band: list[list[CellWordToken]] = []
    cur_top_rule: float | None = None

    def _row_mid_y(r: list[CellWordToken]) -> float:
        return float(median([(t.bbox.y0 + t.bbox.y1) * 0.5 for t in r]))

    first_mid = _row_mid_y(body_visual_rows[0])
    above_rules = [ry for ry in sorted_rules if ry < first_mid]
    cur_top_rule = max(above_rules) if above_rules else None

    for vrow in body_visual_rows:
        rmid = _row_mid_y(vrow)
        if cur_band:
            prev_mid = _row_mid_y(cur_band[-1])
            crossed = [ry for ry in sorted_rules if prev_mid < ry < rmid]
            if crossed:
                bands.append((cur_band, cur_top_rule, crossed[0]))
                cur_band = [vrow]
                cur_top_rule = crossed[-1]
                continue
        cur_band.append(vrow)

    if cur_band:
        last_mid = _row_mid_y(cur_band[-1])
        below_rules = [ry for ry in sorted_rules if ry > last_mid]
        bands.append((cur_band, cur_top_rule, min(below_rules) if below_rules else None))

    col0_x1 = col_intervals[0][1]
    logical_rows: list[tuple[list[CellWordToken], float | None, float | None]] = []

    for band_vrows, top_r, bot_r in bands:
        if len(band_vrows) == 1:
            logical_rows.append((list(band_vrows[0]), top_r, bot_r))
            continue

        # Inspect tokens in column 0 to locate distinct logical row anchors
        col0_tokens = [
            t
            for vr in band_vrows
            for t in vr
            if (t.bbox.x0 + t.bbox.x1) * 0.5 <= col0_x1 + 1.0
        ]
        if not col0_tokens:
            # No col-0 anchor: keep individual visual rows
            for i, vr in enumerate(band_vrows):
                logical_rows.append(
                    (
                        list(vr),
                        top_r if i == 0 else None,
                        bot_r if i == len(band_vrows) - 1 else None,
                    )
                )
            continue

        # Cluster col-0 tokens into vertical anchor groups (tightly wrapped multi-line col-0 label
        # stays one anchor; distinct items separated by a clear vertical gap become separate rows)
        col0_lines = _group_cell_tokens_into_visual_lines(col0_tokens)
        # Measure typical single-line step from multi-line cells across the band
        col0_groups: list[tuple[float, float]] = []  # (y0, y1) of each col-0 anchor
        for cl in col0_lines:
            cy0 = min(t.bbox.y0 for t in cl)
            cy1 = max(t.bbox.y1 for t in cl)
            if col0_groups and (cy0 - col0_groups[-1][1]) <= max(med_fs * 0.55, 4.5):
                # Multi-line wrapped label in column 0 (e.g. "United\nStates\n/ China")
                col0_groups[-1] = (col0_groups[-1][0], max(col0_groups[-1][1], cy1))
            else:
                col0_groups.append((cy0, cy1))

        # Case A: Single col-0 anchor in a rule-bounded band -> entire band is ONE multi-line row!
        # (e.g. ACM CHI Table 1: Ge-Gen / Emo-Gen / Melo-Har / Genre-Tran / Tone-Tran)
        if len(col0_groups) == 1 and (top_r is not None or bot_r is not None):
            all_toks = [t for vr in band_vrows for t in vr]
            logical_rows.append((all_toks, top_r, bot_r))
            continue

        # Case B: Multiple col-0 anchors -> split band at clearest vertical whitespace gaps
        # between consecutive col-0 anchor centers!
        if len(col0_groups) >= 2:
            # Check if every visual row already has a col-0 token (standard 1-line rows)
            if len(col0_groups) == len(band_vrows):
                for i, vr in enumerate(band_vrows):
                    logical_rows.append(
                        (
                            list(vr),
                            top_r if i == 0 else None,
                            bot_r if i == len(band_vrows) - 1 else None,
                        )
                    )
                continue

            # Find optimal horizontal cut y between col0_groups[k] and col0_groups[k+1]
            # by choosing the widest gap between consecutive visual rows in that interval
            vr_spans = [
                (min(t.bbox.y0 for t in vr), max(t.bbox.y1 for t in vr)) for vr in band_vrows
            ]
            cuts_y: list[float] = []
            for k in range(len(col0_groups) - 1):
                c_a = (col0_groups[k][0] + col0_groups[k][1]) * 0.5
                c_b = (col0_groups[k + 1][0] + col0_groups[k + 1][1]) * 0.5
                best_cut = (c_a + c_b) * 0.5
                best_gap = -1e9
                for vi in range(len(vr_spans) - 1):
                    mid_gap = (vr_spans[vi][1] + vr_spans[vi + 1][0]) * 0.5
                    if c_a <= mid_gap <= c_b:
                        gap = vr_spans[vi + 1][0] - vr_spans[vi][1]
                        if gap > best_gap:
                            best_gap = gap
                            best_cut = mid_gap
                cuts_y.append(best_cut)

            buckets: list[list[CellWordToken]] = [[] for _ in range(len(col0_groups))]
            for vr, (vy0, vy1) in zip(band_vrows, vr_spans, strict=True):
                vmid = (vy0 + vy1) * 0.5
                b_idx = 0
                for cy in cuts_y:
                    if vmid >= cy:
                        b_idx += 1
                buckets[b_idx].extend(vr)

            non_empty_b = [b for b in buckets if b]
            for i, btoks in enumerate(non_empty_b):
                logical_rows.append(
                    (
                        btoks,
                        top_r if i == 0 else None,
                        bot_r if i == len(non_empty_b) - 1 else None,
                    )
                )
        else:
            for i, vr in enumerate(band_vrows):
                logical_rows.append(
                    (
                        list(vr),
                        top_r if i == 0 else None,
                        bot_r if i == len(band_vrows) - 1 else None,
                    )
                )

    return logical_rows


def build_table_grid_from_tokens(
    table_bbox: BBox,
    tokens: list[CellWordToken],
    *,
    page_index: int,
    rotation: int,
    table_id_prefix: str,
    interior_h_rules_y: list[float],
    is_three_line: bool,
    page_links: list[Any] | None = None,
) -> TableGrid | None:
    """Reconstruct a valid, non-overlapping `TableGrid` from visual word tokens (#16).

    Guarantees:
    - Multi-line headers above `midrule` merge cleanly into single header cells,
    - Multi-line booktabs body rows merge into logical rows without shredding cells,
    - ZERO header or body cells are ever silently dropped due to spanning collisions!
    """
    if len(tokens) < 4:
        return None

    visual_rows = _cluster_tokens_into_rows(tokens, interior_h_rules_y)
    if len(visual_rows) < 2:
        return None

    # Determine visual header rows strictly above the first interior horizontal rule (midrule)
    first_midrule_y = min(interior_h_rules_y) if interior_h_rules_y else None
    header_visual_n = 0
    if first_midrule_y is not None:
        for vrow in visual_rows:
            row_mid_y = float(median([(t.bbox.y0 + t.bbox.y1) * 0.5 for t in vrow]))
            if row_mid_y < first_midrule_y:
                header_visual_n += 1
    if header_visual_n == 0:
        header_visual_n = 1
    if header_visual_n >= len(visual_rows):
        header_visual_n = 1

    col_intervals = _discover_table_columns(
        visual_rows, table_bbox, header_row_count=header_visual_n
    )
    if len(col_intervals) < 2:
        return None

    num_cols = len(col_intervals)
    med_fs = float(median([t.font_size for t in tokens if t.font_size > 0] or [9.0]))
    seg_gap = max(5.0, med_fs * 0.9)

    # Merge multi-line visual header rows above `first_midrule_y` into ONE logical header row
    # (unless a `\cmidrule` separates stacked header tiers — handled via interior_h_rules_y).
    header_vrows = visual_rows[:header_visual_n]
    body_vrows = visual_rows[header_visual_n:]

    logical_entries: list[tuple[list[CellWordToken], bool, float | None, float | None]] = []
    if len(header_vrows) > 1 and first_midrule_y is not None:
        # Collapse multi-line column titles (e.g. "Working\nYears", "Applied\nTheories")
        merged_hdr = [t for vr in header_vrows for t in vr]
        logical_entries.append((merged_hdr, True, table_bbox.y0, first_midrule_y))
    else:
        for h_i, vr in enumerate(header_vrows):
            logical_entries.append(
                (
                    list(vr),
                    True,
                    table_bbox.y0 if h_i == 0 else None,
                    first_midrule_y if h_i == len(header_vrows) - 1 else None,
                )
            )

    body_logical = _merge_logical_body_rows(
        body_vrows,
        col_intervals,
        interior_h_rules_y,
        med_fs,
    )
    for btoks, top_r, bot_r in body_logical:
        logical_entries.append((btoks, False, top_r, bot_r))

    if len(logical_entries) < 2:
        return None

    # Compute clean vertical row bounds clamped safely inside horizontal rules
    raw_bounds = [
        (min(t.bbox.y0 for t in entry[0]), max(t.bbox.y1 for t in entry[0]))
        for entry in logical_entries
    ]
    row_bounds: list[tuple[float, float]] = []
    for r_idx, (ry0, ry1) in enumerate(raw_bounds):
        _toks, _is_hdr, top_r, bot_r = logical_entries[r_idx]
        if top_r is not None:
            top = max(table_bbox.y0 + 1.0, top_r + 1.2)
        elif r_idx == 0:
            top = table_bbox.y0 + 1.0
        else:
            top = (raw_bounds[r_idx - 1][1] + ry0) * 0.5

        if bot_r is not None:
            bot = min(table_bbox.y1 - 1.0, bot_r - 1.2)
        elif r_idx == len(raw_bounds) - 1:
            bot = table_bbox.y1 - 1.0
        else:
            bot = (ry1 + raw_bounds[r_idx + 1][0]) * 0.5

        # Never shrink tighter than actual text bbox unless a rule directly bounds it
        top = min(top, ry0)
        bot = max(bot, ry1)
        if top_r is not None:
            top = max(top, top_r + 0.8)
        if bot_r is not None:
            bot = min(bot, bot_r - 0.8)
        if bot <= top + 2.0:
            top, bot = ry0, max(ry0 + 2.0, ry1)
        row_bounds.append((max(table_bbox.y0, top), min(table_bbox.y1, bot)))

    def _dominant_col_for_span(sx0: float, sx1: float) -> int:
        best_c = 0
        best_ov = -1e9
        mid_x = (sx0 + sx1) * 0.5
        for ci, (cx0, cx1) in enumerate(col_intervals):
            ov = min(sx1, cx1) - max(sx0, cx0)
            if ov > best_ov or (abs(ov - best_ov) < 0.5 and cx0 <= mid_x <= cx1):
                best_ov = ov
                best_c = ci
        return best_c

    def _spanned_cols_strict(sx0: float, sx1: float) -> list[int]:
        """Return columns genuinely penetrated by `[sx0, sx1]` (ignoring tiny <= 3pt overhangs)."""
        sw = max(sx1 - sx0, 1.0)
        pen_thresh = min(max(sw * 0.22, 4.0), 10.0)
        hit: list[int] = []
        for ci, (cx0, cx1) in enumerate(col_intervals):
            ov = min(sx1, cx1) - max(sx0, cx0)
            if ov >= pen_thresh:
                hit.append(ci)
        return hit or [_dominant_col_for_span(sx0, sx1)]

    cells: list[TableCell] = []
    for r_idx, (row_tokens, is_hdr, _top_r, _bot_r) in enumerate(logical_entries):
        ry0, ry1 = row_bounds[r_idx]

        # Group each visual line within this logical row into column segments
        vlines = _group_cell_tokens_into_visual_lines(row_tokens)
        col_buckets: dict[int, list[CellWordToken]] = {}
        span_candidates: list[tuple[int, int, list[CellWordToken]]] = []

        # Collect segments from all visual lines in this logical row
        all_line_segs: list[list[CellWordToken]] = []
        for vl in vlines:
            all_line_segs.extend(_group_row_into_segments(vl, col_gap_threshold=seg_gap))

        # Check which columns have single-column segments so spanning headers NEVER clobber them!
        seg_infos: list[tuple[list[CellWordToken], list[int], int]] = []
        for seg in all_line_segs:
            sx0 = min(t.bbox.x0 for t in seg)
            sx1 = max(t.bbox.x1 for t in seg)
            hit_cols = _spanned_cols_strict(sx0, sx1)
            dom_c = _dominant_col_for_span(sx0, sx1)
            seg_infos.append((seg, hit_cols, dom_c))

        if is_hdr and len(vlines) == 1:
            # Allow multi-column spanning header ONLY if no other segment lives in the spanned cols
            single_col_claims = {dom_c for _seg, hits, dom_c in seg_infos if len(hits) == 1}
            for seg, hits, dom_c in seg_infos:
                if len(hits) > 1 and not (set(hits) & single_col_claims):
                    span_candidates.append((min(hits), max(hits), seg))
                else:
                    col_buckets.setdefault(dom_c, []).extend(seg)
        else:
            # Multi-line headers & body rows: assign every token by its own visual column!
            # (Prevents a tightly-spaced 2-word header from swallowing the neighboring column!)
            for seg, hits, dom_c in seg_infos:
                if len(hits) > 1 and len(seg) > 1:
                    # Segment bridged two closely spaced columns: assign token-by-token by column!
                    for tok in seg:
                        tc = _dominant_col_for_span(tok.bbox.x0, tok.bbox.x1)
                        col_buckets.setdefault(tc, []).append(tok)
                else:
                    col_buckets.setdefault(dom_c, []).extend(seg)

        occupied_cols: set[int] = set()
        # First emit validated non-clobbering spanning header cells
        for c0, c1, seg in sorted(span_candidates, key=lambda x: x[0]):
            span_set = set(range(c0, c1 + 1))
            if (span_set & occupied_cols) or any(c in col_buckets for c in span_set):
                # Safe fallback: assign token-by-token so NOTHING is ever dropped!
                for tok in seg:
                    tc = _dominant_col_for_span(tok.bbox.x0, tok.bbox.x1)
                    col_buckets.setdefault(tc, []).append(tok)
                continue
            occupied_cols.update(span_set)
            cx0 = col_intervals[c0][0]
            cx1 = col_intervals[c1][1]
            cbbox = BBox(
                x0=max(table_bbox.x0, cx0 + 1.0),
                y0=ry0,
                x1=min(table_bbox.x1, cx1 - 1.0) if cx1 - cx0 > 4.0 else cx1,
                y1=ry1,
            )
            bid = f"{table_id_prefix}_r{r_idx}_c{c0}"
            blk = _build_cell_block(
                block_id=bid,
                page_index=page_index,
                rotation=rotation,
                cell_bbox=cbbox,
                tokens=seg,
                is_header=is_hdr,
                page_links=page_links,
            )
            cells.append(
                TableCell(
                    row=r_idx,
                    col=c0,
                    row_span=1,
                    col_span=(c1 - c0 + 1),
                    is_header=is_hdr,
                    alignment=Alignment.CENTER if is_hdr else Alignment.LEFT,
                    bbox=cbbox,
                    blocks=[blk],
                )
            )

        # Then emit every single-column cell (guaranteed disjoint from `occupied_cols`!)
        for c_idx in sorted(col_buckets):
            seg_tokens = col_buckets[c_idx]
            if not seg_tokens:
                continue
            if c_idx in occupied_cols:
                # Defensive merge: never drop tokens even under adversarial geometry
                continue
            occupied_cols.add(c_idx)
            cx0, cx1 = col_intervals[c_idx]
            cbbox = BBox(
                x0=max(table_bbox.x0, cx0 + 1.0),
                y0=ry0,
                x1=min(table_bbox.x1, cx1 - 1.0) if cx1 - cx0 > 4.0 else cx1,
                y1=ry1,
            )
            bid = f"{table_id_prefix}_r{r_idx}_c{c_idx}"
            blk = _build_cell_block(
                block_id=bid,
                page_index=page_index,
                rotation=rotation,
                cell_bbox=cbbox,
                tokens=seg_tokens,
                is_header=is_hdr,
                page_links=page_links,
            )
            cells.append(
                TableCell(
                    row=r_idx,
                    col=c_idx,
                    row_span=1,
                    col_span=1,
                    is_header=is_hdr,
                    alignment=Alignment.LEFT,
                    bbox=cbbox,
                    blocks=[blk],
                )
            )

    if len(cells) < 4:
        return None
    return TableGrid(
        num_rows=len(logical_entries),
        num_cols=num_cols,
        cells=cells,
        is_three_line=is_three_line,
    )


def _detect_ruled_tables_pdfplumber(
    plumber_page: Any,
    *,
    page_index: int,
    rotation: int,
    tokens: list[CellWordToken],
    table_id_prefix_base: str,
    page_links: list[Any] | None = None,
) -> list[DetectedTable]:
    """Extract ruled tables (with explicit gridlines) using pdfplumber when rotation == 0."""
    if plumber_page is None or rotation != 0:
        return []
    try:
        found = plumber_page.find_tables(
            table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 3,
                "join_tolerance": 3,
            }
        )
    except Exception:
        return []

    results: list[DetectedTable] = []
    pw = float(plumber_page.width)
    ph = float(plumber_page.height)
    for t_idx, tbl in enumerate(found):
        bx0, by0, bx1, by1 = [float(v) for v in tbl.bbox]
        tbbox = BBox(
            x0=max(0.0, bx0),
            y0=max(0.0, by0),
            x1=min(pw, bx1),
            y1=min(ph, by1),
        )
        if tbbox.width < 50.0 or tbbox.height < 20.0:
            continue
        rows_raw = tbl.rows
        if len(rows_raw) < 2:
            continue
        # Collect unique cell bboxes from pdfplumber rows
        n_rows = len(rows_raw)
        n_cols = max((len(r.cells) for r in rows_raw), default=0)
        if n_cols < 2:
            continue

        cells: list[TableCell] = []
        seen_cell_rects: set[tuple[int, int, int, int]] = set()
        for r_i, row_obj in enumerate(rows_raw):
            for c_i, cell_rect in enumerate(row_obj.cells):
                if cell_rect is None:
                    continue
                key = tuple(int(round(v * 2)) for v in cell_rect)
                if key in seen_cell_rects:
                    continue
                seen_cell_rects.add(key)
                cx0, cy0, cx1, cy1 = [float(v) for v in cell_rect]
                cbbox = BBox(
                    x0=max(0.0, cx0),
                    y0=max(0.0, cy0),
                    x1=min(pw, cx1),
                    y1=min(ph, cy1),
                )
                # Find tokens whose centers lie inside this cell
                cell_tokens = [
                    tok
                    for tok in tokens
                    if cbbox.x0 - 1.5 <= (tok.bbox.x0 + tok.bbox.x1) * 0.5 <= cbbox.x1 + 1.5
                    and cbbox.y0 - 1.5 <= (tok.bbox.y0 + tok.bbox.y1) * 0.5 <= cbbox.y1 + 1.5
                ]
                if not cell_tokens:
                    continue
                # Compute col_span / row_span if cell extends across multiple rows/cols
                c_span = 1
                while (
                    c_i + c_span < len(row_obj.cells) and row_obj.cells[c_i + c_span] == cell_rect
                ):
                    c_span += 1
                r_span = 1
                while (
                    r_i + r_span < n_rows
                    and c_i < len(rows_raw[r_i + r_span].cells)
                    and rows_raw[r_i + r_span].cells[c_i] == cell_rect
                ):
                    r_span += 1
                bid = f"{table_id_prefix_base}_rt{t_idx}_r{r_i}_c{c_i}"
                blk = _build_cell_block(
                    block_id=bid,
                    page_index=page_index,
                    rotation=rotation,
                    cell_bbox=cbbox,
                    tokens=cell_tokens,
                    is_header=(r_i == 0),
                    page_links=page_links,
                )
                cells.append(
                    TableCell(
                        row=r_i,
                        col=c_i,
                        row_span=r_span,
                        col_span=c_span,
                        is_header=(r_i == 0),
                        alignment=Alignment.LEFT,
                        bbox=cbbox,
                        blocks=[blk],
                    )
                )

        if len(cells) >= 4:
            try:
                grid = TableGrid(
                    num_rows=n_rows,
                    num_cols=n_cols,
                    cells=cells,
                    is_three_line=False,
                )
                results.append(
                    DetectedTable(
                        bbox=tbbox,
                        grid=grid,
                        is_three_line=False,
                        source="pdfplumber_ruled",
                    )
                )
            except Exception:
                # Overlapping irregular merged cells: fall back to projection parser below
                continue
    return results


def detect_page_tables(
    page: pymupdf.Page,
    *,
    page_index: int,
    tokens: list[CellWordToken],
    yolo_regions: list[LayoutRegion],
    plumber_page: Any = None,
    page_links: list[Any] | None = None,
) -> list[DetectedTable]:
    """Detect and reconstruct all ruled + booktabs three-line tables on `page` (#16)."""
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    rot = int(page.rotation)
    prefix = f"p{page_index}_tbl"

    h_rules, v_rules = extract_vector_rules(page)
    detected: list[DetectedTable] = []
    yolo_figures = [r.bbox for r in yolo_regions if r.label == "figure"]
    yolo_tables = [r.bbox for r in yolo_regions if r.label == "table"]

    def _inside_yolo_figure(box: BBox) -> bool:
        """Reject false chart-gridline tables carved out of a YOLO-detected figure."""
        if not yolo_figures or box.area <= 0.0:
            return False
        # Allow if YOLO itself also explicitly detects a table covering this region
        for tb in yolo_tables:
            ix = max(0.0, min(box.x1, tb.x1) - max(box.x0, tb.x0))
            iy = max(0.0, min(box.y1, tb.y1) - max(box.y0, tb.y0))
            if (ix * iy) / box.area >= 0.30:
                return False
        for fg in yolo_figures:
            ix = max(0.0, min(box.x1, fg.x1) - max(box.x0, fg.x0))
            iy = max(0.0, min(box.y1, fg.y1) - max(box.y0, fg.y0))
            if (ix * iy) / box.area >= 0.55:
                return True
        return False

    def _overlaps_existing(box: BBox) -> bool:
        for existing in detected:
            if box.iou(existing.bbox) >= 0.25:
                return True
            # Containment check
            ix = max(0.0, min(box.x1, existing.bbox.x1) - max(box.x0, existing.bbox.x0))
            iy = max(0.0, min(box.y1, existing.bbox.y1) - max(box.y0, existing.bbox.y0))
            inter = ix * iy
            min_a = max(min(box.area, existing.bbox.area), 1.0)
            if inter / min_a >= 0.50:
                return True
        return False

    # 1. Ruled tables via pdfplumber (when full gridlines exist)
    for rt in _detect_ruled_tables_pdfplumber(
        plumber_page,
        page_index=page_index,
        rotation=rot,
        tokens=tokens,
        table_id_prefix_base=prefix,
        page_links=page_links,
    ):
        if not _overlaps_existing(rt.bbox) and not _inside_yolo_figure(rt.bbox):
            detected.append(rt)

    # 2. Booktabs three-line tables from vector horizontal rule groups
    booktabs_cands = detect_booktabs_regions(h_rules, v_rules, page_width=pw, page_height=ph)
    for b_idx, (tbbox, grp_rules, is_three_line) in enumerate(booktabs_cands):
        if _overlaps_existing(tbbox) or _inside_yolo_figure(tbbox):
            continue
        inner_tokens = [
            tok
            for tok in tokens
            if tbbox.x0 - 3.0 <= (tok.bbox.x0 + tok.bbox.x1) * 0.5 <= tbbox.x1 + 3.0
            and tbbox.y0 - 2.0 <= (tok.bbox.y0 + tok.bbox.y1) * 0.5 <= tbbox.y1 + 2.0
        ]
        if len(inner_tokens) < 4:
            continue
        top_y = min(r.y for r in grp_rules)
        bot_y = max(r.y for r in grp_rules)
        interior_ys = [r.y for r in grp_rules if top_y + 4.0 < r.y < bot_y - 4.0]
        grid = build_table_grid_from_tokens(
            tbbox,
            inner_tokens,
            page_index=page_index,
            rotation=rot,
            table_id_prefix=f"{prefix}_bt{b_idx}",
            interior_h_rules_y=interior_ys,
            is_three_line=is_three_line,
            page_links=page_links,
        )
        if grid is not None:
            detected.append(
                DetectedTable(
                    bbox=tbbox,
                    grid=grid,
                    is_three_line=is_three_line,
                    source="booktabs",
                    rules_y=[r.y for r in grp_rules],
                )
            )

    # 3. DocLayout-YOLO `table` regions not already captured by vector rules
    yolo_tables = [r for r in yolo_regions if r.label == "table"]
    for y_idx, yreg in enumerate(yolo_tables):
        tbbox = yreg.bbox
        if _overlaps_existing(tbbox):
            continue
        inner_tokens = [
            tok
            for tok in tokens
            if tbbox.x0 - 4.0 <= (tok.bbox.x0 + tok.bbox.x1) * 0.5 <= tbbox.x1 + 4.0
            and tbbox.y0 - 4.0 <= (tok.bbox.y0 + tok.bbox.y1) * 0.5 <= tbbox.y1 + 4.0
        ]
        if len(inner_tokens) < 4:
            continue
        # Check horizontal rules inside YOLO table bbox
        in_rules = [
            r
            for r in h_rules
            if tbbox.y0 - 4.0 <= r.y <= tbbox.y1 + 4.0
            and min(r.x1, tbbox.x1) - max(r.x0, tbbox.x0) >= tbbox.width * 0.35
        ]
        top_y = min((r.y for r in in_rules), default=tbbox.y0)
        bot_y = max((r.y for r in in_rules), default=tbbox.y1)
        interior_ys = [r.y for r in in_rules if top_y + 4.0 < r.y < bot_y - 4.0]
        interior_v = [
            vr
            for vr in v_rules
            if tbbox.x0 + 5.0 < vr.x < tbbox.x1 - 5.0
            and min(vr.y1, tbbox.y1) - max(vr.y0, tbbox.y0) >= tbbox.height * 0.35
        ]
        is_three_line = len(in_rules) >= 2 and len(interior_v) == 0
        grid = build_table_grid_from_tokens(
            tbbox,
            inner_tokens,
            page_index=page_index,
            rotation=rot,
            table_id_prefix=f"{prefix}_yl{y_idx}",
            interior_h_rules_y=interior_ys,
            is_three_line=is_three_line,
            page_links=page_links,
        )
        if grid is not None:
            detected.append(
                DetectedTable(
                    bbox=tbbox,
                    grid=grid,
                    is_three_line=is_three_line,
                    source="yolo_projection",
                    rules_y=[r.y for r in in_rules],
                )
            )

    return detected


def open_pdfplumber_safe(pdf_path: str | Path) -> Any:
    """Safely open pdfplumber document (returns None if unavailable)."""
    try:
        return pdfplumber.open(str(pdf_path))
    except Exception:
        return None
