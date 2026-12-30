"""Rich inline PDF renderer, clean read-only formula XObject viewport, 2-pass bilingual
compositor (side-by-side / interleaved / top-bottom), and reflowable bilingual HTML.

Guards v1 regressions:
- #1, #2, #3: Clean formula viewport built ONCE and strictly read-only, expanding
  protection rects to whole intersecting source word bboxes before complement redaction
  so zero ghost text leaks into pdfplumber and formula edges are never clipped.
- #4, #5, #7: 100% same-source HarfBuzz shaping & static font rendering (zero tofu).
- #6: 2-pass link & TOC remapping across in-place and bilingual layouts (source links
  jump source-side, translated links jump translated-side, `0 <= target_page < len(doc)`).
- #10: Single-line ink height `1.12 * size` and mode-based same-level heading alignment.
- #12: CJK kinsoku strictly enforcing `len(line) > 1` and monotonic forward progress.
- #13: Obstacle avoidance with `min_w = min(min_w, box_width)`.
- #15: Cross-column multi-anchor span split at punctuation/word boundaries.
- #33: Atomic output persistence with Windows locked-file fallback (`stem (1).pdf`).
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pymupdf
from pydantic import BaseModel, Field

from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind
from app.ir.models import BBox, BlockNode, DocumentIR, InlineSpan, SourceAnchor, TextStyle

from .fonts import FontFallbackEngine, get_default_font_engine
from .layout import clamp_visual_rect, named_dest_to_visual_point, to_unrotated_rect

BilingualLayout = Literal["side_by_side", "interleaved", "top_bottom"]

# CJK + Latin kinsoku sets (#12)
_NO_LINE_START = frozenset(".,;:!?)]}。，、；：？！）》」』】〉〕］｝…—·’”")
_NO_LINE_END = frozenset("([{（《「『【〈〔［｛‘“")

_TOKEN_SPLIT_RE = re.compile(
    r"(\s+|[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF]+(?:['\-][A-Za-z0-9\u00C0-\u024F\u0400-\u04FF]+)*|.)"
)


class PdfRenderOptions(BaseModel):
    """Rendering controls for Track B PDF output."""

    target_lang: str = "zh"
    line_spacing: float = Field(default=1.26, ge=1.05, le=2.0)
    min_font_size: float = Field(default=5.2, ge=4.0, le=12.0)
    min_font_scale: float = Field(default=0.60, ge=0.35, le=1.0)
    allow_vertical_expansion_pt: float = Field(default=10.0, ge=0.0, le=40.0)
    harmonize_heading_sizes: bool = True
    subset_fonts: bool = True


class PdfRenderReport(BaseModel):
    """Structured diagnostics returned by PDF rendering (never swallows errors, #2)."""

    output_path: str
    pages_rendered: int = 0
    rendered_page_indices: list[int] = Field(default_factory=list)
    blocks_rendered: int = 0
    table_cells_rendered: int = 0
    formulas_stamped: int = 0
    links_reanchored: int = 0
    links_preserved: int = 0
    toc_entries_written: int = 0
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Atomic File Persistence with Locked-File Fallback (#33)
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    """Atomically write bytes via same-dir `.part` + `os.replace`, with locked-file fallback."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.replace(tmp, target)
            return target
        except PermissionError:
            # Windows PDF viewer holding target open: save as `stem (1).ext`, `stem (2).ext`, ...
            for n in range(1, 100):
                alt = target.with_name(f"{target.stem} ({n}){target.suffix}")
                try:
                    os.replace(tmp, alt)
                    return alt
                except PermissionError:
                    continue
            raise
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_save_fitz_doc(doc: pymupdf.Document, path: str | Path) -> Path:
    """Atomically save a PyMuPDF document with deflate/garbage cleanup & locked-file fallback."""
    raw = doc.tobytes(garbage=3, deflate=True)
    return atomic_write_bytes(path, raw)


# ---------------------------------------------------------------------------
# Clean Read-Only Formula XObject Viewport Builder (#1, #2, #3)
# ---------------------------------------------------------------------------


def _subtract_rects_2d(
    canvas: pymupdf.Rect,
    holes: list[pymupdf.Rect],
) -> list[pymupdf.Rect]:
    """Compute exact non-overlapping complement rectangles of `holes` within `canvas`."""
    pieces: list[pymupdf.Rect] = [pymupdf.Rect(canvas)]
    for hole in holes:
        h = hole & canvas
        if h.is_empty or h.width <= 0.1 or h.height <= 0.1:
            continue
        next_pieces: list[pymupdf.Rect] = []
        for p in pieces:
            inter = p & h
            if inter.is_empty or inter.width <= 0.05 or inter.height <= 0.05:
                next_pieces.append(p)
                continue
            # Split `p` into up to 4 non-overlapping rectangles around `inter`
            if inter.y0 > p.y0 + 0.1:
                next_pieces.append(pymupdf.Rect(p.x0, p.y0, p.x1, inter.y0))
            if inter.y1 < p.y1 - 0.1:
                next_pieces.append(pymupdf.Rect(p.x0, inter.y1, p.x1, p.y1))
            if inter.x0 > p.x0 + 0.1:
                next_pieces.append(pymupdf.Rect(p.x0, inter.y0, inter.x0, inter.y1))
            if inter.x1 < p.x1 - 0.1:
                next_pieces.append(pymupdf.Rect(inter.x1, inter.y0, p.x1, inter.y1))
        pieces = next_pieces
    return [r for r in pieces if r.width > 0.2 and r.height > 0.2]


def _build_clean_formula_viewport_doc(
    source_pdf_path: Path,
    formulas_by_page: dict[int, list[BBox]],
) -> tuple[pymupdf.Document | None, dict[tuple[int, int], tuple[int, pymupdf.Rect]]]:
    """Build ONE read-only clean formula viewport document BEFORE rendering any page (#1, #2, #3).

    Creates ONE dedicated single-formula page per `(pno, f_idx)` so stamping `K` formulas on
    the same output page NEVER embeds the other `K-1` formulas as scaled/out-of-bounds ghost
    text in `pdfplumber`!
    - Expands each formula protection rect to include ALL intersecting source glyph bboxes (#3)
      so redaction never clips formula edge glyphs like `(F4,314`, while keeping adjacent
      non-intersecting delimiters like `(` or `,` outside the formula cleanly redacted.
    - Computes exact complement rectangles outside that single protected zone and redacts them.
    - NEVER mutates or appends pages to the returned document afterwards (#2).
    """
    if not formulas_by_page:
        return None, {}

    src_doc = pymupdf.open(str(source_pdf_path))
    fdoc = pymupdf.open()
    # Maps (src_pno, f_idx) -> (dedicated_viewport_pno, expanded_clip_rect)
    expanded_clips: dict[tuple[int, int], tuple[int, pymupdf.Rect]] = {}

    try:
        for pno, fboxes in formulas_by_page.items():
            if pno < 0 or pno >= len(src_doc) or not fboxes:
                continue
            src_page = src_doc[pno]
            # Collect exact unrotated character bboxes from rawdict for precision glyph protection
            raw_d = src_page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_DICT)
            char_rects: list[pymupdf.Rect] = []
            for blk in raw_d.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        for ch in sp.get("chars", []):
                            if str(ch.get("c") or "").strip():
                                cr = pymupdf.Rect(ch["bbox"])
                                if cr.width > 0.1 and cr.height > 0.1:
                                    char_rects.append(cr)

            for f_idx, fbox in enumerate(fboxes):
                u_rect = to_unrotated_rect(fbox, src_page)
                # V1 lesson #3: expand to encompass every genuinely intersecting source glyph
                # on the SAME formula line (protecting edge glyphs like `(F4,314`), while
                # strictly rejecting subscripts/ascenders bleeding from neighboring lines!
                expanded = pymupdf.Rect(u_rect)
                for cr in char_rects:
                    cy = (cr.y0 + cr.y1) * 0.5
                    if cy < u_rect.y0 or cy > u_rect.y1:
                        continue
                    inter = u_rect & cr
                    if (
                        not inter.is_empty
                        and inter.width > min(0.20 * cr.width, 0.5)
                        and inter.height >= 0.55 * cr.height
                    ):
                        expanded |= cr
                expanded = pymupdf.Rect(
                    max(src_page.mediabox.x0, expanded.x0 - 0.15),
                    max(src_page.mediabox.y0, expanded.y0 - 0.15),
                    min(src_page.mediabox.x1, expanded.x1 + 0.15),
                    min(src_page.mediabox.y1, expanded.y1 + 0.15),
                )

                # Create a dedicated clean viewport page holding ONLY this single formula!
                vp_pno = len(fdoc)
                fdoc.insert_pdf(src_doc, from_page=pno, to_page=pno)
                vp_page = fdoc[vp_pno]
                complements = _subtract_rects_2d(vp_page.mediabox, [expanded])
                for comp in complements:
                    vp_page.add_redact_annot(comp, fill=None)
                if complements:
                    vp_page.apply_redactions(
                        images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                    )
                # Normalize viewport page rotation to 0 so unrotated `expanded` clip maps
                # identically onto rotated (`0/90/180/270`) destination pages!
                if vp_page.rotation != 0:
                    vp_page.set_rotation(0)
                expanded_clips[(pno, f_idx)] = (vp_pno, expanded)
    finally:
        src_doc.close()

    if len(fdoc) == 0:
        fdoc.close()
        return None, {}
    return fdoc, expanded_clips


# ---------------------------------------------------------------------------
# Rich Inline Tokenization, Kinsoku Line-Breaking & Obstacle Avoidance
# ---------------------------------------------------------------------------


@dataclass
class _LayoutToken:
    text: str
    style: TextStyle
    width: float
    kind: SpanKind
    span_id: str
    is_space: bool = False
    is_formula: bool = False
    formula_src_page: int | None = None
    formula_src_bbox: BBox | None = None
    formula_clip_key: tuple[int, int] | None = None
    formula_height: float = 0.0
    href: str | None = None
    target_page: int | None = None
    target_dest: str | None = None
    target_to: tuple[float, float] | None = None


@dataclass
class _PlacedLine:
    y_top: float
    baseline_y: float
    x_start: float
    avail_width: float
    tokens: list[_LayoutToken]
    used_width: float


def _hex_to_rgb01(color_hex: str | None) -> tuple[float, float, float]:
    if not color_hex or not color_hex.startswith("#") or len(color_hex) != 7:
        return (0.0, 0.0, 0.0)
    try:
        r = int(color_hex[1:3], 16) / 255.0
        g = int(color_hex[3:5], 16) / 255.0
        b = int(color_hex[5:7], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _tokenize_spans(
    spans: list[InlineSpan],
    *,
    font_size: float,
    target_lang: str,
    font_engine: FontFallbackEngine,
    base_style: TextStyle,
    formula_key_lookup: dict[str, tuple[int, int]] | None = None,
    link_to_lookup: dict[str, tuple[float, float]] | None = None,
    page_index: int = 0,
) -> list[_LayoutToken]:
    """Convert rich `InlineSpan`s into HarfBuzz-measured tokens for line-breaking."""
    tokens: list[_LayoutToken] = []
    lookup = formula_key_lookup or {}
    to_lookup = link_to_lookup or {}

    for sp in spans:
        eff_style = sp.style.model_copy(
            update={
                "font_size": font_size
                * (0.72 if (sp.style.superscript or sp.style.subscript) else 1.0),
                "color": sp.style.color or base_style.color or "#000000",
            }
        )
        eff_fs = float(eff_style.font_size or font_size)

        if sp.kind == SpanKind.INLINE_MATH and sp.bbox is not None:
            # Scale inline formula gently with font size while preserving aspect ratio
            src_w = max(sp.bbox.width, 4.0)
            src_h = max(sp.bbox.height, 4.0)
            base_fs = float(base_style.font_size or font_size or 10.0)
            scale = min(1.05, max(0.65, font_size / max(base_fs, 1.0)))
            fw = src_w * scale
            fh = min(src_h * scale, font_size * 1.65)
            tokens.append(
                _LayoutToken(
                    text=sp.text or "",
                    style=eff_style,
                    width=fw,
                    kind=SpanKind.INLINE_MATH,
                    span_id=sp.span_id,
                    is_formula=True,
                    formula_src_page=page_index,
                    formula_src_bbox=sp.bbox,
                    formula_clip_key=lookup.get(sp.span_id),
                    formula_height=fh,
                )
            )
            continue

        text = sp.text or ""
        if not text:
            continue

        # Keep short citations & links atomic if short, else word-tokenizable
        if sp.kind == SpanKind.CITE_ANCHOR and len(text) <= 16:
            w = font_engine.measure_text(
                text, font_size=eff_fs, target_lang=target_lang, style=eff_style
            )
            tokens.append(
                _LayoutToken(
                    text=text,
                    style=eff_style,
                    width=w,
                    kind=sp.kind,
                    span_id=sp.span_id,
                    href=sp.href,
                    target_page=sp.target_page,
                    target_dest=sp.target_dest,
                    target_to=to_lookup.get(sp.span_id),
                )
            )
            continue

        for raw_tok in _TOKEN_SPLIT_RE.findall(text):
            if not raw_tok:
                continue
            is_sp = raw_tok.isspace()
            piece = " " if is_sp else raw_tok
            w = font_engine.measure_text(
                piece, font_size=eff_fs, target_lang=target_lang, style=eff_style
            )
            tokens.append(
                _LayoutToken(
                    text=piece,
                    style=eff_style,
                    width=w,
                    kind=sp.kind,
                    span_id=sp.span_id,
                    is_space=is_sp,
                    href=sp.href,
                    target_page=sp.target_page,
                    target_dest=sp.target_dest,
                    target_to=to_lookup.get(sp.span_id),
                )
            )
    return tokens


def _available_x_segment_for_band(
    box: BBox,
    y_top: float,
    y_bot: float,
    obstacles: list[BBox],
    *,
    font_size: float,
) -> tuple[float, float]:
    """Compute widest unobstructed horizontal span `[x0, x1]` inside `box` for `[y_top, y_bot]`.

    V1 lesson #13: strictly clamps `min_w = min(min_w, box.width)` so narrow columns or
    table cells never get dropped as "too narrow".
    """
    box_w = max(box.width, 1.0)
    min_w = min(max(font_size * 2.0, 16.0), box_w * 0.85)

    # Start with single segment [box.x0, box.x1] and subtract overlapping obstacles
    segs: list[tuple[float, float]] = [(box.x0, box.x1)]
    for obs in obstacles:
        # Ignore obstacles enclosing `box` (e.g. a table container around its own cell)
        if (
            obs.x0 <= box.x0 + 1.0
            and obs.x1 >= box.x1 - 1.0
            and obs.y0 <= box.y0 + 1.0
            and obs.y1 >= box.y1 - 1.0
        ):
            continue
        if obs.y1 <= y_top + 0.5 or obs.y0 >= y_bot - 0.5:
            continue
        if obs.x1 <= box.x0 + 0.5 or obs.x0 >= box.x1 - 0.5:
            continue
        # Only avoid obstacles that partially intrude (leave at least min_w somewhere)
        next_segs: list[tuple[float, float]] = []
        ox0 = obs.x0 - 2.0
        ox1 = obs.x1 + 2.0
        for s0, s1 in segs:
            if ox1 <= s0 or ox0 >= s1:
                next_segs.append((s0, s1))
            else:
                if ox0 > s0:
                    next_segs.append((s0, ox0))
                if ox1 < s1:
                    next_segs.append((ox1, s1))
        segs = next_segs

    valid = [(s0, s1) for s0, s1 in segs if (s1 - s0) >= min_w]
    if valid:
        return max(valid, key=lambda seg: seg[1] - seg[0])
    # Fallback: NEVER drop content (#13) — return the block's full horizontal span
    return (box.x0, box.x1)


def _split_oversized_token(
    tok: _LayoutToken,
    max_width: float,
    *,
    target_lang: str,
    font_engine: FontFallbackEngine,
) -> tuple[_LayoutToken, _LayoutToken | None]:
    """Split a single token wider than `max_width` at character boundary for monotonic progress."""
    if tok.is_formula or len(tok.text) <= 1:
        return tok, None
    eff_fs = float(tok.style.font_size or 10.0)
    cut = 1
    acc_w = font_engine.measure_text(
        tok.text[:1], font_size=eff_fs, target_lang=target_lang, style=tok.style
    )
    for i in range(2, len(tok.text)):
        w_i = font_engine.measure_text(
            tok.text[:i], font_size=eff_fs, target_lang=target_lang, style=tok.style
        )
        if w_i <= max_width:
            cut = i
            acc_w = w_i
        else:
            break
    head = _LayoutToken(
        text=tok.text[:cut],
        style=tok.style,
        width=acc_w,
        kind=tok.kind,
        span_id=tok.span_id,
        href=tok.href,
        target_page=tok.target_page,
        target_dest=tok.target_dest,
        target_to=tok.target_to,
    )
    rem_text = tok.text[cut:]
    tail = _LayoutToken(
        text=rem_text,
        style=tok.style,
        width=font_engine.measure_text(
            rem_text, font_size=eff_fs, target_lang=target_lang, style=tok.style
        ),
        kind=tok.kind,
        span_id=tok.span_id,
        href=tok.href,
        target_page=tok.target_page,
        target_dest=tok.target_dest,
        target_to=tok.target_to,
    )
    return head, tail


def layout_tokens_into_box(
    tokens: list[_LayoutToken],
    box: BBox,
    *,
    font_size: float,
    line_spacing: float,
    target_lang: str,
    font_engine: FontFallbackEngine,
    obstacles: list[BBox],
) -> tuple[list[_PlacedLine], float]:
    """Wrap measured tokens into lines inside `box` with kinsoku (#12) & obstacle avoidance (#13).

    Returns `(placed_lines, total_required_height)` where the last/single line uses its
    ink height `1.12 * font_size` rather than full leading (#10).
    """
    if not tokens:
        return [], 0.0

    line_h = font_size * line_spacing
    ink_h = font_size * 1.12  # V1 lesson #10: single-line / last-line ink height!
    ascent = font_size * 0.88

    queue: list[_LayoutToken] = list(tokens)
    idx = 0
    lines: list[_PlacedLine] = []
    cur_y = box.y0
    max_iters = len(queue) * 6 + 64
    iters = 0

    while idx < len(queue):
        iters += 1
        if iters > max_iters:
            # Safety guard: monotonic progress guarantees this is unreachable,
            # but never spin forever under any degenerate input.
            break

        # Skip leading spaces on wrapped lines
        while idx < len(queue) and queue[idx].is_space:
            idx += 1
        if idx >= len(queue):
            break

        seg_x0, seg_x1 = _available_x_segment_for_band(
            box, cur_y, cur_y + ink_h, obstacles, font_size=font_size
        )
        avail_w = max(seg_x1 - seg_x0, 4.0)

        line_toks: list[_LayoutToken] = []
        used_w = 0.0
        start_idx = idx

        while idx < len(queue):
            tok = queue[idx]
            if tok.is_space and not line_toks:
                idx += 1
                continue

            if used_w + tok.width <= avail_w + 0.25:
                line_toks.append(tok)
                used_w += tok.width
                idx += 1
                continue

            # Token does not fit on current line
            if not line_toks:
                # Line is empty: split oversized word or place atom for monotonic progress (#12)
                if not tok.is_formula and len(tok.text) > 1:
                    head, tail = _split_oversized_token(
                        tok, avail_w, target_lang=target_lang, font_engine=font_engine
                    )
                    line_toks.append(head)
                    used_w += head.width
                    if tail is not None:
                        queue[idx] = tail
                    else:
                        idx += 1
                else:
                    line_toks.append(tok)
                    used_w += tok.width
                    idx += 1
                break

            # Kinsoku line-start guard: closing punctuation cannot start the next line.
            # Prefer gentle squeeze (burasage); otherwise push the preceding token down
            # together with the punctuation (oidashi) while guaranteeing len(line_toks) >= 1!
            if not tok.is_formula and len(tok.text) == 1 and tok.text in _NO_LINE_START:
                if (used_w + tok.width) <= avail_w + font_size * 0.60:
                    line_toks.append(tok)
                    used_w += tok.width
                    idx += 1
                elif (
                    len(line_toks) > 1
                    and not line_toks[-1].is_formula
                    and not line_toks[-1].is_space
                    and not (len(line_toks[-1].text) == 1 and line_toks[-1].text in _NO_LINE_START)
                ):
                    popped = line_toks.pop()
                    used_w = max(0.0, used_w - popped.width)
                    idx -= 1
            break

        # Strip trailing whitespace
        while line_toks and line_toks[-1].is_space:
            popped = line_toks.pop()
            used_w = max(0.0, used_w - popped.width)

        # Kinsoku line-end guard (#12): NEVER pop if len(line_toks) <= 1!
        if (
            len(line_toks) > 1
            and idx < len(queue)
            and not line_toks[-1].is_formula
            and len(line_toks[-1].text) == 1
            and line_toks[-1].text in _NO_LINE_END
        ):
            popped = line_toks.pop()
            used_w = max(0.0, used_w - popped.width)
            idx -= 1
            # Also drop any trailing space exposed before the popped open bracket
            while len(line_toks) > 1 and line_toks[-1].is_space:
                sp_pop = line_toks.pop()
                used_w = max(0.0, used_w - sp_pop.width)

        # Guarantee strict forward progress on every single iteration (#12)
        if idx <= start_idx and not line_toks:
            line_toks.append(queue[start_idx])
            used_w = queue[start_idx].width
            idx = start_idx + 1

        lines.append(
            _PlacedLine(
                y_top=cur_y,
                baseline_y=cur_y + ascent,
                x_start=seg_x0,
                avail_width=avail_w,
                tokens=line_toks,
                used_width=used_w,
            )
        )
        cur_y += line_h

    total_h = ((len(lines) - 1) * line_h + ink_h) if lines else 0.0
    return lines, total_h


def fit_spans_in_box(
    spans: list[InlineSpan],
    box: BBox,
    *,
    base_style: TextStyle,
    target_lang: str,
    font_engine: FontFallbackEngine,
    obstacles: list[BBox],
    options: PdfRenderOptions,
    formula_key_lookup: dict[str, tuple[int, int]] | None = None,
    link_to_lookup: dict[str, tuple[float, float]] | None = None,
    page_index: int = 0,
    max_height: float | None = None,
    preferred_font_size: float | None = None,
    line_spacing_override: float | None = None,
) -> tuple[float, list[_PlacedLine]]:
    """Find largest font size `<= preferred_font_size` fitting `max_height` (#10)."""
    start_fs = float(preferred_font_size or base_style.font_size or 10.0)
    floor_fs = max(options.min_font_size, start_fs * options.min_font_scale)
    target_h = float(max_height if max_height is not None else box.height)
    eff_ls = float(
        line_spacing_override if line_spacing_override is not None else options.line_spacing
    )
    # Single-line ink height allowance prevents bbox rounding from shrinking single-line headings
    tol_h = target_h + 1.0

    best_fs = start_fs
    best_lines: list[_PlacedLine] = []
    best_req_h = 1e9

    fs = start_fs
    cur_ls = eff_ls
    emergency_floor = max(4.5, min(floor_fs, options.min_font_size - 0.7))
    for _step in range(22):
        toks = _tokenize_spans(
            spans,
            font_size=fs,
            target_lang=target_lang,
            font_engine=font_engine,
            base_style=base_style,
            formula_key_lookup=formula_key_lookup,
            link_to_lookup=link_to_lookup,
            page_index=page_index,
        )
        lines, req_h = layout_tokens_into_box(
            toks,
            box,
            font_size=fs,
            line_spacing=cur_ls,
            target_lang=target_lang,
            font_engine=font_engine,
            obstacles=obstacles,
        )
        best_fs = fs
        best_lines = lines
        best_req_h = req_h
        if req_h <= tol_h:
            break
        if fs <= floor_fs + 0.05:
            # Before accepting vertical overflow onto the next block, tighten line spacing
            # gently down to 1.12 and allow one controlled micro-shrink step.
            if cur_ls > 1.13:
                cur_ls = max(1.12, round(cur_ls - 0.08, 3))
                continue
            if fs > emergency_floor + 0.05:
                fs = max(emergency_floor, round(fs * 0.90, 2))
                continue
            break
        # Proportional shrink step (faster than linear -0.5pt and never overshoots wildly)
        ratio = max(0.75, min(0.94, (target_h / max(req_h, 1.0)) ** 0.55))
        fs = max(floor_fs, round(fs * ratio, 2))

    _ = best_req_h
    return best_fs, best_lines


# ---------------------------------------------------------------------------
# Multi-Anchor Cross-Column Span Splitting (#15)
# ---------------------------------------------------------------------------


def split_spans_for_anchors(
    spans: list[InlineSpan],
    anchors: list[SourceAnchor],
    weights: list[float] | None = None,
) -> list[list[InlineSpan]]:
    """Split translated spans across multi-anchor blocks at punctuation/word boundaries (#15).

    Never splits inside a Latin word and never splits inside atomic math/cite/link spans.
    """
    n = len(anchors)
    if n <= 1:
        return [spans]

    if weights and len(weights) == n and sum(weights) > 0:
        w_norm = [w / sum(weights) for w in weights]
    else:
        areas = [max(a.bbox.area if a.bbox else 1.0, 1.0) for a in anchors]
        total_a = sum(areas)
        w_norm = [a / total_a for a in areas]

    # Flatten into atomic splittable pieces preserving span metadata
    atoms: list[tuple[InlineSpan, int]] = []  # (piece_span, char_len)
    for sp in spans:
        if sp.kind != SpanKind.TEXT or not sp.text:
            atoms.append((sp, max(len(sp.text), 4)))
            continue
        # Tokenize text into word/space/CJK atoms so we NEVER split inside an English word!
        parts = _TOKEN_SPLIT_RE.findall(sp.text)
        for p_idx, part in enumerate(parts):
            atoms.append(
                (
                    sp.model_copy(update={"span_id": f"{sp.span_id}_p{p_idx}", "text": part}),
                    len(part),
                )
            )

    total_len = sum(cl for _, cl in atoms)
    if total_len == 0:
        return [spans] + [[] for _ in range(n - 1)]

    # Pick cut indices near cumulative target weights, preferring sentence/clause/space boundaries
    cum_targets: list[float] = []
    acc = 0.0
    for w in w_norm[:-1]:
        acc += w * total_len
        cum_targets.append(acc)

    def _boundary_bonus(atom_text: str) -> float:
        t = atom_text.strip()
        if t in {".", "!", "?", "。", "！", "？"}:
            return 3.0
        if t in {",", ";", ":", "，", "；", "："}:
            return 2.0
        if atom_text.isspace():
            return 1.5
        if len(atom_text) == 1 and ord(atom_text) >= 0x3000:
            return 1.0
        return 0.0

    cuts: list[int] = [0]
    for target_pos in cum_targets:
        start_c = cuts[-1]
        best_idx = min(len(atoms), max(start_c + 1, len(atoms) - 1))
        best_score = -1e18
        running = sum(cl for _, cl in atoms[:start_c])
        window = max(12.0, total_len * 0.14)
        for i in range(start_c + 1, len(atoms)):
            running += atoms[i - 1][1]
            dist = abs(running - target_pos)
            if dist <= window:
                bonus = _boundary_bonus(atoms[i - 1][0].text)
                score = bonus * 10.0 - dist
                if score > best_score:
                    best_score = score
                    best_idx = i
            elif running > target_pos + window and best_score > -1e17:
                break
        if best_score <= -1e17:
            # Nearest atom boundary without window
            running = sum(cl for _, cl in atoms[:start_c])
            best_d = 1e18
            for i in range(start_c + 1, len(atoms)):
                running += atoms[i - 1][1]
                d = abs(running - target_pos)
                if d < best_d:
                    best_d = d
                    best_idx = i
        cuts.append(best_idx)
    cuts.append(len(atoms))

    # Re-coalesce adjacent TEXT atoms per chunk cleanly
    chunks: list[list[InlineSpan]] = []
    for ci in range(n):
        seg_atoms = [a[0] for a in atoms[cuts[ci] : cuts[ci + 1]]]
        coalesced: list[InlineSpan] = []
        for piece in seg_atoms:
            if (
                coalesced
                and coalesced[-1].kind == SpanKind.TEXT
                and piece.kind == SpanKind.TEXT
                and coalesced[-1].style == piece.style
            ):
                coalesced[-1].text += piece.text
            else:
                coalesced.append(piece.model_copy(deep=True))
        if coalesced and coalesced[0].kind == SpanKind.TEXT:
            coalesced[0].text = coalesced[0].text.lstrip()
        if coalesced and coalesced[-1].kind == SpanKind.TEXT:
            coalesced[-1].text = coalesced[-1].text.rstrip()
        chunks.append(coalesced)
    return chunks


# ---------------------------------------------------------------------------
# In-Place Translated PDF Renderer
# ---------------------------------------------------------------------------


@dataclass
class _RenderTask:
    block: BlockNode
    anchor: SourceAnchor
    anchor_idx: int
    spans: list[InlineSpan]
    bbox: BBox
    line_rects: list[BBox]
    bg_rgb: tuple[float, float, float]
    max_height: float
    is_table_cell: bool = False
    layout_bbox: BBox | None = None
    fitted_fs: float = 10.0
    placed_lines: list[_PlacedLine] = field(default_factory=list)


def _draw_placed_lines_on_page(
    page: pymupdf.Page,
    *,
    shape: pymupdf.Shape,
    lines: list[_PlacedLine],
    alignment: Alignment,
    target_lang: str,
    font_engine: FontFallbackEngine,
    registered_fonts: set[str],
    formula_doc: pymupdf.Document | None,
    formula_clips: dict[tuple[int, int], tuple[int, pymupdf.Rect]],
    warnings: list[str],
) -> tuple[int, list[tuple[BBox, _LayoutToken]]]:
    """Draw rich inline lines onto batched `shape` (rotation-aware) and return hits."""
    rot = int(page.rotation)
    derot = page.derotation_matrix
    formulas_stamped = 0
    link_hits: list[tuple[BBox, _LayoutToken]] = []

    for l_idx, pl in enumerate(lines):
        if not pl.tokens:
            continue
        is_last = l_idx == len(lines) - 1
        slack = max(0.0, pl.avail_width - pl.used_width)

        x_cursor = pl.x_start
        extra_per_gap = 0.0
        if alignment == Alignment.CENTER:
            x_cursor += slack * 0.5
        elif alignment == Alignment.RIGHT:
            x_cursor += slack
        elif alignment == Alignment.JUSTIFY and not is_last and slack > 0.5:
            space_toks = [t for t in pl.tokens if t.is_space]
            if space_toks and slack <= pl.avail_width * 0.25:
                extra_per_gap = slack / len(space_toks)

        # Coalesce contiguous runs sharing (alias, eff_fs, y_base, rgb) when no justify gap
        batched_runs: list[list[Any]] = []  # [x, y, alias, fs, rgb, parts, end_x]

        def _flush_batched_runs(runs_buf: list[list[Any]] = batched_runs) -> None:
            for rx, ry, alias, fs, rgb, parts, _end_x in runs_buf:
                pt = pymupdf.Point(rx, ry)
                if rot != 0:
                    pt = pt * derot
                try:
                    shape.insert_text(
                        pt,
                        "".join(parts),
                        fontname=alias,
                        fontsize=fs,
                        color=rgb,
                        rotate=rot,
                    )
                except Exception as exc:
                    warnings.append(
                        f"insert_text failed on page {page.number}: "
                        f"{type(exc).__name__}: {exc}"
                    )
            runs_buf.clear()

        for tok in pl.tokens:
            if tok.is_space:
                if extra_per_gap == 0.0 and batched_runs:
                    eff_fs = float(tok.style.font_size or 10.0)
                    runs_sp = font_engine.itemize_and_shape(
                        tok.text, font_size=eff_fs, target_lang=target_lang, style=tok.style
                    )
                    if (
                        len(runs_sp) == 1
                        and runs_sp[0].face.register_on_page(page, registered_fonts)
                        == batched_runs[-1][2]
                        and abs(batched_runs[-1][3] - eff_fs) < 1e-4
                        and abs(batched_runs[-1][6] - x_cursor) < 0.05
                    ):
                        batched_runs[-1][5].append(runs_sp[0].text)
                        x_cursor += runs_sp[0].width
                        batched_runs[-1][6] = x_cursor
                        continue
                x_cursor += tok.width + extra_per_gap
                continue

            if tok.is_formula:
                _flush_batched_runs()
                fh = max(tok.formula_height, 6.0)
                fw = max(tok.width, 4.0)
                fy0 = pl.baseline_y - fh * 0.80
                fy1 = fy0 + fh
                vis_target = BBox(x0=x_cursor, y0=fy0, x1=x_cursor + fw, y1=fy1)
                if (
                    formula_doc is not None
                    and tok.formula_clip_key is not None
                    and tok.formula_clip_key in formula_clips
                ):
                    try:
                        vp_pno, clip_rect = formula_clips[tok.formula_clip_key]
                        dst_rect = to_unrotated_rect(vis_target, page)
                        page.show_pdf_page(
                            dst_rect,
                            formula_doc,
                            vp_pno,
                            clip=clip_rect,
                            rotate=0,
                            keep_proportion=True,
                        )
                        formulas_stamped += 1
                    except Exception as exc:
                        warnings.append(
                            f"Formula XObject stamp failed on page {page.number} "
                            f"span {tok.span_id}: {type(exc).__name__}: {exc}"
                        )
                elif tok.text:
                    # Fallback text draw if viewport missing
                    eff_fs = float(tok.style.font_size or 9.0)
                    runs = font_engine.itemize_and_shape(
                        tok.text, font_size=eff_fs, target_lang=target_lang, style=tok.style
                    )
                    rx = x_cursor
                    for run in runs:
                        fname = run.face.register_on_page(page, registered_fonts)
                        pt = pymupdf.Point(rx, pl.baseline_y)
                        if rot != 0:
                            pt = pt * derot
                        shape.insert_text(
                            pt,
                            run.text,
                            fontname=fname,
                            fontsize=eff_fs,
                            color=_hex_to_rgb01(tok.style.color),
                            rotate=rot,
                        )
                        rx += run.width
                x_cursor += fw
                continue

            eff_fs = float(tok.style.font_size or 10.0)
            y_base = pl.baseline_y
            if tok.style.superscript:
                y_base -= eff_fs * 0.35
            elif tok.style.subscript:
                y_base += eff_fs * 0.22

            runs = font_engine.itemize_and_shape(
                tok.text, font_size=eff_fs, target_lang=target_lang, style=tok.style
            )
            rgb = _hex_to_rgb01(tok.style.color)
            tok_start_x = x_cursor

            for run in runs:
                fname = run.face.register_on_page(page, registered_fonts)
                if (
                    batched_runs
                    and batched_runs[-1][2] == fname
                    and abs(batched_runs[-1][3] - eff_fs) < 1e-4
                    and abs(batched_runs[-1][1] - y_base) < 1e-4
                    and batched_runs[-1][4] == rgb
                    and abs(batched_runs[-1][6] - x_cursor) < 0.05
                ):
                    batched_runs[-1][5].append(run.text)
                    x_cursor += run.width
                    batched_runs[-1][6] = x_cursor
                else:
                    batched_runs.append(
                        [x_cursor, y_base, fname, eff_fs, rgb, [run.text], x_cursor + run.width]
                    )
                    x_cursor += run.width

            # Underline / strikethrough decoration (rotation-aware)
            if tok.style.underline or tok.style.strikethrough:
                ly = (y_base + eff_fs * 0.12) if tok.style.underline else (y_base - eff_fs * 0.30)
                p1 = pymupdf.Point(tok_start_x, ly)
                p2 = pymupdf.Point(x_cursor, ly)
                if rot != 0:
                    p1 = p1 * derot
                    p2 = p2 * derot
                shape.draw_line(p1, p2)
                shape.finish(color=rgb, width=max(0.45, eff_fs * 0.055))

            # Record rendered bounding box of linked/cited tokens for precise hyperlink re-anchoring
            if tok.kind in {SpanKind.CITE_ANCHOR, SpanKind.LINK} and (
                tok.href is not None or tok.target_page is not None or tok.target_dest is not None
            ):
                lbox = BBox(
                    x0=tok_start_x,
                    y0=max(0.0, y_base - eff_fs * 0.90),
                    x1=max(tok_start_x + 1.0, x_cursor),
                    y1=y_base + eff_fs * 0.22,
                )
                link_hits.append((lbox, tok))

        _flush_batched_runs()

    return formulas_stamped, link_hits


def _clean_and_apply_toc(
    doc: pymupdf.Document,
    source_toc: list[list[Any]],
    page_mapper: dict[int, int] | None = None,
) -> int:
    """Filter/remap TOC bookmarks guaranteeing `1 <= page <= len(doc)` and valid hierarchy (#6)."""
    total = len(doc)
    if total == 0 or not source_toc:
        return 0
    cleaned: list[list[Any]] = []
    prev_level = 0
    for entry in source_toc:
        if len(entry) < 3:
            continue
        lvl = max(1, int(entry[0]))
        title = str(entry[1] or "").strip() or "Section"
        p1 = int(entry[2])
        if p1 < 1:
            continue
        if page_mapper is not None:
            mapped_0 = page_mapper.get(p1 - 1)
            if mapped_0 is None:
                continue
            target_p1 = mapped_0 + 1
        else:
            target_p1 = p1
        if not (1 <= target_p1 <= total):
            continue
        # PyMuPDF requires first TOC entry level == 1 and level increases by at most +1
        if not cleaned:
            lvl = 1
        elif lvl > prev_level + 1:
            lvl = prev_level + 1
        cleaned.append([lvl, title, target_p1])
        prev_level = lvl

    if cleaned:
        doc.set_toc(cleaned)
    return len(cleaned)


def _render_pdf_pages_core(
    doc_ir: DocumentIR,
    source_pdf_path: str | Path,
    output_pdf_path: str | Path,
    *,
    existing_translated_pdf_path: str | Path | None = None,
    only_pages: Sequence[int] | None = None,
    options: PdfRenderOptions | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> PdfRenderReport:
    """Core PDF renderer for full-document render and fast single-page partial writeback."""
    opts = options or PdfRenderOptions(target_lang=doc_ir.metadata.target_lang)
    engine = font_engine or get_default_font_engine()
    src_path = Path(source_pdf_path).resolve()
    out_path = Path(output_pdf_path).resolve()

    warnings: list[str] = []
    page_map = {p.page_index: p for p in doc_ir.pages}

    # Determine whether partial single/multi-page re-render is possible
    target_page_set: set[int] | None = None
    existing_path: Path | None = None
    if only_pages is not None and existing_translated_pdf_path is not None:
        cand_existing = Path(existing_translated_pdf_path).resolve()
        if cand_existing.is_file():
            with pymupdf.open(str(src_path)) as _sdoc, pymupdf.open(str(cand_existing)) as _edoc:
                if len(_sdoc) == len(_edoc):
                    valid_pages = {int(p) for p in only_pages if 0 <= int(p) < len(_sdoc)}
                    if valid_pages:
                        target_page_set = valid_pages
                        existing_path = cand_existing

    # 1. Gather translatable blocks (filtered to target_page_set when doing partial writeback)
    tasks_by_page: dict[int, list[_RenderTask]] = {}
    formulas_by_page: dict[int, list[BBox]] = {}
    formula_key_lookup: dict[str, tuple[int, int]] = {}

    for blk in doc_ir.iter_all_blocks():
        if not blk.translatable or blk.translated_spans is None:
            continue
        if not blk.anchors:
            continue
        if target_page_set is not None and not any(
            anc.page_index in target_page_set for anc in blk.anchors
        ):
            continue
        # Only render blocks whose translated text is non-empty
        if not any(
            (s.text or "").strip() or s.kind == SpanKind.INLINE_MATH for s in blk.translated_spans
        ):
            continue

        # Split multi-anchor blocks cleanly (#15)
        weights = blk.metadata.get("anchor_weights")
        span_chunks = split_spans_for_anchors(blk.translated_spans, blk.anchors, weights)
        anchor_line_rects_all = blk.metadata.get("anchor_line_rects") or []
        is_tbl_cell = bool(blk.metadata.get("in_table", False))
        raw_bg = blk.metadata.get("bg_rgb")
        bg_rgb = (
            (float(raw_bg[0]), float(raw_bg[1]), float(raw_bg[2]))
            if isinstance(raw_bg, list) and len(raw_bg) == 3
            else (1.0, 1.0, 1.0)
        )

        for a_idx, anc in enumerate(blk.anchors):
            if anc.kind != AnchorKind.PDF_BBOX or anc.page_index is None or anc.bbox is None:
                continue
            pno = anc.page_index
            if target_page_set is not None and pno not in target_page_set:
                continue
            chunk_spans = span_chunks[a_idx] if a_idx < len(span_chunks) else []
            if not chunk_spans:
                continue

            # Register inline formulas using their TRUE source page (critical for cross-page
            # merged blocks whose translated formula may land on the next page's anchor!)
            math_span_pages: dict[str, int] = blk.metadata.get("math_span_pages") or {}
            for sp in chunk_spans:
                if sp.kind == SpanKind.INLINE_MATH and sp.bbox is not None:
                    src_pno = int(math_span_pages.get(sp.span_id, pno))
                    flist = formulas_by_page.setdefault(src_pno, [])
                    f_idx = len(flist)
                    flist.append(sp.bbox)
                    formula_key_lookup[sp.span_id] = (src_pno, f_idx)

            lrects: list[BBox] = []
            if a_idx < len(anchor_line_rects_all):
                for lr in anchor_line_rects_all[a_idx]:
                    if len(lr) == 4:
                        lrects.append(BBox(x0=lr[0], y0=lr[1], x1=lr[2], y1=lr[3]))
            if not lrects:
                lrects = [anc.bbox]

            tasks_by_page.setdefault(pno, []).append(
                _RenderTask(
                    block=blk,
                    anchor=anc,
                    anchor_idx=a_idx,
                    spans=chunk_spans,
                    bbox=anc.bbox,
                    line_rects=lrects,
                    bg_rgb=bg_rgb,
                    max_height=anc.bbox.height,
                    is_table_cell=is_tbl_cell,
                )
            )

    # Pre-index anchor bboxes per page ONCE in O(blocks) for 100+ page scalability
    top_block_boxes_by_page: dict[int, list[tuple[str, BBox]]] = {}
    for blk in doc_ir.blocks:
        for anc in blk.anchors:
            if anc.page_index is not None and anc.bbox is not None:
                top_block_boxes_by_page.setdefault(anc.page_index, []).append(
                    (blk.block_id, anc.bbox)
                )

    all_nontable_boxes_by_page: dict[int, list[tuple[str, BBox]]] = {}
    for blk_k in doc_ir.iter_all_blocks():
        if blk_k.block_type == BlockType.TABLE:
            continue
        for anc_k in blk_k.anchors:
            if anc_k.page_index is not None and anc_k.bbox is not None:
                all_nontable_boxes_by_page.setdefault(anc_k.page_index, []).append(
                    (blk_k.block_id, anc_k.bbox)
                )

    # 2. Compute safe vertical expansion allowance per task (strictly preventing overlap
    # even when tight PDF line bboxes overlap by 1-3pt across adjacent paragraphs!)
    for pno, ptasks in tasks_by_page.items():
        pnode = page_map.get(pno)
        page_h = pnode.height if pnode else 792.0
        obs_boxes = [
            BBox(x0=o[0], y0=o[1], x1=o[2], y1=o[3])
            for o in (pnode.metadata.get("obstacles", []) if pnode else [])
        ]
        # Gather ALL blocks' anchor bboxes on this page tagged with owner block_id
        all_page_items: list[tuple[str | None, BBox]] = [(None, ob) for ob in obs_boxes]
        all_page_items.extend(top_block_boxes_by_page.get(pno, ()))

        for t in ptasks:
            if t.is_table_cell:
                t.max_height = max(6.0, t.bbox.height)
                t.layout_bbox = t.bbox
                continue

            # Expand narrow single-line left-aligned boxes (headings, short footnotes like
            # `∗Corresponding Author`, short single-line captions/paragraphs) to their column
            # right edge when strictly unobstructed so they never wrap & crush to ~5pt!
            layout_box = t.bbox
            if (
                t.block.block_type
                in {BlockType.HEADING, BlockType.PARAGRAPH, BlockType.FOOTNOTE, BlockType.CAPTION}
                and t.block.alignment == Alignment.LEFT
                and len(t.line_rects) == 1
            ):
                col_x1 = t.block.metadata.get("column_x1")
                if isinstance(col_x1, (int, float)) and float(col_x1) > t.bbox.x1 + 4.0:
                    safe_x1 = float(col_x1)
                    for owner_id, ob in all_page_items:
                        if owner_id == t.block.block_id and ob.iou(t.bbox) > 0.85:
                            continue
                        # Horizontally to our right and vertically overlapping our line?
                        if (
                            ob.x0 >= t.bbox.x1 - 2.0
                            and min(ob.y1, t.bbox.y1) - max(ob.y0, t.bbox.y0) > 1.0
                        ):
                            safe_x1 = min(safe_x1, ob.x0 - 4.0)
                    if safe_x1 > t.bbox.x1 + 4.0:
                        layout_box = BBox(
                            x0=t.bbox.x0, y0=t.bbox.y0, x1=safe_x1, y1=t.bbox.y1
                        )
            t.layout_bbox = layout_box

            limit_y = min(page_h - 12.0, t.bbox.y1 + opts.allow_vertical_expansion_pt)
            t_mid_y = (t.bbox.y0 + t.bbox.y1) * 0.5
            has_tight_neighbor = False
            for owner_id, ob in all_page_items:
                if owner_id == t.block.block_id and ob.iou(t.bbox) > 0.85:
                    continue
                # Horizontally overlaps?
                if min(ob.x1, layout_box.x1) - max(ob.x0, layout_box.x0) <= 2.0:
                    continue
                ob_mid_y = (ob.y0 + ob.y1) * 0.5
                # True lower neighbor: starts below our top, extends below our bottom,
                # and its vertical midpoint lies strictly below ours — catches tight PDFs
                # where ob.y0 slightly overlaps t.bbox.y1 by 1-3pt!
                if ob.y0 >= t.bbox.y0 + 2.0 and ob.y1 > t.bbox.y1 + 1.0 and ob_mid_y > t_mid_y:
                    clearance = ob.y0 - 1.5
                    if ob.y0 <= t.bbox.y1 + 2.5:
                        has_tight_neighbor = True
                    limit_y = min(limit_y, clearance)
            if has_tight_neighbor:
                # Tightly packed neighbor below: NEVER expand into it; cap strictly above ob.y0
                t.max_height = max(min(t.bbox.height, 8.0), limit_y - t.bbox.y0)
            else:
                t.max_height = max(t.bbox.height, limit_y - t.bbox.y0)

    # 3. Pass A layout sizing + Same-Level Heading Mode Harmonization (#10)
    heading_sizes_by_level: dict[int, list[float]] = {}
    for pno, ptasks in tasks_by_page.items():
        pnode = page_map.get(pno)
        obs_boxes = [
            BBox(x0=o[0], y0=o[1], x1=o[2], y1=o[3])
            for o in (pnode.metadata.get("obstacles", []) if pnode else [])
        ]
        for t in ptasks:
            eff_obs = [] if t.is_table_cell else obs_boxes
            src_ls = t.block.metadata.get("source_line_spacing")
            raw_to_map = t.block.metadata.get("link_to_by_span") or {}
            link_to_lookup = {
                sid: (float(pt[0]), float(pt[1]))
                for sid, pt in raw_to_map.items()
                if isinstance(pt, (list, tuple)) and len(pt) >= 2
            }
            fs, lines = fit_spans_in_box(
                t.spans,
                t.layout_bbox or t.bbox,
                base_style=t.block.base_style,
                target_lang=opts.target_lang,
                font_engine=engine,
                obstacles=eff_obs,
                options=opts,
                formula_key_lookup=formula_key_lookup,
                link_to_lookup=link_to_lookup,
                page_index=pno,
                max_height=t.max_height,
                line_spacing_override=float(src_ls) if isinstance(src_ls, (int, float)) else None,
            )
            t.fitted_fs = fs
            t.placed_lines = lines
            if t.block.block_type == BlockType.HEADING and t.block.heading_level is not None:
                heading_sizes_by_level.setdefault(t.block.heading_level, []).append(
                    round(fs * 2.0) / 2.0
                )

    if opts.harmonize_heading_sizes and heading_sizes_by_level:
        mode_by_level: dict[int, float] = {
            lvl: Counter(sizes).most_common(1)[0][0]
            for lvl, sizes in heading_sizes_by_level.items()
            if sizes
        }
        for pno, ptasks in tasks_by_page.items():
            pnode = page_map.get(pno)
            obs_boxes = [
                BBox(x0=o[0], y0=o[1], x1=o[2], y1=o[3])
                for o in (pnode.metadata.get("obstacles", []) if pnode else [])
            ]
            for t in ptasks:
                if t.block.block_type != BlockType.HEADING or t.block.heading_level is None:
                    continue
                target_mode = mode_by_level.get(t.block.heading_level)
                if target_mode is not None and abs(t.fitted_fs - target_mode) >= 0.4:
                    raw_to_map = t.block.metadata.get("link_to_by_span") or {}
                    link_to_lookup = {
                        sid: (float(pt[0]), float(pt[1]))
                        for sid, pt in raw_to_map.items()
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2
                    }
                    fs, lines = fit_spans_in_box(
                        t.spans,
                        t.layout_bbox or t.bbox,
                        base_style=t.block.base_style,
                        target_lang=opts.target_lang,
                        font_engine=engine,
                        obstacles=obs_boxes,
                        options=opts,
                        formula_key_lookup=formula_key_lookup,
                        link_to_lookup=link_to_lookup,
                        page_index=pno,
                        max_height=t.max_height,
                        preferred_font_size=target_mode,
                    )
                    t.fitted_fs = fs
                    t.placed_lines = lines

    # 4. Build Clean Formula Viewport Doc ONCE (strictly read-only afterwards, #1, #2, #3)
    formula_doc, formula_clips = _build_clean_formula_viewport_doc(src_path, formulas_by_page)

    # 5. Open output document, redact replaced regions, draw rich inline text, re-anchor links!
    is_partial = target_page_set is not None and existing_path is not None
    out_doc = pymupdf.open(str(existing_path if is_partial else src_path))
    src_doc_for_replace: pymupdf.Document | None = (
        pymupdf.open(str(src_path)) if is_partial else None
    )
    blocks_rendered = 0
    cells_rendered = 0
    formulas_stamped = 0
    links_reanchored = 0
    links_preserved = 0
    toc_written = 0

    try:
        total_pages = len(out_doc)
        pages_to_render = (
            sorted(target_page_set) if is_partial and target_page_set else list(range(total_pages))
        )

        # For partial page replacement, preserve cross-page LINK_GOTO targets pointing into
        # replaced pages from untouched pages (#6) and preserve TOC bookmarks.
        incoming_links_to_refresh: list[tuple[int, dict[str, Any]]] = []
        saved_toc = (
            out_doc.get_toc(simple=True)
            if is_partial
            else (doc_ir.metadata.extra.get("source_toc") or out_doc.get_toc(simple=True))
        )
        if is_partial and src_doc_for_replace is not None and target_page_set is not None:
            for other_pno in range(total_pages):
                if other_pno in target_page_set:
                    continue
                opage = out_doc[other_pno]
                for lk in opage.get_links():
                    if lk.get("kind") == pymupdf.LINK_GOTO and lk.get("page") in target_page_set:
                        incoming_links_to_refresh.append((other_pno, dict(lk)))
            # Replace ONLY the affected pages with clean copies from `source_pdf_path`
            for pno in pages_to_render:
                out_doc.insert_pdf(
                    src_doc_for_replace,
                    from_page=pno,
                    to_page=pno,
                    start_at=pno,
                )
                out_doc.delete_page(pno + 1)

        resolved_names = (
            src_doc_for_replace.resolve_names()
            if src_doc_for_replace is not None
            else out_doc.resolve_names()
        )

        for pno in pages_to_render:
            page = out_doc[pno]
            ptasks = tasks_by_page.get(pno, [])
            pnode = page_map.get(pno)

            # Snapshot existing links on page BEFORE redactions so untouched links stay intact
            existing_links = list(page.get_links())
            redacted_vis_boxes: list[BBox] = []

            if ptasks:
                # Collect bboxes of untouched (non-rendered) blocks on this page so redaction
                # boxes of tightly adjacent translated blocks NEVER graze and erase characters
                # from preserved URLs/equations/headers (v1 lesson #3)!
                rendered_bids = {t.block.block_id for t in ptasks}
                kept_vis_boxes = [
                    kbox
                    for kbid, kbox in all_nontable_boxes_by_page.get(pno, ())
                    if kbid not in rendered_bids
                ]

                # On native PDFs, use `fill=None` so original text is removed cleanly WITHOUT
                # painting opaque white over booktabs horizontal rules, shaded table headers,
                # or colored callout boxes! Only scanned raster pages need `fill=t.bg_rgb`.
                is_scanned = bool(pnode and pnode.is_scanned)
                for t in ptasks:
                    redact_fill = t.bg_rgb if is_scanned else None
                    if t.is_table_cell:
                        # Redact slightly inset inside cell box so borders/rules remain untouched
                        pad_box = BBox(
                            x0=t.bbox.x0 + 0.5,
                            y0=t.bbox.y0 + 0.5,
                            x1=max(t.bbox.x0 + 1.0, t.bbox.x1 - 0.5),
                            y1=max(t.bbox.y0 + 1.0, t.bbox.y1 - 0.5),
                        )
                        redacted_vis_boxes.append(pad_box)
                        page.add_redact_annot(
                            to_unrotated_rect(pad_box, page), fill=redact_fill
                        )
                    else:
                        for lr in t.line_rects:
                            # Expand by 0.4pt to clear ascenders/descenders cleanly, then clamp
                            # strictly clear of any tightly adjacent kept (untranslated) block!
                            ey0 = max(0.0, lr.y0 - 0.4)
                            ey1 = min(float(page.rect.height), lr.y1 + 0.4)
                            ex0 = max(0.0, lr.x0 - 0.4)
                            ex1 = min(float(page.rect.width), lr.x1 + 0.4)
                            lr_mid_y = (lr.y0 + lr.y1) * 0.5
                            for kb in kept_vis_boxes:
                                if min(ex1, kb.x1) - max(ex0, kb.x0) <= 0.5:
                                    continue
                                kb_mid_y = (kb.y0 + kb.y1) * 0.5
                                if kb_mid_y > lr_mid_y and ey1 >= kb.y0 - 0.25:
                                    ey1 = min(ey1, max(lr.y0 + lr.height * 0.45, kb.y0 - 0.3))
                                elif kb_mid_y < lr_mid_y and ey0 <= kb.y1 + 0.25:
                                    ey0 = max(ey0, min(lr.y1 - lr.height * 0.45, kb.y1 + 0.3))
                            if ey1 <= ey0 + 0.5:
                                ey0, ey1 = lr.y0, max(lr.y0 + 1.0, lr.y1)
                            exp = BBox(x0=ex0, y0=ey0, x1=ex1, y1=ey1)
                            redacted_vis_boxes.append(exp)
                            page.add_redact_annot(to_unrotated_rect(exp, page), fill=redact_fill)

                # On scanned pages, fill background raster inside redacted box; on native PDFs,
                # preserve images & vector rules (booktabs rules & figures remain intact)!
                page.apply_redactions(
                    images=(
                        pymupdf.PDF_REDACT_IMAGE_PIXELS
                        if is_scanned
                        else pymupdf.PDF_REDACT_IMAGE_NONE
                    ),
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                )

                # Draw rich inline text using ONE batched Shape per page (eliminates O(N^2)
                # PyMuPDF wrap_contents / ll_pdf_count_q_balance overhead on dense pages!)
                registered_fonts: set[str] = set()
                page_shape = page.new_shape()
                new_link_hits: list[tuple[str, BBox, _LayoutToken]] = []
                bound_source_link_boxes: list[BBox] = []
                for t in ptasks:
                    # Collect exact source rects of links bound to this rendered block/cell
                    lrects_map = t.block.metadata.get("bound_link_rects_by_page") or {}
                    for lr_t in lrects_map.get(str(pno), ()):
                        if len(lr_t) == 4:
                            bound_source_link_boxes.append(
                                BBox(x0=lr_t[0], y0=lr_t[1], x1=lr_t[2], y1=lr_t[3])
                            )
                    for lr_t in t.block.metadata.get("bound_link_rects") or ():
                        if len(lr_t) == 4:
                            bound_source_link_boxes.append(
                                BBox(x0=lr_t[0], y0=lr_t[1], x1=lr_t[2], y1=lr_t[3])
                            )

                    f_cnt, hits = _draw_placed_lines_on_page(
                        page,
                        shape=page_shape,
                        lines=t.placed_lines,
                        alignment=t.block.alignment,
                        target_lang=opts.target_lang,
                        font_engine=engine,
                        registered_fonts=registered_fonts,
                        formula_doc=formula_doc,
                        formula_clips=formula_clips,
                        warnings=warnings,
                    )
                    formulas_stamped += f_cnt
                    for hbox, htok in hits:
                        new_link_hits.append((f"{t.block.block_id}::{htok.span_id}", hbox, htok))
                    if t.is_table_cell:
                        cells_rendered += 1
                    else:
                        blocks_rendered += 1
                page_shape.commit(overlay=True)

                # Re-anchor hyperlinks on translated spans + preserve untouched links (#6)
                # Remove old links inside redacted regions OR explicitly re-anchored by a task
                for old_lk in existing_links:
                    old_from = old_lk.get("from")
                    if old_from is None:
                        continue
                    # PyMuPDF `page.get_links()` returns `from` ALREADY in visual coords!
                    old_vis = clamp_visual_rect(old_from, page)
                    cx = (old_vis.x0 + old_vis.x1) * 0.5
                    cy = (old_vis.y0 + old_vis.y1) * 0.5
                    old_area = max(old_vis.area, 1.0)
                    inside_redacted = any(
                        (rb.x0 - 1.0 <= cx <= rb.x1 + 1.0 and rb.y0 - 1.0 <= cy <= rb.y1 + 1.0)
                        or (
                            max(0.0, min(rb.x1, old_vis.x1) - max(rb.x0, old_vis.x0))
                            * max(0.0, min(rb.y1, old_vis.y1) - max(rb.y0, old_vis.y0))
                            / old_area
                            >= 0.30
                        )
                        for rb in redacted_vis_boxes
                    )
                    was_reanchored = any(
                        old_vis.iou(sb) >= 0.35 for sb in bound_source_link_boxes
                    )
                    if inside_redacted or was_reanchored:
                        with contextlib.suppress(Exception):
                            page.delete_link(old_lk)
                    else:
                        links_preserved += 1

                # Step 1: Coalesce adjacent tokens on the SAME visual line sharing the same span
                line_grouped_hits: list[tuple[str, BBox, _LayoutToken]] = []
                for owner_key, hbox, htok in new_link_hits:
                    same_line_same_span = (
                        bool(line_grouped_hits)
                        and abs(line_grouped_hits[-1][1].y0 - hbox.y0) <= 3.0
                        and (hbox.x0 - line_grouped_hits[-1][1].x1) <= 6.0
                        and line_grouped_hits[-1][0] == owner_key
                    )
                    if same_line_same_span:
                        prev_k, prev_b, prev_t = line_grouped_hits[-1]
                        line_grouped_hits[-1] = (
                            prev_k,
                            BBox(
                                x0=min(prev_b.x0, hbox.x0),
                                y0=min(prev_b.y0, hbox.y0),
                                x1=max(prev_b.x1, hbox.x1),
                                y1=max(prev_b.y1, hbox.y1),
                            ),
                            prev_t,
                        )
                    else:
                        line_grouped_hits.append((owner_key, hbox, htok))

                # Step 2: Collapse multi-line wrapped segments of the SAME `(block_id, span_id)`
                # into ONE single PDF Link annotation with `/QuadPoints` so wrapped links never
                # inflate link counts > 1.0 while remaining 100% clickable on every line!
                merged_span_links: list[tuple[list[BBox], _LayoutToken]] = []
                owner_to_idx: dict[str, int] = {}
                for owner_key, lbox, ltok in line_grouped_hits:
                    if owner_key in owner_to_idx:
                        merged_span_links[owner_to_idx[owner_key]][0].append(lbox)
                    else:
                        owner_to_idx[owner_key] = len(merged_span_links)
                        merged_span_links.append(([lbox], ltok))

                has_multiline = any(len(rlist) >= 2 for rlist, _ in merged_span_links)
                seen_link_xrefs: set[int] = set()
                if has_multiline:
                    page = out_doc.reload_page(page)
                    seen_link_xrefs = {
                        int(lk["xref"]) for lk in page.get_links() if lk.get("xref") is not None
                    }

                for rlist, ltok in merged_span_links:
                    union_vis = BBox(
                        x0=min(r.x0 for r in rlist),
                        y0=min(r.y0 for r in rlist),
                        x1=max(r.x1 for r in rlist),
                        y1=max(r.y1 for r in rlist),
                    )
                    unrot_from = to_unrotated_rect(union_vis, page)
                    lk_dict: dict[str, Any] | None = None
                    if ltok.href:
                        lk_dict = {"kind": pymupdf.LINK_URI, "from": unrot_from, "uri": ltok.href}
                    elif ltok.target_page is not None and 0 <= ltok.target_page < total_pages:
                        lk_dict = {
                            "kind": pymupdf.LINK_GOTO,
                            "from": unrot_from,
                            "page": ltok.target_page,
                        }
                        if ltok.target_to is not None:
                            t_pg = out_doc[ltok.target_page]
                            t_pt = pymupdf.Point(ltok.target_to[0], ltok.target_to[1])
                            if t_pg.rotation != 0:
                                t_pt = t_pt * t_pg.derotation_matrix
                            lk_dict["to"] = t_pt
                    elif ltok.target_dest and ltok.target_dest in resolved_names:
                        info = resolved_names[ltok.target_dest]
                        tp = info.get("page") if isinstance(info, dict) else None
                        if isinstance(tp, int) and 0 <= tp < total_pages:
                            lk_dict = {
                                "kind": pymupdf.LINK_GOTO,
                                "from": unrot_from,
                                "page": tp,
                            }
                            raw_named_to = info.get("to") if isinstance(info, dict) else None
                            if raw_named_to is not None:
                                t_pg = out_doc[tp]
                                vis_to = named_dest_to_visual_point(raw_named_to, t_pg)
                                if vis_to is not None:
                                    t_pt = pymupdf.Point(vis_to[0], vis_to[1])
                                    if t_pg.rotation != 0:
                                        t_pt = t_pt * t_pg.derotation_matrix
                                    lk_dict["to"] = t_pt
                    if lk_dict is not None:
                        try:
                            page.insert_link(lk_dict)
                            links_reanchored += 1
                            if len(rlist) >= 2:
                                page = out_doc.reload_page(page)
                                cur_xrefs = {
                                    int(lk["xref"])
                                    for lk in page.get_links()
                                    if lk.get("xref") is not None
                                }
                                added_xrefs = cur_xrefs - seen_link_xrefs
                                seen_link_xrefs = cur_xrefs
                                if len(added_xrefs) == 1:
                                    axref = next(iter(added_xrefs))
                                    inv_m = ~page.transformation_matrix
                                    vis_to_pdf = (
                                        page.derotation_matrix * inv_m
                                        if page.rotation != 0
                                        else inv_m
                                    )
                                    qpts: list[float] = []
                                    for qr in rlist:
                                        for pt in (
                                            pymupdf.Point(qr.x0, qr.y0) * vis_to_pdf,
                                            pymupdf.Point(qr.x1, qr.y0) * vis_to_pdf,
                                            pymupdf.Point(qr.x0, qr.y1) * vis_to_pdf,
                                            pymupdf.Point(qr.x1, qr.y1) * vis_to_pdf,
                                        ):
                                            qpts.extend([pt.x, pt.y])
                                    out_doc.xref_set_key(
                                        axref,
                                        "QuadPoints",
                                        "[" + " ".join(f"{v:.2f}" for v in qpts) + "]",
                                    )
                        except Exception as exc:
                            warnings.append(
                                f"insert_link failed on page {pno}: {type(exc).__name__}: {exc}"
                            )
            else:
                links_preserved += len(existing_links)

        # Restore cross-page incoming links targeting replaced pages during partial writeback (#6)
        for other_pno, old_lk in incoming_links_to_refresh:
            opage = out_doc[other_pno]
            with contextlib.suppress(Exception):
                opage.delete_link(old_lk)
            try:
                vis_from = clamp_visual_rect(old_lk["from"], opage)
                new_lk: dict[str, Any] = {
                    "kind": pymupdf.LINK_GOTO,
                    "from": to_unrotated_rect(vis_from, opage),
                    "page": int(old_lk["page"]),
                }
                if old_lk.get("to") is not None:
                    t_pg = out_doc[int(old_lk["page"])]
                    raw_to = old_lk["to"]
                    tx = getattr(raw_to, "x", None)
                    ty = getattr(raw_to, "y", None)
                    if isinstance(tx, (int, float)) and isinstance(ty, (int, float)):
                        t_pt = pymupdf.Point(float(tx), float(ty))
                        if t_pg.rotation != 0:
                            t_pt = t_pt * t_pg.derotation_matrix
                        new_lk["to"] = t_pt
                opage.insert_link(new_lk)
            except Exception as exc:
                warnings.append(
                    f"restore incoming link on page {other_pno} failed: {type(exc).__name__}: {exc}"
                )

        # Clean and write valid TOC bookmarks (filtering invalid source bookmarks, #6)
        toc_written = _clean_and_apply_toc(out_doc, saved_toc)

        if opts.subset_fonts:
            try:
                out_doc.subset_fonts()
            except Exception as exc:
                warnings.append(f"subset_fonts warning: {type(exc).__name__}: {exc}")

        # Serialize BEFORE closing handles so Windows never self-locks `out_path` during
        # in-place `os.replace` on partial writeback (#33)!
        raw_pdf_bytes = out_doc.tobytes(garbage=3, deflate=True)
    finally:
        out_doc.close()
        if src_doc_for_replace is not None:
            src_doc_for_replace.close()
        if formula_doc is not None:
            formula_doc.close()

    actual_out = atomic_write_bytes(out_path, raw_pdf_bytes)

    return PdfRenderReport(
        output_path=str(actual_out),
        pages_rendered=len(pages_to_render),
        rendered_page_indices=pages_to_render,
        blocks_rendered=blocks_rendered,
        table_cells_rendered=cells_rendered,
        formulas_stamped=formulas_stamped,
        links_reanchored=links_reanchored,
        links_preserved=links_preserved,
        toc_entries_written=toc_written,
        warnings=warnings,
    )


def render_translated_pdf(
    doc_ir: DocumentIR,
    source_pdf_path: str | Path,
    output_pdf_path: str | Path,
    *,
    options: PdfRenderOptions | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> PdfRenderReport:
    """Render translated `DocumentIR` back onto `source_pdf_path` atomically with rich styles."""
    return _render_pdf_pages_core(
        doc_ir,
        source_pdf_path,
        output_pdf_path,
        options=options,
        font_engine=font_engine,
    )


def rerender_pdf_pages(
    doc_ir: DocumentIR,
    source_pdf_path: str | Path,
    existing_translated_pdf_path: str | Path,
    page_indices: Sequence[int],
    *,
    output_pdf_path: str | Path | None = None,
    options: PdfRenderOptions | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> PdfRenderReport:
    """Fast single/multi-page partial PDF writeback updating ONLY `page_indices` atomically.

    Re-renders only the affected page(s) from `source_pdf_path`, splices them into
    `existing_translated_pdf_path`, refreshes any cross-page GOTO links & TOC bookmarks,
    and saves atomically without re-rendering untouched pages.
    """
    target_out = output_pdf_path if output_pdf_path is not None else existing_translated_pdf_path
    return _render_pdf_pages_core(
        doc_ir,
        source_pdf_path,
        target_out,
        existing_translated_pdf_path=existing_translated_pdf_path,
        only_pages=page_indices,
        options=options,
        font_engine=font_engine,
    )


# ---------------------------------------------------------------------------
# 2-Pass Bilingual Comparison PDF Compositor (#6)
# ---------------------------------------------------------------------------


def _extract_finite_xy(raw_to: Any) -> tuple[float, float] | None:
    """Return finite ``(x, y)`` floats from a PyMuPDF Point/tuple, or ``None`` if NaN/Inf."""
    if raw_to is None:
        return None
    tx = getattr(raw_to, "x", None)
    ty = getattr(raw_to, "y", None)
    if isinstance(raw_to, (tuple, list)) and len(raw_to) >= 2:
        tx, ty = raw_to[0], raw_to[1]
    if isinstance(tx, (int, float)) and isinstance(ty, (int, float)):
        fx, fy = float(tx), float(ty)
        if math.isfinite(fx) and math.isfinite(fy):
            return (fx, fy)
    return None


def _resolve_link_for_compositor(
    lk: dict[str, Any],
    *,
    resolved_names: dict[str, Any],
    src_page_count: int,
) -> tuple[str, dict[str, Any]] | None:
    """Normalize a source/translated PDF link into portable `('uri', ...)` or `('goto', ...)`."""
    kind = lk.get("kind")
    if kind == pymupdf.LINK_URI and lk.get("uri"):
        return ("uri", {"uri": str(lk["uri"])})
    if kind == pymupdf.LINK_GOTO:
        tp = lk.get("page")
        if isinstance(tp, int) and 0 <= tp < src_page_count:
            return ("goto", {"page": tp, "to": lk.get("to"), "from_named": False})
    if kind == pymupdf.LINK_NAMED:
        tp = lk.get("page")
        to_val = lk.get("to")
        if not isinstance(tp, int) or to_val is None:
            dname = lk.get("nameddest") or lk.get("name")
            if dname and dname in resolved_names:
                info = resolved_names[dname]
                if isinstance(info, dict):
                    if not isinstance(tp, int):
                        tp = info.get("page")
                    if to_val is None:
                        to_val = info.get("to")
        if isinstance(tp, int) and 0 <= tp < src_page_count:
            return ("goto", {"page": tp, "to": to_val, "from_named": True})
    return None


_BADGE_SUBSET_CACHE: dict[str, tuple[bytes, pymupdf.Font]] = {}
_BADGE_GLYPH_POOL = (
    "原文译对齐续照页对照P.0123456789（）() -↔"
)


def _get_pre_subset_badge_font(
    font_engine: FontFallbackEngine | None,
) -> tuple[str, bytes, pymupdf.Font] | None:
    """Return a tiny (~8 KB) pre-subsetted CJK TTF buffer + fitz.Font for alignment badges.

    Subsetting ONLY the badge font upfront avoids ever calling `out_doc.subset_fonts()` on a
    composited `show_pdf_page` PDF (which can mangle pre-subsetted CFF/Type0 XObject fonts).
    """
    if font_engine is None:
        return None
    face = (
        font_engine.get_face("zh_sans_bold")
        or font_engine.get_face("zh_serif_reg")
        or next(
            (
                f
                for k in font_engine.available_font_keys()
                if (f := font_engine.get_face(k)) is not None and f.supports_codepoint(ord("原"))
            ),
            None,
        )
    )
    if face is None:
        return None
    cache_key = face.key
    cached = _BADGE_SUBSET_CACHE.get(cache_key)
    if cached is not None:
        return (f"ptalign_{cache_key}", cached[0], cached[1])

    try:
        import io as _io

        from fontTools.subset import Options as _SubOpts
        from fontTools.subset import Subsetter as _Subsetter
        from fontTools.ttLib import TTFont as _TTFont

        if face.font_bytes is not None:
            tt = _TTFont(_io.BytesIO(face.font_bytes))
        elif face.path is not None:
            tt = _TTFont(str(face.path), fontNumber=face.font_number)
        else:
            return None

        opts = _SubOpts()
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        subsetter = _Subsetter(options=opts)
        subsetter.populate(text=_BADGE_GLYPH_POOL)
        subsetter.subset(tt)
        buf = _io.BytesIO()
        tt.save(buf)
        tt.close()
        sub_bytes = buf.getvalue()
        fitz_font = pymupdf.Font(fontbuffer=sub_bytes)
        _BADGE_SUBSET_CACHE[cache_key] = (sub_bytes, fitz_font)
        return (f"ptalign_{cache_key}", sub_bytes, fitz_font)
    except Exception:
        return None


def _draw_bilingual_alignment_badge(
    page: pymupdf.Page,
    pane_rect: pymupdf.Rect,
    label: str,
    *,
    font_engine: FontFallbackEngine | None,
    registered_fonts: set[str],
) -> None:
    """Draw a subtle top-right margin pill inside a bilingual pane without obscuring paper text."""
    if not label or pane_rect.width < 120.0 or pane_rect.height < 80.0:
        return
    font_size = 7.4
    badge_font = _get_pre_subset_badge_font(font_engine)

    if badge_font is not None:
        alias, font_bytes, measure_font = badge_font
        text_w = float(measure_font.text_length(label, fontsize=font_size))
    else:
        ascii_label = "".join(ch if ord(ch) < 128 else " " for ch in label).strip()
        if not ascii_label:
            return
        label = ascii_label
        alias = "helv"
        font_bytes = None
        text_w = float(pymupdf.get_text_length(label, fontname="helv", fontsize=font_size))

    pad_x = 5.5
    pill_h = 13.0
    pill_w = min(pane_rect.width - 16.0, text_w + pad_x * 2.0)
    x1 = pane_rect.x1 - 8.0
    x0 = max(pane_rect.x0 + 8.0, x1 - pill_w)
    y0 = pane_rect.y0 + 6.0
    y1 = y0 + pill_h
    pill = pymupdf.Rect(x0, y0, x1, y1)

    shape = page.new_shape()
    shape.draw_rect(pill)
    shape.finish(
        color=(0.78, 0.83, 0.90),
        fill=(0.95, 0.97, 0.99),
        width=0.5,
    )
    shape.commit()

    if font_bytes is not None and alias not in registered_fonts:
        page.insert_font(fontname=alias, fontbuffer=font_bytes)
        registered_fonts.add(alias)

    baseline_y = y0 + pill_h * 0.74
    page.insert_text(
        pymupdf.Point(x0 + pad_x, baseline_y),
        label,
        fontsize=font_size,
        fontname=alias,
        color=(0.28, 0.34, 0.43),
    )


def build_bilingual_pdf(
    source_pdf_path: str | Path,
    translated_pdf_path: str | Path,
    output_pdf_path: str | Path,
    *,
    layout: BilingualLayout = "side_by_side",
    gap_pt: float = 8.0,
    page_pairs: Sequence[tuple[int | None, int | None]] | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> PdfRenderReport:
    """Compose bilingual comparison PDF with 2-pass link & TOC remapping (#6).

    Supported modes:
    - `side_by_side`: left = original, right = translated on double-width page.
    - `top_bottom`: top = original, bottom = translated on double-height page.
    - `interleaved`: alternating original page, translated page.

    When `page_pairs` is provided (e.g. from Track A content-anchor alignment), each spread
    places the explicitly paired `(orig_page, tr_page)` pages together, marking repeated or
    cross-numbered panes with a subtle top-right margin pill so density differences never cause
    cascading page drift across the rest of the paper.

    Guarantees:
    - Handles unequal page counts (`len(src) > len(tgt)` and `len(src) < len(tgt)`) cleanly.
    - Pass 1 creates ALL output pages before inserting ANY cross-page links (#6).
    - Pass 2 remaps source-side links -> source-side targets and translated-side links ->
      translated-side targets, resolving `LINK_NAMED` -> `LINK_GOTO` and validating
      `0 <= target_page < len(out_doc)` (#6).
    - Remaps valid TOC bookmarks cleanly with `toc_invalid == 0` (#6).
    """
    src_doc = pymupdf.open(str(source_pdf_path))
    tgt_doc = pymupdf.open(str(translated_pdf_path))
    out_doc = pymupdf.open()
    warnings: list[str] = []
    links_written = 0
    toc_written = 0

    try:
        n_src = len(src_doc)
        n_tgt = len(tgt_doc)
        if max(n_src, n_tgt) == 0:
            raise ValueError("Cannot build bilingual PDF from empty documents.")
        src_names = src_doc.resolve_names()
        tgt_names = tgt_doc.resolve_names()

        # Snapshot visual geometry & links BEFORE normalizing in-memory rotation to 0
        # (PyMuPDF `show_pdf_page` blanks 90°-rotated source pages unless rot=0 + rotate=-rot!)
        _SnapEntry = tuple[float, float, int, list[tuple[BBox, tuple[str, dict[str, Any]]]]]

        def _snapshot_doc(
            side_doc: pymupdf.Document,
            side_names: dict[str, Any],
        ) -> list[_SnapEntry]:
            # Pass A: snapshot visual geometry & link destinations BEFORE resetting rotation on
            # ANY page (so cross-page LINK_NAMED `to` converts using target page's true rotation!).
            side_len = len(side_doc)
            snaps: list[_SnapEntry] = []
            for pno in range(side_len):
                pg = side_doc[pno]
                w, h, rot = float(pg.rect.width), float(pg.rect.height), int(pg.rotation)
                vis_links: list[tuple[BBox, tuple[str, dict[str, Any]]]] = []
                for lk in pg.get_links():
                    raw_from = lk.get("from")
                    if raw_from is None:
                        continue
                    norm = _resolve_link_for_compositor(
                        lk, resolved_names=side_names, src_page_count=side_len
                    )
                    if norm is None:
                        continue
                    if norm[0] == "goto" and norm[1].get("to") is not None:
                        raw_to = norm[1]["to"]
                        tp = norm[1]["page"]
                        if norm[1].get("from_named"):
                            # LINK_NAMED `to` is raw PDF bottom-left unrotated! Convert via
                            # target page's transformation + rotation matrix into visual top-left!
                            vis_to = named_dest_to_visual_point(raw_to, side_doc[tp])
                            norm = ("goto", {"page": tp, "to": vis_to})
                        else:
                            # LINK_GOTO `to` from `get_links()` is already in visual coords!
                            vis_to = _extract_finite_xy(raw_to)
                            norm = ("goto", {"page": tp, "to": vis_to})
                    vis_rect = clamp_visual_rect(raw_from, pg)
                    if vis_rect.width > 0.5 and vis_rect.height > 0.5:
                        vis_links.append((vis_rect, norm))
                snaps.append((w, h, rot, vis_links))
            # Pass B: normalize in-memory rotation to 0 after ALL cross-page snaps complete
            for pno in range(side_len):
                if snaps[pno][2] != 0:
                    side_doc[pno].set_rotation(0)
            return snaps

        src_snapshots = _snapshot_doc(src_doc, src_names)
        tgt_snapshots = _snapshot_doc(tgt_doc, tgt_names)

        fallback_src_dims = (
            (src_snapshots[-1][0], src_snapshots[-1][1])
            if src_snapshots
            else (
                (tgt_snapshots[0][0], tgt_snapshots[0][1]) if tgt_snapshots else (595.0, 842.0)
            )
        )
        fallback_tgt_dims = (
            (tgt_snapshots[-1][0], tgt_snapshots[-1][1])
            if tgt_snapshots
            else (
                (src_snapshots[0][0], src_snapshots[0][1]) if src_snapshots else (595.0, 842.0)
            )
        )

        # Build effective sequence of `(src_pno, tgt_pno)` spreads
        custom_alignment = page_pairs is not None and len(page_pairs) > 0
        resolved_pairs: list[tuple[int | None, int | None]] = []
        if custom_alignment and page_pairs is not None:
            for raw_s, raw_t in page_pairs:
                sp = raw_s if (raw_s is not None and 0 <= raw_s < n_src) else None
                tp = raw_t if (raw_t is not None and 0 <= raw_t < n_tgt) else None
                if sp is not None or tp is not None:
                    resolved_pairs.append((sp, tp))
        if not resolved_pairs:
            custom_alignment = False
            n_pages = max(n_src, n_tgt)
            resolved_pairs = [
                (pno if pno < n_src else None, pno if pno < n_tgt else None)
                for pno in range(n_pages)
            ]

        badge_font_engine = font_engine
        if custom_alignment and badge_font_engine is None:
            with contextlib.suppress(Exception):
                badge_font_engine = get_default_font_engine()

        # Track pane placements for Pass 2 link & TOC remapping:
        # - primary map: first occurrence of original_page_idx -> (out_page_idx, pane_rect, w, h)
        # - all placements: every spread occurrence so repeated panes retain clickable links too
        src_page_map: dict[int, tuple[int, pymupdf.Rect, float, float]] = {}
        tgt_page_map: dict[int, tuple[int, pymupdf.Rect, float, float]] = {}
        src_placements: list[tuple[int, int, pymupdf.Rect, float, float]] = []
        tgt_placements: list[tuple[int, int, pymupdf.Rect, float, float]] = []

        seen_src_pages: set[int] = set()
        seen_tgt_pages: set[int] = set()
        last_interleaved_src: int | None = None
        last_interleaved_tgt: int | None = None

        # ---------------- PASS 1: Create ALL pages & visual content ----------------
        for spno, tpno in resolved_pairs:
            has_src = spno is not None
            has_tgt = tpno is not None
            if has_src:
                assert spno is not None
                sw, sh, srot, _ = src_snapshots[spno]
            else:
                sw, sh = fallback_src_dims
                srot = 0
            if has_tgt:
                assert tpno is not None
                tw, th, trot, _ = tgt_snapshots[tpno]
            else:
                tw, th = fallback_tgt_dims
                trot = 0

            src_repeated = has_src and (spno in seen_src_pages)
            tgt_repeated = has_tgt and (tpno in seen_tgt_pages)

            if layout == "side_by_side":
                out_idx = len(out_doc)
                out_w = sw + gap_pt + tw
                out_h = max(sh, th)
                op = out_doc.new_page(width=out_w, height=out_h)
                left_r = pymupdf.Rect(0.0, 0.0, sw, sh)
                right_r = pymupdf.Rect(sw + gap_pt, 0.0, sw + gap_pt + tw, th)
                page_reg_fonts: set[str] = set()
                if has_src:
                    assert spno is not None
                    op.show_pdf_page(left_r, src_doc, spno, rotate=-srot)
                    src_page_map.setdefault(spno, (out_idx, left_r, sw, sh))
                    src_placements.append((spno, out_idx, left_r, sw, sh))
                    seen_src_pages.add(spno)
                if has_tgt:
                    assert tpno is not None
                    op.show_pdf_page(right_r, tgt_doc, tpno, rotate=-trot)
                    tgt_page_map.setdefault(tpno, (out_idx, right_r, tw, th))
                    tgt_placements.append((tpno, out_idx, right_r, tw, th))
                    seen_tgt_pages.add(tpno)
                # Subtle vertical divider line
                div_x = sw + gap_pt * 0.5
                op.draw_line(
                    pymupdf.Point(div_x, 0.0),
                    pymupdf.Point(div_x, out_h),
                    color=(0.82, 0.82, 0.82),
                    width=0.5,
                )
                if custom_alignment:
                    if src_repeated and spno is not None:
                        _draw_bilingual_alignment_badge(
                            op,
                            left_r,
                            f"原文 P.{spno + 1}（续对照）",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )
                    if tgt_repeated and tpno is not None:
                        _draw_bilingual_alignment_badge(
                            op,
                            right_r,
                            f"译文 P.{tpno + 1}（续对照）",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )
                    elif (
                        spno is not None
                        and tpno is not None
                        and spno != tpno
                        and not src_repeated
                    ):
                        _draw_bilingual_alignment_badge(
                            op,
                            right_r,
                            f"对齐原文 P.{spno + 1}",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )

            elif layout == "top_bottom":
                out_idx = len(out_doc)
                out_w = max(sw, tw)
                out_h = sh + gap_pt + th
                op = out_doc.new_page(width=out_w, height=out_h)
                top_r = pymupdf.Rect(0.0, 0.0, sw, sh)
                bot_r = pymupdf.Rect(0.0, sh + gap_pt, tw, sh + gap_pt + th)
                page_reg_fonts = set()
                if has_src:
                    assert spno is not None
                    op.show_pdf_page(top_r, src_doc, spno, rotate=-srot)
                    src_page_map.setdefault(spno, (out_idx, top_r, sw, sh))
                    src_placements.append((spno, out_idx, top_r, sw, sh))
                    seen_src_pages.add(spno)
                if has_tgt:
                    assert tpno is not None
                    op.show_pdf_page(bot_r, tgt_doc, tpno, rotate=-trot)
                    tgt_page_map.setdefault(tpno, (out_idx, bot_r, tw, th))
                    tgt_placements.append((tpno, out_idx, bot_r, tw, th))
                    seen_tgt_pages.add(tpno)
                div_y = sh + gap_pt * 0.5
                op.draw_line(
                    pymupdf.Point(0.0, div_y),
                    pymupdf.Point(out_w, div_y),
                    color=(0.82, 0.82, 0.82),
                    width=0.5,
                )
                if custom_alignment:
                    if src_repeated and spno is not None:
                        _draw_bilingual_alignment_badge(
                            op,
                            top_r,
                            f"原文 P.{spno + 1}（续对照）",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )
                    if tgt_repeated and tpno is not None:
                        _draw_bilingual_alignment_badge(
                            op,
                            bot_r,
                            f"译文 P.{tpno + 1}（续对照）",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )
                    elif (
                        spno is not None
                        and tpno is not None
                        and spno != tpno
                        and not src_repeated
                    ):
                        _draw_bilingual_alignment_badge(
                            op,
                            bot_r,
                            f"对齐原文 P.{spno + 1}",
                            font_engine=badge_font_engine,
                            registered_fonts=page_reg_fonts,
                        )

            elif layout == "interleaved":
                # In custom-aligned interleaved mode, avoid emitting duplicate back-to-back copies
                # of the same page while preserving exact content order across both documents.
                emit_src = (not custom_alignment) or (
                    has_src and spno != last_interleaved_src
                )
                emit_tgt = (not custom_alignment) or (
                    has_tgt and tpno != last_interleaved_tgt
                )
                if emit_src:
                    out_src_idx = len(out_doc)
                    op_src = out_doc.new_page(width=sw, height=sh)
                    src_r = pymupdf.Rect(0.0, 0.0, sw, sh)
                    if has_src:
                        assert spno is not None
                        op_src.show_pdf_page(src_r, src_doc, spno, rotate=-srot)
                        src_page_map.setdefault(spno, (out_src_idx, src_r, sw, sh))
                        src_placements.append((spno, out_src_idx, src_r, sw, sh))
                        seen_src_pages.add(spno)
                        last_interleaved_src = spno

                if emit_tgt:
                    out_tgt_idx = len(out_doc)
                    op_tgt = out_doc.new_page(width=tw, height=th)
                    tgt_r = pymupdf.Rect(0.0, 0.0, tw, th)
                    if has_tgt:
                        assert tpno is not None
                        op_tgt.show_pdf_page(tgt_r, tgt_doc, tpno, rotate=-trot)
                        tgt_page_map.setdefault(tpno, (out_tgt_idx, tgt_r, tw, th))
                        tgt_placements.append((tpno, out_tgt_idx, tgt_r, tw, th))
                        seen_tgt_pages.add(tpno)
                        last_interleaved_tgt = tpno
            else:
                raise ValueError(f"Unsupported bilingual layout: {layout!r}")

        total_out = len(out_doc)

        # ---------------- PASS 2: Remap ALL links & TOC bookmarks ----------------
        def _copy_links_for_side(
            side_snaps: list[_SnapEntry],
            side_placements: list[tuple[int, int, pymupdf.Rect, float, float]],
            side_map: dict[int, tuple[int, pymupdf.Rect, float, float]],
        ) -> int:
            added = 0
            for pno, out_pno, pane_rect, _pw, _ph in side_placements:
                orig_w, orig_h, _rot, vis_links = side_snaps[pno]
                out_page = out_doc[out_pno]
                sx = pane_rect.width / max(orig_w, 1.0)
                sy = pane_rect.height / max(orig_h, 1.0)
                for vis, norm in vis_links:
                    mapped_rect = pymupdf.Rect(
                        pane_rect.x0 + vis.x0 * sx,
                        pane_rect.y0 + vis.y0 * sy,
                        pane_rect.x0 + vis.x1 * sx,
                        pane_rect.y0 + vis.y1 * sy,
                    )
                    if mapped_rect.width <= 0.5 or mapped_rect.height <= 0.5:
                        continue
                    ltype, payload = norm
                    if ltype == "uri":
                        try:
                            out_page.insert_link(
                                {
                                    "kind": pymupdf.LINK_URI,
                                    "from": mapped_rect,
                                    "uri": payload["uri"],
                                }
                            )
                            added += 1
                        except Exception as exc:
                            warnings.append(f"Bilingual URI link error p{pno}: {exc}")
                    elif ltype == "goto":
                        target_orig = payload["page"]
                        if target_orig not in side_map:
                            continue
                        target_out_pno, target_pane_rect, t_ow, t_oh = side_map[target_orig]
                        if not (0 <= target_out_pno < total_out):
                            continue
                        # Map destination `to` point into target pane when available
                        dest_x = target_pane_rect.x0
                        dest_y = target_pane_rect.y0
                        finite_to = _extract_finite_xy(payload.get("to"))
                        if finite_to is not None:
                            tx, ty = finite_to
                            tsx = target_pane_rect.width / max(t_ow, 1.0)
                            tsy = target_pane_rect.height / max(t_oh, 1.0)
                            dest_x = max(
                                target_pane_rect.x0,
                                min(target_pane_rect.x1, target_pane_rect.x0 + tx * tsx),
                            )
                            dest_y = max(
                                target_pane_rect.y0,
                                min(target_pane_rect.y1, target_pane_rect.y0 + ty * tsy),
                            )
                        dest_pt = pymupdf.Point(dest_x, dest_y)
                        try:
                            out_page.insert_link(
                                {
                                    "kind": pymupdf.LINK_GOTO,
                                    "from": mapped_rect,
                                    "page": target_out_pno,
                                    "to": dest_pt,
                                }
                            )
                            added += 1
                        except Exception as exc:
                            warnings.append(f"Bilingual GOTO link error p{pno}: {exc}")
            return added

        links_written += _copy_links_for_side(src_snapshots, src_placements, src_page_map)
        links_written += _copy_links_for_side(tgt_snapshots, tgt_placements, tgt_page_map)

        # Remap TOC bookmarks using the matching side's page map (prefer translated TOC;
        # fall back to original TOC if translated has no valid bookmarks).
        tgt_toc = tgt_doc.get_toc(simple=True)
        if tgt_toc:
            tgt_toc_map = {pno: info[0] for pno, info in tgt_page_map.items()}
            toc_written = _clean_and_apply_toc(out_doc, tgt_toc, page_mapper=tgt_toc_map)
        if toc_written == 0:
            src_toc = src_doc.get_toc(simple=True)
            if src_toc:
                src_toc_map = {pno: info[0] for pno, info in src_page_map.items()}
                toc_written = _clean_and_apply_toc(out_doc, src_toc, page_mapper=src_toc_map)

        actual_out = atomic_save_fitz_doc(out_doc, output_pdf_path)
    finally:
        src_doc.close()
        tgt_doc.close()
        out_doc.close()

    return PdfRenderReport(
        output_path=str(actual_out),
        pages_rendered=total_out,
        rendered_page_indices=list(range(total_out)),
        links_preserved=links_written,
        toc_entries_written=toc_written,
        warnings=warnings,
    )


def update_bilingual_pdf_pages(
    source_pdf_path: str | Path,
    translated_pdf_path: str | Path,
    existing_bilingual_pdf_path: str | Path,
    page_indices: Sequence[int],
    *,
    output_pdf_path: str | Path | None = None,
    layout: BilingualLayout = "side_by_side",
    gap_pt: float = 8.0,
) -> PdfRenderReport:
    """Partially update only the affected page(s) of a bilingual comparison PDF atomically.

    Falls back cleanly to full `build_bilingual_pdf` when the existing bilingual file is
    missing or has mismatched page count.
    """
    target_out = output_pdf_path if output_pdf_path is not None else existing_bilingual_pdf_path
    existing_path = Path(existing_bilingual_pdf_path).resolve()
    if not existing_path.is_file():
        return build_bilingual_pdf(
            source_pdf_path, translated_pdf_path, target_out, layout=layout, gap_pt=gap_pt
        )

    src_doc = pymupdf.open(str(source_pdf_path))
    tgt_doc = pymupdf.open(str(translated_pdf_path))
    bi_doc = pymupdf.open(str(existing_path))
    warnings: list[str] = []
    need_full_rebuild = False
    raw_bi_bytes: bytes | None = None
    affected: list[int] = []
    links_written = 0
    toc_written = 0
    try:
        n_src = len(src_doc)
        n_tgt = len(tgt_doc)
        n_pages = min(n_src, n_tgt)
        expected_bi_pages = n_pages * 2 if layout == "interleaved" else n_pages
        affected = sorted({int(p) for p in page_indices if 0 <= int(p) < n_pages})
        if n_src != n_tgt or len(bi_doc) != expected_bi_pages or not affected:
            need_full_rebuild = True
        else:
            # Build a clean 2-pass refresh for affected pages while leaving untouched pages alone:
            # composite ONLY the affected pages using fresh XObjects and remap outgoing/incoming
            # GOTO links (preserving sub-page & target-pane `to` coordinates) + TOC bookmarks.
            saved_toc = bi_doc.get_toc(simple=True)
            affected_out_pages = {
                (2 * p + 1) if layout == "interleaved" else p for p in affected
            }
            incoming_links: list[tuple[int, dict[str, Any]]] = []
            for opno in range(len(bi_doc)):
                if opno in affected_out_pages:
                    continue
                for lk in bi_doc[opno].get_links():
                    if (
                        lk.get("kind") == pymupdf.LINK_GOTO
                        and lk.get("page") in affected_out_pages
                    ):
                        incoming_links.append((opno, dict(lk)))

            src_names = src_doc.resolve_names()
            tgt_names = tgt_doc.resolve_names()
            total_out = len(bi_doc)

            # Snapshot visual dimensions of ALL pages so outgoing GOTO `to` coordinates
            # targeting any untouched page map accurately into that page's target pane
            all_src_dims: list[tuple[float, float]] = [
                (float(src_doc[i].rect.width), float(src_doc[i].rect.height))
                for i in range(n_pages)
            ]
            all_tgt_dims: list[tuple[float, float]] = [
                (float(tgt_doc[i].rect.width), float(tgt_doc[i].rect.height))
                for i in range(n_pages)
            ]

            def _snap_single_links(
                side_doc: pymupdf.Document,
                side_names: dict[str, Any],
                pno: int,
            ) -> tuple[float, float, int, list[tuple[BBox, tuple[str, dict[str, Any]]]]]:
                pg = side_doc[pno]
                w, h, rot = float(pg.rect.width), float(pg.rect.height), int(pg.rotation)
                vis_links: list[tuple[BBox, tuple[str, dict[str, Any]]]] = []
                for lk in pg.get_links():
                    raw_from = lk.get("from")
                    if raw_from is None:
                        continue
                    norm = _resolve_link_for_compositor(
                        lk, resolved_names=side_names, src_page_count=n_pages
                    )
                    if norm is None:
                        continue
                    if norm[0] == "goto" and norm[1].get("to") is not None:
                        raw_to = norm[1]["to"]
                        tp = norm[1]["page"]
                        if norm[1].get("from_named"):
                            vis_to = named_dest_to_visual_point(raw_to, side_doc[tp])
                            norm = ("goto", {"page": tp, "to": vis_to})
                        else:
                            vis_to = _extract_finite_xy(raw_to)
                            norm = ("goto", {"page": tp, "to": vis_to})
                    vis_rect = clamp_visual_rect(raw_from, pg)
                    if vis_rect.width > 0.5 and vis_rect.height > 0.5:
                        vis_links.append((vis_rect, norm))
                return (w, h, rot, vis_links)

            # Snapshot geometry/links BEFORE normalizing rotation on affected pages
            snaps_src = {p: _snap_single_links(src_doc, src_names, p) for p in affected}
            snaps_tgt = {p: _snap_single_links(tgt_doc, tgt_names, p) for p in affected}
            for p in affected:
                if snaps_src[p][2] != 0:
                    src_doc[p].set_rotation(0)
                if snaps_tgt[p][2] != 0:
                    tgt_doc[p].set_rotation(0)

            def _target_pane_rect(
                tp_orig: int, is_tgt_side: bool
            ) -> tuple[pymupdf.Rect, float, float]:
                t_sw, t_sh = all_src_dims[tp_orig]
                t_tw, t_th = all_tgt_dims[tp_orig]
                if layout == "side_by_side":
                    if is_tgt_side:
                        r = pymupdf.Rect(t_sw + gap_pt, 0.0, t_sw + gap_pt + t_tw, t_th)
                        return r, t_tw, t_th
                    return pymupdf.Rect(0.0, 0.0, t_sw, t_sh), t_sw, t_sh
                if layout == "top_bottom":
                    if is_tgt_side:
                        r = pymupdf.Rect(0.0, t_sh + gap_pt, t_tw, t_sh + gap_pt + t_th)
                        return r, t_tw, t_th
                    return pymupdf.Rect(0.0, 0.0, t_sw, t_sh), t_sw, t_sh
                if is_tgt_side:
                    return pymupdf.Rect(0.0, 0.0, t_tw, t_th), t_tw, t_th
                return pymupdf.Rect(0.0, 0.0, t_sw, t_sh), t_sw, t_sh

            for p in affected:
                sw, sh, srot, s_links = snaps_src[p]
                tw, th, trot, t_links = snaps_tgt[p]
                if layout == "side_by_side":
                    out_w = sw + gap_pt + tw
                    out_h = max(sh, th)
                    bi_doc.new_page(pno=p, width=out_w, height=out_h)
                    bi_doc.delete_page(p + 1)
                    op = bi_doc[p]
                    left_r = pymupdf.Rect(0.0, 0.0, sw, sh)
                    right_r = pymupdf.Rect(sw + gap_pt, 0.0, sw + gap_pt + tw, th)
                    op.show_pdf_page(left_r, src_doc, p, rotate=-srot)
                    op.show_pdf_page(right_r, tgt_doc, p, rotate=-trot)
                    div_x = sw + gap_pt * 0.5
                    op.draw_line(
                        pymupdf.Point(div_x, 0.0),
                        pymupdf.Point(div_x, out_h),
                        color=(0.82, 0.82, 0.82),
                        width=0.5,
                    )
                    side_entries = [
                        (s_links, left_r, sw, sh, False),
                        (t_links, right_r, tw, th, True),
                    ]
                elif layout == "top_bottom":
                    out_w = max(sw, tw)
                    out_h = sh + gap_pt + th
                    bi_doc.new_page(pno=p, width=out_w, height=out_h)
                    bi_doc.delete_page(p + 1)
                    op = bi_doc[p]
                    top_r = pymupdf.Rect(0.0, 0.0, sw, sh)
                    bot_r = pymupdf.Rect(0.0, sh + gap_pt, tw, sh + gap_pt + th)
                    op.show_pdf_page(top_r, src_doc, p, rotate=-srot)
                    op.show_pdf_page(bot_r, tgt_doc, p, rotate=-trot)
                    div_y = sh + gap_pt * 0.5
                    op.draw_line(
                        pymupdf.Point(0.0, div_y),
                        pymupdf.Point(out_w, div_y),
                        color=(0.82, 0.82, 0.82),
                        width=0.5,
                    )
                    side_entries = [
                        (s_links, top_r, sw, sh, False),
                        (t_links, bot_r, tw, th, True),
                    ]
                else:  # interleaved: update only translated slot (2*p + 1)
                    out_idx = 2 * p + 1
                    bi_doc.new_page(pno=out_idx, width=tw, height=th)
                    bi_doc.delete_page(out_idx + 1)
                    op = bi_doc[out_idx]
                    tgt_r = pymupdf.Rect(0.0, 0.0, tw, th)
                    op.show_pdf_page(tgt_r, tgt_doc, p, rotate=-trot)
                    side_entries = [(t_links, tgt_r, tw, th, True)]

                for vis_links, pane_r, orig_w, orig_h, is_tgt_side in side_entries:
                    sx = pane_r.width / max(orig_w, 1.0)
                    sy = pane_r.height / max(orig_h, 1.0)
                    for vis, (ltype, payload) in vis_links:
                        mapped_r = pymupdf.Rect(
                            pane_r.x0 + vis.x0 * sx,
                            pane_r.y0 + vis.y0 * sy,
                            pane_r.x0 + vis.x1 * sx,
                            pane_r.y0 + vis.y1 * sy,
                        )
                        if mapped_r.width <= 0.5 or mapped_r.height <= 0.5:
                            continue
                        if ltype == "uri":
                            with contextlib.suppress(Exception):
                                op.insert_link(
                                    {
                                        "kind": pymupdf.LINK_URI,
                                        "from": mapped_r,
                                        "uri": payload["uri"],
                                    }
                                )
                                links_written += 1
                        elif ltype == "goto":
                            tp_orig = int(payload["page"])
                            tp_out = (
                                (2 * tp_orig + (1 if is_tgt_side else 0))
                                if layout == "interleaved"
                                else tp_orig
                            )
                            if 0 <= tp_out < total_out:
                                t_pane_r, t_ow, t_oh = _target_pane_rect(tp_orig, is_tgt_side)
                                dest_x, dest_y = t_pane_r.x0, t_pane_r.y0
                                finite_to = _extract_finite_xy(payload.get("to"))
                                if finite_to is not None:
                                    tx, ty = finite_to
                                    tsx = t_pane_r.width / max(t_ow, 1.0)
                                    tsy = t_pane_r.height / max(t_oh, 1.0)
                                    dest_x = max(
                                        t_pane_r.x0,
                                        min(t_pane_r.x1, t_pane_r.x0 + tx * tsx),
                                    )
                                    dest_y = max(
                                        t_pane_r.y0,
                                        min(t_pane_r.y1, t_pane_r.y0 + ty * tsy),
                                    )
                                with contextlib.suppress(Exception):
                                    op.insert_link(
                                        {
                                            "kind": pymupdf.LINK_GOTO,
                                            "from": mapped_r,
                                            "page": tp_out,
                                            "to": pymupdf.Point(dest_x, dest_y),
                                        }
                                    )
                                    links_written += 1

            for opno, old_lk in incoming_links:
                opage = bi_doc[opno]
                with contextlib.suppress(Exception):
                    opage.delete_link(old_lk)
                    vis_from = clamp_visual_rect(old_lk["from"], opage)
                    re_lk: dict[str, Any] = {
                        "kind": pymupdf.LINK_GOTO,
                        "from": to_unrotated_rect(vis_from, opage),
                        "page": int(old_lk["page"]),
                    }
                    finite_to = _extract_finite_xy(old_lk.get("to"))
                    if finite_to is not None:
                        re_lk["to"] = pymupdf.Point(finite_to[0], finite_to[1])
                    opage.insert_link(re_lk)

            toc_written = _clean_and_apply_toc(bi_doc, saved_toc)
            # Serialize BEFORE closing handles so Windows never self-locks `target_out` (#33)
            raw_bi_bytes = bi_doc.tobytes(garbage=3, deflate=True)
    finally:
        src_doc.close()
        tgt_doc.close()
        bi_doc.close()

    if need_full_rebuild or raw_bi_bytes is None:
        return build_bilingual_pdf(
            source_pdf_path, translated_pdf_path, target_out, layout=layout, gap_pt=gap_pt
        )

    actual_out = atomic_write_bytes(target_out, raw_bi_bytes)

    return PdfRenderReport(
        output_path=str(actual_out),
        pages_rendered=len(affected),
        rendered_page_indices=affected,
        links_preserved=links_written,
        toc_entries_written=toc_written,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Reflowable Bilingual HTML Reading View (delegates to enhanced reflow module)
# ---------------------------------------------------------------------------


def render_bilingual_html(
    doc_ir: DocumentIR,
    output_html_path: str | Path,
) -> Path:
    """Render enhanced reflowable bilingual HTML5 reading view atomically."""
    from .reflow import render_bilingual_html as _render_enhanced_bilingual_html

    return _render_enhanced_bilingual_html(doc_ir, output_html_path)
