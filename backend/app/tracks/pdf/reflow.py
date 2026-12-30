"""Reflowable Bilingual Reading Export: Auto-Paginated Bilingual PDF & Enhanced HTML5.

Works directly from ANY Canonical `DocumentIR` (Track A LaTeX, Track B PDF, or Track C
DOCX/PPTX/EPUB/Markdown/HTML/SRT):
1. `render_bilingual_reflow_pdf`: Single-column, auto-paginated reading PDF built with the
   HarfBuzz multi-script `FontFallbackEngine` (zero tofu across CJK/JP/KR/Latin/Cyrillic),
   pairing original paragraphs with subtly styled translations underneath, formatted tables,
   VLM LaTeX / figure annotation callouts, clickable multi-level TOC bookmarks, clean text
   layer (`pdfplumber / fitz ~= 1.0`), zero overflow, and atomic persistence (#33).
2. `render_bilingual_html`: Self-contained, print-friendly HTML5 reading edition with pure
   CSS reading-mode switcher (bilingual side-by-side / bilingual stacked / translated-only /
   original-only — zero inline `<script>` for strict CSP compliance), clickable multi-level
   TOC sidebar, booktabs table styling, and strict HTML escaping + URI scheme sanitization.
"""

from __future__ import annotations

import contextlib
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pymupdf
from pydantic import BaseModel, Field

from app.ir.enums import BlockType, SpanKind
from app.ir.models import DocumentIR, InlineSpan, TableCell, TableGrid, TextStyle

from .fonts import FontFallbackEngine, get_default_font_engine
from .renderer import atomic_save_fitz_doc, atomic_write_bytes

# CJK + Latin kinsoku sets (#12)
_NO_LINE_START = frozenset(".,;:!?)]}。，、；：？！）》」』】〉〕］｝…—·’”")
_NO_LINE_END = frozenset("([{（《「『【〈〔［｛‘“")
_TOKEN_SPLIT_RE = re.compile(
    r"(\s+|[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF]+(?:['\-][A-Za-z0-9\u00C0-\u024F\u0400-\u04FF]+)*|.)"
)
_SAFE_HREF_SCHEMES = frozenset({"http", "https", "mailto"})
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")


class ReflowPdfOptions(BaseModel):
    """Typography and pagination controls for the auto-paginated reflowable bilingual PDF."""

    source_lang: str | None = None
    target_lang: str | None = None
    page_width: float = Field(default=595.28, gt=200.0)  # A4 portrait
    page_height: float = Field(default=841.89, gt=250.0)
    margin_x: float = Field(default=48.0, ge=18.0, le=120.0)
    margin_top: float = Field(default=52.0, ge=24.0, le=120.0)
    margin_bottom: float = Field(default=50.0, ge=24.0, le=120.0)
    source_font_size: float = Field(default=9.2, ge=6.0, le=18.0)
    target_font_size: float = Field(default=10.3, ge=6.0, le=20.0)
    line_spacing: float = Field(default=1.36, ge=1.1, le=2.0)
    subset_fonts: bool = True


class ReflowPdfReport(BaseModel):
    """Structured diagnostics for a rendered reflowable bilingual PDF."""

    output_path: str
    pages_rendered: int = 0
    blocks_rendered: int = 0
    tables_rendered: int = 0
    toc_entries_written: int = 0
    links_written: int = 0
    warnings: list[str] = Field(default_factory=list)


def sanitize_href(url: str | None, *, allow_fragment: bool = True) -> str | None:
    """Allow only safe URI schemes (`http`, `https`, `mailto`, or `#fragment`) to block XSS."""
    if not url:
        return None
    cleaned = _CONTROL_WS_RE.sub("", str(url)).strip()
    if not cleaned:
        return None
    if cleaned.startswith("#"):
        return cleaned if allow_fragment else None
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme in _SAFE_HREF_SCHEMES:
        return cleaned
    return None


@dataclass
class _ReflowToken:
    text: str
    style: TextStyle
    width: float
    is_space: bool = False
    is_newline: bool = False
    href: str | None = None


@dataclass
class _ReflowLine:
    tokens: list[_ReflowToken]
    width: float


def _hex_to_rgb01(
    color_hex: str | None, fallback: tuple[float, float, float]
) -> tuple[float, float, float]:
    if not color_hex or not color_hex.startswith("#") or len(color_hex) != 7:
        return fallback
    try:
        return (
            int(color_hex[1:3], 16) / 255.0,
            int(color_hex[3:5], 16) / 255.0,
            int(color_hex[5:7], 16) / 255.0,
        )
    except ValueError:
        return fallback


def _tokenize_reflow_spans(
    spans: Sequence[InlineSpan],
    *,
    font_size: float,
    lang: str,
    font_engine: FontFallbackEngine,
    default_color: str,
    force_bold: bool = False,
    force_mono: bool = False,
    preserve_newlines: bool = False,
) -> list[_ReflowToken]:
    tokens: list[_ReflowToken] = []
    for sp in spans:
        raw_txt = sp.text or ""
        if not raw_txt:
            continue
        is_sub_sup = sp.style.superscript or sp.style.subscript
        eff_fs = font_size * (0.74 if is_sub_sup else 1.0)
        eff_color = (
            sp.style.color if (sp.style.color and sp.style.color != "#000000") else default_color
        )
        eff_style = sp.style.model_copy(
            update={
                "bold": bool(sp.style.bold or force_bold),
                "monospace": bool(sp.style.monospace or force_mono),
                "font_size": eff_fs,
                "color": eff_color,
            }
        )
        safe_link = sanitize_href(sp.href, allow_fragment=False)
        if safe_link and not sp.style.color:
            eff_style = eff_style.model_copy(update={"color": "#1D4ED8"})

        chunks = (
            raw_txt.split("\n")
            if preserve_newlines
            else [raw_txt.replace("\r\n", " ").replace("\n", " ")]
        )
        for c_idx, chunk in enumerate(chunks):
            if c_idx > 0:
                tokens.append(_ReflowToken(text="\n", style=eff_style, width=0.0, is_newline=True))
            for piece in _TOKEN_SPLIT_RE.findall(chunk):
                if not piece:
                    continue
                is_sp = piece.isspace()
                norm_piece = (" " * len(piece) if preserve_newlines else " ") if is_sp else piece
                w = font_engine.measure_text(
                    norm_piece, font_size=eff_fs, target_lang=lang, style=eff_style
                )
                tokens.append(
                    _ReflowToken(
                        text=norm_piece,
                        style=eff_style,
                        width=w,
                        is_space=is_sp,
                        href=safe_link,
                    )
                )
    return tokens


def _split_wide_token(
    tok: _ReflowToken,
    max_width: float,
    *,
    lang: str,
    font_engine: FontFallbackEngine,
) -> tuple[_ReflowToken, _ReflowToken | None]:
    if len(tok.text) <= 1:
        return tok, None
    eff_fs = float(tok.style.font_size or 10.0)
    # Binary search longest prefix fitting within max_width in O(log L)
    lo, hi = 1, len(tok.text) - 1
    cut = 1
    acc_w = font_engine.measure_text(
        tok.text[:1], font_size=eff_fs, target_lang=lang, style=tok.style
    )
    while lo <= hi:
        mid = (lo + hi) // 2
        w_mid = font_engine.measure_text(
            tok.text[:mid], font_size=eff_fs, target_lang=lang, style=tok.style
        )
        if w_mid <= max_width:
            cut = mid
            acc_w = w_mid
            lo = mid + 1
        else:
            hi = mid - 1
    head = _ReflowToken(
        text=tok.text[:cut],
        style=tok.style,
        width=acc_w,
        href=tok.href,
    )
    rem = tok.text[cut:]
    tail = _ReflowToken(
        text=rem,
        style=tok.style,
        width=font_engine.measure_text(rem, font_size=eff_fs, target_lang=lang, style=tok.style),
        href=tok.href,
    )
    return head, tail


def _wrap_reflow_tokens(
    tokens: Sequence[_ReflowToken],
    max_width: float,
    *,
    font_size: float,
    lang: str,
    font_engine: FontFallbackEngine,
) -> list[_ReflowLine]:
    """Kinsoku-safe greedy line wrapper guaranteeing monotonic forward progress (#12)."""
    if not tokens:
        return []
    avail_w = max(float(max_width), font_size * 1.5)
    queue: list[_ReflowToken] = list(tokens)
    idx = 0
    lines: list[_ReflowLine] = []
    total_chars = sum(len(t.text) for t in queue)
    max_iters = max(len(queue) * 6, total_chars * 2) + 128
    iters = 0

    while idx < len(queue):
        iters += 1
        if iters > max_iters:
            break

        if queue[idx].is_newline:
            lines.append(_ReflowLine(tokens=[], width=0.0))
            idx += 1
            continue

        while idx < len(queue) and queue[idx].is_space:
            idx += 1
        if idx >= len(queue):
            break

        line_toks: list[_ReflowToken] = []
        used_w = 0.0
        start_idx = idx

        while idx < len(queue):
            tok = queue[idx]
            if tok.is_newline:
                idx += 1
                break
            if tok.is_space and not line_toks:
                idx += 1
                continue
            if used_w + tok.width <= avail_w + 0.25:
                line_toks.append(tok)
                used_w += tok.width
                idx += 1
                continue

            if not line_toks:
                if len(tok.text) > 1:
                    head, tail = _split_wide_token(
                        tok, avail_w, lang=lang, font_engine=font_engine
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

            # Kinsoku line-start guard
            if len(tok.text) == 1 and tok.text in _NO_LINE_START:
                if (used_w + tok.width) <= avail_w + font_size * 0.55:
                    line_toks.append(tok)
                    used_w += tok.width
                    idx += 1
                elif (
                    len(line_toks) > 1
                    and not line_toks[-1].is_space
                    and not (len(line_toks[-1].text) == 1 and line_toks[-1].text in _NO_LINE_START)
                ):
                    popped = line_toks.pop()
                    used_w = max(0.0, used_w - popped.width)
                    idx -= 1
            break

        while line_toks and line_toks[-1].is_space:
            popped = line_toks.pop()
            used_w = max(0.0, used_w - popped.width)

        # Kinsoku line-end guard strictly requiring len(line_toks) > 1 (#12)
        if (
            len(line_toks) > 1
            and idx < len(queue)
            and not queue[idx].is_newline
            and len(line_toks[-1].text) == 1
            and line_toks[-1].text in _NO_LINE_END
        ):
            popped = line_toks.pop()
            used_w = max(0.0, used_w - popped.width)
            idx -= 1
            while len(line_toks) > 1 and line_toks[-1].is_space:
                sp_pop = line_toks.pop()
                used_w = max(0.0, used_w - sp_pop.width)

        if idx <= start_idx and not line_toks:
            line_toks.append(queue[start_idx])
            used_w = queue[start_idx].width
            idx = start_idx + 1

        lines.append(_ReflowLine(tokens=line_toks, width=used_w))

    return lines


def _normalize_toc_levels(raw_toc: list[list[Any]]) -> list[list[Any]]:
    """Ensure PyMuPDF TOC level constraints (`raw[0][0] == 1` and step `<= +1`, #6)."""
    if not raw_toc:
        return []
    cleaned: list[list[Any]] = []
    prev_lvl = 0
    for entry in raw_toc:
        lvl = max(1, min(6, int(entry[0])))
        title = str(entry[1]).strip()
        p1 = int(entry[2])
        if not title:
            continue
        if prev_lvl == 0:
            lvl = 1
        elif lvl > prev_lvl + 1:
            lvl = prev_lvl + 1
        cleaned.append([lvl, title[:180], p1])
        prev_lvl = lvl
    return cleaned


class _ReflowPaginator:
    """Single-column auto-paginating PDF canvas powered by HarfBuzz `FontFallbackEngine`."""

    def __init__(
        self,
        doc: pymupdf.Document,
        *,
        options: ReflowPdfOptions,
        font_engine: FontFallbackEngine,
        source_lang: str,
        target_lang: str,
    ) -> None:
        self.doc = doc
        self.opts = options
        self.engine = font_engine
        self.source_lang = source_lang
        self.target_lang = target_lang

        self.content_x0 = options.margin_x
        self.content_x1 = options.page_width - options.margin_x
        self.content_w = self.content_x1 - self.content_x0
        self.min_y = options.margin_top
        self.max_y = options.page_height - options.margin_bottom
        self.is_landscape = False
        self._need_portrait_restore = False

        self.page: pymupdf.Page | None = None
        self.shape: pymupdf.Shape | None = None
        self.page_index: int = -1
        self.cur_y: float = self.min_y
        self._reg_fonts_by_page: dict[int, set[str]] = {}
        self.toc_entries: list[list[Any]] = []
        self.links_written: int = 0
        self.warnings: list[str] = []

        self.new_page()

    def flush_page(self) -> None:
        """Commit the current page's batched `Shape` stream once (avoids O(N^2) q-balance)."""
        if self.shape is not None:
            self.shape.commit(overlay=True)
            self.shape = None

    def new_page(self, *, landscape: bool = False) -> pymupdf.Page:
        self.flush_page()
        use_landscape = bool(landscape and self.opts.page_height > self.opts.page_width)
        pw = self.opts.page_height if use_landscape else self.opts.page_width
        ph = self.opts.page_width if use_landscape else self.opts.page_height
        mx = min(self.opts.margin_x, 28.0) if use_landscape else self.opts.margin_x
        pg = self.doc.new_page(width=pw, height=ph)
        self.page = pg
        self.shape = pg.new_shape()
        self.page_index = len(self.doc) - 1
        self._reg_fonts_by_page[self.page_index] = set()
        self.is_landscape = use_landscape
        if not use_landscape:
            self._need_portrait_restore = False
        self.content_x0 = mx
        self.content_x1 = pw - mx
        self.content_w = self.content_x1 - self.content_x0
        self.min_y = self.opts.margin_top
        self.max_y = ph - self.opts.margin_bottom
        self.cur_y = self.min_y
        return pg

    def ensure_portrait(self) -> None:
        if self._need_portrait_restore and self.is_landscape:
            self.new_page(landscape=False)

    def draw_rect(
        self,
        rect: pymupdf.Rect,
        *,
        fill: tuple[float, float, float] | None = None,
        color: tuple[float, float, float] | None = None,
        width: float = 0.0,
    ) -> None:
        assert self.shape is not None
        self.shape.draw_rect(rect)
        self.shape.finish(color=color, fill=fill, width=width)

    def draw_rule(
        self,
        x0: float,
        y: float,
        x1: float,
        *,
        color: tuple[float, float, float],
        width: float,
    ) -> None:
        assert self.shape is not None
        self.shape.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x1, y))
        self.shape.finish(color=color, width=width)

    def ensure_space(self, needed_h: float) -> None:
        self.ensure_portrait()
        if self.cur_y + needed_h > self.max_y and self.cur_y > self.min_y + 2.0:
            self.new_page()

    def draw_line(
        self,
        line: _ReflowLine,
        *,
        x0: float,
        baseline_y: float,
        font_size: float,
        lang: str,
        default_rgb: tuple[float, float, float],
    ) -> None:
        assert self.page is not None and self.shape is not None
        reg = self._reg_fonts_by_page[self.page_index]
        cursor_x = x0
        link_runs: list[tuple[str, float, float]] = []

        # Coalesce adjacent runs sharing exact (font_alias, font_size, y_pos, rgb)
        batched_runs: list[list[Any]] = []  # [x, y, alias, fs, rgb, text_parts]

        for tok in line.tokens:
            eff_fs = float(tok.style.font_size or font_size)
            y_shift = 0.0
            if tok.style.superscript:
                y_shift = -font_size * 0.30
            elif tok.style.subscript:
                y_shift = font_size * 0.16
            y_pos = baseline_y + y_shift
            rgb = _hex_to_rgb01(tok.style.color, default_rgb)
            tok_start_x = cursor_x

            runs = self.engine.itemize_and_shape(
                tok.text, font_size=eff_fs, target_lang=lang, style=tok.style
            )
            for run in runs:
                alias = run.face.register_on_page(self.page, reg)
                if (
                    batched_runs
                    and batched_runs[-1][2] == alias
                    and abs(batched_runs[-1][3] - eff_fs) < 1e-4
                    and abs(batched_runs[-1][1] - y_pos) < 1e-4
                    and batched_runs[-1][4] == rgb
                ):
                    batched_runs[-1][5].append(run.text)
                else:
                    batched_runs.append([cursor_x, y_pos, alias, eff_fs, rgb, [run.text]])
                cursor_x += run.width

            if tok.href and cursor_x > tok_start_x + 0.5:
                if (
                    link_runs
                    and link_runs[-1][0] == tok.href
                    and tok_start_x - link_runs[-1][2] <= 5.0
                ):
                    link_runs[-1] = (tok.href, link_runs[-1][1], cursor_x)
                else:
                    link_runs.append((tok.href, tok_start_x, cursor_x))

        for rx, ry, alias, fs, rgb, parts in batched_runs:
            try:
                self.shape.insert_text(
                    pymupdf.Point(rx, ry),
                    "".join(parts),
                    fontname=alias,
                    fontsize=fs,
                    color=rgb,
                )
            except Exception as exc:
                self.warnings.append(
                    f"reflow insert_text p{self.page_index}: {type(exc).__name__}: {exc}"
                )

        for href, lx0, lx1 in link_runs:
            rect = pymupdf.Rect(
                lx0, baseline_y - font_size * 0.90, lx1, baseline_y + font_size * 0.25
            )
            with contextlib.suppress(Exception):
                self.page.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": href})
                self.links_written += 1

    def emit_lines(
        self,
        lines: Sequence[_ReflowLine],
        *,
        x0: float,
        font_size: float,
        line_spacing: float,
        lang: str,
        default_rgb: tuple[float, float, float],
        box_fill: tuple[float, float, float] | None = None,
        accent_bar_rgb: tuple[float, float, float] | None = None,
        box_x0: float | None = None,
        box_x1: float | None = None,
        pad_v: float = 0.0,
    ) -> None:
        """Stream wrapped lines across page boundaries with optional tinted background card."""
        if not lines:
            return
        self.ensure_portrait()
        line_h = font_size * line_spacing
        ascent = font_size * 0.85
        bx0 = self.content_x0 if box_x0 is None else box_x0
        bx1 = self.content_x1 if box_x1 is None else box_x1

        idx = 0
        total = len(lines)
        while idx < total:
            min_slice_h = line_h + (2.0 * pad_v if pad_v > 0 else 0.0)
            if self.cur_y + min_slice_h > self.max_y and self.cur_y > self.min_y + 2.0:
                self.new_page()

            avail_h = max(line_h, self.max_y - self.cur_y - 2.0 * pad_v)
            max_lines_here = max(1, int(avail_h // line_h))
            chunk = lines[idx : idx + max_lines_here]
            chunk_h = len(chunk) * line_h + 2.0 * pad_v

            assert self.page is not None
            if box_fill is not None:
                rect = pymupdf.Rect(bx0, self.cur_y, bx1, self.cur_y + chunk_h)
                self.draw_rect(rect, color=None, fill=box_fill)
            if accent_bar_rgb is not None:
                bar = pymupdf.Rect(bx0, self.cur_y, bx0 + 2.5, self.cur_y + chunk_h)
                self.draw_rect(bar, color=None, fill=accent_bar_rgb)

            y_cursor = self.cur_y + pad_v
            for ln in chunk:
                self.draw_line(
                    ln,
                    x0=x0,
                    baseline_y=y_cursor + ascent,
                    font_size=font_size,
                    lang=lang,
                    default_rgb=default_rgb,
                )
                y_cursor += line_h

            self.cur_y += chunk_h
            idx += len(chunk)

    def emit_table(self, grid: TableGrid) -> None:
        """Render an auto-paginated booktabs-style bilingual table with repeating headers,
        true `row_span`/`col_span` support, preserved row order, and zero vertical overflow.
        """
        if grid.num_rows <= 0 or grid.num_cols <= 0 or not grid.cells:
            return

        n_rows = grid.num_rows
        n_cols = grid.num_cols
        use_landscape_tbl = bool(n_cols >= 8 and self.opts.page_height > self.opts.page_width)
        if use_landscape_tbl:
            if not self.is_landscape or self.cur_y > self.min_y + 2.0:
                self.new_page(landscape=True)
            self._need_portrait_restore = True
        else:
            self.ensure_portrait()

        rows_map: dict[int, list[TableCell]] = {}
        col_weights = [1.0] * n_cols

        for cell in grid.cells:
            rows_map.setdefault(cell.row, []).append(cell)
            txt_len = sum(
                max(len(cb.plain_text()), len(cb.translated_plain_text() or ""))
                for cb in cell.blocks
            )
            per_col = max(1.0, min(48.0, float(txt_len) / max(cell.col_span, 1)))
            for cc in range(cell.col, min(n_cols, cell.col + cell.col_span)):
                col_weights[cc] = max(col_weights[cc], per_col)

        # Dampen extreme weight ratios so every column remains comfortably legible
        damped = [w**0.55 for w in col_weights]
        sum_w = sum(damped) or 1.0
        min_col_w = min(46.0 if n_cols < 10 else 28.0, self.content_w / max(n_cols, 1))
        raw_widths = [max(min_col_w, self.content_w * (w / sum_w)) for w in damped]
        scale = self.content_w / sum(raw_widths)
        col_widths = [w * scale for w in raw_widths]

        col_x0s: list[float] = []
        acc = self.content_x0
        for w in col_widths:
            col_x0s.append(acc)
            acc += w

        if n_cols >= 15:
            cell_pad_x, cell_pad_y = 2.0, 2.5
            tr_fs = min(5.8, max(5.2, self.opts.target_font_size - 4.5))
            src_fs = min(5.3, max(4.8, self.opts.source_font_size - 3.9))
            ls = 1.18
        elif n_cols >= 10:
            cell_pad_x, cell_pad_y = 2.5, 3.0
            tr_fs = min(6.6, max(5.8, self.opts.target_font_size - 3.7))
            src_fs = min(6.0, max(5.2, self.opts.source_font_size - 3.2))
            ls = 1.20
        elif n_cols >= 8:
            cell_pad_x, cell_pad_y = 3.2, 3.4
            tr_fs = min(7.2, max(6.4, self.opts.target_font_size - 3.0))
            src_fs = min(6.6, max(5.8, self.opts.source_font_size - 2.6))
            ls = 1.22
        else:
            cell_pad_x, cell_pad_y = 4.5, 4.0
            tr_fs = max(7.8, self.opts.target_font_size - 1.6)
            src_fs = max(7.2, self.opts.source_font_size - 1.4)
            ls = 1.24
        min_row_h = tr_fs * ls + 2.0 * cell_pad_y

        def _prepare_cell(cell: TableCell, is_hdr: bool) -> dict[str, Any]:
            c0 = cell.col
            c1 = min(n_cols, cell.col + cell.col_span)
            rspan = max(1, min(cell.row_span, n_rows - cell.row))
            cw = sum(col_widths[c0:c1])
            inner_w = max(14.0, cw - 2.0 * cell_pad_x)
            # Unified visual line items: (line, font_size, lang, default_rgb, step_h)
            visual_lines: list[
                tuple[_ReflowLine, float, str, tuple[float, float, float], float]
            ] = []
            for cb in cell.blocks:
                src_plain = cb.plain_text().strip()
                tr_plain = (cb.translated_plain_text() or "").strip()
                tr_lines: list[_ReflowLine] = []
                if cb.translated_spans and tr_plain and tr_plain != src_plain:
                    tr_toks = _tokenize_reflow_spans(
                        cb.translated_spans,
                        font_size=tr_fs,
                        lang=self.target_lang,
                        font_engine=self.engine,
                        default_color="#101828",
                        force_bold=is_hdr,
                    )
                    tr_lines = _wrap_reflow_tokens(
                        tr_toks,
                        inner_w,
                        font_size=tr_fs,
                        lang=self.target_lang,
                        font_engine=self.engine,
                    )
                    for idx_l, ln in enumerate(tr_lines):
                        extra = 1.5 if (idx_l == len(tr_lines) - 1 and src_plain) else 0.0
                        visual_lines.append(
                            (ln, tr_fs, self.target_lang, (0.063, 0.094, 0.157), tr_fs * ls + extra)
                        )
                if cb.spans and src_plain:
                    eff_s_fs = src_fs if tr_lines else tr_fs
                    eff_s_hex = "#64748B" if tr_lines else "#101828"
                    eff_s_rgb = (
                        (0.392, 0.455, 0.545) if tr_lines else (0.063, 0.094, 0.157)
                    )
                    src_toks = _tokenize_reflow_spans(
                        cb.spans,
                        font_size=eff_s_fs,
                        lang=self.source_lang,
                        font_engine=self.engine,
                        default_color=eff_s_hex,
                        force_bold=is_hdr and not tr_lines,
                    )
                    src_lines = _wrap_reflow_tokens(
                        src_toks,
                        inner_w,
                        font_size=eff_s_fs,
                        lang=self.source_lang,
                        font_engine=self.engine,
                    )
                    for ln in src_lines:
                        visual_lines.append(
                            (ln, eff_s_fs, self.source_lang, eff_s_rgb, eff_s_fs * ls)
                        )
            content_h = 2.0 * cell_pad_y + sum(vl[4] for vl in visual_lines)
            return {
                "row": cell.row,
                "col": c0,
                "col_end": c1,
                "row_span": rspan,
                "x0": col_x0s[c0],
                "width": cw,
                "visual_lines": visual_lines,
                "content_h": max(min_row_h, content_h),
            }

        # Measure all rows in exact original row order (never reorder mid-table headers!)
        present_rows = [r for r in range(n_rows) if rows_map.get(r)]
        if not present_rows:
            return
        max_present = max(present_rows)
        row_is_hdr: list[bool] = [False] * (max_present + 1)
        row_cells: list[list[dict[str, Any]]] = [[] for _ in range(max_present + 1)]
        row_heights: list[float] = [min_row_h] * (max_present + 1)

        for r_idx in range(max_present + 1):
            cells = sorted(rows_map.get(r_idx, []), key=lambda c: c.col)
            is_hdr = any(c.is_header for c in cells)
            row_is_hdr[r_idx] = is_hdr
            for cell in cells:
                item = _prepare_cell(cell, is_hdr)
                row_cells[r_idx].append(item)
                if item["row_span"] == 1:
                    row_heights[r_idx] = max(row_heights[r_idx], item["content_h"])

        # Distribute height of `row_span > 1` cells evenly across their spanned rows
        for r_idx in range(max_present + 1):
            for item in row_cells[r_idx]:
                if item["row_span"] > 1:
                    r_end = min(max_present + 1, r_idx + item["row_span"])
                    spanned_h = sum(row_heights[r_idx:r_end])
                    if item["content_h"] > spanned_h and r_end > r_idx:
                        extra_per_row = (item["content_h"] - spanned_h) / (r_end - r_idx)
                        for rr in range(r_idx, r_end):
                            row_heights[rr] += extra_per_row

        # Only contiguous LEADING header rows belong in the repeating table header
        leading_hdr_end = 0
        while leading_hdr_end <= max_present and row_is_hdr[leading_hdr_end]:
            # If a leading header row spans into a non-header row, stop before it
            span_end = max(
                (leading_hdr_end + it["row_span"] for it in row_cells[leading_hdr_end]),
                default=leading_hdr_end + 1,
            )
            if span_end > leading_hdr_end + 1 and any(
                not row_is_hdr[rr]
                for rr in range(leading_hdr_end + 1, min(span_end, max_present + 1))
            ):
                break
            leading_hdr_end += 1

        # If ALL rows are marked header, treat them as sequential rows (avoid infinite repeat)
        if leading_hdr_end > max_present:
            leading_hdr_end = 0

        header_row_indices = list(range(0, leading_hdr_end))
        body_row_indices = list(range(leading_hdr_end, max_present + 1))

        # Group body rows linked by `row_span > 1` so spanned rows stay together across breaks
        body_groups: list[list[int]] = []
        bi = 0
        while bi < len(body_row_indices):
            g_start = body_row_indices[bi]
            g_end_row = g_start
            cur_i = bi
            while cur_i < len(body_row_indices) and body_row_indices[cur_i] <= g_end_row:
                rr = body_row_indices[cur_i]
                for it in row_cells[rr]:
                    g_end_row = max(g_end_row, min(max_present, rr + it["row_span"] - 1))
                cur_i += 1
            body_groups.append(body_row_indices[bi:cur_i])
            bi = cur_i

        def _draw_rule(y: float, width: float, color: tuple[float, float, float]) -> None:
            self.draw_rule(self.content_x0, y, self.content_x1, color=color, width=width)

        def _draw_segmented_hairline(y: float, active_blocked_cols: set[int]) -> None:
            """Draw bottom hairline skipping columns bridged by a continuing `row_span`."""
            c = 0
            while c < n_cols:
                if c in active_blocked_cols:
                    c += 1
                    continue
                seg_start = col_x0s[c]
                while c < n_cols and c not in active_blocked_cols:
                    c += 1
                seg_end = col_x0s[c - 1] + col_widths[c - 1]
                self.draw_rule(seg_start, y, seg_end, color=(0.886, 0.910, 0.941), width=0.4)

        def _draw_row_group(group: list[int], *, draw_trailing_hairline: bool) -> None:
            y_top = self.cur_y
            row_y_start: dict[int, float] = {}
            acc_y = y_top
            for rr in group:
                row_y_start[rr] = acc_y
                if row_is_hdr[rr]:
                    hdr_rect = pymupdf.Rect(
                        self.content_x0, acc_y, self.content_x1, acc_y + row_heights[rr]
                    )
                    self.draw_rect(
                        hdr_rect,
                        color=None,
                        fill=(0.945, 0.961, 0.976),
                    )
                acc_y += row_heights[rr]

            # Track cells active across row boundaries inside this group
            for rr in group:
                for it in row_cells[rr]:
                    cy = row_y_start[rr] + cell_pad_y
                    for ln, fs, lang, rgb, step_h in it["visual_lines"]:
                        self.draw_line(
                            ln,
                            x0=it["x0"] + cell_pad_x,
                            baseline_y=cy + fs * 0.85,
                            font_size=fs,
                            lang=lang,
                            default_rgb=rgb,
                        )
                        cy += step_h

            # Draw internal hairlines between consecutive rows in the group (skipping spanned cols)
            for idx_g, rr in enumerate(group):
                row_bottom = row_y_start[rr] + row_heights[rr]
                is_last_in_group = idx_g == len(group) - 1
                if is_last_in_group:
                    if draw_trailing_hairline:
                        _draw_rule(row_bottom, 0.4, (0.886, 0.910, 0.941))
                else:
                    blocked: set[int] = set()
                    for prev_r in group[: idx_g + 1]:
                        for it in row_cells[prev_r]:
                            if prev_r + it["row_span"] - 1 > rr:
                                blocked.update(range(it["col"], it["col_end"]))
                    _draw_segmented_hairline(row_bottom, blocked)

            self.cur_y = acc_y

        def _start_table_on_current_page() -> None:
            _draw_rule(self.cur_y, 1.2, (0.118, 0.161, 0.231))
            if header_row_indices:
                _draw_row_group(header_row_indices, draw_trailing_hairline=False)
                _draw_rule(self.cur_y, 0.8, (0.118, 0.161, 0.231))

        def _draw_oversized_single_row(rr: int, *, draw_trailing_hairline: bool) -> None:
            """Slice an oversized single row across page breaks so ZERO lines overflow max_y."""
            items = row_cells[rr]
            cursors = [0] * len(items)
            is_hdr = row_is_hdr[rr]

            while any(cursors[i] < len(items[i]["visual_lines"]) for i in range(len(items))):
                avail_h = self.max_y - self.cur_y - 2.0 * cell_pad_y
                if avail_h < tr_fs * ls * 2.0 and self.cur_y > self.min_y + hdr_total_h + 8.0:
                    _draw_rule(self.cur_y, 1.0, (0.118, 0.161, 0.231))
                    self.new_page(landscape=use_landscape_tbl)
                    _start_table_on_current_page()
                    avail_h = max(tr_fs * ls * 2.0, self.max_y - self.cur_y - 2.0 * cell_pad_y)

                avail_h = max(tr_fs * ls, avail_h)
                slice_ends: list[int] = []
                slice_max_h = min_row_h
                for i, it in enumerate(items):
                    c = cursors[i]
                    vlines = it["visual_lines"]
                    used_h = 0.0
                    end_c = c
                    while end_c < len(vlines):
                        step_h = vlines[end_c][4]
                        if end_c > c and used_h + step_h > avail_h:
                            break
                        used_h += step_h
                        end_c += 1
                    slice_ends.append(end_c)
                    slice_max_h = max(slice_max_h, 2.0 * cell_pad_y + used_h)

                y_top = self.cur_y
                if is_hdr:
                    self.draw_rect(
                        pymupdf.Rect(self.content_x0, y_top, self.content_x1, y_top + slice_max_h),
                        color=None,
                        fill=(0.945, 0.961, 0.976),
                    )
                for i, it in enumerate(items):
                    cy = y_top + cell_pad_y
                    for ln, fs, lang, rgb, step_h in it["visual_lines"][cursors[i] : slice_ends[i]]:
                        self.draw_line(
                            ln,
                            x0=it["x0"] + cell_pad_x,
                            baseline_y=cy + fs * 0.85,
                            font_size=fs,
                            lang=lang,
                            default_rgb=rgb,
                        )
                        cy += step_h
                    cursors[i] = slice_ends[i]

                self.cur_y = y_top + slice_max_h
                more_left = any(
                    cursors[i] < len(items[i]["visual_lines"]) for i in range(len(items))
                )
                if more_left:
                    _draw_rule(self.cur_y, 1.0, (0.118, 0.161, 0.231))
                    self.new_page(landscape=use_landscape_tbl)
                    _start_table_on_current_page()
                elif draw_trailing_hairline:
                    _draw_rule(self.cur_y, 0.4, (0.886, 0.910, 0.941))

        hdr_total_h = sum(row_heights[r] for r in header_row_indices)
        page_body_cap = max(min_row_h * 2.0, (self.max_y - self.min_y) - hdr_total_h - 6.0)
        first_group_h = sum(row_heights[r] for r in body_groups[0]) if body_groups else 0.0
        needed_first = hdr_total_h + min(first_group_h, page_body_cap) + 8.0
        if not use_landscape_tbl:
            self.ensure_space(min(self.max_y - self.min_y, needed_first))
        _start_table_on_current_page()

        for g_i, group in enumerate(body_groups):
            is_last_group = g_i == len(body_groups) - 1
            group_h = sum(row_heights[r] for r in group)
            if len(group) == 1 and group_h > page_body_cap:
                _draw_oversized_single_row(group[0], draw_trailing_hairline=not is_last_group)
                continue
            if self.cur_y + group_h > self.max_y and self.cur_y > self.min_y + hdr_total_h + 8.0:
                _draw_rule(self.cur_y, 1.0, (0.118, 0.161, 0.231))
                self.new_page(landscape=use_landscape_tbl)
                _start_table_on_current_page()
            if group_h > (self.max_y - self.cur_y):
                # Span group taller than one page: emit row-by-row with slicing fallback
                for idx_r, rr in enumerate(group):
                    last_row_overall = is_last_group and idx_r == len(group) - 1
                    if row_heights[rr] > page_body_cap:
                        _draw_oversized_single_row(rr, draw_trailing_hairline=not last_row_overall)
                    else:
                        if (
                            self.cur_y + row_heights[rr] > self.max_y
                            and self.cur_y > self.min_y + hdr_total_h + 8.0
                        ):
                            _draw_rule(self.cur_y, 1.0, (0.118, 0.161, 0.231))
                            self.new_page(landscape=use_landscape_tbl)
                            _start_table_on_current_page()
                        _draw_row_group([rr], draw_trailing_hairline=not last_row_overall)
                continue
            _draw_row_group(group, draw_trailing_hairline=not is_last_group)

        _draw_rule(self.cur_y, 1.2, (0.118, 0.161, 0.231))
        self.cur_y += 10.0

    def stamp_running_headers_and_footers(self, header_title: str) -> None:
        self.flush_page()
        total_pages = len(self.doc)
        if total_pages <= 0:
            return
        short_title = (header_title or "").strip()
        if len(short_title) > 76:
            short_title = short_title[:73] + "..."

        hf_fs = 8.0
        hf_rgb = (0.45, 0.50, 0.57)
        title_runs = (
            self.engine.itemize_and_shape(
                short_title, font_size=hf_fs, target_lang=self.target_lang
            )
            if short_title
            else []
        )
        for pno in range(total_pages):
            pg = self.doc[pno]
            pw = float(pg.rect.width)
            ph = float(pg.rect.height)
            mx = min(self.opts.margin_x, 28.0) if pw > ph else self.opts.margin_x
            reg = self._reg_fonts_by_page.setdefault(pno, set())
            sh = pg.new_shape()
            if pno >= 1 and title_runs:
                cx = mx
                for run in title_runs:
                    alias = run.face.register_on_page(pg, reg)
                    with contextlib.suppress(Exception):
                        sh.insert_text(
                            pymupdf.Point(cx, self.opts.margin_top * 0.56),
                            run.text,
                            fontname=alias,
                            fontsize=hf_fs,
                            color=hf_rgb,
                        )
                    cx += run.width
                sh.draw_line(
                    pymupdf.Point(mx, self.opts.margin_top * 0.68),
                    pymupdf.Point(pw - mx, self.opts.margin_top * 0.68),
                )
                sh.finish(color=(0.89, 0.91, 0.94), width=0.4)

            footer_txt = f"{pno + 1} / {total_pages}"
            runs_f = self.engine.itemize_and_shape(
                footer_txt, font_size=hf_fs, target_lang="en"
            )
            fw = sum(r.width for r in runs_f)
            fx = (pw - fw) * 0.5
            fy = ph - self.opts.margin_bottom * 0.45
            for run in runs_f:
                alias = run.face.register_on_page(pg, reg)
                with contextlib.suppress(Exception):
                    sh.insert_text(
                        pymupdf.Point(fx, fy),
                        run.text,
                        fontname=alias,
                        fontsize=hf_fs,
                        color=hf_rgb,
                    )
                fx += run.width
            sh.commit(overlay=True)


def render_bilingual_reflow_pdf(
    doc_ir: DocumentIR,
    output_pdf_path: str | Path,
    *,
    options: ReflowPdfOptions | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> ReflowPdfReport:
    """Render an auto-paginated, single-column Reflowable Bilingual Reading PDF from any IR."""
    opts = options or ReflowPdfOptions()
    src_lang = opts.source_lang or doc_ir.metadata.source_lang or "en"
    tgt_lang = opts.target_lang or doc_ir.metadata.target_lang or "zh"
    engine = font_engine or get_default_font_engine()

    pdf_doc = pymupdf.open()
    blocks_rendered = 0
    tables_rendered = 0
    toc_written = 0

    try:
        pag = _ReflowPaginator(
            pdf_doc,
            options=opts,
            font_engine=engine,
            source_lang=src_lang,
            target_lang=tgt_lang,
        )

        # Document metadata header banner when no explicit TITLE block appears first
        has_title_block = any(b.block_type == BlockType.TITLE for b in doc_ir.blocks[:5])
        header_title = doc_ir.metadata.title or doc_ir.doc_id
        if not has_title_block and header_title:
            title_span = [InlineSpan(span_id="_hdr_title", text=header_title)]
            t_toks = _tokenize_reflow_spans(
                title_span,
                font_size=15.0,
                lang=tgt_lang,
                font_engine=engine,
                default_color="#0F172A",
                force_bold=True,
            )
            t_lines = _wrap_reflow_tokens(
                t_toks, pag.content_w, font_size=15.0, lang=tgt_lang, font_engine=engine
            )
            pag.emit_lines(
                t_lines,
                x0=pag.content_x0,
                font_size=15.0,
                line_spacing=1.28,
                lang=tgt_lang,
                default_rgb=(0.059, 0.090, 0.165),
            )
            pag.cur_y += 4.0

        meta_line = (
            f"Bilingual Reading Edition  |  {src_lang.upper()} -> {tgt_lang.upper()}  |  "
            f"Track: {doc_ir.metadata.track.value.upper()}"
        )
        if doc_ir.metadata.domain and doc_ir.metadata.domain != "auto":
            meta_line += f"  |  Domain: {doc_ir.metadata.domain}"
        meta_toks = _tokenize_reflow_spans(
            [InlineSpan(span_id="_meta", text=meta_line)],
            font_size=8.2,
            lang="en",
            font_engine=engine,
            default_color="#64748B",
        )
        meta_lines = _wrap_reflow_tokens(
            meta_toks, pag.content_w, font_size=8.2, lang="en", font_engine=engine
        )
        pag.emit_lines(
            meta_lines,
            x0=pag.content_x0,
            font_size=8.2,
            line_spacing=1.25,
            lang="en",
            default_rgb=(0.392, 0.455, 0.545),
        )
        pag.draw_rule(
            pag.content_x0,
            pag.cur_y + 3.0,
            pag.content_x1,
            color=(0.184, 0.329, 0.922),
            width=1.2,
        )
        pag.cur_y += 14.0

        for blk in doc_ir.blocks:
            if blk.block_type == BlockType.HEADER_FOOTER:
                continue

            if blk.block_type == BlockType.TABLE and blk.table is not None:
                pag.emit_table(blk.table)
                tables_rendered += 1
                blocks_rendered += 1
                continue

            if blk.block_type == BlockType.EQUATION_DISPLAY:
                vlm_latex = str(blk.metadata.get("vlm_latex") or "").strip()
                vlm_desc = str(blk.metadata.get("vlm_description") or "").strip()
                eq_text = vlm_latex or blk.plain_text().strip()
                if not eq_text:
                    continue
                eq_toks = _tokenize_reflow_spans(
                    [InlineSpan(span_id=f"{blk.block_id}_eq", text=eq_text)],
                    font_size=9.2,
                    lang="en",
                    font_engine=engine,
                    default_color="#1E293B",
                    force_mono=bool(vlm_latex),
                )
                eq_lines = _wrap_reflow_tokens(
                    eq_toks, pag.content_w - 20.0, font_size=9.2, lang="en", font_engine=engine
                )
                pag.emit_lines(
                    eq_lines,
                    x0=pag.content_x0 + 10.0,
                    font_size=9.2,
                    line_spacing=1.32,
                    lang="en",
                    default_rgb=(0.118, 0.161, 0.231),
                    box_fill=(0.969, 0.976, 0.984),
                    accent_bar_rgb=(0.580, 0.639, 0.722),
                    pad_v=5.0,
                )
                if vlm_desc:
                    d_toks = _tokenize_reflow_spans(
                        [InlineSpan(span_id=f"{blk.block_id}_eqd", text=vlm_desc)],
                        font_size=opts.source_font_size,
                        lang=tgt_lang,
                        font_engine=engine,
                        default_color="#475569",
                    )
                    d_lines = _wrap_reflow_tokens(
                        d_toks,
                        pag.content_w - 20.0,
                        font_size=opts.source_font_size,
                        lang=tgt_lang,
                        font_engine=engine,
                    )
                    pag.emit_lines(
                        d_lines,
                        x0=pag.content_x0 + 10.0,
                        font_size=opts.source_font_size,
                        line_spacing=1.3,
                        lang=tgt_lang,
                        default_rgb=(0.278, 0.333, 0.412),
                        pad_v=2.0,
                    )
                pag.cur_y += 8.0
                blocks_rendered += 1
                continue

            if blk.block_type == BlockType.FIGURE:
                annots = blk.metadata.get("vlm_figure_annotations") or []
                summary = str(blk.metadata.get("vlm_figure_summary") or "").strip()
                if not annots and not summary:
                    continue
                fig_lines_txt: list[str] = []
                if summary:
                    fig_lines_txt.append(f"[Figure Summary] {summary}")
                for a in annots:
                    if isinstance(a, dict):
                        s_t = str(a.get("source") or "").strip()
                        t_t = str(a.get("translated") or "").strip()
                        if s_t or t_t:
                            fig_lines_txt.append(f"• {s_t} -> {t_t}")
                fig_span = [
                    InlineSpan(span_id=f"{blk.block_id}_fig", text="\n".join(fig_lines_txt))
                ]
                f_toks = _tokenize_reflow_spans(
                    fig_span,
                    font_size=opts.source_font_size,
                    lang=tgt_lang,
                    font_engine=engine,
                    default_color="#14532D",
                    preserve_newlines=True,
                )
                f_lines = _wrap_reflow_tokens(
                    f_toks,
                    pag.content_w - 18.0,
                    font_size=opts.source_font_size,
                    lang=tgt_lang,
                    font_engine=engine,
                )
                pag.emit_lines(
                    f_lines,
                    x0=pag.content_x0 + 10.0,
                    font_size=opts.source_font_size,
                    line_spacing=1.32,
                    lang=tgt_lang,
                    default_rgb=(0.078, 0.325, 0.176),
                    box_fill=(0.941, 0.992, 0.957),
                    accent_bar_rgb=(0.063, 0.725, 0.506),
                    pad_v=5.0,
                )
                pag.cur_y += 8.0
                blocks_rendered += 1
                continue

            if blk.block_type == BlockType.CODE:
                code_txt = blk.plain_text()
                if not code_txt.strip():
                    continue
                c_toks = _tokenize_reflow_spans(
                    [InlineSpan(span_id=f"{blk.block_id}_code", text=code_txt)],
                    font_size=8.6,
                    lang="en",
                    font_engine=engine,
                    default_color="#1E293B",
                    force_mono=True,
                    preserve_newlines=True,
                )
                c_lines = _wrap_reflow_tokens(
                    c_toks, pag.content_w - 16.0, font_size=8.6, lang="en", font_engine=engine
                )
                pag.emit_lines(
                    c_lines,
                    x0=pag.content_x0 + 8.0,
                    font_size=8.6,
                    line_spacing=1.28,
                    lang="en",
                    default_rgb=(0.118, 0.161, 0.231),
                    box_fill=(0.953, 0.957, 0.965),
                    pad_v=5.0,
                )
                pag.cur_y += 8.0
                blocks_rendered += 1
                continue

            src_plain = blk.plain_text().strip()
            tr_plain = (blk.translated_plain_text() or "").strip()
            if not src_plain and not tr_plain:
                continue
            has_distinct_tr = bool(blk.translated_spans and tr_plain and tr_plain != src_plain)

            if blk.block_type == BlockType.TITLE:
                header_title = tr_plain or src_plain or header_title
                pag.ensure_space(64.0)
                src_toks = _tokenize_reflow_spans(
                    blk.spans,
                    font_size=14.5,
                    lang=src_lang,
                    font_engine=engine,
                    default_color="#334155",
                    force_bold=True,
                )
                src_lines = _wrap_reflow_tokens(
                    src_toks, pag.content_w, font_size=14.5, lang=src_lang, font_engine=engine
                )
                pag.emit_lines(
                    src_lines,
                    x0=pag.content_x0,
                    font_size=14.5,
                    line_spacing=1.25,
                    lang=src_lang,
                    default_rgb=(0.200, 0.255, 0.333),
                )
                if has_distinct_tr and blk.translated_spans is not None:
                    pag.cur_y += 3.0
                    tr_toks = _tokenize_reflow_spans(
                        blk.translated_spans,
                        font_size=15.0,
                        lang=tgt_lang,
                        font_engine=engine,
                        default_color="#0F172A",
                        force_bold=True,
                    )
                    tr_lines = _wrap_reflow_tokens(
                        tr_toks, pag.content_w, font_size=15.0, lang=tgt_lang, font_engine=engine
                    )
                    pag.emit_lines(
                        tr_lines,
                        x0=pag.content_x0,
                        font_size=15.0,
                        line_spacing=1.28,
                        lang=tgt_lang,
                        default_rgb=(0.059, 0.090, 0.165),
                    )
                pag.cur_y += 10.0
                blocks_rendered += 1
                continue

            if blk.block_type == BlockType.HEADING:
                lvl = max(1, min(6, int(blk.heading_level or 1)))
                h_src_fs = max(10.0, 13.5 - (lvl - 1) * 1.1)
                h_tr_fs = max(10.5, 14.0 - (lvl - 1) * 1.1)

                src_toks = _tokenize_reflow_spans(
                    blk.spans,
                    font_size=h_src_fs,
                    lang=src_lang,
                    font_engine=engine,
                    default_color="#334155",
                    force_bold=True,
                )
                src_lines = _wrap_reflow_tokens(
                    src_toks, pag.content_w, font_size=h_src_fs, lang=src_lang, font_engine=engine
                )
                tr_lines: list[_ReflowLine] = []
                if has_distinct_tr and blk.translated_spans is not None:
                    tr_toks = _tokenize_reflow_spans(
                        blk.translated_spans,
                        font_size=h_tr_fs,
                        lang=tgt_lang,
                        font_engine=engine,
                        default_color="#0F172A",
                        force_bold=True,
                    )
                    tr_lines = _wrap_reflow_tokens(
                        tr_toks, pag.content_w, font_size=h_tr_fs, lang=tgt_lang, font_engine=engine
                    )

                heading_block_h = (
                    len(src_lines) * h_src_fs * 1.26
                    + len(tr_lines) * h_tr_fs * 1.28
                    + 52.0  # keep-with-next widow protection
                )
                pag.cur_y += 6.0 if pag.cur_y > pag.min_y + 2.0 else 0.0
                pag.ensure_space(min(heading_block_h, pag.max_y - pag.min_y))

                toc_label = f"{tr_plain} ({src_plain})" if has_distinct_tr else src_plain
                pag.toc_entries.append([lvl, toc_label, pag.page_index + 1])

                pag.emit_lines(
                    src_lines,
                    x0=pag.content_x0,
                    font_size=h_src_fs,
                    line_spacing=1.26,
                    lang=src_lang,
                    default_rgb=(0.200, 0.255, 0.333),
                )
                if tr_lines:
                    pag.emit_lines(
                        tr_lines,
                        x0=pag.content_x0,
                        font_size=h_tr_fs,
                        line_spacing=1.28,
                        lang=tgt_lang,
                        default_rgb=(0.059, 0.090, 0.165),
                    )
                if lvl <= 2:
                    pag.draw_rule(
                        pag.content_x0,
                        pag.cur_y + 2.0,
                        pag.content_x1,
                        color=(0.886, 0.910, 0.941),
                        width=0.6,
                    )
                pag.cur_y += 7.0
                blocks_rendered += 1
                continue

            # Standard prose block: paragraph / list_item / caption / quote / footnote / reference
            is_small = blk.block_type in {
                BlockType.CAPTION,
                BlockType.FOOTNOTE,
                BlockType.REFERENCE,
            }
            s_fs = max(8.0, opts.source_font_size - (0.8 if is_small else 0.0))
            t_fs = max(8.6, opts.target_font_size - (0.9 if is_small else 0.0))
            indent_x = 12.0 if blk.block_type in {BlockType.QUOTE, BlockType.LIST_ITEM} else 0.0

            src_toks = _tokenize_reflow_spans(
                blk.spans,
                font_size=s_fs,
                lang=src_lang,
                font_engine=engine,
                default_color="#475467",
            )
            src_lines = _wrap_reflow_tokens(
                src_toks,
                pag.content_w - indent_x,
                font_size=s_fs,
                lang=src_lang,
                font_engine=engine,
            )
            pag.emit_lines(
                src_lines,
                x0=pag.content_x0 + indent_x,
                font_size=s_fs,
                line_spacing=opts.line_spacing,
                lang=src_lang,
                default_rgb=(0.278, 0.329, 0.404),
            )

            if has_distinct_tr and blk.translated_spans is not None:
                pag.cur_y += 2.0
                tr_x0 = pag.content_x0 + indent_x + 9.0
                tr_toks = _tokenize_reflow_spans(
                    blk.translated_spans,
                    font_size=t_fs,
                    lang=tgt_lang,
                    font_engine=engine,
                    default_color="#101828",
                )
                tr_lines = _wrap_reflow_tokens(
                    tr_toks,
                    pag.content_x1 - tr_x0 - 6.0,
                    font_size=t_fs,
                    lang=tgt_lang,
                    font_engine=engine,
                )
                pag.emit_lines(
                    tr_lines,
                    x0=tr_x0,
                    font_size=t_fs,
                    line_spacing=opts.line_spacing,
                    lang=tgt_lang,
                    default_rgb=(0.063, 0.094, 0.157),
                    box_fill=(0.973, 0.980, 0.988),
                    accent_bar_rgb=(0.184, 0.329, 0.922),
                    box_x0=pag.content_x0 + indent_x,
                    box_x1=pag.content_x1,
                    pad_v=4.0,
                )

            pag.cur_y += 8.0
            blocks_rendered += 1

        # Running headers & page numbers across all generated pages
        pag.stamp_running_headers_and_footers(header_title)

        # Normalize & apply clickable multi-level TOC bookmarks (#6)
        clean_toc = _normalize_toc_levels(pag.toc_entries)
        if clean_toc:
            try:
                pdf_doc.set_toc(clean_toc)
                toc_written = len(clean_toc)
            except Exception as exc:
                pag.warnings.append(f"reflow set_toc warning: {type(exc).__name__}: {exc}")

        if opts.subset_fonts:
            try:
                pdf_doc.subset_fonts()
            except Exception as exc:
                pag.warnings.append(f"reflow subset_fonts warning: {type(exc).__name__}: {exc}")

        pages_count = len(pdf_doc)
        actual_out = atomic_save_fitz_doc(pdf_doc, output_pdf_path)
        return ReflowPdfReport(
            output_path=str(actual_out),
            pages_rendered=pages_count,
            blocks_rendered=blocks_rendered,
            tables_rendered=tables_rendered,
            toc_entries_written=toc_written,
            links_written=pag.links_written,
            warnings=pag.warnings,
        )
    finally:
        pdf_doc.close()


# ---------------------------------------------------------------------------
# Enhanced Reflowable Bilingual HTML5 Reading Export (XSS-safe, pure-CSS UI)
# ---------------------------------------------------------------------------


def _render_spans_html_safe(spans: Sequence[InlineSpan]) -> str:
    """Escape all inline text and sanitize link hrefs strictly against XSS."""
    parts: list[str] = []
    for sp in spans:
        txt = html.escape(sp.text or "", quote=True)
        if sp.kind == SpanKind.INLINE_MATH:
            parts.append(f'<span class="inline-math">{txt}</span>')
            continue
        inner = txt
        if sp.style.monospace:
            inner = f"<code>{inner}</code>"
        if sp.style.bold:
            inner = f"<strong>{inner}</strong>"
        if sp.style.italic:
            inner = f"<em>{inner}</em>"
        if sp.style.superscript:
            inner = f"<sup>{inner}</sup>"
        if sp.style.subscript:
            inner = f"<sub>{inner}</sub>"
        safe_url = sanitize_href(sp.href)
        if safe_url:
            href_esc = html.escape(safe_url, quote=True)
            inner = f'<a href="{href_esc}" target="_blank" rel="noopener noreferrer">{inner}</a>'
        elif sp.kind == SpanKind.CITE_ANCHOR:
            inner = f'<span class="cite">{inner}</span>'
        parts.append(inner)
    return "".join(parts)


def render_bilingual_html(
    doc_ir: DocumentIR,
    output_html_path: str | Path,
) -> Path:
    """Render an enhanced self-contained, print-friendly, XSS-safe bilingual HTML5 document.

    Features:
    - Pure-CSS reading-mode switcher (Side-by-Side / Stacked / Translated Only / Original Only)
      requiring ZERO inline `<script>` so it works cleanly under strict CSP `script-src 'self'`.
    - Clickable multi-level TOC sidebar anchored to document headings.
    - Booktabs & ruled table styling, VLM LaTeX equations, and VLM figure annotations.
    - Strict HTML escaping & URI scheme allowlisting (`http`, `https`, `mailto`, `#`).
    """
    title_raw = doc_ir.metadata.title or doc_ir.doc_id
    title_esc = html.escape(title_raw, quote=True)
    src_lang_esc = html.escape(doc_ir.metadata.source_lang or "auto", quote=True)
    tgt_lang_esc = html.escape(doc_ir.metadata.target_lang or "zh", quote=True)
    track_esc = html.escape(doc_ir.metadata.track.value.upper(), quote=True)

    toc_items: list[tuple[int, str, str, str]] = []  # (level, anchor_id, src_label, tr_label)
    body_chunks: list[str] = []
    heading_counter = 0

    for blk in doc_ir.blocks:
        if blk.block_type == BlockType.HEADER_FOOTER:
            continue

        if blk.block_type == BlockType.TABLE and blk.table is not None:
            grid = blk.table
            rows_map: dict[int, list[TableCell]] = {}
            for cell in grid.cells:
                rows_map.setdefault(cell.row, []).append(cell)
            tbl_cls = "bilingual-table three-line" if grid.is_three_line else "bilingual-table"
            tbl_parts = [f'<div class="table-wrap"><table class="{tbl_cls}">']
            for r_idx in range(grid.num_rows):
                tbl_parts.append("<tr>")
                for cell in sorted(rows_map.get(r_idx, []), key=lambda c: c.col):
                    tag = "th" if cell.is_header else "td"
                    attrs = ""
                    if cell.row_span > 1:
                        attrs += f' rowspan="{cell.row_span}"'
                    if cell.col_span > 1:
                        attrs += f' colspan="{cell.col_span}"'
                    cell_html_parts: list[str] = []
                    for cb in cell.blocks:
                        src_h = _render_spans_html_safe(cb.spans)
                        src_p = cb.plain_text().strip()
                        tr_p = (cb.translated_plain_text() or "").strip()
                        if cb.translated_spans and tr_p and tr_p != src_p:
                            tr_h = _render_spans_html_safe(cb.translated_spans)
                            cell_html_parts.append(
                                f'<div class="cell-tr">{tr_h}</div>'
                                f'<div class="cell-src">{src_h}</div>'
                            )
                        else:
                            cell_html_parts.append(f'<div class="cell-both">{src_h}</div>')
                    tbl_parts.append(f"<{tag}{attrs}>{''.join(cell_html_parts)}</{tag}>")
                tbl_parts.append("</tr>")
            tbl_parts.append("</table></div>")
            body_chunks.append("\n".join(tbl_parts))
            continue

        if blk.block_type == BlockType.EQUATION_DISPLAY:
            vlm_latex = str(blk.metadata.get("vlm_latex") or "").strip()
            vlm_desc = str(blk.metadata.get("vlm_description") or "").strip()
            eq_src = _render_spans_html_safe(blk.spans)
            latex_block = (
                f'<pre class="eq-latex"><code>{html.escape(vlm_latex, quote=True)}</code></pre>'
                if vlm_latex
                else f'<div class="eq-raw">{eq_src}</div>'
            )
            desc_block = (
                f'<div class="eq-desc">{html.escape(vlm_desc, quote=True)}</div>'
                if vlm_desc
                else ""
            )
            body_chunks.append(
                f'<section class="card equation-card">{latex_block}{desc_block}</section>'
            )
            continue

        if blk.block_type == BlockType.FIGURE:
            annots = blk.metadata.get("vlm_figure_annotations") or []
            summary = str(blk.metadata.get("vlm_figure_summary") or "").strip()
            if not annots and not summary:
                continue
            rows_li: list[str] = []
            for a in annots:
                if isinstance(a, dict):
                    s_e = html.escape(str(a.get("source") or ""), quote=True)
                    t_e = html.escape(str(a.get("translated") or ""), quote=True)
                    role_e = html.escape(str(a.get("role") or "label"), quote=True)
                    rows_li.append(
                        f'<li><span class="fig-role">{role_e}</span> '
                        f'<span class="src">{s_e}</span> '
                        f'<span class="fig-arrow">-&gt;</span> '
                        f'<span class="tr">{t_e}</span></li>'
                    )
            sum_html = (
                f'<div class="fig-summary">{html.escape(summary, quote=True)}</div>'
                if summary
                else ""
            )
            ul_html = f'<ul class="fig-annots">{"".join(rows_li)}</ul>' if rows_li else ""
            body_chunks.append(
                f'<section class="card figure-card">'
                f'<div class="fig-badge">Figure Text Annotations (VLM)</div>'
                f"{sum_html}{ul_html}</section>"
            )
            continue

        if blk.block_type == BlockType.CODE:
            code_esc = html.escape(blk.plain_text(), quote=True)
            body_chunks.append(f'<pre class="code-block"><code>{code_esc}</code></pre>')
            continue

        src_html = _render_spans_html_safe(blk.spans)
        src_plain = blk.plain_text().strip()
        tr_plain = (blk.translated_plain_text() or "").strip()
        has_distinct_tr = bool(blk.translated_spans and tr_plain and tr_plain != src_plain)
        tr_html = (
            _render_spans_html_safe(blk.translated_spans)
            if (has_distinct_tr and blk.translated_spans is not None)
            else ""
        )

        if blk.block_type == BlockType.TITLE:
            if has_distinct_tr:
                body_chunks.append(
                    f'<section class="pair title-pair">'
                    f'<h1 class="src">{src_html}</h1>'
                    f'<h1 class="tr">{tr_html}</h1>'
                    f"</section>"
                )
            else:
                body_chunks.append(
                    f'<section class="pair pair-single title-pair">'
                    f'<h1 class="both">{src_html}</h1>'
                    f"</section>"
                )
        elif blk.block_type == BlockType.HEADING:
            lvl = min(6, max(1, int(blk.heading_level or 1)))
            htag = min(6, lvl + 1)
            anchor_id = f"sec-{heading_counter}"
            heading_counter += 1
            toc_items.append((lvl, anchor_id, src_plain, tr_plain or src_plain))
            if has_distinct_tr:
                body_chunks.append(
                    f'<section class="pair heading-pair" id="{anchor_id}">'
                    f'<h{htag} class="src">{src_html}</h{htag}>'
                    f'<h{htag} class="tr">{tr_html}</h{htag}>'
                    f"</section>"
                )
            else:
                body_chunks.append(
                    f'<section class="pair pair-single heading-pair" id="{anchor_id}">'
                    f'<h{htag} class="both">{src_html}</h{htag}>'
                    f"</section>"
                )
        else:
            cls = f"pair block-{html.escape(blk.block_type.value, quote=True)}"
            if has_distinct_tr:
                body_chunks.append(
                    f'<section class="{cls}">'
                    f'<div class="src">{src_html}</div>'
                    f'<div class="tr">{tr_html}</div>'
                    f"</section>"
                )
            else:
                body_chunks.append(
                    f'<section class="{cls} pair-single">'
                    f'<div class="both">{src_html}</div>'
                    f"</section>"
                )

    toc_html_items: list[str] = []
    for lvl, anchor_id, src_lbl, tr_lbl in toc_items:
        clamped = max(1, min(4, lvl))
        toc_html_items.append(
            f'<li class="toc-item toc-l{clamped}">'
            f'<a href="#{anchor_id}">'
            f'<span class="toc-tr">{html.escape(tr_lbl, quote=True)}</span>'
            f'<span class="toc-src">{html.escape(src_lbl, quote=True)}</span>'
            f"</a></li>"
        )
    toc_sidebar = (
        '<aside class="toc-sidebar" aria-label="Table of Contents">'
        '<div class="toc-title">Contents</div>'
        f'<ul class="toc-list">{"".join(toc_html_items)}</ul>'
        "</aside>"
        if toc_html_items
        else ""
    )
    layout_cls = "reader-shell has-toc" if toc_html_items else "reader-shell"

    doc_html = f"""<!DOCTYPE html>
<html lang="{tgt_lang_esc}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — Bilingual Reading Edition</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2f54eb;
    --accent-soft: #eef2ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Noto Serif SC", "Songti SC", Georgia, "Times New Roman", serif;
    line-height: 1.72;
    color: var(--text);
    background: var(--bg);
  }}
  .mode-radio {{ position: absolute; opacity: 0; pointer-events: none; }}
  .reader-toolbar {{
    position: sticky; top: 0; z-index: 20;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 0.75rem; padding: 0.75rem 1.5rem;
    background: rgba(255, 255, 255, 0.96);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(8px);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .toolbar-meta {{ font-size: 0.88rem; color: var(--muted); }}
  .toolbar-meta strong {{ color: var(--text); margin-right: 0.5rem; }}
  .mode-switch {{
    display: inline-flex; border: 1px solid var(--border);
    border-radius: 8px; overflow: hidden; background: #f1f5f9;
  }}
  .mode-switch label {{
    padding: 0.35rem 0.75rem; font-size: 0.82rem; font-weight: 500;
    color: var(--muted); cursor: pointer; user-select: none;
    border-right: 1px solid var(--border);
  }}
  .mode-switch label:last-child {{ border-right: none; }}
  #mode-side:checked ~ .reader-toolbar label[for="mode-side"],
  #mode-stacked:checked ~ .reader-toolbar label[for="mode-stacked"],
  #mode-tr:checked ~ .reader-toolbar label[for="mode-tr"],
  #mode-src:checked ~ .reader-toolbar label[for="mode-src"] {{
    background: var(--accent); color: #ffffff;
  }}

  .reader-shell {{
    max-width: 1320px; margin: 1.5rem auto; padding: 0 1.25rem 3rem;
    display: grid; grid-template-columns: 1fr; gap: 1.5rem; align-items: start;
  }}
  .reader-shell.has-toc {{ grid-template-columns: 260px minmax(0, 1fr); }}
  .toc-sidebar {{
    position: sticky; top: 4.5rem; max-height: calc(100vh - 5.5rem);
    overflow-y: auto; background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 0.9rem 1rem;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .toc-title {{
    font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); margin-bottom: 0.6rem;
  }}
  .toc-list {{ list-style: none; margin: 0; padding: 0; }}
  .toc-item {{ margin-bottom: 0.35rem; }}
  .toc-item a {{
    display: block; text-decoration: none; color: var(--text);
    font-size: 0.84rem; line-height: 1.35; padding: 0.2rem 0.35rem; border-radius: 5px;
  }}
  .toc-item a:hover {{ background: var(--accent-soft); color: var(--accent); }}
  .toc-l2 {{ padding-left: 0.75rem; }}
  .toc-l3 {{ padding-left: 1.45rem; }}
  .toc-l4 {{ padding-left: 2.1rem; }}
  .toc-src {{ display: none; font-size: 0.78rem; color: var(--muted); }}

  .reader-article {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.75rem 2rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}
  .pair {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem;
    margin-bottom: 1.05rem; padding-bottom: 0.85rem; border-bottom: 1px solid #f1f5f9;
  }}
  .pair-single {{ grid-template-columns: 1fr; }}
  .both {{ color: var(--text); }}
  .src {{ color: var(--muted); }}
  .tr {{ color: var(--text); }}
  .title-pair h1 {{ font-size: 1.45rem; line-height: 1.35; margin: 0.2rem 0; }}
  .heading-pair h2, .heading-pair h3, .heading-pair h4 {{
    margin: 0.35rem 0; line-height: 1.35;
  }}
  .heading-pair {{ scroll-margin-top: 5rem; }}

  /* Pure-CSS reading modes */
  #mode-stacked:checked ~ .reader-shell .pair {{
    grid-template-columns: 1fr; gap: 0.45rem;
  }}
  #mode-stacked:checked ~ .reader-shell .pair .tr {{
    background: #f8fafc; border-left: 3px solid var(--accent);
    padding: 0.45rem 0.75rem; border-radius: 0 6px 6px 0;
  }}
  #mode-tr:checked ~ .reader-shell .pair {{ grid-template-columns: 1fr; }}
  #mode-tr:checked ~ .reader-shell .src,
  #mode-tr:checked ~ .reader-shell .cell-src,
  #mode-tr:checked ~ .reader-shell .fig-arrow {{ display: none; }}
  #mode-src:checked ~ .reader-shell .pair {{ grid-template-columns: 1fr; }}
  #mode-src:checked ~ .reader-shell .tr,
  #mode-src:checked ~ .reader-shell .cell-tr,
  #mode-src:checked ~ .reader-shell .fig-arrow {{ display: none; }}
  #mode-src:checked ~ .reader-shell .toc-tr {{ display: none; }}
  #mode-src:checked ~ .reader-shell .toc-src {{ display: inline; }}

  .inline-math {{
    font-family: "Cambria Math", "Times New Roman", serif;
    background: #f1f5f9; padding: 0 0.22rem; border-radius: 3px;
  }}
  .cite {{ color: #1d4ed8; font-weight: 500; }}
  code {{
    font-family: Consolas, "Courier New", monospace; font-size: 0.88em;
    background: #f1f5f9; padding: 0.05rem 0.25rem; border-radius: 3px;
  }}
  .code-block {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 8px;
    padding: 0.85rem 1rem; overflow-x: auto; font-size: 0.86rem; margin: 1rem 0;
  }}
  .code-block code {{ background: none; padding: 0; }}
  .card {{
    border: 1px solid var(--border); border-radius: 8px;
    padding: 0.85rem 1rem; margin: 1rem 0; background: #f8fafc;
  }}
  .equation-card {{ border-left: 3px solid #64748b; }}
  .eq-latex {{ margin: 0; overflow-x: auto; font-size: 0.9rem; }}
  .eq-latex code {{ background: none; padding: 0; }}
  .eq-desc {{ margin-top: 0.45rem; font-size: 0.9rem; color: var(--muted); }}
  .figure-card {{ background: #f0fdf4; border-color: #bbf7d0; border-left: 3px solid #10b981; }}
  .fig-badge {{
    font-family: system-ui, sans-serif; font-size: 0.75rem; font-weight: 700;
    color: #047857; text-transform: uppercase; margin-bottom: 0.35rem;
  }}
  .fig-summary {{ font-weight: 500; margin-bottom: 0.4rem; color: #14532d; }}
  .fig-annots {{ margin: 0; padding-left: 1.15rem; font-size: 0.9rem; }}
  .fig-role {{
    display: inline-block; font-size: 0.74rem; padding: 0 0.35rem; border-radius: 4px;
    background: #dcfce7; color: #166534; font-family: system-ui, sans-serif;
  }}

  .table-wrap {{ overflow-x: auto; margin: 1.25rem 0; }}
  .bilingual-table {{
    width: 100%; border-collapse: collapse; font-size: 0.9rem;
  }}
  .bilingual-table th, .bilingual-table td {{
    padding: 0.45rem 0.65rem; text-align: left; vertical-align: top;
    border-bottom: 1px solid var(--border);
  }}
  .bilingual-table.three-line {{
    border-top: 2px solid var(--text); border-bottom: 2px solid var(--text);
  }}
  .bilingual-table.three-line th {{
    border-bottom: 1.5px solid var(--text); background: #f8fafc;
  }}
  .cell-src {{ color: var(--muted); font-size: 0.85em; margin-top: 0.15rem; }}

  @media (max-width: 960px) {{
    .reader-shell.has-toc {{ grid-template-columns: 1fr; }}
    .toc-sidebar {{ position: static; max-height: none; }}
    .pair {{ grid-template-columns: 1fr; gap: 0.5rem; }}
    .reader-article {{ padding: 1.15rem; }}
  }}
  @media print {{
    body {{ background: #ffffff; }}
    .reader-toolbar, .toc-sidebar {{ display: none !important; }}
    .reader-shell, .reader-shell.has-toc {{
      display: block; max-width: none; margin: 0; padding: 0;
    }}
    .reader-article {{
      border: none; box-shadow: none; padding: 0;
    }}
    .pair, .card, tr {{ break-inside: avoid; page-break-inside: avoid; }}
    .heading-pair {{ break-after: avoid; page-break-after: avoid; }}
  }}
</style>
</head>
<body>
<input class="mode-radio" type="radio" name="pt-mode" id="mode-side" checked>
<input class="mode-radio" type="radio" name="pt-mode" id="mode-stacked">
<input class="mode-radio" type="radio" name="pt-mode" id="mode-tr">
<input class="mode-radio" type="radio" name="pt-mode" id="mode-src">

<header class="reader-toolbar">
  <div class="toolbar-meta">
    <strong>{title_esc}</strong>
    <span>{src_lang_esc} -&gt; {tgt_lang_esc} · {track_esc}</span>
  </div>
  <nav class="mode-switch" aria-label="Reading Mode">
    <label for="mode-side">Bilingual</label>
    <label for="mode-stacked">Stacked</label>
    <label for="mode-tr">Translated Only</label>
    <label for="mode-src">Original Only</label>
  </nav>
</header>

<div class="{layout_cls}">
  {toc_sidebar}
  <main class="reader-article">
    {chr(10).join(body_chunks)}
  </main>
</div>
</body>
</html>
"""
    return atomic_write_bytes(output_html_path, doc_html.encode("utf-8"))
