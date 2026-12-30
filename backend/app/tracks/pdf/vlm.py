"""Optional VLM (Vision-Language Model) hard-region enhancement channel for Track B PDFs.

When explicitly enabled (`enable_vlm=True`, default `False`), crops targeted high-DPI PNG
regions from the source PDF and invokes an OpenAI-compatible multimodal vision model for:
1. Complex / low-confidence tables -> reconstructed `TableGrid` and cell translations
   (preserving existing geometry when compatible and NEVER overwriting `user_locked` cells);
2. Scanned / unparsed display equations -> extracted LaTeX and concise description;
3. Figure / diagram embedded text -> extracted & translated figure text annotations
   without redacting or damaging original figure artwork (`translatable=False`).

Guarantees:
- Strict graceful fallback: malformed JSON, schema violations, HTTP errors, or timeouts
  NEVER crash the translation pipeline; warnings are recorded (with secrets redacted) and
  the original Track B extraction remains intact.
- Immediate cancellation: `asyncio.CancelledError` is always propagated (#20).
- Token ledger integration: every VLM call is logged under `stage="vlm"`.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Literal

import pymupdf
from pydantic import BaseModel, Field

from app.api.security import redact_secrets
from app.brain.client import (
    AsyncLLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
)
from app.brain.languages import target_prompt_name
from app.config import AppConfig
from app.db.database import WorkbenchDB
from app.db.ledger import TokenLedgerStore
from app.ir.enums import Alignment, AnchorKind, BlockType, SpanKind
from app.ir.models import (
    BBox,
    BlockNode,
    DocumentIR,
    InlineSpan,
    SourceAnchor,
    TableCell,
    TableGrid,
    TextStyle,
)
from app.tracks.pdf.tables import is_translatable_table_cell_text

VlmRegionKind = Literal["table", "equation", "figure"]

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_GARBLED_EQ_RE = re.compile(r"[\ufffd\u25a1\x00-\x08]")


class VlmEnhancementOptions(BaseModel):
    """Controls for optional VLM hard-region cropping and enhancement."""

    enabled: bool = False
    source_lang: str = "auto"
    target_lang: str = "zh"
    model: str | None = None
    dpi: int = Field(default=220, ge=120, le=400)
    padding_pt: float = Field(default=4.0, ge=0.0, le=20.0)
    max_regions: int = Field(default=24, ge=1, le=200)
    max_image_side_px: int = Field(default=1600, ge=256, le=4096)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    image_detail: Literal["low", "high", "auto"] = "high"
    enhance_tables: bool = True
    enhance_equations: bool = True
    enhance_figures: bool = True
    force_all_tables: bool = False


class VlmCandidateRegion(BaseModel):
    """Single cropped PDF region selected for VLM enhancement."""

    kind: VlmRegionKind
    page_index: int = Field(ge=0)
    bbox: BBox
    block_id: str | None = None
    reason: str = ""
    priority: int = 50


class VlmEnhancementReport(BaseModel):
    """Structured diagnostics returned by VLM hard-region enhancement."""

    enabled: bool = False
    candidates_found: int = 0
    regions_processed: int = 0
    tables_enhanced: int = 0
    equations_enhanced: int = 0
    figures_enhanced: int = 0
    fallbacks: int = 0
    warnings: list[str] = Field(default_factory=list)


def create_vlm_client_from_config(
    cfg: AppConfig,
    db: WorkbenchDB | None = None,
) -> AsyncLLMClient:
    """Create an async VLM client from `AppConfig` without leaking keys across providers."""
    conn = cfg.resolve_vlm_connection()
    ledger = TokenLedgerStore(db) if db is not None else None
    provider = str(conn["provider"]).strip().lower()
    if provider == "mock":
        return MockLLMClient(
            model=str(conn["model"] or "mock-vlm-v2"),
            base_url=str(conn["base_url"] or "https://mock.local/v1"),
            target_lang=cfg.target_lang,
            ledger=ledger,
        )
    same_provider = provider == cfg.provider.strip().lower()
    is_auto_deepseek = provider == "deepseek" and (
        not same_provider or not cfg.price_manual_override
    )
    return OpenAICompatibleLLMClient(
        api_key=str(conn["api_key"]),
        base_url=str(conn["base_url"]),
        model=str(conn["model"]),
        provider=provider,
        temperature=0.0,
        thinking=False,
        timeout_seconds=cfg.vlm_timeout_seconds,
        max_retries=cfg.max_retries,
        max_retry_after=cfg.max_retry_after,
        proxy=cfg.proxy,
        use_system_proxy=cfg.use_system_proxy,
        verify_ssl=cfg.verify_ssl,
        price_per_million_input=cfg.price_per_million_input if same_provider else 0.0,
        price_per_million_output=cfg.price_per_million_output if same_provider else 0.0,
        price_per_million_cached_input=(
            cfg.price_per_million_cached_input if same_provider else None
        ),
        price_currency=cfg.price_currency if same_provider else "USD",
        auto_deepseek_pricing=is_auto_deepseek,
        db=db,
        ledger=ledger,
    )


def crop_region_png(
    page: pymupdf.Page,
    bbox: BBox,
    *,
    dpi: int = 220,
    padding_pt: float = 4.0,
    max_side_px: int = 1600,
) -> bytes:
    """Render a targeted visual-space `BBox` on `page` to high-DPI PNG bytes.

    Works identically on unrotated (0°) and rotated (90°/180°/270°) PDF pages because
    PyMuPDF `page.get_pixmap(clip=...)` interprets `clip` in visual `page.rect` coordinates.
    """
    pw = max(float(page.rect.width), 1.0)
    ph = max(float(page.rect.height), 1.0)
    x0 = max(0.0, min(max(0.0, pw - 1.0), bbox.x0 - padding_pt))
    y0 = max(0.0, min(max(0.0, ph - 1.0), bbox.y0 - padding_pt))
    x1 = max(x0 + 1.0, min(pw, bbox.x1 + padding_pt))
    y1 = max(y0 + 1.0, min(ph, bbox.y1 + padding_pt))
    clip = pymupdf.Rect(x0, y0, x1, y1)
    if clip.is_empty or clip.width < 1.0 or clip.height < 1.0:
        raise ValueError(f"Empty crop clip rect for bbox={bbox.as_tuple()}.")

    scale = max(1.0, float(dpi) / 72.0)
    max_dim_pt = max(float(clip.width), float(clip.height), 1.0)
    if max_dim_pt * scale > float(max_side_px):
        scale = max(0.5, float(max_side_px) / max_dim_pt)

    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
    try:
        png = pix.tobytes("png")
    finally:
        pix = None  # release native pixmap buffer promptly
    if not png:
        raise ValueError("PyMuPDF returned empty PNG bytes for cropped region.")
    return png


def _is_complex_or_low_conf_table(
    blk: BlockNode,
    *,
    page_is_scanned: bool,
    force_all: bool = False,
) -> tuple[bool, str]:
    if force_all:
        return True, "forced_table_enhancement"
    if blk.metadata.get("vlm_low_confidence"):
        return True, "flagged_low_confidence"
    if page_is_scanned:
        return True, "scanned_page_table"
    grid = blk.table
    if grid is None or grid.num_rows < 2 or grid.num_cols < 2:
        return True, "incomplete_table_grid"
    if blk.metadata.get("table_source") == "yolo_projection":
        return True, "yolo_projection_table"
    if any(c.row_span > 1 or c.col_span > 1 for c in grid.cells):
        return True, "merged_span_complex_table"
    total_slots = max(grid.num_rows * grid.num_cols, 1)
    populated_slots = sum(
        1 for c in grid.cells if any(cb.plain_text().strip() for cb in c.blocks)
    )
    if populated_slots / total_slots < 0.45:
        return True, "sparse_table_grid"
    if any(
        _GARBLED_EQ_RE.search(cb.plain_text())
        for c in grid.cells
        for cb in c.blocks
    ):
        return True, "garbled_table_text"
    return False, ""


def identify_vlm_hard_regions(
    doc_ir: DocumentIR,
    options: VlmEnhancementOptions,
) -> list[VlmCandidateRegion]:
    """Select prioritized hard-region crops (complex tables, equations, figures) from `doc_ir`."""
    page_scanned_map = {p.page_index: bool(p.is_scanned) for p in doc_ir.pages}
    candidates: list[VlmCandidateRegion] = []
    seen_figure_boxes_by_page: dict[int, list[BBox]] = {}

    for blk in doc_ir.blocks:
        pdf_anc = next(
            (
                a
                for a in blk.anchors
                if a.kind == AnchorKind.PDF_BBOX and a.page_index is not None and a.bbox is not None
            ),
            None,
        )
        if pdf_anc is None or pdf_anc.page_index is None or pdf_anc.bbox is None:
            continue
        pno = pdf_anc.page_index
        bbox = pdf_anc.bbox
        if bbox.width < 12.0 or bbox.height < 8.0:
            continue

        if blk.block_type == BlockType.TABLE and options.enhance_tables:
            is_hard, reason = _is_complex_or_low_conf_table(
                blk,
                page_is_scanned=page_scanned_map.get(pno, False),
                force_all=options.force_all_tables,
            )
            if is_hard:
                candidates.append(
                    VlmCandidateRegion(
                        kind="table",
                        page_index=pno,
                        bbox=bbox,
                        block_id=blk.block_id,
                        reason=reason,
                        priority=10,
                    )
                )

        elif blk.block_type == BlockType.EQUATION_DISPLAY and options.enhance_equations:
            if blk.metadata.get("vlm_latex"):
                continue
            plain = blk.plain_text().strip()
            is_scanned_eq = page_scanned_map.get(pno, False) or bool(blk.metadata.get("is_ocr"))
            is_garbled = (not plain) or bool(_GARBLED_EQ_RE.search(plain))
            reason = (
                "scanned_display_equation"
                if is_scanned_eq
                else ("garbled_display_equation" if is_garbled else "unparsed_display_equation")
            )
            candidates.append(
                VlmCandidateRegion(
                    kind="equation",
                    page_index=pno,
                    bbox=bbox,
                    block_id=blk.block_id,
                    reason=reason,
                    priority=20 if (is_scanned_eq or is_garbled) else 30,
                )
            )

        elif blk.block_type == BlockType.FIGURE and options.enhance_figures:
            if blk.metadata.get("vlm_figure_annotations"):
                continue
            seen_figure_boxes_by_page.setdefault(pno, []).append(bbox)
            candidates.append(
                VlmCandidateRegion(
                    kind="figure",
                    page_index=pno,
                    bbox=bbox,
                    block_id=blk.block_id,
                    reason="figure_embedded_text",
                    priority=40,
                )
            )

    # Also inspect page-level raster/YOLO figure regions lacking a dedicated FIGURE BlockNode
    if options.enhance_figures:
        for page_node in doc_ir.pages:
            pno = page_node.page_index
            existing_figs = seen_figure_boxes_by_page.get(pno, [])
            for raw_box in page_node.metadata.get("figure_boxes", ()):
                if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                    continue
                try:
                    fb = BBox(
                        x0=float(raw_box[0]),
                        y0=float(raw_box[1]),
                        x1=float(raw_box[2]),
                        y1=float(raw_box[3]),
                    )
                except ValueError:
                    continue
                if fb.width < 48.0 or fb.height < 36.0:
                    continue
                if any(fb.iou(ex) >= 0.45 for ex in existing_figs):
                    continue
                existing_figs.append(fb)
                candidates.append(
                    VlmCandidateRegion(
                        kind="figure",
                        page_index=pno,
                        bbox=fb,
                        block_id=None,
                        reason="page_figure_diagram",
                        priority=45,
                    )
                )

    candidates.sort(key=lambda c: (c.priority, c.page_index, c.bbox.y0, c.bbox.x0))
    return candidates[: options.max_regions]


def _parse_vlm_json_object(raw_text: str) -> dict[str, Any]:
    """Strictly parse a JSON object from VLM output (handling optional ```json fences)."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("VLM returned empty text.")
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    fence_m = _JSON_FENCE_RE.search(cleaned)
    if fence_m:
        parsed = json.loads(fence_m.group(1))
        if isinstance(parsed, dict):
            return parsed

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        parsed = json.loads(cleaned[first_brace : last_brace + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("VLM response did not contain a valid JSON object.")


def _build_table_prompt(target_lang: str) -> tuple[str, str]:
    tgt_name = target_prompt_name(target_lang)
    sys_prompt = (
        "You are an expert academic document table parser and translator. "
        "Return ONLY valid JSON with no extra commentary."
    )
    user_prompt = (
        f"Extract the exact grid structure and translate all prose/header table cells into "
        f"{tgt_name} (keep pure numbers, metrics, symbols, and model acronyms intact).\n"
        "Respond with strictly valid JSON matching this schema:\n"
        "{\n"
        '  "num_rows": <int >= 1>,\n'
        '  "num_cols": <int >= 1>,\n'
        '  "is_three_line": <bool>,\n'
        '  "cells": [\n'
        '    {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "is_header": true, '
        '"source": "...", "translated": "..."}\n'
        "  ]\n"
        "}"
    )
    return sys_prompt, user_prompt


def _build_equation_prompt(target_lang: str) -> tuple[str, str]:
    tgt_name = target_prompt_name(target_lang)
    sys_prompt = (
        "You are an expert mathematical OCR engine for scientific papers. "
        "Return ONLY valid JSON with no extra commentary."
    )
    user_prompt = (
        "Transcribe the display equation in this image into clean, compilable LaTeX math "
        "(without outer $$ or \\[ \\] delimiters) and provide a brief one-sentence description "
        f"in {tgt_name}.\n"
        "Respond with strictly valid JSON:\n"
        '{"latex": "...", "description": "..."}'
    )
    return sys_prompt, user_prompt


def _build_figure_prompt(target_lang: str) -> tuple[str, str]:
    tgt_name = target_prompt_name(target_lang)
    sys_prompt = (
        "You are an expert academic figure and diagram reader. "
        "Return ONLY valid JSON with no extra commentary."
    )
    user_prompt = (
        "Extract embedded text labels, axis titles, legend items, or callouts visible inside "
        f"this scientific figure/diagram and translate each into {tgt_name}. "
        f"Also write a concise 1-sentence figure summary in {tgt_name}.\n"
        "Respond with strictly valid JSON:\n"
        "{\n"
        '  "annotations": [\n'
        '    {"source": "...", "translated": "...", "role": "label|axis|legend|callout"}\n'
        "  ],\n"
        '  "summary": "..."\n'
        "}"
    )
    return sys_prompt, user_prompt


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _apply_vlm_table_enhancement(
    blk: BlockNode,
    data: dict[str, Any],
    *,
    page_index: int,
    table_bbox: BBox,
) -> None:
    """Validate VLM table JSON and atomically update `blk.table` without losing locked cells."""
    raw_rows = data.get("num_rows")
    raw_cols = data.get("num_cols")
    raw_cells = data.get("cells")
    if (
        not _is_strict_int(raw_rows)
        or not _is_strict_int(raw_cols)
        or not (1 <= raw_rows <= 80)
        or not (1 <= raw_cols <= 30)
        or not isinstance(raw_cells, list)
        or not raw_cells
    ):
        raise ValueError("Invalid VLM table payload: missing valid num_rows/num_cols/cells.")

    existing_grid = blk.table
    existing_by_rc: dict[tuple[int, int], TableCell] = {}
    has_locked_cells = False
    if existing_grid is not None:
        for c in existing_grid.cells:
            existing_by_rc[(c.row, c.col)] = c
            if any(cb.user_locked for cb in c.blocks):
                has_locked_cells = True

    same_dims = (
        existing_grid is not None
        and existing_grid.num_rows == raw_rows
        and existing_grid.num_cols == raw_cols
    )
    if has_locked_cells and not same_dims:
        raise ValueError(
            "Skipped VLM table grid resize to preserve existing user_locked cell overrides."
        )
    rotation = blk.anchors[0].rotation if blk.anchors else 0
    cell_w = table_bbox.width / raw_cols
    cell_h = table_bbox.height / raw_rows

    new_cells: list[TableCell] = []
    for idx, item in enumerate(raw_cells):
        if not isinstance(item, dict):
            raise ValueError(f"VLM table cell[{idx}] is not an object.")
        r = item.get("row")
        c = item.get("col")
        rspan = item.get("row_span", 1)
        cspan = item.get("col_span", 1)
        is_hdr = bool(item.get("is_header", r == 0))
        if not all(_is_strict_int(v) for v in (r, c, rspan, cspan)):
            raise ValueError(f"VLM table cell[{idx}] has non-integer coordinates.")

        src_text = str(item.get("source") or "").strip()
        tr_text = str(item.get("translated") or "").strip()

        prev_cell = existing_by_rc.get((r, c)) if same_dims else None
        if prev_cell is not None and any(cb.user_locked for cb in prev_cell.blocks):
            # Never overwrite user-locked cell overrides!
            new_cells.append(prev_cell.model_copy(deep=True))
            continue

        if prev_cell is not None and prev_cell.bbox is not None:
            cbox = prev_cell.bbox
        else:
            cx0 = table_bbox.x0 + c * cell_w
            cy0 = table_bbox.y0 + r * cell_h
            cx1 = min(table_bbox.x1, table_bbox.x0 + (c + cspan) * cell_w)
            cy1 = min(table_bbox.y1, table_bbox.y0 + (r + rspan) * cell_h)
            cbox = BBox(x0=cx0, y0=cy0, x1=max(cx0 + 1.0, cx1), y1=max(cy0 + 1.0, cy1))

        base_fs = 8.5
        if prev_cell is not None and prev_cell.blocks and prev_cell.blocks[0].base_style.font_size:
            base_fs = float(prev_cell.blocks[0].base_style.font_size)
        cell_style = TextStyle(bold=is_hdr, font_size=base_fs, color="#000000")

        cell_blocks: list[BlockNode] = []
        if src_text or tr_text:
            cb_id = (
                prev_cell.blocks[0].block_id
                if (prev_cell is not None and prev_cell.blocks)
                else f"{blk.block_id}_vlm_r{r}c{c}"
            )
            eff_src = src_text or tr_text
            translatable = is_translatable_table_cell_text(eff_src)
            src_span = InlineSpan(
                span_id=f"{cb_id}_s0",
                kind=SpanKind.TEXT,
                text=eff_src,
                style=cell_style,
            )
            tr_spans: list[InlineSpan] | None = None
            if translatable and tr_text:
                tr_spans = [
                    InlineSpan(
                        span_id=f"{cb_id}_t0",
                        kind=SpanKind.TEXT,
                        text=tr_text,
                        style=cell_style,
                    )
                ]
            cell_blocks.append(
                BlockNode(
                    block_id=cb_id,
                    block_type=BlockType.PARAGRAPH,
                    section_id=blk.section_id,
                    alignment=Alignment.LEFT,
                    base_style=cell_style,
                    spans=[src_span],
                    translated_spans=tr_spans,
                    translatable=translatable,
                    non_translatable_reason=(
                        None if translatable else "numeric_or_symbol_table_cell"
                    ),
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.PDF_BBOX,
                            order=0,
                            page_index=page_index,
                            bbox=cbox,
                            rotation=rotation,
                        )
                    ],
                    metadata={
                        "in_table": True,
                        "is_table_header": is_hdr,
                        "vlm_enhanced": True,
                    },
                )
            )

        new_cells.append(
            TableCell(
                row=r,
                col=c,
                row_span=rspan,
                col_span=cspan,
                is_header=is_hdr,
                bbox=cbox,
                blocks=cell_blocks,
            )
        )

    # Strict Pydantic grid bounds & non-overlap check BEFORE mutating `blk.table`!
    validated_grid = TableGrid(
        num_rows=raw_rows,
        num_cols=raw_cols,
        cells=new_cells,
        is_three_line=bool(
            data.get(
                "is_three_line",
                existing_grid.is_three_line if existing_grid is not None else True,
            )
        ),
        caption_block_id=existing_grid.caption_block_id if existing_grid is not None else None,
    )
    blk.table = validated_grid
    blk.metadata["vlm_enhanced"] = True
    blk.metadata["vlm_kind"] = "table"
    blk.metadata["table_source"] = "vlm_enhanced"


def _apply_vlm_equation_enhancement(blk: BlockNode, data: dict[str, Any]) -> None:
    """Validate VLM equation JSON and attach LaTeX metadata non-destructively."""
    latex = str(data.get("latex") or "").strip()
    if not latex or len(latex) > 4000:
        raise ValueError("Invalid VLM equation payload: empty or oversized 'latex' field.")
    desc = str(data.get("description") or "").strip()

    blk.metadata["vlm_latex"] = latex
    if desc:
        blk.metadata["vlm_description"] = desc
    blk.metadata["vlm_enhanced"] = True
    blk.metadata["vlm_kind"] = "equation"
    blk.translatable = False
    if blk.spans:
        blk.spans[0].raw_source = latex
    else:
        blk.spans.append(
            InlineSpan(
                span_id=f"{blk.block_id}_vlm_eq0",
                kind=SpanKind.INLINE_MATH,
                text=latex,
                raw_source=latex,
                translatable=False,
            )
        )


def _apply_vlm_figure_enhancement(
    doc_ir: DocumentIR,
    blk: BlockNode | None,
    data: dict[str, Any],
    *,
    page_index: int,
    bbox: BBox,
) -> None:
    """Validate VLM figure annotations and attach non-destructively (artwork untouched)."""
    raw_annots = data.get("annotations")
    summary = str(data.get("summary") or "").strip()
    if raw_annots is not None and not isinstance(raw_annots, list):
        raise ValueError("Invalid VLM figure payload: 'annotations' must be a list.")

    cleaned_annots: list[dict[str, str]] = []
    for item in raw_annots or []:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source") or "").strip()
        tr = str(item.get("translated") or "").strip()
        role = str(item.get("role") or "label").strip().lower()
        if src or tr:
            cleaned_annots.append(
                {
                    "source": src or tr,
                    "translated": tr or src,
                    "role": role[:24] or "label",
                }
            )

    if not cleaned_annots and not summary:
        raise ValueError("VLM figure payload contained neither annotations nor summary.")

    if blk is None:
        # Create a non-destructive FIGURE annotation node without modifying original artwork
        existing_ids = {b.block_id for b in doc_ir.iter_all_blocks()}
        seq = len(doc_ir.blocks)
        new_id = f"p{page_index}_vlm_fig{seq}"
        while new_id in existing_ids:
            seq += 1
            new_id = f"p{page_index}_vlm_fig{seq}"

        page_node = next((p for p in doc_ir.pages if p.page_index == page_index), None)
        rotation = page_node.rotation if page_node is not None else 0
        src_joined = "; ".join(a["source"] for a in cleaned_annots) or summary
        new_blk = BlockNode(
            block_id=new_id,
            block_type=BlockType.FIGURE,
            reading_order=len(doc_ir.blocks),
            spans=[
                InlineSpan(
                    span_id=f"{new_id}_s0",
                    kind=SpanKind.TEXT,
                    text=src_joined,
                    style=TextStyle(font_size=9.0),
                )
            ],
            translatable=False,  # Never redact or overwrite original figure artwork!
            non_translatable_reason="figure_vlm_annotations_non_destructive",
            anchors=[
                SourceAnchor(
                    kind=AnchorKind.PDF_BBOX,
                    order=0,
                    page_index=page_index,
                    bbox=bbox,
                    rotation=rotation,
                )
            ],
            metadata={
                "vlm_enhanced": True,
                "vlm_kind": "figure",
                "vlm_figure_annotations": cleaned_annots,
                "vlm_figure_summary": summary,
            },
        )
        doc_ir.blocks.append(new_blk)
        if page_node is not None:
            page_node.block_ids.append(new_id)
        return

    blk.translatable = False  # Guarantee figure artwork stays intact in in-place PDF
    blk.metadata["vlm_enhanced"] = True
    blk.metadata["vlm_kind"] = "figure"
    blk.metadata["vlm_figure_annotations"] = cleaned_annots
    if summary:
        blk.metadata["vlm_figure_summary"] = summary


async def enhance_pdf_ir_with_vlm(
    doc_ir: DocumentIR,
    source_pdf_path: str | Path,
    vlm_client: AsyncLLMClient | None,
    *,
    options: VlmEnhancementOptions | None = None,
    job_id: str = "",
    cancel_event: asyncio.Event | None = None,
    secrets_to_redact: list[str] | None = None,
) -> VlmEnhancementReport:
    """Enhance hard regions (tables, equations, figures) in `doc_ir` via high-DPI VLM crops.

    Never raises on malformed JSON, timeout, or API error — falls back cleanly to the
    original Track B IR block and logs a redacted warning.
    """
    opts = options or VlmEnhancementOptions()
    if not opts.enabled or vlm_client is None:
        return VlmEnhancementReport(enabled=False)

    candidates = identify_vlm_hard_regions(doc_ir, opts)
    report = VlmEnhancementReport(enabled=True, candidates_found=len(candidates))
    if not candidates:
        return report

    src_path = Path(source_pdf_path).resolve()
    if not src_path.is_file():
        report.warnings.append(f"VLM skipped: source PDF not found ({src_path.name}).")
        return report

    block_map = {b.block_id: b for b in doc_ir.blocks}
    secrets = [s for s in (secrets_to_redact or []) if s]

    pdf_doc = pymupdf.open(str(src_path))
    try:
        for cand in candidates:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("VLM enhancement cancelled.")

            if cand.page_index < 0 or cand.page_index >= len(pdf_doc):
                report.fallbacks += 1
                report.warnings.append(
                    f"VLM fallback ({cand.kind} p{cand.page_index}): page out of range."
                )
                continue

            report.regions_processed += 1
            try:
                page = pdf_doc[cand.page_index]
                png_bytes = crop_region_png(
                    page,
                    cand.bbox,
                    dpi=opts.dpi,
                    padding_pt=opts.padding_pt,
                    max_side_px=opts.max_image_side_px,
                )

                if cand.kind == "table":
                    sys_p, user_p = _build_table_prompt(opts.target_lang)
                elif cand.kind == "equation":
                    sys_p, user_p = _build_equation_prompt(opts.target_lang)
                else:
                    sys_p, user_p = _build_figure_prompt(opts.target_lang)

                resp = await asyncio.wait_for(
                    vlm_client.chat_vision(
                        prompt=user_p,
                        image_png_bytes=png_bytes,
                        system_prompt=sys_p,
                        model=opts.model,
                        temperature=0.0,
                        thinking=False,
                        image_detail=opts.image_detail,
                        stage="vlm",
                        job_id=job_id,
                        doc_id=doc_ir.doc_id,
                    ),
                    timeout=opts.timeout_seconds,
                )

                parsed = _parse_vlm_json_object(resp.content)
                target_blk = block_map.get(cand.block_id) if cand.block_id else None

                if cand.kind == "table":
                    if target_blk is None:
                        raise ValueError("Table block missing from DocumentIR.")
                    _apply_vlm_table_enhancement(
                        target_blk,
                        parsed,
                        page_index=cand.page_index,
                        table_bbox=cand.bbox,
                    )
                    report.tables_enhanced += 1
                elif cand.kind == "equation":
                    if target_blk is None:
                        raise ValueError("Equation block missing from DocumentIR.")
                    _apply_vlm_equation_enhancement(target_blk, parsed)
                    report.equations_enhanced += 1
                else:
                    _apply_vlm_figure_enhancement(
                        doc_ir,
                        target_blk,
                        parsed,
                        page_index=cand.page_index,
                        bbox=cand.bbox,
                    )
                    report.figures_enhanced += 1

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                report.fallbacks += 1
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
                report.warnings.append(
                    f"VLM fallback ({cand.kind} p{cand.page_index} "
                    f"{cand.block_id or 'region'}): {safe_msg}"
                )
    finally:
        pdf_doc.close()

    return report
