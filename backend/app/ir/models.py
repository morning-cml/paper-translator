"""Canonical Document IR data models and structural integrity contracts."""

from __future__ import annotations

import math
import os
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator, model_validator

from .enums import Alignment, AnchorKind, BlockType, SpanKind, TrackType

if TYPE_CHECKING:
    from .inline_tags import TaggedTextPayload

IR_SCHEMA_VERSION = "1.0.0"

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VALID_ROTATIONS = {0, 90, 180, 270}
_ATOMIC_SPAN_KINDS = {
    SpanKind.INLINE_MATH,
    SpanKind.CITE_ANCHOR,
    SpanKind.FOOTNOTE_REF,
    SpanKind.LATEX_COMMAND,
}


def _require_non_blank(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank or whitespace-only.")
    return value


def _require_finite_positive(value: float, field_name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be a finite number > 0, got {value!r}.")
    return float(value)


class BBox(BaseModel):
    """Axis-aligned 2D bounding box in top-left origin coordinates (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Bounding box coordinates must be finite numbers.")
        return float(value)

    @model_validator(mode="after")
    def _validate_order(self) -> BBox:
        if self.x1 < self.x0:
            raise ValueError(f"BBox x1 ({self.x1}) must be >= x0 ({self.x0}).")
        if self.y1 < self.y0:
            raise ValueError(f"BBox y1 ({self.y1}) must be >= y0 ({self.y0}).")
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    def normalized(self, page_width: float, page_height: float) -> BBox:
        if page_width <= 0 or page_height <= 0:
            raise ValueError("page_width and page_height must be > 0.")
        return BBox(
            x0=self.x0 / page_width,
            y0=self.y0 / page_height,
            x1=self.x1 / page_width,
            y1=self.y1 / page_height,
        )

    def iou(self, other: BBox) -> float:
        ix = max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))
        iy = max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0))
        inter = ix * iy
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


class SourceAnchor(BaseModel):
    """Physical location of a block (or fragment of a split block) in the source document."""

    kind: AnchorKind
    order: int = Field(default=0, ge=0)

    # Track B (PDF)
    page_index: int | None = Field(default=None, ge=0)
    bbox: BBox | None = None
    column_index: int | None = Field(default=None, ge=0)
    rotation: int = 0

    # Track A (LaTeX)
    file_path: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    start_col: int | None = Field(default=None, ge=0)
    end_col: int | None = Field(default=None, ge=0)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)

    # Track C (DOCX/PPTX/EPUB/MD/HTML/SRT)
    xpath_or_selector: str | None = None
    item_index: int | None = Field(default=None, ge=0)

    @field_validator("rotation")
    @classmethod
    def _validate_rotation(cls, value: int) -> int:
        if value not in _VALID_ROTATIONS:
            raise ValueError(f"rotation must be one of {sorted(_VALID_ROTATIONS)}, got {value}.")
        return value

    @model_validator(mode="after")
    def _validate_by_kind(self) -> SourceAnchor:
        if self.kind == AnchorKind.PDF_BBOX:
            if self.page_index is None or self.bbox is None:
                raise ValueError("PDF_BBOX anchor requires both page_index and bbox.")
        elif self.kind == AnchorKind.LATEX_SPAN:
            if not self.file_path or not self.file_path.strip():
                raise ValueError("LATEX_SPAN anchor requires a non-empty file_path.")
            if (self.start_line is None) != (self.end_line is None):
                raise ValueError(
                    "LATEX_SPAN anchor requires both start_line and end_line when either is set."
                )
            if (self.char_start is None) != (self.char_end is None):
                raise ValueError(
                    "LATEX_SPAN anchor requires both char_start and char_end when either is set."
                )
            has_lines = self.start_line is not None and self.end_line is not None
            has_chars = self.char_start is not None and self.char_end is not None
            if (self.start_col is not None or self.end_col is not None) and not has_lines:
                raise ValueError(
                    "LATEX_SPAN anchor start_col/end_col requires start_line and end_line."
                )
            if not has_lines and not has_chars:
                raise ValueError(
                    "LATEX_SPAN anchor requires either (start_line, end_line) "
                    "or (char_start, char_end)."
                )
            if has_lines and self.end_line < self.start_line:  # type: ignore[operator]
                raise ValueError("LATEX_SPAN end_line must be >= start_line.")
            if (
                has_lines
                and self.start_line == self.end_line
                and self.start_col is not None
                and self.end_col is not None
                and self.end_col < self.start_col
            ):
                raise ValueError("LATEX_SPAN end_col must be >= start_col on the same line.")
            if has_chars and self.char_end < self.char_start:  # type: ignore[operator]
                raise ValueError("LATEX_SPAN char_end must be >= char_start.")
        elif self.kind == AnchorKind.DOM_PATH:
            if not self.xpath_or_selector or not self.xpath_or_selector.strip():
                raise ValueError("DOM_PATH anchor requires a non-empty xpath_or_selector.")
        elif self.kind == AnchorKind.SUBTITLE_CUE and self.item_index is None:
            raise ValueError("SUBTITLE_CUE anchor requires item_index.")
        return self


class TextStyle(BaseModel):
    """Rich inline or block-default typography attributes."""

    bold: bool = False
    italic: bool = False
    monospace: bool = False
    underline: bool = False
    strikethrough: bool = False
    superscript: bool = False
    subscript: bool = False
    color: str | None = None
    font_name: str | None = None
    font_size: float | None = Field(default=None, gt=0.0)

    @field_validator("font_size")
    @classmethod
    def _validate_font_size(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return _require_finite_positive(value, "font_size")

    @field_validator("color")
    @classmethod
    def _validate_color(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _HEX_COLOR_RE.match(value):
            raise ValueError(f"color must be #RRGGBB hex string, got {value!r}.")
        return value.upper()

    @model_validator(mode="after")
    def _validate_script_position(self) -> TextStyle:
        if self.superscript and self.subscript:
            raise ValueError("TextStyle cannot be both superscript and subscript.")
        return self


class InlineSpan(BaseModel):
    """Atomic inline unit: styled text, link, citation anchor, math, or command."""

    span_id: str = Field(min_length=1)
    kind: SpanKind = SpanKind.TEXT
    text: str = ""
    style: TextStyle = Field(default_factory=TextStyle)
    raw_source: str | None = None
    href: str | None = None
    target_page: int | None = Field(default=None, ge=0)
    target_dest: str | None = None
    bbox: BBox | None = None
    translatable: bool | None = None

    @field_validator("span_id")
    @classmethod
    def _validate_span_id(cls, value: str) -> str:
        return _require_non_blank(value, "span_id")

    @model_validator(mode="after")
    def _normalize_translatable_and_link(self) -> InlineSpan:
        if self.translatable is None:
            self.translatable = self.kind not in _ATOMIC_SPAN_KINDS
        if self.kind in {SpanKind.INLINE_MATH, SpanKind.LATEX_COMMAND} and self.translatable:
            raise ValueError(f"Span of kind {self.kind.value!r} cannot be translatable.")
        if (
            self.kind == SpanKind.LINK
            and self.href is None
            and self.target_page is None
            and self.target_dest is None
        ):
            raise ValueError(
                "LINK span requires at least one of href, target_page, or target_dest."
            )
        return self


class TableCell(BaseModel):
    """Single cell inside a TableGrid, supporting row/column spans and nested blocks."""

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    is_header: bool = False
    alignment: Alignment = Alignment.UNKNOWN
    bbox: BBox | None = None
    blocks: list[BlockNode] = Field(default_factory=list)


class TableGrid(BaseModel):
    """Explicit grid representation for ruled and booktabs three-line tables."""

    num_rows: int = Field(ge=0)
    num_cols: int = Field(ge=0)
    cells: list[TableCell] = Field(default_factory=list)
    is_three_line: bool = False
    caption_block_id: str | None = None

    @model_validator(mode="after")
    def _validate_grid_bounds_and_non_overlap(self) -> TableGrid:
        occupied: dict[tuple[int, int], int] = {}
        for idx, cell in enumerate(self.cells):
            if cell.row + cell.row_span > self.num_rows:
                raise ValueError(
                    f"TableCell[{idx}] row range [{cell.row}, {cell.row + cell.row_span}) "
                    f"exceeds num_rows={self.num_rows}."
                )
            if cell.col + cell.col_span > self.num_cols:
                raise ValueError(
                    f"TableCell[{idx}] col range [{cell.col}, {cell.col + cell.col_span}) "
                    f"exceeds num_cols={self.num_cols}."
                )
            for r in range(cell.row, cell.row + cell.row_span):
                for c in range(cell.col, cell.col + cell.col_span):
                    if (r, c) in occupied:
                        raise ValueError(
                            f"TableCell[{idx}] overlaps with TableCell[{occupied[(r, c)]}] "
                            f"at grid position ({r}, {c})."
                        )
                    occupied[(r, c)] = idx
        return self


class BlockNode(BaseModel):
    """Logical block in reading order, supporting multi-anchor split spans and tables."""

    block_id: str = Field(min_length=1)
    block_type: BlockType
    section_id: str | None = None
    reading_order: int = Field(default=0, ge=0)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    alignment: Alignment = Alignment.UNKNOWN
    base_style: TextStyle = Field(default_factory=TextStyle)
    spans: list[InlineSpan] = Field(default_factory=list)
    translated_spans: list[InlineSpan] | None = None
    table: TableGrid | None = None
    translatable: bool = True
    non_translatable_reason: str | None = None
    anchors: list[SourceAnchor] = Field(default_factory=list)
    user_locked: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("block_id")
    @classmethod
    def _validate_block_id(cls, value: str) -> str:
        return _require_non_blank(value, "block_id")

    @model_validator(mode="after")
    def _validate_block_consistency(self) -> BlockNode:
        if self.table is not None and self.block_type != BlockType.TABLE:
            raise ValueError(
                "Only blocks of type 'table' may attach a TableGrid, "
                f"got {self.block_type.value!r}."
            )
        if self.heading_level is not None and self.block_type not in {
            BlockType.HEADING,
            BlockType.TITLE,
        }:
            raise ValueError(
                f"heading_level is only valid on 'heading' or 'title' blocks, "
                f"got {self.block_type.value!r}."
            )
        seen_span_ids: set[str] = set()
        for span in self.spans:
            if span.span_id in seen_span_ids:
                raise ValueError(
                    f"Duplicate span_id {span.span_id!r} inside block {self.block_id!r}."
                )
            seen_span_ids.add(span.span_id)
        if self.translated_spans is not None:
            seen_tr_ids: set[str] = set()
            for span in self.translated_spans:
                if span.span_id in seen_tr_ids:
                    raise ValueError(
                        f"Duplicate translated span_id {span.span_id!r} "
                        f"inside block {self.block_id!r}."
                    )
                seen_tr_ids.add(span.span_id)
        return self

    def plain_text(self) -> str:
        """Concatenate visible text from source spans."""
        return "".join(span.text for span in self.spans)

    def translated_plain_text(self) -> str | None:
        """Concatenate visible text from translated spans if available."""
        if self.translated_spans is None:
            return None
        return "".join(span.text for span in self.translated_spans)

    def to_tagged_text(self) -> TaggedTextPayload:
        """Serialize inline spans to the compact LLM inline semantic tag protocol."""
        from .inline_tags import serialize_spans_to_tagged_text

        return serialize_spans_to_tagged_text(self.spans, base_style=self.base_style)

    def apply_tagged_translation(
        self,
        tagged_text: str,
        *,
        strict_protected_text: bool = True,
        allow_empty_translatable: bool = False,
    ) -> list[InlineSpan]:
        """Validate LLM tagged output and attach reconstructed rich translated_spans."""
        from .inline_tags import reconstruct_spans_from_tagged_text

        payload = self.to_tagged_text()
        reconstructed = reconstruct_spans_from_tagged_text(
            tagged_text,
            payload.tag_map,
            strict_protected_text=strict_protected_text,
            allow_empty_translatable=allow_empty_translatable,
        )
        self.translated_spans = reconstructed
        return reconstructed


class SectionNode(BaseModel):
    """Node in the document's hierarchical section outline."""

    section_id: str = Field(min_length=1)
    title: str
    translated_title: str | None = None
    level: int = Field(default=1, ge=1, le=6)
    number: str | None = None
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)
    page_start: int | None = Field(default=None, ge=0)
    page_end: int | None = Field(default=None, ge=0)

    @field_validator("section_id")
    @classmethod
    def _validate_section_id(cls, value: str) -> str:
        return _require_non_blank(value, "section_id")

    @model_validator(mode="after")
    def _validate_page_range(self) -> SectionNode:
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError(
                f"Section {self.section_id!r} page_end ({self.page_end}) "
                f"must be >= page_start ({self.page_start})."
            )
        return self


class PageNode(BaseModel):
    """Physical page geometry and block index (primarily for PDF/PPTX tracks)."""

    page_index: int = Field(ge=0)
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    rotation: int = 0
    is_scanned: bool = False
    block_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("width", "height")
    @classmethod
    def _validate_dimensions(cls, value: float) -> float:
        return _require_finite_positive(value, "page dimension")

    @field_validator("rotation")
    @classmethod
    def _validate_rotation(cls, value: int) -> int:
        if value not in _VALID_ROTATIONS:
            raise ValueError(
                f"Page rotation must be one of {sorted(_VALID_ROTATIONS)}, got {value}."
            )
        return value


class DocumentMetadata(BaseModel):
    """Top-level bibliographic, language, track, and provenance metadata."""

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    source_lang: str = Field(default="en", min_length=2)
    target_lang: str = Field(default="zh", min_length=2)
    domain: str | None = None
    track: TrackType
    source_path: str | None = None
    source_sha256: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_lang", "target_lang")
    @classmethod
    def _validate_lang_code(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError(f"Language code must have >= 2 non-space characters, got {value!r}.")
        return cleaned

    @field_validator("source_sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _SHA256_RE.match(value):
            raise ValueError("source_sha256 must be a 64-character hex string.")
        return value.lower()


def _iter_blocks_recursive(blocks: list[BlockNode]) -> list[BlockNode]:
    result: list[BlockNode] = []
    for block in blocks:
        result.append(block)
        if block.table is not None:
            for cell in block.table.cells:
                result.extend(_iter_blocks_recursive(cell.blocks))
    return result


class DocumentIR(BaseModel):
    """Canonical Document Intermediate Representation shared across all tracks."""

    schema_version: str = IR_SCHEMA_VERSION
    doc_id: str = Field(min_length=1)
    metadata: DocumentMetadata
    sections: list[SectionNode] = Field(default_factory=list)
    pages: list[PageNode] = Field(default_factory=list)
    blocks: list[BlockNode] = Field(default_factory=list)

    @field_validator("doc_id")
    @classmethod
    def _validate_doc_id(cls, value: str) -> str:
        return _require_non_blank(value, "doc_id")

    @model_validator(mode="after")
    def _validate_referential_integrity(self) -> DocumentIR:
        # 1. Unique section_ids & acyclic hierarchy (checking both parent_id and child_ids)
        section_map: dict[str, SectionNode] = {}
        for sec in self.sections:
            if sec.section_id in section_map:
                raise ValueError(f"Duplicate section_id {sec.section_id!r}.")
            section_map[sec.section_id] = sec

        for sec in self.sections:
            if sec.parent_id is not None and sec.parent_id not in section_map:
                raise ValueError(
                    f"Section {sec.section_id!r} references missing parent_id {sec.parent_id!r}."
                )
            seen_children: set[str] = set()
            for child_id in sec.child_ids:
                if child_id not in section_map:
                    raise ValueError(
                        f"Section {sec.section_id!r} references missing child_id {child_id!r}."
                    )
                if child_id == sec.section_id:
                    raise ValueError(
                        f"Cycle detected in section hierarchy: {sec.section_id!r} "
                        f"lists itself in child_ids."
                    )
                if child_id in seen_children:
                    raise ValueError(
                        f"Duplicate child_id {child_id!r} in section {sec.section_id!r}."
                    )
                seen_children.add(child_id)
                child_parent = section_map[child_id].parent_id
                if child_parent is not None and child_parent != sec.section_id:
                    raise ValueError(
                        f"Section {sec.section_id!r} lists child {child_id!r} whose "
                        f"parent_id is {child_parent!r}."
                    )
            # Cycle detection walking parent chain
            visited: set[str] = {sec.section_id}
            cur = sec.parent_id
            while cur is not None:
                if cur in visited:
                    raise ValueError(f"Cycle detected in section hierarchy at {cur!r}.")
                visited.add(cur)
                cur = section_map[cur].parent_id

        # Cycle detection walking child_ids graph (3-color DFS)
        color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def _dfs_children(sid: str) -> None:
            color[sid] = 1
            for cid in section_map[sid].child_ids:
                state = color.get(cid, 0)
                if state == 1:
                    raise ValueError(
                        f"Cycle detected in section child_ids hierarchy at {cid!r}."
                    )
                if state == 0:
                    _dfs_children(cid)
            color[sid] = 2

        for sid in section_map:
            if color.get(sid, 0) == 0:
                _dfs_children(sid)

        # 2. Unique page_index
        page_map: dict[int, PageNode] = {}
        for page in self.pages:
            if page.page_index in page_map:
                raise ValueError(f"Duplicate page_index {page.page_index}.")
            page_map[page.page_index] = page

        if page_map:
            for sec in self.sections:
                if sec.page_start is not None and sec.page_start not in page_map:
                    raise ValueError(
                        f"Section {sec.section_id!r} references missing "
                        f"page_start {sec.page_start}."
                    )
                if sec.page_end is not None and sec.page_end not in page_map:
                    raise ValueError(
                        f"Section {sec.section_id!r} references missing "
                        f"page_end {sec.page_end}."
                    )

        # 3. Unique block_ids (including nested table-cell blocks)
        all_blocks = _iter_blocks_recursive(self.blocks)
        block_map: dict[str, BlockNode] = {}
        for block in all_blocks:
            if block.block_id in block_map:
                raise ValueError(f"Duplicate block_id {block.block_id!r}.")
            block_map[block.block_id] = block

        # 4. Cross-references on blocks, anchors, tables, sections, pages
        for block in all_blocks:
            if block.section_id is not None and block.section_id not in section_map:
                raise ValueError(
                    f"Block {block.block_id!r} references missing section_id {block.section_id!r}."
                )
            if (
                block.table is not None
                and block.table.caption_block_id is not None
                and block.table.caption_block_id not in block_map
            ):
                raise ValueError(
                    f"Table in block {block.block_id!r} references missing caption_block_id "
                    f"{block.table.caption_block_id!r}."
                )
            if page_map:
                for anchor in block.anchors:
                    if anchor.kind == AnchorKind.PDF_BBOX and anchor.page_index not in page_map:
                        raise ValueError(
                            f"Block {block.block_id!r} PDF_BBOX anchor references missing "
                            f"page_index {anchor.page_index}."
                        )

        for sec in self.sections:
            for bid in sec.block_ids:
                if bid not in block_map:
                    raise ValueError(
                        f"Section {sec.section_id!r} references missing block_id {bid!r}."
                    )

        for page in self.pages:
            for bid in page.block_ids:
                if bid not in block_map:
                    raise ValueError(
                        f"Page {page.page_index} references missing block_id {bid!r}."
                    )

        return self

    def iter_all_blocks(self) -> list[BlockNode]:
        """Return all top-level and nested table-cell blocks in traversal order."""
        return _iter_blocks_recursive(self.blocks)

    def get_block(self, block_id: str) -> BlockNode | None:
        for block in self.iter_all_blocks():
            if block.block_id == block_id:
                return block
        return None

    def get_section(self, section_id: str) -> SectionNode | None:
        for sec in self.sections:
            if sec.section_id == section_id:
                return sec
        return None

    def section_path(self, block_id: str) -> list[SectionNode]:
        """Return ancestor-to-leaf section path for a given block_id."""
        block = self.get_block(block_id)
        if block is None or block.section_id is None:
            return []
        sec_map = {sec.section_id: sec for sec in self.sections}
        path: list[SectionNode] = []
        cur = block.section_id
        while cur is not None:
            sec = sec_map[cur]
            path.append(sec)
            cur = sec.parent_id
        path.reverse()
        return path

    def to_json(self, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> DocumentIR:
        return cls.model_validate_json(raw)

    def save_json_atomic(self, path: str | Path, indent: int | None = 2) -> Path:
        """Atomically persist DocumentIR JSON via same-directory unique .part file + os.replace."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        payload = self.to_json(indent=indent)
        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> DocumentIR:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# Resolve forward references between BlockNode, TableGrid, and TableCell.
TableCell.model_rebuild()
TableGrid.model_rebuild()
BlockNode.model_rebuild()
DocumentIR.model_rebuild()
