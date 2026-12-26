"""Enumerations for the Canonical Document IR."""

from __future__ import annotations

from enum import StrEnum


class TrackType(StrEnum):
    """Input/output processing track for a document."""

    LATEX = "latex"
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    EPUB = "epub"
    MARKDOWN = "markdown"
    HTML = "html"
    SRT = "srt"


class BlockType(StrEnum):
    """Semantic role of a logical document block."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CAPTION = "caption"
    EQUATION_DISPLAY = "equation_display"
    FOOTNOTE = "footnote"
    REFERENCE = "reference"
    CODE = "code"
    HEADER_FOOTER = "header_footer"
    QUOTE = "quote"
    FIGURE = "figure"


class SpanKind(StrEnum):
    """Semantic type of an inline span inside a block."""

    TEXT = "text"
    INLINE_MATH = "inline_math"
    CITE_ANCHOR = "cite_anchor"
    LINK = "link"
    FOOTNOTE_REF = "footnote_ref"
    LATEX_COMMAND = "latex_command"


class AnchorKind(StrEnum):
    """Coordinate/source reference kind for a SourceAnchor."""

    PDF_BBOX = "pdf_bbox"
    LATEX_SPAN = "latex_span"
    DOM_PATH = "dom_path"
    SUBTITLE_CUE = "subtitle_cue"


class Alignment(StrEnum):
    """Horizontal text alignment."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    JUSTIFY = "justify"
    UNKNOWN = "unknown"


class InlineTagKind(StrEnum):
    """Compact XML-like inline tags used in LLM translation payloads."""

    BOLD = "b"
    ITALIC = "i"
    CODE = "code"
    SUP = "sup"
    SUB = "sub"
    STYLED = "s"
    LINK = "link"
    CITE = "cite"
    FOOTNOTE = "fn"
    MATH = "m"
    COMMAND = "cmd"
