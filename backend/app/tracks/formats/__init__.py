"""Track C: Unified structured document formats (DOCX / PPTX / EPUB / Markdown / HTML / SRT)."""

from .common import (
    FormatMode,
    FormatPipelineOptions,
    FormatTranslationResult,
    TextEncodingInfo,
    atomic_write_bytes,
    detect_encoding_and_eol,
    encode_preserving_encoding_and_eol,
)
from .docx_track import ParsedDocxDocument, parse_docx_to_ir, write_docx_from_ir
from .epub_track import ParsedEpubDocument, parse_epub_to_ir, write_epub_from_ir
from .html_track import (
    ParsedHtmlDocument,
    parse_html_string_to_ir,
    parse_html_to_ir,
    render_html_string_from_ir,
    write_html_from_ir,
)
from .markdown_track import (
    ParsedMarkdownDocument,
    parse_markdown_string_to_ir,
    parse_markdown_to_ir,
    render_markdown_string_from_ir,
    write_markdown_from_ir,
)
from .pipeline import (
    EXTENSION_TO_TRACK,
    TrackCFormatPipeline,
    detect_track_for_path,
    parse_format_to_ir,
    write_format_from_ir,
)
from .pptx_track import ParsedPptxDocument, parse_pptx_to_ir, write_pptx_from_ir
from .srt_track import (
    ParsedSrtDocument,
    SrtCue,
    parse_srt_string_to_ir,
    parse_srt_to_ir,
    render_srt_string_from_ir,
    write_srt_from_ir,
)

TRACK_C_VERSION = "1.0.0"

__all__ = [
    "EXTENSION_TO_TRACK",
    "TRACK_C_VERSION",
    "FormatMode",
    "FormatPipelineOptions",
    "FormatTranslationResult",
    "ParsedDocxDocument",
    "ParsedEpubDocument",
    "ParsedHtmlDocument",
    "ParsedMarkdownDocument",
    "ParsedPptxDocument",
    "ParsedSrtDocument",
    "SrtCue",
    "TextEncodingInfo",
    "TrackCFormatPipeline",
    "atomic_write_bytes",
    "detect_encoding_and_eol",
    "detect_track_for_path",
    "encode_preserving_encoding_and_eol",
    "parse_docx_to_ir",
    "parse_epub_to_ir",
    "parse_format_to_ir",
    "parse_html_string_to_ir",
    "parse_html_to_ir",
    "parse_markdown_string_to_ir",
    "parse_markdown_to_ir",
    "parse_pptx_to_ir",
    "parse_srt_string_to_ir",
    "parse_srt_to_ir",
    "render_html_string_from_ir",
    "render_markdown_string_from_ir",
    "render_srt_string_from_ir",
    "write_docx_from_ir",
    "write_epub_from_ir",
    "write_format_from_ir",
    "write_html_from_ir",
    "write_markdown_from_ir",
    "write_pptx_from_ir",
    "write_srt_from_ir",
]
