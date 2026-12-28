"""Track C · SRT subtitle parser & lossless writeback engine.

Guards v1 lessons #27 & #33:
- Preserves exact encoding & BOM (`UTF-8`, `UTF-8-BOM`, `UTF-16-LE-BOM`, `UTF-16-BE-BOM`),
- Preserves exact line-ending convention (`CRLF` vs `LF`) byte-for-byte,
- Preserves cue indices, timing ranges (`HH:MM:SS,mmm --> HH:MM:SS,mmm` + extra positioning),
  and inline subtitle tags (`<i>`, `<b>`, `<u>`, `<font ...>`, `{\\an8}`),
- Supports `translated` and `bilingual` (source + translation stacked) output atomically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.ir.enums import AnchorKind, BlockType, SpanKind, TrackType
from app.ir.models import (
    BlockNode,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    SourceAnchor,
    TextStyle,
)
from app.languages import detect_language, should_translate_text

from .common import (
    FormatMode,
    TextEncodingInfo,
    atomic_write_bytes,
    detect_encoding_and_eol,
    encode_preserving_encoding_and_eol,
    sha256_bytes,
)

_TIMING_RE = re.compile(
    r"^\s*\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,.]\d{3}(?:\s+.*)?$"
)
_ASS_OVERRIDE_RE = re.compile(r"(\{\\[^}]+\}|</?(?:i|b|u|font\b[^>]*)>)", re.IGNORECASE)


@dataclass
class SrtCue:
    """Single parsed SRT subtitle cue preserving exact header & timing."""

    cue_index: int
    index_line: str
    timing_line: str
    text_lines: list[str]
    block_id: str | None = None


@dataclass
class ParsedSrtDocument:
    """Canonical `DocumentIR` plus raw cues and exact encoding/BOM/EOL metadata."""

    source_path: Path | None
    encoding_info: TextEncodingInfo
    trailing_newline: bool
    cues: list[SrtCue] = field(default_factory=list)
    doc: DocumentIR = field(default=None)  # type: ignore[assignment]


def _parse_srt_spans(text: str, *, block_id: str) -> list[InlineSpan]:
    """Tokenize SRT cue text while protecting ASS/HTML subtitle tags cleanly."""
    spans: list[InlineSpan] = []
    seq = 0

    def _next_sid() -> str:
        nonlocal seq
        sid = f"{block_id}_s{seq}"
        seq += 1
        return sid

    pos = 0
    for m in _ASS_OVERRIDE_RE.finditer(text):
        if m.start() > pos:
            spans.append(
                InlineSpan(
                    span_id=_next_sid(),
                    kind=SpanKind.TEXT,
                    text=text[pos : m.start()],
                )
            )
        spans.append(
            InlineSpan(
                span_id=_next_sid(),
                kind=SpanKind.LATEX_COMMAND,
                text="",
                raw_source=m.group(0),
                translatable=False,
            )
        )
        pos = m.end()

    if pos < len(text):
        spans.append(
            InlineSpan(
                span_id=_next_sid(),
                kind=SpanKind.TEXT,
                text=text[pos:],
                style=TextStyle(),
            )
        )
    return spans


def _spans_to_srt_text(spans: list[InlineSpan]) -> str:
    parts: list[str] = []
    for sp in spans:
        if sp.kind == SpanKind.LATEX_COMMAND:
            parts.append(sp.raw_source if sp.raw_source is not None else sp.text)
        else:
            parts.append(sp.text or "")
    return "".join(parts)


def parse_srt_string_to_ir(
    raw_text: str,
    *,
    encoding_info: TextEncodingInfo | None = None,
    source_path: Path | None = None,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedSrtDocument:
    """Parse LF-normalized SRT content into Canonical `DocumentIR`."""
    enc_info = encoding_info or TextEncodingInfo(encoding="utf-8", bom=b"", eol="\n")
    trailing_nl = raw_text.endswith("\n")

    # Split into cue blocks separated by one or more blank (or whitespace-only) lines
    raw_chunks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", raw_text.strip("\n"))
    cues: list[SrtCue] = []
    blocks: list[BlockNode] = []

    for c_idx, chunk in enumerate(raw_chunks):
        lines = chunk.split("\n")
        if not lines or not any(ln.strip() for ln in lines):
            continue
        # Locate timing line (usually line 1, occasionally line 0 if index omitted)
        t_idx = next((i for i, ln in enumerate(lines) if _TIMING_RE.match(ln)), None)
        if t_idx is None:
            continue
        index_line = lines[t_idx - 1].strip() if t_idx >= 1 else str(c_idx + 1)
        timing_line = lines[t_idx].strip()
        text_lines = lines[t_idx + 1 :]
        joined_text = "\n".join(text_lines)

        bid = f"srt_cue_{c_idx}"
        spans = _parse_srt_spans(joined_text, block_id=bid)
        plain = "".join(s.text for s in spans).strip()
        translatable = bool(plain) and should_translate_text(
            plain, source_lang=source_lang, target_lang=target_lang
        )

        cue = SrtCue(
            cue_index=c_idx,
            index_line=index_line,
            timing_line=timing_line,
            text_lines=text_lines,
            block_id=bid if spans else None,
        )
        cues.append(cue)

        if spans:
            blocks.append(
                BlockNode(
                    block_id=bid,
                    block_type=BlockType.PARAGRAPH,
                    reading_order=len(blocks),
                    spans=spans,
                    translatable=translatable,
                    non_translatable_reason=None if translatable else "non_translatable",
                    anchors=[
                        SourceAnchor(
                            kind=AnchorKind.SUBTITLE_CUE,
                            order=0,
                            item_index=c_idx,
                        )
                    ],
                    metadata={"timing": timing_line, "cue_number": index_line},
                )
            )

    eff_src = source_lang
    if eff_src == "auto":
        sample = "\n".join(b.plain_text() for b in blocks[:30] if b.translatable)
        eff_src = detect_language(sample)

    sha = sha256_bytes(raw_text.encode("utf-8"))
    doc_ir = DocumentIR(
        doc_id=f"srt_{sha[:16]}",
        metadata=DocumentMetadata(
            title=source_path.stem if source_path else "subtitles",
            source_lang=eff_src,
            target_lang=target_lang,
            track=TrackType.SRT,
            source_path=str(source_path) if source_path else None,
            source_sha256=sha,
        ),
        blocks=blocks,
    )
    return ParsedSrtDocument(
        source_path=source_path,
        encoding_info=enc_info,
        trailing_newline=trailing_nl,
        cues=cues,
        doc=doc_ir,
    )


def parse_srt_to_ir(
    srt_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> ParsedSrtDocument:
    """Load and parse an SRT file preserving UTF-8 / UTF-16 BOM and CRLF/LF (#27)."""
    path = Path(srt_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SRT file not found: {path}")
    text, enc_info = detect_encoding_and_eol(path.read_bytes())
    return parse_srt_string_to_ir(
        text,
        encoding_info=enc_info,
        source_path=path,
        source_lang=source_lang,
        target_lang=target_lang,
    )


def render_srt_string_from_ir(
    parsed: ParsedSrtDocument,
    *,
    mode: FormatMode = "translated",
) -> str:
    """Render SRT cues in `translated` or `bilingual` mode preserving exact cue timing."""
    by_id = {b.block_id: b for b in parsed.doc.blocks}
    out_chunks: list[str] = []

    for cue in parsed.cues:
        orig_body = "\n".join(cue.text_lines)
        blk = by_id.get(cue.block_id) if cue.block_id else None
        if blk is not None and blk.translatable and blk.translated_spans is not None:
            tr_body = re.sub(
                r"(?:\n[ \t]*){2,}", "\n", _spans_to_srt_text(blk.translated_spans).strip()
            )
            if tr_body:
                if mode == "bilingual":
                    body = f"{orig_body}\n{tr_body}" if orig_body.strip() else tr_body
                elif mode == "translated":
                    body = tr_body
                else:
                    raise ValueError(f"Unsupported SRT mode: {mode!r}")
            else:
                body = orig_body
        else:
            body = orig_body
        out_chunks.append(f"{cue.index_line}\n{cue.timing_line}\n{body}")

    result = "\n\n".join(out_chunks)
    if parsed.trailing_newline:
        result += "\n"
    return result


def write_srt_from_ir(
    parsed: ParsedSrtDocument,
    output_path: str | Path,
    *,
    mode: FormatMode = "translated",
) -> Path:
    """Persist SRT atomically preserving exact original BOM (UTF-8 / UTF-16) and EOL (#27, #33)."""
    rendered = render_srt_string_from_ir(parsed, mode=mode)
    payload = encode_preserving_encoding_and_eol(rendered, parsed.encoding_info)
    return atomic_write_bytes(output_path, payload)
