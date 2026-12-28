"""Shared utilities, encoding/BOM/EOL preservation, atomic persistence, and result contracts
for Track C structured document formats (DOCX, PPTX, EPUB, Markdown, HTML, SRT).

Guards v1 regressions:
- #27: Strict byte-level preservation of CRLF vs LF line endings and UTF-8 / UTF-16 BOMs.
- #33: Atomic writes via same-directory unique `.part` + fsync + `os.replace`, with Windows
  locked-file fallback (`stem (1).ext`).
"""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.brain.pipeline import TranslationRunResult
from app.db.models import JobStatus
from app.ir.enums import TrackType
from app.ir.models import BlockNode, DocumentIR

FormatMode = Literal["translated", "bilingual"]


@dataclass(frozen=True)
class TextEncodingInfo:
    """Exact byte-level encoding, BOM, and line-ending metadata for text formats."""

    encoding: str
    bom: bytes
    eol: str  # "\r\n" or "\n"


def detect_encoding_and_eol(raw: bytes) -> tuple[str, TextEncodingInfo]:
    """Decode raw text bytes while recording exact BOM (UTF-8 / UTF-16 LE / BE) and EOL (#27)."""
    bom = b""
    if raw.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8"
        bom = b"\xef\xbb\xbf"
        text = raw[3:].decode("utf-8", errors="replace")
    elif raw.startswith(b"\xff\xfe"):
        encoding = "utf-16-le"
        bom = b"\xff\xfe"
        text = raw[2:].decode("utf-16-le", errors="replace")
    elif raw.startswith(b"\xfe\xff"):
        encoding = "utf-16-be"
        bom = b"\xfe\xff"
        text = raw[2:].decode("utf-16-be", errors="replace")
    else:
        encoding = "utf-8"
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")

    crlf_count = text.count("\r\n")
    lf_only_count = text.count("\n") - crlf_count
    eol = "\r\n" if crlf_count > 0 and crlf_count >= lf_only_count else "\n"
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized, TextEncodingInfo(encoding=encoding, bom=bom, eol=eol)


def encode_preserving_encoding_and_eol(text: str, info: TextEncodingInfo) -> bytes:
    """Re-encode LF-normalized `text` using the exact original BOM, encoding, and EOL (#27)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if info.eol == "\r\n":
        normalized = normalized.replace("\n", "\r\n")
    return info.bom + normalized.encode(info.encoding)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    """Atomically persist bytes via same-dir `.part` + `os.replace`, with locked-file fallback."""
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


def get_translated_text_or_source(block: BlockNode) -> str:
    """Return translated plain text when available and non-empty, else source plain text."""
    tr = block.translated_plain_text()
    if tr is not None and tr.strip():
        return tr
    return block.plain_text()


class FormatPipelineOptions(BaseModel):
    """Execution options for Track C structured format translation & lossless writeback."""

    source_lang: str = "auto"
    target_lang: str = "zh"
    build_translated: bool = True
    build_bilingual: bool = True
    save_ir_json: bool = True
    glossary_approved: bool = False
    use_llm_profiling: bool = False


class FormatTranslationResult(BaseModel):
    """Output artifacts and diagnostics from a Track C format pipeline run."""

    doc_id: str
    track: TrackType
    status: JobStatus
    doc: DocumentIR
    translation_result: TranslationRunResult | None = None
    translated_output_path: str | None = None
    bilingual_output_path: str | None = None
    ir_json_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
