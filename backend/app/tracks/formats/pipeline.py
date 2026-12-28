"""Unified Track C Format Dispatcher & End-to-End Pipeline (DOCX/PPTX/EPUB/MD/HTML/SRT)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.brain.pipeline import TranslationBrain
from app.db.models import JobStatus
from app.ir.enums import TrackType

from .common import FormatPipelineOptions, FormatTranslationResult
from .docx_track import ParsedDocxDocument, parse_docx_to_ir, write_docx_from_ir
from .epub_track import ParsedEpubDocument, parse_epub_to_ir, write_epub_from_ir
from .html_track import ParsedHtmlDocument, parse_html_to_ir, write_html_from_ir
from .markdown_track import ParsedMarkdownDocument, parse_markdown_to_ir, write_markdown_from_ir
from .pptx_track import ParsedPptxDocument, parse_pptx_to_ir, write_pptx_from_ir
from .srt_track import ParsedSrtDocument, parse_srt_to_ir, write_srt_from_ir

EXTENSION_TO_TRACK: dict[str, TrackType] = {
    ".docx": TrackType.DOCX,
    ".pptx": TrackType.PPTX,
    ".epub": TrackType.EPUB,
    ".md": TrackType.MARKDOWN,
    ".markdown": TrackType.MARKDOWN,
    ".html": TrackType.HTML,
    ".htm": TrackType.HTML,
    ".xhtml": TrackType.HTML,
    ".srt": TrackType.SRT,
}

ParsedFormatDocument = (
    ParsedDocxDocument
    | ParsedPptxDocument
    | ParsedEpubDocument
    | ParsedMarkdownDocument
    | ParsedHtmlDocument
    | ParsedSrtDocument
)


def detect_track_for_path(path: str | Path) -> TrackType:
    """Infer Track C `TrackType` from a file extension or raise `ValueError`."""
    ext = Path(path).suffix.lower()
    track = EXTENSION_TO_TRACK.get(ext)
    if track is None:
        supported = ", ".join(sorted(EXTENSION_TO_TRACK))
        raise ValueError(f"Unsupported Track C extension {ext!r}. Supported: {supported}")
    return track


def parse_format_to_ir(
    source_path: str | Path,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
    track: TrackType | None = None,
) -> tuple[TrackType, ParsedFormatDocument]:
    """Dispatch any supported Track C file into Canonical `DocumentIR`."""
    path = Path(source_path).resolve()
    resolved_track = track or detect_track_for_path(path)
    if resolved_track == TrackType.DOCX:
        return resolved_track, parse_docx_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    if resolved_track == TrackType.PPTX:
        return resolved_track, parse_pptx_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    if resolved_track == TrackType.EPUB:
        return resolved_track, parse_epub_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    if resolved_track == TrackType.MARKDOWN:
        return resolved_track, parse_markdown_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    if resolved_track == TrackType.HTML:
        return resolved_track, parse_html_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    if resolved_track == TrackType.SRT:
        return resolved_track, parse_srt_to_ir(
            path, source_lang=source_lang, target_lang=target_lang
        )
    raise ValueError(f"Unsupported Track C format: {resolved_track!r}")


def write_format_from_ir(
    track: TrackType,
    parsed: Any,
    output_path: str | Path,
    *,
    mode: str = "translated",
) -> Path:
    """Write translated or bilingual Track C output atomically."""
    if track == TrackType.DOCX:
        return write_docx_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    if track == TrackType.PPTX:
        return write_pptx_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    if track == TrackType.EPUB:
        return write_epub_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    if track == TrackType.MARKDOWN:
        return write_markdown_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    if track == TrackType.HTML:
        return write_html_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    if track == TrackType.SRT:
        return write_srt_from_ir(parsed, output_path, mode=mode)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported Track C format: {track!r}")


class TrackCFormatPipeline:
    """End-to-end unified Track C orchestrator wired to M1 `TranslationBrain`."""

    def __init__(self, brain: TranslationBrain) -> None:
        self.brain = brain

    async def run(
        self,
        source_path: str | Path,
        output_dir: str | Path,
        *,
        options: FormatPipelineOptions | None = None,
        track: TrackType | None = None,
        job_id: str | None = None,
        progress_cb: Callable[[int, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        output_stem: str | None = None,
    ) -> FormatTranslationResult:
        """Parse any Track C document, translate via `TranslationBrain`, and emit outputs."""
        opts = options or FormatPipelineOptions(
            source_lang=self.brain.config.source_lang,
            target_lang=self.brain.config.target_lang,
        )
        src = Path(source_path).resolve()
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stem = output_stem or src.stem
        ext = src.suffix

        resolved_track, parsed = parse_format_to_ir(
            src,
            source_lang=opts.source_lang,
            target_lang=opts.target_lang,
            track=track,
        )

        tr_result = await self.brain.translate_document(
            parsed.doc,
            job_id=job_id,
            glossary_approved=opts.glossary_approved,
            use_llm_profiling=opts.use_llm_profiling,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            ir_path = (
                str(parsed.doc.save_json_atomic(out_root / f"{stem}_ir.json"))
                if opts.save_ir_json
                else None
            )
            return FormatTranslationResult(
                doc_id=parsed.doc.doc_id,
                track=resolved_track,
                status=tr_result.status,
                doc=parsed.doc,
                translation_result=tr_result,
                ir_json_path=ir_path,
            )

        tr_out: str | None = None
        bi_out: str | None = None
        if opts.build_translated:
            tr_out = str(
                write_format_from_ir(
                    resolved_track,
                    parsed,
                    out_root / f"{stem}_{opts.target_lang}{ext}",
                    mode="translated",
                )
            )
        if opts.build_bilingual:
            bi_out = str(
                write_format_from_ir(
                    resolved_track,
                    parsed,
                    out_root / f"{stem}_bilingual_{opts.target_lang}{ext}",
                    mode="bilingual",
                )
            )

        ir_path = (
            str(parsed.doc.save_json_atomic(out_root / f"{stem}_ir.json"))
            if opts.save_ir_json
            else None
        )

        return FormatTranslationResult(
            doc_id=parsed.doc.doc_id,
            track=resolved_track,
            status=tr_result.status,
            doc=parsed.doc,
            translation_result=tr_result,
            translated_output_path=tr_out,
            bilingual_output_path=bi_out,
            ir_json_path=ir_path,
        )
