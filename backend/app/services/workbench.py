"""Workbench orchestrator: persistent multi-track job queue, interactive block refinement,
glossary-review pause/resume, and fast single-page partial PDF writeback.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.api.security import PathWhitelist, redact_secrets
from app.brain.client import (
    AsyncLLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
)
from app.brain.languages import should_translate_text
from app.brain.pipeline import TranslationBrain, TranslationRunResult
from app.brain.prompts import build_translation_system_prompt
from app.brain.quality import QualityReport, check_translation
from app.config import AppConfig, load_config
from app.db.database import WorkbenchDB
from app.db.glossary import GlossaryStore
from app.db.jobs import JobQueueStore
from app.db.ledger import TokenLedgerStore
from app.db.models import JobRecord, JobStage, JobStatus
from app.db.overrides import UserOverrideStore
from app.db.tm import TranslationMemoryStore
from app.ir.enums import AnchorKind, BlockType, TrackType
from app.ir.inline_tags import (
    parse_and_validate_tagged_text,
    serialize_spans_to_tagged_text,
)
from app.ir.models import BlockNode, DocumentIR, InlineSpan
from app.tracks.formats.pipeline import (
    EXTENSION_TO_TRACK,
    parse_format_to_ir,
    write_format_from_ir,
)
from app.tracks.latex.alignment import (
    DocumentAlignment,
    build_document_alignment,
    pdf_file_fingerprint,
)
from app.tracks.latex.compiler import (
    _verify_pdf_readable,
    compile_original_latex_project,
)
from app.tracks.latex.loader import (
    LatexProject,
    download_arxiv_pdf,
    is_arxiv_reference,
    load_arxiv_project,
    load_latex_project,
    parse_arxiv_id,
)
from app.tracks.latex.parser import ParsedLatexDocument, parse_latex_project
from app.tracks.latex.pipeline import LatexPipelineOptions, TrackALatexPipeline
from app.tracks.latex.synctex import SyncTexIndex
from app.tracks.pdf.extractor import PdfExtractionOptions, extract_pdf_to_ir
from app.tracks.pdf.fonts import FontFallbackEngine, get_default_font_engine
from app.tracks.pdf.reflow import ReflowPdfOptions, render_bilingual_reflow_pdf
from app.tracks.pdf.renderer import (
    BilingualLayout,
    PdfRenderOptions,
    build_bilingual_pdf,
    render_bilingual_html,
    render_translated_pdf,
    rerender_pdf_pages,
    update_bilingual_pdf_pages,
)
from app.tracks.pdf.vlm import (
    VlmEnhancementOptions,
    VlmEnhancementReport,
    create_vlm_client_from_config,
    enhance_pdf_ir_with_vlm,
)

from .events import EventBus
from .workspace import (
    LATEX_BILINGUAL_LAYOUTS,
    PDF_BILINGUAL_LAYOUTS,
    JobArtifactManifest,
    JobBilingualLayout,
    WorkbenchWorkspace,
)

LLMClientFactory = Callable[[AppConfig, WorkbenchDB], AsyncLLMClient]

_LATEX_EXTENSIONS: frozenset[str] = frozenset({".tex", ".gz", ".tgz", ".zip"})
_KNOWN_COMPOUND_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tex.gz",
)
_KNOWN_SINGLE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pdf",
        ".tex",
        ".tgz",
        ".gz",
        ".zip",
        ".tar",
        *EXTENSION_TO_TRACK.keys(),
    }
)


def _canonical_arxiv_id(raw_ref: str | None) -> str | None:
    if not raw_ref:
        return None
    try:
        return parse_arxiv_id(raw_ref)
    except ValueError:
        return None


def _strip_known_file_suffix(name: str) -> str:
    """Strip only known document/archive suffixes so dotted IDs like `2612.47188` stay intact."""
    cleaned = name.strip()
    if not cleaned:
        return ""
    lower = cleaned.lower()
    for suf in _KNOWN_COMPOUND_SUFFIXES:
        if lower.endswith(suf) and len(cleaned) > len(suf):
            return cleaned[: -len(suf)]
    ext = Path(cleaned).suffix.lower()
    if ext in _KNOWN_SINGLE_SUFFIXES and len(cleaned) > len(ext):
        return cleaned[: -len(ext)]
    return cleaned


def _has_known_file_suffix(name: str) -> bool:
    cleaned = name.strip().lower()
    if not cleaned:
        return False
    if any(cleaned.endswith(suf) for suf in _KNOWN_COMPOUND_SUFFIXES):
        return True
    return Path(cleaned).suffix.lower() in _KNOWN_SINGLE_SUFFIXES


def _default_job_title(source_name: str, arxiv_ref: str | None = None) -> str:
    """Build a safe initial job title that NEVER truncates arXiv IDs via `Path.stem`."""
    arxiv_id = _canonical_arxiv_id(arxiv_ref)
    if not arxiv_id and not _has_known_file_suffix(source_name):
        arxiv_id = _canonical_arxiv_id(source_name)
    if arxiv_id:
        return f"arXiv:{arxiv_id}"
    return _strip_known_file_suffix(source_name) or source_name.strip()


def _is_meaningful_extracted_title(title: str | None, arxiv_id: str | None = None) -> bool:
    """Reject empty, bare-year, or truncated-arXiv-prefix titles extracted from metadata."""
    cleaned = " ".join((title or "").split()).strip()
    if not cleaned:
        return False
    if cleaned.isdigit() and len(cleaned) <= 4:
        return False
    if arxiv_id:
        bare = cleaned[6:].strip() if cleaned.lower().startswith("arxiv:") else cleaned
        if bare != arxiv_id and (
            arxiv_id.startswith(f"{bare}.")
            or arxiv_id.startswith(f"{bare}/")
            or ("/" in arxiv_id and bare == arxiv_id.split("/", 1)[1])
        ):
            return False
    return True
_NON_TRANSLATABLE_TYPES: frozenset[BlockType] = frozenset(
    {
        BlockType.EQUATION_DISPLAY,
        BlockType.CODE,
        BlockType.REFERENCE,
        BlockType.HEADER_FOOTER,
        BlockType.FIGURE,
    }
)


class JobSubmissionOptions(BaseModel):
    """Per-job options supplied at upload/submission time."""

    source_lang: str = "auto"
    target_lang: str = "zh"
    domain: str = "auto"
    pause_for_glossary_review: bool = False
    enable_critic: bool = False
    bilingual_layout: JobBilingualLayout = "side_by_side"
    output_mode: str = "dual_pdf"
    enable_yolo: bool = True
    enable_ocr: bool = True
    enable_vlm: bool | None = None
    main_tex: str | None = None
    title: str | None = None
    provider: str | None = None
    model: str | None = None


class PartialWritebackResult(BaseModel):
    """Diagnostics returned after partial PDF writeback or Track A/C refresh."""

    track: TrackType
    artifact_version: int
    pages_rerendered: list[int] = Field(default_factory=list)
    render_time_ms: float = 0.0
    translated_pdf_path: str | None = None
    bilingual_pdf_path: str | None = None
    bilingual_reflow_pdf_path: str | None = None
    bilingual_html_path: str | None = None
    warnings: list[str] = Field(default_factory=list)


def detect_track_for_filename(filename: str) -> TrackType:
    """Detect Track A / B / C from a filename or path."""
    lower = filename.lower().strip()
    if lower.endswith(".tar.gz") or lower.endswith(".tgz") or lower.endswith(".tex"):
        return TrackType.LATEX
    ext = Path(lower).suffix
    if ext == ".pdf":
        return TrackType.PDF
    if ext == ".zip":
        return TrackType.LATEX
    if ext in EXTENSION_TO_TRACK:
        return EXTENSION_TO_TRACK[ext]
    supported = ", ".join(sorted([".pdf", ".tex", ".tar.gz", ".tgz", ".zip", *EXTENSION_TO_TRACK]))
    raise ValueError(f"Unsupported file type {ext or filename!r}. Supported: {supported}")


def default_llm_client_factory(cfg: AppConfig, db: WorkbenchDB) -> AsyncLLMClient:
    """Build real `OpenAICompatibleLLMClient`, or `MockLLMClient` when provider == 'mock'."""
    ledger = TokenLedgerStore(db)
    if cfg.provider.strip().lower() == "mock":
        return MockLLMClient(
            model=cfg.model or "mock-academic-v2",
            base_url=cfg.base_url or "https://mock.local/v1",
            target_lang=cfg.target_lang,
            ledger=ledger,
        )
    is_auto_deepseek = (
        cfg.provider.strip().lower() == "deepseek" and not cfg.price_manual_override
    )
    return OpenAICompatibleLLMClient(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        provider=cfg.provider,
        temperature=cfg.temperature,
        thinking=cfg.thinking,
        timeout_seconds=cfg.timeout_seconds,
        max_retries=cfg.max_retries,
        max_retry_after=cfg.max_retry_after,
        proxy=cfg.proxy,
        use_system_proxy=cfg.use_system_proxy,
        verify_ssl=cfg.verify_ssl,
        price_per_million_input=cfg.price_per_million_input,
        price_per_million_output=cfg.price_per_million_output,
        price_per_million_cached_input=cfg.price_per_million_cached_input,
        price_currency=cfg.price_currency,
        auto_deepseek_pricing=is_auto_deepseek,
        db=db,
        ledger=ledger,
    )


def _format_section_path(doc: DocumentIR, block_id: str) -> str:
    sections = doc.section_path(block_id)
    if not sections:
        return ""
    return " > ".join(
        f"{sec.number} {sec.title}".strip() if sec.number else sec.title for sec in sections
    )


def _translated_tagged_text_for_block(block: BlockNode) -> str:
    if block.translated_spans is None:
        return ""
    return serialize_spans_to_tagged_text(
        block.translated_spans,
        base_style=block.base_style,
    ).tagged_text


def _reconstruct_manual_edit_spans(
    block: BlockNode,
    new_text: str,
    *,
    is_tagged: bool = True,
) -> tuple[list[InlineSpan], list[str]]:
    """Reconstruct `InlineSpan`s from user-edited text without crashing on free-form edits."""
    warnings: list[str] = []
    payload = block.to_tagged_text()
    if is_tagged and payload.tag_map.entries:
        res = parse_and_validate_tagged_text(
            new_text,
            payload.tag_map,
            strict_protected_text=False,
            allow_empty_translatable=True,
        )
        if res.valid and res.reconstructed_spans is not None:
            return res.reconstructed_spans, warnings
        warnings.extend(f"[{iss.code}] {iss.message}" for iss in res.issues)

    # Graceful fallback: plain styled span preserving block base typography
    return [
        InlineSpan(
            span_id=f"{block.block_id}_edit_0",
            text=new_text,
            style=block.base_style.model_copy(deep=True),
        )
    ], warnings


def _sync_translations_onto_doc(
    target_doc: DocumentIR,
    saved_doc: DocumentIR | None,
    override_store: UserOverrideStore,
    target_lang: str,
) -> None:
    """Copy previously translated spans and DB user_locked overrides onto a freshly parsed IR."""
    saved_map: dict[str, BlockNode] = (
        {b.block_id: b for b in saved_doc.iter_all_blocks()} if saved_doc is not None else {}
    )
    overrides = {
        ov.block_id: ov
        for ov in override_store.list_overrides(target_doc.doc_id, target_lang=target_lang)
    }
    for blk in target_doc.iter_all_blocks():
        prev = saved_map.get(blk.block_id)
        if prev is not None and prev.translated_spans is not None:
            blk.translated_spans = [sp.model_copy(deep=True) for sp in prev.translated_spans]
            blk.user_locked = prev.user_locked
        ov = overrides.get(blk.block_id)
        if ov is not None and (ov.user_locked or blk.translated_spans is None):
            if ov.translated_spans is not None:
                blk.translated_spans = [sp.model_copy(deep=True) for sp in ov.translated_spans]
            else:
                spans, _ = _reconstruct_manual_edit_spans(
                    blk, ov.translated_tagged_text, is_tagged=True
                )
                blk.translated_spans = spans
            blk.user_locked = ov.user_locked


def _compute_qa_summary(
    doc: DocumentIR,
    *,
    source_lang: str,
    target_lang: str,
    glossary_matcher: Any | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Evaluate local rule-based QA across all translatable blocks in `doc`."""
    total_translatable = 0
    translated = 0
    passed = 0
    warning_blocks = 0
    error_blocks = 0
    locked_blocks = 0
    failed_ids: list[str] = []

    for blk in doc.iter_all_blocks():
        if not blk.translatable or blk.block_type in _NON_TRANSLATABLE_TYPES or not blk.spans:
            continue
        payload = blk.to_tagged_text()
        if not should_translate_text(
            payload.tagged_text,
            source_lang=source_lang,
            target_lang=target_lang,
        ):
            continue
        total_translatable += 1
        if blk.user_locked:
            locked_blocks += 1
        if blk.translated_spans is None:
            error_blocks += 1
            failed_ids.append(blk.block_id)
            continue
        translated += 1
        tr_tagged = _translated_tagged_text_for_block(blk)
        matched = (
            glossary_matcher.relevant_terms(blk.plain_text())
            if glossary_matcher is not None
            else []
        )
        qa = check_translation(
            payload.tagged_text,
            tr_tagged,
            source_lang=source_lang,
            target_lang=target_lang,
            tag_map=payload.tag_map,
            strict_protected_text=False,
            matched_glossary_terms=matched,
        )
        if qa.passed:
            passed += 1
            if qa.warnings:
                warning_blocks += 1
        else:
            error_blocks += 1
            failed_ids.append(blk.block_id)

    summary = {
        "total_translatable": total_translatable,
        "translated_blocks": translated,
        "passed_blocks": passed,
        "warning_blocks": warning_blocks,
        "error_blocks": error_blocks,
        "locked_blocks": locked_blocks,
        "pass_rate": round(passed / total_translatable, 4) if total_translatable else 1.0,
    }
    return summary, failed_ids


class WorkbenchService:
    """Core persistent workbench service powering FastAPI routes and desktop shell."""

    def __init__(
        self,
        *,
        db: WorkbenchDB,
        workspace: WorkbenchWorkspace,
        path_whitelist: PathWhitelist,
        event_bus: EventBus | None = None,
        llm_client_factory: LLMClientFactory | None = None,
        vlm_client_factory: LLMClientFactory | None = None,
        http_client: httpx.AsyncClient | None = None,
        font_engine: FontFallbackEngine | None = None,
        config_path: Path | None = None,
        reflow_sync_max_pages: int = 30,
    ) -> None:
        self.db = db
        self.workspace = workspace
        self.path_whitelist = path_whitelist
        self.event_bus = event_bus or EventBus()
        self.llm_client_factory = llm_client_factory or default_llm_client_factory
        self.vlm_client_factory = vlm_client_factory
        self.http_client = http_client
        self._font_engine = font_engine
        self.config_path = config_path
        self.reflow_sync_max_pages = max(0, int(reflow_sync_max_pages))

        self.job_store = JobQueueStore(db)
        self.glossary_store = GlossaryStore(db)
        self.override_store = UserOverrideStore(db)
        self.tm_store = TranslationMemoryStore(db)
        self.ledger_store = TokenLedgerStore(db)

        self._worker_task: asyncio.Task[None] | None = None
        self._wake_event: asyncio.Event | None = None
        self._shutdown_event: asyncio.Event | None = None
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._pause_requested: set[str] = set()
        self._job_locks: dict[str, asyncio.Lock] = {}

    @property
    def font_engine(self) -> FontFallbackEngine:
        if self._font_engine is None:
            self._font_engine = get_default_font_engine()
        return self._font_engine

    def _get_job_lock(self, job_id: str) -> asyncio.Lock:
        lock = self._job_locks.get(job_id)
        if lock is None:
            lock = asyncio.Lock()
            self._job_locks[job_id] = lock
        return lock

    def load_effective_config(self, explicit: dict[str, Any] | None = None) -> AppConfig:
        """Load effective layered config (`explicit > DB > JSON > env > defaults`) (#23)."""
        return load_config(
            explicit=explicit,
            db=self.db,
            config_path=self.config_path,
        )

    async def start(self, *, start_worker: bool = True) -> None:
        """Initialize async worker loop and recover any stale running jobs after restart."""
        self._wake_event = asyncio.Event()
        self._shutdown_event = asyncio.Event()

        # Recover stale `running` jobs from an unclean previous process exit
        for job in await asyncio.to_thread(self.job_store.list_jobs, status=JobStatus.RUNNING):
            await asyncio.to_thread(
                self.job_store.update_job,
                job.job_id,
                status=JobStatus.PAUSED,
                error_message=(
                    "Paused automatically after workbench restart; click Resume to continue."
                ),
            )

        if start_worker and (self._worker_task is None or self._worker_task.done()):
            self._worker_task = asyncio.create_task(self._worker_loop(), name="workbench-queue")
            self._wake_event.set()

    async def stop(self) -> None:
        """Cancel active jobs cleanly and stop the background queue worker."""
        if self._shutdown_event is not None:
            self._shutdown_event.set()
        if self._wake_event is not None:
            self._wake_event.set()

        for jid, ev in list(self._cancel_events.items()):
            ev.set()
            task = self._active_tasks.get(jid)
            if task is not None and not task.done():
                task.cancel()

        if self._active_tasks:
            await asyncio.gather(*self._active_tasks.values(), return_exceptions=True)
        self._active_tasks.clear()
        self._cancel_events.clear()

        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._worker_task
            self._worker_task = None

    def _wake_queue(self) -> None:
        if self._wake_event is not None:
            self._wake_event.set()

    async def _worker_loop(self) -> None:
        assert self._wake_event is not None
        assert self._shutdown_event is not None
        while not self._shutdown_event.is_set():
            claimed = await asyncio.to_thread(self.job_store.claim_next_queued)
            if claimed is None:
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=2.0)
                except TimeoutError:
                    continue
                continue

            jid = claimed.job_id
            cancel_ev = asyncio.Event()
            self._cancel_events[jid] = cancel_ev
            task = asyncio.create_task(
                self._execute_job(claimed, cancel_ev),
                name=f"job-{jid}",
            )
            self._active_tasks[jid] = task
            try:
                await task
            except asyncio.CancelledError:
                if self._shutdown_event.is_set():
                    raise
            except Exception:
                # Already logged and persisted to SQLite inside `_execute_job`
                pass
            finally:
                self._active_tasks.pop(jid, None)
                self._cancel_events.pop(jid, None)
                self._pause_requested.discard(jid)

    # ------------------------------------------------------------------
    # Unified Job Submission
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_bilingual_layout(
        track: TrackType,
        layout: JobBilingualLayout,
    ) -> JobBilingualLayout:
        if track == TrackType.LATEX:
            if layout in LATEX_BILINGUAL_LAYOUTS:
                return layout
            raise ValueError(f"Unsupported Track A bilingual_layout: {layout!r}")
        if layout == "latex_inline":
            raise ValueError(
                "Layout 'latex_inline' is only supported for Track A LaTeX jobs."
            )
        if layout in PDF_BILINGUAL_LAYOUTS:
            return layout
        raise ValueError(f"Unsupported bilingual_layout: {layout!r}")

    def _create_job_and_manifest(
        self,
        *,
        job_id: str,
        track: TrackType,
        source_name: str,
        source_path: str,
        options: JobSubmissionOptions,
        arxiv_ref: str | None = None,
    ) -> tuple[JobRecord, JobArtifactManifest]:
        explicit: dict[str, Any] = {
            "source_lang": options.source_lang,
            "target_lang": options.target_lang,
            "domain": options.domain,
            "pause_for_glossary_review": options.pause_for_glossary_review,
            "enable_critic": options.enable_critic,
        }
        if options.provider:
            explicit["provider"] = options.provider
        if options.model:
            explicit["model"] = options.model
        if options.enable_vlm is not None:
            explicit["enable_vlm"] = bool(options.enable_vlm)

        cfg = self.load_effective_config(explicit)
        eff_enable_vlm = (
            bool(options.enable_vlm) if options.enable_vlm is not None else bool(cfg.enable_vlm)
        )
        eff_layout = self._validate_bilingual_layout(track, options.bilingual_layout)
        cfg_snap = cfg.redacted_dict()
        cfg_snap.update(
            {
                "bilingual_layout": eff_layout,
                "output_mode": options.output_mode,
                "enable_yolo": options.enable_yolo,
                "enable_ocr": options.enable_ocr,
                "enable_vlm": eff_enable_vlm,
                "main_tex": options.main_tex,
                "track": track.value,
            }
        )

        job = self.job_store.create_job(
            job_id=job_id,
            doc_id=f"pending_{job_id}",
            source_path=source_path,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
            domain=cfg.domain,
            config_snapshot=cfg_snap,
        )
        canonical_arxiv = _canonical_arxiv_id(arxiv_ref)
        explicit_title = (options.title or "").strip()
        initial_title = explicit_title or _default_job_title(
            source_name, canonical_arxiv or arxiv_ref
        )
        manifest = JobArtifactManifest(
            job_id=job_id,
            doc_id=job.doc_id,
            track=track,
            title=initial_title,
            title_is_user_defined=bool(explicit_title),
            source_name=source_name,
            source_path=source_path,
            arxiv_ref=canonical_arxiv or arxiv_ref,
            original_pdf_path=source_path if track == TrackType.PDF else None,
            bilingual_layout=eff_layout,
            output_mode=options.output_mode,
            enable_yolo=options.enable_yolo,
            enable_ocr=options.enable_ocr,
            enable_vlm=eff_enable_vlm,
            enable_critic=options.enable_critic,
            pause_for_glossary_review=options.pause_for_glossary_review,
        )
        self.workspace.save_manifest(manifest)
        self.event_bus.publish(
            "job_created",
            job_id=job_id,
            doc_id=job.doc_id,
            data={
                "status": job.status.value,
                "track": track.value,
                "title": manifest.title,
                "arxiv_ref": manifest.arxiv_ref,
            },
        )
        self._wake_queue()
        return job, manifest

    async def submit_upload(
        self,
        *,
        filename: str,
        payload: bytes,
        options: JobSubmissionOptions | None = None,
    ) -> tuple[JobRecord, JobArtifactManifest]:
        """Persist uploaded bytes atomically into `data/uploads/{job_id}` and enqueue job."""
        opts = options or JobSubmissionOptions()
        safe_name = self.path_whitelist.sanitize_filename(filename)
        track = detect_track_for_filename(safe_name)
        self._validate_bilingual_layout(track, opts.bilingual_layout)
        if not payload:
            raise ValueError("Uploaded file is empty.")
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        saved_path = await asyncio.to_thread(
            self.workspace.save_upload_bytes, job_id, safe_name, payload
        )
        return await asyncio.to_thread(
            self._create_job_and_manifest,
            job_id=job_id,
            track=track,
            source_name=safe_name,
            source_path=str(saved_path),
            options=opts,
        )

    async def submit_arxiv(
        self,
        *,
        arxiv_ref: str,
        options: JobSubmissionOptions | None = None,
    ) -> tuple[JobRecord, JobArtifactManifest]:
        """Validate arXiv ID/URL and enqueue a Track A LaTeX compilation job."""
        ref = arxiv_ref.strip()
        if not is_arxiv_reference(ref):
            raise ValueError(f"Invalid arXiv identifier or URL: {arxiv_ref!r}")
        canonical_id = parse_arxiv_id(ref)
        opts = options or JobSubmissionOptions()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        return await asyncio.to_thread(
            self._create_job_and_manifest,
            job_id=job_id,
            track=TrackType.LATEX,
            source_name=canonical_id,
            source_path=canonical_id,
            options=opts,
            arxiv_ref=canonical_id,
        )

    async def submit_local_path(
        self,
        *,
        local_path: str,
        options: JobSubmissionOptions | None = None,
    ) -> tuple[JobRecord, JobArtifactManifest]:
        """Validate a whitelisted local file/directory and enqueue a job."""
        opts = options or JobSubmissionOptions()
        resolved = self.path_whitelist.require_readable(local_path, allow_directory=True)
        track = (
            TrackType.LATEX if resolved.is_dir() else detect_track_for_filename(resolved.name)
        )
        self._validate_bilingual_layout(track, opts.bilingual_layout)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        return await asyncio.to_thread(
            self._create_job_and_manifest,
            job_id=job_id,
            track=track,
            source_name=resolved.name,
            source_path=str(resolved),
            options=opts,
        )

    # ------------------------------------------------------------------
    # Queue Lifecycle Controls (Pause / Resume / Cancel / Glossary Approve / Delete)
    # ------------------------------------------------------------------

    async def pause_job(self, job_id: str) -> JobRecord:
        job = await asyncio.to_thread(self.job_store.get_job, job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        if job.status in {JobStatus.COMPLETED, JobStatus.CANCELLED}:
            return job
        self._pause_requested.add(job_id)
        cancel_ev = self._cancel_events.get(job_id)
        if cancel_ev is not None:
            cancel_ev.set()
        task = self._active_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        # Re-read status in case task finished completing right before cancellation took effect
        latest = await asyncio.to_thread(self.job_store.get_job, job_id)
        if latest is not None and latest.status in {JobStatus.COMPLETED, JobStatus.CANCELLED}:
            self._pause_requested.discard(job_id)
            return latest
        updated = await asyncio.to_thread(
            self.job_store.update_job,
            job_id,
            status=JobStatus.PAUSED,
            error_message="",
        )
        self.event_bus.publish(
            "job_updated",
            job_id=job_id,
            doc_id=updated.doc_id,
            data={"status": updated.status.value, "stage": updated.current_stage.value},
        )
        return updated

    async def resume_job(self, job_id: str) -> JobRecord:
        job = await asyncio.to_thread(self.job_store.get_job, job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        if job.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            return await self.approve_glossary_and_resume(job_id)
        if job.status in {JobStatus.RUNNING, JobStatus.QUEUED}:
            return job
        if job.status == JobStatus.COMPLETED:
            raise ValueError(f"Job {job_id!r} is already completed and cannot be resumed.")
        self._pause_requested.discard(job_id)
        updated = await asyncio.to_thread(
            self.job_store.update_job,
            job_id,
            status=JobStatus.QUEUED,
            error_message="",
        )
        self.event_bus.publish(
            "job_updated",
            job_id=job_id,
            doc_id=updated.doc_id,
            data={"status": updated.status.value, "stage": updated.current_stage.value},
        )
        self._wake_queue()
        return updated

    async def cancel_job(self, job_id: str) -> JobRecord:
        job = await asyncio.to_thread(self.job_store.get_job, job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        if job.status == JobStatus.COMPLETED:
            return job
        self._pause_requested.discard(job_id)
        cancel_ev = self._cancel_events.get(job_id)
        if cancel_ev is not None:
            cancel_ev.set()
        task = self._active_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        latest = await asyncio.to_thread(self.job_store.get_job, job_id)
        if latest is not None and latest.status == JobStatus.COMPLETED:
            return latest
        updated = await asyncio.to_thread(
            self.job_store.update_job,
            job_id,
            status=JobStatus.CANCELLED,
            error_message="Cancelled by user.",
        )
        self.event_bus.publish(
            "job_cancelled",
            job_id=job_id,
            doc_id=updated.doc_id,
            data={"status": updated.status.value},
        )
        return updated

    async def approve_glossary_and_resume(self, job_id: str) -> JobRecord:
        job = await asyncio.to_thread(self.job_store.get_job, job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        if job.status != JobStatus.AWAITING_GLOSSARY_REVIEW:
            raise ValueError(
                f"Job {job_id!r} is in status {job.status.value!r}, "
                "not awaiting glossary review."
            )
        cp2 = await asyncio.to_thread(self.job_store.get_checkpoint, job_id, "stage2_glossary")
        if cp2 is not None:
            payload = dict(cp2.payload)
            payload["approved"] = True
            await asyncio.to_thread(
                self.job_store.save_checkpoint, job_id, "stage2_glossary", payload
            )
        self._pause_requested.discard(job_id)
        updated = await asyncio.to_thread(
            self.job_store.update_job,
            job_id,
            status=JobStatus.QUEUED,
            error_message="",
        )
        self.event_bus.publish(
            "job_updated",
            job_id=job_id,
            doc_id=updated.doc_id,
            data={"status": updated.status.value, "glossary_approved": True},
        )
        self._wake_queue()
        return updated

    async def delete_job(self, job_id: str) -> bool:
        job = await asyncio.to_thread(self.job_store.get_job, job_id)
        if job is None:
            return False
        if job_id in self._active_tasks:
            await self.cancel_job(job_id)
        deleted = await asyncio.to_thread(self.job_store.delete_job, job_id)
        await asyncio.to_thread(self.workspace.cleanup_job_dirs, job_id)
        self._job_locks.pop(job_id, None)
        return deleted

    # ------------------------------------------------------------------
    # Multi-Track Job Execution Engine
    # ------------------------------------------------------------------

    def _build_job_config(self, job: JobRecord, manifest: JobArtifactManifest) -> AppConfig:
        snap = dict(job.config_snapshot or {})
        explicit: dict[str, Any] = {
            "source_lang": job.source_lang,
            "target_lang": job.target_lang,
            "domain": job.domain or snap.get("domain", "auto"),
            "pause_for_glossary_review": manifest.pause_for_glossary_review,
            "enable_critic": manifest.enable_critic,
        }
        for key in ("provider", "model", "base_url", "temperature", "thinking", "style"):
            val = snap.get(key)
            if val is not None and (not isinstance(val, str) or val.strip()):
                explicit[key] = val
        return self.load_effective_config(explicit)

    async def _execute_job(self, job: JobRecord, cancel_event: asyncio.Event) -> None:
        jid = job.job_id
        manifest = await asyncio.to_thread(self.workspace.load_manifest, jid)
        if manifest is None:
            await asyncio.to_thread(
                self.job_store.update_job,
                jid,
                status=JobStatus.FAILED,
                error_message="Missing job artifact manifest.",
            )
            return

        cfg = self._build_job_config(job, manifest)
        out_dir = self.workspace.output_dir_for_job(jid)
        llm_client = self.llm_client_factory(cfg, self.db)

        def _progress_cb(done: int, total: int, failed: int) -> None:
            self.event_bus.publish(
                "job_progress",
                job_id=jid,
                doc_id=manifest.doc_id,
                data={
                    "completed_blocks": done,
                    "total_blocks": total,
                    "failed_blocks": failed,
                    "stage": JobStage.TRANSLATE.value,
                },
            )

        try:
            async with self._get_job_lock(jid):
                cp2 = await asyncio.to_thread(self.job_store.get_checkpoint, jid, "stage2_glossary")
                glossary_approved = bool(cp2 and cp2.payload.get("approved", False))
                brain = TranslationBrain(db=self.db, config=cfg, llm_client=llm_client)

                self.event_bus.publish(
                    "stage_changed",
                    job_id=jid,
                    doc_id=manifest.doc_id,
                    data={"stage": "extract", "track": manifest.track.value},
                )

                if manifest.track == TrackType.PDF:
                    await self._run_pdf_track(
                        job=job,
                        manifest=manifest,
                        cfg=cfg,
                        brain=brain,
                        out_dir=out_dir,
                        glossary_approved=glossary_approved,
                        progress_cb=_progress_cb,
                        cancel_event=cancel_event,
                    )
                elif manifest.track == TrackType.LATEX:
                    await self._run_latex_track(
                        job=job,
                        manifest=manifest,
                        cfg=cfg,
                        brain=brain,
                        out_dir=out_dir,
                        glossary_approved=glossary_approved,
                        progress_cb=_progress_cb,
                        cancel_event=cancel_event,
                    )
                else:
                    await self._run_format_track(
                        job=job,
                        manifest=manifest,
                        cfg=cfg,
                        brain=brain,
                        out_dir=out_dir,
                        glossary_approved=glossary_approved,
                        progress_cb=_progress_cb,
                        cancel_event=cancel_event,
                    )
        except asyncio.CancelledError:
            final_status = (
                JobStatus.PAUSED if jid in self._pause_requested else JobStatus.CANCELLED
            )
            msg = "" if final_status == JobStatus.PAUSED else "Job cancelled by user."
            await asyncio.to_thread(
                self.job_store.update_job,
                jid,
                status=final_status,
                error_message=msg,
            )
            self.event_bus.publish(
                "job_updated" if final_status == JobStatus.PAUSED else "job_cancelled",
                job_id=jid,
                doc_id=manifest.doc_id,
                data={"status": final_status.value},
            )
            raise
        except Exception as exc:
            safe_err = redact_secrets(
                f"{type(exc).__name__}: {exc}",
                [cfg.api_key, cfg.vlm_api_key],
            )
            await asyncio.to_thread(
                self.job_store.update_job,
                jid,
                status=JobStatus.FAILED,
                error_message=safe_err,
            )
            self.event_bus.publish(
                "job_failed",
                job_id=jid,
                doc_id=manifest.doc_id,
                data={"status": JobStatus.FAILED.value, "error": safe_err},
            )
        finally:
            with contextlib.suppress(Exception):
                await llm_client.aclose()

    def _finalize_doc_metadata(
        self,
        job_id: str,
        doc: DocumentIR,
        manifest: JobArtifactManifest,
    ) -> None:
        manifest.doc_id = doc.doc_id
        arxiv_id = _canonical_arxiv_id(manifest.arxiv_ref) or _canonical_arxiv_id(
            manifest.source_name
        )
        extracted_title = " ".join((doc.metadata.title or "").split()).strip()
        if _is_meaningful_extracted_title(extracted_title, arxiv_id=arxiv_id) and (
            not manifest.title_is_user_defined or not manifest.title.strip()
        ):
            manifest.title = extracted_title
        elif not _is_meaningful_extracted_title(manifest.title, arxiv_id=arxiv_id):
            manifest.title = _default_job_title(
                manifest.source_name or manifest.source_path,
                manifest.arxiv_ref,
            )
        self.job_store.update_job(
            job_id,
            doc_id=doc.doc_id,
            source_lang=doc.metadata.source_lang,
        )

    async def _run_pdf_track(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        cfg: AppConfig,
        brain: TranslationBrain,
        out_dir: Path,
        glossary_approved: bool,
        progress_cb: Callable[[int, int, int], None],
        cancel_event: asyncio.Event,
    ) -> None:
        src_pdf = Path(manifest.source_path).resolve()
        stem = src_pdf.stem
        ir_path = out_dir / f"{stem}_ir.json"

        if manifest.ir_json_path and Path(manifest.ir_json_path).is_file():
            doc_ir = await asyncio.to_thread(DocumentIR.load_json, manifest.ir_json_path)
        else:
            ext_opts = PdfExtractionOptions(
                source_lang=cfg.source_lang,
                target_lang=cfg.target_lang,
                enable_yolo=manifest.enable_yolo,
                enable_ocr=manifest.enable_ocr,
            )
            doc_ir = await asyncio.to_thread(extract_pdf_to_ir, src_pdf, options=ext_opts)
            await asyncio.to_thread(doc_ir.save_json_atomic, ir_path)
            manifest.ir_json_path = str(ir_path)

        await asyncio.to_thread(self._finalize_doc_metadata, job.job_id, doc_ir, manifest)
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        tr_result = await brain.translate_document(
            doc_ir,
            job_id=job.job_id,
            glossary_approved=glossary_approved,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            mark_completed=False,
        )
        await asyncio.to_thread(doc_ir.save_json_atomic, ir_path)

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            await asyncio.to_thread(self.workspace.save_manifest, manifest)
            self.event_bus.publish(
                "glossary_ready",
                job_id=job.job_id,
                doc_id=doc_ir.doc_id,
                data={
                    "status": JobStatus.AWAITING_GLOSSARY_REVIEW.value,
                    "terms_count": len(
                        tr_result.glossary_result.extracted_entries
                        if tr_result.glossary_result
                        else []
                    ),
                },
            )
            return

        # Optional VLM hard-region enhancement channel (tables / equations / figures)
        vlm_warnings: list[str] = []
        if manifest.enable_vlm:
            self.event_bus.publish(
                "stage_changed",
                job_id=job.job_id,
                doc_id=doc_ir.doc_id,
                data={"stage": "vlm", "track": TrackType.PDF.value},
            )
            vlm_client: AsyncLLMClient | None = None
            owns_vlm = False
            vlm_rep: VlmEnhancementReport | None = None
            try:
                if self.vlm_client_factory is not None:
                    vlm_client = self.vlm_client_factory(cfg, self.db)
                    owns_vlm = True
                else:
                    conn = cfg.resolve_vlm_connection()
                    if conn["can_reuse_main_client"]:
                        vlm_client = brain.llm_client
                    else:
                        vlm_client = create_vlm_client_from_config(cfg, self.db)
                        owns_vlm = True
            except Exception as exc:
                safe_vlm_err = redact_secrets(
                    f"{type(exc).__name__}: {exc}",
                    [cfg.api_key, cfg.vlm_api_key],
                )
                vlm_rep = VlmEnhancementReport(
                    enabled=True,
                    fallbacks=1,
                    warnings=[f"VLM init fallback: {safe_vlm_err}"],
                )

            if vlm_client is not None:
                try:
                    vlm_opts = VlmEnhancementOptions(
                        enabled=True,
                        source_lang=doc_ir.metadata.source_lang,
                        target_lang=cfg.target_lang,
                        model=cfg.vlm_model or None,
                        dpi=cfg.vlm_dpi,
                        max_regions=cfg.vlm_max_regions_per_doc,
                        timeout_seconds=cfg.vlm_timeout_seconds,
                    )
                    vlm_rep = await enhance_pdf_ir_with_vlm(
                        doc_ir,
                        src_pdf,
                        vlm_client,
                        options=vlm_opts,
                        job_id=job.job_id,
                        cancel_event=cancel_event,
                        secrets_to_redact=[cfg.api_key, cfg.vlm_api_key],
                    )
                finally:
                    if owns_vlm:
                        with contextlib.suppress(Exception):
                            await vlm_client.aclose()

            if vlm_rep is not None:
                manifest.vlm_report = vlm_rep.model_dump(mode="json")
                vlm_warnings.extend(vlm_rep.warnings)
                await asyncio.to_thread(doc_ir.save_json_atomic, ir_path)

        await self._render_pdf_outputs(
            job_id=job.job_id,
            doc_ir=doc_ir,
            manifest=manifest,
            tr_result=tr_result,
            target_lang=cfg.target_lang,
            out_dir=out_dir,
            extra_warnings=vlm_warnings,
        )

    async def _render_pdf_outputs(
        self,
        *,
        job_id: str,
        doc_ir: DocumentIR,
        manifest: JobArtifactManifest,
        tr_result: TranslationRunResult | None,
        target_lang: str,
        out_dir: Path,
        extra_warnings: list[str] | None = None,
    ) -> None:
        self.event_bus.publish(
            "stage_changed",
            job_id=job_id,
            doc_id=doc_ir.doc_id,
            data={"stage": "render", "track": TrackType.PDF.value},
        )
        src_pdf = Path(manifest.original_pdf_path or manifest.source_path).resolve()
        stem = src_pdf.stem
        tr_pdf_path = out_dir / f"{stem}_{target_lang}.pdf"
        bi_layout: BilingualLayout = (
            manifest.bilingual_layout
            if manifest.bilingual_layout in {"side_by_side", "interleaved", "top_bottom"}
            else "side_by_side"
        )
        bi_pdf_path = out_dir / f"{stem}_bilingual_{bi_layout}_{target_lang}.pdf"
        reflow_pdf_path = out_dir / f"{stem}_bilingual_reflow_{target_lang}.pdf"
        bi_html_path = out_dir / f"{stem}_bilingual_{target_lang}.html"

        render_opts = PdfRenderOptions(target_lang=target_lang)
        tr_report = await asyncio.to_thread(
            render_translated_pdf,
            doc_ir,
            src_pdf,
            tr_pdf_path,
            options=render_opts,
            font_engine=self.font_engine,
        )
        bi_report = await asyncio.to_thread(
            build_bilingual_pdf,
            src_pdf,
            tr_report.output_path,
            bi_pdf_path,
            layout=bi_layout,
        )
        reflow_report = await asyncio.to_thread(
            render_bilingual_reflow_pdf,
            doc_ir,
            reflow_pdf_path,
            options=ReflowPdfOptions(
                source_lang=doc_ir.metadata.source_lang,
                target_lang=target_lang,
            ),
            font_engine=self.font_engine,
        )
        html_out = await asyncio.to_thread(render_bilingual_html, doc_ir, bi_html_path)

        matcher = await asyncio.to_thread(
            self.glossary_store.build_matcher,
            source_lang=doc_ir.metadata.source_lang,
            target_lang=target_lang,
            domain=doc_ir.metadata.domain or "general",
            doc_id=doc_ir.doc_id,
        )
        qa_summary, failed_ids = await asyncio.to_thread(
            _compute_qa_summary,
            doc_ir,
            source_lang=doc_ir.metadata.source_lang,
            target_lang=target_lang,
            glossary_matcher=matcher,
        )
        if tr_result and tr_result.stage3_stats:
            for bid in tr_result.stage3_stats.failed_block_ids:
                if bid not in failed_ids:
                    failed_ids.append(bid)

        manifest.translated_pdf_path = tr_report.output_path
        manifest.bilingual_pdf_path = bi_report.output_path
        manifest.bilingual_reflow_pdf_path = reflow_report.output_path
        manifest.bilingual_reflow_dirty = False
        manifest.bilingual_html_path = str(html_out)
        manifest.translated_output_path = tr_report.output_path
        manifest.bilingual_output_path = bi_report.output_path
        manifest.qa_summary = qa_summary
        manifest.failed_block_ids = failed_ids
        manifest.warnings = [
            *(extra_warnings or []),
            *tr_report.warnings,
            *bi_report.warnings,
            *reflow_report.warnings,
        ]
        manifest.artifact_version += 1
        manifest.last_rendered_pages = list(tr_report.rendered_page_indices)
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        final_status = tr_result.status if tr_result else JobStatus.COMPLETED
        await asyncio.to_thread(
            self.job_store.update_job,
            job_id,
            status=final_status,
            current_stage=(
                JobStage.DONE if final_status == JobStatus.COMPLETED else JobStage.TRANSLATE
            ),
            total_blocks=qa_summary["total_translatable"],
            completed_blocks=qa_summary["translated_blocks"],
            failed_blocks=len(failed_ids),
        )
        self.event_bus.publish(
            "render_completed",
            job_id=job_id,
            doc_id=doc_ir.doc_id,
            data={
                "artifact_version": manifest.artifact_version,
                "pages_rendered": tr_report.pages_rendered,
                "partial": False,
            },
        )
        self.event_bus.publish(
            "job_completed"
            if final_status == JobStatus.COMPLETED
            else ("job_failed" if final_status == JobStatus.FAILED else "job_updated"),
            job_id=job_id,
            doc_id=doc_ir.doc_id,
            data={"status": final_status.value, "qa_summary": qa_summary},
        )

    @staticmethod
    def _has_valid_pdf_file(raw_path: str | None) -> bool:
        if not raw_path:
            return False
        p = Path(raw_path)
        return p.is_file() and _verify_pdf_readable(p) > 0

    def _latex_artifact_stem(
        self,
        job_id: str,
        manifest: JobArtifactManifest,
        project: LatexProject | None = None,
    ) -> str:
        raw_stem: str | None = None
        if project is not None and project.arxiv_id:
            raw_stem = project.arxiv_id.replace("/", "_")
        elif manifest.arxiv_ref:
            try:
                raw_stem = parse_arxiv_id(manifest.arxiv_ref).replace("/", "_")
            except ValueError:
                raw_stem = manifest.arxiv_ref.replace("/", "_")
        elif project is not None and project.main_tex:
            raw_stem = Path(project.main_tex).stem
        elif manifest.latex_main_tex:
            raw_stem = Path(manifest.latex_main_tex).stem
        else:
            raw_stem = Path(manifest.source_name or manifest.source_path).stem or job_id
        return self.path_whitelist.sanitize_filename(raw_stem or job_id, default_name=job_id)

    async def _load_or_restore_latex_project(
        self,
        manifest: JobArtifactManifest,
        out_dir: Path,
        main_tex: str | None = None,
    ) -> LatexProject:
        parsed_arxiv_id: str | None = None
        if manifest.arxiv_ref:
            with contextlib.suppress(ValueError):
                parsed_arxiv_id = parse_arxiv_id(manifest.arxiv_ref)

        if manifest.latex_project_root and Path(manifest.latex_project_root).exists():
            return await asyncio.to_thread(
                load_latex_project,
                manifest.latex_project_root,
                main_tex=manifest.latex_main_tex or main_tex,
                arxiv_id=parsed_arxiv_id,
            )
        if manifest.arxiv_ref and not Path(manifest.source_path).exists():
            proj = await load_arxiv_project(
                manifest.arxiv_ref,
                out_dir / "_arxiv_work",
                client=self.http_client,
                main_tex=main_tex,
            )
        else:
            src_path = Path(manifest.source_path)
            unpack_dir = out_dir / "_src_unpacked"
            if not src_path.is_dir() and unpack_dir.exists():
                await asyncio.to_thread(shutil.rmtree, unpack_dir)
            proj = await asyncio.to_thread(
                load_latex_project,
                src_path,
                work_dir=unpack_dir,
                main_tex=main_tex,
                arxiv_id=parsed_arxiv_id,
            )
        manifest.latex_project_root = str(proj.root_dir)
        manifest.latex_main_tex = proj.main_tex
        return proj

    async def _acquire_latex_original_pdf(
        self,
        *,
        manifest: JobArtifactManifest,
        project: LatexProject,
        out_dir: Path,
        stem: str,
        try_arxiv_download: bool = True,
        try_compile_fallback: bool = True,
    ) -> tuple[str | None, list[str]]:
        """Hybrid best-effort original PDF acquisition for Track A (never fails translation)."""
        if await asyncio.to_thread(self._has_valid_pdf_file, manifest.original_pdf_path):
            return manifest.original_pdf_path, []

        orig_target = out_dir / f"{stem}_original.pdf"
        acq_warnings: list[str] = []

        arxiv_ref = project.arxiv_id or manifest.arxiv_ref
        if try_arxiv_download and arxiv_ref:
            try:
                saved_pdf = await download_arxiv_pdf(
                    arxiv_ref,
                    orig_target,
                    client=self.http_client,
                )
                manifest.original_pdf_path = str(saved_pdf)
                return str(saved_pdf), []
            except Exception as exc:
                acq_warnings.append(
                    f"arXiv official PDF download failed ({exc}); "
                    "falling back to local original LaTeX compilation."
                )

        if try_compile_fallback:
            try:
                orig_res = await compile_original_latex_project(project, orig_target)
                if (
                    orig_res.success
                    and orig_res.pdf_path
                    and await asyncio.to_thread(self._has_valid_pdf_file, orig_res.pdf_path)
                ):
                    manifest.original_pdf_path = orig_res.pdf_path
                    return orig_res.pdf_path, acq_warnings
                acq_warnings.append(
                    f"Original LaTeX PDF compile unavailable "
                    f"({orig_res.error_summary or 'compilation failed'})."
                )
            except Exception as exc:
                acq_warnings.append(
                    f"Original LaTeX PDF compile failed ({type(exc).__name__}: {exc})."
                )

        return None, acq_warnings

    async def _compile_latex_inline_bilingual(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        out_dir: Path,
        stem: str,
        parsed: ParsedLatexDocument | None = None,
        brain: TranslationBrain | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Compile Track A source-inline bilingual PDF (`latex_inline`)."""
        owns_client = False
        llm_client: AsyncLLMClient | None = None
        active_brain = brain
        active_parsed = parsed
        cfg = self._build_job_config(job, manifest)
        src_lang = cfg.source_lang if cfg.source_lang != "auto" else "en"
        try:
            if active_brain is None:
                llm_client = self.llm_client_factory(cfg, self.db)
                owns_client = True
                active_brain = TranslationBrain(db=self.db, config=cfg, llm_client=llm_client)
            if active_parsed is None:
                _, _, saved_doc = await asyncio.to_thread(self._load_job_context, job.job_id)
                project = await self._load_or_restore_latex_project(
                    manifest, out_dir, main_tex=manifest.latex_main_tex
                )
                active_parsed = await asyncio.to_thread(
                    parse_latex_project,
                    project,
                    source_lang=src_lang,
                    target_lang=job.target_lang,
                )
                await asyncio.to_thread(
                    _sync_translations_onto_doc,
                    active_parsed.doc,
                    saved_doc,
                    self.override_store,
                    job.target_lang,
                )
            latex_pipeline = TrackALatexPipeline(active_brain)
            res = await latex_pipeline.compile_parsed(
                active_parsed,
                out_dir,
                options=LatexPipelineOptions(
                    source_lang=src_lang,
                    target_lang=job.target_lang,
                    main_tex=active_parsed.project.main_tex,
                    build_translated=False,
                    build_bilingual=True,
                    save_ir_json=False,
                ),
                output_stem=stem,
            )
        finally:
            if owns_client and llm_client is not None:
                with contextlib.suppress(Exception):
                    await llm_client.aclose()

        if (
            res.bilingual_compile
            and res.bilingual_compile.success
            and res.bilingual_compile.pdf_path
        ):
            return (
                res.bilingual_compile.pdf_path,
                res.bilingual_synctex_json_path,
                None,
            )
        err = (
            res.bilingual_compile.error_summary
            if res.bilingual_compile
            else "Bilingual LaTeX compilation failed."
        )
        return None, None, err or "Bilingual LaTeX compilation failed."

    def _ensure_track_a_alignment_sync(
        self,
        *,
        job_id: str,
        manifest: JobArtifactManifest,
        orig_pdf_path: str | Path | None = None,
        tr_pdf_path: str | Path | None = None,
        doc: DocumentIR | None = None,
        synctex_index: SyncTexIndex | None = None,
        synctex_path: str | Path | None = None,
    ) -> DocumentAlignment | None:
        """Compute or load cached content alignment between Track A original & translated PDFs."""
        if manifest.track != TrackType.LATEX:
            return None
        orig_raw = orig_pdf_path or manifest.original_pdf_path
        tr_raw = tr_pdf_path or manifest.translated_pdf_path
        if not orig_raw or not tr_raw:
            return None
        orig_p = Path(orig_raw)
        tr_p = Path(tr_raw)
        if not orig_p.is_file() or not tr_p.is_file():
            return None

        try:
            orig_fp = pdf_file_fingerprint(orig_p)
            tr_fp = pdf_file_fingerprint(tr_p)
        except OSError:
            return None

        out_dir = self.workspace.output_dir_for_job(job_id)
        stem = self._latex_artifact_stem(job_id, manifest)
        cache_path = (
            Path(manifest.alignment_json_path)
            if manifest.alignment_json_path
            else (out_dir / f"{stem}_alignment.json")
        )
        if cache_path.is_file():
            with contextlib.suppress(Exception):
                cached = DocumentAlignment.load_json(cache_path)
                if (
                    cached.orig_fingerprint == orig_fp
                    and cached.tr_fingerprint == tr_fp
                    and cached.orig_num_pages > 0
                    and cached.tr_num_pages > 0
                ):
                    manifest.alignment_json_path = str(cache_path)
                    return cached

        active_doc = doc
        if active_doc is None and manifest.ir_json_path and Path(manifest.ir_json_path).is_file():
            with contextlib.suppress(Exception):
                active_doc = DocumentIR.load_json(manifest.ir_json_path)

        active_st = synctex_index
        st_candidate = synctex_path or manifest.synctex_json_path
        if active_st is None and st_candidate and Path(st_candidate).is_file():
            with contextlib.suppress(Exception):
                active_st = SyncTexIndex.load_json(st_candidate)

        try:
            alignment = build_document_alignment(
                orig_p,
                tr_p,
                doc_ir=active_doc,
                synctex_index=active_st,
            )
            saved = alignment.save_json_atomic(cache_path)
            manifest.alignment_json_path = str(saved)
            return alignment
        except Exception:
            return None

    async def _compose_latex_bilingual_pdf(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        out_dir: Path,
        stem: str,
        requested_layout: JobBilingualLayout,
        tr_pdf_path: str | None,
        project: LatexProject | None = None,
        parsed: ParsedLatexDocument | None = None,
        brain: TranslationBrain | None = None,
        acquire_original_if_missing: bool = True,
    ) -> tuple[str | None, list[str]]:
        """Build Track A bilingual PDF according to `requested_layout` with graceful fallback.

        - For `side_by_side` / `interleaved` / `top_bottom`: composes `original_pdf` +
          `translated_pdf` via Track B's 2-pass `build_bilingual_pdf`. Acquires `original_pdf`
          on demand if missing (when `acquire_original_if_missing=True`); if completely
          unavailable, gracefully falls back to `latex_inline`.
        - For `latex_inline`: builds the LaTeX source-compiled inline bilingual PDF.
        """
        warnings: list[str] = []

        if requested_layout in PDF_BILINGUAL_LAYOUTS:
            orig_pdf: str | None = None
            if await asyncio.to_thread(self._has_valid_pdf_file, manifest.original_pdf_path):
                orig_pdf = manifest.original_pdf_path
            elif acquire_original_if_missing:
                active_proj = project
                if active_proj is None:
                    active_proj = await self._load_or_restore_latex_project(
                        manifest, out_dir, main_tex=manifest.latex_main_tex
                    )
                orig_pdf, acq_warns = await self._acquire_latex_original_pdf(
                    manifest=manifest,
                    project=active_proj,
                    out_dir=out_dir,
                    stem=stem,
                    try_compile_fallback=True,
                )
                warnings.extend(acq_warns)

            if orig_pdf and tr_pdf_path and await asyncio.to_thread(
                self._has_valid_pdf_file, tr_pdf_path
            ):
                safe_orig = self.path_whitelist.require_readable(orig_pdf)
                safe_tr = self.path_whitelist.require_artifact(tr_pdf_path)
                pdf_layout: BilingualLayout = requested_layout  # type: ignore[assignment]
                bi_pdf_path = (
                    out_dir / f"{stem}_bilingual_{pdf_layout}_{job.target_lang}.pdf"
                )
                alignment = await asyncio.to_thread(
                    self._ensure_track_a_alignment_sync,
                    job_id=job.job_id,
                    manifest=manifest,
                    orig_pdf_path=safe_orig,
                    tr_pdf_path=safe_tr,
                    doc=parsed.doc if parsed is not None else None,
                )
                aligned_pairs: list[tuple[int | None, int | None]] | None = None
                if alignment is not None and alignment.bilingual_pairs:
                    aligned_pairs = [
                        (p.orig_page, p.tr_page) for p in alignment.bilingual_pairs
                    ]
                bi_rep = await asyncio.to_thread(
                    build_bilingual_pdf,
                    safe_orig,
                    safe_tr,
                    bi_pdf_path,
                    layout=pdf_layout,
                    page_pairs=aligned_pairs,
                    font_engine=self.font_engine,
                )
                warnings.extend(bi_rep.warnings)
                manifest.bilingual_layout = pdf_layout
                manifest.bilingual_pdf_path = bi_rep.output_path
                manifest.bilingual_output_path = bi_rep.output_path
                manifest.bilingual_synctex_json_path = None
                return bi_rep.output_path, warnings

            warnings.append(
                "Original PDF unavailable for Track A PDF composition; "
                "falling back to LaTeX inline bilingual PDF (latex_inline)."
            )

        bi_pdf, bi_st, err_msg = await self._compile_latex_inline_bilingual(
            job=job,
            manifest=manifest,
            out_dir=out_dir,
            stem=stem,
            parsed=parsed,
            brain=brain,
        )
        if bi_pdf is not None:
            manifest.bilingual_layout = "latex_inline"
            manifest.bilingual_pdf_path = bi_pdf
            manifest.bilingual_output_path = bi_pdf
            manifest.bilingual_synctex_json_path = bi_st
            return bi_pdf, warnings
        warnings.append(err_msg or "Bilingual LaTeX compilation failed.")
        return None, warnings

    async def _run_latex_track(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        cfg: AppConfig,
        brain: TranslationBrain,
        out_dir: Path,
        glossary_approved: bool,
        progress_cb: Callable[[int, int, int], None],
        cancel_event: asyncio.Event,
    ) -> None:
        main_tex = job.config_snapshot.get("main_tex")
        project = await self._load_or_restore_latex_project(manifest, out_dir, main_tex=main_tex)
        stem = self._latex_artifact_stem(job.job_id, manifest, project)

        # For arXiv tasks, fetch official arXiv PDF alongside e-print source bundle ONCE;
        # download failure is non-fatal and automatically falls back to local original compile.
        early_orig_warnings: list[str] = []
        arxiv_pdf_attempted = False
        if project.arxiv_id or manifest.arxiv_ref:
            arxiv_pdf_attempted = True
            _orig_p, early_orig_warnings = await self._acquire_latex_original_pdf(
                manifest=manifest,
                project=project,
                out_dir=out_dir,
                stem=stem,
                try_arxiv_download=True,
                try_compile_fallback=False,
            )

        src_lang = cfg.source_lang if cfg.source_lang != "auto" else "en"
        parsed = await asyncio.to_thread(
            parse_latex_project,
            project,
            source_lang=src_lang,
            target_lang=cfg.target_lang,
        )

        # Restore previously saved translations / overrides if resuming
        if manifest.ir_json_path and Path(manifest.ir_json_path).is_file():
            saved_doc = await asyncio.to_thread(DocumentIR.load_json, manifest.ir_json_path)
            await asyncio.to_thread(
                _sync_translations_onto_doc,
                parsed.doc,
                saved_doc,
                self.override_store,
                cfg.target_lang,
            )

        ir_path = out_dir / f"{stem}_ir.json"
        await asyncio.to_thread(parsed.doc.save_json_atomic, ir_path)
        manifest.ir_json_path = str(ir_path)
        await asyncio.to_thread(self._finalize_doc_metadata, job.job_id, parsed.doc, manifest)
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        tr_result = await brain.translate_document(
            parsed.doc,
            job_id=job.job_id,
            glossary_approved=glossary_approved,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            mark_completed=False,
        )
        await asyncio.to_thread(parsed.doc.save_json_atomic, ir_path)

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            await asyncio.to_thread(self.workspace.save_manifest, manifest)
            self.event_bus.publish(
                "glossary_ready",
                job_id=job.job_id,
                doc_id=parsed.doc.doc_id,
                data={
                    "status": JobStatus.AWAITING_GLOSSARY_REVIEW.value,
                    "terms_count": len(
                        tr_result.glossary_result.extracted_entries
                        if tr_result.glossary_result
                        else []
                    ),
                },
            )
            return

        self.event_bus.publish(
            "stage_changed",
            job_id=job.job_id,
            doc_id=parsed.doc.doc_id,
            data={"stage": "compile", "track": TrackType.LATEX.value},
        )
        warnings: list[str] = list(early_orig_warnings)

        # Ensure original PDF is acquired (local compile for local LaTeX or arXiv PDF fallback);
        # best-effort: never fails translation if original compilation fails, and never retries
        # an arXiv PDF download that already failed above.
        if not await asyncio.to_thread(self._has_valid_pdf_file, manifest.original_pdf_path):
            _orig_p, compile_orig_warns = await self._acquire_latex_original_pdf(
                manifest=manifest,
                project=project,
                out_dir=out_dir,
                stem=stem,
                try_arxiv_download=not arxiv_pdf_attempted,
                try_compile_fallback=True,
            )
            for w in compile_orig_warns:
                if w not in warnings:
                    warnings.append(w)

        active_layout: JobBilingualLayout = (
            manifest.bilingual_layout  # type: ignore[assignment]
            if manifest.bilingual_layout in LATEX_BILINGUAL_LAYOUTS
            else "side_by_side"
        )
        compile_inline_now = active_layout == "latex_inline"

        latex_pipeline = TrackALatexPipeline(brain)
        compile_opts = LatexPipelineOptions(
            source_lang=src_lang,
            target_lang=cfg.target_lang,
            main_tex=project.main_tex,
            build_translated=True,
            build_bilingual=compile_inline_now,
            save_ir_json=True,
            save_synctex_json=True,
            save_synctex_gz=True,
        )
        res = await latex_pipeline.compile_parsed(
            parsed,
            out_dir,
            options=compile_opts,
            translation_result=tr_result,
            output_stem=stem,
        )

        tr_pdf = (
            res.translated_compile.pdf_path
            if (res.translated_compile and res.translated_compile.success)
            else None
        )
        if res.translated_compile and not res.translated_compile.success:
            warnings.append(res.translated_compile.error_summary or "LaTeX compile failed.")

        if res.translated_synctex_json_path:
            manifest.synctex_json_path = res.translated_synctex_json_path

        bi_pdf: str | None = None
        bi_synctex: str | None = None
        if compile_inline_now:
            if res.bilingual_compile and res.bilingual_compile.success:
                bi_pdf = res.bilingual_compile.pdf_path
                bi_synctex = res.bilingual_synctex_json_path
                manifest.bilingual_layout = "latex_inline"
            elif res.bilingual_compile:
                warnings.append(
                    res.bilingual_compile.error_summary or "Bilingual LaTeX compile failed."
                )
        elif tr_pdf is not None:
            bi_pdf, bi_warns = await self._compose_latex_bilingual_pdf(
                job=job,
                manifest=manifest,
                out_dir=out_dir,
                stem=stem,
                requested_layout=active_layout,
                tr_pdf_path=tr_pdf,
                project=project,
                parsed=parsed,
                brain=brain,
                acquire_original_if_missing=False,
            )
            bi_synctex = manifest.bilingual_synctex_json_path
            for w in bi_warns:
                if w not in warnings:
                    warnings.append(w)

        bi_html_out = await asyncio.to_thread(
            render_bilingual_html,
            parsed.doc,
            out_dir / f"{stem}_bilingual_{cfg.target_lang}.html",
        )
        reflow_rep = await asyncio.to_thread(
            render_bilingual_reflow_pdf,
            parsed.doc,
            out_dir / f"{stem}_bilingual_reflow_{cfg.target_lang}.pdf",
            options=ReflowPdfOptions(
                source_lang=parsed.doc.metadata.source_lang,
                target_lang=cfg.target_lang,
            ),
            font_engine=self.font_engine,
        )

        matcher = await asyncio.to_thread(
            self.glossary_store.build_matcher,
            source_lang=parsed.doc.metadata.source_lang,
            target_lang=cfg.target_lang,
            domain=parsed.doc.metadata.domain or "general",
            doc_id=parsed.doc.doc_id,
        )
        qa_summary, failed_ids = await asyncio.to_thread(
            _compute_qa_summary,
            parsed.doc,
            source_lang=parsed.doc.metadata.source_lang,
            target_lang=cfg.target_lang,
            glossary_matcher=matcher,
        )

        manifest.translated_pdf_path = tr_pdf
        manifest.bilingual_pdf_path = bi_pdf
        manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
        manifest.bilingual_reflow_dirty = False
        manifest.bilingual_html_path = str(bi_html_out)
        manifest.translated_output_path = tr_pdf
        manifest.bilingual_output_path = bi_pdf
        manifest.ir_json_path = res.ir_json_path or str(ir_path)
        manifest.synctex_json_path = res.translated_synctex_json_path
        manifest.bilingual_synctex_json_path = bi_synctex
        manifest.qa_summary = qa_summary
        manifest.failed_block_ids = failed_ids
        manifest.artifact_version += 1
        manifest.warnings = warnings
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        compile_failed = (tr_pdf is None) or (bi_pdf is None)
        if res.status == JobStatus.FAILED or compile_failed:
            await asyncio.to_thread(
                self.job_store.update_job,
                job.job_id,
                status=JobStatus.FAILED,
                error_message="; ".join(warnings) or "LaTeX compilation failed.",
            )
            self.event_bus.publish(
                "job_failed",
                job_id=job.job_id,
                doc_id=parsed.doc.doc_id,
                data={"status": JobStatus.FAILED.value, "warnings": warnings},
            )
            return

        await asyncio.to_thread(
            self.job_store.update_job,
            job.job_id,
            status=JobStatus.COMPLETED,
            current_stage=JobStage.DONE,
            total_blocks=qa_summary["total_translatable"],
            completed_blocks=qa_summary["translated_blocks"],
            failed_blocks=len(failed_ids),
        )
        self.event_bus.publish(
            "render_completed",
            job_id=job.job_id,
            doc_id=parsed.doc.doc_id,
            data={"artifact_version": manifest.artifact_version, "partial": False},
        )
        self.event_bus.publish(
            "job_completed",
            job_id=job.job_id,
            doc_id=parsed.doc.doc_id,
            data={"status": JobStatus.COMPLETED.value, "qa_summary": qa_summary},
        )

    async def _run_format_track(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        cfg: AppConfig,
        brain: TranslationBrain,
        out_dir: Path,
        glossary_approved: bool,
        progress_cb: Callable[[int, int, int], None],
        cancel_event: asyncio.Event,
    ) -> None:
        src = Path(manifest.source_path).resolve()
        stem = src.stem
        ext = src.suffix
        resolved_track, parsed = await asyncio.to_thread(
            parse_format_to_ir,
            src,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
            track=manifest.track,
        )
        if manifest.ir_json_path and Path(manifest.ir_json_path).is_file():
            saved_doc = await asyncio.to_thread(DocumentIR.load_json, manifest.ir_json_path)
            await asyncio.to_thread(
                _sync_translations_onto_doc,
                parsed.doc,
                saved_doc,
                self.override_store,
                cfg.target_lang,
            )

        ir_path = out_dir / f"{stem}_ir.json"
        await asyncio.to_thread(parsed.doc.save_json_atomic, ir_path)
        manifest.ir_json_path = str(ir_path)
        await asyncio.to_thread(self._finalize_doc_metadata, job.job_id, parsed.doc, manifest)
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        tr_result = await brain.translate_document(
            parsed.doc,
            job_id=job.job_id,
            glossary_approved=glossary_approved,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            mark_completed=False,
        )
        await asyncio.to_thread(parsed.doc.save_json_atomic, ir_path)

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            await asyncio.to_thread(self.workspace.save_manifest, manifest)
            self.event_bus.publish(
                "glossary_ready",
                job_id=job.job_id,
                doc_id=parsed.doc.doc_id,
                data={"status": JobStatus.AWAITING_GLOSSARY_REVIEW.value},
            )
            return

        tr_out = await asyncio.to_thread(
            write_format_from_ir,
            resolved_track,
            parsed,
            out_dir / f"{stem}_{cfg.target_lang}{ext}",
            mode="translated",
        )
        bi_out = await asyncio.to_thread(
            write_format_from_ir,
            resolved_track,
            parsed,
            out_dir / f"{stem}_bilingual_{cfg.target_lang}{ext}",
            mode="bilingual",
        )
        bi_html = await asyncio.to_thread(
            render_bilingual_html,
            parsed.doc,
            out_dir / f"{stem}_bilingual_{cfg.target_lang}.html",
        )
        reflow_rep = await asyncio.to_thread(
            render_bilingual_reflow_pdf,
            parsed.doc,
            out_dir / f"{stem}_bilingual_reflow_{cfg.target_lang}.pdf",
            options=ReflowPdfOptions(
                source_lang=parsed.doc.metadata.source_lang,
                target_lang=cfg.target_lang,
            ),
            font_engine=self.font_engine,
        )

        matcher = await asyncio.to_thread(
            self.glossary_store.build_matcher,
            source_lang=parsed.doc.metadata.source_lang,
            target_lang=cfg.target_lang,
            domain=parsed.doc.metadata.domain or "general",
            doc_id=parsed.doc.doc_id,
        )
        qa_summary, failed_ids = await asyncio.to_thread(
            _compute_qa_summary,
            parsed.doc,
            source_lang=parsed.doc.metadata.source_lang,
            target_lang=cfg.target_lang,
            glossary_matcher=matcher,
        )

        manifest.translated_output_path = str(tr_out)
        manifest.bilingual_output_path = str(bi_out)
        manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
        manifest.bilingual_reflow_dirty = False
        manifest.bilingual_html_path = str(bi_html)
        manifest.qa_summary = qa_summary
        manifest.failed_block_ids = failed_ids
        manifest.artifact_version += 1
        await asyncio.to_thread(self.workspace.save_manifest, manifest)

        await asyncio.to_thread(
            self.job_store.update_job,
            job.job_id,
            status=tr_result.status,
            current_stage=(
                JobStage.DONE if tr_result.status == JobStatus.COMPLETED else JobStage.TRANSLATE
            ),
            total_blocks=qa_summary["total_translatable"],
            completed_blocks=qa_summary["translated_blocks"],
            failed_blocks=len(failed_ids),
        )
        self.event_bus.publish(
            "render_completed",
            job_id=job.job_id,
            doc_id=parsed.doc.doc_id,
            data={"artifact_version": manifest.artifact_version, "partial": False},
        )
        self.event_bus.publish(
            "job_completed",
            job_id=job.job_id,
            doc_id=parsed.doc.doc_id,
            data={"status": tr_result.status.value, "qa_summary": qa_summary},
        )

    # ------------------------------------------------------------------
    # Inspection, Manual Edit & Lock, Retranslate & Fast Partial Writeback
    # ------------------------------------------------------------------

    def _load_job_context(self, job_id: str) -> tuple[JobRecord, JobArtifactManifest, DocumentIR]:
        job = self.job_store.get_job(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        manifest = self.workspace.load_manifest(job_id)
        if manifest is None:
            raise KeyError(f"Job manifest not found: {job_id!r}")
        if not manifest.ir_json_path or not Path(manifest.ir_json_path).is_file():
            raise FileNotFoundError(f"Document IR is not ready yet for job {job_id!r}.")
        doc = DocumentIR.load_json(manifest.ir_json_path)
        return job, manifest, doc

    def _serialize_block_item(
        self,
        block: BlockNode,
        *,
        doc: DocumentIR,
        source_lang: str,
        target_lang: str,
        matcher: Any | None,
        overrides_by_id: dict[str, Any],
        synctex_index: SyncTexIndex | None,
        failed_set: set[str],
    ) -> dict[str, Any]:
        payload = block.to_tagged_text()
        src_plain = block.plain_text()
        tr_plain = block.translated_plain_text()
        tr_tagged = _translated_tagged_text_for_block(block) if block.translated_spans else ""
        matched_entries = matcher.relevant_entries(src_plain) if matcher is not None else []
        matched_pairs = [(e.source_term, e.target_term) for e in matched_entries]

        qa_report: QualityReport | None = None
        if block.translatable and block.translated_spans is not None:
            qa_report = check_translation(
                payload.tagged_text,
                tr_tagged,
                source_lang=source_lang,
                target_lang=target_lang,
                tag_map=payload.tag_map,
                strict_protected_text=False,
                matched_glossary_terms=matched_pairs,
            )

        ov = overrides_by_id.get(block.block_id)
        synctex_locs: list[dict[str, Any]] = []
        if synctex_index is not None:
            for loc in synctex_index.block_locations.get(block.block_id, ()):
                synctex_locs.append(
                    {
                        "page_index": loc.page_index,
                        "bbox": loc.bbox.model_dump(mode="json"),
                        "file_path": loc.file_path,
                        "orig_line": loc.orig_line,
                        "build_line": loc.build_line,
                    }
                )

        anchors = [
            {
                "kind": a.kind.value,
                "order": a.order,
                "page_index": a.page_index,
                "bbox": a.bbox.model_dump(mode="json") if a.bbox is not None else None,
                "column_index": a.column_index,
                "rotation": a.rotation,
                "file_path": a.file_path,
                "start_line": a.start_line,
                "end_line": a.end_line,
                "xpath_or_selector": a.xpath_or_selector,
                "item_index": a.item_index,
            }
            for a in block.anchors
        ]
        page_indices = sorted(
            {
                *[a.page_index for a in block.anchors if a.page_index is not None],
                *[loc["page_index"] for loc in synctex_locs],
            }
        )
        is_failed = (
            block.block_id in failed_set
            or (qa_report is not None and not qa_report.passed)
            or (
                block.translatable
                and block.block_type not in _NON_TRANSLATABLE_TYPES
                and block.translated_spans is None
                and should_translate_text(
                    payload.tagged_text, source_lang=source_lang, target_lang=target_lang
                )
            )
        )

        return {
            "block_id": block.block_id,
            "block_type": block.block_type.value,
            "reading_order": block.reading_order,
            "section_id": block.section_id,
            "section_path": _format_section_path(doc, block.block_id),
            "translatable": block.translatable,
            "user_locked": block.user_locked,
            "source_text": src_plain,
            "source_tagged_text": payload.tagged_text,
            "translated_text": tr_plain,
            "translated_tagged_text": tr_tagged,
            "has_inline_tags": bool(payload.tag_map.entries),
            "page_indices": page_indices,
            "anchors": anchors,
            "synctex_locations": synctex_locs,
            "matched_glossary": [
                {
                    "entry_id": e.entry_id,
                    "source_term": e.source_term,
                    "target_term": e.target_term,
                    "note": e.note,
                    "user_locked": e.user_locked,
                }
                for e in matched_entries
            ],
            "qa_report": qa_report.model_dump(mode="json") if qa_report is not None else None,
            "has_override": ov is not None,
            "override_note": ov.note if ov is not None else "",
            "failed": is_failed,
            "vlm_enhanced": bool(block.metadata.get("vlm_enhanced", False)),
            "vlm_latex": block.metadata.get("vlm_latex"),
            "vlm_description": block.metadata.get("vlm_description"),
            "vlm_figure_annotations": block.metadata.get("vlm_figure_annotations"),
            "vlm_figure_summary": block.metadata.get("vlm_figure_summary"),
        }

    def inspect_blocks(
        self,
        job_id: str,
        *,
        page_index: int | None = None,
        failed_only: bool = False,
        translatable_only: bool = False,
        search: str | None = None,
    ) -> dict[str, Any]:
        """Return enriched per-block inspection view for the dual-pane workbench."""
        job, manifest, doc = self._load_job_context(job_id)
        matcher = self.glossary_store.build_matcher(
            source_lang=doc.metadata.source_lang,
            target_lang=job.target_lang,
            domain=job.domain or doc.metadata.domain or "general",
            doc_id=doc.doc_id,
        )
        overrides_by_id = {
            ov.block_id: ov
            for ov in self.override_store.list_overrides(doc.doc_id, target_lang=job.target_lang)
        }
        synctex_index: SyncTexIndex | None = None
        if manifest.synctex_json_path and Path(manifest.synctex_json_path).is_file():
            with contextlib.suppress(Exception):
                synctex_index = SyncTexIndex.load_json(manifest.synctex_json_path)

        failed_set = set(manifest.failed_block_ids)
        query_folded = (search or "").strip().casefold()
        items: list[dict[str, Any]] = []

        for blk in doc.iter_all_blocks():
            if blk.block_type == BlockType.TABLE and blk.table is not None:
                continue
            if translatable_only and not blk.translatable:
                continue
            item = self._serialize_block_item(
                blk,
                doc=doc,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                matcher=matcher,
                overrides_by_id=overrides_by_id,
                synctex_index=synctex_index,
                failed_set=failed_set,
            )
            if page_index is not None and page_index not in item["page_indices"]:
                continue
            if failed_only and not item["failed"]:
                continue
            if query_folded and (
                query_folded not in item["source_text"].casefold()
                and query_folded not in (item["translated_text"] or "").casefold()
                and query_folded not in item["block_id"].casefold()
            ):
                continue
            items.append(item)

        pages = [
            {
                "page_index": p.page_index,
                "width": p.width,
                "height": p.height,
                "rotation": p.rotation,
                "is_scanned": p.is_scanned,
            }
            for p in doc.pages
        ]
        alignment_payload: dict[str, Any] | None = None
        if manifest.track == TrackType.LATEX:
            align_obj = self._ensure_track_a_alignment_sync(
                job_id=job_id,
                manifest=manifest,
                doc=doc,
                synctex_index=synctex_index,
            )
            if align_obj is not None:
                alignment_payload = {
                    "available": True,
                    **align_obj.model_dump(mode="json"),
                }

        return {
            "job_id": job_id,
            "doc_id": doc.doc_id,
            "track": manifest.track.value,
            "artifact_version": manifest.artifact_version,
            "pages": pages,
            "total_blocks": len(items),
            "blocks": items,
            "alignment": alignment_payload,
        }

    async def _partial_writeback(
        self,
        *,
        job: JobRecord,
        manifest: JobArtifactManifest,
        doc: DocumentIR,
        affected_pages: list[int],
    ) -> PartialWritebackResult:
        """Fast partial PDF writeback (Track B) or clean recompile/writeback (Track A/C)."""
        t0 = time.perf_counter()
        out_dir = self.workspace.output_dir_for_job(job.job_id)
        warnings: list[str] = []
        rerendered_pages: list[int] = []

        if manifest.track == TrackType.PDF:
            src_pdf = Path(manifest.original_pdf_path or manifest.source_path).resolve()
            stem = src_pdf.stem
            tr_pdf = Path(
                manifest.translated_pdf_path or (out_dir / f"{stem}_{job.target_lang}.pdf")
            )
            bi_layout: BilingualLayout = (
                manifest.bilingual_layout
                if manifest.bilingual_layout in {"side_by_side", "interleaved", "top_bottom"}
                else "side_by_side"
            )
            bi_pdf = Path(
                manifest.bilingual_pdf_path
                or (out_dir / f"{stem}_bilingual_{bi_layout}_{job.target_lang}.pdf")
            )
            bi_html = Path(
                manifest.bilingual_html_path
                or (out_dir / f"{stem}_bilingual_{job.target_lang}.html")
            )

            render_opts = PdfRenderOptions(target_lang=job.target_lang)
            if affected_pages and tr_pdf.is_file():
                tr_rep = await asyncio.to_thread(
                    rerender_pdf_pages,
                    doc,
                    src_pdf,
                    tr_pdf,
                    affected_pages,
                    output_pdf_path=tr_pdf,
                    options=render_opts,
                    font_engine=self.font_engine,
                )
            else:
                tr_rep = await asyncio.to_thread(
                    render_translated_pdf,
                    doc,
                    src_pdf,
                    tr_pdf,
                    options=render_opts,
                    font_engine=self.font_engine,
                )
            warnings.extend(tr_rep.warnings)
            rerendered_pages = list(tr_rep.rendered_page_indices)
            manifest.translated_pdf_path = tr_rep.output_path
            manifest.translated_output_path = tr_rep.output_path

            if bi_pdf.is_file() and affected_pages:
                bi_rep = await asyncio.to_thread(
                    update_bilingual_pdf_pages,
                    src_pdf,
                    tr_rep.output_path,
                    bi_pdf,
                    affected_pages,
                    output_pdf_path=bi_pdf,
                    layout=bi_layout,
                )
            else:
                bi_rep = await asyncio.to_thread(
                    build_bilingual_pdf,
                    src_pdf,
                    tr_rep.output_path,
                    bi_pdf,
                    layout=bi_layout,
                )
            warnings.extend(bi_rep.warnings)
            manifest.bilingual_pdf_path = bi_rep.output_path
            manifest.bilingual_output_path = bi_rep.output_path

            html_out = await asyncio.to_thread(render_bilingual_html, doc, bi_html)
            manifest.bilingual_html_path = str(html_out)
            reflow_pdf = Path(
                manifest.bilingual_reflow_pdf_path
                or (out_dir / f"{stem}_bilingual_reflow_{job.target_lang}.pdf")
            )
            if len(doc.pages) <= self.reflow_sync_max_pages:
                reflow_rep = await asyncio.to_thread(
                    render_bilingual_reflow_pdf,
                    doc,
                    reflow_pdf,
                    options=ReflowPdfOptions(
                        source_lang=doc.metadata.source_lang,
                        target_lang=job.target_lang,
                    ),
                    font_engine=self.font_engine,
                )
                warnings.extend(reflow_rep.warnings)
                manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
                manifest.bilingual_reflow_dirty = False
            else:
                # Defer full multi-page reflow rebuild on large documents (>30p) so single-block
                # edits stay sub-second; refreshed lazily on view/export via ensure_artifact_fresh.
                manifest.bilingual_reflow_dirty = True
            manifest.partial_render_count += 1
            manifest.last_rendered_pages = rerendered_pages

        elif manifest.track == TrackType.LATEX:
            cfg = self._build_job_config(job, manifest)
            llm_client = self.llm_client_factory(cfg, self.db)
            try:
                brain = TranslationBrain(db=self.db, config=cfg, llm_client=llm_client)
                project = await self._load_or_restore_latex_project(
                    manifest, out_dir, main_tex=manifest.latex_main_tex
                )
                src_lang = cfg.source_lang if cfg.source_lang != "auto" else "en"
                parsed = await asyncio.to_thread(
                    parse_latex_project,
                    project,
                    source_lang=src_lang,
                    target_lang=job.target_lang,
                )
                await asyncio.to_thread(
                    _sync_translations_onto_doc,
                    parsed.doc,
                    doc,
                    self.override_store,
                    job.target_lang,
                )
                stem = self._latex_artifact_stem(job.job_id, manifest, project)
                active_layout: JobBilingualLayout = (
                    manifest.bilingual_layout  # type: ignore[assignment]
                    if manifest.bilingual_layout in LATEX_BILINGUAL_LAYOUTS
                    else "side_by_side"
                )
                compile_inline_now = active_layout == "latex_inline"
                latex_pipeline = TrackALatexPipeline(brain)
                res = await latex_pipeline.compile_parsed(
                    parsed,
                    out_dir,
                    options=LatexPipelineOptions(
                        source_lang=src_lang,
                        target_lang=job.target_lang,
                        main_tex=project.main_tex,
                        build_translated=True,
                        build_bilingual=compile_inline_now,
                        save_ir_json=False,
                    ),
                    output_stem=stem,
                )
                tr_pdf: str | None = None
                if res.translated_compile and res.translated_compile.success:
                    tr_pdf = res.translated_compile.pdf_path
                    manifest.translated_pdf_path = tr_pdf
                    manifest.translated_output_path = tr_pdf
                elif res.translated_compile:
                    warnings.append(res.translated_compile.error_summary or "LaTeX recompile error")

                if res.translated_synctex_json_path:
                    manifest.synctex_json_path = res.translated_synctex_json_path

                if compile_inline_now:
                    if res.bilingual_compile and res.bilingual_compile.success:
                        manifest.bilingual_pdf_path = res.bilingual_compile.pdf_path
                        manifest.bilingual_output_path = res.bilingual_compile.pdf_path
                        manifest.bilingual_layout = "latex_inline"
                    elif res.bilingual_compile:
                        warnings.append(
                            res.bilingual_compile.error_summary
                            or "Bilingual LaTeX recompile error"
                        )
                    if res.bilingual_synctex_json_path:
                        manifest.bilingual_synctex_json_path = res.bilingual_synctex_json_path
                elif tr_pdf is not None:
                    _bi_pdf, bi_warns = await self._compose_latex_bilingual_pdf(
                        job=job,
                        manifest=manifest,
                        out_dir=out_dir,
                        stem=stem,
                        requested_layout=active_layout,
                        tr_pdf_path=tr_pdf,
                        project=project,
                        parsed=parsed,
                        brain=brain,
                    )
                    warnings.extend(bi_warns)

                bi_html_out = await asyncio.to_thread(
                    render_bilingual_html,
                    parsed.doc,
                    out_dir / f"{stem}_bilingual_{job.target_lang}.html",
                )
                manifest.bilingual_html_path = str(bi_html_out)
                reflow_rep = await asyncio.to_thread(
                    render_bilingual_reflow_pdf,
                    parsed.doc,
                    out_dir / f"{stem}_bilingual_reflow_{job.target_lang}.pdf",
                    options=ReflowPdfOptions(
                        source_lang=parsed.doc.metadata.source_lang,
                        target_lang=job.target_lang,
                    ),
                    font_engine=self.font_engine,
                )
                manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
                manifest.bilingual_reflow_dirty = False
                manifest.partial_render_count += 1
            finally:
                with contextlib.suppress(Exception):
                    await llm_client.aclose()
        else:
            src = Path(manifest.source_path).resolve()
            stem = src.stem
            ext = src.suffix
            resolved_track, parsed = await asyncio.to_thread(
                parse_format_to_ir,
                src,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                track=manifest.track,
            )
            await asyncio.to_thread(
                _sync_translations_onto_doc,
                parsed.doc,
                doc,
                self.override_store,
                job.target_lang,
            )
            tr_out = await asyncio.to_thread(
                write_format_from_ir,
                resolved_track,
                parsed,
                out_dir / f"{stem}_{job.target_lang}{ext}",
                mode="translated",
            )
            bi_out = await asyncio.to_thread(
                write_format_from_ir,
                resolved_track,
                parsed,
                out_dir / f"{stem}_bilingual_{job.target_lang}{ext}",
                mode="bilingual",
            )
            bi_html = await asyncio.to_thread(
                render_bilingual_html,
                parsed.doc,
                out_dir / f"{stem}_bilingual_{job.target_lang}.html",
            )
            reflow_rep = await asyncio.to_thread(
                render_bilingual_reflow_pdf,
                parsed.doc,
                out_dir / f"{stem}_bilingual_reflow_{job.target_lang}.pdf",
                options=ReflowPdfOptions(
                    source_lang=parsed.doc.metadata.source_lang,
                    target_lang=job.target_lang,
                ),
                font_engine=self.font_engine,
            )
            manifest.translated_output_path = str(tr_out)
            manifest.bilingual_output_path = str(bi_out)
            manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
            manifest.bilingual_reflow_dirty = False
            manifest.bilingual_html_path = str(bi_html)
            manifest.partial_render_count += 1

        # Refresh QA metrics & artifact version
        matcher = await asyncio.to_thread(
            self.glossary_store.build_matcher,
            source_lang=doc.metadata.source_lang,
            target_lang=job.target_lang,
            domain=job.domain or doc.metadata.domain or "general",
            doc_id=doc.doc_id,
        )
        qa_summary, failed_ids = await asyncio.to_thread(
            _compute_qa_summary,
            doc,
            source_lang=doc.metadata.source_lang,
            target_lang=job.target_lang,
            glossary_matcher=matcher,
        )
        manifest.qa_summary = qa_summary
        manifest.failed_block_ids = failed_ids
        manifest.artifact_version += 1
        await asyncio.to_thread(self.workspace.save_manifest, manifest)
        await asyncio.to_thread(
            self.job_store.update_job,
            job.job_id,
            completed_blocks=qa_summary["translated_blocks"],
            failed_blocks=len(failed_ids),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.event_bus.publish(
            "render_completed",
            job_id=job.job_id,
            doc_id=doc.doc_id,
            data={
                "artifact_version": manifest.artifact_version,
                "pages_rerendered": rerendered_pages,
                "render_time_ms": elapsed_ms,
                "partial": True,
            },
        )
        return PartialWritebackResult(
            track=manifest.track,
            artifact_version=manifest.artifact_version,
            pages_rerendered=rerendered_pages,
            render_time_ms=elapsed_ms,
            translated_pdf_path=manifest.translated_pdf_path,
            bilingual_pdf_path=manifest.bilingual_pdf_path,
            bilingual_reflow_pdf_path=manifest.bilingual_reflow_pdf_path,
            bilingual_html_path=manifest.bilingual_html_path,
            warnings=warnings,
        )

    async def edit_block(
        self,
        job_id: str,
        block_id: str,
        *,
        translated_text: str,
        is_tagged: bool = True,
        user_locked: bool = True,
        note: str = "",
        rerender: bool = True,
    ) -> dict[str, Any]:
        """Manually edit a block, persist `user_locked` override, and partially write back."""
        async with self._get_job_lock(job_id):
            job, manifest, doc = await asyncio.to_thread(self._load_job_context, job_id)
            block = doc.get_block(block_id)
            if block is None:
                raise KeyError(f"Block {block_id!r} not found in job {job_id!r}.")

            new_spans, parse_warnings = _reconstruct_manual_edit_spans(
                block, translated_text, is_tagged=is_tagged
            )
            block.translated_spans = new_spans
            block.user_locked = bool(user_locked)

            await asyncio.to_thread(
                self.override_store.set_override,
                doc_id=doc.doc_id,
                block_id=block_id,
                target_lang=job.target_lang,
                translated_tagged_text=translated_text,
                translated_spans=new_spans,
                user_locked=bool(user_locked),
                note=note,
            )
            assert manifest.ir_json_path is not None
            await asyncio.to_thread(doc.save_json_atomic, manifest.ir_json_path)

            affected_pages = sorted(
                {
                    a.page_index
                    for a in block.anchors
                    if a.kind == AnchorKind.PDF_BBOX and a.page_index is not None
                }
            )
            writeback: PartialWritebackResult | None = None
            if rerender:
                writeback = await self._partial_writeback(
                    job=job,
                    manifest=manifest,
                    doc=doc,
                    affected_pages=affected_pages,
                )

            matcher = await asyncio.to_thread(
                self.glossary_store.build_matcher,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                domain=job.domain or doc.metadata.domain or "general",
                doc_id=doc.doc_id,
            )
            overrides_by_id = {
                ov.block_id: ov
                for ov in await asyncio.to_thread(
                    self.override_store.list_overrides, doc.doc_id, target_lang=job.target_lang
                )
            }
            synctex_index = None
            if manifest.synctex_json_path and Path(manifest.synctex_json_path).is_file():
                with contextlib.suppress(Exception):
                    synctex_index = SyncTexIndex.load_json(manifest.synctex_json_path)

            block_view = self._serialize_block_item(
                block,
                doc=doc,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                matcher=matcher,
                overrides_by_id=overrides_by_id,
                synctex_index=synctex_index,
                failed_set=set(manifest.failed_block_ids),
            )
            self.event_bus.publish(
                "block_updated",
                job_id=job_id,
                doc_id=doc.doc_id,
                data={
                    "block_id": block_id,
                    "user_locked": block.user_locked,
                    "artifact_version": manifest.artifact_version,
                },
            )
            return {
                "block": block_view,
                "warnings": parse_warnings,
                "writeback": writeback.model_dump(mode="json") if writeback else None,
            }

    async def retranslate_block(
        self,
        job_id: str,
        block_id: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        instruction: str = "",
        temperature: float | None = None,
        lock_after: bool = False,
        rerender: bool = True,
    ) -> dict[str, Any]:
        """One-click retranslate a single block with optional alternate model & custom prompt."""
        async with self._get_job_lock(job_id):
            job, manifest, doc = await asyncio.to_thread(self._load_job_context, job_id)
            block = doc.get_block(block_id)
            if block is None:
                raise KeyError(f"Block {block_id!r} not found in job {job_id!r}.")

            cfg = self._build_job_config(job, manifest)
            explicit_override: dict[str, Any] = {}
            switching_provider = False
            if provider and provider.strip():
                norm_prov = provider.strip().lower()
                explicit_override["provider"] = norm_prov
                switching_provider = norm_prov != cfg.provider.strip().lower()
            if model and model.strip():
                explicit_override["model"] = model.strip()
            if temperature is not None:
                explicit_override["temperature"] = float(temperature)
            if explicit_override:
                # When switching providers, NEVER bleed the old provider's base_url, model, or
                # pricing into the new provider's request (let load_effective_config resolve)
                drop_keys = {"api_key"}
                if switching_provider:
                    drop_keys.update(
                        {
                            "base_url",
                            "price_per_million_input",
                            "price_per_million_output",
                            "price_per_million_cached_input",
                            "price_currency",
                            "price_manual_override",
                        }
                    )
                    if "model" not in explicit_override:
                        drop_keys.add("model")
                base_fields = cfg.model_dump(exclude=drop_keys)
                cfg = self.load_effective_config({**base_fields, **explicit_override})

            matcher = await asyncio.to_thread(
                self.glossary_store.build_matcher,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                domain=job.domain or doc.metadata.domain or "general",
                doc_id=doc.doc_id,
            )
            payload = block.to_tagged_text()
            sec_path = _format_section_path(doc, block_id)

            # Neighbor context sliding window
            all_blocks = [
                b for b in doc.iter_all_blocks() if b.translatable and b.spans
            ]
            idx = next((i for i, b in enumerate(all_blocks) if b.block_id == block_id), -1)
            prev_ctx = (
                " | ".join(b.plain_text()[:160] for b in all_blocks[max(0, idx - 2) : idx])
                if idx > 0
                else ""
            )
            next_ctx = (
                " | ".join(b.plain_text()[:160] for b in all_blocks[idx + 1 : idx + 2])
                if idx >= 0
                else ""
            )
            glossary_block = matcher.prompt_block([block.plain_text()])

            sys_prompt = build_translation_system_prompt(
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                domain=job.domain or doc.metadata.domain or "general",
                style=cfg.style,
            )
            user_parts: list[str] = []
            if sec_path:
                user_parts.append(f"[Section: {sec_path}]")
            if prev_ctx:
                user_parts.append(f"[Prev context: {prev_ctx}]")
            if next_ctx:
                user_parts.append(f"[Next context: {next_ctx}]")
            if glossary_block:
                user_parts.append(f"Glossary (must follow consistently):\n{glossary_block}")
            if instruction.strip():
                user_parts.append(f"User refinement instruction:\n{instruction.strip()}")
            user_parts.append(
                "Translate ONLY the following segment into the target language, preserving "
                "all inline XML tags and IDs verbatim:\n\n"
                f"{payload.tagged_text}"
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ]

            llm_client = self.llm_client_factory(cfg, self.db)
            try:
                resp = await llm_client.chat(
                    messages,
                    model=cfg.model,
                    temperature=cfg.temperature,
                    stage="retranslate",
                    job_id=job_id,
                    doc_id=doc.doc_id,
                )
            finally:
                with contextlib.suppress(Exception):
                    await llm_client.aclose()

            translated_tagged = resp.content.strip()
            new_spans, parse_warnings = _reconstruct_manual_edit_spans(
                block, translated_tagged, is_tagged=True
            )
            block.translated_spans = new_spans
            block.user_locked = bool(lock_after)

            await asyncio.to_thread(
                self.override_store.set_override,
                doc_id=doc.doc_id,
                block_id=block_id,
                target_lang=job.target_lang,
                translated_tagged_text=translated_tagged,
                translated_spans=new_spans,
                user_locked=bool(lock_after),
                note=f"retranslated ({resp.model})"
                + (f": {instruction.strip()}" if instruction.strip() else ""),
            )
            assert manifest.ir_json_path is not None
            await asyncio.to_thread(doc.save_json_atomic, manifest.ir_json_path)

            affected_pages = sorted(
                {
                    a.page_index
                    for a in block.anchors
                    if a.kind == AnchorKind.PDF_BBOX and a.page_index is not None
                }
            )
            writeback: PartialWritebackResult | None = None
            if rerender:
                writeback = await self._partial_writeback(
                    job=job,
                    manifest=manifest,
                    doc=doc,
                    affected_pages=affected_pages,
                )

            overrides_by_id = {
                ov.block_id: ov
                for ov in await asyncio.to_thread(
                    self.override_store.list_overrides, doc.doc_id, target_lang=job.target_lang
                )
            }
            synctex_index = None
            if manifest.synctex_json_path and Path(manifest.synctex_json_path).is_file():
                with contextlib.suppress(Exception):
                    synctex_index = SyncTexIndex.load_json(manifest.synctex_json_path)

            block_view = self._serialize_block_item(
                block,
                doc=doc,
                source_lang=doc.metadata.source_lang,
                target_lang=job.target_lang,
                matcher=matcher,
                overrides_by_id=overrides_by_id,
                synctex_index=synctex_index,
                failed_set=set(manifest.failed_block_ids),
            )
            self.event_bus.publish(
                "block_updated",
                job_id=job_id,
                doc_id=doc.doc_id,
                data={
                    "block_id": block_id,
                    "model": resp.model,
                    "retranslated": True,
                    "artifact_version": manifest.artifact_version,
                },
            )
            return {
                "block": block_view,
                "model": resp.model,
                "warnings": parse_warnings,
                "writeback": writeback.model_dump(mode="json") if writeback else None,
            }

    async def unlock_block_override(self, job_id: str, block_id: str) -> dict[str, Any]:
        async with self._get_job_lock(job_id):
            job, manifest, doc = await asyncio.to_thread(self._load_job_context, job_id)
            block = doc.get_block(block_id)
            if block is None:
                raise KeyError(f"Block {block_id!r} not found in job {job_id!r}.")
            block.user_locked = False
            await asyncio.to_thread(
                self.override_store.unlock_override, doc.doc_id, block_id, job.target_lang
            )
            assert manifest.ir_json_path is not None
            await asyncio.to_thread(doc.save_json_atomic, manifest.ir_json_path)
            return {"block_id": block_id, "user_locked": False}

    async def retry_failed_blocks(
        self,
        job_id: str,
        *,
        model: str | None = None,
        instruction: str = "",
        rerender: bool = True,
    ) -> dict[str, Any]:
        """One-click retry all unlocked failed/QA-errored blocks and partially write back once."""
        job, manifest, doc = await asyncio.to_thread(self._load_job_context, job_id)
        cfg = self._build_job_config(job, manifest)
        inspection = await asyncio.to_thread(self.inspect_blocks, job_id, failed_only=True)
        skipped_locked = [b["block_id"] for b in inspection["blocks"] if b.get("user_locked")]
        failed_ids = [b["block_id"] for b in inspection["blocks"] if not b.get("user_locked")]
        if not failed_ids:
            return {
                "job_id": job_id,
                "retried_count": 0,
                "retried_block_ids": [],
                "skipped_locked_block_ids": skipped_locked,
                "errors": {},
                "writeback": None,
            }

        affected_pages: set[int] = set()
        retried: list[str] = []
        errors: dict[str, str] = {}
        for bid in failed_ids:
            try:
                res = await self.retranslate_block(
                    job_id,
                    bid,
                    model=model,
                    instruction=instruction,
                    lock_after=False,
                    rerender=False,
                )
                retried.append(bid)
                for p in res["block"].get("page_indices", ()):
                    affected_pages.add(int(p))
            except Exception as exc:
                errors[bid] = redact_secrets(
                    f"{type(exc).__name__}: {exc}", [cfg.api_key, cfg.vlm_api_key]
                )

        writeback: PartialWritebackResult | None = None
        if rerender and retried:
            async with self._get_job_lock(job_id):
                job, manifest, doc = await asyncio.to_thread(self._load_job_context, job_id)
                writeback = await self._partial_writeback(
                    job=job,
                    manifest=manifest,
                    doc=doc,
                    affected_pages=sorted(affected_pages),
                )

        return {
            "job_id": job_id,
            "retried_count": len(retried),
            "retried_block_ids": retried,
            "skipped_locked_block_ids": skipped_locked,
            "errors": errors,
            "writeback": writeback.model_dump(mode="json") if writeback else None,
        }

    # ------------------------------------------------------------------
    # Artifact Resolution & Export
    # ------------------------------------------------------------------

    def _safe_artifact_stem(self, job_id: str, manifest: JobArtifactManifest) -> str:
        if manifest.arxiv_ref:
            try:
                raw_stem = parse_arxiv_id(manifest.arxiv_ref).replace("/", "_")
            except ValueError:
                raw_stem = manifest.arxiv_ref.replace("/", "_")
        else:
            raw_stem = Path(manifest.source_name or manifest.source_path).stem or job_id
        return self.path_whitelist.sanitize_filename(raw_stem, default_name=job_id)

    async def _build_artifact_locked(
        self,
        job: JobRecord,
        manifest: JobArtifactManifest,
        artifact_kind: str,
        *,
        bilingual_layout: JobBilingualLayout | None = None,
    ) -> Path:
        """Build `bilingual_pdf` / `bilingual_reflow_pdf` / `bilingual_html` under job lock."""
        job_id = job.job_id
        out_dir = self.workspace.output_dir_for_job(job_id)
        src_stem = (
            self._latex_artifact_stem(job_id, manifest)
            if manifest.track == TrackType.LATEX
            else self._safe_artifact_stem(job_id, manifest)
        )

        if artifact_kind == "bilingual_pdf":
            if manifest.track == TrackType.PDF:
                if bilingual_layout == "latex_inline":
                    raise ValueError(
                        "Layout 'latex_inline' is only supported for Track A LaTeX jobs."
                    )
                orig_raw = manifest.original_pdf_path or manifest.source_path
                tr_raw = manifest.translated_pdf_path
                if not orig_raw or not tr_raw:
                    raise FileNotFoundError(
                        "Original or translated PDF is missing for bilingual composition."
                    )
                src_pdf = self.path_whitelist.require_readable(orig_raw)
                tr_pdf = self.path_whitelist.require_artifact(tr_raw)
                bi_layout: BilingualLayout = (
                    bilingual_layout  # type: ignore[assignment]
                    if bilingual_layout in PDF_BILINGUAL_LAYOUTS
                    else (
                        manifest.bilingual_layout  # type: ignore[assignment]
                        if manifest.bilingual_layout in PDF_BILINGUAL_LAYOUTS
                        else "side_by_side"
                    )
                )
                bi_pdf_path = (
                    out_dir / f"{src_pdf.stem}_bilingual_{bi_layout}_{job.target_lang}.pdf"
                )
                bi_rep = await asyncio.to_thread(
                    build_bilingual_pdf,
                    src_pdf,
                    tr_pdf,
                    bi_pdf_path,
                    layout=bi_layout,
                )
                manifest.bilingual_layout = bi_layout
                manifest.bilingual_pdf_path = bi_rep.output_path
                manifest.bilingual_output_path = bi_rep.output_path
                return self.path_whitelist.require_artifact(bi_rep.output_path)

            if manifest.track == TrackType.LATEX:
                requested_layout: JobBilingualLayout = (
                    bilingual_layout
                    if bilingual_layout in LATEX_BILINGUAL_LAYOUTS
                    else (
                        manifest.bilingual_layout  # type: ignore[assignment]
                        if manifest.bilingual_layout in LATEX_BILINGUAL_LAYOUTS
                        else "side_by_side"
                    )
                )
                stem = self._latex_artifact_stem(job_id, manifest)
                bi_pdf, bi_warns = await self._compose_latex_bilingual_pdf(
                    job=job,
                    manifest=manifest,
                    out_dir=out_dir,
                    stem=stem,
                    requested_layout=requested_layout,
                    tr_pdf_path=manifest.translated_pdf_path,
                )
                for w in bi_warns:
                    if w not in manifest.warnings:
                        manifest.warnings.append(w)
                if not bi_pdf:
                    raise RuntimeError(
                        "; ".join(bi_warns) or "Bilingual LaTeX PDF generation failed."
                    )
                return self.path_whitelist.require_artifact(bi_pdf)

            raise ValueError(
                f"Track {manifest.track.value!r} does not support PDF-to-PDF bilingual "
                "composition; use 'bilingual_reflow_pdf' instead."
            )

        if artifact_kind == "bilingual_reflow_pdf":
            _, _, doc = await asyncio.to_thread(self._load_job_context, job_id)
            reflow_pdf = out_dir / f"{src_stem}_bilingual_reflow_{job.target_lang}.pdf"
            reflow_rep = await asyncio.to_thread(
                render_bilingual_reflow_pdf,
                doc,
                reflow_pdf,
                options=ReflowPdfOptions(
                    source_lang=doc.metadata.source_lang,
                    target_lang=job.target_lang,
                ),
                font_engine=self.font_engine,
            )
            manifest.bilingual_reflow_pdf_path = reflow_rep.output_path
            manifest.bilingual_reflow_dirty = False
            return self.path_whitelist.require_artifact(reflow_rep.output_path)

        if artifact_kind == "bilingual_html":
            _, _, doc = await asyncio.to_thread(self._load_job_context, job_id)
            bi_html = out_dir / f"{src_stem}_bilingual_{job.target_lang}.html"
            html_out = await asyncio.to_thread(render_bilingual_html, doc, bi_html)
            manifest.bilingual_html_path = str(html_out)
            return self.path_whitelist.require_artifact(html_out)

        raise ValueError(f"Unsupported on-demand artifact kind: {artifact_kind!r}")

    async def build_artifact_on_demand(
        self,
        job_id: str,
        artifact_kind: str,
        *,
        bilingual_layout: JobBilingualLayout | None = None,
    ) -> tuple[JobRecord, JobArtifactManifest, Path]:
        """Build or regenerate a bilingual PDF / reflow PDF / HTML artifact on demand."""
        if artifact_kind not in {"bilingual_pdf", "bilingual_reflow_pdf", "bilingual_html"}:
            raise ValueError(f"Unsupported on-demand artifact kind: {artifact_kind!r}")

        async with self._get_job_lock(job_id):
            job = await asyncio.to_thread(self.job_store.get_job, job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id!r}")
            manifest = await asyncio.to_thread(self.workspace.load_manifest, job_id)
            if manifest is None:
                raise KeyError(f"Job manifest not found: {job_id!r}")
            if job.status != JobStatus.COMPLETED:
                raise ValueError(
                    f"Job {job_id!r} must be completed before building {artifact_kind!r} "
                    f"(current status: {job.status.value!r})."
                )

            built_path = await self._build_artifact_locked(
                job,
                manifest,
                artifact_kind,
                bilingual_layout=bilingual_layout,
            )
            manifest.artifact_version += 1
            await asyncio.to_thread(self.workspace.save_manifest, manifest)
            self.event_bus.publish(
                "render_completed",
                job_id=job_id,
                doc_id=manifest.doc_id,
                data={
                    "artifact_version": manifest.artifact_version,
                    "artifact_kind": artifact_kind,
                    "partial": True,
                },
            )
            return job, manifest, built_path

    async def ensure_artifact_fresh(self, job_id: str, artifact_kind: str) -> Path:
        """Ensure lazy/missing buildable bilingual artifacts are fresh before serving/exporting."""
        if artifact_kind in {"bilingual_reflow_pdf", "bilingual_pdf", "bilingual_html"}:
            manifest_peek = await asyncio.to_thread(self.workspace.load_manifest, job_id)
            job_peek = await asyncio.to_thread(self.job_store.get_job, job_id)

            def _needs_rebuild(
                j: JobRecord | None, m: JobArtifactManifest | None
            ) -> bool:
                if m is None:
                    return False
                has_ir = bool(m.ir_json_path and Path(m.ir_json_path).is_file())
                completed = j is not None and j.status == JobStatus.COMPLETED
                if artifact_kind == "bilingual_reflow_pdf":
                    missing = not (
                        m.bilingual_reflow_pdf_path
                        and Path(m.bilingual_reflow_pdf_path).is_file()
                    )
                    return bool(m.bilingual_reflow_dirty and has_ir) or (
                        completed and has_ir and missing
                    )
                if artifact_kind == "bilingual_html":
                    missing = not (
                        m.bilingual_html_path and Path(m.bilingual_html_path).is_file()
                    )
                    return completed and has_ir and missing
                # bilingual_pdf: self-heal missing file on completed Track B PDF or Track A LaTeX
                missing = not (m.bilingual_pdf_path and Path(m.bilingual_pdf_path).is_file())
                if not (completed and missing):
                    return False
                if m.track == TrackType.PDF:
                    orig_raw = m.original_pdf_path or m.source_path
                    return bool(
                        orig_raw
                        and Path(orig_raw).is_file()
                        and m.translated_pdf_path
                        and Path(m.translated_pdf_path).is_file()
                    )
                if m.track == TrackType.LATEX:
                    return has_ir or bool(
                        m.original_pdf_path
                        and Path(m.original_pdf_path).is_file()
                        and m.translated_pdf_path
                        and Path(m.translated_pdf_path).is_file()
                    )
                return False

            if _needs_rebuild(job_peek, manifest_peek):
                async with self._get_job_lock(job_id):
                    job = await asyncio.to_thread(self.job_store.get_job, job_id)
                    manifest = await asyncio.to_thread(self.workspace.load_manifest, job_id)
                    if job is not None and manifest is not None and _needs_rebuild(job, manifest):
                        await self._build_artifact_locked(job, manifest, artifact_kind)
                        await asyncio.to_thread(self.workspace.save_manifest, manifest)
        return await asyncio.to_thread(self.resolve_artifact_path, job_id, artifact_kind)

    async def export_artifact_fresh(
        self,
        job_id: str,
        artifact_kind: str,
        *,
        custom_filename: str | None = None,
    ) -> Path:
        """Ensure artifact is up to date (including lazy large-doc reflow PDF) and export."""
        await self.ensure_artifact_fresh(job_id, artifact_kind)
        return await asyncio.to_thread(
            self.export_artifact,
            job_id,
            artifact_kind,
            custom_filename=custom_filename,
        )

    def resolve_artifact_path(self, job_id: str, artifact_kind: str) -> Path:
        """Resolve a named job artifact and verify it against `PathWhitelist`."""
        manifest = self.workspace.load_manifest(job_id)
        if manifest is None:
            raise KeyError(f"Job manifest not found: {job_id!r}")

        kind_map: dict[str, str | None] = {
            "original_pdf": manifest.original_pdf_path,
            "translated_pdf": manifest.translated_pdf_path,
            "bilingual_pdf": manifest.bilingual_pdf_path,
            "bilingual_reflow_pdf": manifest.bilingual_reflow_pdf_path,
            "bilingual_html": manifest.bilingual_html_path,
            "translated_output": manifest.translated_output_path,
            "bilingual_output": manifest.bilingual_output_path,
            "ir_json": manifest.ir_json_path,
            "synctex_json": manifest.synctex_json_path,
            "bilingual_synctex_json": manifest.bilingual_synctex_json_path,
        }
        if artifact_kind not in kind_map:
            raise ValueError(f"Unknown artifact kind: {artifact_kind!r}")
        raw_path = kind_map[artifact_kind]
        if not raw_path:
            raise FileNotFoundError(f"Artifact {artifact_kind!r} not available for job {job_id!r}.")
        if artifact_kind == "original_pdf":
            return self.path_whitelist.require_readable(raw_path)
        return self.path_whitelist.require_artifact(raw_path)

    def export_artifact(
        self,
        job_id: str,
        artifact_kind: str,
        *,
        custom_filename: str | None = None,
    ) -> Path:
        """Atomically export a whitelisted job artifact to `data/exports/`."""
        src = self.resolve_artifact_path(job_id, artifact_kind)
        filename = self.path_whitelist.validate_export_filename(
            custom_filename if custom_filename else src.name,
            default_extension=src.suffix or ".pdf",
        )
        exported = self.workspace.export_file_atomic(src, filename)
        return self.path_whitelist.require_artifact(exported)
