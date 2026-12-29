"""End-to-end Track B (Deep PDF Understanding & Rich Typesetting) pipeline.

Wires together:
1. Multi-signal PDF extraction (`DocLayout-YOLO` + booktabs/ruled `TableGrid` +
   native rich-text `InlineSpan` + native rotation + tuned RapidOCR) -> `DocumentIR`
2. Optional VLM hard-region enhancement (`enable_vlm=True`) for complex tables,
   scanned/unparsed display equations, and figure embedded text annotations
3. M1 4-stage `TranslationBrain` (profile, glossary, inline-tag batch translation, QA/Critic)
4. HarfBuzz rich inline PDF renderer + clean read-only formula XObject viewport
5. Optional 2-pass bilingual comparison PDF (`side_by_side` / `interleaved` / `top_bottom`),
   auto-paginated reflowable bilingual reading PDF, and enhanced reflowable bilingual HTML,
   all persisted atomically.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from app.brain.client import AsyncLLMClient
from app.brain.pipeline import TranslationBrain, TranslationRunResult
from app.db.models import JobStatus
from app.ir.models import DocumentIR

from .extractor import PdfExtractionOptions, extract_pdf_to_ir
from .fonts import FontFallbackEngine, get_default_font_engine
from .layout import DocLayoutYOLODetector, ScannedPageOCR
from .reflow import ReflowPdfOptions, ReflowPdfReport, render_bilingual_reflow_pdf
from .renderer import (
    BilingualLayout,
    PdfRenderOptions,
    PdfRenderReport,
    build_bilingual_pdf,
    render_bilingual_html,
    render_translated_pdf,
)
from .vlm import (
    VlmEnhancementOptions,
    VlmEnhancementReport,
    create_vlm_client_from_config,
    enhance_pdf_ir_with_vlm,
)


class PdfPipelineOptions(BaseModel):
    """Execution options for end-to-end Track B PDF translation and typesetting."""

    source_lang: str = "auto"
    target_lang: str = "zh"
    enable_yolo: bool = True
    yolo_model_path: str | None = None
    enable_ocr: bool = True
    force_ocr: bool = False
    enable_tables: bool = True
    merge_cross_column: bool = True
    max_pages: int | None = None

    enable_vlm: bool = False
    vlm_options: VlmEnhancementOptions | None = None

    build_translated: bool = True
    build_bilingual: bool = True
    bilingual_layout: BilingualLayout = "side_by_side"
    build_bilingual_reflow_pdf: bool = True
    build_bilingual_html: bool = True
    save_ir_json: bool = True

    render_options: PdfRenderOptions | None = None
    reflow_options: ReflowPdfOptions | None = None
    glossary_approved: bool = False
    use_llm_profiling: bool = False


class PdfTranslationResult(BaseModel):
    """Complete artifacts and diagnostics from a Track B PDF pipeline run."""

    doc_id: str
    status: JobStatus
    doc: DocumentIR
    translation_result: TranslationRunResult | None = None
    vlm_report: VlmEnhancementReport | None = None
    translated_render: PdfRenderReport | None = None
    bilingual_render: PdfRenderReport | None = None
    bilingual_reflow_render: ReflowPdfReport | None = None
    bilingual_html_path: str | None = None
    ir_json_path: str | None = None
    warnings: list[str] = Field(default_factory=list)


class TrackBPdfPipeline:
    """High-level Track B orchestrator integrating PDF IR, VLM, TranslationBrain, and HarfBuzz."""

    def __init__(
        self,
        brain: TranslationBrain,
        *,
        font_engine: FontFallbackEngine | None = None,
        yolo_detector: DocLayoutYOLODetector | None = None,
        ocr_engine: ScannedPageOCR | None = None,
        vlm_client: AsyncLLMClient | None = None,
    ) -> None:
        self.brain = brain
        self.font_engine = font_engine or get_default_font_engine()
        self.yolo_detector = yolo_detector
        self.ocr_engine = ocr_engine
        self.vlm_client = vlm_client

    async def run(
        self,
        source_pdf: str | Path,
        output_dir: str | Path,
        *,
        options: PdfPipelineOptions | None = None,
        job_id: str | None = None,
        progress_cb: Callable[[int, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        output_stem: str | None = None,
    ) -> PdfTranslationResult:
        """Extract PDF to IR, translate with TranslationBrain, and render all outputs."""
        opts = options or PdfPipelineOptions(
            source_lang=self.brain.config.source_lang,
            target_lang=self.brain.config.target_lang,
        )
        src_path = Path(source_pdf).resolve()
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stem = output_stem or src_path.stem

        # 1. Extract Canonical DocumentIR
        ext_opts = PdfExtractionOptions(
            source_lang=opts.source_lang,
            target_lang=opts.target_lang,
            enable_yolo=opts.enable_yolo,
            yolo_model_path=opts.yolo_model_path,
            enable_ocr=opts.enable_ocr,
            force_ocr=opts.force_ocr,
            enable_tables=opts.enable_tables,
            merge_cross_column=opts.merge_cross_column,
            max_pages=opts.max_pages,
        )
        doc_ir = extract_pdf_to_ir(
            src_path,
            options=ext_opts,
            yolo_detector=self.yolo_detector,
            ocr_engine=self.ocr_engine,
        )

        # 2. Run M1 4-stage TranslationBrain
        tr_result = await self.brain.translate_document(
            doc_ir,
            job_id=job_id,
            glossary_approved=opts.glossary_approved,
            use_llm_profiling=opts.use_llm_profiling,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            ir_path = (
                str(doc_ir.save_json_atomic(out_root / f"{stem}_ir.json"))
                if opts.save_ir_json
                else None
            )
            return PdfTranslationResult(
                doc_id=doc_ir.doc_id,
                status=tr_result.status,
                doc=doc_ir,
                translation_result=tr_result,
                ir_json_path=ir_path,
            )

        # 3. Optional VLM hard-region enhancement (tables / equations / figures)
        vlm_enabled = bool(opts.enable_vlm or self.brain.config.enable_vlm)
        vlm_report: VlmEnhancementReport | None = None
        if vlm_enabled:
            cfg = self.brain.config
            vlm_opts = opts.vlm_options or VlmEnhancementOptions(
                enabled=True,
                source_lang=opts.source_lang,
                target_lang=opts.target_lang,
                model=cfg.vlm_model or None,
                dpi=cfg.vlm_dpi,
                max_regions=cfg.vlm_max_regions_per_doc,
                timeout_seconds=cfg.vlm_timeout_seconds,
            )
            vlm_opts = vlm_opts.model_copy(update={"enabled": True})
            active_vlm = self.vlm_client
            owns_vlm = False
            if active_vlm is None:
                vlm_conn = cfg.resolve_vlm_connection()
                if vlm_conn["can_reuse_main_client"]:
                    active_vlm = self.brain.llm_client
                else:
                    try:
                        active_vlm = create_vlm_client_from_config(cfg, self.brain.db)
                        owns_vlm = True
                    except Exception as exc:
                        from app.api.security import redact_secrets

                        safe_exc = redact_secrets(
                            f"{type(exc).__name__}: {exc}",
                            [cfg.api_key, cfg.vlm_api_key],
                        )
                        vlm_report = VlmEnhancementReport(
                            enabled=True,
                            fallbacks=1,
                            warnings=[f"VLM client init skipped: {safe_exc}"],
                        )
            if active_vlm is not None:
                try:
                    vlm_report = await enhance_pdf_ir_with_vlm(
                        doc_ir,
                        src_path,
                        active_vlm,
                        options=vlm_opts,
                        job_id=job_id or "",
                        cancel_event=cancel_event,
                        secrets_to_redact=[cfg.api_key, cfg.vlm_api_key],
                    )
                finally:
                    if owns_vlm:
                        with contextlib.suppress(Exception):
                            await active_vlm.aclose()

        return self.render_translated(
            doc_ir,
            src_path,
            out_root,
            options=opts,
            translation_result=tr_result,
            vlm_report=vlm_report,
            output_stem=stem,
        )

    def render_translated(
        self,
        doc_ir: DocumentIR,
        source_pdf: str | Path,
        output_dir: str | Path,
        *,
        options: PdfPipelineOptions | None = None,
        translation_result: TranslationRunResult | None = None,
        vlm_report: VlmEnhancementReport | None = None,
        output_stem: str | None = None,
    ) -> PdfTranslationResult:
        """Render an already-translated `DocumentIR` into PDF(s), reflowable exports & IR JSON."""
        opts = options or PdfPipelineOptions(
            source_lang=doc_ir.metadata.source_lang,
            target_lang=doc_ir.metadata.target_lang,
        )
        src_path = Path(source_pdf).resolve()
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stem = output_stem or src_path.stem

        warnings: list[str] = list(vlm_report.warnings) if vlm_report is not None else []
        translated_report: PdfRenderReport | None = None
        bilingual_report: PdfRenderReport | None = None
        bilingual_reflow_report: ReflowPdfReport | None = None
        bilingual_html_path: str | None = None

        render_opts = opts.render_options or PdfRenderOptions(target_lang=opts.target_lang)
        if opts.build_translated or opts.build_bilingual:
            tr_pdf_path = out_root / f"{stem}_{opts.target_lang}.pdf"
            translated_report = render_translated_pdf(
                doc_ir,
                src_path,
                tr_pdf_path,
                options=render_opts,
                font_engine=self.font_engine,
            )
            warnings.extend(translated_report.warnings)

        if opts.build_bilingual and translated_report is not None:
            bi_pdf_path = (
                out_root / f"{stem}_bilingual_{opts.bilingual_layout}_{opts.target_lang}.pdf"
            )
            bilingual_report = build_bilingual_pdf(
                src_path,
                translated_report.output_path,
                bi_pdf_path,
                layout=opts.bilingual_layout,
            )
            warnings.extend(bilingual_report.warnings)

        if opts.build_bilingual_reflow_pdf:
            reflow_path = out_root / f"{stem}_bilingual_reflow_{opts.target_lang}.pdf"
            reflow_opts = opts.reflow_options or ReflowPdfOptions(
                source_lang=doc_ir.metadata.source_lang,
                target_lang=opts.target_lang,
            )
            bilingual_reflow_report = render_bilingual_reflow_pdf(
                doc_ir,
                reflow_path,
                options=reflow_opts,
                font_engine=self.font_engine,
            )
            warnings.extend(bilingual_reflow_report.warnings)

        if opts.build_bilingual_html:
            html_out = render_bilingual_html(
                doc_ir,
                out_root / f"{stem}_bilingual_{opts.target_lang}.html",
            )
            bilingual_html_path = str(html_out)

        ir_path: str | None = None
        if opts.save_ir_json:
            ir_path = str(doc_ir.save_json_atomic(out_root / f"{stem}_ir.json"))

        final_status = (
            translation_result.status if translation_result is not None else JobStatus.COMPLETED
        )
        return PdfTranslationResult(
            doc_id=doc_ir.doc_id,
            status=final_status,
            doc=doc_ir,
            translation_result=translation_result,
            vlm_report=vlm_report,
            translated_render=translated_report,
            bilingual_render=bilingual_report,
            bilingual_reflow_render=bilingual_reflow_report,
            bilingual_html_path=bilingual_html_path,
            ir_json_path=ir_path,
            warnings=warnings,
        )
