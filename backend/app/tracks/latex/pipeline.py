"""End-to-end Track A (arXiv / LaTeX) translation & compilation pipeline.

Wires together:
1. Input loading (arXiv ID/URL or local archive/folder/``.tex``)
2. AST-level protection, extraction & Canonical ``DocumentIR`` mapping
3. M1 4-stage ``TranslationBrain`` (profile, glossary, inline-tag batch translation, QA/Critic)
4. Sandboxed TeX Live 2026 compilation with per-block self-healing for both pure translated PDF
   and bilingual source-compiled PDF, plus bidirectional SyncTeX index & atomic persistence.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from app.brain.pipeline import TranslationBrain, TranslationRunResult
from app.db.models import JobStatus
from app.ir.models import BlockNode, DocumentIR

from .compiler import BlockRepairCallback, LatexCompileResult, compile_latex_with_self_healing
from .loader import (
    LatexProject,
    is_arxiv_reference,
    load_arxiv_project,
    load_latex_project,
)
from .parser import ParsedLatexDocument, parse_latex_project


class LatexPipelineOptions(BaseModel):
    """Execution options for end-to-end Track A LaTeX translation and compilation."""

    source_lang: str = "en"
    target_lang: str = "zh"
    main_tex: str | None = None
    build_translated: bool = True
    build_bilingual: bool = True
    save_ir_json: bool = True
    save_synctex_json: bool = True
    save_synctex_gz: bool = True
    engine: str | None = None
    enable_engine_fallback: bool = True
    max_heal_rounds: int = Field(default=3, ge=0, le=10)
    enable_llm_latex_repair: bool = False
    timeout_seconds: float = Field(default=180.0, gt=0.0)
    allow_shell_escape: bool = False
    prefer_ctex: bool = False
    glossary_approved: bool = False
    use_llm_profiling: bool = False
    texlive_bin: str | None = None


class LatexTranslationResult(BaseModel):
    """Complete output artifacts and diagnostics from a Track A pipeline run."""

    doc_id: str
    status: JobStatus
    project: LatexProject
    doc: DocumentIR
    translation_result: TranslationRunResult | None = None
    translated_compile: LatexCompileResult | None = None
    bilingual_compile: LatexCompileResult | None = None
    ir_json_path: str | None = None
    translated_synctex_json_path: str | None = None
    bilingual_synctex_json_path: str | None = None


def _make_llm_repair_callback(
    brain: TranslationBrain,
    *,
    target_lang: str,
    job_id: str,
    doc_id: str,
) -> BlockRepairCallback:
    async def _repair(block: BlockNode, bad_latex: str, error_msg: str) -> str | None:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a LaTeX syntax repair assistant. Fix ONLY the LaTeX syntax error "
                    "in the translated fragment while preserving meaning, math, citations, and "
                    "balanced braces. Return ONLY the repaired LaTeX fragment without fences."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Target language: {target_lang}\n"
                    f"Compiler error: {error_msg}\n"
                    f"Broken translated LaTeX fragment:\n{bad_latex}\n\n"
                    "Return only the fixed LaTeX fragment:"
                ),
            },
        ]
        resp = await brain.llm_client.chat(
            messages,
            model=brain.config.model,
            temperature=0.0,
            thinking=False,
            stage="latex_repair",
            job_id=job_id,
            doc_id=doc_id,
        )
        fixed = resp.content.strip()
        if fixed.startswith("```"):
            lines = fixed.splitlines()
            if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                fixed = "\n".join(lines[1:-1]).strip()
        return fixed or None

    return _repair


class TrackALatexPipeline:
    """High-level Track A orchestrator integrating LaTeX AST, TranslationBrain, and TeX Live."""

    def __init__(self, brain: TranslationBrain) -> None:
        self.brain = brain

    async def run(
        self,
        source: str | Path,
        output_dir: str | Path,
        *,
        options: LatexPipelineOptions | None = None,
        job_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        progress_cb: Callable[[int, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        output_stem: str | None = None,
    ) -> LatexTranslationResult:
        """Load, parse, translate, compile (pure + bilingual), and atomically persist Track A."""
        opts = options or LatexPipelineOptions(
            source_lang=self.brain.config.source_lang
            if self.brain.config.source_lang != "auto"
            else "en",
            target_lang=self.brain.config.target_lang,
        )

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        # 1. Load project (arXiv ID/URL or local archive/folder/.tex)
        src_str = str(source)
        if not Path(src_str).exists() and is_arxiv_reference(src_str):
            project = await load_arxiv_project(
                src_str,
                out_root / "_arxiv_work",
                client=http_client,
                main_tex=opts.main_tex,
            )
        else:
            src_path = Path(src_str)
            unpack_dir = out_root / "_src_unpacked"
            if not src_path.is_dir() and unpack_dir.exists():
                shutil.rmtree(unpack_dir)
            project = load_latex_project(
                src_str,
                work_dir=unpack_dir,
                main_tex=opts.main_tex,
            )

        # 2. Parse into Canonical DocumentIR + exact source bindings
        parsed = parse_latex_project(
            project,
            source_lang=opts.source_lang,
            target_lang=opts.target_lang,
        )

        # 3. Run M1 4-stage TranslationBrain
        tr_result = await self.brain.translate_document(
            parsed.doc,
            job_id=job_id,
            glossary_approved=opts.glossary_approved,
            use_llm_profiling=opts.use_llm_profiling,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        if tr_result.status == JobStatus.AWAITING_GLOSSARY_REVIEW:
            ir_path: str | None = None
            if opts.save_ir_json:
                stem = output_stem or Path(project.main_tex).stem
                ir_path = str(parsed.doc.save_json_atomic(out_root / f"{stem}_ir.json"))
            return LatexTranslationResult(
                doc_id=parsed.doc.doc_id,
                status=tr_result.status,
                project=project,
                doc=parsed.doc,
                translation_result=tr_result,
                ir_json_path=ir_path,
            )

        return await self.compile_parsed(
            parsed,
            out_root,
            options=opts,
            translation_result=tr_result,
            output_stem=output_stem,
        )

    async def compile_parsed(
        self,
        parsed: ParsedLatexDocument,
        output_dir: str | Path,
        *,
        options: LatexPipelineOptions | None = None,
        translation_result: TranslationRunResult | None = None,
        output_stem: str | None = None,
    ) -> LatexTranslationResult:
        """Compile an already-translated ``ParsedLatexDocument`` into pure + bilingual PDFs."""
        opts = options or LatexPipelineOptions(
            source_lang=parsed.doc.metadata.source_lang,
            target_lang=parsed.doc.metadata.target_lang,
        )
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        stem = output_stem or (
            parsed.project.arxiv_id.replace("/", "_")
            if parsed.project.arxiv_id
            else Path(parsed.project.main_tex).stem
        )

        repair_cb: BlockRepairCallback | None = None
        if opts.enable_llm_latex_repair:
            repair_cb = _make_llm_repair_callback(
                self.brain,
                target_lang=opts.target_lang,
                job_id=translation_result.job_id if translation_result else "",
                doc_id=parsed.doc.doc_id,
            )

        translated_compile: LatexCompileResult | None = None
        bilingual_compile: LatexCompileResult | None = None
        tr_st_json: str | None = None
        bi_st_json: str | None = None

        if opts.build_translated:
            pdf_out = out_root / f"{stem}_{opts.target_lang}.pdf"
            st_out = (
                out_root / f"{stem}_{opts.target_lang}.synctex.gz"
                if opts.save_synctex_gz
                else None
            )
            translated_compile = await compile_latex_with_self_healing(
                parsed,
                pdf_out,
                mode="translated",
                output_synctex=st_out,
                target_lang=opts.target_lang,
                source_lang=opts.source_lang,
                engine=opts.engine,
                enable_engine_fallback=opts.enable_engine_fallback,
                max_heal_rounds=opts.max_heal_rounds,
                repair_fn=repair_cb,
                timeout_seconds=opts.timeout_seconds,
                allow_shell_escape=opts.allow_shell_escape,
                prefer_ctex=opts.prefer_ctex,
                texlive_bin=opts.texlive_bin,
            )
            if opts.save_synctex_json and translated_compile.synctex_index is not None:
                tr_st_json = str(
                    translated_compile.synctex_index.save_json_atomic(
                        out_root / f"{stem}_{opts.target_lang}.synctex.json"
                    )
                )

        if opts.build_bilingual:
            bi_pdf_out = out_root / f"{stem}_bilingual_{opts.target_lang}.pdf"
            bi_st_out = (
                out_root / f"{stem}_bilingual_{opts.target_lang}.synctex.gz"
                if opts.save_synctex_gz
                else None
            )
            bilingual_compile = await compile_latex_with_self_healing(
                parsed,
                bi_pdf_out,
                mode="bilingual",
                output_synctex=bi_st_out,
                target_lang=opts.target_lang,
                source_lang=opts.source_lang,
                engine=opts.engine,
                enable_engine_fallback=opts.enable_engine_fallback,
                max_heal_rounds=opts.max_heal_rounds,
                repair_fn=repair_cb,
                timeout_seconds=opts.timeout_seconds,
                allow_shell_escape=opts.allow_shell_escape,
                prefer_ctex=opts.prefer_ctex,
                texlive_bin=opts.texlive_bin,
            )
            if opts.save_synctex_json and bilingual_compile.synctex_index is not None:
                bi_st_json = str(
                    bilingual_compile.synctex_index.save_json_atomic(
                        out_root / f"{stem}_bilingual_{opts.target_lang}.synctex.json"
                    )
                )

        ir_path: str | None = None
        if opts.save_ir_json:
            ir_path = str(parsed.doc.save_json_atomic(out_root / f"{stem}_ir.json"))

        any_build_requested = opts.build_translated or opts.build_bilingual
        tr_ok = (not opts.build_translated) or bool(
            translated_compile and translated_compile.success
        )
        bi_ok = (not opts.build_bilingual) or bool(
            bilingual_compile and bilingual_compile.success
        )
        if any_build_requested and not (tr_ok and bi_ok):
            final_status = JobStatus.FAILED
        elif translation_result is not None:
            final_status = translation_result.status
        else:
            final_status = JobStatus.COMPLETED

        return LatexTranslationResult(
            doc_id=parsed.doc.doc_id,
            status=final_status,
            project=parsed.project,
            doc=parsed.doc,
            translation_result=translation_result,
            translated_compile=translated_compile,
            bilingual_compile=bilingual_compile,
            ir_json_path=ir_path,
            translated_synctex_json_path=tr_st_json,
            bilingual_synctex_json_path=bi_st_json,
        )
