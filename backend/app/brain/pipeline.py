"""4-stage Academic Translation Brain orchestrator integrated with DocumentIR & SQLite."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

from pydantic import BaseModel, Field

from app.config import AppConfig
from app.db.database import WorkbenchDB
from app.db.glossary import GlossaryStore
from app.db.jobs import JobQueueStore
from app.db.ledger import TokenLedgerStore
from app.db.models import JobStage, JobStatus, TokenUsageSummary
from app.db.overrides import UserOverrideStore
from app.db.tm import TranslationMemoryStore
from app.ir.models import DocumentIR

from .client import AsyncLLMClient
from .critic import DocumentQAReport, run_qa_and_critic
from .glossary_extractor import GlossaryExtractionResult, extract_document_glossary
from .profiler import DocumentProfile, profile_document
from .translator import Stage3Stats, translate_document_blocks


class TranslationRunResult(BaseModel):
    """Structured outcome of a 4-stage TranslationBrain run (including pause-for-review)."""

    job_id: str
    doc_id: str
    status: JobStatus
    current_stage: JobStage
    profile: DocumentProfile | None = None
    glossary_result: GlossaryExtractionResult | None = None
    stage3_stats: Stage3Stats | None = None
    qa_report: DocumentQAReport | None = None
    usage_summary: TokenUsageSummary = Field(default_factory=TokenUsageSummary)


class TranslationBrain:
    """Orchestrates the 4-stage translation workflow over a Canonical DocumentIR.

    Stages:
        1. Document profiling (discipline, genre, source lang detection, section outline)
        2. Full-document glossary & symbol extraction (with optional review-before-translate pause)
        3. Section path + neighbor sliding-window + inline-tag batch translation
           (honors user_locked overrides & self-healing SQLite TM)
        4. Layered rule-based QA audit + optional LLM Critic second-pass refinement
    """

    def __init__(
        self,
        *,
        db: WorkbenchDB,
        config: AppConfig,
        llm_client: AsyncLLMClient,
    ) -> None:
        self.db = db
        self.config = config
        self.llm_client = llm_client
        self.tm_store = TranslationMemoryStore(db)
        self.glossary_store = GlossaryStore(db)
        self.override_store = UserOverrideStore(db)
        self.job_store = JobQueueStore(db)
        self.ledger_store = TokenLedgerStore(db)

    async def translate_document(
        self,
        doc: DocumentIR,
        *,
        job_id: str | None = None,
        glossary_approved: bool = False,
        use_llm_profiling: bool = False,
        progress_cb: Callable[[int, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        mark_completed: bool = True,
    ) -> TranslationRunResult:
        """Run or resume the 4-stage pipeline on `doc` (updating translated spans in-place)."""
        # Create or load durable job record
        if job_id is not None:
            existing = self.job_store.get_job(job_id)
            if existing is None:
                job = self.job_store.create_job(
                    job_id=job_id,
                    doc_id=doc.doc_id,
                    source_path=doc.metadata.source_path or "",
                    source_lang=self.config.source_lang
                    if self.config.source_lang != "auto"
                    else doc.metadata.source_lang,
                    target_lang=self.config.target_lang,
                    domain=self.config.domain,
                    config_snapshot=self.config.redacted_dict(),
                )
            else:
                job = existing
        else:
            job = self.job_store.create_job(
                doc_id=doc.doc_id,
                source_path=doc.metadata.source_path or "",
                source_lang=self.config.source_lang
                if self.config.source_lang != "auto"
                else doc.metadata.source_lang,
                target_lang=self.config.target_lang,
                domain=self.config.domain,
                config_snapshot=self.config.redacted_dict(),
            )

        jid = job.job_id

        try:
            # ------------------------------------------------------------------
            # Stage 1: Document Profiling (resume from checkpoint if present)
            # ------------------------------------------------------------------
            self.job_store.update_job(
                jid,
                status=JobStatus.RUNNING,
                current_stage=JobStage.PROFILE,
                error_message="",
            )
            cp1 = self.job_store.get_checkpoint(jid, "stage1_profile")
            if cp1 is not None:
                profile = DocumentProfile.model_validate(cp1.payload)
            else:
                # Respect explicit doc.metadata.source_lang when config.source_lang == "auto"
                src_override = (
                    self.config.source_lang
                    if self.config.source_lang != "auto"
                    else doc.metadata.source_lang
                )
                explicit_domain = (
                    doc.metadata.domain
                    if doc.metadata.domain and doc.metadata.domain.strip().lower() != "auto"
                    else (
                        self.config.domain
                        if self.config.domain and self.config.domain.strip().lower() != "auto"
                        else None
                    )
                )
                profile = await profile_document(
                    doc,
                    source_lang_override=src_override,
                    target_lang_override=self.config.target_lang,
                    domain_override=explicit_domain,
                    llm_client=self.llm_client,
                    use_llm_enrichment=use_llm_profiling,
                    job_id=jid,
                )
                self.job_store.save_checkpoint(
                    jid,
                    "stage1_profile",
                    profile.model_dump(mode="json"),
                )

            self.job_store.update_job(jid, domain=profile.discipline)

            # ------------------------------------------------------------------
            # Stage 2: Full-Document Glossary & Symbol Extraction
            # ------------------------------------------------------------------
            self.job_store.update_job(jid, current_stage=JobStage.GLOSSARY)
            cp2 = self.job_store.get_checkpoint(jid, "stage2_glossary")
            if cp2 is not None and "result" in cp2.payload:
                glossary_result = GlossaryExtractionResult.model_validate(cp2.payload["result"])
                already_approved = bool(cp2.payload.get("approved", False))
            else:
                if self.config.auto_glossary and self.config.auto_glossary_limit > 0:
                    glossary_result = await extract_document_glossary(
                        doc,
                        profile,
                        self.glossary_store,
                        self.llm_client,
                        limit=self.config.auto_glossary_limit,
                        auto_translate=True,
                        job_id=jid,
                    )
                else:
                    glossary_result = GlossaryExtractionResult(
                        doc_id=doc.doc_id,
                        source_lang=profile.effective_source_lang,
                        target_lang=profile.target_lang,
                        domain=profile.discipline,
                        symbol_table=list(profile.observed_symbols),
                    )
                already_approved = not self.config.pause_for_glossary_review
                self.job_store.save_checkpoint(
                    jid,
                    "stage2_glossary",
                    {
                        "approved": already_approved or glossary_approved,
                        "result": glossary_result.model_dump(mode="json"),
                    },
                )

            # Pause for human review-before-translate if configured and not yet approved
            if self.config.pause_for_glossary_review and not (
                glossary_approved or already_approved
            ):
                self.job_store.update_job(
                    jid,
                    status=JobStatus.AWAITING_GLOSSARY_REVIEW,
                    current_stage=JobStage.GLOSSARY,
                )
                return TranslationRunResult(
                    job_id=jid,
                    doc_id=doc.doc_id,
                    status=JobStatus.AWAITING_GLOSSARY_REVIEW,
                    current_stage=JobStage.GLOSSARY,
                    profile=profile,
                    glossary_result=glossary_result,
                    usage_summary=self.ledger_store.summarize(job_id=jid),
                )

            if glossary_approved and not already_approved:
                self.job_store.save_checkpoint(
                    jid,
                    "stage2_glossary",
                    {
                        "approved": True,
                        "result": glossary_result.model_dump(mode="json"),
                    },
                )

            # Rebuild direction-filtered matcher AFTER any human edits during review (#18)
            glossary_matcher = self.glossary_store.build_matcher(
                source_lang=profile.effective_source_lang,
                target_lang=profile.target_lang,
                domain=profile.discipline,
                doc_id=doc.doc_id,
            )

            # ------------------------------------------------------------------
            # Stage 3: Context-Aware Inline-Tag Batch Translation
            # ------------------------------------------------------------------
            self.job_store.update_job(jid, current_stage=JobStage.TRANSLATE)

            def _on_progress(done: int, total: int, failed: int) -> None:
                self.job_store.update_job(
                    jid,
                    total_blocks=total,
                    completed_blocks=done,
                    failed_blocks=failed,
                )
                if progress_cb is not None:
                    progress_cb(done, total, failed)

            def _on_checkpoint(completed_map: dict[str, dict[str, str]]) -> None:
                self.job_store.save_checkpoint(
                    jid,
                    "stage3_blocks",
                    {
                        "completed_block_ids": sorted(completed_map.keys()),
                        "completed_blocks": completed_map,
                    },
                )

            cp3 = self.job_store.get_checkpoint(jid, "stage3_blocks")
            resumed_blocks: dict[str, dict[str, str]] | None = None
            if cp3 is not None and isinstance(cp3.payload.get("completed_blocks"), dict):
                resumed_blocks = cp3.payload["completed_blocks"]

            stage3_stats = await translate_document_blocks(
                doc,
                profile,
                self.config,
                self.llm_client,
                glossary_matcher=glossary_matcher,
                tm_store=self.tm_store,
                override_store=self.override_store,
                symbol_table=glossary_result.symbol_table,
                job_id=jid,
                resumed_blocks=resumed_blocks,
                progress_cb=_on_progress,
                checkpoint_cb=_on_checkpoint,
                cancel_event=cancel_event,
            )

            # ------------------------------------------------------------------
            # Stage 4: Layered Rule-Based QA + Optional LLM Critic Refinement
            # ------------------------------------------------------------------
            self.job_store.update_job(jid, current_stage=JobStage.CRITIC)
            qa_report = await run_qa_and_critic(
                doc,
                profile,
                self.config,
                llm_client=self.llm_client,
                glossary_matcher=glossary_matcher,
                tm_store=self.tm_store,
                job_id=jid,
                cancel_event=cancel_event,
            )
            self.job_store.save_checkpoint(
                jid,
                "stage4_critic",
                {
                    "qa_passed_blocks": qa_report.qa_passed_blocks,
                    "qa_error_blocks": qa_report.qa_error_blocks,
                    "critic_reviewed": qa_report.critic_reviewed,
                    "critic_accepted": qa_report.critic_accepted,
                    "critic_rejected": qa_report.critic_rejected,
                    "tag_integrity_rate": qa_report.tag_integrity_rate,
                    "terminology_consistency_rate": qa_report.terminology_consistency_rate,
                },
            )

            all_failed = (
                stage3_stats.total_translatable > 0
                and stage3_stats.translated_blocks == 0
                and stage3_stats.failed_blocks > 0
            )
            final_status = JobStatus.FAILED if all_failed else JobStatus.COMPLETED
            final_stage = JobStage.TRANSLATE if all_failed else JobStage.DONE
            final_error = (
                f"All {stage3_stats.failed_blocks} translatable blocks failed."
                if all_failed
                else ""
            )

            db_status = (
                final_status
                if (mark_completed or final_status == JobStatus.FAILED)
                else JobStatus.RUNNING
            )
            db_stage = (
                final_stage
                if (mark_completed or final_status == JobStatus.FAILED)
                else JobStage.CRITIC
            )
            self.job_store.update_job(
                jid,
                status=db_status,
                current_stage=db_stage,
                total_blocks=stage3_stats.total_translatable,
                completed_blocks=stage3_stats.translated_blocks,
                failed_blocks=stage3_stats.failed_blocks,
                error_message=final_error,
            )
            return TranslationRunResult(
                job_id=jid,
                doc_id=doc.doc_id,
                status=final_status,
                current_stage=final_stage,
                profile=profile,
                glossary_result=glossary_result,
                stage3_stats=stage3_stats,
                qa_report=qa_report,
                usage_summary=self.ledger_store.summarize(job_id=jid),
            )

        except asyncio.CancelledError:
            self.job_store.update_job(
                jid,
                status=JobStatus.CANCELLED,
                error_message="Job cancelled by caller.",
            )
            raise
        except Exception as exc:
            raw_err = f"{type(exc).__name__}: {exc}"
            if self.config.api_key and len(self.config.api_key.strip()) >= 6:
                raw_err = raw_err.replace(self.config.api_key.strip(), "***REDACTED***")
            safe_err = re.sub(r"\bsk-[A-Za-z0-9_\-]{12,}\b", "***REDACTED***", raw_err)
            self.job_store.update_job(
                jid,
                status=JobStatus.FAILED,
                error_message=safe_err,
            )
            raise

    async def resume_after_glossary_review(
        self,
        job_id: str,
        doc: DocumentIR,
        *,
        progress_cb: Callable[[int, int, int], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        mark_completed: bool = True,
    ) -> TranslationRunResult:
        """Resume a job paused at `awaiting_glossary_review`, honoring edited/locked terms."""
        job = self.job_store.get_job(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id!r}")
        return await self.translate_document(
            doc,
            job_id=job_id,
            glossary_approved=True,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            mark_completed=mark_completed,
        )
