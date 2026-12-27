"""Stage 4 of Translation Brain: Document QA Audit + Optional LLM Critic Refinement."""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from app.config import AppConfig
from app.db.glossary import GlossaryMatcher
from app.db.tm import TranslationMemoryStore
from app.ir.enums import BlockType
from app.ir.inline_tags import (
    InlineTagMap,
    parse_and_validate_tagged_text,
    reconstruct_spans_from_tagged_text,
)
from app.ir.models import BlockNode, DocumentIR

from .client import AsyncLLMClient, LLMAuthError
from .languages import is_translated, should_translate_text, strip_protocol_tags
from .profiler import DocumentProfile
from .prompts import PROMPT_VERSION, build_critic_prompt
from .quality import QualityReport, check_translation
from .translator import sync_section_translated_titles

_NON_TRANSLATABLE_BLOCK_TYPES = frozenset(
    {
        BlockType.EQUATION_DISPLAY,
        BlockType.CODE,
        BlockType.REFERENCE,
        BlockType.HEADER_FOOTER,
        BlockType.FIGURE,
    }
)


class DocumentQAReport(BaseModel):
    """Whole-document quality audit and Stage 4 Critic summary."""

    doc_id: str
    total_translatable_blocks: int = 0
    translated_blocks: int = 0
    failed_blocks: int = 0
    locked_blocks: int = 0
    qa_passed_blocks: int = 0
    qa_error_blocks: int = 0
    qa_warning_blocks: int = 0
    tag_integrity_rate: float = 1.0
    terminology_consistency_rate: float = 1.0
    critic_enabled: bool = False
    critic_reviewed: int = 0
    critic_accepted: int = 0
    critic_rejected: int = 0
    block_reports: dict[str, QualityReport] = Field(default_factory=dict)


def _section_path_str(doc: DocumentIR, block_id: str) -> str:
    sections = doc.section_path(block_id)
    if not sections:
        return ""
    return " > ".join(
        f"{s.number} {s.title}".strip() if s.number else s.title for s in sections
    )


def _escape_xml_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _serialize_translated_for_block(block: BlockNode, payload_tag_map: InlineTagMap) -> str:
    """Serialize `block.translated_spans` preserving original source tag IDs even if reordered.

    When source `payload_tag_map` has no tagged spans, emits escaped plain text so
    manually styled `UserOverride` spans never fabricate unexpected extra tags.
    """
    if block.translated_spans is None:
        return ""
    span_id_to_entry = {
        entry.original_span.span_id: entry for entry in payload_tag_map.entries.values()
    }
    if not span_id_to_entry:
        return "".join(_escape_xml_text(span.text) for span in block.translated_spans)

    parts: list[str] = []
    for span in block.translated_spans:
        entry = span_id_to_entry.get(span.span_id)
        if entry is None:
            parts.append(_escape_xml_text(span.text))
        elif entry.self_closing:
            parts.append(f'<{entry.tag_kind.value} id="{entry.tag_id}"/>')
        else:
            escaped = _escape_xml_text(span.text)
            parts.append(
                f'<{entry.tag_kind.value} id="{entry.tag_id}">{escaped}</{entry.tag_kind.value}>'
            )
    return "".join(parts)


def _override_matches_source_tag_ids(block: BlockNode, payload_tag_map: InlineTagMap) -> bool:
    """Whether a block's translated_spans reference the source block's inline tag span IDs."""
    if not payload_tag_map.entries:
        return True
    if not block.translated_spans:
        return False
    source_span_ids = {e.original_span.span_id for e in payload_tag_map.entries.values()}
    translated_ids = {sp.span_id for sp in block.translated_spans}
    return source_span_ids.issubset(translated_ids)


async def run_qa_and_critic(
    doc: DocumentIR,
    profile: DocumentProfile,
    config: AppConfig,
    *,
    llm_client: AsyncLLMClient | None = None,
    glossary_matcher: GlossaryMatcher | None = None,
    tm_store: TranslationMemoryStore | None = None,
    job_id: str = "",
    cancel_event: asyncio.Event | None = None,
) -> DocumentQAReport:
    """Run Stage 4: audit translated IR blocks and optionally refine via LLM Critic."""
    report = DocumentQAReport(
        doc_id=doc.doc_id,
        critic_enabled=bool(config.enable_critic and llm_client is not None),
    )

    translatable_blocks: list[BlockNode] = []
    for block in doc.iter_all_blocks():
        if not block.translatable:
            continue
        if (
            block.block_type in _NON_TRANSLATABLE_BLOCK_TYPES
            and not block.metadata.get("force_translate", False)
        ):
            continue
        if not block.spans:
            continue
        payload = block.to_tagged_text()
        if not should_translate_text(
            payload.tagged_text,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
        ):
            continue
        translatable_blocks.append(block)

    report.total_translatable_blocks = len(translatable_blocks)

    # First audit pass
    draft_reports: dict[str, QualityReport] = {}
    critic_candidates: list[BlockNode] = []

    for block in translatable_blocks:
        if block.user_locked:
            report.locked_blocks += 1
        if block.translated_spans is None:
            report.failed_blocks += 1
            continue

        payload = block.to_tagged_text()
        plain_src = strip_protocol_tags(payload.tagged_text, drop_protected_content=True).strip()
        matched_terms = (
            glossary_matcher.relevant_terms(plain_src) if glossary_matcher is not None else []
        )
        draft_tagged = _serialize_translated_for_block(block, payload.tag_map)
        effective_tag_map = (
            payload.tag_map
            if (not block.user_locked or _override_matches_source_tag_ids(block, payload.tag_map))
            else None
        )
        qa = check_translation(
            payload.tagged_text,
            draft_tagged,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
            tag_map=effective_tag_map,
            matched_glossary_terms=matched_terms,
        )
        draft_reports[block.block_id] = qa

        # Never modify user-locked blocks during Critic refinement
        if (
            not block.user_locked
            and report.critic_enabled
            and (config.critic_mode == "all" or bool(qa.issues))
        ):
            critic_candidates.append(block)

    # Optional Stage 4 LLM Critic second pass
    if report.critic_enabled and llm_client is not None and critic_candidates:
        critic_model = (config.critic_model or config.model).strip()
        semaphore = asyncio.Semaphore(config.max_concurrency)
        fatal_abort = asyncio.Event()
        gen_params = config.generation_params()

        async def _refine_block(block: BlockNode) -> None:
            async with semaphore:
                if fatal_abort.is_set():
                    return
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Critic pass cancelled.")

                payload = block.to_tagged_text()
                plain_src = strip_protocol_tags(
                    payload.tagged_text, drop_protected_content=True
                ).strip()
                matched_terms = (
                    glossary_matcher.relevant_terms(plain_src)
                    if glossary_matcher is not None
                    else []
                )
                draft_tagged = _serialize_translated_for_block(block, payload.tag_map)
                draft_qa = draft_reports[block.block_id]
                sec_path = _section_path_str(doc, block.block_id)
                glossary_block = (
                    "\n".join(f"- {s} -> {t}" for s, t in matched_terms) if matched_terms else ""
                )
                notes = [*draft_qa.error_descriptions(), *draft_qa.warning_descriptions()]

                prompt = build_critic_prompt(
                    source_text=payload.tagged_text,
                    draft_translation=draft_tagged,
                    source_lang=profile.effective_source_lang,
                    target_lang=profile.target_lang,
                    domain=profile.discipline,
                    section_path=sec_path,
                    glossary_block=glossary_block,
                    warnings=notes,
                )
                report.critic_reviewed += 1
                try:
                    resp = await llm_client.chat(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "You are a meticulous academic translation critic. "
                                    "Output ONLY the refined translation with all inline XML tags "
                                    "and exact tag IDs preserved."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        model=critic_model,
                        temperature=min(config.temperature, 0.3),
                        thinking=config.thinking,
                        stage="critic",
                        job_id=job_id,
                        doc_id=doc.doc_id,
                    )
                except LLMAuthError:
                    fatal_abort.set()
                    raise
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    report.critic_rejected += 1
                    return

                revised = resp.content.strip()
                tag_res = parse_and_validate_tagged_text(
                    revised,
                    payload.tag_map,
                    strict_protected_text=True,
                )
                if not tag_res.valid or tag_res.reconstructed_spans is None:
                    report.critic_rejected += 1
                    return

                if not is_translated(
                    payload.tagged_text,
                    revised,
                    target_lang=profile.target_lang,
                    source_lang=profile.effective_source_lang,
                ):
                    report.critic_rejected += 1
                    return

                revised_qa = check_translation(
                    payload.tagged_text,
                    revised,
                    source_lang=profile.effective_source_lang,
                    target_lang=profile.target_lang,
                    tag_map=payload.tag_map,
                    matched_glossary_terms=matched_terms,
                )

                # Strict acceptance gate: never degrade errors or introduce errors on clean text
                if len(revised_qa.errors) > len(draft_qa.errors):
                    report.critic_rejected += 1
                    return
                if (
                    len(revised_qa.errors) == len(draft_qa.errors)
                    and len(revised_qa.warnings) > len(draft_qa.warnings)
                ):
                    report.critic_rejected += 1
                    return

                block.translated_spans = reconstruct_spans_from_tagged_text(
                    revised,
                    payload.tag_map,
                    strict_protected_text=True,
                )
                draft_reports[block.block_id] = revised_qa
                report.critic_accepted += 1

                if tm_store is not None and config.use_tm_cache and revised_qa.passed:
                    ctx_summary = (
                        f"{profile.context_summary}\nSection: {sec_path}"
                        if sec_path
                        else profile.context_summary
                    )
                    tm_store.put(
                        endpoint=llm_client.base_url or config.base_url,
                        model=config.model,
                        source_lang=profile.effective_source_lang,
                        target_lang=profile.target_lang,
                        domain=profile.discipline,
                        generation_params=gen_params,
                        context_summary=ctx_summary,
                        matched_glossary_terms=matched_terms,
                        prompt_version=PROMPT_VERSION,
                        source_text=payload.tagged_text,
                        target_text=revised,
                        quality_score=revised_qa.score,
                    )

        tasks = [asyncio.create_task(_refine_block(blk)) for blk in critic_candidates]
        try:
            await asyncio.gather(*tasks)
        except (asyncio.CancelledError, LLMAuthError):
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        if report.critic_accepted > 0:
            sync_section_translated_titles(doc, overwrite=True)

    # Final QA summary metrics
    tag_ok_count = 0
    total_term_checks = 0
    matched_term_hits = 0

    for block in translatable_blocks:
        qa = draft_reports.get(block.block_id)
        if qa is None:
            continue
        report.translated_blocks += 1
        report.block_reports[block.block_id] = qa
        if qa.passed:
            report.qa_passed_blocks += 1
        else:
            report.qa_error_blocks += 1
        if qa.warnings:
            report.qa_warning_blocks += 1

        if not any(i.code.startswith("inline_tag:") for i in qa.errors):
            tag_ok_count += 1

        if glossary_matcher is not None:
            plain_src = strip_protocol_tags(
                block.to_tagged_text().tagged_text, drop_protected_content=True
            ).strip()
            terms = glossary_matcher.relevant_terms(plain_src)
            if terms:
                total_term_checks += len(terms)
                mismatches = sum(1 for w in qa.warnings if w.code == "glossary_mismatch")
                matched_term_hits += max(0, len(terms) - mismatches)

    if report.translated_blocks > 0:
        report.tag_integrity_rate = round(tag_ok_count / report.translated_blocks, 4)
    if total_term_checks > 0:
        report.terminology_consistency_rate = round(matched_term_hits / total_term_checks, 4)

    return report
