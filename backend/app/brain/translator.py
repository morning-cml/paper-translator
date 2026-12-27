"""Stage 3 of Translation Brain: Context-aware inline-tag batch translation."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.config import AppConfig
from app.db.glossary import GlossaryMatcher
from app.db.models import UserOverride
from app.db.overrides import UserOverrideStore
from app.db.tm import TranslationMemoryStore
from app.ir.enums import BlockType
from app.ir.inline_tags import (
    TaggedTextPayload,
    parse_and_validate_tagged_text,
    reconstruct_spans_from_tagged_text,
)
from app.ir.models import BlockNode, DocumentIR, InlineSpan

from .client import AsyncLLMClient, LLMAuthError
from .languages import is_translated, should_translate_text, strip_protocol_tags
from .profiler import DocumentProfile
from .prompts import (
    PROMPT_VERSION,
    build_batch_translation_user_prompt,
    build_quality_fix_prompt,
    build_strict_tag_retry_prompt,
    build_translation_system_prompt,
)
from .quality import QualityReport, check_translation

_NON_TRANSLATABLE_BLOCK_TYPES = frozenset(
    {
        BlockType.EQUATION_DISPLAY,
        BlockType.CODE,
        BlockType.REFERENCE,
        BlockType.HEADER_FOOTER,
        BlockType.FIGURE,
    }
)
_BATCH_MARKER_RE = re.compile(
    r"(?:^|\n)\s*\[\[(\d+)\]\]\s*(.*?)(?=\n\s*\[\[\d+\]\]|\Z)",
    re.DOTALL,
)
_FATAL_QA_CODES = frozenset({"empty", "untranslated_or_wrong_script"})


class Stage3Stats(BaseModel):
    """Execution metrics collected during Stage 3 batch translation."""

    total_translatable: int = 0
    translated_blocks: int = 0
    tm_hits: int = 0
    checkpoint_hits: int = 0
    tm_invalidated: int = 0
    locked_preserved: int = 0
    skipped_blocks: int = 0
    failed_blocks: int = 0
    tag_retries: int = 0
    tag_failures: int = 0
    qa_flagged: int = 0
    qa_fixed: int = 0
    failed_block_ids: list[str] = Field(default_factory=list)
    block_qa_reports: dict[str, QualityReport] = Field(default_factory=dict)


@dataclass
class _BlockWorkItem:
    block: BlockNode
    payload: TaggedTextPayload
    plain_text: str
    section_path: str
    context_before: str
    context_after: str
    context_key_summary: str
    matched_glossary: list[tuple[str, str]]
    cache_key: str


def _format_section_path(doc: DocumentIR, block_id: str) -> str:
    sections = doc.section_path(block_id)
    if not sections:
        return ""
    labels = [
        f"{sec.number} {sec.title}".strip() if sec.number else sec.title
        for sec in sections
    ]
    return " > ".join(labels)


def _format_required_tags(payload: TaggedTextPayload) -> list[str]:
    tags: list[str] = []
    for tid in payload.tag_map.ordered_ids:
        entry = payload.tag_map.entries[tid]
        if entry.self_closing:
            tags.append(f'<{entry.tag_kind.value} id="{tid}"/>')
        else:
            tags.append(f'<{entry.tag_kind.value} id="{tid}">...</{entry.tag_kind.value}>')
    return tags


def _apply_user_override(block: BlockNode, payload: TaggedTextPayload, ov: UserOverride) -> None:
    if ov.translated_spans is not None:
        block.translated_spans = [sp.model_copy(deep=True) for sp in ov.translated_spans]
    else:
        tag_res = parse_and_validate_tagged_text(
            ov.translated_tagged_text,
            payload.tag_map,
            strict_protected_text=False,
        )
        if tag_res.valid and tag_res.reconstructed_spans is not None:
            block.translated_spans = tag_res.reconstructed_spans
        else:
            block.translated_spans = [
                InlineSpan(
                    span_id=f"{block.block_id}_override_0",
                    text=ov.translated_tagged_text,
                    style=block.base_style.model_copy(deep=True),
                )
            ]
    block.user_locked = True


def _make_tm_validator(
    unit: _BlockWorkItem,
    *,
    source_lang: str,
    target_lang: str,
) -> Callable[[str], bool]:
    def _validate(candidate_tagged: str) -> bool:
        if not candidate_tagged or not candidate_tagged.strip():
            return False
        tag_res = parse_and_validate_tagged_text(
            candidate_tagged,
            unit.payload.tag_map,
            strict_protected_text=True,
        )
        if not tag_res.valid:
            return False
        return is_translated(
            unit.payload.tagged_text,
            candidate_tagged,
            target_lang=target_lang,
            source_lang=source_lang,
        )

    return _validate


async def translate_document_blocks(
    doc: DocumentIR,
    profile: DocumentProfile,
    config: AppConfig,
    llm_client: AsyncLLMClient,
    *,
    glossary_matcher: GlossaryMatcher | None = None,
    tm_store: TranslationMemoryStore | None = None,
    override_store: UserOverrideStore | None = None,
    symbol_table: list[str] | None = None,
    job_id: str = "",
    resumed_blocks: dict[str, dict[str, str]] | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
    checkpoint_cb: Callable[[dict[str, dict[str, str]]], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> Stage3Stats:
    """Execute Stage 3: translate all eligible blocks in `doc` in-place with rich InlineSpans."""
    stats = Stage3Stats()
    gen_params = config.generation_params()

    # Step 1: Collect candidate translatable blocks (including nested table-cell blocks)
    eligible: list[tuple[BlockNode, TaggedTextPayload, str]] = []
    for block in doc.iter_all_blocks():
        if not block.translatable:
            stats.skipped_blocks += 1
            continue
        if (
            block.block_type in _NON_TRANSLATABLE_BLOCK_TYPES
            and not block.metadata.get("force_translate", False)
        ):
            stats.skipped_blocks += 1
            continue
        if not block.spans:
            stats.skipped_blocks += 1
            continue

        payload = block.to_tagged_text()
        if not should_translate_text(
            payload.tagged_text,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
        ):
            stats.skipped_blocks += 1
            continue

        plain = strip_protocol_tags(payload.tagged_text, drop_protected_content=True).strip()
        eligible.append((block, payload, plain))

    stats.total_translatable = len(eligible)
    if not eligible:
        return stats

    # Step 2: Build work items with section path + neighbor sliding windows + glossary + TM key
    work_items: list[_BlockWorkItem] = []
    for idx, (block, payload, plain) in enumerate(eligible):
        sec_path = _format_section_path(doc, block.block_id)

        before_start = max(0, idx - config.context_window_before)
        before_snippets = [eligible[j][2][:160] for j in range(before_start, idx) if eligible[j][2]]
        after_end = min(len(eligible), idx + 1 + config.context_window_after)
        after_snippets = [
            eligible[j][2][:160] for j in range(idx + 1, after_end) if eligible[j][2]
        ]

        matched_terms = (
            glossary_matcher.relevant_terms(plain) if glossary_matcher is not None else []
        )
        ctx_key_summary = (
            f"{profile.context_summary}\nSection: {sec_path}"
            if sec_path
            else profile.context_summary
        )
        cache_key = TranslationMemoryStore.make_cache_key(
            endpoint=llm_client.base_url or config.base_url,
            model=config.model,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
            domain=profile.discipline,
            generation_params=gen_params,
            context_summary=ctx_key_summary,
            matched_glossary_terms=matched_terms,
            prompt_version=PROMPT_VERSION,
            source_text=payload.tagged_text,
        )
        work_items.append(
            _BlockWorkItem(
                block=block,
                payload=payload,
                plain_text=plain,
                section_path=sec_path,
                context_before=" | ".join(before_snippets),
                context_after=" | ".join(after_snippets),
                context_key_summary=ctx_key_summary,
                matched_glossary=matched_terms,
                cache_key=cache_key,
            )
        )

    # Step 3: Resolve user-locked overrides, valid checkpoints & exact TM hits before invoking LLM
    pending: list[_BlockWorkItem] = []
    completed_map: dict[str, dict[str, str]] = {}
    tm_inv_before = tm_store.invalidated_count if tm_store is not None else 0

    for unit in work_items:
        # 3a. User-locked manual override (DB store takes precedence, then in-IR lock)
        if override_store is not None:
            ov = override_store.get_override(doc.doc_id, unit.block.block_id, profile.target_lang)
            if ov is not None and ov.user_locked:
                _apply_user_override(unit.block, unit.payload, ov)
                stats.locked_preserved += 1
                stats.translated_blocks += 1
                completed_map[unit.block.block_id] = {
                    "cache_key": unit.cache_key,
                    "target_text": ov.translated_tagged_text,
                }
                continue
        if unit.block.user_locked and unit.block.translated_spans is not None:
            stats.locked_preserved += 1
            stats.translated_blocks += 1
            completed_map[unit.block.block_id] = {
                "cache_key": unit.cache_key,
                "target_text": unit.block.translated_plain_text() or "",
            }
            continue

        # 3b. Resumed Stage 3 checkpoint (enables crash recovery even when use_tm_cache=False)
        if resumed_blocks and not config.refresh_tm_cache:
            cp_entry = resumed_blocks.get(unit.block.block_id)
            if isinstance(cp_entry, dict) and cp_entry.get("cache_key") == unit.cache_key:
                cp_target = str(cp_entry.get("target_text") or "")
                validator = _make_tm_validator(
                    unit,
                    source_lang=profile.effective_source_lang,
                    target_lang=profile.target_lang,
                )
                if cp_target and validator(cp_target):
                    unit.block.translated_spans = reconstruct_spans_from_tagged_text(
                        cp_target,
                        unit.payload.tag_map,
                        strict_protected_text=True,
                    )
                    stats.checkpoint_hits += 1
                    stats.translated_blocks += 1
                    stats.block_qa_reports[unit.block.block_id] = check_translation(
                        unit.payload.tagged_text,
                        cp_target,
                        source_lang=profile.effective_source_lang,
                        target_lang=profile.target_lang,
                        tag_map=unit.payload.tag_map,
                        matched_glossary_terms=unit.matched_glossary,
                    )
                    completed_map[unit.block.block_id] = {
                        "cache_key": unit.cache_key,
                        "target_text": cp_target,
                    }
                    continue

        # 3c. Exact TM lookup with validation & self-healing (#22)
        if tm_store is not None and config.use_tm_cache and not config.refresh_tm_cache:
            validator = _make_tm_validator(
                unit,
                source_lang=profile.effective_source_lang,
                target_lang=profile.target_lang,
            )
            hit = tm_store.get_exact(unit.cache_key, validator=validator)
            if hit is not None:
                unit.block.translated_spans = reconstruct_spans_from_tagged_text(
                    hit.target_text,
                    unit.payload.tag_map,
                    strict_protected_text=True,
                )
                stats.tm_hits += 1
                stats.translated_blocks += 1
                stats.block_qa_reports[unit.block.block_id] = check_translation(
                    unit.payload.tagged_text,
                    hit.target_text,
                    source_lang=profile.effective_source_lang,
                    target_lang=profile.target_lang,
                    tag_map=unit.payload.tag_map,
                    matched_glossary_terms=unit.matched_glossary,
                )
                completed_map[unit.block.block_id] = {
                    "cache_key": unit.cache_key,
                    "target_text": hit.target_text,
                }
                continue

        pending.append(unit)

    if tm_store is not None:
        stats.tm_invalidated = tm_store.invalidated_count - tm_inv_before

    if progress_cb is not None:
        progress_cb(stats.translated_blocks, stats.total_translatable, stats.failed_blocks)

    if not pending:
        sync_section_translated_titles(doc)
        return stats

    system_prompt = build_translation_system_prompt(
        source_lang=profile.effective_source_lang,
        target_lang=profile.target_lang,
        domain=profile.discipline,
        style=config.style,
        context_summary=profile.context_summary,
        symbol_table=symbol_table if symbol_table is not None else profile.observed_symbols,
    )

    batches = [
        pending[i : i + config.batch_size]
        for i in range(0, len(pending), config.batch_size)
    ]
    semaphore = asyncio.Semaphore(config.max_concurrency)
    fatal_abort = asyncio.Event()

    def _is_cancelled() -> bool:
        return (cancel_event is not None and cancel_event.is_set()) or fatal_abort.is_set()

    async def _translate_single_unit(
        unit: _BlockWorkItem,
        glossary_block: str,
        tm_hints_block: str,
    ) -> str:
        prompt = build_batch_translation_user_prompt(
            items=[
                {
                    "text": unit.payload.tagged_text,
                    "section_path": unit.section_path,
                    "context_before": unit.context_before,
                    "context_after": unit.context_after,
                }
            ],
            target_lang=profile.target_lang,
            glossary_block=glossary_block,
            tm_hints_block=tm_hints_block,
        )
        resp = await llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            model=config.model,
            temperature=config.temperature,
            thinking=config.thinking,
            stage="translate",
            job_id=job_id,
            doc_id=doc.doc_id,
        )
        return resp.content.strip()

    async def _finalize_unit(unit: _BlockWorkItem, raw_candidate: str) -> None:
        candidate = raw_candidate.strip()
        unit_glossary_block = (
            "\n".join(f"- {s} -> {t}" for s, t in unit.matched_glossary)
            if unit.matched_glossary
            else ""
        )

        # A. Inline tag verification + 1 strict tag retry
        tag_res = parse_and_validate_tagged_text(
            candidate,
            unit.payload.tag_map,
            strict_protected_text=True,
        )
        if not tag_res.valid and not _is_cancelled():
            stats.tag_retries += 1
            retry_prompt = build_strict_tag_retry_prompt(
                source_text=unit.payload.tagged_text,
                target_lang=profile.target_lang,
                required_tags=_format_required_tags(unit.payload),
                tag_errors=[f"[{iss.code}] {iss.message}" for iss in tag_res.issues],
                glossary_block=unit_glossary_block,
            )
            try:
                retry_resp = await llm_client.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": retry_prompt},
                    ],
                    model=config.model,
                    temperature=config.temperature,
                    thinking=config.thinking,
                    stage="strict_retry",
                    job_id=job_id,
                    doc_id=doc.doc_id,
                )
                retried = retry_resp.content.strip()
                retry_tag_res = parse_and_validate_tagged_text(
                    retried,
                    unit.payload.tag_map,
                    strict_protected_text=True,
                )
                if retry_tag_res.valid:
                    candidate = retried
                    tag_res = retry_tag_res
            except (asyncio.CancelledError, LLMAuthError):
                raise
            except Exception:  # noqa: BLE001
                pass

        if not tag_res.valid or tag_res.reconstructed_spans is None:
            stats.tag_failures += 1
            stats.failed_blocks += 1
            stats.failed_block_ids.append(unit.block.block_id)
            stats.block_qa_reports[unit.block.block_id] = check_translation(
                unit.payload.tagged_text,
                candidate,
                source_lang=profile.effective_source_lang,
                target_lang=profile.target_lang,
                tag_map=unit.payload.tag_map,
                matched_glossary_terms=unit.matched_glossary,
            )
            return

        # B. Layered rule-based QA + 1 targeted QA-fix retry
        report = check_translation(
            unit.payload.tagged_text,
            candidate,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
            tag_map=unit.payload.tag_map,
            matched_glossary_terms=unit.matched_glossary,
        )
        if not report.passed and not _is_cancelled():
            stats.qa_flagged += 1
            fix_prompt = build_quality_fix_prompt(
                source_text=unit.payload.tagged_text,
                previous_translation=candidate,
                target_lang=profile.target_lang,
                issue_descriptions=report.error_descriptions(),
                glossary_block=unit_glossary_block,
            )
            try:
                fix_resp = await llm_client.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": fix_prompt},
                    ],
                    model=config.model,
                    temperature=config.temperature,
                    thinking=config.thinking,
                    stage="quality_fix",
                    job_id=job_id,
                    doc_id=doc.doc_id,
                )
                fixed = fix_resp.content.strip()
                fix_tag_res = parse_and_validate_tagged_text(
                    fixed,
                    unit.payload.tag_map,
                    strict_protected_text=True,
                )
                if fix_tag_res.valid and fix_tag_res.reconstructed_spans is not None:
                    fix_report = check_translation(
                        unit.payload.tagged_text,
                        fixed,
                        source_lang=profile.effective_source_lang,
                        target_lang=profile.target_lang,
                        tag_map=unit.payload.tag_map,
                        matched_glossary_terms=unit.matched_glossary,
                    )
                    if len(fix_report.errors) < len(report.errors) or fix_report.passed:
                        candidate = fixed
                        tag_res = fix_tag_res
                        report = fix_report
                        if fix_report.passed:
                            stats.qa_fixed += 1
            except (asyncio.CancelledError, LLMAuthError):
                raise
            except Exception:  # noqa: BLE001
                pass

        stats.block_qa_reports[unit.block.block_id] = report

        # Fatal errors (empty / untranslated echo / wrong script) are NEVER accepted or cached (#22)
        if any(err.code in _FATAL_QA_CODES for err in report.errors):
            stats.failed_blocks += 1
            stats.failed_block_ids.append(unit.block.block_id)
            return

        # Reconstruct rich spans and attach to IR block
        unit.block.translated_spans = tag_res.reconstructed_spans
        stats.translated_blocks += 1
        completed_map[unit.block.block_id] = {
            "cache_key": unit.cache_key,
            "target_text": candidate,
        }

        # Only persist clean QA-passing translations to SQLite TM (#22)
        if tm_store is not None and config.use_tm_cache and report.passed:
            validator = _make_tm_validator(
                unit,
                source_lang=profile.effective_source_lang,
                target_lang=profile.target_lang,
            )
            tm_store.put(
                endpoint=llm_client.base_url or config.base_url,
                model=config.model,
                source_lang=profile.effective_source_lang,
                target_lang=profile.target_lang,
                domain=profile.discipline,
                generation_params=gen_params,
                context_summary=unit.context_key_summary,
                matched_glossary_terms=unit.matched_glossary,
                prompt_version=PROMPT_VERSION,
                source_text=unit.payload.tagged_text,
                target_text=candidate,
                quality_score=report.score,
                validator=validator,
            )

    async def _run_batch(batch: list[_BlockWorkItem]) -> None:
        async with semaphore:
            if fatal_abort.is_set():
                return
            if _is_cancelled():
                raise asyncio.CancelledError("Translation cancelled before batch start.")

            glossary_block = (
                glossary_matcher.prompt_block([u.plain_text for u in batch])
                if glossary_matcher is not None
                else ""
            )

            # Optional FTS5 fuzzy TM hints for terminology consistency
            tm_hint_lines: list[str] = []
            if tm_store is not None and config.use_tm_cache and not config.refresh_tm_cache:
                seen_hints: set[str] = set()
                for u in batch:
                    matches = tm_store.search_fuzzy(
                        u.plain_text,
                        source_lang=profile.effective_source_lang,
                        target_lang=profile.target_lang,
                        domain=profile.discipline,
                        min_similarity=config.tm_fuzzy_hint_threshold,
                        limit=1,
                    )
                    for m in matches:
                        key = m.entry.cache_key
                        if key not in seen_hints and len(tm_hint_lines) < 3:
                            seen_hints.add(key)
                            tm_hint_lines.append(
                                f"- {m.entry.source_plain[:140]} => {m.entry.target_plain[:140]}"
                            )
            tm_hints_block = "\n".join(tm_hint_lines)

            async def _fallback_single_units() -> list[str]:
                outs: list[str] = []
                for u in batch:
                    if _is_cancelled():
                        raise asyncio.CancelledError("Translation cancelled during fallback.")
                    try:
                        outs.append(
                            await _translate_single_unit(u, glossary_block, tm_hints_block)
                        )
                    except LLMAuthError:
                        fatal_abort.set()
                        raise
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        outs.append("")
                return outs

            raw_outputs: list[str]
            if len(batch) == 1:
                try:
                    raw_outputs = [
                        await _translate_single_unit(batch[0], glossary_block, tm_hints_block)
                    ]
                except LLMAuthError:
                    fatal_abort.set()
                    raise
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    stats.failed_blocks += 1
                    stats.failed_block_ids.append(batch[0].block.block_id)
                    if progress_cb is not None:
                        progress_cb(
                            stats.translated_blocks,
                            stats.total_translatable,
                            stats.failed_blocks,
                        )
                    return
            else:
                batch_prompt = build_batch_translation_user_prompt(
                    items=[
                        {
                            "text": u.payload.tagged_text,
                            "section_path": u.section_path,
                            "context_before": u.context_before,
                            "context_after": u.context_after,
                        }
                        for u in batch
                    ],
                    target_lang=profile.target_lang,
                    glossary_block=glossary_block,
                    tm_hints_block=tm_hints_block,
                )
                try:
                    resp = await llm_client.chat(
                        [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": batch_prompt},
                        ],
                        model=config.model,
                        temperature=config.temperature,
                        thinking=config.thinking,
                        stage="translate",
                        job_id=job_id,
                        doc_id=doc.doc_id,
                    )
                except LLMAuthError:
                    fatal_abort.set()
                    raise
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    # Non-auth batch error (e.g. context length / transient failure):
                    # split and fall back per-block so healthy blocks still succeed.
                    raw_outputs = await _fallback_single_units()
                else:
                    matches = _BATCH_MARKER_RE.findall(resp.content)
                    indices = [int(i) for i, _ in matches]
                    if len(matches) == len(batch) and indices == list(range(1, len(batch) + 1)):
                        raw_outputs = [t.strip() for _, t in matches]
                    else:
                        # Misaligned/duplicate batch markers -> fall back per-block
                        raw_outputs = await _fallback_single_units()

            for unit, raw_out in zip(batch, raw_outputs, strict=True):
                if _is_cancelled():
                    raise asyncio.CancelledError("Translation cancelled during finalization.")
                try:
                    await _finalize_unit(unit, raw_out)
                except LLMAuthError:
                    fatal_abort.set()
                    raise

            if checkpoint_cb is not None:
                checkpoint_cb(dict(completed_map))
            if progress_cb is not None:
                progress_cb(
                    stats.translated_blocks,
                    stats.total_translatable,
                    stats.failed_blocks,
                )

    tasks = [asyncio.create_task(_run_batch(batch)) for batch in batches]
    try:
        await asyncio.gather(*tasks)
    except (asyncio.CancelledError, LLMAuthError):
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    sync_section_translated_titles(doc)
    return stats


def sync_section_translated_titles(doc: DocumentIR, *, overwrite: bool = False) -> None:
    """Propagate translated heading block text back onto `SectionNode.translated_title`."""
    if not doc.sections:
        return
    sec_map = {sec.section_id: sec for sec in doc.sections}
    for block in doc.blocks:
        if (
            block.block_type == BlockType.HEADING
            and block.section_id in sec_map
            and block.translated_spans is not None
        ):
            sec = sec_map[block.section_id]
            tr_title = (block.translated_plain_text() or "").strip()
            if tr_title and (overwrite or sec.translated_title is None):
                sec.translated_title = tr_title
