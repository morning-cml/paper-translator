"""End-to-end integration tests for the 4-stage TranslationBrain & Canonical Document IR."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from app.brain import (
    LLMAuthError,
    LLMRequestError,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    TranslationBrain,
    extract_local_candidates,
    profile_document,
)
from app.config import DEFAULT_LEGACY_GLOSSARY_CSV, AppConfig
from app.db import (
    GlossaryStore,
    JobStatus,
    TokenLedgerStore,
    TranslationMemoryStore,
    UserOverrideStore,
    WorkbenchDB,
)
from app.ir import (
    BlockNode,
    BlockType,
    DocumentIR,
    DocumentMetadata,
    InlineSpan,
    SectionNode,
    SpanKind,
    TableCell,
    TableGrid,
    TextStyle,
    TrackType,
)


def _sample_en_paper_ir(
    *,
    doc_id: str = "paper-en-01",
    target_lang: str = "zh",
    domain: str | None = None,
) -> DocumentIR:
    """Build a multi-section DocumentIR with rich inline spans, table cells & non-trans blocks."""
    table_cell_block = BlockNode(
        block_id="cell_0_0",
        block_type=BlockType.PARAGRAPH,
        section_id="sec_2",
        spans=[
            InlineSpan(span_id="c1", text="Baseline "),
            InlineSpan(span_id="c2", text="neural network", style=TextStyle(bold=True)),
            InlineSpan(span_id="c3", text=" accuracy 92.4%"),
        ],
    )
    return DocumentIR(
        doc_id=doc_id,
        metadata=DocumentMetadata(
            title="Productive Failure in Neural Network Tutoring",
            source_lang="en",
            target_lang=target_lang,
            domain=domain,
            track=TrackType.LATEX,
        ),
        sections=[
            SectionNode(
                section_id="sec_1",
                title="Introduction",
                number="1",
                level=1,
                child_ids=["sec_1_1"],
                block_ids=["b_h1", "b_p1"],
            ),
            SectionNode(
                section_id="sec_1_1",
                title="Background",
                number="1.1",
                level=2,
                parent_id="sec_1",
                block_ids=["b_p2"],
            ),
            SectionNode(
                section_id="sec_2",
                title="Experiments",
                number="2",
                level=1,
                block_ids=["b_tbl", "b_code", "b_ref"],
            ),
        ],
        blocks=[
            BlockNode(
                block_id="b_title",
                block_type=BlockType.TITLE,
                spans=[
                    InlineSpan(span_id="t1", text="Productive Failure in Neural Network Tutoring")
                ],
            ),
            BlockNode(
                block_id="b_h1",
                block_type=BlockType.HEADING,
                section_id="sec_1",
                heading_level=1,
                spans=[InlineSpan(span_id="h1", text="1 Introduction")],
            ),
            BlockNode(
                block_id="b_p1",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_1",
                spans=[
                    InlineSpan(span_id="p1_1", text="We evaluate "),
                    InlineSpan(
                        span_id="p1_2",
                        text="productive failure (PF)",
                        style=TextStyle(italic=True),
                    ),
                    InlineSpan(span_id="p1_3", text=" for "),
                    InlineSpan(
                        span_id="p1_4",
                        text="neural network",
                        style=TextStyle(bold=True),
                    ),
                    InlineSpan(span_id="p1_5", text=" instruction "),
                    InlineSpan(span_id="p1_6", kind=SpanKind.CITE_ANCHOR, text="[12]"),
                    InlineSpan(span_id="p1_7", text=" with parameter "),
                    InlineSpan(
                        span_id="p1_8",
                        kind=SpanKind.INLINE_MATH,
                        text="",
                        raw_source=r"$\lambda = 0.05$",
                    ),
                    InlineSpan(
                        span_id="p1_9",
                        text=" across 128 students using productive failure pedagogy.",
                    ),
                ],
            ),
            BlockNode(
                block_id="b_p2",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_1_1",
                spans=[
                    InlineSpan(
                        span_id="p2_1",
                        text=(
                            "Prior classroom studies demonstrate that productive failure "
                            "improves conceptual transfer compared to direct instruction in "
                            "PyTorch 2.5 and ResNet-50 benchmarks with F1 = 0.942 "
                        ),
                    ),
                    InlineSpan(
                        span_id="p2_2",
                        kind=SpanKind.LINK,
                        text="Section 2",
                        target_dest="sec:experiments",
                    ),
                    InlineSpan(span_id="p2_3", text="."),
                ],
            ),
            BlockNode(
                block_id="b_tbl",
                block_type=BlockType.TABLE,
                section_id="sec_2",
                table=TableGrid(
                    num_rows=1,
                    num_cols=1,
                    is_three_line=True,
                    cells=[TableCell(row=0, col=0, is_header=True, blocks=[table_cell_block])],
                ),
            ),
            BlockNode(
                block_id="b_code",
                block_type=BlockType.CODE,
                section_id="sec_2",
                translatable=False,
                spans=[InlineSpan(span_id="cd1", text="loss = criterion(logits, targets)")],
            ),
            BlockNode(
                block_id="b_ref",
                block_type=BlockType.REFERENCE,
                section_id="sec_2",
                translatable=False,
                spans=[
                    InlineSpan(span_id="rf1", text="[12] Kapur, M. (2016). Productive Failure.")
                ],
            ),
        ],
    )


@pytest.mark.asyncio
async def test_full_4_stage_pipeline_context_tm_reuse_and_overrides(tmp_path: Path) -> None:
    """End-to-end: Stage 1 -> Stage 2 -> Stage 3 (context/tags/overrides/TM) -> Stage 4."""
    doc = _sample_en_paper_ir()
    with WorkbenchDB(tmp_path / "brain.db") as db:
        # Import real legacy cs_terms.csv read-only
        GlossaryStore(db).import_csv_readonly(
            DEFAULT_LEGACY_GLOSSARY_CSV,
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        # Lock a manual user override on `b_title` BEFORE translation
        UserOverrideStore(db).set_override(
            doc_id=doc.doc_id,
            block_id="b_title",
            target_lang="zh",
            translated_tagged_text="人工锁定的论文标题",
            user_locked=True,
        )

        ledger = TokenLedgerStore(db)
        mock_llm = MockLLMClient(target_lang="zh", ledger=ledger)
        cfg = AppConfig(
            source_lang="auto",
            target_lang="zh",
            domain="auto",  # Let Stage 1 auto-detect discipline (`computer_science`)
            batch_size=2,
            max_concurrency=2,
            auto_glossary=True,
            auto_glossary_limit=15,
            enable_critic=False,
            use_tm_cache=True,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=mock_llm)
        result = await brain.translate_document(doc)

        assert result.status == JobStatus.COMPLETED
        assert result.profile is not None
        assert result.profile.effective_source_lang == "en"
        assert result.profile.discipline == "computer_science"
        assert any(
            s.path_label == "1 Introduction > 1.1 Background"
            for s in result.profile.section_outline
        )

        # Stage 2 extracted acronym definition "productive failure" & symbol "PF"
        assert result.glossary_result is not None
        assert "PF" in result.glossary_result.symbol_table
        assert any(
            c.source_term == "productive failure" for c in result.glossary_result.candidates
        )

        # User-locked block preserved verbatim and NEVER overwritten
        b_title = doc.get_block("b_title")
        assert b_title is not None
        assert b_title.user_locked is True
        assert b_title.translated_plain_text() == "人工锁定的论文标题"

        # Rich spans, protected cite `[12]`, inline math `$\\lambda = 0.05$`, nested table cell
        b_p1 = doc.get_block("b_p1")
        assert b_p1 is not None and b_p1.translated_spans is not None
        kinds = [sp.kind for sp in b_p1.translated_spans]
        assert SpanKind.CITE_ANCHOR in kinds
        assert SpanKind.INLINE_MATH in kinds
        cite_span = next(sp for sp in b_p1.translated_spans if sp.kind == SpanKind.CITE_ANCHOR)
        assert cite_span.text == "[12]"
        math_span = next(sp for sp in b_p1.translated_spans if sp.kind == SpanKind.INLINE_MATH)
        assert math_span.raw_source == r"$\lambda = 0.05$"
        assert any(sp.style.italic for sp in b_p1.translated_spans)
        assert any(sp.style.bold for sp in b_p1.translated_spans)

        # Nested TableCell block translated too!
        cell_blk = doc.get_block("cell_0_0")
        assert cell_blk is not None and cell_blk.translated_spans is not None
        assert "92.4" in (cell_blk.translated_plain_text() or "")

        # Non-translatable CODE and REFERENCE blocks untouched
        assert doc.get_block("b_code").translated_spans is None
        assert doc.get_block("b_ref").translated_spans is None

        # Verify section path & neighbor sliding window were injected into Stage 3 prompts
        translate_calls = [c for c in mock_llm.calls if c["stage"] == "translate"]
        joined_user_prompts = "\n".join(c["messages"][-1]["content"] for c in translate_calls)
        assert "1 Introduction > 1.1 Background" in joined_user_prompts
        assert (
            "Prev context:" in joined_user_prompts
            or "Preceding neighbor context" in joined_user_prompts
        )

        # Stage 4 QA metrics & Token ledger populated
        assert result.qa_report is not None
        assert result.qa_report.tag_integrity_rate == 1.0
        assert result.usage_summary.calls > 0

        # Run #2 on fresh doc copy -> 100% TM hits + locked override, 0 new translate calls!
        doc2 = _sample_en_paper_ir()
        calls_before = len(mock_llm.calls)
        cfg_no_auto = cfg.model_copy(update={"auto_glossary": False})
        brain2 = TranslationBrain(db=db, config=cfg_no_auto, llm_client=mock_llm)
        result2 = await brain2.translate_document(doc2)
        assert result2.status == JobStatus.COMPLETED
        assert result2.stage3_stats is not None
        assert result2.stage3_stats.locked_preserved == 1
        assert result2.stage3_stats.tm_hits == result2.stage3_stats.total_translatable - 1
        assert len(mock_llm.calls) == calls_before  # ZERO new LLM requests!


@pytest.mark.asyncio
async def test_pause_for_glossary_review_edit_lock_and_resume(tmp_path: Path) -> None:
    """Stage 2 review-before-translate pause/resume honors human edits without redoing Stage 1/2."""
    doc = _sample_en_paper_ir(doc_id="paper-review-01")
    with WorkbenchDB(tmp_path / "review.db") as db:
        mock_llm = MockLLMClient(target_lang="zh", ledger=TokenLedgerStore(db))
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            auto_glossary=True,
            pause_for_glossary_review=True,
            enable_critic=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=mock_llm)

        # Phase 1: stops at AWAITING_GLOSSARY_REVIEW after Stage 2; ZERO Stage 3 calls!
        paused = await brain.translate_document(doc)
        assert paused.status == JobStatus.AWAITING_GLOSSARY_REVIEW
        assert [c["stage"] for c in mock_llm.calls] == ["glossary"]
        assert doc.get_block("b_p1").translated_spans is None

        # User reviews & locks a custom translation for "productive failure"
        GlossaryStore(db).upsert_entry(
            source_term="productive failure",
            target_term="创生性失败",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            scope="document",
            doc_id=doc.doc_id,
            user_locked=True,
        )

        # Phase 2: resume from checkpoint -> skips Stage 1 & Stage 2, uses locked "创生性失败"!
        resumed = await brain.resume_after_glossary_review(paused.job_id, doc)
        assert resumed.status == JobStatus.COMPLETED
        glossary_calls = [c for c in mock_llm.calls if c["stage"] == "glossary"]
        assert len(glossary_calls) == 1  # Stage 2 NOT re-run!
        b_p1_text = doc.get_block("b_p1").translated_plain_text() or ""
        assert "创生性失败" in b_p1_text


@pytest.mark.asyncio
async def test_non_chinese_target_never_polluted_by_en_zh_glossary(tmp_path: Path) -> None:
    """V1 P0 regression #18: en->fr must NEVER inject en->zh cs_terms.csv entries into prompts."""
    doc = _sample_en_paper_ir(doc_id="paper-fr-01", target_lang="fr", domain="computer_science")
    with WorkbenchDB(tmp_path / "fr.db") as db:
        GlossaryStore(db).import_csv_readonly(
            DEFAULT_LEGACY_GLOSSARY_CSV,
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
        )
        mock_llm = MockLLMClient(target_lang="fr")
        cfg = AppConfig(
            source_lang="en",
            target_lang="fr",
            domain="computer_science",
            auto_glossary=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=mock_llm)
        result = await brain.translate_document(doc)
        assert result.status == JobStatus.COMPLETED
        for call in mock_llm.calls:
            all_prompt_text = "\n".join(m["content"] for m in call["messages"])
            assert "神经网络" not in all_prompt_text
            assert "卷积神经网络" not in all_prompt_text


@pytest.mark.asyncio
async def test_zh_to_ja_end_to_end_pipeline(tmp_path: Path) -> None:
    """V1 P0 regression #17: zh->ja translates pure Chinese IR blocks into Japanese with Kana."""
    zh_doc = DocumentIR(
        doc_id="paper-zh-ja",
        metadata=DocumentMetadata(
            title="基于卷积神经网络的医学图像分析",
            source_lang="zh",
            target_lang="ja",
            track=TrackType.PDF,
        ),
        blocks=[
            BlockNode(
                block_id="zh_h1",
                block_type=BlockType.HEADING,
                heading_level=1,
                spans=[InlineSpan(span_id="s1", text="引言")],
            ),
            BlockNode(
                block_id="zh_p1",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(
                        span_id="s2",
                        text="本文提出了一种基于卷积神经网络（CNN）的医学图像分割方法，在128例样本上验证有效。",
                    )
                ],
            ),
        ],
    )
    # Also verify CJK acronym candidate extraction works locally
    cands, syms = extract_local_candidates([zh_doc.blocks[1].plain_text()])
    assert "CNN" in syms
    assert any(c.source_term == "卷积神经网络" for c in cands)

    with WorkbenchDB(tmp_path / "zh_ja.db") as db:
        mock_llm = MockLLMClient(target_lang="ja")
        cfg = AppConfig(source_lang="zh", target_lang="ja", auto_glossary=True)
        brain = TranslationBrain(db=db, config=cfg, llm_client=mock_llm)
        result = await brain.translate_document(zh_doc)
        assert result.status == JobStatus.COMPLETED
        assert result.stage3_stats is not None
        assert result.stage3_stats.translated_blocks == 2
        assert result.stage3_stats.failed_blocks == 0
        tr_p1 = zh_doc.get_block("zh_p1").translated_plain_text() or ""
        assert "128" in tr_p1
        assert any(0x3040 <= ord(ch) <= 0x30FF for ch in tr_p1)  # Contains Japanese Kana!


@pytest.mark.asyncio
async def test_tag_retry_qa_fix_reordered_tags_and_no_corrupt_tm_storage(tmp_path: Path) -> None:
    """Tests strict inline-tag retry, QA-fix retry, reordered tags in Stage 4, and TM safety."""
    doc = DocumentIR(
        doc_id="paper-retries",
        metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
        blocks=[
            BlockNode(
                block_id="b_tag_recover",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="a1", text="Compare "),
                    InlineSpan(span_id="a2", text="method A", style=TextStyle(italic=True)),
                    InlineSpan(span_id="a3", text=" and "),
                    InlineSpan(span_id="a4", text="method B", style=TextStyle(bold=True)),
                    InlineSpan(span_id="a5", text=" over 250 trials."),
                ],
            ),
            BlockNode(
                block_id="b_qa_recover",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(
                        span_id="q1",
                        text="Our model reaches 95.8% accuracy across 512 test instances.",
                    )
                ],
            ),
            BlockNode(
                block_id="b_unrecoverable",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="u1", text="Unrecoverable block with "),
                    InlineSpan(span_id="u2", kind=SpanKind.INLINE_MATH, text="", raw_source="$y$"),
                    InlineSpan(span_id="u3", text="."),
                ],
            ),
        ],
    )

    def handler(messages, stage: str) -> str:
        user = messages[-1]["content"]
        target_seg = user.split("\n\n")[-1]
        if stage == "translate":
            if "method A" in target_seg:
                # Deliberately drop `<b id="2">` on first attempt to trigger strict_retry!
                return '比较<i id="1">方法A</i>和方法B在250次试验中的表现。'
            if "95.8%" in target_seg:
                # Deliberately add meta_prefix & drop 95.8 to trigger quality_fix!
                return "以下是译文：我们的模型在512个测试样本上表现优异。"
            if "Unrecoverable" in target_seg:
                # Always breaks `<m id="1"/>`
                return "丢失数学标签的坏译文。"
        if stage == "strict_retry":
            if "method A" in target_seg:
                # Valid REORDERED tags (`<b id="2">` before `<i id="1">`)!
                return '在250次试验中对比<b id="2">方法B</b>与<i id="1">方法A</i>。'
            return "依然丢失标签的坏译文。"
        if stage == "quality_fix":
            return "我们的模型在512个测试样本上达到了95.8%的准确率。"
        return "默认译文。"

    with WorkbenchDB(tmp_path / "retry.db") as db:
        llm = MockLLMClient(target_lang="zh", handler=handler)
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=1,
            max_concurrency=1,
            auto_glossary=False,
            enable_critic=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=llm)
        result = await brain.translate_document(doc)

        assert result.status == JobStatus.COMPLETED
        assert result.stage3_stats is not None
        assert result.stage3_stats.tag_retries == 2
        assert result.stage3_stats.tag_failures == 1
        assert result.stage3_stats.qa_flagged == 1
        assert result.stage3_stats.qa_fixed == 1
        assert result.stage3_stats.failed_block_ids == ["b_unrecoverable"]

        # Reordered tags passed BOTH Stage 3 reconstruction AND Stage 4 QA audit with 100% rate!
        assert result.qa_report is not None
        assert result.qa_report.tag_integrity_rate == 1.0
        assert result.qa_report.block_reports["b_tag_recover"].passed is True
        assert result.qa_report.block_reports["b_qa_recover"].passed is True

        # Failed block NEVER stored in TM (#22): only the 2 clean blocks are in TM
        tm = TranslationMemoryStore(db)
        assert tm.count() == 2
        assert doc.get_block("b_unrecoverable").translated_spans is None


@pytest.mark.asyncio
async def test_stage4_critic_acceptance_and_rejection_gate(tmp_path: Path) -> None:
    """Stage 4 Critic accepts valid improvements & rejects edits that break tags or drop numbers."""
    doc = DocumentIR(
        doc_id="paper-critic",
        metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
        blocks=[
            BlockNode(
                block_id="b_good_critic",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="g1", text="We train a "),
                    InlineSpan(span_id="g2", text="neural network", style=TextStyle(bold=True)),
                    InlineSpan(span_id="g3", text=" for 50 epochs."),
                ],
            ),
            BlockNode(
                block_id="b_bad_critic",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="k1", text="Evaluation uses "),
                    InlineSpan(span_id="k2", kind=SpanKind.CITE_ANCHOR, text="[7]"),
                    InlineSpan(span_id="k3", text=" on 100 samples."),
                ],
            ),
        ],
    )

    def handler(messages, stage: str) -> str:
        user = messages[-1]["content"]
        target_seg = user.split("\n\n")[-1]
        if stage == "translate":
            if "neural network" in target_seg:
                return '我们训练了一个<b id="1">神经网</b>，共50轮。'  # Slight glossary mismatch
            return '评估采用<cite id="1">[7]</cite>并在100个样本上进行。'
        if stage == "critic":
            if "neural network" in user:
                # Improves glossary adherence while keeping exact tags & numbers -> ACCEPTED!
                return '我们训练了一个<b id="1">神经网络</b>，共迭代50个轮次。'
            # Deliberately alters protected citation [7] -> [8] -> REJECTED!
            return '评估采用<cite id="1">[8]</cite>并在100个样本上进行。'
        return "译文。"

    with WorkbenchDB(tmp_path / "critic.db") as db:
        GlossaryStore(db).upsert_entry(
            source_term="neural network",
            target_term="神经网络",
            source_lang="en",
            target_lang="zh",
            domain="general",
        )
        ledger = TokenLedgerStore(db)
        llm = MockLLMClient(target_lang="zh", handler=handler, ledger=ledger)
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=1,
            max_concurrency=1,
            auto_glossary=False,
            enable_critic=True,
            critic_mode="all",
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=llm)
        result = await brain.translate_document(doc)

        assert result.status == JobStatus.COMPLETED
        assert result.qa_report is not None
        assert result.qa_report.critic_reviewed == 2
        assert result.qa_report.critic_accepted == 1
        assert result.qa_report.critic_rejected == 1

        # Accepted refinement applied; rejected edit left original valid draft intact!
        assert "神经网络" in (doc.get_block("b_good_critic").translated_plain_text() or "")
        bad_cite = next(
            sp
            for sp in doc.get_block("b_bad_critic").translated_spans
            if sp.kind == SpanKind.CITE_ANCHOR
        )
        assert bad_cite.text == "[7]"
        assert "critic" in result.usage_summary.by_stage


@pytest.mark.asyncio
async def test_pipeline_immediate_task_cancellation_marks_job_cancelled(tmp_path: Path) -> None:
    """V1 regression #20: cancelling the asyncio Task stops immediately and updates job status."""
    doc = _sample_en_paper_ir(doc_id="paper-cancel")
    with WorkbenchDB(tmp_path / "cancel.db") as db:
        slow_llm = MockLLMClient(target_lang="zh", delay_seconds=5.0)
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=1,
            max_concurrency=2,
            auto_glossary=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=slow_llm)
        task = asyncio.create_task(brain.translate_document(doc, job_id="job-cancel-1"))
        await asyncio.sleep(0.05)

        t0 = asyncio.get_running_loop().time()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = asyncio.get_running_loop().time() - t0
        assert elapsed < 0.5

        job = brain.job_store.get_job("job-cancel-1")
        assert job is not None
        assert job.status == JobStatus.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("src_lang", "tgt_lang", "sample_text"),
    [
        (
            "en",
            "zh",
            "PyTorch 2.5 and ResNet-50 reach 94.2% top-1 accuracy in O(N log N) time.",
        ),
        (
            "zh",
            "en",
            "我们在PyTorch 2.5框架下对ResNet-50进行了128轮训练，准确率达到94.2%。",
        ),
        (
            "zh",
            "ja",
            "基于Transformer架构的大语言模型在1024长度序列上实现了94.2%的F1分数。",
        ),
        (
            "en",
            "ko",
            "Multi-head attention in Transformer models reduces latency by 35.5% on 16 GPUs.",
        ),
        (
            "en",
            "fr",
            "Our ablation study evaluates 64 configurations with p = 0.01 across benchmarks.",
        ),
        (
            "en",
            "ru",
            "The distributed optimizer scales linearly across 32 nodes with 98.5% efficiency.",
        ),
    ],
)
async def test_multilanguage_ascii_dense_inline_tag_stress(
    tmp_path: Path,
    src_lang: str,
    tgt_lang: str,
    sample_text: str,
) -> None:
    """V1 regression #24: multi-language, ASCII-dense, inline-tag stress test."""
    doc = DocumentIR(
        doc_id=f"stress-{src_lang}-{tgt_lang}",
        metadata=DocumentMetadata(source_lang=src_lang, target_lang=tgt_lang, track=TrackType.PDF),
        blocks=[
            BlockNode(
                block_id="b1",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="s1", text=sample_text + " "),
                    InlineSpan(span_id="s2", kind=SpanKind.CITE_ANCHOR, text="[41]"),
                    InlineSpan(span_id="s3", text=" "),
                    InlineSpan(
                        span_id="s4",
                        kind=SpanKind.INLINE_MATH,
                        text="",
                        raw_source="$O(N \\log N)$",
                    ),
                ],
            )
        ],
    )
    with WorkbenchDB(tmp_path / f"stress_{src_lang}_{tgt_lang}.db") as db:
        llm = MockLLMClient(target_lang=tgt_lang)
        cfg = AppConfig(
            source_lang=src_lang,
            target_lang=tgt_lang,
            auto_glossary=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=llm)
        result = await brain.translate_document(doc)
        assert result.status == JobStatus.COMPLETED
        assert result.qa_report is not None
        assert result.qa_report.qa_error_blocks == 0
        assert result.qa_report.tag_integrity_rate == 1.0
        b1 = doc.get_block("b1")
        assert b1 is not None and b1.translated_spans is not None
        assert any(
            sp.kind == SpanKind.CITE_ANCHOR and sp.text == "[41]" for sp in b1.translated_spans
        )
        assert any(sp.kind == SpanKind.INLINE_MATH for sp in b1.translated_spans)


@pytest.mark.asyncio
async def test_pipeline_tm_self_healing_refresh_and_batch_fallback(tmp_path: Path) -> None:
    """Tests TM self-healing on corrupt cache, refresh_tm_cache, and misaligned batch fallback."""
    doc_factory = lambda: DocumentIR(  # noqa: E731
        doc_id="paper-heal",
        metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
        blocks=[
            BlockNode(
                block_id="b1",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(span_id="s1", text="We propose "),
                    InlineSpan(span_id="s2", text="sparse attention", style=TextStyle(bold=True)),
                    InlineSpan(span_id="s3", text=" for 1024 tokens."),
                ],
            ),
            BlockNode(
                block_id="b2",
                block_type=BlockType.PARAGRAPH,
                spans=[
                    InlineSpan(
                        span_id="s4",
                        text="Training converges in 40 epochs with 96.5% validation accuracy.",
                    )
                ],
            ),
        ],
    )

    batch_calls = 0

    def handler(messages, stage: str) -> str:
        nonlocal batch_calls
        user = messages[-1]["content"]
        if stage == "translate" and "Segments to translate:" in user:
            batch_calls += 1
            # Deliberately return malformed batch markers missing [[2]] -> triggers single fallback!
            return '[[1]] 损坏编号的批输出'
        target_seg = user.split("\n\n")[-1]
        if "sparse attention" in target_seg:
            return '我们提出了用于1024词元的<b id="1">稀疏注意力</b>。'
        return "训练在40轮内收敛并取得96.5%的验证准确率。"

    with WorkbenchDB(tmp_path / "heal.db") as db:
        llm = MockLLMClient(target_lang="zh", handler=handler)
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=4,
            max_concurrency=1,
            auto_glossary=False,
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=llm)

        # Run 1: misaligned batch markers fall back cleanly to per-block translation
        doc1 = doc_factory()
        r1 = await brain.translate_document(doc1)
        assert r1.status == JobStatus.COMPLETED
        assert batch_calls == 1
        assert r1.stage3_stats is not None and r1.stage3_stats.translated_blocks == 2
        assert TranslationMemoryStore(db).count() == 2

        # Corrupt one TM entry on disk (strip closing </b> tag)
        with db.transaction() as conn:
            conn.execute(
                "UPDATE translation_memory SET target_text = ? WHERE source_text LIKE '%sparse%'",
                ('我们提出了用于1024词元的<b id="1">稀疏注意力。',),
            )

        # Run 2: TM self-heals corrupt row (re-translates only b1; b2 stays TM hit!)
        doc2 = doc_factory()
        r2 = await brain.translate_document(doc2)
        assert r2.status == JobStatus.COMPLETED
        assert r2.stage3_stats is not None
        assert r2.stage3_stats.tm_invalidated == 1
        assert r2.stage3_stats.tm_hits == 1
        b1_text = doc2.get_block("b1").translated_plain_text()
        assert b1_text == "我们提出了用于1024词元的稀疏注意力。"

        # Run 3: healed TM gives 2/2 exact hits
        doc3 = doc_factory()
        calls_before = len(llm.calls)
        r3 = await brain.translate_document(doc3)
        assert r3.stage3_stats is not None and r3.stage3_stats.tm_hits == 2
        assert len(llm.calls) == calls_before

        # Run 4: refresh_tm_cache=True bypasses TM reads and re-translates
        doc4 = doc_factory()
        cfg_refresh = cfg.model_copy(update={"refresh_tm_cache": True})
        brain_refresh = TranslationBrain(db=db, config=cfg_refresh, llm_client=llm)
        r4 = await brain_refresh.translate_document(doc4)
        assert r4.stage3_stats is not None and r4.stage3_stats.tm_hits == 0
        assert len(llm.calls) > calls_before


@pytest.mark.asyncio
async def test_auth_error_aborts_immediately_and_marks_job_failed(tmp_path: Path) -> None:
    """HTTP 401 LLMAuthError must NEVER be swallowed per-batch or yield COMPLETED status."""
    doc = _sample_en_paper_ir(doc_id="paper-auth-fail")
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    with WorkbenchDB(tmp_path / "auth_fail.db") as db:
        async with OpenAICompatibleLLMClient(
            api_key="sk-bad",
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(handler),
        ) as client:
            cfg = AppConfig(
                source_lang="en",
                target_lang="zh",
                batch_size=1,
                max_concurrency=1,
                auto_glossary=False,
            )
            brain = TranslationBrain(db=db, config=cfg, llm_client=client)
            with pytest.raises(LLMAuthError):
                await brain.translate_document(doc, job_id="job-auth-401")

        job = brain.job_store.get_job("job-auth-401")
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert "LLMAuthError" in job.error_message
        assert calls == 1  # Aborted on first 401; did NOT keep hammering remaining blocks!


@pytest.mark.asyncio
async def test_stage3_checkpoint_resume_without_tm_cache_and_invalidation(tmp_path: Path) -> None:
    """Resuming an interrupted Stage 3 job works via stage3_blocks checkpoint even with TM off."""
    doc_factory = lambda: DocumentIR(  # noqa: E731
        doc_id="paper-cp-resume",
        metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
        blocks=[
            BlockNode(
                block_id="b1",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="s1", text="We evaluate neural network scaling.")],
            ),
            BlockNode(
                block_id="b2",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="s2", text="Results show consistent improvements.")],
            ),
            BlockNode(
                block_id="b3",
                block_type=BlockType.PARAGRAPH,
                spans=[InlineSpan(span_id="s3", text="Ablations validate each component.")],
            ),
        ],
    )

    fail_b3 = True

    def handler(messages, stage: str) -> str:
        target_seg = messages[-1]["content"].split("\n\n")[-1]
        if fail_b3 and "Ablations validate" in target_seg:
            raise asyncio.CancelledError("Simulated crash on block 3")
        if "neural network" in target_seg:
            return "我们评估了神经网络的扩展性。"
        if "Results show" in target_seg:
            return "结果显示出一致的提升。"
        return "消融实验验证了各个组件。"

    with WorkbenchDB(tmp_path / "cp_resume.db") as db:
        llm = MockLLMClient(target_lang="zh", handler=handler)
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=1,
            max_concurrency=1,
            auto_glossary=False,
            use_tm_cache=False,  # TM strictly disabled!
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=llm)

        with pytest.raises(asyncio.CancelledError):
            await brain.translate_document(doc_factory(), job_id="job-cp-1")
        assert brain.job_store.get_job("job-cp-1").status == JobStatus.CANCELLED
        assert len(llm.calls) == 3  # b1 ok, b2 ok, b3 cancelled

        # Resume same job_id -> b1 & b2 restored from stage3_blocks checkpoint, ONLY b3 runs!
        fail_b3 = False
        doc_resumed = doc_factory()
        res = await brain.translate_document(doc_resumed, job_id="job-cp-1")
        assert res.status == JobStatus.COMPLETED
        assert res.stage3_stats is not None
        assert res.stage3_stats.checkpoint_hits == 2
        assert res.stage3_stats.translated_blocks == 3
        assert len(llm.calls) == 4  # Only 1 new LLM call (b3)!

        # Changing glossary term affecting b1 invalidates b1's checkpoint while keeping b2 & b3!
        GlossaryStore(db).upsert_entry(
            source_term="neural network",
            target_term="人工神经网络",
            source_lang="en",
            target_lang="zh",
            domain="computer_science",
            scope="document",
            doc_id="paper-cp-resume",
            user_locked=True,
        )
        res2 = await brain.translate_document(doc_factory(), job_id="job-cp-1")
        assert res2.status == JobStatus.COMPLETED
        assert res2.stage3_stats is not None
        assert res2.stage3_stats.checkpoint_hits == 2  # b2 & b3 hit checkpoint; b1 invalidated!
        assert len(llm.calls) == 5  # Only b1 re-translated!


@pytest.mark.asyncio
async def test_duplicate_batch_marker_batch_error_split_critic_heading_and_llm_profile(
    tmp_path: Path,
) -> None:
    """Covers duplicate batch markers, non-auth batch fallback split, Critic heading sync,
    bold UserOverride QA integrity, and Stage 1 LLM profiling (valid + malformed JSON)."""
    doc = DocumentIR(
        doc_id="paper-edge-suite",
        metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
        sections=[SectionNode(section_id="sec_1", title="Introduction", block_ids=["b_h1"])],
        blocks=[
            BlockNode(
                block_id="b_title",
                block_type=BlockType.TITLE,
                spans=[InlineSpan(span_id="t1", text="Plain Title")],
            ),
            BlockNode(
                block_id="b_h1",
                block_type=BlockType.HEADING,
                section_id="sec_1",
                heading_level=1,
                spans=[InlineSpan(span_id="h1", text="Introduction")],
            ),
            BlockNode(
                block_id="b_p1",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_1",
                spans=[InlineSpan(span_id="p1", text="First sentence on clinical pathology.")],
            ),
            BlockNode(
                block_id="b_p2",
                block_type=BlockType.PARAGRAPH,
                section_id="sec_1",
                spans=[InlineSpan(span_id="p2", text="Second sentence on patient outcomes.")],
            ),
        ],
    )

    # 1. Stage 1 LLM profiling with domain="auto": valid JSON enriches discipline; bad JSON safe
    valid_prof_llm = MockLLMClient(
        handler=lambda _m, _s: (
            '{"discipline": "biomedicine", "genre": "clinical_study", '
            '"context_summary": "Clinical pathology paper."}'
        )
    )
    prof_ok = await profile_document(
        doc, domain_override="auto", llm_client=valid_prof_llm, use_llm_enrichment=True
    )
    assert prof_ok.discipline == "biomedicine"
    assert prof_ok.genre == "clinical_study"

    bad_prof_llm = MockLLMClient(handler=lambda _m, _s: "not json at all")
    prof_fallback = await profile_document(
        doc, domain_override="auto", llm_client=bad_prof_llm, use_llm_enrichment=True
    )
    assert prof_fallback.discipline == "biomedicine"  # Local heuristic still works

    # 2. Duplicate [[1]] marker & batch context-length error split + bold UserOverride + Critic sync
    batch_attempts = 0

    def handler(messages, stage: str) -> str:
        nonlocal batch_attempts
        user = messages[-1]["content"]
        if stage == "translate" and "Segments to translate:" in user:
            batch_attempts += 1
            if batch_attempts == 1:
                # Duplicate [[1]] marker -> must trigger single-unit fallback!
                return "[[1]] 被覆盖的草稿。\n[[1]] 重复编号。\n[[2]] 第二句。"
            raise LLMRequestError("context_length_exceeded", status_code=400)
        if stage == "critic":
            src_section = user.split("Source:\n", 1)[1].split("\n\nDraft translation:\n", 1)[0]
            if src_section.strip() == "Introduction":
                return "精修绪论"
            return user.split("Draft translation:\n", 1)[1].strip()
        target_seg = user.split("\n\n")[-1].strip()
        if target_seg == "Introduction":
            return "初稿引言"
        if "First sentence" in target_seg:
            return "关于临床病理学的第一句话。"
        return "关于患者预后的第二句话。"

    with WorkbenchDB(tmp_path / "edge_suite.db") as db:
        UserOverrideStore(db).set_override(
            doc_id=doc.doc_id,
            block_id="b_title",
            target_lang="zh",
            translated_tagged_text="加粗人工标题",
            translated_spans=[
                InlineSpan(span_id="custom_bold", text="加粗人工标题", style=TextStyle(bold=True))
            ],
            user_locked=True,
        )
        cfg = AppConfig(
            source_lang="en",
            target_lang="zh",
            batch_size=2,
            max_concurrency=1,
            auto_glossary=False,
            enable_critic=True,
            critic_mode="all",
        )
        brain = TranslationBrain(db=db, config=cfg, llm_client=MockLLMClient(handler=handler))
        res = await brain.translate_document(doc)

        assert res.status == JobStatus.COMPLETED
        assert batch_attempts == 1  # b_h1 + b_p1 batch hit dup-marker fallback; b_p2 single
        assert doc.get_block("b_p1").translated_plain_text() == "关于临床病理学的第一句话。"
        assert doc.get_block("b_p2").translated_plain_text() == "关于患者预后的第二句话。"
        # Bold UserOverride on plain-text title has ZERO false EXTRA_TAG_ID errors!
        assert res.qa_report is not None
        assert res.qa_report.block_reports["b_title"].errors == []
        assert res.qa_report.tag_integrity_rate == 1.0
        # Critic heading refinement synced onto SectionNode.translated_title!
        assert doc.get_block("b_h1").translated_plain_text() == "精修绪论"
        assert doc.get_section("sec_1").translated_title == "精修绪论"

        # Verify non-auth batch error splits cleanly into single-unit fallback too
        doc_split = DocumentIR(
            doc_id="paper-split",
            metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
            blocks=[
                BlockNode(
                    block_id="s1",
                    block_type=BlockType.PARAGRAPH,
                    spans=[InlineSpan(span_id="k1", text="First sentence on clinical pathology.")],
                ),
                BlockNode(
                    block_id="s2",
                    block_type=BlockType.PARAGRAPH,
                    spans=[InlineSpan(span_id="k2", text="Second sentence on patient outcomes.")],
                ),
            ],
        )
        cfg_split = cfg.model_copy(update={"enable_critic": False, "use_tm_cache": False})
        brain_split = TranslationBrain(
            db=db, config=cfg_split, llm_client=MockLLMClient(handler=handler)
        )
        res_split = await brain_split.translate_document(doc_split)
        assert res_split.status == JobStatus.COMPLETED
        assert batch_attempts == 2  # Hit 400 on batch, recovered both blocks via single fallback!
        assert res_split.stage3_stats is not None
        assert res_split.stage3_stats.translated_blocks == 2
        assert res_split.stage3_stats.failed_blocks == 0

        # Verify 100% block failure marks job FAILED (never COMPLETED)
        doc_all_fail = DocumentIR(
            doc_id="paper-all-fail",
            metadata=DocumentMetadata(source_lang="en", target_lang="zh", track=TrackType.LATEX),
            blocks=[
                BlockNode(
                    block_id="f1",
                    block_type=BlockType.PARAGRAPH,
                    spans=[
                        InlineSpan(span_id="f1_1", text="Keep "),
                        InlineSpan(
                            span_id="f1_2",
                            kind=SpanKind.INLINE_MATH,
                            text="",
                            raw_source="$x$",
                        ),
                    ],
                )
            ],
        )
        brain_fail = TranslationBrain(
            db=db,
            config=cfg_split,
            llm_client=MockLLMClient(handler=lambda _m, _s: "broken without tag"),
        )
        res_fail = await brain_fail.translate_document(doc_all_fail, job_id="job-all-fail")
        assert res_fail.status == JobStatus.FAILED
        assert brain_fail.job_store.get_job("job-all-fail").status == JobStatus.FAILED

