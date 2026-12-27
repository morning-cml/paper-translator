"""Unit tests for multi-language guards (#15, #17) and layered rule-based QA (#21, #24)."""

from __future__ import annotations

import pytest

from app.brain.languages import (
    detect_language,
    is_translated,
    length_band,
    looks_like,
    should_translate_text,
)
from app.brain.quality import (
    check_translation,
    chinese_numeral_forms,
    find_missing_numbers,
    has_meta_discourse_prefix,
)
from app.ir import InlineSpan, SpanKind, TextStyle, serialize_spans_to_tagged_text


def test_zh_to_ja_never_skipped_and_requires_kana_on_prose() -> None:
    """V1 P0 regression #17: pure Chinese text must NEVER be misclassified as Japanese."""
    zh_prose = "基于深度学习的医学图像分割方法显著提升了临床诊断准确率。"
    ja_prose = "深層学習に基づく医用画像セグメンテーション手法は診断精度を大幅に向上させた。"

    # looks_like: Japanese MUST have Kana; pure Chinese returns False
    assert looks_like(zh_prose, "ja") is False
    assert looks_like(ja_prose, "ja") is True
    assert looks_like(zh_prose, "zh") is True
    assert looks_like(ja_prose, "zh") is False

    # should_translate_text: both explicit zh->ja and auto->ja translate pure Chinese!
    assert should_translate_text(zh_prose, source_lang="zh", target_lang="ja") is True
    assert should_translate_text(zh_prose, source_lang="auto", target_lang="ja") is True
    assert should_translate_text(ja_prose, source_lang="auto", target_lang="ja") is False
    # Explicit source != target NEVER skips by script similarity
    assert should_translate_text("neural network model", source_lang="en", target_lang="fr") is True
    assert (
        should_translate_text("neural network model", source_lang="en", target_lang="en") is False
    )

    # V1 #15: 2-character Chinese section headings MUST still be translated!
    for heading in ("摘要", "引言", "方法", "实验", "结论", "致谢"):
        assert should_translate_text(heading, source_lang="zh", target_lang="en") is True
        assert should_translate_text(heading, source_lang="zh", target_lang="ja") is True

    # Pure formula/number tags are NOT sent for translation
    assert should_translate_text('<m id="1"/>', source_lang="en", target_lang="zh") is False
    assert should_translate_text("2025.04", source_lang="en", target_lang="zh") is False
    # Unescaped entity `&lt;` must not trick letter counting!
    assert should_translate_text("&lt; 0.05", source_lang="en", target_lang="zh") is False

    # is_translated: zh -> ja rejects untouched or Chinese-only paraphrase; accepts Kana output
    assert is_translated(zh_prose, zh_prose, target_lang="ja", source_lang="zh") is False
    assert (
        is_translated(
            zh_prose,
            "使用深度学习的医学图像分割技术大幅提高了诊断准确率。",
            target_lang="ja",
            source_lang="zh",
        )
        is False
    )
    assert is_translated(zh_prose, ja_prose, target_lang="ja", source_lang="zh") is True
    # Short <= 6 CJK heading can be valid Kanji-only translation
    assert is_translated("引言", "序論", target_lang="ja", source_lang="zh") is True
    # Punctuation-only echo must be rejected even on short headings
    assert is_translated("实验结果", "实验结果。", target_lang="ja", source_lang="zh") is False
    # English prose with 1 appended Han char must NOT pass as translated Chinese
    en_long = "We evaluate our proposed transformer architecture on twelve standard benchmarks."
    assert (
        is_translated(
            en_long,
            en_long[:-1] + "（新）.",
            target_lang="zh",
            source_lang="en",
        )
        is False
    )


def test_mixed_script_quotes_not_misdetected_or_skipped_in_auto_mode() -> None:
    """English/Chinese prose quoting a single foreign word must not skip in `auto` mode."""
    en_with_ja = (
        "In Japanese linguistics, the particle は marks the topic of a sentence "
        "in formal academic writing."
    )
    assert detect_language(en_with_ja) == "en"
    assert looks_like(en_with_ja, "ja") is False
    assert should_translate_text(en_with_ja, source_lang="auto", target_lang="ja") is True

    en_with_ko = (
        "This study examines how Korean therapists apply 한 (han) during music therapy sessions."
    )
    assert detect_language(en_with_ko) == "en"
    assert looks_like(en_with_ko, "ko") is False
    assert should_translate_text(en_with_ko, source_lang="auto", target_lang="ko") is True

    zh_with_no = "本文比较了中文与日语助词「の」在句法结构中的差异与语言迁移现象。"
    assert detect_language(zh_with_no) == "zh"
    assert looks_like(zh_with_no, "ja") is False
    assert should_translate_text(zh_with_no, source_lang="auto", target_lang="ja") is True


def test_multilanguage_script_checks_and_detection() -> None:
    assert detect_language("We propose a transformer architecture for NLP.") == "en"
    assert detect_language("本文提出了一种基于自注意力机制的神经网络模型。") == "zh"
    assert detect_language("本研究では新しい深層学習手法を提案する。") == "ja"
    assert detect_language("본 연구에서는 새로운 신경망 아키텍처를 제안합니다.") == "ko"
    assert detect_language("В данной работе предложен новый метод обучения.") == "ru"
    assert detect_language("Nous présentons une nouvelle méthode pour les modèles.") == "fr"

    assert is_translated("We train a model.", "우리는 모델을 학습합니다.", "ko", "en") is True
    assert is_translated("We train a model.", "We train a model.", "ko", "en") is False
    assert is_translated("We train a model.", "Мы обучаем модель.", "ru", "en") is True
    assert is_translated("Neural network", "Réseau de neurones", "fr", "en") is True
    assert is_translated("Neural network", "Neural network", "fr", "en") is False
    # ja -> zh must reject untranslated Japanese Hiragana remaining in Chinese output
    assert (
        is_translated(
            "深層学習を用いた手法を提案します。",
            "深層学習を用いた手法を提案します。",
            "zh",
            "ja",
        )
        is False
    )
    assert (
        is_translated(
            "深層学習を用いた手法を提案します。",
            "本文提出了一种基于深度学习的方法。",
            "zh",
            "ja",
        )
        is True
    )


def test_direction_aware_length_bands() -> None:
    """V1 regression #21: length bands adapt to translation direction."""
    assert length_band("en", "zh") == (0.12, 1.6)
    assert length_band("zh", "en") == (0.5, 8.0)
    assert length_band("zh", "ja") == (0.3, 3.5)
    assert length_band("en", "fr") == (0.3, 3.5)

    # zh -> en legitimately expands 4x in character count without false too_long error!
    zh_src = (
        "本文提出了一种用于长序列建模的高效稀疏注意力机制，"
        "并在多项基准数据集上进行了系统评估。"
    )
    en_tgt = (
        "In this paper, we propose an efficient sparse attention mechanism specifically designed "
        "for long-sequence modeling, and we systematically evaluate its empirical performance "
        "across multiple standard benchmark datasets."
    )
    report_zh_en = check_translation(zh_src, en_tgt, source_lang="zh", target_lang="en")
    assert report_zh_en.passed is True

    # en -> zh severely truncated triggers too_short
    en_long = (
        "We conduct extensive ablation experiments across twelve benchmark datasets covering "
        "natural language understanding, machine translation, and code generation tasks."
    )
    report_short = check_translation(en_long, "我们做了实验。", source_lang="en", target_lang="zh")
    assert not report_short.passed
    assert any(i.code == "too_short" for i in report_short.errors)


def test_number_preservation_small_number_and_chinese_numeral_exemptions() -> None:
    """V1 regression #21: exempt 0-9 small numbers; support Chinese numerals & comma grouping."""
    # Small numbers 1-9 exempted (study 2 -> 实验二, 3 groups -> 三组)
    assert (
        find_missing_numbers(
            "In study 2 we evaluated 3 groups over 5 weeks.",
            "在实验二中我们对三组受试者进行了五周的评估。",
            target_lang="zh",
        )
        == []
    )
    # Chinese numerals accepted for target='zh' (20 -> 二十 / 二〇, 200 -> 两百, 2025 -> 二〇二五)
    assert "二十" in chinese_numeral_forms("20")
    assert "二〇" in chinese_numeral_forms("20")
    assert "两百" in chinese_numeral_forms("200")
    assert (
        find_missing_numbers(
            "Over 20 participants and 200 trials in 2025 achieved 1,024 samples and 10000 steps.",
            "在二〇二五年共二十名受试者完成了两百次试验，获得1,024个样本并训练了10,000步。",
            target_lang="zh",
        )
        == []
    )
    assert "两万" in chinese_numeral_forms("20000")
    # Missing decimal or >=10 number IS caught
    missing = find_missing_numbers(
        "The model achieved 94.6% accuracy across 128 GPUs (p < 0.05).",
        "该模型在多块GPU上取得了较高准确率。",
        target_lang="zh",
    )
    assert set(missing) == {"94.6", "128", "0.05"}


@pytest.mark.parametrize(
    "normal_sentence",
    [
        "以下是本文提出的三项核心贡献。",
        "以下是神经机器翻译系统的主要架构。",
        "这是因为梯度消失导致深层网络难以收敛。",
        "当然，该方法在极低资源场景下仍存在一定局限。",
        "当然，以下是本文提出的三种方案。",
        "好的，让我们开始下一轮音乐治疗。",
        "Here is a summary of our experimental protocol.",
        "Here is how the multi-head attention layer computes keys and values.",
        "This is because the learning rate schedule decays linearly.",
    ],
)
def test_meta_discourse_zero_false_positives_on_normal_academic_starters(
    normal_sentence: str,
) -> None:
    """V1 regression #21: normal starters must NOT trigger meta_prefix."""
    assert has_meta_discourse_prefix(normal_sentence) is False


@pytest.mark.parametrize(
    "meta_sentence",
    [
        "以下是译文：本文提出了一种新方法。",
        "下面是上述段落的中文翻译：本文提出了一种新方法。",
        "翻译如下：我们评估了模型。",
        "译文如下：我们评估了模型。",
        "译文：本文提出了一种新方法。",
        "翻译：本文提出了一种新方法。",
        "好的，这是翻译结果。",
        "当然，以下是这段文字的译文。",
        "Translation: We propose a new architecture.",
        "Here is the translation: We propose a new architecture.",
        "Here's your English translation: We propose a new architecture.",
        "Sure, here is the translated text: We propose a new architecture.",
    ],
)
def test_meta_discourse_detects_actual_llm_preambles(meta_sentence: str) -> None:
    assert has_meta_discourse_prefix(meta_sentence) is True


def test_qa_detects_repetition_inline_tag_corruption_and_glossary_warning() -> None:
    spans = [
        InlineSpan(span_id="s1", text="We evaluate "),
        InlineSpan(span_id="s2", text="productive failure", style=TextStyle(italic=True)),
        InlineSpan(span_id="s3", kind=SpanKind.CITE_ANCHOR, text="[12]"),
        InlineSpan(span_id="s4", text=" with "),
        InlineSpan(span_id="s5", kind=SpanKind.INLINE_MATH, text="", raw_source="$x_i$"),
        InlineSpan(span_id="s6", text="."),
    ]
    payload = serialize_spans_to_tagged_text(spans)

    # Clean translation with glossary match passes
    good_tgt = '我们评估了<i id="1">生成性失败</i><cite id="2">[12]</cite>与<m id="3"/>。'
    ok_report = check_translation(
        payload.tagged_text,
        good_tgt,
        source_lang="en",
        target_lang="zh",
        tag_map=payload.tag_map,
        matched_glossary_terms=[("productive failure", "生成性失败")],
    )
    assert ok_report.passed is True
    assert ok_report.warnings == []

    # Broken tag (missing <m id="3"/> and altered cite) fails Layer 1
    bad_tag_tgt = '我们评估了<i id="1">生成性失败</i><cite id="2">[99]</cite>。'
    bad_tag_report = check_translation(
        payload.tagged_text,
        bad_tag_tgt,
        source_lang="en",
        target_lang="zh",
        tag_map=payload.tag_map,
    )
    assert bad_tag_report.passed is False
    codes = {i.code for i in bad_tag_report.errors}
    assert "inline_tag:MISSING_TAG_ID" in codes
    assert "inline_tag:PROTECTED_TEXT_MODIFIED" in codes

    # Glossary mismatch emits warning (still passes error gate)
    warn_tgt = '我们评估了<i id="1">有效失败</i><cite id="2">[12]</cite>与<m id="3"/>。'
    warn_report = check_translation(
        payload.tagged_text,
        warn_tgt,
        source_lang="en",
        target_lang="zh",
        tag_map=payload.tag_map,
        matched_glossary_terms=[("productive failure", "生成性失败")],
    )
    assert warn_report.passed is True
    assert any(w.code == "glossary_mismatch" for w in warn_report.warnings)

    # Degenerate repetition loop caught (both CJK and Latin), while parallel English clauses pass
    rep_tgt = "神经网络模型在实验中表现优异。" * 5
    rep_report = check_translation(
        "The neural network model performs well in experiments.",
        rep_tgt,
        source_lang="en",
        target_lang="zh",
    )
    assert rep_report.passed is False
    assert any(e.code == "repetition" for e in rep_report.errors)

    parallel_en = (
        "Section 1 introduces X; Section 2 introduces Y; "
        "Section 3 introduces Z; Section 4 introduces W."
    )
    parallel_report = check_translation(
        "第一节介绍X；第二节介绍Y；第三节介绍Z；第四节介绍W。",
        parallel_en,
        source_lang="zh",
        target_lang="en",
    )
    assert parallel_report.passed is True

    en_rep_report = check_translation(
        "本文提出的模型在多个基准测试上取得了优异表现。",
        "The proposed model achieves strong accuracy on benchmarks. " * 5,
        source_lang="zh",
        target_lang="en",
    )
    assert en_rep_report.passed is False
    assert any(e.code == "repetition" for e in en_rep_report.errors)
