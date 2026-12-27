"""Layered rule-based translation quality assurance (#17, #21, #24).

Checks performed with zero LLM calls:
1. Inline semantic tag contract validation (if `InlineTagMap` provided).
2. Empty output & target-script / untranslated echo verification (guards `zh -> ja` Kana).
3. Direction-aware length anomaly bands (`en -> zh`: 0.12-1.6, `zh -> en`: 0.5-8.0, etc.).
4. Number preservation (exempts small 0-9 integers; supports Chinese numerals when target='zh';
   normalizes thousands separators).
5. Precise LLM meta-discourse detection (zero false positives on normal academic starters like
   '以下是...', '这是因为...', '当然，...', 'Here is...').
6. Degenerate repetition detection.
7. Optional terminology adherence check (warning severity, feeds Stage 4 Critic).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.ir.inline_tags import InlineTagMap, parse_and_validate_tagged_text

from .languages import (
    LANGUAGE_BY_CODE,
    is_translated,
    length_band,
    normalize_lang_code,
    should_translate_text,
    strip_protocol_tags,
)

# Matches numbers including comma thousands separators (e.g. 1,024 or 3.14 or 42)
_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

# Precise meta-discourse matcher (#21):
# Explicitly avoids matching normal academic prose starters like:
#   - "以下是本文的贡献..." ("The following are our contributions...")
#   - "这是因为..." ("This is because...")
#   - "当然，该方法..." ("Of course, this method...")
#   - "Here is a summary..."
_MT_DOMAIN_SUFFIX = (
    r"(?!系统|模型|任务|方法|质量|精度|评估|基准|数据|语料|研究|技术|引擎|工具|框架|"
    r"性能|效果|指标|实验|过程|问题|挑战|策略)"
)

_META_PREFIX_RE = re.compile(
    r"^\s*(?:"
    rf"(?:以下|下面|这)是.{{0,15}}?(?:译文|翻译){_MT_DOMAIN_SUFFIX}"
    r"|翻译如下\s*[:：]?"
    r"|译文如下\s*[:：]?"
    r"|(?:中文|英文|日文|韩文)?(?:翻译|译文)\s*[:：]"
    rf"|好的\s*[，,！!]\s*.{{0,12}}?(?:译文|翻译){_MT_DOMAIN_SUFFIX}"
    rf"|当然\s*[，,！!]\s*(?:(?:以下|下面|这)是.{{0,15}}?(?:译文|翻译)|(?:译文|翻译)){_MT_DOMAIN_SUFFIX}"
    r"|以下は.{0,12}?翻訳"
    r"|翻訳\s*[:：]"
    r"|(?:Sure|Certainly)\s*[,!]\s*here(?:'s| is)\s+(?:the\s+|your\s+|my\s+)?"
    r"(?:\w+\s+){0,2}translat(?:ion|ed)"
    r"|Here(?:'s| is)\s+(?:the\s+|your\s+|my\s+)?(?:\w+\s+){0,2}translat(?:ion|ed\s+text)"
    r"|Translat(?:ion|ed\s+text)\s*[:：]"
    r")",
    re.IGNORECASE,
)

_CN_DIGIT_VARIANTS: dict[str, tuple[str, ...]] = {
    "0": ("〇", "零"),
    "1": ("一", "壹"),
    "2": ("二", "两", "贰"),
    "3": ("三", "叁"),
    "4": ("四", "肆"),
    "5": ("五", "伍"),
    "6": ("六", "陆"),
    "7": ("七", "柒"),
    "8": ("八", "捌"),
    "9": ("九", "玖"),
}
_CN_UNITS = "零一二三四五六七八九"

REPEAT_WINDOW = 12
REPEAT_WINDOW_LATIN = 22
REPEAT_THRESHOLD = 4


class QualityIssue(BaseModel):
    """Structured QA issue reported by local layered validators."""

    code: str
    severity: Literal["error", "warning"] = "error"
    message: str
    remediation: str = ""


class QualityReport(BaseModel):
    """Aggregated quality check result for a single translated block."""

    passed: bool
    issues: list[QualityIssue] = Field(default_factory=list)
    score: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def errors(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def error_descriptions(self) -> list[str]:
        return [i.remediation or i.message for i in self.errors]

    def warning_descriptions(self) -> list[str]:
        return [i.remediation or i.message for i in self.warnings]


def chinese_numeral_forms(num_str: str) -> set[str]:
    """Generate common Chinese numeral renderings for an integer/decimal string (#21)."""
    clean = num_str.replace(",", "")
    forms: set[str] = set()

    # Digit-by-digit forms (e.g., 20 -> 二〇 / 二零, 2025 -> 二〇二五 / 二零二五)
    zero_variant_a = "".join(_CN_DIGIT_VARIANTS.get(c, (c,))[0] for c in clean)
    zero_variant_b = "".join(
        (_CN_DIGIT_VARIANTS[c][1] if c == "0" else _CN_DIGIT_VARIANTS.get(c, (c,))[0])
        for c in clean
    )
    forms.add(zero_variant_a)
    forms.add(zero_variant_b)

    if "." in clean:
        return forms

    try:
        value = int(clean)
    except ValueError:
        return forms

    if 10 <= value <= 99:
        tens, ones = divmod(value, 10)
        prefix = "十" if tens == 1 else f"{_CN_UNITS[tens]}十"
        forms.add(prefix + (_CN_UNITS[ones] if ones else ""))
        if tens == 1:
            forms.add("一十" + (_CN_UNITS[ones] if ones else ""))
    elif 100 <= value <= 999 and value % 100 == 0:
        h = value // 100
        forms.add(f"{_CN_UNITS[h]}百")
        if h == 2:
            forms.add("两百")
    elif 1000 <= value <= 9999 and value % 1000 == 0:
        th = value // 1000
        forms.add(f"{_CN_UNITS[th]}千")
        if th == 2:
            forms.add("两千")
    elif 10000 <= value <= 90000 and value % 10000 == 0:
        w = value // 10000
        forms.add(f"{_CN_UNITS[w]}万")
        if w == 2:
            forms.add("两万")

    forms.discard("")
    return forms


def find_missing_numbers(
    src_plain: str,
    tgt_plain: str,
    *,
    target_lang: str,
) -> list[str]:
    """Identify significant (>= 10 or decimal) source numbers absent from translation (#21).

    Single-digit integers (0-9) are explicitly exempted because academic prose routinely
    renders them as words ('study 2' -> '实验二', 'three layers' -> '3层').
    """
    tgt_code = normalize_lang_code(target_lang, allow_auto=False)
    tgt_nocomma = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", tgt_plain)

    missing: list[str] = []
    seen: set[str] = set()
    for raw_num in _NUMBER_RE.findall(src_plain):
        norm = raw_num.replace(",", "")
        # Exempt small single-digit integers (0..9)
        if "." not in norm and len(norm.lstrip("0")) <= 1:
            continue
        if norm in seen:
            continue
        seen.add(norm)

        if raw_num in tgt_plain or norm in tgt_nocomma:
            continue
        if tgt_code == "zh" and any(form in tgt_plain for form in chinese_numeral_forms(norm)):
            continue
        missing.append(raw_num)
    return missing


def max_substring_repetition(text: str, window: int = REPEAT_WINDOW) -> int:
    """Count highest frequency of any sliding substring of length `window`."""
    compact = " ".join(text.split())
    if len(compact) < window * 2:
        return 0
    counts = Counter(compact[i : i + window] for i in range(len(compact) - window + 1))
    return max(counts.values()) if counts else 0


def has_meta_discourse_prefix(text: str) -> bool:
    """Detect explicit LLM translation preamble chatter without flagging normal prose."""
    return bool(_META_PREFIX_RE.match(text or ""))


def check_translation(
    src_tagged: str,
    tgt_tagged: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
    tag_map: InlineTagMap | None = None,
    strict_protected_text: bool = True,
    matched_glossary_terms: Sequence[tuple[str, str]] | None = None,
) -> QualityReport:
    """Run layered local QA checks on a single translated segment."""
    issues: list[QualityIssue] = []

    # Layer 1: Inline tag contract integrity
    if tag_map is not None:
        tag_result = parse_and_validate_tagged_text(
            tgt_tagged or "",
            tag_map,
            strict_protected_text=strict_protected_text,
        )
        for tag_issue in tag_result.issues:
            issues.append(
                QualityIssue(
                    code=f"inline_tag:{tag_issue.code}",
                    severity="error",
                    message=tag_issue.message,
                    remediation=f"Fix inline tag error ({tag_issue.code}): {tag_issue.message}",
                )
            )

    src_plain = strip_protocol_tags(src_tagged or "", drop_protected_content=True).strip()
    tgt_plain = strip_protocol_tags(tgt_tagged or "", drop_protected_content=True).strip()

    # Layer 2: Empty & target-script / untranslated echo check (#17)
    if not tgt_plain:
        if src_plain:
            issues.append(
                QualityIssue(
                    code="empty",
                    severity="error",
                    message="Translation output is empty.",
                    remediation="Produce a complete translation; output cannot be empty.",
                )
            )
            return QualityReport(passed=False, issues=issues, score=0.0)
        # Both source and target had only protected atomic spans (e.g., formula-only block)
        passed = not any(i.severity == "error" for i in issues)
        return QualityReport(passed=passed, issues=issues, score=1.0 if passed else 0.0)

    if should_translate_text(
        src_plain,
        source_lang=source_lang,
        target_lang=target_lang,
    ) and not is_translated(
        src_plain,
        tgt_plain,
        target_lang=target_lang,
        source_lang=source_lang,
    ):
        issues.append(
            QualityIssue(
                code="untranslated_or_wrong_script",
                severity="error",
                message=(
                    f"Output does not appear translated into {target_lang!r} "
                    f"(either echoed source or wrong target script)."
                ),
                remediation=(
                    f"Translate the entire segment genuinely into {target_lang!r}; "
                    f"do not echo the source text or leave it in the source language."
                ),
            )
        )

    # Layer 3: Direction-aware length anomaly bands (#21)
    band = length_band(source_lang, target_lang)
    if band is not None and src_plain:
        lo, hi = band
        src_code = normalize_lang_code(source_lang, allow_auto=True)
        src_spec = LANGUAGE_BY_CODE.get(src_code)
        src_compresses = bool(src_spec and src_spec.compresses)
        min_short_len = 30 if src_compresses else 80
        min_long_len = 20 if src_compresses else 40
        ratio = len(tgt_plain) / len(src_plain)
        if len(src_plain) > min_short_len and ratio < lo:
            issues.append(
                QualityIssue(
                    code="too_short",
                    severity="error",
                    message=(
                        f"Translation length ratio {ratio:.2f} is below lower bound {lo:.2f} "
                        f"(likely truncated or omitted content)."
                    ),
                    remediation=(
                        f"The translation is too short ({ratio:.0%} of source length). "
                        f"Translate all source sentences completely without omissions."
                    ),
                )
            )
        if len(src_plain) > min_long_len and ratio > hi:
            issues.append(
                QualityIssue(
                    code="too_long",
                    severity="error",
                    message=(
                        f"Translation length ratio {ratio:.2f} exceeds upper bound {hi:.2f} "
                        f"(likely hallucinated commentary or repetition)."
                    ),
                    remediation=(
                        f"The translation is abnormally long ({ratio:.0%} of source length). "
                        f"Output only a concise, faithful translation with no extra commentary."
                    ),
                )
            )

    # Layer 4: Number preservation (#21)
    missing_nums = find_missing_numbers(src_plain, tgt_plain, target_lang=target_lang)
    if missing_nums:
        sample = ", ".join(missing_nums[:8])
        issues.append(
            QualityIssue(
                code="missing_numbers",
                severity="error",
                message=f"Significant source numbers missing in translation: {sample}.",
                remediation=f"Preserve these exact source numbers in the translation: {sample}.",
            )
        )

    # Layer 5: Precise meta-discourse prefix check (#21)
    if has_meta_discourse_prefix(tgt_plain):
        issues.append(
            QualityIssue(
                code="meta_prefix",
                severity="error",
                message="Translation starts with LLM meta-discourse preamble.",
                remediation=(
                    "Remove meta-discourse prefixes like 'Here is the translation:' or "
                    "'以下是译文：' and output only the translated text."
                ),
            )
        )

    # Layer 6: Repetition / degeneration detection (#21)
    tgt_spec = LANGUAGE_BY_CODE.get(normalize_lang_code(target_lang, allow_auto=False))
    rep_window = (
        REPEAT_WINDOW if (tgt_spec is not None and tgt_spec.compresses) else REPEAT_WINDOW_LATIN
    )
    if max_substring_repetition(tgt_plain, window=rep_window) >= REPEAT_THRESHOLD:
        issues.append(
            QualityIssue(
                code="repetition",
                severity="error",
                message="Translation contains repetitive degenerate substring loops.",
                remediation="Re-translate cleanly without repeating phrases or sentences.",
            )
        )

    # Layer 7: Glossary consistency (warning severity -> feeds Critic & QA metrics)
    if matched_glossary_terms:
        tgt_folded = tgt_plain.casefold()
        for src_term, expected_tgt in matched_glossary_terms:
            exp = expected_tgt.strip()
            if exp and exp.casefold() not in tgt_folded:
                issues.append(
                    QualityIssue(
                        code="glossary_mismatch",
                        severity="warning",
                        message=(
                            f"Glossary term {src_term!r} expected target {exp!r}, "
                            f"not found verbatim in translation."
                        ),
                        remediation=f"Use glossary translation {exp!r} for {src_term!r}.",
                    )
                )

    error_count = sum(1 for i in issues if i.severity == "error")
    warn_count = sum(1 for i in issues if i.severity == "warning")
    passed = error_count == 0
    score = max(0.0, round(1.0 - 0.35 * error_count - 0.08 * warn_count, 4))
    return QualityReport(passed=passed, issues=issues, score=score)
