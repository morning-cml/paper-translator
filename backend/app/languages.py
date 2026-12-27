"""Multi-language registry, script detection, and translation direction guards.

Zero internal dependencies so `app.config`, `app.db`, and `app.brain` form a strictly
acyclic dependency DAG.

Addresses v1 regressions:
- #17 (`zh -> ja` skipped or wrongly accepted): separates `looks_like` (requires Kana
  for Japanese so pure Chinese is never skipped), explicit `source_lang != target_lang`
  never skips by script similarity, and `is_translated` enforces Kana presence on
  Chinese-to-Japanese prose.
- #21 (direction-aware length anomaly bands): Latin->CJK compression vs CJK->Latin
  expansion vs same-class pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Protocol tags emitted by `backend/app/ir/inline_tags.py`
_PROTECTED_PAIRED_TAG_RE = re.compile(
    r"<(?P<tag>cite|fn|cmd)\b[^>]*>.*?</(?P=tag)\s*>",
    re.DOTALL,
)
_SELF_CLOSING_TAG_RE = re.compile(r"<(?:b|i|code|sup|sub|s|link|cite|fn|m|cmd)\b[^>]*/\s*>")
_WRAPPER_TAG_RE = re.compile(r"</?(?:b|i|code|sup|sub|s|link|cite|fn|m|cmd)\b[^>]*>")
_ENTITY_UNESCAPE_RE = re.compile(r"&(amp|lt|gt|quot|apos);")
_ENTITY_MAP = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
}

# Language code normalization aliases (includes legacy Chinese UI names & BCP-47 tags)
_LANG_ALIASES: dict[str, str] = {
    "auto": "auto",
    "自动": "auto",
    "自动检测": "auto",
    "zh": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "zh-hans": "zh",
    "zh_hans": "zh",
    "zh-tw": "zh",
    "zh_tw": "zh",
    "zh-hant": "zh",
    "中文": "zh",
    "简体中文": "zh",
    "汉语": "zh",
    "chinese": "zh",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "en_us": "en",
    "en_gb": "en",
    "英文": "en",
    "英语": "en",
    "english": "en",
    "ja": "ja",
    "jp": "ja",
    "ja-jp": "ja",
    "日文": "ja",
    "日语": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "ko-kr": "ko",
    "韩文": "ko",
    "韩语": "ko",
    "korean": "ko",
    "de": "de",
    "de-de": "de",
    "德文": "de",
    "德语": "de",
    "german": "de",
    "fr": "fr",
    "fr-fr": "fr",
    "法文": "fr",
    "法语": "fr",
    "french": "fr",
    "es": "es",
    "es-es": "es",
    "西班牙文": "es",
    "西班牙语": "es",
    "spanish": "es",
    "ru": "ru",
    "ru-ru": "ru",
    "俄文": "ru",
    "俄语": "ru",
    "russian": "ru",
    "pt": "pt",
    "pt-br": "pt",
    "pt-pt": "pt",
    "葡萄牙文": "pt",
    "葡萄牙语": "pt",
    "portuguese": "pt",
    "it": "it",
    "it-it": "it",
    "意大利文": "it",
    "意大利语": "it",
    "italian": "it",
}

# Lightweight stopword sets for European language disambiguation
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {"the", "and", "that", "with", "for", "from", "this", "which", "these", "their", "our"}
    ),
    "de": frozenset(
        {"der", "die", "das", "und", "mit", "für", "von", "eine", "einer", "nicht", "werden"}
    ),
    "fr": frozenset(
        {"les", "des", "dans", "pour", "avec", "une", "nous", "cette", "sont", "sur", "par"}
    ),
    "es": frozenset(
        {"los", "las", "para", "con", "una", "como", "este", "esta", "entre", "sobre", "más"}
    ),
    "pt": frozenset(
        {"dos", "das", "para", "com", "uma", "como", "pelo", "pela", "entre", "sobre", "não"}
    ),
    "it": frozenset(
        {"degli", "delle", "della", "nella", "questo", "questa", "sono", "anche", "come", "tra"}
    ),
}
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_CYRILLIC_WORD_RE = re.compile(r"[\u0400-\u04FF]+")
_ZH_SENTENCE_PUNCT_RE = re.compile(r"[。，；！？]")


@dataclass(frozen=True)
class LanguageSpec:
    """Metadata and typography behavior for a supported language."""

    code: str
    display_name: str
    english_name: str
    prompt_name: str
    compresses: bool
    distinct_script: bool
    uses_pangu: bool


SUPPORTED_LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec("zh", "中文", "Simplified Chinese", "简体中文", True, True, True),
    LanguageSpec("en", "英语", "English", "English", False, False, False),
    LanguageSpec("ja", "日语", "Japanese", "日本語 (Japanese)", True, True, False),
    LanguageSpec("ko", "韩语", "Korean", "한국어 (Korean)", False, True, False),
    LanguageSpec("de", "德语", "German", "Deutsch (German)", False, False, False),
    LanguageSpec("fr", "法语", "French", "Français (French)", False, False, False),
    LanguageSpec("es", "西班牙语", "Spanish", "Español (Spanish)", False, False, False),
    LanguageSpec("ru", "俄语", "Russian", "Русский (Russian)", False, True, False),
    LanguageSpec("pt", "葡萄牙语", "Portuguese", "Português (Portuguese)", False, False, False),
    LanguageSpec("it", "意大利语", "Italian", "Italiano (Italian)", False, False, False),
)

LANGUAGE_BY_CODE: dict[str, LanguageSpec] = {lang.code: lang for lang in SUPPORTED_LANGUAGES}


def normalize_lang_code(code: str | None, *, allow_auto: bool = True) -> str:
    """Normalize language aliases (BCP-47 / legacy Chinese names) into short codes."""
    if not code or not code.strip():
        return "auto" if allow_auto else "en"
    raw = code.strip()
    lowered = raw.lower()
    mapped = _LANG_ALIASES.get(raw) or _LANG_ALIASES.get(lowered)
    if mapped is not None:
        if mapped == "auto" and not allow_auto:
            raise ValueError("Language code cannot be 'auto' in this context.")
        return mapped
    primary = re.split(r"[-_]", lowered, maxsplit=1)[0]
    mapped = _LANG_ALIASES.get(primary)
    if mapped is not None:
        if mapped == "auto" and not allow_auto:
            raise ValueError("Language code cannot be 'auto' in this context.")
        return mapped
    return primary


def target_prompt_name(code: str) -> str:
    spec = LANGUAGE_BY_CODE.get(normalize_lang_code(code, allow_auto=False))
    return spec.prompt_name if spec is not None else code


def source_prompt_name(code: str) -> str:
    norm = normalize_lang_code(code, allow_auto=True)
    if norm == "auto":
        return "source language"
    spec = LANGUAGE_BY_CODE.get(norm)
    return spec.english_name if spec is not None else norm


def strip_protocol_tags(text: str, *, drop_protected_content: bool = True) -> str:
    """Strip inline protocol XML tags for script/length/QA inspection.

    Protected atomic tags (`<m .../>`, `<cite>...</cite>`, `<fn>...</fn>`, `<cmd>...</cmd>`)
    can have their inner content dropped so citations and math don't skew QA heuristics.
    """
    if not text:
        return ""
    cleaned = text
    if drop_protected_content:
        cleaned = _PROTECTED_PAIRED_TAG_RE.sub(" ", cleaned)
    cleaned = _SELF_CLOSING_TAG_RE.sub(" ", cleaned)
    cleaned = _WRAPPER_TAG_RE.sub("", cleaned)
    cleaned = _ENTITY_UNESCAPE_RE.sub(lambda m: _ENTITY_MAP[m.group(1)], cleaned)
    return cleaned


def _in_ranges(ch: str, *ranges: tuple[int, int]) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in ranges)


def count_han(text: str) -> int:
    return sum(
        1
        for ch in text
        if _in_ranges(ch, (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))
    )


def count_hiragana(text: str) -> int:
    return sum(1 for ch in text if _in_ranges(ch, (0x3040, 0x309F)))


def count_kana(text: str) -> int:
    return sum(1 for ch in text if _in_ranges(ch, (0x3040, 0x30FF), (0xFF66, 0xFF9D)))


def count_hangul(text: str) -> int:
    return sum(
        1
        for ch in text
        if _in_ranges(ch, (0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F))
    )


def count_cyrillic(text: str) -> int:
    return sum(1 for ch in text if _in_ranges(ch, (0x0400, 0x04FF)))


def count_latin(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha() and ord(ch) < 0x0250)


def count_latin_words(text: str) -> int:
    return len(_LATIN_WORD_RE.findall(text))


def count_cyrillic_words(text: str) -> int:
    return len(_CYRILLIC_WORD_RE.findall(text))


def _has_significant_kana(kana: int, han: int) -> bool:
    """Require meaningful Kana evidence so Chinese quoting a single 'の' is not Japanese."""
    return kana > 0 and (kana >= 2 or kana / max(1, kana + han) >= 0.08)


def has_han(text: str) -> bool:
    return count_han(text) > 0


def has_kana(text: str) -> bool:
    return count_kana(text) > 0


def has_hangul(text: str) -> bool:
    return count_hangul(text) > 0


def has_cyrillic(text: str) -> bool:
    return count_cyrillic(text) > 0


def has_latin(text: str) -> bool:
    return count_latin(text) > 0


def _norm_compare(text: str) -> str:
    alnum = "".join(ch for ch in text if ch.isalnum()).casefold()
    return alnum if alnum else "".join(text.split()).casefold()


def detect_language(text: str) -> str:
    """Fast deterministic local language detection for profiling and auto-source mode."""
    plain = strip_protocol_tags(text or "", drop_protected_content=True)
    if not plain.strip():
        return "en"

    kana = count_kana(plain)
    hangul = count_hangul(plain)
    cyrillic = count_cyrillic(plain)
    han = count_han(plain)
    latin = count_latin(plain)
    latin_words = count_latin_words(plain)
    cyrillic_words = count_cyrillic_words(plain)

    if _has_significant_kana(kana, han) and (kana + han) >= max(
        hangul, cyrillic_words, latin_words
    ):
        return "ja"
    if hangul > 0 and hangul >= max(han, cyrillic_words, latin_words):
        return "ko"
    if cyrillic > 0 and cyrillic_words >= max(han, latin_words):
        return "ru"
    if han > 0 and han >= max(1, latin_words):
        return "zh"

    if latin > 0:
        words = [w.lower() for w in _LATIN_WORD_RE.findall(plain)]
        if words:
            scores = {
                lang: sum(1 for w in words if w in stops)
                for lang, stops in _LATIN_STOPWORDS.items()
            }
            best_lang, best_score = max(
                scores.items(),
                key=lambda kv: (kv[1], kv[0] == "en"),
            )
            if best_score > 0:
                return best_lang
        return "en"

    return "en"


def looks_like(text: str, lang_code: str) -> bool:
    """Whether `text` already appears to be written in `lang_code` (source filtering).

    Crucial #17 invariant:
    - `ja` REQUIRES Japanese Kana so pure Chinese Han text is NEVER misclassified as Japanese.
    - All distinct-script checks require target script dominance over Latin words so English
      or Chinese prose citing a single foreign word is never skipped in `auto` mode.
    """
    plain = strip_protocol_tags(text or "", drop_protected_content=True).strip()
    if not plain:
        return False

    code = normalize_lang_code(lang_code, allow_auto=False)
    han = count_han(plain)
    kana = count_kana(plain)
    hangul = count_hangul(plain)
    cyrillic = count_cyrillic(plain)
    latin = count_latin(plain)
    latin_words = count_latin_words(plain)
    cyrillic_words = count_cyrillic_words(plain)

    if code == "ja":
        return (
            hangul == 0
            and _has_significant_kana(kana, han)
            and (kana + han) >= max(1, latin_words)
        )
    if code == "zh":
        if han == 0 or hangul > 0 or _has_significant_kana(kana, han):
            return False
        return han >= max(2, latin_words)
    if code == "ko":
        return hangul > 0 and hangul >= max(1, latin_words)
    if code == "ru":
        return cyrillic > 0 and cyrillic_words >= max(1, latin_words)

    return latin > 0 and han == 0 and kana == 0 and hangul == 0 and cyrillic == 0


def should_translate_text(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "zh",
) -> bool:
    """Decide whether a text unit should be sent for translation.

    Guarantees:
    - Preserves 2-char CJK headings (e.g. '摘要', '引言') since `isalpha >= 2` (#15).
    - When `source_lang != 'auto'` and `source_lang != target_lang`, NEVER skips due to
      script similarity (guarantees `zh -> ja`, `en -> fr`, `ja -> zh` always translate, #17).
    - When `source_lang == 'auto'`, pure Chinese with `target_lang == 'ja'` still returns True
      because `looks_like(..., 'ja')` requires Kana (#17).
    """
    plain = strip_protocol_tags(text or "", drop_protected_content=True).strip()
    if sum(ch.isalpha() for ch in plain) < 2:
        return False

    src = normalize_lang_code(source_lang, allow_auto=True)
    tgt = normalize_lang_code(target_lang, allow_auto=False)

    if src != "auto":
        return src != tgt

    spec = LANGUAGE_BY_CODE.get(tgt)
    if spec is None or not spec.distinct_script:
        return True
    return not looks_like(plain, tgt)


def is_translated(
    src: str,
    tgt: str,
    target_lang: str,
    source_lang: str = "auto",
) -> bool:
    """Verify `tgt` is a genuine translation in `target_lang` (not empty or echoed source).

    Includes explicit `zh -> ja` guard: when source is Chinese (Han without Kana) and text
    is prose (> 6 CJK chars), target MUST contain Japanese Kana to reject untouched/paraphrased
    Chinese output (#17).
    """
    src_plain = strip_protocol_tags(src or "", drop_protected_content=True).strip()
    tgt_plain = strip_protocol_tags(tgt or "", drop_protected_content=True).strip()

    if not tgt_plain:
        return False
    if _norm_compare(tgt_plain) == _norm_compare(src_plain):
        return False

    src_code = normalize_lang_code(source_lang, allow_auto=True)
    tgt_code = normalize_lang_code(target_lang, allow_auto=False)
    src_latin_words = count_latin_words(src_plain)
    tgt_latin_words = count_latin_words(tgt_plain)

    if tgt_code == "zh":
        tgt_han = count_han(tgt_plain)
        if tgt_han == 0:
            return False
        if (src_code == "ja" or has_kana(src_plain)) and count_hiragana(tgt_plain) > 0:
            return False
        return not (
            src_latin_words >= 6
            and count_han(src_plain) == 0
            and tgt_han < 3
            and tgt_latin_words >= src_latin_words * 0.7
        )

    if tgt_code == "ja":
        tgt_kana = count_kana(tgt_plain)
        tgt_han = count_han(tgt_plain)
        if tgt_kana == 0 and tgt_han == 0:
            return False
        src_is_chinese_like = src_code == "zh" or (has_han(src_plain) and not has_kana(src_plain))
        if src_is_chinese_like:
            is_prose = (
                count_han(src_plain) > 6
                or tgt_han > 6
                or bool(_ZH_SENTENCE_PUNCT_RE.search(src_plain))
                or bool(_ZH_SENTENCE_PUNCT_RE.search(tgt_plain))
            )
            if is_prose:
                return tgt_kana > 0
        return not (
            src_latin_words >= 6
            and not src_is_chinese_like
            and (tgt_kana + tgt_han) < 3
            and tgt_latin_words >= src_latin_words * 0.7
        )

    if tgt_code == "ko":
        tgt_hangul = count_hangul(tgt_plain)
        if tgt_hangul == 0:
            return False
        return not (
            src_latin_words >= 6
            and count_hangul(src_plain) == 0
            and tgt_hangul < 3
            and tgt_latin_words >= src_latin_words * 0.7
        )

    if tgt_code == "ru":
        if not has_cyrillic(tgt_plain):
            return False
        return not (
            src_latin_words >= 6
            and count_cyrillic(src_plain) == 0
            and count_cyrillic_words(tgt_plain) < 2
            and tgt_latin_words >= src_latin_words * 0.7
        )

    if not has_latin(tgt_plain):
        return False
    if src_code in {"zh", "ja", "ko"}:
        cjk_like = count_han(tgt_plain) + count_kana(tgt_plain) + count_hangul(tgt_plain)
        if cjk_like > count_latin(tgt_plain):
            return False
    return True


def length_band(source_lang: str, target_lang: str) -> tuple[float, float] | None:
    """Return direction-aware (min_ratio, max_ratio) character-length bounds (#21)."""
    tgt_code = normalize_lang_code(target_lang, allow_auto=False)
    tgt = LANGUAGE_BY_CODE.get(tgt_code)
    if tgt is None:
        return None

    src_code = normalize_lang_code(source_lang, allow_auto=True)
    if src_code == "auto":
        return (0.08, 10.0)

    src = LANGUAGE_BY_CODE.get(src_code)
    if src is None:
        return (0.08, 10.0)

    if not src.compresses and tgt.compresses:
        return (0.12, 1.6)
    if src.compresses and not tgt.compresses:
        return (0.5, 8.0)
    return (0.3, 3.5)
