"""Stage 2 of Translation Brain: Full-document glossary & symbol extraction (#18)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.db.glossary import GlossaryStore
from app.db.models import GlossaryEntry
from app.ir.enums import BlockType
from app.ir.models import DocumentIR

from .client import AsyncLLMClient
from .languages import is_translated
from .profiler import DocumentProfile
from .prompts import build_glossary_translation_prompt

_LATIN_STOPWORDS = frozenset(
    [
        "a", "an", "the", "this", "that", "these", "those", "and", "or", "but", "if",
        "then", "than", "so", "because", "as", "of", "in", "on", "at", "to", "for",
        "from", "by", "with", "without", "within", "into", "onto", "over", "under",
        "between", "among", "during", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "will", "would", "can", "could",
        "may", "might", "must", "shall", "should", "we", "they", "it", "its", "our",
        "their", "his", "her", "he", "she", "you", "i", "not", "no", "such", "other",
        "others", "more", "most", "less", "least", "many", "much", "few", "several",
        "various", "different", "us", "also", "however", "thus", "therefore", "moreover",
        "furthermore", "based", "using", "used", "use", "show", "shows", "shown",
        "found", "find", "figure", "table", "section", "results", "result", "method",
        "methods", "study", "studies", "data", "paper", "work", "approach", "proposed",
        "present", "presented", "new", "both", "each", "per", "via", "when", "where",
        "which", "who", "whom", "while", "all", "any", "some", "one", "two", "three",
        "first", "second",
    ]
)

# Latin "full phrase (ACRONYM)" e.g. "productive failure (PF)"
_LATIN_ACRO_DEF_RE = re.compile(
    r"\b([A-Za-z][A-Za-z\-]*(?:\s+[A-Za-z][A-Za-z\-]*){1,5})\s*\(\s*([A-Z][A-Za-z0-9]{1,7})s?\s*\)"
)
# CJK "中文术语（ACRONYM）" or "中文术语 (ACRONYM)"
_CJK_ACRO_DEF_RE = re.compile(
    r"([\u4e00-\u9fff]{2,18})\s*[（(]\s*([A-Z][A-Za-z0-9\-]{1,10})\s*[）)]"
)
_CJK_BOUNDARY_RE = re.compile(
    r"(?:的|了|与|和|及|或|在|对|为|由|将|把|被|通过|基于|使用|采用|利用|提出|构建|设计|引入|应用|实现|一种|一个|该|本|其)"
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")
_FRAGMENT_RE = re.compile(r"-[A-Za-z]{1,2}$")
_MARKER_RE = re.compile(
    r"(?:^|\n)\s*\[\[(\d+)\]\]\s*(.*?)(?=\n\s*\[\[\d+\]\]|\Z)",
    re.DOTALL,
)
_UPPER_ACRO_RE = re.compile(r"^[A-Z][A-Z0-9\-]{1,10}$")

_BODY_MIN_CHARS = 80


class GlossaryCandidate(BaseModel):
    """Locally extracted candidate domain term prior to translation/review."""

    source_term: str
    acronym: str | None = None
    score: float = 0.0
    reason: str = "high_freq_ngram"


class GlossaryExtractionResult(BaseModel):
    """Output of Stage 2 full-document terminology & symbol extraction."""

    doc_id: str
    source_lang: str
    target_lang: str
    domain: str
    candidates: list[GlossaryCandidate] = Field(default_factory=list)
    extracted_entries: list[GlossaryEntry] = Field(default_factory=list)
    symbol_table: list[str] = Field(default_factory=list)
    skipped_known_count: int = 0
    llm_translated_count: int = 0


def _clean_pdf_hyphenation(text: str) -> str:
    """Rejoin PDF line-break hyphens ('problem- solving' -> 'problem-solving')."""
    return re.sub(r"(?<=[A-Za-z])-\s+(?=[A-Za-z])", "-", text)


def extract_local_candidates(
    texts: Sequence[str],
    *,
    limit: int = 30,
    min_ngram_count: int = 3,
    known_norms: set[str] | None = None,
) -> tuple[list[GlossaryCandidate], list[str]]:
    """Pure local extraction (0 tokens) of acronym definitions, domain n-grams, and symbols."""
    if not texts or limit <= 0:
        return [], []

    known = {k.strip().casefold() for k in (known_norms or set())}
    blob = _clean_pdf_hyphenation("\n".join(texts))
    body = _clean_pdf_hyphenation("\n".join(t for t in texts if len(t) >= _BODY_MIN_CHARS))

    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}
    acronyms: dict[str, str] = {}
    symbols: list[str] = []
    seen_symbols: set[str] = set()

    def _add_symbol(sym: str) -> None:
        s = sym.strip()
        if s and s not in seen_symbols:
            seen_symbols.add(s)
            symbols.append(s)

    # 1. Latin acronym definitions: "productive failure (PF)"
    for phrase, acro in _LATIN_ACRO_DEF_RE.findall(blob):
        words = phrase.split()
        k = len(acro)
        if not (1 < k <= len(words)):
            continue
        tail = words[-k:]
        if [w[0].lower() for w in tail] != [c.lower() for c in acro]:
            continue
        term = " ".join(tail).lower().strip("-")
        if len(term) < 5 or any(w in _LATIN_STOPWORDS for w in term.split()):
            continue
        _add_symbol(acro)
        scores[term] = scores.get(term, 0.0) + 100.0
        reasons[term] = "acronym_definition"
        acronyms[term] = acro

    # 2. CJK acronym definitions: "基于卷积神经网络（CNN）" -> "卷积神经网络"
    for term_cjk, acro in _CJK_ACRO_DEF_RE.findall(blob):
        parts = [p.strip() for p in _CJK_BOUNDARY_RE.split(term_cjk) if p.strip()]
        t_clean = parts[-1] if parts else term_cjk.strip()
        if 2 <= len(t_clean) <= 14:
            _add_symbol(acro)
            scores[t_clean] = scores.get(t_clean, 0.0) + 100.0
            reasons[t_clean] = "cjk_acronym_definition"
            acronyms[t_clean] = acro

    # 3. High-frequency Latin 2-3 word domain n-grams in body blocks
    words = [w.lower() for w in _WORD_RE.findall(body)]
    ngram_counts: dict[str, int] = {}
    for n in (3, 2):
        for idx in range(len(words) - n + 1):
            gram = words[idx : idx + n]
            if gram[0] in _LATIN_STOPWORDS or gram[-1] in _LATIN_STOPWORDS:
                continue
            if any(len(w) < 3 or _FRAGMENT_RE.search(w) for w in gram):
                continue
            key = " ".join(gram)
            ngram_counts[key] = ngram_counts.get(key, 0) + 1

    for gram, cnt in ngram_counts.items():
        if cnt >= min_ngram_count:
            scores[gram] = scores.get(gram, 0.0) + cnt * (1.0 + 0.5 * gram.count(" "))
            reasons.setdefault(gram, "high_freq_ngram")

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    picked: list[GlossaryCandidate] = []
    picked_terms: list[str] = []
    for term, score in ranked:
        if term.casefold() in known:
            continue
        # Drop shorter sub-phrases already subsumed by a higher-scored longer phrase
        if any(term in longer and term != longer for longer in picked_terms):
            continue
        picked.append(
            GlossaryCandidate(
                source_term=term,
                acronym=acronyms.get(term),
                score=round(score, 2),
                reason=reasons.get(term, "high_freq_ngram"),
            )
        )
        picked_terms.append(term)
        if len(picked) >= limit:
            break

    return picked, symbols


async def extract_document_glossary(
    doc: DocumentIR,
    profile: DocumentProfile,
    glossary_store: GlossaryStore,
    llm_client: AsyncLLMClient | None = None,
    *,
    limit: int = 30,
    min_ngram_count: int = 3,
    auto_translate: bool = True,
    job_id: str = "",
) -> GlossaryExtractionResult:
    """Run Stage 2: extract document-specific terms & symbols and store direction-scoped terms."""
    texts: list[str] = []
    for block in doc.iter_all_blocks():
        if not block.translatable:
            continue
        if block.block_type in {
            BlockType.REFERENCE,
            BlockType.HEADER_FOOTER,
            BlockType.CODE,
            BlockType.EQUATION_DISPLAY,
        }:
            continue
        txt = block.plain_text().strip()
        if txt:
            texts.append(txt)

    # Query existing direction-matched glossary strictly for (effective_source_lang, target_lang)
    existing_matcher = glossary_store.build_matcher(
        source_lang=profile.effective_source_lang,
        target_lang=profile.target_lang,
        domain=profile.discipline,
        doc_id=doc.doc_id,
    )
    known_norms = {entry.source_norm for entry in existing_matcher.entries}

    all_candidates, discovered_symbols = extract_local_candidates(
        texts,
        limit=limit,
        min_ngram_count=min_ngram_count,
        known_norms=set(),
    )

    unseen_candidates = [c for c in all_candidates if c.source_term.casefold() not in known_norms]
    skipped_known = len(all_candidates) - len(unseen_candidates)

    symbol_table = list(dict.fromkeys([*discovered_symbols, *profile.observed_symbols]))

    result = GlossaryExtractionResult(
        doc_id=doc.doc_id,
        source_lang=profile.effective_source_lang,
        target_lang=profile.target_lang,
        domain=profile.discipline,
        candidates=unseen_candidates,
        symbol_table=symbol_table,
        skipped_known_count=skipped_known,
    )

    if not auto_translate or not unseen_candidates or llm_client is None:
        return result

    term_list = [c.source_term for c in unseen_candidates]
    prompt = build_glossary_translation_prompt(
        terms=term_list,
        source_lang=profile.effective_source_lang,
        target_lang=profile.target_lang,
        domain=profile.discipline,
        context_summary=profile.context_summary,
    )
    resp = await llm_client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a senior academic terminologist. Provide accurate, concise "
                    "target-language translations for each numbered term."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        stage="glossary",
        job_id=job_id,
        doc_id=doc.doc_id,
    )

    parsed: dict[int, str] = {}
    for idx_str, val in _MARKER_RE.findall(resp.content):
        parsed.setdefault(int(idx_str), val.strip())

    to_store: list[tuple[str, str, str]] = []
    for idx, cand in enumerate(unseen_candidates, start=1):
        translated_term = parsed.get(idx, "").strip()
        if not translated_term or "\n" in translated_term or len(translated_term) > 60:
            continue
        # Accept valid target translation OR established uppercase acronym kept verbatim
        valid_term = is_translated(
            cand.source_term,
            translated_term,
            target_lang=profile.target_lang,
            source_lang=profile.effective_source_lang,
        ) or bool(_UPPER_ACRO_RE.match(cand.source_term) and translated_term == cand.source_term)
        if not valid_term:
            continue
        note = f"Acronym: {cand.acronym}" if cand.acronym else ""
        to_store.append((cand.source_term, translated_term, note))

    if to_store:
        saved = glossary_store.bulk_upsert_document_terms(
            doc_id=doc.doc_id,
            source_lang=profile.effective_source_lang,
            target_lang=profile.target_lang,
            domain=profile.discipline,
            terms=to_store,
            source_kind="auto_extracted",
            user_locked=False,
        )
        result.extracted_entries = saved
        result.llm_translated_count = len(saved)

    return result
