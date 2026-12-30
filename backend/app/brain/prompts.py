"""Versioned prompt templates for the 4-stage academic translation brain."""

from __future__ import annotations

from collections.abc import Sequence

from .languages import source_prompt_name, target_prompt_name

# Bump PROMPT_VERSION whenever translation instructions change materially
# (participates directly in SQLite Translation Memory cache keys, #22).
PROMPT_VERSION = "v2.2"

INLINE_TAG_PROTOCOL_RULES = (
    "Inline tag protocol (STRICT):\n"
    "- Preserve every XML-like inline tag (`<b>`, `<i>`, `<code>`, `<sup>`, `<sub>`, `<s>`, "
    "`<link>`, `<cite>`, `<fn>`, `<m/>`, `<cmd/>`) and its exact `id` attribute.\n"
    "- Never drop, duplicate, rename, nest, or invent tag IDs.\n"
    "- When natural target-language word order moves a tag earlier or later in the sentence, "
    "ALWAYS keep that tag's ORIGINAL `id` number attached to its original tag type—NEVER "
    "renumber tag IDs sequentially (e.g., if `<cite id=\"3\"/>` moves before `<cmd id=\"2\"/>`, "
    "keep `<cite id=\"3\"/>` before `<cmd id=\"2\"/>`).\n"
    "- Keep self-closing tags like `<m id=\"1\"/>` self-closing with no inner text.\n"
    "- Keep the exact text inside protected tags (`<cite id=\"...\">...</cite>`, "
    "`<fn id=\"...\">...</fn>`, `<cmd id=\"...\">...</cmd>`) completely unchanged.\n"
    "- Translate only the natural language prose inside translatable tags (`<b>`, `<i>`, "
    "`<link>`, etc.) and around tags."
)


def build_translation_system_prompt(
    *,
    source_lang: str,
    target_lang: str,
    domain: str,
    style: str = "academic",
    context_summary: str = "",
    symbol_table: Sequence[str] | None = None,
) -> str:
    """Build system prompt for Stage 3 academic translation."""
    src_name = source_prompt_name(source_lang)
    tgt_name = target_prompt_name(target_lang)
    parts = [
        (
            f"You are a senior academic translator specializing in "
            f"{domain or 'scientific research'}. "
            f"Translate from {src_name} into {tgt_name} using formal {style} register."
        ),
        (
            "Core rules:\n"
            "1. Produce accurate, fluent, publication-grade academic prose.\n"
            "2. Preserve numbers, mathematical expressions, variable symbols, URLs, "
            "code identifiers, model/method/benchmark proper names (e.g., ResNet, ScanNet++), "
            "and established abbreviations (e.g., CNN, GPU, LLM, SOTA, PSNR, SSIM, AbsRel, "
            "arXiv) verbatim and concisely—do NOT transliterate model names or append verbose "
            "parenthetical explanations inside compact table cells.\n"
            "3. Do not translate author names, affiliations, or bibliographic reference titles.\n"
            "4. Output ONLY the translation itself—no preface, explanation, commentary, or notes.\n"
            "5. Strictly follow the supplied terminology glossary when terms appear."
        ),
        INLINE_TAG_PROTOCOL_RULES,
    ]
    if symbol_table:
        symbols_str = ", ".join(symbol_table[:40])
        parts.append(f"Protected symbols/abbreviations to preserve verbatim: {symbols_str}")
    if context_summary.strip():
        parts.append(
            "Document background (for disambiguation only; NEVER copy into output):\n"
            + context_summary.strip()[:500]
        )
    return "\n\n".join(parts)


def build_batch_translation_user_prompt(
    *,
    items: Sequence[dict[str, str]],
    target_lang: str,
    glossary_block: str = "",
    tm_hints_block: str = "",
) -> str:
    """Build Stage 3 batch translation prompt with section paths and neighbor windows."""
    tgt_name = target_prompt_name(target_lang)
    parts: list[str] = []

    if len(items) == 1:
        item = items[0]
        if item.get("section_path"):
            parts.append(f"Section path: {item['section_path']}")
        if item.get("context_before"):
            parts.append(
                f"Preceding neighbor context (context only, do NOT translate):\n"
                f"{item['context_before']}"
            )
        if item.get("context_after"):
            parts.append(
                f"Following neighbor context (context only, do NOT translate):\n"
                f"{item['context_after']}"
            )
        if glossary_block:
            parts.append(f"Mandatory glossary:\n{glossary_block}")
        if tm_hints_block:
            parts.append(
                f"Reference similar translations (for terminology consistency):\n{tm_hints_block}"
            )
        parts.append(
            f"Translate the following segment into {tgt_name}. Output ONLY the translated segment "
            f"with all inline tags preserved:\n\n{item['text']}"
        )
        return "\n\n".join(parts)

    parts.append(
        f"Translate each of the {len(items)} numbered segments below into {tgt_name}.\n"
        "Output EXACTLY one marker per segment using the format:\n"
        "[[1]] <translated segment 1>\n"
        "[[2]] <translated segment 2>\n"
        "Preserve all inline XML tags and IDs inside each segment. "
        "Output ONLY the numbered translations."
    )
    if glossary_block:
        parts.append(f"Mandatory glossary:\n{glossary_block}")
    if tm_hints_block:
        parts.append(f"Reference similar translations:\n{tm_hints_block}")

    rendered_items: list[str] = []
    for idx, item in enumerate(items, start=1):
        meta_lines: list[str] = []
        if item.get("section_path"):
            meta_lines.append(f"[Section: {item['section_path']}]")
        if item.get("context_before"):
            meta_lines.append(f"[Prev context: {item['context_before']}]")
        if item.get("context_after"):
            meta_lines.append(f"[Next context: {item['context_after']}]")
        header = ("\n".join(meta_lines) + "\n") if meta_lines else ""
        rendered_items.append(f"{header}[[{idx}]] {item['text']}")

    parts.append("Segments to translate:\n\n" + "\n\n".join(rendered_items))
    return "\n\n".join(parts)


def build_strict_tag_retry_prompt(
    *,
    source_text: str,
    target_lang: str,
    required_tags: Sequence[str],
    tag_errors: Sequence[str],
    glossary_block: str = "",
) -> str:
    """Build strict retry prompt when inline tags were corrupted or dropped."""
    tgt_name = target_prompt_name(target_lang)
    parts = [
        "Your previous translation violated the inline tag contract:\n- "
        + "\n- ".join(tag_errors[:6]),
        "You MUST preserve EVERY required tag verbatim with exact IDs: "
        + ", ".join(required_tags),
    ]
    if glossary_block:
        parts.append(f"Mandatory glossary:\n{glossary_block}")
    parts.append(
        f"Re-translate the text below into {tgt_name}. Output ONLY the corrected translation:\n\n"
        + source_text
    )
    return "\n\n".join(parts)


def build_quality_fix_prompt(
    *,
    source_text: str,
    previous_translation: str,
    target_lang: str,
    issue_descriptions: Sequence[str],
    glossary_block: str = "",
) -> str:
    """Build targeted QA-fix retry prompt when Stage 3 rule-based QA flags errors."""
    tgt_name = target_prompt_name(target_lang)
    parts = [
        "The previous translation failed quality checks:\n- "
        + "\n- ".join(issue_descriptions[:6]),
        f"Previous translation (for reference):\n{previous_translation}",
    ]
    if glossary_block:
        parts.append(f"Mandatory glossary:\n{glossary_block}")
    parts.append(
        f"Re-translate the source text cleanly into {tgt_name}, fixing every listed issue while "
        f"preserving all inline tags. Output ONLY the translation:\n\n{source_text}"
    )
    return "\n\n".join(parts)


def build_glossary_translation_prompt(
    *,
    terms: Sequence[str],
    source_lang: str,
    target_lang: str,
    domain: str,
    context_summary: str = "",
) -> str:
    """Build Stage 2 one-shot document terminology translation prompt."""
    src_name = source_prompt_name(source_lang)
    tgt_name = target_prompt_name(target_lang)
    numbered = "\n".join(f"[[{idx}]] {term}" for idx, term in enumerate(terms, start=1))
    parts = [
        (
            f"Below are {len(terms)} key {domain or 'academic'} terms extracted from a "
            f"{src_name} document. Provide the most accurate, standard {tgt_name} academic "
            f"translation for each term, keeping the exact [[N]] numbering:\n"
            "[[1]] translated term\n"
            "[[2]] translated term\n"
            "Output one line per term with no explanations."
        )
    ]
    if context_summary.strip():
        parts.append(f"Document context:\n{context_summary.strip()[:400]}")
    parts.append(numbered)
    return "\n\n".join(parts)


def build_critic_prompt(
    *,
    source_text: str,
    draft_translation: str,
    source_lang: str,
    target_lang: str,
    domain: str,
    section_path: str = "",
    glossary_block: str = "",
    warnings: Sequence[str] | None = None,
) -> str:
    """Build Stage 4 LLM Critic refinement prompt."""
    src_name = source_prompt_name(source_lang)
    tgt_name = target_prompt_name(target_lang)
    parts = [
        (
            f"You are an expert academic editor reviewing a {src_name} -> {tgt_name} "
            f"translation in {domain or 'scientific research'}."
        ),
        (
            "Review the draft translation against the source text and improve accuracy, "
            "academic fluency, and terminology consistency while preserving EVERY inline XML tag "
            "and exact tag ID. Do not add explanations; output ONLY the final refined translation."
        ),
    ]
    if section_path:
        parts.append(f"Section path: {section_path}")
    if glossary_block:
        parts.append(f"Mandatory glossary:\n{glossary_block}")
    if warnings:
        parts.append("Quality notes to address:\n- " + "\n- ".join(warnings))
    parts.append(f"Source:\n{source_text}")
    parts.append(f"Draft translation:\n{draft_translation}")
    return "\n\n".join(parts)
