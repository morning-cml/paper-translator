"""Stage 1 of Translation Brain: Document profiling & section tree outline extraction."""

from __future__ import annotations

import json
import re
from collections import Counter

from pydantic import BaseModel, Field

from app.ir.enums import BlockType, SpanKind, TrackType
from app.ir.models import DocumentIR

from .client import AsyncLLMClient, LLMAuthError
from .languages import detect_language, normalize_lang_code

_DISCIPLINE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "computer_science": (
        "neural",
        "transformer",
        "algorithm",
        "gradient",
        "compiler",
        "dataset",
        "benchmark",
        "inference",
        "attention",
        "embedding",
        "llm",
        "神经网络",
        "算法",
        "深度学习",
        "大模型",
    ),
    "hci": (
        "co-design",
        "usability",
        "user study",
        "participant",
        "therapist",
        "classroom",
        "human-ai",
        "interaction",
        "人机交互",
        "用户研究",
    ),
    "robotics": (
        "robot",
        "actuator",
        "trajectory",
        "manipulation",
        "kinematics",
        "lidar",
        "机器人",
        "运动规划",
    ),
    "biomedicine": (
        "clinical",
        "patient",
        "genome",
        "protein",
        "pathology",
        "biomarker",
        "tumor",
        "临床",
        "基因",
        "蛋白",
    ),
    "physics": (
        "quantum",
        "hamiltonian",
        "photon",
        "superconductor",
        "entanglement",
        "量子",
        "哈密顿",
    ),
    "economics": (
        "macroeconomic",
        "inflation",
        "equilibrium",
        "elasticity",
        "monetary",
        "宏观经济",
        "均衡",
    ),
}

_ACRONYM_SYMBOL_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
_COMMON_NON_SYMBOLS = frozenset(
    {"IN", "ON", "AT", "TO", "OF", "OR", "AND", "THE", "FOR", "BY", "AS", "IS", "AN", "WE", "IT"}
)


class SectionOutlineEntry(BaseModel):
    """Flattened hierarchical entry of a document's section tree."""

    section_id: str
    title: str
    level: int = 1
    number: str | None = None
    parent_id: str | None = None
    path_label: str = ""


class DocumentProfile(BaseModel):
    """Structured Stage 1 document profile persisted into job checkpoints."""

    doc_id: str
    title: str = ""
    detected_source_lang: str = "en"
    effective_source_lang: str = "en"
    target_lang: str = "zh"
    discipline: str = "general"
    genre: str = "research_paper"
    section_outline: list[SectionOutlineEntry] = Field(default_factory=list)
    context_summary: str = ""
    observed_symbols: list[str] = Field(default_factory=list)


def _infer_discipline(text: str, explicit_domain: str | None) -> str:
    if explicit_domain and explicit_domain.strip() and explicit_domain.strip().lower() != "auto":
        return explicit_domain.strip().lower()
    lowered = text.lower()
    scores: dict[str, int] = {}
    for discipline, keywords in _DISCIPLINE_KEYWORDS.items():
        score = sum(lowered.count(kw) for kw in keywords)
        if score > 0:
            scores[discipline] = score
    if not scores:
        return "general"
    return max(scores.items(), key=lambda kv: kv[1])[0]


def _infer_genre(doc: DocumentIR, title: str, headings: list[str]) -> str:
    if doc.metadata.track == TrackType.PPTX:
        return "slides"
    if doc.metadata.track == TrackType.SRT:
        return "subtitles"
    title_lower = title.lower()
    if any(tok in title_lower for tok in ("survey", "review", "综述")):
        return "survey"
    joined_h = " ".join(headings).lower()
    if any(
        tok in joined_h
        for tok in (
            "abstract",
            "introduction",
            "method",
            "experiment",
            "related work",
            "引言",
            "方法",
        )
    ):
        return "research_paper"
    return "technical_report" if len(headings) >= 2 else "general_document"


def _build_section_outline(doc: DocumentIR) -> list[SectionOutlineEntry]:
    if doc.sections:
        sec_map = {s.section_id: s for s in doc.sections}
        outline: list[SectionOutlineEntry] = []
        for sec in doc.sections:
            chain: list[str] = []
            cur = sec.section_id
            guard: set[str] = set()
            while cur is not None and cur in sec_map and cur not in guard:
                guard.add(cur)
                node = sec_map[cur]
                label = f"{node.number} {node.title}".strip() if node.number else node.title
                chain.append(label)
                cur = node.parent_id
            chain.reverse()
            outline.append(
                SectionOutlineEntry(
                    section_id=sec.section_id,
                    title=sec.title,
                    level=sec.level,
                    number=sec.number,
                    parent_id=sec.parent_id,
                    path_label=" > ".join(chain),
                )
            )
        return outline

    # Fallback: build outline from HEADING blocks when doc.sections is empty
    outline = []
    for block in doc.blocks:
        if block.block_type == BlockType.HEADING:
            heading_text = block.plain_text().strip()
            if heading_text:
                outline.append(
                    SectionOutlineEntry(
                        section_id=block.block_id,
                        title=heading_text,
                        level=block.heading_level or 1,
                        path_label=heading_text,
                    )
                )
    return outline


def _extract_observed_symbols(doc: DocumentIR, *, limit: int = 30) -> list[str]:
    counts: Counter[str] = Counter()
    for block in doc.iter_all_blocks():
        for span in block.spans:
            if span.kind == SpanKind.INLINE_MATH:
                raw = (span.raw_source or span.text or "").strip()
                if 1 <= len(raw) <= 24:
                    counts[raw] += 2
            elif span.kind == SpanKind.TEXT:
                for tok in _ACRONYM_SYMBOL_RE.findall(span.text):
                    if tok not in _COMMON_NON_SYMBOLS:
                        counts[tok] += 1
    ranked = [sym for sym, cnt in counts.most_common() if cnt >= 2]
    return ranked[:limit]


async def profile_document(
    doc: DocumentIR,
    *,
    source_lang_override: str | None = None,
    target_lang_override: str | None = None,
    domain_override: str | None = None,
    llm_client: AsyncLLMClient | None = None,
    use_llm_enrichment: bool = False,
    job_id: str = "",
) -> DocumentProfile:
    """Run Stage 1 profiling on a Canonical DocumentIR (local-first, optional LLM enrich)."""
    all_blocks = doc.iter_all_blocks()

    # Title resolution
    title = (doc.metadata.title or "").strip()
    if not title:
        for blk in all_blocks:
            if blk.block_type == BlockType.TITLE:
                title = blk.plain_text().strip()
                if title:
                    break

    # Collect sample text for language detection, discipline scoring, and context summary
    sample_blocks: list[str] = []
    if title:
        sample_blocks.append(title)
    for blk in all_blocks:
        if not blk.translatable:
            continue
        if blk.block_type in {
            BlockType.REFERENCE,
            BlockType.HEADER_FOOTER,
            BlockType.CODE,
            BlockType.EQUATION_DISPLAY,
        }:
            continue
        text = blk.plain_text().strip()
        if text:
            sample_blocks.append(text)
        if sum(len(s) for s in sample_blocks) >= 2400:
            break

    sample_blob = "\n".join(sample_blocks)
    detected_src = detect_language(sample_blob) if sample_blob else "en"

    requested_src = normalize_lang_code(
        source_lang_override if source_lang_override is not None else doc.metadata.source_lang,
        allow_auto=True,
    )
    effective_src = detected_src if requested_src == "auto" else requested_src
    target_lang = normalize_lang_code(
        target_lang_override if target_lang_override is not None else doc.metadata.target_lang,
        allow_auto=False,
    )

    outline = _build_section_outline(doc)
    headings = [entry.title for entry in outline]
    explicit_domain = domain_override or doc.metadata.domain
    has_explicit_domain = bool(
        explicit_domain and explicit_domain.strip() and explicit_domain.strip().lower() != "auto"
    )
    discipline = _infer_discipline(sample_blob, explicit_domain)
    genre = _infer_genre(doc, title, headings)
    symbols = _extract_observed_symbols(doc)

    # Compact context summary: title + opening abstract/paragraphs (capped <= 500 chars)
    summary_parts: list[str] = []
    if title:
        summary_parts.append(f"Title: {title}")
    if headings:
        summary_parts.append("Outline: " + "; ".join(headings[:8]))
    for text in sample_blocks:
        if text == title:
            continue
        if len(text) >= 40:
            summary_parts.append(text)
            break
    context_summary = "\n".join(summary_parts)[:500]

    # Optional LLM enrichment (never breaks profiling on non-JSON or transient failure)
    if use_llm_enrichment and llm_client is not None and sample_blob.strip():
        prompt = (
            "Analyze the following academic document excerpt and return ONLY a JSON object with "
            'keys "discipline" (short snake_case string), "genre" (string), and '
            '"context_summary" (concise <= 280 char summary).\n\n'
            + sample_blob[:1500]
        )
        try:
            resp = await llm_client.chat(
                [
                    {"role": "system", "content": "Return compact valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                stage="profile",
                job_id=job_id,
                doc_id=doc.doc_id,
            )
            match = re.search(r"\{.*\}", resp.content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    if not has_explicit_domain and isinstance(parsed.get("discipline"), str):
                        cand_d = parsed["discipline"].strip().lower()
                        if cand_d:
                            discipline = cand_d
                    if isinstance(parsed.get("genre"), str) and parsed["genre"].strip():
                        genre = parsed["genre"].strip().lower()
                    if (
                        isinstance(parsed.get("context_summary"), str)
                        and parsed["context_summary"].strip()
                    ):
                        context_summary = parsed["context_summary"].strip()[:500]
        except LLMAuthError:
            raise
        except Exception:  # noqa: BLE001 — fall back gracefully to local profile
            pass

    return DocumentProfile(
        doc_id=doc.doc_id,
        title=title,
        detected_source_lang=detected_src,
        effective_source_lang=effective_src,
        target_lang=target_lang,
        discipline=discipline,
        genre=genre,
        section_outline=outline,
        context_summary=context_summary,
        observed_symbols=symbols,
    )
