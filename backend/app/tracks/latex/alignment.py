"""Content-anchor alignment between Track A original PDF and translated LaTeX PDF.

Solves page drift caused by CJK-vs-English information density differences and LaTeX float
re-pagination (Scheme 1 + Scheme 2):
- Combines three complementary signals without requiring re-compilation of the original PDF:
  1. IR block + SyncTeX anchors (mapping each block to both original PDF bbox and translated bbox)
  2. Structural caption & section landmarks (``Figure N``, ``Table N``, ``Figure SN``, ``3.2``, ...)
  3. IDF-weighted shared ASCII/numeric/citation tokens (``[39]``, ``18.53``, ``PanoVGGT``, ...)
- Runs a zero-zigzag minimum-cost monotonic dynamic program (DTW) to produce:
  - ``bilingual_pairs``: ordered ``(orig_page, tr_page)`` pairs covering EVERY page of both PDFs
  - ``orig_to_tr_page`` / ``tr_to_orig_page``: monotonic page lookup tables for interactive sync
  - ``block_alignments``: per-block ``(orig_page, orig_bbox, y) <-> (tr_page, tr_bbox, y)``
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

from app.ir.enums import BlockType
from app.ir.models import BBox, DocumentIR
from app.tracks.latex.synctex import SyncTexIndex

# Caption DEFINITION at start of a text block/line (NOT mid-sentence refs like "in Fig. 3")
_CAPTION_DEF_RE = re.compile(
    r"(?:^|\n)\s*(?P<kind>Figure|Fig\.|Table|Tab\.|图|表)\s*(?P<num>S?\d+[a-zA-Z]?)\s*(?:[.:：\-—]|\s|$)",
    re.IGNORECASE,
)
# Section/Appendix heading number at start of a block/line
_SECTION_NUM_RE = re.compile(
    r"(?:^|\n)\s*(?P<num>(?:[1-9]\d?(?:\.\d+){0,2})|(?:[A-Z](?:\.\d+){0,2}))\.\s+\S"
)
# Shared cross-lingual invariants: citations [39], decimals 18.53, model/method identifiers
_CITATION_TOKEN_RE = re.compile(r"\[\s*(\d{1,4}(?:\s*,\s*\d{1,4})*)\s*\]")
_DECIMAL_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(\d+\.\d{1,4})(?![A-Za-z0-9])")
_IDENTIFIER_TOKEN_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:[-+/][A-Za-z0-9]+)+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9]+[A-Za-z0-9+]*|[A-Za-z]+[0-9]{2,}[A-Za-z0-9+]*)\b"
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s+([A-Za-z])")
_COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "our",
        "their",
        "which",
        "using",
        "each",
        "also",
        "into",
        "more",
        "than",
        "between",
        "through",
        "where",
        "when",
        "both",
        "such",
        "these",
        "those",
        "all",
        "one",
        "two",
        "three",
        "per",
        "over",
        "under",
        "while",
        "only",
        "other",
        "after",
        "before",
        "during",
        "without",
        "within",
        "across",
        "figure",
        "table",
        "section",
    }
)


class AlignedPageDim(BaseModel):
    """Lightweight page geometry entry for either original or translated PDF."""

    page_index: int = Field(ge=0)
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    rotation: int = 0


class AlignedPagePair(BaseModel):
    """One paired spread in an aligned bilingual comparison."""

    orig_page: int = Field(ge=0)
    tr_page: int = Field(ge=0)
    orig_repeated: bool = False
    tr_repeated: bool = False
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    shared_landmarks: list[str] = Field(default_factory=list)


class BlockAlignment(BaseModel):
    """Bidirectional location of one IR block across original and translated PDFs."""

    block_id: str
    block_type: str = "paragraph"
    orig_page: int = Field(ge=0)
    orig_bbox: BBox
    orig_y_ratio: float = Field(ge=0.0, le=1.0)
    tr_page: int = Field(ge=0)
    tr_bbox: BBox
    tr_y_ratio: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class DocumentAlignment(BaseModel):
    """Serializable bidirectional page & block content alignment for Track A dual-pane sync."""

    version: int = 1
    orig_fingerprint: str = ""
    tr_fingerprint: str = ""
    orig_num_pages: int = Field(ge=0)
    tr_num_pages: int = Field(ge=0)
    orig_pages: list[AlignedPageDim] = Field(default_factory=list)
    tr_pages: list[AlignedPageDim] = Field(default_factory=list)
    orig_to_tr_page: list[int] = Field(default_factory=list)
    tr_to_orig_page: list[int] = Field(default_factory=list)
    bilingual_pairs: list[AlignedPagePair] = Field(default_factory=list)
    block_alignments: dict[str, BlockAlignment] = Field(default_factory=dict)

    def save_json_atomic(self, output_path: str | Path) -> Path:
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        payload = json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
            return target
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load_json(cls, path: str | Path) -> DocumentAlignment:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def pdf_file_fingerprint(pdf_path: str | Path) -> str:
    """Fast stat-based cache fingerprint `(size, mtime_ns)` for a PDF file."""
    st = Path(pdf_path).resolve().stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def _clean_text_for_match(text: str) -> str:
    cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _extract_content_words(text: str) -> list[str]:
    cleaned = _clean_text_for_match(text)
    words = _WORD_RE.findall(cleaned)
    return [w for w in words if len(w) >= 3 and w not in _COMMON_STOPWORDS]


def _extract_caption_keys(text: str) -> list[tuple[str, str]]:
    """Return canonical `(key, display_label)` for Figure/Table caption definitions."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _CAPTION_DEF_RE.finditer(text or ""):
        raw_kind = m.group("kind").lower()
        num = m.group("num").upper()
        if raw_kind in {"figure", "fig.", "图"}:
            key = f"fig:{num}"
            label = f"Figure {num}"
        else:
            key = f"tab:{num}"
            label = f"Table {num}"
        if key not in seen:
            seen.add(key)
            out.append((key, label))
    return out


def _extract_section_keys(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _SECTION_NUM_RE.finditer(text or ""):
        num = m.group("num").upper()
        key = f"sec:{num}"
        if key not in seen:
            seen.add(key)
            out.append((key, f"Sec. {num}"))
    return out


def _extract_shared_invariant_tokens(text: str) -> Counter[str]:
    """Extract language-invariant tokens (citations, decimals, model/dataset IDs, proper words)."""
    counts: Counter[str] = Counter()
    if not text:
        return counts
    for m in _CITATION_TOKEN_RE.finditer(text):
        for part in m.group(1).split(","):
            p = part.strip()
            if p:
                counts[f"cit:{p}"] += 1
    for m in _DECIMAL_TOKEN_RE.finditer(text):
        counts[f"num:{m.group(1)}"] += 1
    for m in _IDENTIFIER_TOKEN_RE.finditer(text):
        tok = m.group(1)
        if len(tok) >= 3:
            counts[f"id:{tok.lower()}"] += 1
    # Also include distinctive capitalized words (>= 5 chars, e.g. author surnames in references)
    for m in re.finditer(r"\b([A-Z][a-z]{4,})\b", text):
        w = m.group(1).lower()
        if w not in _COMMON_STOPWORDS:
            counts[f"cap:{w}"] += 1
    return counts


class _ExtractedPdfBlock:
    __slots__ = (
        "page_index",
        "bbox",
        "y_ratio",
        "raw_text",
        "norm_text",
        "word_set",
        "bigrams",
        "caption_keys",
    )

    def __init__(self, page_index: int, bbox: BBox, page_h: float, raw_text: str) -> None:
        self.page_index = page_index
        self.bbox = bbox
        self.y_ratio = max(0.0, min(1.0, ((bbox.y0 + bbox.y1) * 0.5) / max(page_h, 1.0)))
        self.raw_text = raw_text
        self.norm_text = _clean_text_for_match(raw_text)
        words = _extract_content_words(raw_text)
        self.word_set = set(words)
        self.bigrams = {(words[i], words[i + 1]) for i in range(len(words) - 1)}
        self.caption_keys = {k for k, _ in _extract_caption_keys(raw_text)}


class _ExtractedPageFeatures:
    __slots__ = (
        "dim",
        "blocks",
        "caption_defs",
        "section_defs",
        "invariant_tokens",
    )

    def __init__(
        self,
        dim: AlignedPageDim,
        blocks: list[_ExtractedPdfBlock],
        caption_defs: dict[str, str],
        section_defs: dict[str, str],
        invariant_tokens: Counter[str],
    ) -> None:
        self.dim = dim
        self.blocks = blocks
        self.caption_defs = caption_defs
        self.section_defs = section_defs
        self.invariant_tokens = invariant_tokens


def _extract_pdf_features(pdf_path: str | Path) -> list[_ExtractedPageFeatures]:
    pages_out: list[_ExtractedPageFeatures] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for pno in range(len(doc)):
            page = doc[pno]
            pw = max(1.0, float(page.rect.width))
            ph = max(1.0, float(page.rect.height))
            dim = AlignedPageDim(
                page_index=pno,
                width=round(pw, 2),
                height=round(ph, 2),
                rotation=int(page.rotation),
            )
            raw_blocks = page.get_text("blocks") or []
            # Sort in reading order (roughly column-aware: left half then right half if 2-col,
            # otherwise top-to-bottom)
            text_blocks: list[_ExtractedPdfBlock] = []
            cap_defs: dict[str, str] = {}
            sec_defs: dict[str, str] = {}
            full_texts: list[str] = []

            for b in raw_blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                x0, y0, x1, y1, txt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
                if not txt.strip():
                    continue
                # Clamp bbox within visual page bounds
                cx0 = max(0.0, min(pw, x0))
                cy0 = max(0.0, min(ph, y0))
                cx1 = max(cx0 + 0.5, min(pw, x1))
                cy1 = max(cy0 + 0.5, min(ph, y1))
                bbox = BBox(
                    x0=round(cx0, 2),
                    y0=round(cy0, 2),
                    x1=round(cx1, 2),
                    y1=round(cy1, 2),
                )
                eb = _ExtractedPdfBlock(pno, bbox, ph, txt)
                text_blocks.append(eb)
                full_texts.append(txt)
                for k, lbl in _extract_caption_keys(txt):
                    cap_defs.setdefault(k, lbl)
                for k, lbl in _extract_section_keys(txt):
                    sec_defs.setdefault(k, lbl)

            inv_tokens = _extract_shared_invariant_tokens("\n".join(full_texts))
            pages_out.append(
                _ExtractedPageFeatures(
                    dim=dim,
                    blocks=text_blocks,
                    caption_defs=cap_defs,
                    section_defs=sec_defs,
                    invariant_tokens=inv_tokens,
                )
            )
    return pages_out


def _union_bbox(boxes: list[BBox]) -> BBox:
    return BBox(
        x0=round(min(b.x0 for b in boxes), 2),
        y0=round(min(b.y0 for b in boxes), 2),
        x1=round(max(b.x1 for b in boxes), 2),
        y1=round(max(b.y1 for b in boxes), 2),
    )


def _match_ir_blocks_to_pdfs(
    doc_ir: DocumentIR | None,
    synctex_index: SyncTexIndex | None,
    orig_feats: list[_ExtractedPageFeatures],
    tr_feats: list[_ExtractedPageFeatures],
) -> dict[str, BlockAlignment]:
    """Match IR blocks to both original PDF blocks and translated SyncTeX locations."""
    if doc_ir is None or not orig_feats or not tr_feats:
        return {}

    n_orig = len(orig_feats)
    n_tr = len(tr_feats)
    alignments: dict[str, BlockAlignment] = {}

    # Eligible IR blocks (skip tiny fragments & table cells whose text is non-distinctive)
    eligible_types = {
        BlockType.TITLE,
        BlockType.HEADING,
        BlockType.PARAGRAPH,
        BlockType.CAPTION,
        BlockType.LIST_ITEM,
        BlockType.QUOTE,
    }
    candidates = [
        b
        for b in doc_ir.iter_all_blocks()
        if b.block_type in eligible_types and not b.metadata.get("in_table", False)
    ]
    if not candidates:
        return {}

    # Pre-index original blocks per page for fast lookup
    last_matched_orig_page = 0.0
    total_cands = max(len(candidates), 1)

    for idx, blk in enumerate(candidates):
        # 1. Resolve translated location from SyncTeX first
        tr_page: int | None = None
        tr_bbox: BBox | None = None
        if synctex_index is not None:
            st_locs = synctex_index.block_locations.get(blk.block_id) or []
            if st_locs:
                by_page: dict[int, list[BBox]] = {}
                for loc in st_locs:
                    if 0 <= loc.page_index < n_tr:
                        by_page.setdefault(loc.page_index, []).append(loc.bbox)
                if by_page:
                    # Pick the page carrying the largest combined box area for this block
                    tr_page = max(
                        by_page.keys(),
                        key=lambda p: (sum(b.area for b in by_page[p]), -p),
                    )
                    tr_bbox = _union_bbox(by_page[tr_page])

        if tr_page is None or tr_bbox is None:
            continue

        # 2. Match block's English source text against original PDF text blocks
        src_raw = blk.plain_text().strip()
        src_norm = _clean_text_for_match(src_raw)
        src_words = _extract_content_words(src_raw)
        src_cap_keys = {k for k, _ in _extract_caption_keys(src_raw)}

        is_heading_or_title = blk.block_type in {BlockType.HEADING, BlockType.TITLE}
        is_caption = blk.block_type == BlockType.CAPTION or bool(src_cap_keys)
        if not is_heading_or_title and not is_caption and len(src_words) < 4:
            continue
        if len(src_norm) < 4:
            continue

        src_word_set = set(src_words)
        src_bigrams = {(src_words[i], src_words[i + 1]) for i in range(len(src_words) - 1)}
        # Expected original page based on reading order & translated page ratio
        order_est = (idx / total_cands) * max(n_orig - 1, 0)
        tr_ratio_est = (tr_page / max(n_tr - 1, 1)) * max(n_orig - 1, 0) if n_tr > 1 else 0.0
        expected_p = (
            0.55 * last_matched_orig_page + 0.30 * tr_ratio_est + 0.15 * order_est
            if idx > 0
            else 0.0
        )

        # Restrict search window around expected page for speed & monotonicity (full scan if small)
        if n_orig <= 16 or is_caption:
            search_pages = range(n_orig)
        else:
            lo = max(0, int(expected_p) - 6)
            hi = min(n_orig, int(expected_p) + 8)
            search_pages = range(lo, hi)

        best_score = 0.0
        best_eb: _ExtractedPdfBlock | None = None
        src_prefix = src_norm[:48] if len(src_norm) >= 18 else src_norm

        for pno in search_pages:
            # Soft monotonic prior (gentle enough to allow real 3-4 page float jumps!)
            page_dist = abs(pno - expected_p)
            pos_factor = 1.0 - min(0.22, 0.025 * page_dist)

            for eb in orig_feats[pno].blocks:
                raw_sim = 0.0

                # Strong caption key match (e.g. Figure 3 / Table 2)
                if src_cap_keys and (src_cap_keys & eb.caption_keys):
                    raw_sim = max(raw_sim, 0.90)

                # Exact substring match for headings/titles/prefix
                if len(src_prefix) >= 8 and src_prefix in eb.norm_text:
                    raw_sim = max(raw_sim, 0.95)
                elif is_heading_or_title and len(eb.norm_text) >= 4 and eb.norm_text in src_norm:
                    raw_sim = max(raw_sim, 0.88)

                # Token & bigram overlap
                if src_word_set and eb.word_set:
                    inter_w = len(src_word_set & eb.word_set)
                    if inter_w > 0:
                        denom_w = min(len(src_word_set), len(eb.word_set), 32)
                        tok_recall = inter_w / max(denom_w, 1)
                        bi_score = 0.0
                        if src_bigrams and eb.bigrams:
                            inter_b = len(src_bigrams & eb.bigrams)
                            bi_score = inter_b / max(min(len(src_bigrams), len(eb.bigrams), 24), 1)
                        combined = 0.65 * tok_recall + 0.35 * bi_score
                        raw_sim = max(raw_sim, combined)

                if raw_sim <= 0.0:
                    continue

                score = raw_sim * pos_factor
                if score > best_score:
                    best_score = score
                    best_eb = eb

        threshold = 0.50 if is_heading_or_title else (0.45 if is_caption else 0.44)
        if best_eb is not None and best_score >= threshold:
            tr_h = tr_feats[tr_page].dim.height
            tr_y_ratio = max(0.0, min(1.0, ((tr_bbox.y0 + tr_bbox.y1) * 0.5) / max(tr_h, 1.0)))
            alignments[blk.block_id] = BlockAlignment(
                block_id=blk.block_id,
                block_type=blk.block_type.value,
                orig_page=best_eb.page_index,
                orig_bbox=best_eb.bbox,
                orig_y_ratio=round(best_eb.y_ratio, 4),
                tr_page=tr_page,
                tr_bbox=tr_bbox,
                tr_y_ratio=round(tr_y_ratio, 4),
                confidence=round(min(1.0, best_score), 3),
            )
            # Only advance monotonic tracker on solid non-floating matches
            if not is_caption:
                last_matched_orig_page = 0.7 * best_eb.page_index + 0.3 * last_matched_orig_page

    return alignments


def _compute_page_similarity_matrix(
    orig_feats: list[_ExtractedPageFeatures],
    tr_feats: list[_ExtractedPageFeatures],
    block_alignments: dict[str, BlockAlignment],
) -> tuple[list[list[float]], dict[tuple[int, int], list[str]]]:
    """Compute bounded `[0, 1]` page affinity matrix + human-readable shared landmarks."""
    n_orig = len(orig_feats)
    n_tr = len(tr_feats)
    sim = [[0.0] * n_tr for _ in range(n_orig)]
    landmarks: dict[tuple[int, int], list[str]] = {}

    if n_orig == 0 or n_tr == 0:
        return sim, landmarks

    # 1. Block anchor vote matrix
    block_votes = [[0.0] * n_tr for _ in range(n_orig)]
    orig_vote_totals = [0.0] * n_orig
    tr_vote_totals = [0.0] * n_tr
    type_weights = {
        "title": 3.5,
        "heading": 3.0,
        "caption": 3.0,
        "paragraph": 1.6,
        "list_item": 1.2,
        "quote": 1.2,
    }
    for ba in block_alignments.values():
        w = type_weights.get(ba.block_type, 1.0) * max(0.5, ba.confidence)
        block_votes[ba.orig_page][ba.tr_page] += w
        orig_vote_totals[ba.orig_page] += w
        tr_vote_totals[ba.tr_page] += w

    # 2. IDF table across all pages for language-invariant tokens
    doc_freq: Counter[str] = Counter()
    for pf in orig_feats:
        for tok in pf.invariant_tokens:
            doc_freq[tok] += 1
    for pf in tr_feats:
        for tok in pf.invariant_tokens:
            doc_freq[tok] += 1
    total_docs = max(n_orig + n_tr, 2)

    def _idf(tok: str) -> float:
        df = doc_freq.get(tok, 1)
        val = math.log((total_docs + 1.0) / (df + 0.5)) + 0.25
        if tok.startswith("cit:"):
            return val * 1.4
        if tok.startswith("num:"):
            return val * 1.3
        if tok.startswith("id:"):
            return val * 1.2
        return val * 0.7

    orig_vecs: list[dict[str, float]] = []
    orig_norms: list[float] = []
    for pf in orig_feats:
        vec = {t: math.log1p(c) * _idf(t) for t, c in pf.invariant_tokens.items()}
        orig_vecs.append(vec)
        orig_norms.append(math.sqrt(sum(v * v for v in vec.values())) or 1.0)

    tr_vecs: list[dict[str, float]] = []
    tr_norms: list[float] = []
    for pf in tr_feats:
        vec = {t: math.log1p(c) * _idf(t) for t, c in pf.invariant_tokens.items()}
        tr_vecs.append(vec)
        tr_norms.append(math.sqrt(sum(v * v for v in vec.values())) or 1.0)

    # 3. Combine signals per (i, j)
    for i in range(n_orig):
        of = orig_feats[i]
        ov = orig_vecs[i]
        onorm = orig_norms[i]
        o_has_blocks = orig_vote_totals[i] > 0.0
        o_has_caps = bool(of.caption_defs)
        o_has_secs = bool(of.section_defs)

        for j in range(n_tr):
            tf = tr_feats[j]
            tv = tr_vecs[j]
            tnorm = tr_norms[j]

            # (a) Block anchor similarity
            b_sim = 0.0
            has_block_signal = o_has_blocks or tr_vote_totals[j] > 0.0
            if block_votes[i][j] > 0.0:
                r_frac = block_votes[i][j] / max(orig_vote_totals[i], 1e-6)
                c_frac = block_votes[i][j] / max(tr_vote_totals[j], 1e-6)
                b_sim = 0.5 * (r_frac + c_frac)

            # (b) Structural landmark similarity (caption definitions + section headers)
            shared_caps = set(of.caption_defs.keys()) & set(tf.caption_defs.keys())
            shared_secs = set(of.section_defs.keys()) & set(tf.section_defs.keys())
            l_labels: list[str] = []
            for k in sorted(shared_caps):
                l_labels.append(of.caption_defs[k])
            for k in sorted(shared_secs):
                l_labels.append(of.section_defs[k])
            if l_labels:
                landmarks[(i, j)] = l_labels[:5]

            l_sim = 0.0
            has_landmark_signal = (
                o_has_caps or bool(tf.caption_defs) or o_has_secs or bool(tf.section_defs)
            )
            if has_landmark_signal:
                num_w = 3.0 * len(shared_caps) + 1.8 * len(shared_secs)
                den_w = (
                    1.5 * (len(of.caption_defs) + len(tf.caption_defs))
                    + 0.9 * (len(of.section_defs) + len(tf.section_defs))
                )
                if den_w > 0.0:
                    l_sim = min(1.0, num_w / den_w)

            # (c) IDF cosine similarity of shared invariant tokens
            t_sim = 0.0
            has_tok_signal = bool(ov) and bool(tv)
            if has_tok_signal:
                if len(ov) <= len(tv):
                    dot = sum(w * tv[k] for k, w in ov.items() if k in tv)
                else:
                    dot = sum(w * ov[k] for k, w in tv.items() if k in ov)
                t_sim = min(1.0, dot / (onorm * tnorm))

            # Adaptive weighted combination so figure-only & references pages score accurately
            w_b = 0.48 if has_block_signal else 0.0
            w_l = 0.27 if has_landmark_signal else 0.0
            w_t = 0.25 if has_tok_signal else 0.0
            w_sum = w_b + w_l + w_t

            content_sim = (
                (w_b * b_sim + w_l * l_sim + w_t * t_sim) / w_sum if w_sum > 0.0 else 0.0
            )

            # Strong bonus when exact caption definition (Figure N / Table N) matches on both pages
            if shared_caps:
                content_sim = min(1.0, content_sim + 0.12 * min(len(shared_caps), 2))

            # Gentle positional prior breaks zero-signal ties cleanly along the main diagonal
            r_i = i / max(n_orig - 1, 1) if n_orig > 1 else 0.0
            r_j = j / max(n_tr - 1, 1) if n_tr > 1 else 0.0
            pos_prior = 0.08 * math.exp(-3.0 * abs(r_i - r_j))

            sim[i][j] = round(min(1.0, 0.92 * content_sim + pos_prior), 4)

    return sim, landmarks


def align_pages_dp(
    sim: list[list[float]],
    *,
    repeat_penalty: float = 0.30,
) -> list[tuple[int, int]]:
    """Zero-zigzag minimum-cost monotonic DTW path from `(0, 0)` to `(N-1, M-1)`.

    Every original page `0..N-1` and every translated page `0..M-1` is covered at least once.
    Because every non-diagonal step pays `cost + repeat_penalty` (`repeat_penalty > 0`),
    a well-aligned 1:1 document strictly prefers the identity diagonal `[(0,0), ..., (N-1,N-1)]`
    while true density compression or float-induced drift snaps immediately onto the matched pages.
    """
    n = len(sim)
    m = len(sim[0]) if n > 0 else 0
    if n == 0 or m == 0:
        return []
    if n == 1 and m == 1:
        return [(0, 0)]

    inf = float("inf")
    dp = [[inf] * m for _ in range(n)]
    parent: list[list[tuple[int, int] | None]] = [[None] * m for _ in range(n)]

    dp[0][0] = 1.0 - sim[0][0]

    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            cell_cost = 1.0 - sim[i][j]
            best_cost = inf
            best_prev: tuple[int, int] | None = None

            # 1. Diagonal advance (preferred 1:1 step, zero repeat penalty)
            if i > 0 and j > 0:
                cand = dp[i - 1][j - 1] + cell_cost
                if cand < best_cost:
                    best_cost = cand
                    best_prev = (i - 1, j - 1)

            # 2. Original advances while translated stays (Chinese compressed 2 orig pages into 1)
            if i > 0:
                cand = dp[i - 1][j] + cell_cost + repeat_penalty
                if cand < best_cost:
                    best_cost = cand
                    best_prev = (i - 1, j)

            # 3. Translated advances while original stays (translated expanded 1 orig page into 2)
            if j > 0:
                cand = dp[i][j - 1] + cell_cost + repeat_penalty
                if cand < best_cost:
                    best_cost = cand
                    best_prev = (i, j - 1)

            dp[i][j] = best_cost
            parent[i][j] = best_prev

    # Backtrack from (n-1, m-1) -> (0, 0)
    path: list[tuple[int, int]] = []
    ci, cj = n - 1, m - 1
    while True:
        path.append((ci, cj))
        prev = parent[ci][cj]
        if prev is None:
            break
        ci, cj = prev
    path.reverse()
    return path


def build_document_alignment(
    original_pdf_path: str | Path,
    translated_pdf_path: str | Path,
    *,
    doc_ir: DocumentIR | None = None,
    synctex_index: SyncTexIndex | None = None,
    repeat_penalty: float = 0.30,
) -> DocumentAlignment:
    """Compute complete page & block content alignment between original and translated PDFs."""
    orig_p = Path(original_pdf_path).resolve()
    tr_p = Path(translated_pdf_path).resolve()

    orig_feats = _extract_pdf_features(orig_p)
    tr_feats = _extract_pdf_features(tr_p)
    n_orig = len(orig_feats)
    n_tr = len(tr_feats)

    block_alignments = _match_ir_blocks_to_pdfs(doc_ir, synctex_index, orig_feats, tr_feats)
    sim, landmarks = _compute_page_similarity_matrix(orig_feats, tr_feats, block_alignments)
    raw_pairs = align_pages_dp(sim, repeat_penalty=repeat_penalty)

    bilingual_pairs: list[AlignedPagePair] = []
    prev_i: int | None = None
    prev_j: int | None = None
    for i, j in raw_pairs:
        bilingual_pairs.append(
            AlignedPagePair(
                orig_page=i,
                tr_page=j,
                orig_repeated=(prev_i is not None and i == prev_i),
                tr_repeated=(prev_j is not None and j == prev_j),
                similarity=sim[i][j],
                shared_landmarks=landmarks.get((i, j), []),
            )
        )
        prev_i, prev_j = i, j

    # Build monotonic lookup tables orig_to_tr_page[i] and tr_to_orig_page[j]
    orig_to_tr: list[int] = [0] * n_orig
    by_orig: dict[int, list[int]] = {}
    by_tr: dict[int, list[int]] = {}
    for i, j in raw_pairs:
        by_orig.setdefault(i, []).append(j)
        by_tr.setdefault(j, []).append(i)

    for i in range(n_orig):
        cands = by_orig.get(i) or [min(i, max(n_tr - 1, 0))]
        best_j = max(cands, key=lambda jj: (sim[i][jj], -abs(jj - i)))
        if i > 0 and best_j < orig_to_tr[i - 1]:
            best_j = orig_to_tr[i - 1]
        orig_to_tr[i] = best_j

    tr_to_orig: list[int] = [0] * n_tr
    for j in range(n_tr):
        cands = by_tr.get(j) or [min(j, max(n_orig - 1, 0))]
        best_i = max(cands, key=lambda ii: (sim[ii][j], -abs(ii - j)))
        if j > 0 and best_i < tr_to_orig[j - 1]:
            best_i = tr_to_orig[j - 1]
        tr_to_orig[j] = best_i

    return DocumentAlignment(
        version=1,
        orig_fingerprint=pdf_file_fingerprint(orig_p),
        tr_fingerprint=pdf_file_fingerprint(tr_p),
        orig_num_pages=n_orig,
        tr_num_pages=n_tr,
        orig_pages=[pf.dim for pf in orig_feats],
        tr_pages=[pf.dim for pf in tr_feats],
        orig_to_tr_page=orig_to_tr,
        tr_to_orig_page=tr_to_orig,
        bilingual_pairs=bilingual_pairs,
        block_alignments=block_alignments,
    )


def build_alignment_from_similarity(
    sim: list[list[float]],
    *,
    repeat_penalty: float = 0.30,
) -> dict[str, Any]:
    """Helper for deterministic unit tests directly on synthetic similarity matrices."""
    pairs = align_pages_dp(sim, repeat_penalty=repeat_penalty)
    n_orig = len(sim)
    n_tr = len(sim[0]) if n_orig > 0 else 0
    by_orig: dict[int, list[int]] = {}
    by_tr: dict[int, list[int]] = {}
    for i, j in pairs:
        by_orig.setdefault(i, []).append(j)
        by_tr.setdefault(j, []).append(i)
    orig_to_tr = [
        max(by_orig.get(i, [0]), key=lambda jj: (sim[i][jj], -abs(jj - i)))
        for i in range(n_orig)
    ]
    tr_to_orig = [
        max(by_tr.get(j, [0]), key=lambda ii: (sim[ii][j], -abs(ii - j)))
        for j in range(n_tr)
    ]
    return {
        "pairs": pairs,
        "orig_to_tr": orig_to_tr,
        "tr_to_orig": tr_to_orig,
    }
