"""Core PDF evaluation metrics: BIoU, UTB, text-layer cleanliness, link/TOC, and style stats."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

import pdfplumber
import pymupdf

Rect = tuple[float, float, float, float]

MATCH_THRESHOLD = 0.5
TEXT_LAYER_WORD_RATIO_LIMIT = 3.0
TEXT_LAYER_CHAR_RATIO_LIMIT = 3.0
TEXT_LAYER_LATIN_EXPANSION_CHAR_LIMIT = 5.0
OOB_MARGIN_PT = 5.0
PLUMBER_TO_FITZ_SUSPICIOUS_RATIO = 2.5

_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_LATIN_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_HEBREW_RE = re.compile(r"[\u0590-\u05ff]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

_LATIN_TARGET_LANGS = frozenset(
    {
        "en",
        "fr",
        "de",
        "es",
        "it",
        "pt",
        "nl",
        "pl",
        "sv",
        "no",
        "da",
        "fi",
        "cs",
        "ro",
        "tr",
        "id",
        "ms",
        "vi",
    }
)
_CYRILLIC_TARGET_LANGS = frozenset({"ru", "uk", "bg", "sr", "mk"})
_ARABIC_TARGET_LANGS = frozenset({"ar", "fa", "ur"})
_HEBREW_TARGET_LANGS = frozenset({"he", "iw"})
_DEVANAGARI_TARGET_LANGS = frozenset({"hi", "mr", "ne"})
_PDF_STANDARD_NAMED_ACTIONS = frozenset({"NextPage", "PrevPage", "FirstPage", "LastPage"})

# V1 lesson #9: TeX / ACM bold font suffixes (LinLibertineTB, cmbx, bx10, -medi, etc.)
_BOLD_FONT_CI_RE = re.compile(
    r"(?:bold|heavy|black|demibold|semibold|extrabold|ultrabold|cmbx|bx\d|[-,_](?:medi|bold))",
    re.IGNORECASE,
)
_BOLD_FONT_CS_RE = re.compile(r"TBI?$")

_ITALIC_FONT_CI_RE = re.compile(
    r"(?:italic|oblique|slanted|cmti|cmsl|[-,_](?:ital|obl))",
    re.IGNORECASE,
)
_ITALIC_FONT_CS_RE = re.compile(r"(?:TI|TBI)$")

_MONO_FONT_RE = re.compile(
    r"(?:Mono|Courier|Consolas|Inconsolata|Typewriter|cmtt|lmtt|ectt|tt\d|Code|TT$)",
    re.IGNORECASE,
)


def _normalize_lang_code(lang: str) -> str:
    parts = [p for p in re.split(r"[-_]", lang.strip().lower()) if p]
    return parts[0] if parts else ""


def _validate_max_pages(max_pages: int | None) -> int | None:
    if max_pages is not None and max_pages < 1:
        raise ValueError(f"max_pages must be >= 1 when specified, got {max_pages}.")
    return max_pages


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bbox_iou(a: Rect, b: Rect) -> float:
    """Intersection-over-Union of two axis-aligned boxes (x0, y0, x1, y1)."""
    aw = max(0.0, a[2] - a[0])
    ah = max(0.0, a[3] - a[1])
    bw = max(0.0, b[2] - b[0])
    bh = max(0.0, b[3] - b[1])
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def biou_from_boxes(
    src_boxes: dict[int, list[dict[str, Any]]],
    out_boxes: dict[int, list[dict[str, Any]]],
    *,
    match_threshold: float = MATCH_THRESHOLD,
) -> dict[str, Any]:
    """Compute BabelDOC-compatible BIoU from normalized per-page block boxes."""
    per_page: list[dict[str, Any]] = []
    all_scores: list[float] = []

    for pno in sorted(src_boxes):
        a = [tuple(item["box"]) for item in src_boxes[pno]]
        b = [tuple(item["box"]) for item in out_boxes.get(pno, ())]
        if not a:
            continue
        best_scores = [max((bbox_iou(x, y) for y in b), default=0.0) for x in a]
        page_biou = sum(best_scores) / len(best_scores)
        page_matched = sum(1 for s in best_scores if s >= match_threshold) / len(best_scores)
        per_page.append(
            {
                "page": pno,
                "blocks": len(a),
                "out_blocks": len(b),
                "biou": round(page_biou, 6),
                "matched": round(page_matched, 6),
            }
        )
        all_scores.extend(best_scores)

    overall_biou = (sum(all_scores) / len(all_scores)) if all_scores else 0.0
    overall_matched = (
        sum(1 for s in all_scores if s >= match_threshold) / len(all_scores) if all_scores else 0.0
    )
    worst_pages = sorted(per_page, key=lambda p: p["biou"])[:3]

    return {
        "pages": len(per_page),
        "blocks": len(all_scores),
        "match_threshold": match_threshold,
        "biou": round(overall_biou, 6),
        "matched": round(overall_matched, 6),
        "per_page": per_page,
        "worst_pages": worst_pages,
    }


def _script_counts(text: str) -> dict[str, int]:
    han = len(_HAN_RE.findall(text))
    kana = len(_KANA_RE.findall(text))
    hangul = len(_HANGUL_RE.findall(text))
    cyrillic = len(_CYRILLIC_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    arabic = len(_ARABIC_RE.findall(text))
    hebrew = len(_HEBREW_RE.findall(text))
    greek = len(_GREEK_RE.findall(text))
    thai = len(_THAI_RE.findall(text))
    devanagari = len(_DEVANAGARI_RE.findall(text))
    total = (
        han + kana + hangul + cyrillic + latin + arabic + hebrew + greek + thai + devanagari
    )
    return {
        "han": han,
        "kana": kana,
        "hangul": hangul,
        "cyrillic": cyrillic,
        "latin": latin,
        "arabic": arabic,
        "hebrew": hebrew,
        "greek": greek,
        "thai": thai,
        "devanagari": devanagari,
        "total": total,
    }


def has_target_script(text: str, target_lang: str) -> bool:
    """Return True if `text` exhibits the expected script signature of `target_lang`.

    Guards against v1 bug #17 (`zh -> ja` missed translations): Japanese MUST contain
    Hiragana or Katakana rather than pure CJK Han characters.
    """
    code = _normalize_lang_code(target_lang)
    counts = _script_counts(text)
    if counts["total"] == 0:
        return False

    if code == "zh":
        # Pure Chinese or technical Chinese mixed with English terms, not Japanese prose with Kana
        cjk_total = counts["han"] + counts["kana"]
        if counts["kana"] >= 2 and cjk_total > 0 and (counts["kana"] / cjk_total) >= 0.12:
            return False
        return counts["han"] >= 2 and (counts["han"] / counts["total"]) >= 0.15

    if code == "ja":
        # Must include Kana to avoid treating untranslated Chinese as Japanese
        return counts["kana"] >= 1 and ((counts["kana"] + counts["han"]) / counts["total"]) >= 0.15

    if code == "ko":
        return counts["hangul"] >= 2 and (counts["hangul"] / counts["total"]) >= 0.15

    if code in _CYRILLIC_TARGET_LANGS:
        return counts["cyrillic"] >= 2 and (counts["cyrillic"] / counts["total"]) >= 0.20

    if code in _ARABIC_TARGET_LANGS:
        return counts["arabic"] >= 2 and (counts["arabic"] / counts["total"]) >= 0.20

    if code in _HEBREW_TARGET_LANGS:
        return counts["hebrew"] >= 2 and (counts["hebrew"] / counts["total"]) >= 0.20

    if code == "el":
        return counts["greek"] >= 2 and (counts["greek"] / counts["total"]) >= 0.20

    if code == "th":
        return counts["thai"] >= 2 and (counts["thai"] / counts["total"]) >= 0.20

    if code in _DEVANAGARI_TARGET_LANGS:
        return counts["devanagari"] >= 2 and (counts["devanagari"] / counts["total"]) >= 0.20

    if code in _LATIN_TARGET_LANGS:
        # CJK/non-Latin prose containing English technical acronyms (e.g. Transformer/BERT)
        # can easily exceed 50% raw Latin letters; require strong Latin script dominance.
        return counts["latin"] >= 4 and (counts["latin"] / counts["total"]) >= 0.80

    # Unknown language code: do not falsely claim pure Latin/English is translated
    return False


def untranslated_blocks(
    out_boxes: dict[int, list[dict[str, Any]]],
    target_lang: str = "zh",
    *,
    min_chars: int = 12,
    min_letters: int = 4,
) -> dict[str, Any]:
    """Compute UTB (Untranslated Text Blocks) on prose-length blocks."""
    total = 0
    flagged = 0
    per_page: list[dict[str, Any]] = []

    for pno in sorted(out_boxes):
        p_total = 0
        p_flagged = 0
        for item in out_boxes[pno]:
            text = (item.get("text") or "").strip()
            if len(text) < min_chars:
                continue
            counts = _script_counts(text)
            if counts["total"] < min_letters:
                # Skip purely numeric/symbolic table cells or punctuation blocks
                continue
            p_total += 1
            if not has_target_script(text, target_lang):
                p_flagged += 1
        total += p_total
        flagged += p_flagged
        per_page.append(
            {
                "page": pno,
                "blocks": p_total,
                "untranslated": p_flagged,
                "ratio": round(p_flagged / p_total, 6) if p_total else 0.0,
            }
        )

    page_count = max(len(out_boxes), 1)
    return {
        "target_lang": target_lang,
        "min_chars": min_chars,
        "blocks": total,
        "untranslated": flagged,
        "ratio": round(flagged / total, 6) if total else 0.0,
        "per_page_avg": round(flagged / page_count, 4),
        "per_page": per_page,
    }


def is_bold_span(font_name: str, flags: int) -> bool:
    """Detect bold spans using both PDF flags and TeX/ACM font-name conventions."""
    if flags & 16:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_BOLD_FONT_CI_RE.search(cleaned) or _BOLD_FONT_CS_RE.search(cleaned))


def is_italic_span(font_name: str, flags: int) -> bool:
    """Detect italic/oblique spans using PDF flags and font-name heuristics."""
    if flags & 2:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_ITALIC_FONT_CI_RE.search(cleaned) or _ITALIC_FONT_CS_RE.search(cleaned))


def is_monospace_span(font_name: str, flags: int) -> bool:
    """Detect monospace spans using PDF flags and common monospace font families."""
    if flags & 8:
        return True
    cleaned = font_name.split("+", 1)[-1] if "+" in font_name else font_name
    return bool(_MONO_FONT_RE.search(cleaned))


def extract_page_boxes(
    pdf_path: str | Path,
    *,
    max_pages: int | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Extract normalized per-page text blocks from a PDF using PyMuPDF."""
    _validate_max_pages(max_pages)
    out: dict[int, list[dict[str, Any]]] = {}
    doc = pymupdf.open(str(pdf_path))
    try:
        limit = len(doc) if max_pages is None else min(len(doc), max_pages)
        for pno in range(limit):
            page = doc[pno]
            w = max(float(page.rect.width), 1.0)
            h = max(float(page.rect.height), 1.0)
            blocks: list[dict[str, Any]] = []
            for blk in page.get_text("blocks"):
                # Tuple format: (x0, y0, x1, y1, text, block_no, block_type)
                x0, y0, x1, y1, text, _bno, btype = blk
                if btype != 0:
                    continue
                cleaned_text = (text or "").strip()
                if not cleaned_text or x1 <= x0 or y1 <= y0:
                    continue
                blocks.append(
                    {
                        "box": (x0 / w, y0 / h, x1 / w, y1 / h),
                        "text": cleaned_text,
                    }
                )
            out[pno] = blocks
    finally:
        doc.close()
    return out


def evaluate_text_layer_cleanliness(
    pdf_path: str | Path,
    *,
    max_pages: int | None = None,
    page_indices: Sequence[int] | None = None,
    oob_margin_pt: float = OOB_MARGIN_PT,
    suspicious_ratio: float = PLUMBER_TO_FITZ_SUSPICIOUS_RATIO,
) -> dict[str, Any]:
    """Inspect PDF text layer with both PyMuPDF and pdfplumber to catch XObject ghost text."""
    _validate_max_pages(max_pages)
    fitz_doc = pymupdf.open(str(pdf_path))
    per_page: list[dict[str, Any]] = []
    flagged_pages: list[dict[str, Any]] = []
    total_fitz_words = 0
    total_plumber_words = 0
    total_fitz_chars = 0
    total_plumber_chars = 0
    total_oob_words = 0
    total_xobjects = 0

    try:
        with pdfplumber.open(str(pdf_path)) as plumber_doc:
            total_avail = min(len(fitz_doc), len(plumber_doc.pages))
            if page_indices is not None:
                target_pages = sorted({int(p) for p in page_indices if 0 <= int(p) < total_avail})
                if max_pages is not None:
                    target_pages = target_pages[:max_pages]
            else:
                limit = total_avail if max_pages is None else min(total_avail, max_pages)
                target_pages = list(range(limit))

            for pno in target_pages:
                fpage = fitz_doc[pno]
                ppage = plumber_doc.pages[pno]
                pw = float(ppage.width)
                ph = float(ppage.height)

                f_words = fpage.get_text("words")
                p_words = ppage.extract_words()
                xobjs = fpage.get_xobjects()
                ppage.flush_cache()

                n_fitz = len(f_words)
                n_plumber = len(p_words)
                c_fitz = sum(len(str(w[4])) for w in f_words)
                c_plumber = sum(len(str(w.get("text") or "")) for w in p_words)
                n_xobjs = len(xobjs)

                oob = 0
                for word in p_words:
                    wx0 = float(word.get("x0", 0.0))
                    wx1 = float(word.get("x1", 0.0))
                    wtop = float(word.get("top", 0.0))
                    wbot = float(word.get("bottom", 0.0))
                    if (
                        wx0 < -oob_margin_pt
                        or wx1 > pw + oob_margin_pt
                        or wtop < -oob_margin_pt
                        or wbot > ph + oob_margin_pt
                    ):
                        oob += 1

                word_ratio = n_plumber / max(n_fitz, 1) if (n_fitz > 0 or n_plumber > 0) else 1.0
                char_ratio = c_plumber / max(c_fitz, 1) if (c_fitz > 0 or c_plumber > 0) else 1.0
                oob_ratio = oob / max(n_plumber, 1) if n_plumber > 0 else 0.0

                reasons: list[str] = []
                # Use character ratio (not word ratio alone) so rotated/narrow table columns
                # where pdfplumber splits letters into 1-char tokens do not false-positive
                # while true XObject whole-page ghost-text leaks still explode char_ratio.
                if c_plumber >= 200 and char_ratio > suspicious_ratio:
                    reasons.append(
                        f"plumber_to_fitz_char_ratio={char_ratio:.2f}>{suspicious_ratio:.2f}"
                    )
                if oob >= 20 and oob_ratio > 0.05:
                    reasons.append(f"out_of_bounds_words={oob} ({oob_ratio:.1%})")

                entry = {
                    "page": pno,
                    "fitz_words": n_fitz,
                    "pdfplumber_words": n_plumber,
                    "fitz_chars": c_fitz,
                    "pdfplumber_chars": c_plumber,
                    "plumber_to_fitz_word_ratio": round(word_ratio, 4),
                    "plumber_to_fitz_char_ratio": round(char_ratio, 4),
                    "out_of_bounds_words": oob,
                    "out_of_bounds_ratio": round(oob_ratio, 6),
                    "xobject_count": n_xobjs,
                    "clean": len(reasons) == 0,
                    "reasons": reasons,
                }
                per_page.append(entry)
                if reasons:
                    flagged_pages.append({"page": pno, "reasons": reasons})

                total_fitz_words += n_fitz
                total_plumber_words += n_plumber
                total_fitz_chars += c_fitz
                total_plumber_chars += c_plumber
                total_oob_words += oob
                total_xobjects += n_xobjs
    finally:
        fitz_doc.close()

    max_word_ratio = max((p["plumber_to_fitz_word_ratio"] for p in per_page), default=0.0)
    max_char_ratio = max((p["plumber_to_fitz_char_ratio"] for p in per_page), default=0.0)
    return {
        "pages": len(per_page),
        "fitz_words_total": total_fitz_words,
        "pdfplumber_words_total": total_plumber_words,
        "fitz_chars_total": total_fitz_chars,
        "pdfplumber_chars_total": total_plumber_chars,
        "out_of_bounds_words_total": total_oob_words,
        "xobjects_total": total_xobjects,
        "max_plumber_to_fitz_word_ratio": round(max_word_ratio, 4),
        "max_plumber_to_fitz_char_ratio": round(max_char_ratio, 4),
        "is_clean": len(flagged_pages) == 0,
        "flagged_pages": flagged_pages,
        "per_page": per_page,
    }


def compare_text_layer_cleanliness(
    src_clean: dict[str, Any],
    out_clean: dict[str, Any],
    *,
    target_lang: str | None = None,
    max_word_ratio: float = TEXT_LAYER_WORD_RATIO_LIMIT,
    max_char_ratio: float | None = None,
) -> dict[str, Any]:
    """Compare translated PDF text-layer cleanliness against source PDF (v1 ghost-text guard).

    Uses character-level ratios when available so clean CJK->Latin translations (whose
    space-delimited word count legitimately expands 5x-10x) do not false-positive, while
    XObject ghost-text leaks are caught via both dual-engine divergence and char bloat.
    """
    src_map = {p["page"]: p for p in src_clean.get("per_page", [])}
    out_map = {p["page"]: p for p in out_clean.get("per_page", [])}
    target_code = _normalize_lang_code(target_lang) if target_lang else ""
    is_latin_target = target_code in _LATIN_TARGET_LANGS

    if max_char_ratio is not None:
        effective_char_limit = max_char_ratio
    elif is_latin_target:
        effective_char_limit = TEXT_LAYER_LATIN_EXPANSION_CHAR_LIMIT
    else:
        effective_char_limit = TEXT_LAYER_CHAR_RATIO_LIMIT

    leaked_pages: list[dict[str, Any]] = []
    max_out_to_src_word = 0.0
    max_out_to_src_char = 0.0
    used_char_comparison = False

    for pno in sorted(out_map):
        out_p = out_map[pno]
        src_p = src_map.get(pno)
        reasons: list[str] = []

        if out_p.get("clean") is False:
            reasons.extend(out_p.get("reasons") or ["single_pdf_text_layer_unclean"])

        word_ratio: float | None = None
        char_ratio: float | None = None

        if src_p is not None:
            if "pdfplumber_words" in src_p and "pdfplumber_words" in out_p:
                n_src = src_p["pdfplumber_words"]
                n_out = out_p["pdfplumber_words"]
                word_ratio = n_out / max(n_src, 50)
                max_out_to_src_word = max(max_out_to_src_word, word_ratio)

            if "pdfplumber_chars" in src_p and "pdfplumber_chars" in out_p:
                used_char_comparison = True
                c_src = src_p["pdfplumber_chars"]
                c_out = out_p["pdfplumber_chars"]
                char_ratio = c_out / max(c_src, 200)
                max_out_to_src_char = max(max_out_to_src_char, char_ratio)
                if char_ratio > effective_char_limit:
                    reasons.append(
                        f"out_to_src_char_ratio={char_ratio:.2f}>{effective_char_limit:.2f}"
                    )
            elif word_ratio is not None and word_ratio > max_word_ratio:
                reasons.append(f"out_to_src_word_ratio={word_ratio:.2f}>{max_word_ratio:.2f}")

        if reasons:
            entry: dict[str, Any] = {
                "page": pno,
                "reasons": reasons,
            }
            if src_p is not None and "pdfplumber_words" in src_p and "pdfplumber_words" in out_p:
                entry["src_words"] = src_p["pdfplumber_words"]
                entry["out_words"] = out_p["pdfplumber_words"]
            if word_ratio is not None:
                entry["ratio"] = round(word_ratio, 4)
            if src_p is not None and "pdfplumber_chars" in src_p and "pdfplumber_chars" in out_p:
                entry["src_chars"] = src_p["pdfplumber_chars"]
                entry["out_chars"] = out_p["pdfplumber_chars"]
            if char_ratio is not None:
                entry["char_ratio"] = round(char_ratio, 4)
            leaked_pages.append(entry)

    return {
        "comparison_mode": "chars" if used_char_comparison else "words",
        "max_char_ratio_limit": effective_char_limit,
        "max_out_to_src_char_ratio": round(max_out_to_src_char, 4),
        "max_word_ratio_limit": max_word_ratio,
        "max_out_to_src_word_ratio": round(max_out_to_src_word, 4),
        "leaked_pages": leaked_pages,
        "out_clean": bool(out_clean.get("is_clean", False)) and len(leaked_pages) == 0,
    }


def evaluate_links_and_toc(
    pdf_path: str | Path,
    *,
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Audit PDF table of contents (bookmarks) and internal/external link integrity."""
    _validate_max_pages(max_pages)
    doc = pymupdf.open(str(pdf_path))
    try:
        total_pages = len(doc)
        limit = total_pages if max_pages is None else min(total_pages, max_pages)
        resolved_names = doc.resolve_names()

        toc = doc.get_toc(simple=True)
        toc_valid = 0
        toc_invalid = 0
        toc_max_level = 0
        for entry in toc:
            level, _title, page_1based = entry[0], entry[1], entry[2]
            toc_max_level = max(toc_max_level, int(level))
            if 1 <= int(page_1based) <= total_pages:
                toc_valid += 1
            else:
                toc_invalid += 1

        links_total = 0
        links_goto_total = 0
        links_goto_valid = 0
        links_goto_broken = 0
        links_uri = 0
        links_named = 0
        links_named_valid = 0
        links_named_broken = 0
        links_other = 0

        for pno in range(limit):
            for link in doc[pno].get_links():
                links_total += 1
                kind = link.get("kind")
                if kind == pymupdf.LINK_GOTO:
                    links_goto_total += 1
                    target_page = link.get("page")
                    if isinstance(target_page, int) and 0 <= target_page < total_pages:
                        links_goto_valid += 1
                    else:
                        links_goto_broken += 1
                elif kind == pymupdf.LINK_URI:
                    links_uri += 1
                elif kind == pymupdf.LINK_NAMED:
                    links_named += 1
                    target_page = link.get("page")
                    if isinstance(target_page, int):
                        if 0 <= target_page < total_pages:
                            links_named_valid += 1
                        else:
                            links_named_broken += 1
                    else:
                        dest_name = link.get("nameddest") or link.get("name")
                        if dest_name in _PDF_STANDARD_NAMED_ACTIONS:
                            links_named_valid += 1
                        elif dest_name and dest_name in resolved_names:
                            dest_info = resolved_names[dest_name]
                            dest_page = (
                                dest_info.get("page") if isinstance(dest_info, dict) else None
                            )
                            if dest_page is None or (
                                isinstance(dest_page, int) and 0 <= dest_page < total_pages
                            ):
                                links_named_valid += 1
                            else:
                                links_named_broken += 1
                        else:
                            links_named_broken += 1
                else:
                    links_other += 1
    finally:
        doc.close()

    internal_valid_all = links_goto_valid + links_named_valid
    internal_broken_all = links_goto_broken + links_named_broken
    return {
        "pages_scanned": limit,
        "total_pages": total_pages,
        "toc_count": len(toc),
        "toc_valid": toc_valid,
        "toc_invalid": toc_invalid,
        "toc_max_level": toc_max_level,
        "links_total": links_total,
        "links_internal_goto": links_goto_total,
        "links_internal_valid": links_goto_valid,
        "links_internal_broken": links_goto_broken,
        "links_uri": links_uri,
        "links_named": links_named,
        "links_named_valid": links_named_valid,
        "links_named_broken": links_named_broken,
        "links_internal_all_valid": internal_valid_all,
        "links_internal_all_broken": internal_broken_all,
        "links_other": links_other,
        "integrity_ok": toc_invalid == 0 and internal_broken_all == 0,
    }


def compare_links_and_toc(src_lt: dict[str, Any], out_lt: dict[str, Any]) -> dict[str, Any]:
    """Compute link and TOC retention ratios between source and translated PDFs."""
    src_toc = src_lt["toc_valid"]
    out_toc = out_lt["toc_valid"]
    toc_retention = (out_toc / src_toc) if src_toc > 0 else 1.0

    src_internal = src_lt.get("links_internal_all_valid", src_lt["links_internal_valid"])
    out_internal = out_lt.get("links_internal_all_valid", out_lt["links_internal_valid"])
    internal_retention = (out_internal / src_internal) if src_internal > 0 else 1.0

    src_uri = src_lt["links_uri"]
    out_uri = out_lt["links_uri"]
    uri_retention = (out_uri / src_uri) if src_uri > 0 else 1.0

    return {
        "toc_retention_ratio": round(toc_retention, 6),
        "internal_link_retention_ratio": round(internal_retention, 6),
        "uri_link_retention_ratio": round(uri_retention, 6),
        "out_toc_invalid": out_lt["toc_invalid"],
        "out_internal_broken": out_lt.get(
            "links_internal_all_broken", out_lt["links_internal_broken"]
        ),
    }


def evaluate_style_stats(
    pdf_path: str | Path,
    *,
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Extract typography, font hierarchy, rich-style, image, and rotation statistics."""
    _validate_max_pages(max_pages)
    doc = pymupdf.open(str(pdf_path))
    total_spans = 0
    total_chars = 0
    bold_spans = 0
    bold_chars = 0
    italic_spans = 0
    italic_chars = 0
    mono_spans = 0
    mono_chars = 0
    sup_spans = 0
    non_black_spans = 0
    image_count = 0

    font_char_counts: Counter[str] = Counter()
    size_char_counts: Counter[float] = Counter()
    all_span_sizes: list[float] = []
    colors: set[str] = set()
    rotated_pages: list[dict[str, int]] = []
    page_sizes: Counter[str] = Counter()

    try:
        limit = len(doc) if max_pages is None else min(len(doc), max_pages)
        for pno in range(limit):
            page = doc[pno]
            if page.rotation != 0:
                rotated_pages.append({"page": pno, "rotation": int(page.rotation)})
            page_sizes[f"{page.rect.width:.1f}x{page.rect.height:.1f}"] += 1
            image_count += len(page.get_images(full=True))

            raw_dict = page.get_text("dict")
            for block in raw_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text") or ""
                        visible = text.strip()
                        if not visible:
                            continue
                        n_chars = len(visible)
                        font_name = str(span.get("font") or "")
                        flags = int(span.get("flags") or 0)
                        size = round(float(span.get("size") or 0.0), 2)
                        color_int = int(span.get("color") or 0)
                        color_hex = f"#{color_int & 0xFFFFFF:06X}"

                        total_spans += 1
                        total_chars += n_chars
                        font_char_counts[font_name] += n_chars
                        if size > 0.0:
                            size_char_counts[size] += n_chars
                            all_span_sizes.append(size)
                        colors.add(color_hex)
                        if color_hex != "#000000":
                            non_black_spans += 1

                        if is_bold_span(font_name, flags):
                            bold_spans += 1
                            bold_chars += n_chars
                        if is_italic_span(font_name, flags):
                            italic_spans += 1
                            italic_chars += n_chars
                        if is_monospace_span(font_name, flags):
                            mono_spans += 1
                            mono_chars += n_chars
                        if flags & 1:
                            sup_spans += 1
    finally:
        doc.close()

    size_min = min(all_span_sizes) if all_span_sizes else 0.0
    size_max = max(all_span_sizes) if all_span_sizes else 0.0
    size_median = round(float(median(all_span_sizes)), 2) if all_span_sizes else 0.0
    size_mode = size_char_counts.most_common(1)[0][0] if size_char_counts else 0.0

    top_fonts = [
        {"font": name, "chars": count} for name, count in font_char_counts.most_common(10)
    ]

    return {
        "pages_scanned": limit,
        "total_spans": total_spans,
        "total_chars": total_chars,
        "unique_fonts_count": len(font_char_counts),
        "top_fonts": top_fonts,
        "font_size_min": size_min,
        "font_size_max": size_max,
        "font_size_median": size_median,
        "font_size_mode": size_mode,
        "font_size_spread": round(size_max - size_min, 2),
        "bold_spans": bold_spans,
        "bold_char_ratio": round(bold_chars / total_chars, 6) if total_chars else 0.0,
        "italic_spans": italic_spans,
        "italic_char_ratio": round(italic_chars / total_chars, 6) if total_chars else 0.0,
        "monospace_spans": mono_spans,
        "monospace_char_ratio": round(mono_chars / total_chars, 6) if total_chars else 0.0,
        "superscript_spans": sup_spans,
        "non_black_spans": non_black_spans,
        "unique_colors_count": len(colors),
        "image_count": image_count,
        "rotated_pages": rotated_pages,
        "page_dimensions": dict(page_sizes),
    }


def compare_style_stats(src_style: dict[str, Any], out_style: dict[str, Any]) -> dict[str, Any]:
    """Compare style retention and heading font-size hierarchy between source and output PDFs."""
    src_bold = src_style["bold_char_ratio"]
    out_bold = out_style["bold_char_ratio"]
    bold_ratio_retention = (out_bold / src_bold) if src_bold > 0 else 1.0

    src_italic = src_style["italic_char_ratio"]
    out_italic = out_style["italic_char_ratio"]
    italic_ratio_retention = (out_italic / src_italic) if src_italic > 0 else 1.0

    src_spread = src_style["font_size_spread"]
    out_spread = out_style["font_size_spread"]
    spread_retention = (out_spread / src_spread) if src_spread > 0 else 1.0

    return {
        "bold_ratio_retention": round(bold_ratio_retention, 6),
        "italic_ratio_retention": round(italic_ratio_retention, 6),
        "font_size_spread_retention": round(spread_retention, 6),
        "out_font_size_mode": out_style["font_size_mode"],
        "src_font_size_mode": src_style["font_size_mode"],
    }


def profile_pdf_baseline(
    pdf_path: str | Path,
    *,
    target_lang: str = "zh",
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Compute complete M0 single-PDF baseline metrics for a golden benchmark document."""
    _validate_max_pages(max_pages)
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark PDF not found: {path}")

    boxes = extract_page_boxes(path, max_pages=max_pages)
    self_biou = biou_from_boxes(boxes, boxes)
    self_utb = untranslated_blocks(boxes, target_lang=target_lang)
    cleanliness = evaluate_text_layer_cleanliness(path, max_pages=max_pages)
    links_toc = evaluate_links_and_toc(path, max_pages=max_pages)
    style = evaluate_style_stats(path, max_pages=max_pages)

    return {
        "path": str(path),
        "file_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "pages": links_toc["pages_scanned"],
        "total_pages": links_toc["total_pages"],
        "blocks": self_biou["blocks"],
        "self_biou": self_biou["biou"],
        "self_biou_matched": self_biou["matched"],
        "self_utb": {
            "target_lang": self_utb["target_lang"],
            "blocks": self_utb["blocks"],
            "untranslated": self_utb["untranslated"],
            "ratio": self_utb["ratio"],
            "per_page_avg": self_utb["per_page_avg"],
        },
        "text_layer_cleanliness": cleanliness,
        "links_and_toc": links_toc,
        "style_stats": style,
    }


def evaluate_translation_pair(
    src_path: str | Path,
    out_path: str | Path,
    *,
    target_lang: str = "zh",
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Run full paired evaluation on (source PDF, translated PDF)."""
    _validate_max_pages(max_pages)
    src = Path(src_path)
    out = Path(out_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source PDF not found: {src}")
    if not out.is_file():
        raise FileNotFoundError(f"Output PDF not found: {out}")

    src_boxes = extract_page_boxes(src, max_pages=max_pages)
    out_boxes = extract_page_boxes(out, max_pages=max_pages)
    biou = biou_from_boxes(src_boxes, out_boxes)
    utb = untranslated_blocks(out_boxes, target_lang=target_lang)

    src_clean = evaluate_text_layer_cleanliness(src, max_pages=max_pages)
    out_clean = evaluate_text_layer_cleanliness(out, max_pages=max_pages)
    clean_cmp = compare_text_layer_cleanliness(src_clean, out_clean, target_lang=target_lang)

    src_lt = evaluate_links_and_toc(src, max_pages=max_pages)
    out_lt = evaluate_links_and_toc(out, max_pages=max_pages)
    lt_cmp = compare_links_and_toc(src_lt, out_lt)

    src_style = evaluate_style_stats(src, max_pages=max_pages)
    out_style = evaluate_style_stats(out, max_pages=max_pages)
    style_cmp = compare_style_stats(src_style, out_style)

    return {
        "source_path": str(src),
        "output_path": str(out),
        "target_lang": target_lang,
        "biou": biou,
        "utb": utb,
        "text_layer_cleanliness": {
            "source_clean": src_clean["is_clean"],
            "output_clean": out_clean["is_clean"],
            "comparison": clean_cmp,
        },
        "links_and_toc": {
            "source": src_lt,
            "output": out_lt,
            "comparison": lt_cmp,
        },
        "style_stats": {
            "source": src_style,
            "output": out_style,
            "comparison": style_cmp,
        },
    }
