"""Reproducible Track B (Deep PDF Understanding & Rich Typesetting) golden benchmark runner.

Runs end-to-end Track B translation (in-place translated PDF, 2-pass side-by-side bilingual
PDF, and reflowable bilingual HTML) on BOTH read-only legacy golden benchmark PDFs:
1. `robot_peer_failures` (15p Science Robotics 2-col, formulas, figures, numbered refs)
2. `music_therapy_chi` (21p ACM CHI `acmart`, `LinLibertineTB` bold, same-size headings,
   `LINK_NAMED` internal links, running headers, bracket refs)

Uses the realistic ASCII/technical Chinese translator (guarding v1 lesson #24) and evaluates
BIoU, UTB, dual-engine text-layer cleanliness (ghost-text guard #1), TOC & link retention
(in-place AND side-by-side bilingual #6), and rich style hierarchy preservation (#9, #10),
persisting aggregate metrics atomically to `benchmarks/baselines/m3_pdf_baseline.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.brain.client import MockLLMClient  # noqa: E402
from app.brain.pipeline import TranslationBrain  # noqa: E402
from app.config import AppConfig, discover_legacy_repo_root  # noqa: E402
from app.db.database import WorkbenchDB  # noqa: E402
from app.ir.enums import BlockType  # noqa: E402
from app.tracks.pdf import PdfPipelineOptions, TrackBPdfPipeline  # noqa: E402
from eval.benchmark_latex import realistic_zh_mock_handler  # noqa: E402
from eval.console import atomic_write_json, safe_print  # noqa: E402
from eval.metrics import (  # noqa: E402
    compare_links_and_toc,
    evaluate_links_and_toc,
    evaluate_text_layer_cleanliness,
    evaluate_translation_pair,
    extract_page_boxes,
    has_target_script,
)

_legacy_root = discover_legacy_repo_root()
DEFAULT_LEGACY_ORIGINALS = (
    (_legacy_root / "documents" / "originals")
    if _legacy_root is not None
    else (_REPO_ROOT / "benchmarks" / "private" / "originals")
)

DEFAULT_PDF_BENCHMARKS: list[dict[str, str]] = [
    {
        "id": "robot_peer_failures",
        "title": "Observing a robot peer's failures facilitates students' classroom learning",
        "filename": (
            "Observing a robot peer's failures facilitates students' classroom learning.pdf"
        ),
        "v1_notes": "v1 baseline: BIoU=0.515, UTB=6.4%, regression floor BIoU>=0.42 / UTB<=12%",
    },
    {
        "id": "music_therapy_chi",
        "title": (
            "Understanding Human-AI Collaboration in Music Therapy Through Co-Design "
            "with Therapists"
        ),
        "filename": (
            "1. Understanding Human-AI Collaboration in Music Therapy Through Co-Design "
            "with Therapists.pdf"
        ),
        "v1_notes": "v1 side-by-side bilingual had toc=0, links=0; LinLibertineTB bold",
    },
]


async def evaluate_single_pdf_benchmark(
    spec: dict[str, str],
    *,
    originals_dir: Path,
    private_out_root: Path,
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Run full Track B pipeline + eval harness on one golden PDF."""
    bid = spec["id"]
    pdf_path = originals_dir / spec["filename"]
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Golden PDF benchmark missing: {pdf_path}")

    out_dir = private_out_root / bid
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "bench.db"
    if db_path.exists():
        db_path.unlink()

    t0 = time.perf_counter()
    db = WorkbenchDB(db_path)
    try:
        cfg = AppConfig(
            provider="custom",
            api_key="mock-bench",
            base_url="http://mock.local",
            model="mock-zh-realistic",
            source_lang="en",
            target_lang="zh",
            auto_glossary=False,
            batch_size=12,
            max_concurrency=4,
            use_tm_cache=False,
            db_path=str(db_path),
        )
        brain = TranslationBrain(
            db=db,
            config=cfg,
            llm_client=MockLLMClient(handler=realistic_zh_mock_handler),
        )
        pipeline = TrackBPdfPipeline(brain)
        opts = PdfPipelineOptions(
            source_lang="en",
            target_lang="zh",
            enable_yolo=True,
            enable_tables=True,
            merge_cross_column=True,
            max_pages=max_pages,
            build_translated=True,
            build_bilingual=True,
            bilingual_layout="side_by_side",
            build_bilingual_html=True,
            save_ir_json=True,
        )
        res = await pipeline.run(
            pdf_path,
            out_dir,
            options=opts,
            output_stem=bid,
        )
    finally:
        db.close()

    elapsed = round(time.perf_counter() - t0, 2)
    assert res.translated_render is not None
    assert res.bilingual_render is not None

    tr_pdf = Path(res.translated_render.output_path)
    bi_pdf = Path(res.bilingual_render.output_path)

    # Full paired evaluation on in-place translated PDF
    pair_eval = evaluate_translation_pair(
        pdf_path,
        tr_pdf,
        target_lang="zh",
        max_pages=max_pages,
    )

    # Side-by-side bilingual PDF link, TOC, and text-layer cleanliness evaluation
    src_lt = pair_eval["links_and_toc"]["source"]
    tr_clean_detail = evaluate_text_layer_cleanliness(tr_pdf, max_pages=max_pages)
    bi_lt = evaluate_links_and_toc(bi_pdf, max_pages=max_pages)
    bi_lt_cmp = compare_links_and_toc(src_lt, bi_lt)
    bi_clean = evaluate_text_layer_cleanliness(bi_pdf, max_pages=max_pages)

    # Compute body-only UTB:
    # 1. `utb_body_pages`: raw PyMuPDF blocks on non-reference pages (includes running headers,
    #    footers, and side-margin watermarks kept intentionally untouched per v1 lesson #14).
    # 2. `utb_body_content`: true body prose/headings/captions/tables excluding intentionally
    #    untouched running headers/footers, references, display equations, figures, and
    #    vertical margin watermarks (apples-to-apples with v1's `parse_pdf`-filtered UTB).
    ref_pages: set[int] = set()
    page_dims = {
        p.page_index: (max(float(p.width), 1.0), max(float(p.height), 1.0))
        for p in res.doc.pages
    }
    excluded_norm_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for blk in res.doc.blocks:
        if (
            blk.block_type == BlockType.REFERENCE
            and blk.anchors
            and blk.anchors[0].page_index is not None
        ):
            ref_pages.add(blk.anchors[0].page_index)
        if (
            blk.block_type
            in {
                BlockType.HEADER_FOOTER,
                BlockType.REFERENCE,
                BlockType.EQUATION_DISPLAY,
                BlockType.FIGURE,
            }
            or blk.non_translatable_reason == "literal_url_or_email"
        ):
            for anc in blk.anchors:
                if anc.page_index is not None and anc.bbox is not None:
                    pw, ph = page_dims.get(anc.page_index, (612.0, 792.0))
                    excluded_norm_boxes.setdefault(anc.page_index, []).append(
                        (
                            anc.bbox.x0 / pw,
                            anc.bbox.y0 / ph,
                            anc.bbox.x1 / pw,
                            anc.bbox.y1 / ph,
                        )
                    )

    non_ref_utb_blocks = 0
    non_ref_utb_flagged = 0
    for p_entry in pair_eval["utb"]["per_page"]:
        if p_entry["page"] not in ref_pages:
            non_ref_utb_blocks += p_entry["blocks"]
            non_ref_utb_flagged += p_entry["untranslated"]
    body_utb_ratio = (
        round(non_ref_utb_flagged / non_ref_utb_blocks, 6)
        if non_ref_utb_blocks
        else 0.0
    )

    out_boxes = extract_page_boxes(tr_pdf, max_pages=max_pages)
    content_blocks = 0
    content_untranslated = 0
    excluded_margin_or_hf = 0
    for pno, blks in sorted(out_boxes.items()):
        if pno in ref_pages:
            continue
        excl = excluded_norm_boxes.get(pno, ())
        for item in blks:
            txt = (item.get("text") or "").strip()
            if len(txt) < 12 or sum(1 for ch in txt if ch.isalpha()) < 4:
                continue
            bx0, by0, bx1, by1 = item["box"]
            bw = max(bx1 - bx0, 1e-6)
            bh = max(by1 - by0, 1e-6)
            b_area = bw * bh
            is_side_watermark = (bx1 <= 0.065 or bx0 >= 0.935) and bh > bw * 2.5
            # Check individual overlap/containment OR horizontally-merged header/footer strips
            # (e.g. PyMuPDF joining left & right running header halves into one full-width line).
            same_strip_excl = [
                (ex0, ey0, ex1, ey1)
                for ex0, ey0, ex1, ey1 in excl
                if (
                    min(by1, ey1) - max(by0, ey0)
                    >= 0.55 * min(bh, max(ey1 - ey0, 1e-6))
                    and min(bx1, ex1) - max(bx0, ex0) > 0.0
                )
            ]
            in_margin_strip = (
                (by1 <= 0.11 or by0 >= 0.89)
                and bh <= 0.035
                and len(same_strip_excl) >= 1
            )
            in_excluded = (
                is_side_watermark
                or in_margin_strip
                or any(
                    (
                        max(0.0, min(bx1, ex1) - max(bx0, ex0))
                        * max(0.0, min(by1, ey1) - max(by0, ey0))
                        / b_area
                        >= 0.35
                    )
                    or (
                        ex0 - 0.01 <= (bx0 + bx1) * 0.5 <= ex1 + 0.01
                        and ex1 - ex0 > 0.0
                        and ey0 - 0.01 <= (by0 + by1) * 0.5 <= ey1 + 0.01
                    )
                    for ex0, ey0, ex1, ey1 in excl
                )
            )
            if in_excluded:
                excluded_margin_or_hf += 1
                continue
            content_blocks += 1
            if not has_target_script(txt, "zh"):
                content_untranslated += 1
    body_content_utb_ratio = (
        round(content_untranslated / content_blocks, 6) if content_blocks else 0.0
    )

    all_blocks = res.doc.iter_all_blocks()
    btype_counts: dict[str, int] = {}
    for b in all_blocks:
        btype_counts[b.block_type.value] = btype_counts.get(b.block_type.value, 0) + 1
    st = res.translation_result.stage3_stats if res.translation_result else None

    return {
        "id": bid,
        "title": spec["title"],
        "v1_notes": spec["v1_notes"],
        "pages_evaluated": pair_eval["biou"]["pages"],
        "elapsed_seconds": elapsed,
        "ir_summary": {
            "sections_count": len(res.doc.sections),
            "blocks_total": len(all_blocks),
            "blocks_translatable": sum(1 for b in all_blocks if b.translatable),
            "block_type_counts": btype_counts,
            "tables_count": btype_counts.get("table", 0),
            "reference_pages": sorted(ref_pages),
            "yolo_enabled": bool(res.doc.metadata.extra.get("yolo_enabled")),
        },
        "brain_stats": {
            "total_translatable": st.total_translatable if st else 0,
            "translated_blocks": st.translated_blocks if st else 0,
            "failed_blocks": st.failed_blocks if st else 0,
            "tag_failures": st.tag_failures if st else 0,
        },
        "translated_pdf": {
            "render": {
                "blocks_rendered": res.translated_render.blocks_rendered,
                "table_cells_rendered": res.translated_render.table_cells_rendered,
                "formulas_stamped": res.translated_render.formulas_stamped,
                "links_reanchored": res.translated_render.links_reanchored,
                "links_preserved": res.translated_render.links_preserved,
                "toc_entries_written": res.translated_render.toc_entries_written,
                "warnings_count": len(res.translated_render.warnings),
            },
            "biou": pair_eval["biou"]["biou"],
            "biou_matched": pair_eval["biou"]["matched"],
            "biou_worst_pages": pair_eval["biou"]["worst_pages"],
            "utb_all_pages": {
                "blocks": pair_eval["utb"]["blocks"],
                "untranslated": pair_eval["utb"]["untranslated"],
                "ratio": pair_eval["utb"]["ratio"],
                "per_page_avg": pair_eval["utb"]["per_page_avg"],
            },
            "utb_body_pages": {
                "blocks": non_ref_utb_blocks,
                "untranslated": non_ref_utb_flagged,
                "ratio": body_utb_ratio,
            },
            "utb_body_content": {
                "blocks": content_blocks,
                "untranslated": content_untranslated,
                "excluded_header_footer_or_watermark": excluded_margin_or_hf,
                "ratio": body_content_utb_ratio,
            },
            "text_layer_clean": pair_eval["text_layer_cleanliness"]["comparison"][
                "out_clean"
            ],
            "max_out_to_src_char_ratio": pair_eval["text_layer_cleanliness"][
                "comparison"
            ]["max_out_to_src_char_ratio"],
            "max_plumber_to_fitz_char_ratio": tr_clean_detail[
                "max_plumber_to_fitz_char_ratio"
            ],
            "links_and_toc": pair_eval["links_and_toc"]["comparison"],
            "style_stats": pair_eval["style_stats"]["comparison"],
            "out_style_summary": {
                "bold_char_ratio": pair_eval["style_stats"]["output"][
                    "bold_char_ratio"
                ],
                "italic_char_ratio": pair_eval["style_stats"]["output"][
                    "italic_char_ratio"
                ],
                "font_size_mode": pair_eval["style_stats"]["output"]["font_size_mode"],
                "font_size_spread": pair_eval["style_stats"]["output"][
                    "font_size_spread"
                ],
            },
        },
        "bilingual_side_by_side_pdf": {
            "pages": bi_lt["total_pages"],
            "toc_valid": bi_lt["toc_valid"],
            "toc_invalid": bi_lt["toc_invalid"],
            "links_total": bi_lt["links_total"],
            "links_internal_valid": bi_lt["links_internal_all_valid"],
            "links_internal_broken": bi_lt["links_internal_all_broken"],
            "links_uri": bi_lt["links_uri"],
            "retention_vs_source": bi_lt_cmp,
            "text_layer_clean": bi_clean["is_clean"],
            "warnings_count": len(res.bilingual_render.warnings),
        },
        "bilingual_html_generated": bool(
            res.bilingual_html_path and Path(res.bilingual_html_path).is_file()
        ),
    }


async def run_m3_pdf_benchmark(
    *,
    originals_dir: Path = DEFAULT_LEGACY_ORIGINALS,
    private_out_root: Path,
    baseline_output: Path | None = None,
    max_pages: int | None = None,
) -> dict[str, Any]:
    """Run Track B golden benchmark suite across both legacy reference PDFs."""
    papers: list[dict[str, Any]] = []
    for spec in DEFAULT_PDF_BENCHMARKS:
        safe_print(f"[RUN] Track B golden PDF: {spec['id']} ({spec['title']})")
        entry = await evaluate_single_pdf_benchmark(
            spec,
            originals_dir=originals_dir,
            private_out_root=private_out_root,
            max_pages=max_pages,
        )
        papers.append(entry)
        tp = entry["translated_pdf"]
        bp = entry["bilingual_side_by_side_pdf"]
        safe_print(
            f"  In-place : BIoU={tp['biou']:.3f} (matched={tp['biou_matched']:.1%}), "
            f"UTB_body_content={tp['utb_body_content']['ratio']:.1%} "
            f"(raw_body_pages={tp['utb_body_pages']['ratio']:.1%}), "
            f"formulas={tp['render']['formulas_stamped']}, "
            f"failed={entry['brain_stats']['failed_blocks']}, "
            f"clean={tp['text_layer_clean']} "
            f"(plumber/fitz={tp['max_plumber_to_fitz_char_ratio']:.2f}), "
            f"toc_ret={tp['links_and_toc']['toc_retention_ratio']:.1%}, "
            f"int_link_ret={tp['links_and_toc']['internal_link_retention_ratio']:.1%}, "
            f"uri_link_ret={tp['links_and_toc']['uri_link_retention_ratio']:.1%}, "
            f"fs_mode={tp['style_stats']['out_font_size_mode']}/"
            f"{tp['style_stats']['src_font_size_mode']}, "
            f"elapsed={entry['elapsed_seconds']}s"
        )
        safe_print(
            f"  Bilingual: pages={bp['pages']}, toc={bp['toc_valid']} "
            f"(invalid={bp['toc_invalid']}), "
            f"links={bp['links_total']} (valid_int={bp['links_internal_valid']}, "
            f"broken={bp['links_internal_broken']}, uri={bp['links_uri']}), "
            f"clean={bp['text_layer_clean']}"
        )

    all_passed = all(
        p["brain_stats"]["failed_blocks"] == 0
        and p["brain_stats"]["tag_failures"] == 0
        and p["translated_pdf"]["text_layer_clean"]
        and p["translated_pdf"]["biou"] >= 0.515
        and p["translated_pdf"]["utb_body_content"]["ratio"] <= 0.05
        and p["translated_pdf"]["links_and_toc"]["toc_retention_ratio"] >= 0.95
        and 0.98 <= p["translated_pdf"]["links_and_toc"]["internal_link_retention_ratio"] <= 1.02
        and 0.95 <= p["translated_pdf"]["links_and_toc"]["uri_link_retention_ratio"] <= 1.02
        and p["translated_pdf"]["links_and_toc"]["out_toc_invalid"] == 0
        and p["translated_pdf"]["links_and_toc"]["out_internal_broken"] == 0
        and (
            abs(
                p["translated_pdf"]["style_stats"]["out_font_size_mode"]
                - p["translated_pdf"]["style_stats"]["src_font_size_mode"]
            )
            / max(p["translated_pdf"]["style_stats"]["src_font_size_mode"], 1.0)
            <= 0.10
        )
        and p["bilingual_side_by_side_pdf"]["toc_valid"] >= 30
        and p["bilingual_side_by_side_pdf"]["toc_invalid"] == 0
        and p["bilingual_side_by_side_pdf"]["links_internal_broken"] == 0
        and p["bilingual_side_by_side_pdf"]["links_total"] >= 150
        for p in papers
    )

    report = {
        "schema_version": "1.0.0",
        "milestone": "M3",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "all_gates_passed": all_passed,
        "papers_tested": len(papers),
        "papers": papers,
    }
    if baseline_output is not None:
        atomic_write_json(baseline_output, report)
        safe_print(f"[OK] Saved M3 PDF baseline report -> {baseline_output}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M3 Track B benchmark on golden PDFs.")
    ap.add_argument(
        "--originals-dir",
        default=str(DEFAULT_LEGACY_ORIGINALS),
        help="Read-only directory containing legacy golden PDFs.",
    )
    ap.add_argument(
        "--private-out",
        default=str(_REPO_ROOT / "benchmarks" / "private" / "pdf_outputs"),
        help="Gitignored directory for generated PDF outputs.",
    )
    ap.add_argument(
        "--output",
        default=str(_REPO_ROOT / "benchmarks" / "baselines" / "m3_pdf_baseline.json"),
        help="Path to write aggregate JSON baseline report.",
    )
    ap.add_argument(
        "--pages", type=int, default=None, help="Optional max pages per PDF."
    )
    args = ap.parse_args()

    report = asyncio.run(
        run_m3_pdf_benchmark(
            originals_dir=Path(args.originals_dir),
            private_out_root=Path(args.private_out),
            baseline_output=Path(args.output),
            max_pages=args.pages,
        )
    )
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
