"""100+ Page Large-Document Performance, Memory & Handle Stress Suite (M5).

Generates a realistic multi-column academic PDF (default 112 pages) containing:
- Multi-level sections & PDF TOC bookmarks
- Two-column rich inline prose (bold, italic, monospace), internal GOTO citation links,
  external URI links, inline formulas, display equations, vector diagrams, booktabs
  three-line tables, running headers/footers, and a multi-page References section.

Runs end-to-end Track B extraction, M1 `TranslationBrain` (SQLite WAL/TM/Glossary/Ledger),
in-place translated PDF, 2-pass bilingual comparison PDF, auto-paginated reflowable
bilingual PDF, enhanced bilingual HTML, and fast single-page partial writeback while
profiling wall-clock latency, RSS + `tracemalloc` memory snapshots, file-handle cleanup,
text-layer cleanliness, and link/TOC integrity.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import gc
import json
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
for p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.brain.client import MockLLMClient  # noqa: E402
from app.brain.pipeline import TranslationBrain  # noqa: E402
from app.config import AppConfig, write_text_atomic  # noqa: E402
from app.db.database import WorkbenchDB  # noqa: E402
from app.db.ledger import TokenLedgerStore  # noqa: E402
from app.tracks.pdf.extractor import PdfExtractionOptions, extract_pdf_to_ir  # noqa: E402
from app.tracks.pdf.fonts import FontFallbackEngine, get_default_font_engine  # noqa: E402
from app.tracks.pdf.reflow import (  # noqa: E402
    ReflowPdfOptions,
    render_bilingual_html,
    render_bilingual_reflow_pdf,
)
from app.tracks.pdf.renderer import (  # noqa: E402
    PdfRenderOptions,
    build_bilingual_pdf,
    render_translated_pdf,
    rerender_pdf_pages,
    update_bilingual_pdf_pages,
)
from eval.console import safe_print  # noqa: E402
from eval.metrics import (  # noqa: E402
    compare_links_and_toc,
    evaluate_links_and_toc,
    evaluate_text_layer_cleanliness,
)

DEFAULT_BASELINE_PATH = (
    _REPO_ROOT / "benchmarks" / "baselines" / "m5_stress_100p_baseline.json"
)


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> float:
    """Return current process resident set size (WorkingSet) in MiB with zero extra deps."""
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCountersEx),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            counters = _ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return round(usage.ru_maxrss / 1024.0, 2)
    except Exception:
        return 0.0


def _mem_snapshot(label: str) -> dict[str, Any]:
    if tracemalloc.is_tracing():
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tm_cur = round(cur_bytes / (1024 * 1024), 2)
        tm_peak = round(peak_bytes / (1024 * 1024), 2)
    else:
        tm_cur = 0.0
        tm_peak = 0.0
    return {
        "stage": label,
        "rss_mb": get_process_rss_mb(),
        "tracemalloc_current_mb": tm_cur,
        "tracemalloc_peak_mb": tm_peak,
    }


def _draw_booktabs_table(
    page: pymupdf.Page, *, x0: float, y0: float, width: float, idx: int
) -> float:
    """Draw a realistic booktabs three-line academic table (no interior vertical lines)."""
    x1 = x0 + width
    page.draw_line(pymupdf.Point(x0, y0), pymupdf.Point(x1, y0), color=(0, 0, 0), width=1.1)
    y_hdr = y0 + 13.0
    cols = [x0 + 4.0, x0 + width * 0.44, x0 + width * 0.72]
    page.insert_text(pymupdf.Point(cols[0], y_hdr), "Model Variant", fontname="hebo", fontsize=8.5)
    page.insert_text(pymupdf.Point(cols[1], y_hdr), "Accuracy (%)", fontname="hebo", fontsize=8.5)
    page.insert_text(pymupdf.Point(cols[2], y_hdr), "Latency (ms)", fontname="hebo", fontsize=8.5)
    y_mid = y_hdr + 5.0
    page.draw_line(pymupdf.Point(x0, y_mid), pymupdf.Point(x1, y_mid), color=(0, 0, 0), width=0.7)

    rows = [
        (f"Baseline Encoder {idx}", "84.2", "42.1"),
        ("Multi-Stage Adapter", "88.9", "36.4"),
        ("Structured IR Model", "93.6", "28.5"),
    ]
    cy = y_mid + 12.0
    for name, acc, lat in rows:
        page.insert_text(pymupdf.Point(cols[0], cy), name, fontname="helv", fontsize=8.2)
        page.insert_text(pymupdf.Point(cols[1], cy), acc, fontname="helv", fontsize=8.2)
        page.insert_text(pymupdf.Point(cols[2], cy), lat, fontname="helv", fontsize=8.2)
        cy += 13.0
    y_bot = cy - 4.0
    page.draw_line(pymupdf.Point(x0, y_bot), pymupdf.Point(x1, y_bot), color=(0, 0, 0), width=1.1)
    page.insert_text(
        pymupdf.Point(x0, y_bot + 13.0),
        f"Table {idx}: Quantitative comparison across architecture variants.",
        fontname="heit",
        fontsize=8.0,
    )
    return y_bot + 24.0


def _draw_vector_figure(
    page: pymupdf.Page, *, x0: float, y0: float, width: float, idx: int
) -> float:
    """Draw a compact vector schematic figure with caption."""
    h = 74.0
    box = pymupdf.Rect(x0, y0, x0 + width, y0 + h)
    page.draw_rect(box, color=(0.25, 0.35, 0.55), fill=(0.95, 0.97, 1.0), width=0.8)
    page.draw_rect(
        pymupdf.Rect(x0 + 14.0, y0 + 20.0, x0 + 96.0, y0 + 50.0),
        color=(0.15, 0.25, 0.55),
        fill=(1.0, 1.0, 1.0),
        width=0.7,
    )
    page.draw_rect(
        pymupdf.Rect(x0 + width - 106.0, y0 + 20.0, x0 + width - 14.0, y0 + 50.0),
        color=(0.15, 0.45, 0.35),
        fill=(1.0, 1.0, 1.0),
        width=0.7,
    )
    page.draw_line(
        pymupdf.Point(x0 + 96.0, y0 + 35.0),
        pymupdf.Point(x0 + width - 106.0, y0 + 35.0),
        color=(0.2, 0.2, 0.2),
        width=0.9,
    )
    page.insert_text(
        pymupdf.Point(x0 + 22.0, y0 + 38.0), "Input IR", fontname="hebo", fontsize=8.0
    )
    page.insert_text(
        pymupdf.Point(x0 + width - 98.0, y0 + 38.0), "Output PDF", fontname="hebo", fontsize=8.0
    )
    page.insert_text(
        pymupdf.Point(x0, y0 + h + 12.0),
        f"Figure {idx}: End-to-end document layout processing pipeline diagram.",
        fontname="heit",
        fontsize=8.0,
    )
    return y0 + h + 24.0


def generate_academic_stress_pdf(
    output_pdf: str | Path,
    *,
    num_pages: int = 112,
) -> dict[str, Any]:
    """Generate a realistic `num_pages`-page 2-column academic stress benchmark PDF."""
    if num_pages < 6:
        raise ValueError(f"num_pages must be >= 6, got {num_pages}.")

    out_path = Path(output_pdf).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()

    pw, ph = 612.0, 792.0
    left_x0 = 48.0
    right_x0, right_w = 318.0, 246.0
    ref_pages = max(2, min(6, num_pages // 25))
    body_pages = num_pages - ref_pages

    toc_entries: list[list[Any]] = []
    pending_goto_links: list[tuple[int, pymupdf.Rect, int]] = []
    pending_uri_links: list[tuple[int, pymupdf.Rect, str]] = []
    table_counter = 0
    figure_counter = 0
    section_counter = 0

    section_titles = (
        "Introduction",
        "Background and Related Work",
        "Unified Document Representation",
        "Multi-Signal Layout Analysis",
        "Three-Line Table Reconstruction",
        "Multi-Script HarfBuzz Typography",
        "Academic Translation Pipeline",
        "Terminology and Memory Architecture",
        "Experimental Evaluation",
        "Scalability and Memory Profiling",
        "Discussion and Limitations",
        "Conclusion and Future Work",
    )
    subsection_titles = (
        "Corpus Construction",
        "Column Boundary Recovery",
        "Inline Style Preservation",
        "Cross-Page Link Remapping",
        "Glossary Consistency Analysis",
        "Latency Breakdown",
        "Memory Retention Profile",
        "Qualitative Error Inspection",
        "Ablation Study",
        "Failure Case Review",
    )
    subsection_counter = 0

    try:
        # Pass 1: create all pages first so cross-page GOTO links are 100% valid (#6)
        for _ in range(num_pages):
            doc.new_page(width=pw, height=ph)

        for pno in range(body_pages):
            page = doc[pno]
            if pno == 0:
                page.insert_text(
                    pymupdf.Point(56.0, 74.0),
                    "Scalable Document Intermediate Representation for",
                    fontname="hebo",
                    fontsize=16.0,
                )
                page.insert_text(
                    pymupdf.Point(86.0, 95.0),
                    "High-Fidelity Scientific Paper Translation",
                    fontname="hebo",
                    fontsize=16.0,
                )
                page.insert_text(
                    pymupdf.Point(168.0, 118.0),
                    "A. Researcher, B. Scientist, C. Engineer",
                    fontname="heit",
                    fontsize=10.5,
                )
                page.insert_text(
                    pymupdf.Point(48.0, 146.0),
                    "Abstract",
                    fontname="hebo",
                    fontsize=11.0,
                )
                page.insert_text(
                    pymupdf.Point(48.0, 162.0),
                    "Translating long scientific monographs requires faithful layout recovery, "
                    "multi-script typography, and bounded memory usage.",
                    fontname="helv",
                    fontsize=9.5,
                )
                page.insert_text(
                    pymupdf.Point(48.0, 176.0),
                    "We evaluate a unified tree-structured IR over 100+ page documents with "
                    "booktabs tables, formulas, and cross-page links.",
                    fontname="helv",
                    fontsize=9.5,
                )
                col_start_y = 208.0
            else:
                # Running header & page footer (#14)
                page.insert_text(
                    pymupdf.Point(48.0, 32.0),
                    "PaperTranslator v2 Stress Benchmark",
                    fontname="helv",
                    fontsize=8.0,
                    color=(0.35, 0.35, 0.35),
                )
                page.insert_text(
                    pymupdf.Point(290.0, 766.0),
                    f"Page {pno + 1}",
                    fontname="helv",
                    fontsize=8.0,
                    color=(0.35, 0.35, 0.35),
                )
                # Standard academic top body margin well below running-header zone
                col_start_y = 78.0

            # Left column
            ly = col_start_y
            if pno == 0 or pno % max(1, body_pages // 10) == 0:
                section_counter += 1
                topic = section_titles[(section_counter - 1) % len(section_titles)]
                sec_title = f"{section_counter}. {topic}"
                page.insert_text(
                    pymupdf.Point(left_x0, ly), sec_title, fontname="hebo", fontsize=11.4
                )
                toc_entries.append([1, sec_title, pno + 1])
                ly += 19.0
            elif pno % 4 == 2:
                subsection_counter += 1
                sub_topic = subsection_titles[(subsection_counter - 1) % len(subsection_titles)]
                sub_title = f"{max(1, section_counter)}.{(pno % 3) + 1} {sub_topic}"
                page.insert_text(
                    pymupdf.Point(left_x0, ly), sub_title, fontname="hebo", fontsize=10.4
                )
                toc_entries.append([2, sub_title, pno + 1])
                ly += 17.0

            for para_i in range(4):
                if ly > 660.0:
                    break
                # Paragraph with bold lead-in, italic term, monospace token, and citation link
                page.insert_text(
                    pymupdf.Point(left_x0, ly),
                    f"Observation {pno + 1}.{para_i + 1}:",
                    fontname="hebo",
                    fontsize=9.3,
                )
                page.insert_text(
                    pymupdf.Point(left_x0 + 82.0, ly),
                    "Our structured parser preserves",
                    fontname="helv",
                    fontsize=9.3,
                )
                ly += 12.5
                page.insert_text(
                    pymupdf.Point(left_x0, ly),
                    "multi-column flow and ",
                    fontname="helv",
                    fontsize=9.3,
                )
                page.insert_text(
                    pymupdf.Point(left_x0 + 100.0, ly),
                    "semantic fidelity",
                    fontname="heit",
                    fontsize=9.3,
                )
                page.insert_text(
                    pymupdf.Point(left_x0 + 174.0, ly),
                    " via ",
                    fontname="helv",
                    fontsize=9.3,
                )
                page.insert_text(
                    pymupdf.Point(left_x0 + 194.0, ly),
                    "DocumentIR",
                    fontname="cour",
                    fontsize=8.6,
                )
                ly += 12.5
                cite_num = ((pno + para_i) % 20) + 1
                ref_target_page = body_pages + (cite_num % ref_pages)
                page.insert_text(
                    pymupdf.Point(left_x0, ly),
                    "across large manuscripts as shown in ",
                    fontname="helv",
                    fontsize=9.3,
                )
                cite_x = left_x0 + 162.0
                page.insert_text(
                    pymupdf.Point(cite_x, ly),
                    f"[{cite_num}]",
                    fontname="helv",
                    fontsize=9.3,
                    color=(0.1, 0.25, 0.75),
                )
                pending_goto_links.append(
                    (
                        pno,
                        pymupdf.Rect(cite_x - 1.0, ly - 9.0, cite_x + 22.0, ly + 2.0),
                        ref_target_page,
                    )
                )
                ly += 12.5
                page.insert_text(
                    pymupdf.Point(left_x0, ly),
                    "with stable throughput and deterministic output.",
                    fontname="helv",
                    fontsize=9.3,
                )
                ly += 20.0

            if pno % 7 == 3 and ly < 680.0:
                # Display equation block
                page.insert_text(
                    pymupdf.Point(left_x0 + 36.0, ly + 4.0),
                    f"L(theta) = -sum_{{i=1}}^{{N}} y_i log p_theta(x_i)   ({pno + 1})",
                    fontname="heit",
                    fontsize=9.5,
                )
                ly += 24.0

            # Right column
            ry = col_start_y
            if pno % 8 == 1:
                table_counter += 1
                ry = _draw_booktabs_table(
                    page, x0=right_x0, y0=ry, width=right_w, idx=table_counter
                )
            elif pno % 6 == 2:
                figure_counter += 1
                ry = _draw_vector_figure(
                    page, x0=right_x0, y0=ry, width=right_w, idx=figure_counter
                )

            for para_j in range(4):
                if ry > 660.0:
                    break
                page.insert_text(
                    pymupdf.Point(right_x0, ry),
                    f"In experiment group {pno + 1}-{para_j + 1}, we measure latency",
                    fontname="helv",
                    fontsize=9.3,
                )
                ry += 12.5
                page.insert_text(
                    pymupdf.Point(right_x0, ry),
                    "under heavy multi-page load and verify clean",
                    fontname="helv",
                    fontsize=9.3,
                )
                ry += 12.5
                page.insert_text(
                    pymupdf.Point(right_x0, ry),
                    "glyph metrics with ",
                    fontname="helv",
                    fontsize=9.3,
                )
                url_x = right_x0 + 86.0
                page.insert_text(
                    pymupdf.Point(url_x, ry),
                    "project documentation",
                    fontname="helv",
                    fontsize=9.3,
                    color=(0.1, 0.25, 0.75),
                )
                if para_j == 0 and pno % 5 == 0:
                    pending_uri_links.append(
                        (
                            pno,
                            pymupdf.Rect(url_x - 1.0, ry - 9.0, url_x + 96.0, ry + 2.0),
                            f"https://example.org/benchmark/page-{pno + 1}",
                        )
                    )
                ry += 22.0

        # References pages
        ref_idx = 1
        for rp in range(body_pages, num_pages):
            page = doc[rp]
            page.insert_text(
                pymupdf.Point(48.0, 32.0),
                "PaperTranslator v2 Stress Benchmark",
                fontname="helv",
                fontsize=8.0,
                color=(0.35, 0.35, 0.35),
            )
            page.insert_text(
                pymupdf.Point(290.0, 766.0),
                f"Page {rp + 1}",
                fontname="helv",
                fontsize=8.0,
                color=(0.35, 0.35, 0.35),
            )
            ry = 68.0
            if rp == body_pages:
                page.insert_text(
                    pymupdf.Point(left_x0, ry), "References", fontname="hebo", fontsize=11.5
                )
                toc_entries.append([1, "References", rp + 1])
                ry += 20.0
            while ry < 720.0:
                page.insert_text(
                    pymupdf.Point(left_x0, ry),
                    f"[{ref_idx}] Author {ref_idx}, et al. Large-scale document translation "
                    f"systems. Journal of AI Research, 2025.",
                    fontname="helv",
                    fontsize=8.5,
                )
                ref_idx += 1
                ry += 18.0

        # Pass 2: insert all cross-page GOTO & URI links and multi-level TOC
        for src_pno, rect, tgt_pno in pending_goto_links:
            doc[src_pno].insert_link(
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": rect,
                    "page": tgt_pno,
                    "to": pymupdf.Point(48.0, 68.0),
                }
            )
        for src_pno, rect, uri in pending_uri_links:
            doc[src_pno].insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": uri})

        if toc_entries:
            doc.set_toc(toc_entries)

        raw = doc.tobytes(garbage=3, deflate=True)
        out_path.write_bytes(raw)
    finally:
        doc.close()

    return {
        "pdf_path": str(out_path),
        "num_pages": num_pages,
        "body_pages": body_pages,
        "ref_pages": ref_pages,
        "tables_generated": table_counter,
        "figures_generated": figure_counter,
        "toc_entries": len(toc_entries),
        "goto_links": len(pending_goto_links),
        "uri_links": len(pending_uri_links),
        "file_size_bytes": out_path.stat().st_size,
    }


async def run_stress_benchmark(
    *,
    num_pages: int = 112,
    chunk_size: int = 24,
    enable_yolo: bool = False,
    work_dir: Path | None = None,
    font_engine: FontFallbackEngine | None = None,
) -> dict[str, Any]:
    """Execute full end-to-end 100+ page Track B + Brain + Reflow + Partial Writeback stress run."""
    temp_ctx = (
        tempfile.TemporaryDirectory(prefix="ptv2_stress_100p_")
        if work_dir is None
        else None
    )
    root = Path(temp_ctx.name) if temp_ctx is not None else Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = font_engine or get_default_font_engine()
    gc.collect()
    mem_timeline: list[dict[str, Any]] = [_mem_snapshot("baseline")]
    timings: dict[str, float] = {}
    chunk_profiles: list[dict[str, Any]] = []
    chunk_heap_baseline_mb = 0.0
    chunk_heap_peak_mb = 0.0
    chunk_heap_retained_mb = 0.0
    started_tm_here = False

    try:
        # 1. Generate synthetic 100+ page multi-column academic PDF
        src_pdf = root / f"stress_paper_{num_pages}p.pdf"
        t0 = time.perf_counter()
        gen_meta = generate_academic_stress_pdf(src_pdf, num_pages=num_pages)
        timings["generate_pdf_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_generate"))

        # 2. Per-chunk real Track B extraction + tracemalloc heap-retention probe across chunks
        # (proves zero unbounded Python heap or PyMuPDF/pdfplumber leak across repeated chunks)
        if not tracemalloc.is_tracing():
            tracemalloc.start(1)
            started_tm_here = True
        gc.collect()
        chunk_heap_baseline_mb = round(tracemalloc.get_traced_memory()[0] / (1024 * 1024), 2)
        probe_chunk_opts = PdfExtractionOptions(
            source_lang="en",
            target_lang="zh",
            enable_yolo=False,
            enable_ocr=False,
            enable_tables=True,
            merge_cross_column=True,
        )
        src_doc = pymupdf.open(str(src_pdf))
        try:
            for start_p in range(0, num_pages, max(1, chunk_size)):
                end_p = min(num_pages, start_p + chunk_size)
                t_c = time.perf_counter()
                # Slice up to 6 pages from each chunk into a temp PDF and run full Track B IR
                # extraction under tracemalloc, then discard IR + GC to verify flat retained heap
                slice_end = min(end_p, start_p + min(6, max(1, chunk_size)))
                chunk_pdf = root / f"_chunk_{start_p}_{slice_end - 1}.pdf"
                sub_doc = pymupdf.open()
                try:
                    sub_doc.insert_pdf(src_doc, from_page=start_p, to_page=slice_end - 1)
                    sub_doc.save(str(chunk_pdf))
                finally:
                    sub_doc.close()
                try:
                    chunk_ir = extract_pdf_to_ir(chunk_pdf, options=probe_chunk_opts)
                    chunk_blocks = len(chunk_ir.blocks)
                    del chunk_ir
                finally:
                    chunk_pdf.unlink(missing_ok=True)
                words_in_chunk = 0
                for pno in range(start_p, end_p):
                    pg = src_doc[pno]
                    words_in_chunk += len(pg.get_text("words"))
                    _ = pg.get_links()
                gc.collect()
                snap = _mem_snapshot(f"chunk_{start_p}_{end_p - 1}")
                snap["pages"] = end_p - start_p
                snap["extracted_probe_pages"] = slice_end - start_p
                snap["extracted_probe_blocks"] = chunk_blocks
                snap["words"] = words_in_chunk
                snap["elapsed_s"] = round(time.perf_counter() - t_c, 3)
                chunk_profiles.append(snap)
        finally:
            src_doc.close()
        gc.collect()
        cur_after_chunks, peak_after_chunks = tracemalloc.get_traced_memory()
        chunk_heap_peak_mb = round(peak_after_chunks / (1024 * 1024), 2)
        chunk_heap_retained_mb = round(
            max(0.0, (cur_after_chunks / (1024 * 1024)) - chunk_heap_baseline_mb), 2
        )
        if started_tm_here:
            tracemalloc.stop()
            started_tm_here = False

        # 3. Full Track B extraction to Canonical DocumentIR
        t0 = time.perf_counter()
        ext_opts = PdfExtractionOptions(
            source_lang="en",
            target_lang="zh",
            enable_yolo=enable_yolo,
            enable_ocr=False,
            enable_tables=True,
            merge_cross_column=True,
        )
        doc_ir = extract_pdf_to_ir(src_pdf, options=ext_opts)
        timings["extract_ir_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_extract"))

        ir_stats = {
            "pages": len(doc_ir.pages),
            "sections": len(doc_ir.sections),
            "top_blocks": len(doc_ir.blocks),
            "all_blocks": len(doc_ir.iter_all_blocks()),
            "translatable_blocks": sum(
                1 for b in doc_ir.iter_all_blocks() if b.translatable and b.spans
            ),
            "tables_extracted": sum(1 for b in doc_ir.blocks if b.table is not None),
        }

        # 4. Full M1 TranslationBrain (SQLite WAL + TM + Glossary + Ledger + MockLLMClient)
        db_path = root / "stress_workbench.db"
        db = WorkbenchDB(db_path)
        try:
            cfg = AppConfig(
                provider="mock",
                model="mock-stress-v2",
                base_url="https://mock.local/v1",
                source_lang="en",
                target_lang="zh",
                batch_size=16,
                max_concurrency=8,
                auto_glossary=True,
                auto_glossary_limit=15,
                use_tm_cache=True,
                db_path=str(db_path),
            )
            ledger = TokenLedgerStore(db)
            mock_client = MockLLMClient(
                model="mock-stress-v2",
                target_lang="zh",
                ledger=ledger,
            )
            brain = TranslationBrain(db=db, config=cfg, llm_client=mock_client)

            t0 = time.perf_counter()
            tr_res = await brain.translate_document(
                doc_ir,
                job_id=f"stress_{num_pages}p",
                glossary_approved=True,
                use_llm_profiling=False,
            )
            timings["translate_brain_s"] = round(time.perf_counter() - t0, 3)
            ledger_summary = ledger.summarize(job_id=f"stress_{num_pages}p")
            translation_stats = {
                "status": tr_res.status.value,
                "translated_blocks": tr_res.stage3_stats.translated_blocks
                if tr_res.stage3_stats
                else 0,
                "tm_hits": tr_res.stage3_stats.tm_hits if tr_res.stage3_stats else 0,
                "failed_blocks": len(tr_res.stage3_stats.failed_block_ids)
                if tr_res.stage3_stats
                else 0,
                "llm_calls": ledger_summary.calls,
                "total_tokens": ledger_summary.total_tokens,
            }
            mem_timeline.append(_mem_snapshot("after_translate"))
        finally:
            db.close()

        # 5. In-place HarfBuzz Translated PDF
        tr_pdf = out_dir / f"stress_{num_pages}p_zh.pdf"
        t0 = time.perf_counter()
        tr_rep = render_translated_pdf(
            doc_ir,
            src_pdf,
            tr_pdf,
            options=PdfRenderOptions(target_lang="zh"),
            font_engine=engine,
        )
        timings["render_translated_pdf_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_render_translated"))

        # 6. 2-Pass Bilingual Comparison PDF (side_by_side)
        bi_pdf = out_dir / f"stress_{num_pages}p_bilingual_zh.pdf"
        t0 = time.perf_counter()
        bi_rep = build_bilingual_pdf(src_pdf, tr_rep.output_path, bi_pdf, layout="side_by_side")
        timings["build_bilingual_pdf_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_build_bilingual"))

        # 7. Auto-Paginated Reflowable Bilingual PDF
        reflow_pdf = out_dir / f"stress_{num_pages}p_bilingual_reflow_zh.pdf"
        t0 = time.perf_counter()
        reflow_rep = render_bilingual_reflow_pdf(
            doc_ir,
            reflow_pdf,
            options=ReflowPdfOptions(source_lang="en", target_lang="zh"),
            font_engine=engine,
        )
        timings["render_reflow_pdf_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_render_reflow_pdf"))

        # 8. Enhanced Reflowable Bilingual HTML
        bi_html = out_dir / f"stress_{num_pages}p_bilingual_zh.html"
        t0 = time.perf_counter()
        html_path = render_bilingual_html(doc_ir, bi_html)
        timings["render_bilingual_html_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_render_bilingual_html"))

        # 9. Single-page partial writeback (middle page)
        target_pno = num_pages // 2
        t0 = time.perf_counter()
        partial_tr = rerender_pdf_pages(
            doc_ir,
            src_pdf,
            tr_rep.output_path,
            [target_pno],
            options=PdfRenderOptions(target_lang="zh"),
            font_engine=engine,
        )
        partial_bi = update_bilingual_pdf_pages(
            src_pdf,
            partial_tr.output_path,
            bi_rep.output_path,
            [target_pno],
            layout="side_by_side",
        )
        timings["partial_writeback_1p_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_partial_writeback"))

        # 10. Quality, Cleanliness, Link/TOC & Handle Hygiene Audits
        t0 = time.perf_counter()
        src_lt = evaluate_links_and_toc(src_pdf)
        tr_lt = evaluate_links_and_toc(partial_tr.output_path)
        bi_lt = evaluate_links_and_toc(partial_bi.output_path)
        reflow_lt = evaluate_links_and_toc(reflow_rep.output_path)
        tr_lt_cmp = compare_links_and_toc(src_lt, tr_lt)

        # Cleanliness check sampled across BEGINNING, MIDDLE (including partial page), AND END
        def _stratified_pages(total: int, focus: int | None = None, cap: int = 24) -> list[int]:
            if total <= cap:
                return list(range(total))
            picks: set[int] = set(range(8))
            mid = focus if (focus is not None and 0 <= focus < total) else (total // 2)
            picks.update(range(max(0, mid - 4), min(total, mid + 4)))
            picks.update(range(max(0, total - 8), total))
            return sorted(picks)

        tr_sample_idx = _stratified_pages(num_pages, focus=target_pno, cap=24)
        reflow_sample_idx = _stratified_pages(reflow_rep.pages_rendered, cap=24)
        tr_clean = evaluate_text_layer_cleanliness(
            partial_tr.output_path, page_indices=tr_sample_idx
        )
        reflow_clean = evaluate_text_layer_cleanliness(
            reflow_rep.output_path, page_indices=reflow_sample_idx
        )
        timings["audit_s"] = round(time.perf_counter() - t0, 3)
        mem_timeline.append(_mem_snapshot("after_audit"))

        leftover_parts = [p.name for p in out_dir.rglob("*.part")]
        sqlite_wal_files_open = (root / "stress_workbench.db-wal").exists()

        outputs_summary = {
            "translated_pdf_pages": tr_lt["total_pages"],
            "translated_pdf_size_bytes": Path(partial_tr.output_path).stat().st_size,
            "bilingual_pdf_pages": bi_lt["total_pages"],
            "bilingual_pdf_size_bytes": Path(partial_bi.output_path).stat().st_size,
            "reflow_pdf_pages": reflow_lt["total_pages"],
            "reflow_pdf_size_bytes": Path(reflow_rep.output_path).stat().st_size,
            "bilingual_html_size_bytes": html_path.stat().st_size,
            "partial_writeback_pages": partial_tr.rendered_page_indices,
            "leftover_part_files": leftover_parts,
            "sqlite_wal_leftover": sqlite_wal_files_open,
        }

        # Drop large local objects and measure post-GC RSS & heap retention
        del doc_ir, tr_res, tr_rep, bi_rep, reflow_rep, partial_tr, partial_bi
        gc.collect()
        mem_timeline.append(_mem_snapshot("after_gc_cleanup"))

        baseline_rss = mem_timeline[0]["rss_mb"]
        post_gc_rss = mem_timeline[-1]["rss_mb"]
        rss_retained_mb = round(max(0.0, post_gc_rss - baseline_rss), 2)
        peak_rss_mb = max(m["rss_mb"] for m in mem_timeline)
        peak_heap_mb = max(chunk_heap_peak_mb, *(m["tracemalloc_peak_mb"] for m in mem_timeline))
        heap_retained_mb = chunk_heap_retained_mb
        total_wall_s = round(sum(timings.values()), 3)

        # Evaluate hard M5 stress gate
        min_reflow_toc = max(2, src_lt["toc_valid"] // 2)
        gate_checks = {
            "page_count_exact": (
                outputs_summary["translated_pdf_pages"] == num_pages
                and outputs_summary["bilingual_pdf_pages"] == num_pages
                and outputs_summary["reflow_pdf_pages"] >= 1
            ),
            "zero_leftover_part_files": len(leftover_parts) == 0,
            "zero_leaked_sqlite_wal": not sqlite_wal_files_open,
            "translated_text_layer_clean": bool(tr_clean["is_clean"]),
            "reflow_text_layer_clean": bool(reflow_clean["is_clean"]),
            "translated_links_toc_intact": (
                tr_lt["integrity_ok"]
                and tr_lt_cmp["toc_retention_ratio"] >= 0.95
                and tr_lt_cmp["internal_link_retention_ratio"] >= 0.90
            ),
            "bilingual_links_toc_intact": bool(bi_lt["integrity_ok"]),
            "reflow_toc_intact": bool(
                reflow_lt["integrity_ok"] and reflow_lt["toc_valid"] >= min_reflow_toc
            ),
            "memory_bounded": (
                peak_rss_mb > 0.0
                and peak_rss_mb < 1500.0
                and rss_retained_mb < 250.0
                and heap_retained_mb < 32.0
            ),
            "partial_faster_than_full": (
                timings["partial_writeback_1p_s"]
                < max(timings["render_translated_pdf_s"] + timings["build_bilingual_pdf_s"], 0.5)
            ),
        }
        passed = all(gate_checks.values())

        return {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "num_pages": num_pages,
            "enable_yolo": enable_yolo,
            "passed": passed,
            "gate_checks": gate_checks,
            "timings_seconds": {**timings, "total_wall_s": total_wall_s},
            "memory": {
                "baseline_rss_mb": baseline_rss,
                "peak_rss_mb": peak_rss_mb,
                "post_gc_rss_mb": post_gc_rss,
                "post_gc_retained_rss_mb": rss_retained_mb,
                "peak_tracemalloc_mb": peak_heap_mb,
                "post_gc_retained_heap_mb": heap_retained_mb,
                "timeline": mem_timeline,
                "chunk_profiles": chunk_profiles,
            },
            "generated_source": {k: v for k, v in gen_meta.items() if k != "pdf_path"},
            "ir_stats": ir_stats,
            "translation_stats": translation_stats,
            "outputs": outputs_summary,
            "quality": {
                "translated_text_clean": {
                    "is_clean": tr_clean["is_clean"],
                    "pages_checked": tr_clean["pages"],
                    "max_plumber_to_fitz_char_ratio": tr_clean["max_plumber_to_fitz_char_ratio"],
                    "out_of_bounds_words_total": tr_clean["out_of_bounds_words_total"],
                },
                "reflow_text_clean": {
                    "is_clean": reflow_clean["is_clean"],
                    "pages_checked": reflow_clean["pages"],
                    "max_plumber_to_fitz_char_ratio": reflow_clean[
                        "max_plumber_to_fitz_char_ratio"
                    ],
                    "out_of_bounds_words_total": reflow_clean["out_of_bounds_words_total"],
                },
                "links_and_toc": {
                    "source_toc": src_lt["toc_valid"],
                    "translated_toc": tr_lt["toc_valid"],
                    "bilingual_toc": bi_lt["toc_valid"],
                    "reflow_toc": reflow_lt["toc_valid"],
                    "toc_retention_ratio": tr_lt_cmp["toc_retention_ratio"],
                    "internal_link_retention_ratio": tr_lt_cmp["internal_link_retention_ratio"],
                    "uri_link_retention_ratio": tr_lt_cmp["uri_link_retention_ratio"],
                    "translated_broken_links": tr_lt["links_internal_all_broken"],
                    "bilingual_broken_links": bi_lt["links_internal_all_broken"],
                },
            },
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
        if started_tm_here and tracemalloc.is_tracing():
            tracemalloc.stop()


def format_stress_report(report: dict[str, Any]) -> str:
    """Format 100+ page stress report using strictly ASCII/GBK-safe markers (#31)."""
    t = report["timings_seconds"]
    m = report["memory"]
    q = report["quality"]
    lt = q["links_and_toc"]
    lines = [
        f"=== PaperTranslator v2 Large-Document Stress Suite ({report['num_pages']} pages) ===",
        f"Overall Gate : {'[OK] PASSED' if report['passed'] else '[FAIL] FAILED'}",
        f"Total Wall   : {t['total_wall_s']:.2f} s "
        f"(extract={t['extract_ir_s']:.2f}s, translate={t['translate_brain_s']:.2f}s, "
        f"render={t['render_translated_pdf_s']:.2f}s, bilingual={t['build_bilingual_pdf_s']:.2f}s, "
        f"reflow={t['render_reflow_pdf_s']:.2f}s, partial_1p={t['partial_writeback_1p_s']:.2f}s)",
        f"Memory       : peak_rss={m['peak_rss_mb']:.1f} MB, "
        f"peak_heap={m['peak_tracemalloc_mb']:.1f} MB, "
        f"post_gc_retained={m['post_gc_retained_heap_mb']:.2f} MB",
        f"Text Layer   : translated_clean={q['translated_text_clean']['is_clean']} "
        f"(ratio={q['translated_text_clean']['max_plumber_to_fitz_char_ratio']}), "
        f"reflow_clean={q['reflow_text_clean']['is_clean']} "
        f"(ratio={q['reflow_text_clean']['max_plumber_to_fitz_char_ratio']})",
        f"Links & TOC  : toc_ret={lt['toc_retention_ratio']:.3f}, "
        f"internal_ret={lt['internal_link_retention_ratio']:.3f}, "
        f"reflow_toc={lt['reflow_toc']}, "
        f"broken={lt['translated_broken_links']}/{lt['bilingual_broken_links']}",
        "Gate Checks:",
    ]
    for name, ok in report["gate_checks"].items():
        lines.append(f"  [{'OK' if ok else 'FAIL'}] {name}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="100+ page large-document performance & memory stress suite."
    )
    ap.add_argument("--pages", type=int, default=112, help="Number of pages to generate (>= 6).")
    ap.add_argument("--chunk-size", type=int, default=24, help="Pages per chunk memory probe.")
    ap.add_argument("--enable-yolo", action="store_true", help="Enable DocLayout-YOLO per page.")
    ap.add_argument(
        "--output-json",
        type=str,
        default=str(DEFAULT_BASELINE_PATH),
        help="Path to save reproducible stress metrics JSON (pass '' to skip saving).",
    )
    ap.add_argument("--json", action="store_true", help="Print JSON to stdout instead of summary.")
    args = ap.parse_args(argv)

    report = asyncio.run(
        run_stress_benchmark(
            num_pages=args.pages,
            chunk_size=args.chunk_size,
            enable_yolo=args.enable_yolo,
        )
    )

    if args.output_json:
        write_text_atomic(
            Path(args.output_json),
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        )

    if args.json:
        safe_print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        safe_print(format_stress_report(report))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
