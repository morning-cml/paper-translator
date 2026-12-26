"""Golden evaluation harness for PaperTranslator v2."""

from __future__ import annotations

from typing import Any

from .console import atomic_write_json, safe_print
from .metrics import (
    MATCH_THRESHOLD,
    bbox_iou,
    biou_from_boxes,
    evaluate_links_and_toc,
    evaluate_style_stats,
    evaluate_text_layer_cleanliness,
    evaluate_translation_pair,
    extract_page_boxes,
    has_target_script,
    profile_pdf_baseline,
    untranslated_blocks,
)

_LAZY_BENCHMARK_EXPORTS = {
    "BenchmarkEntry",
    "BenchmarkManifest",
    "BenchmarkNotFoundError",
    "load_manifest",
    "run_baseline",
    "verify_required_benchmarks",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_BENCHMARK_EXPORTS:
        from . import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MATCH_THRESHOLD",
    "BenchmarkEntry",
    "BenchmarkManifest",
    "BenchmarkNotFoundError",
    "atomic_write_json",
    "bbox_iou",
    "biou_from_boxes",
    "evaluate_links_and_toc",
    "evaluate_style_stats",
    "evaluate_text_layer_cleanliness",
    "evaluate_translation_pair",
    "extract_page_boxes",
    "has_target_script",
    "load_manifest",
    "profile_pdf_baseline",
    "run_baseline",
    "safe_print",
    "untranslated_blocks",
    "verify_required_benchmarks",
]
