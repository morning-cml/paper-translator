"""Golden benchmark manifest loader, explicit missing-benchmark guard, and CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from .console import atomic_write_json, safe_print
from .metrics import MATCH_THRESHOLD, evaluate_translation_pair, profile_pdf_baseline


class BenchmarkNotFoundError(FileNotFoundError):
    """Raised when a required or explicitly selected benchmark file is missing."""

    def __init__(self, missing: list[tuple[str, str]]) -> None:
        self.missing = missing
        details = "; ".join(f"{bid} -> {path}" for bid, path in missing)
        super().__init__(f"Missing benchmark asset(s): {details}")


class BenchmarkEntry(BaseModel):
    """Single document entry in benchmarks/manifest.json."""

    id: str = Field(min_length=1)
    title: str
    track: Literal["pdf", "latex", "docx", "pptx", "markdown", "srt"] = "pdf"
    path: str = Field(min_length=1)
    access: Literal["readonly_external", "local_private", "repo_fixture"] = "readonly_external"
    required: bool = True
    source_lang: str = "en"
    default_target_lang: str = "zh"
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class BenchmarkManifest(BaseModel):
    """Golden benchmark suite specification."""

    schema_version: str = "1.0.0"
    description: str = ""
    benchmarks: list[BenchmarkEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> BenchmarkManifest:
        seen: set[str] = set()
        for entry in self.benchmarks:
            if entry.id in seen:
                raise ValueError(f"Duplicate benchmark id {entry.id!r} in manifest.")
            seen.add(entry.id)
        return self


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_manifest(manifest_path: str | Path) -> BenchmarkManifest:
    path = Path(manifest_path)
    if not path.is_file():
        raise BenchmarkNotFoundError([("manifest", str(path))])
    return BenchmarkManifest.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_benchmark_path(entry: BenchmarkEntry, repo_root: Path) -> Path:
    raw = entry.path.replace("\\", "/")
    legacy_env = (os.environ.get("PAPER_TRANSLATOR_LEGACY_REPO") or "").strip()
    if legacy_env and raw.startswith("../Translation/"):
        rel = raw[len("../Translation/") :]
        return (Path(legacy_env) / rel).resolve()
    candidate = Path(entry.path)
    if candidate.is_absolute():
        return candidate
    return (repo_root / candidate).resolve()


def verify_required_benchmarks(
    manifest: BenchmarkManifest,
    repo_root: Path,
    *,
    selected_ids: Sequence[str] | None = None,
) -> tuple[list[tuple[BenchmarkEntry, Path]], list[dict[str, str]]]:
    """Validate benchmark availability with explicit failure on missing required assets.

    Returns (resolved_entries, skipped_optional_entries).
    Raises BenchmarkNotFoundError if any required or explicitly selected benchmark is missing,
    or if no runnable benchmark was resolved.
    """
    entry_map = {entry.id: entry for entry in manifest.benchmarks}
    missing: list[tuple[str, str]] = []
    resolved: list[tuple[BenchmarkEntry, Path]] = []
    skipped_optional: list[dict[str, str]] = []

    if selected_ids:
        target_entries: list[BenchmarkEntry] = []
        for bid in selected_ids:
            if bid not in entry_map:
                missing.append((bid, "<unknown benchmark id in manifest>"))
            else:
                target_entries.append(entry_map[bid])
        if missing:
            raise BenchmarkNotFoundError(missing)
        for entry in target_entries:
            path = resolve_benchmark_path(entry, repo_root)
            if not path.is_file():
                missing.append((entry.id, str(path)))
            else:
                resolved.append((entry, path))
    else:
        for entry in manifest.benchmarks:
            path = resolve_benchmark_path(entry, repo_root)
            if path.is_file():
                resolved.append((entry, path))
            elif entry.required:
                missing.append((entry.id, str(path)))
            else:
                skipped_optional.append(
                    {
                        "id": entry.id,
                        "path": str(path),
                        "reason": "optional_not_provisioned",
                    }
                )

    if missing:
        raise BenchmarkNotFoundError(missing)
    if not resolved:
        raise BenchmarkNotFoundError([("<suite>", "manifest contains zero available benchmarks")])
    return resolved, skipped_optional


def run_baseline(
    manifest_path: str | Path,
    *,
    repo_root: Path | None = None,
    selected_ids: Sequence[str] | None = None,
    max_pages: int | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Profile all verified PDF benchmarks and optionally persist an atomic JSON baseline."""
    if max_pages is not None and max_pages < 1:
        raise ValueError(f"max_pages must be >= 1 when specified, got {max_pages}.")
    root = repo_root if repo_root is not None else default_repo_root()
    manifest = load_manifest(manifest_path)
    resolved, skipped_optional = verify_required_benchmarks(
        manifest, root, selected_ids=selected_ids
    )

    explicitly_selected = set(selected_ids) if selected_ids else set()
    results: list[dict[str, Any]] = []
    for entry, path in resolved:
        if entry.track != "pdf":
            if entry.required or entry.id in explicitly_selected:
                raise ValueError(
                    f"Benchmark {entry.id!r} uses track {entry.track!r}, which is not yet "
                    f"implemented in M0 baseline profiling."
                )
            skipped_optional.append(
                {
                    "id": entry.id,
                    "path": str(path),
                    "reason": f"track_{entry.track}_baseline_not_implemented_in_m0",
                }
            )
            continue
        metrics = profile_pdf_baseline(
            path,
            target_lang=entry.default_target_lang,
            max_pages=max_pages,
        )
        results.append(
            {
                "id": entry.id,
                "title": entry.title,
                "track": entry.track,
                "access": entry.access,
                "tags": entry.tags,
                "metrics": metrics,
            }
        )

    if not results:
        raise BenchmarkNotFoundError(
            [("<suite>", "manifest resolved zero runnable PDF benchmarks")]
        )

    report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(Path(manifest_path)),
        "max_pages": max_pages,
        "evaluated_count": len(results),
        "skipped_optional_count": len(skipped_optional),
        "benchmarks": results,
        "skipped_optional": skipped_optional,
    }

    if out_path is not None:
        atomic_write_json(out_path, report)

    return report


def format_baseline_report(report: dict[str, Any]) -> str:
    """Render an ASCII/GBK-safe human-readable summary of the baseline report."""
    lines = [
        "=== PaperTranslator v2 Golden Baseline Report (M0) ===",
        f"Generated UTC : {report['generated_at_utc']}",
        f"Evaluated     : {report['evaluated_count']} benchmark(s)",
        f"Skipped (opt) : {report['skipped_optional_count']} benchmark(s)",
    ]

    for item in report["benchmarks"]:
        m = item["metrics"]
        clean = m["text_layer_cleanliness"]
        lt = m["links_and_toc"]
        st = m["style_stats"]
        utb = m["self_utb"]
        clean_tag = "[OK]" if clean["is_clean"] else "[WARN]"
        lt_tag = "[OK]" if lt["integrity_ok"] else "[WARN]"

        lines.extend(
            [
                "",
                f"[{item['id']}] {item['title']}",
                f"  File        : {m['file_name']} "
                f"({m['file_size_bytes']} bytes, sha256={m['sha256'][:12]}...)",
                f"  Pages/Blks  : {m['pages']}/{m['total_pages']} pages, {m['blocks']} text blocks",
                f"  Self-BIoU   : {m['self_biou']:.3f} (matched={m['self_biou_matched']:.1%})",
                (
                    f"  Self-UTB    : {utb['untranslated']}/{utb['blocks']} "
                    f"({utb['ratio']:.1%}, target={utb['target_lang']}, "
                    f"avg={utb['per_page_avg']:.2f}/page)"
                ),
                (
                    f"  Text Layer  : {clean_tag} fitz_words={clean['fitz_words_total']}, "
                    f"plumber_words={clean['pdfplumber_words_total']}, "
                    f"max_char_ratio={clean['max_plumber_to_fitz_char_ratio']:.2f}, "
                    f"oob_words={clean['out_of_bounds_words_total']}, "
                    f"xobjects={clean['xobjects_total']}"
                ),
                (
                    f"  Links & TOC : {lt_tag} toc={lt['toc_valid']}/{lt['toc_count']} "
                    f"(invalid={lt['toc_invalid']}, max_lvl={lt['toc_max_level']}), "
                    f"links={lt['links_total']} "
                    f"(goto={lt['links_internal_valid']}/{lt['links_internal_goto']}, "
                    f"named={lt['links_named_valid']}/{lt['links_named']}, "
                    f"broken={lt['links_internal_all_broken']}, uri={lt['links_uri']})"
                ),
                (
                    f"  Style Stats : spans={st['total_spans']}, fonts={st['unique_fonts_count']}, "
                    f"size(min/mode/med/max)={st['font_size_min']}/{st['font_size_mode']}/"
                    f"{st['font_size_median']}/{st['font_size_max']}, "
                    f"bold={st['bold_char_ratio']:.1%}, italic={st['italic_char_ratio']:.1%}, "
                    f"mono={st['monospace_char_ratio']:.1%}, sup={st['superscript_spans']}, "
                    f"images={st['image_count']}, rotated_pages={len(st['rotated_pages'])}"
                ),
            ]
        )

    if report["skipped_optional"]:
        lines.append("")
        lines.append("Optional benchmarks not yet provisioned:")
        for sk in report["skipped_optional"]:
            lines.append(f"  [SKIP] {sk['id']} ({sk['reason']}): {sk['path']}")

    return "\n".join(lines)


def format_comparison_report(report: dict[str, Any]) -> str:
    """Render an ASCII/GBK-safe summary of a paired (source, output) evaluation."""
    biou = report["biou"]
    utb = report["utb"]
    clean_cmp = report["text_layer_cleanliness"]["comparison"]
    lt_cmp = report["links_and_toc"]["comparison"]
    st_cmp = report["style_stats"]["comparison"]
    clean_tag = "[OK]" if clean_cmp["out_clean"] else "[FAIL]"

    if clean_cmp.get("comparison_mode") == "chars":
        ratio_summary = (
            f"max_out_to_src_char_ratio={clean_cmp['max_out_to_src_char_ratio']:.2f} "
            f"(limit={clean_cmp['max_char_ratio_limit']:.2f})"
        )
    else:
        ratio_summary = (
            f"max_out_to_src_word_ratio={clean_cmp['max_out_to_src_word_ratio']:.2f} "
            f"(limit={clean_cmp['max_word_ratio_limit']:.2f})"
        )

    lines = [
        "=== PaperTranslator v2 Paired PDF Evaluation ===",
        f"Source        : {report['source_path']}",
        f"Output        : {report['output_path']}",
        f"Target Lang   : {report['target_lang']}",
        f"BIoU          : {biou['biou']:.3f} ({biou['blocks']} src blocks / {biou['pages']} pages)",
        f"Matched(>={MATCH_THRESHOLD}): {biou['matched']:.1%}",
        (
            f"UTB           : {utb['untranslated']}/{utb['blocks']} "
            f"({utb['ratio']:.1%}, avg={utb['per_page_avg']:.2f}/page)"
        ),
        (
            f"Text Layer    : {clean_tag} {ratio_summary}, "
            f"leaked_pages={len(clean_cmp['leaked_pages'])}"
        ),
        (
            f"Links & TOC   : toc_ret={lt_cmp['toc_retention_ratio']:.1%}, "
            f"internal_ret={lt_cmp['internal_link_retention_ratio']:.1%}, "
            f"uri_ret={lt_cmp['uri_link_retention_ratio']:.1%}, "
            f"broken_toc={lt_cmp['out_toc_invalid']}, broken_goto={lt_cmp['out_internal_broken']}"
        ),
        (
            f"Style Retain  : bold={st_cmp['bold_ratio_retention']:.1%}, "
            f"italic={st_cmp['italic_ratio_retention']:.1%}, "
            f"size_spread={st_cmp['font_size_spread_retention']:.1%}"
        ),
    ]
    if biou["worst_pages"]:
        worst_str = ", ".join(
            f"p{p['page'] + 1}={p['biou']:.2f}" for p in biou["worst_pages"]
        )
        lines.append(f"Worst Pages   : {worst_str}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m eval.benchmark",
        description="PaperTranslator v2 Golden Evaluation Harness (Windows GBK-safe CLI).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_base = sub.add_parser("baseline", help="Profile golden benchmarks from manifest.json.")
    p_base.add_argument(
        "--manifest",
        default="benchmarks/manifest.json",
        help="Path to benchmark manifest JSON (default: benchmarks/manifest.json).",
    )
    p_base.add_argument(
        "--benchmark",
        action="append",
        dest="benchmarks",
        default=None,
        help="Restrict to specific benchmark id(s); fails if missing.",
    )
    p_base.add_argument(
        "--pages",
        type=int,
        default=None,
        help="Optional max pages per PDF (default: all pages).",
    )
    p_base.add_argument(
        "--out",
        default=None,
        help="Write full JSON report atomically to this path.",
    )
    p_base.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of human-readable summary.",
    )

    p_cmp = sub.add_parser("compare", help="Evaluate a translated PDF against its source PDF.")
    p_cmp.add_argument("source", help="Path to source PDF.")
    p_cmp.add_argument("output", help="Path to translated PDF.")
    p_cmp.add_argument("--target", default="zh", help="Target language code (default: zh).")
    p_cmp.add_argument("--pages", type=int, default=None, help="Optional max pages to evaluate.")
    p_cmp.add_argument("--out", default=None, help="Write full JSON report atomically to path.")
    p_cmp.add_argument("--json", action="store_true", help="Print JSON report to stdout.")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "baseline":
            report = run_baseline(
                args.manifest,
                selected_ids=args.benchmarks,
                max_pages=args.pages,
                out_path=args.out,
            )
            if args.json:
                safe_print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                safe_print(format_baseline_report(report))
                if args.out:
                    safe_print(f"\n[OK] Baseline report written to: {args.out}")
            return 0

        if args.command == "compare":
            report = evaluate_translation_pair(
                args.source,
                args.output,
                target_lang=args.target,
                max_pages=args.pages,
            )
            if args.out:
                atomic_write_json(args.out, report)
            if args.json:
                safe_print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                safe_print(format_comparison_report(report))
                if args.out:
                    safe_print(f"\n[OK] Comparison report written to: {args.out}")
            return 0

        return 1
    except (BenchmarkNotFoundError, FileNotFoundError) as exc:
        safe_print(f"[FAIL] {exc}", stream=sys.stderr)
        return 2
    except Exception as exc:
        safe_print(f"[FAIL] Unexpected evaluation error: {exc}", stream=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
