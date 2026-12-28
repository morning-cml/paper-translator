"""Reproducible Track A (arXiv / LaTeX) golden benchmark runner for M2 acceptance gate.

Downloads (if not already present in gitignored ``benchmarks/private/arxiv/``) and runs
end-to-end Track A translation + pure Chinese PDF + bilingual PDF + SyncTeX + ``eval/``
verification across 3 real top-conference arXiv source bundles:
1. NeurIPS / ICLR: dense math + ``booktabs`` three-line tables (``1706.03762``)
2. ACL / NAACL: custom macros + multi-file ``\\input`` (``1810.04805``)
3. ACM ``acmart``: complex tables + multi-author metadata (``2612.40848v1``)

Uses a realistic Chinese + technical/ASCII-dense mock translator (guarding against v1 lesson #24)
that exercises formulas, inline tags, tables, citations, footnotes, headings, and special chars.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure repo & backend importable when executed directly
_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
for p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.brain.client import MockLLMClient  # noqa: E402
from app.brain.pipeline import TranslationBrain  # noqa: E402
from app.config import AppConfig  # noqa: E402
from app.db.database import WorkbenchDB  # noqa: E402
from app.ir.enums import BlockType  # noqa: E402
from app.tracks.latex import (  # noqa: E402
    LatexPipelineOptions,
    TrackALatexPipeline,
    load_arxiv_project,
    load_latex_project,
    parse_latex_project,
)
from eval.console import safe_print  # noqa: E402
from eval.metrics import (  # noqa: E402
    evaluate_links_and_toc,
    evaluate_style_stats,
    evaluate_text_layer_cleanliness,
    extract_page_boxes,
    untranslated_blocks,
)

DEFAULT_ARXIV_BENCHMARKS: list[dict[str, str]] = [
    {
        "id": "neurips_attention_1706_03762",
        "arxiv_id": "1706.03762",
        "category": "NeurIPS/ICLR (dense math + booktabs three-line tables)",
        "title": "Attention Is All You Need",
    },
    {
        "id": "naacl_bert_1810_04805",
        "arxiv_id": "1810.04805",
        "category": "ACL/NAACL (custom macros + multi-file \\input)",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    },
    {
        "id": "acm_chi_2612_40848v1",
        "arxiv_id": "2612.40848v1",
        "category": "ACM acmart (complex tables + multi-author metadata)",
        "title": "Understanding User Reliance on AI with Smart Glasses in Procedural Tasks",
    },
]

_TAG_SPLIT_RE = re.compile(r"(<(?:/?[a-z]+(?:\s+id=\"\d+\")?\s*/?)>)")
_TECH_TOKEN_RE = re.compile(
    r"^(?:[A-Z]{2,}[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|\d+(?:\.\d+)?%?)$"
)
_BATCH_ITEM_RE = re.compile(
    r"(?:^|\n)\[\[(\d+)\]\]\s*(.*?)"
    r"(?=\n(?:\[Section:|\[Prev context:|\[Next context:|\[\[\d+\]\])|\Z)",
    re.DOTALL,
)

_ACADEMIC_LEXICON: dict[str, str] = {
    "abstract": "摘要",
    "introduction": "引言",
    "background": "背景",
    "related": "相关",
    "work": "工作",
    "method": "方法",
    "methods": "方法",
    "methodology": "方法论",
    "model": "模型",
    "models": "模型",
    "architecture": "架构",
    "training": "训练",
    "results": "结果",
    "experiments": "实验",
    "evaluation": "评测",
    "discussion": "讨论",
    "conclusion": "结论",
    "conclusions": "结论",
    "limitations": "局限性",
    "acknowledgments": "致谢",
    "acknowledgements": "致谢",
    "appendix": "附录",
    "table": "表",
    "figure": "图",
    "section": "章节",
    "attention": "注意力",
    "self-attention": "自注意力",
    "transformer": "Transformer",
    "transformers": "Transformer模型",
    "language": "语言",
    "representation": "表征",
    "representations": "表征",
    "pre-training": "预训练",
    "fine-tuning": "微调",
    "sequence": "序列",
    "transduction": "转导",
    "encoder": "编码器",
    "decoder": "解码器",
    "layer": "层",
    "layers": "层",
    "network": "网络",
    "neural": "神经",
    "learning": "学习",
    "user": "用户",
    "users": "用户",
    "reliance": "依赖",
    "glasses": "眼镜",
    "smart": "智能",
    "procedural": "流程性",
    "task": "任务",
    "tasks": "任务",
    "study": "研究",
    "participants": "参与者",
    "performance": "性能",
    "accuracy": "准确率",
    "dataset": "数据集",
    "datasets": "数据集",
    "benchmark": "基准",
    "baseline": "基线",
    "proposed": "所提出的",
    "system": "系统",
    "we": "我们",
    "our": "我们的",
    "this": "本文",
    "paper": "论文",
    "propose": "提出",
    "present": "展示",
    "show": "表明",
    "evaluate": "评估",
    "achieve": "达到",
    "achieves": "达到",
    "state-of-the-art": "最先进的",
    "significant": "显著的",
    "improvement": "提升",
    "based": "基于",
    "using": "使用",
    "with": "结合",
    "for": "用于",
    "in": "在",
    "on": "在",
    "and": "与",
    "of": "的",
    "the": "该",
    "a": "一种",
    "an": "一种",
    "is": "是",
    "are": "为",
    "that": "其",
    "to": "以",
    "by": "通过",
    "from": "来自",
    "as": "作为",
    "at": "在",
    "be": "为",
    "can": "能够",
    "has": "具有",
    "have": "具有",
}
_FALLBACK_SYLLABLES = ("分析", "结构", "机制", "实验", "特征", "计算", "语义", "映射")


def _translate_plain_segment(seg: str) -> str:
    if not seg or not seg.strip():
        return seg
    leading = seg[: len(seg) - len(seg.lstrip())]
    trailing = seg[len(seg.rstrip()) :]
    core = seg.strip()
    out_parts: list[str] = []
    tokens = re.findall(
        r"&(?:lt|gt|amp|quot|apos|#\d+|#x[0-9a-fA-F]+);|[A-Za-z][A-Za-z\-']*|\d+(?:\.\d+)?%?|[^A-Za-z0-9&]+|&",
        core,
    )
    translated_any_zh = False
    for tok in tokens:
        if tok.startswith("&") and tok.endswith(";"):
            out_parts.append(tok)
        elif re.match(r"^[A-Za-z]", tok):
            low = tok.lower()
            if low in _ACADEMIC_LEXICON:
                zh = _ACADEMIC_LEXICON[low]
                out_parts.append(zh)
                if any("\u4e00" <= c <= "\u9fff" for c in zh):
                    translated_any_zh = True
            elif _TECH_TOKEN_RE.match(tok):
                # Preserve technical ASCII acronyms (BLEU, GPU, BERT, WMT, AI, F1, etc.)
                out_parts.append(tok)
            else:
                h = sum(ord(c) for c in low) % len(_FALLBACK_SYLLABLES)
                out_parts.append(_FALLBACK_SYLLABLES[h])
                translated_any_zh = True
        else:
            out_parts.append(tok)
    joined = "".join(out_parts)
    if not translated_any_zh:
        joined = f"学术项{joined}"
    joined = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", joined)
    return f"{leading}{joined}{trailing}"


def _translate_tagged_zh(tagged: str) -> str:
    pieces = _TAG_SPLIT_RE.split(tagged)
    out: list[str] = []
    in_protected = False
    for p in pieces:
        if not p:
            continue
        if p.startswith("<") and p.endswith(">"):
            out.append(p)
            if p.startswith(("<cite ", "<cmd ", "<fn ", "<m ")) and not p.endswith("/>"):
                in_protected = True
            elif p.startswith(("</cite", "</cmd", "</fn", "</m")):
                in_protected = False
        elif in_protected:
            out.append(p)
        else:
            out.append(_translate_plain_segment(p))
    return "".join(out)


def realistic_zh_mock_handler(messages: list[dict[str, str]], stage: str) -> str:
    """Realistic Chinese + technical ASCII-dense mock handler for TranslationBrain."""
    user_msg = messages[-1]["content"] if messages else ""
    if stage == "glossary":
        return json.dumps(
            {"terms": [{"source": "Transformer", "target": "Transformer"}]},
            ensure_ascii=False,
        )
    if "Segments to translate:\n\n" in user_msg:
        body = user_msg.split("Segments to translate:\n\n", 1)[1]
        matches = _BATCH_ITEM_RE.findall(body)
        if matches:
            return "\n".join(
                f"[[{idx}]] {_translate_tagged_zh(txt.strip())}" for idx, txt in matches
            )
    for marker in (
        "with all inline tags preserved:\n\n",
        "Output ONLY the corrected translation:\n\n",
        "Source text:\n",
    ):
        if marker in user_msg:
            tail = user_msg.split(marker, 1)[1].strip()
            for stop in ("\n\nPrevious translation:", "\n\nDetected issues:"):
                if stop in tail:
                    tail = tail.split(stop, 1)[0].strip()
            return _translate_tagged_zh(tail)
    return _translate_tagged_zh(user_msg.splitlines()[-1] if user_msg else "学术译文")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return path


async def evaluate_single_arxiv_bundle(
    spec: dict[str, str],
    *,
    private_root: Path,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """Run full Track A pipeline + eval metrics on one real arXiv LaTeX bundle."""
    label = spec["id"]
    arxiv_id = spec["arxiv_id"]
    safe_stem = arxiv_id.replace("/", "_")
    extracted_dir = private_root / "extracted" / safe_stem
    out_dir = private_root / "outputs" / label
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if extracted_dir.is_dir() and any(extracted_dir.rglob("*.tex")):
        project = load_latex_project(extracted_dir, arxiv_id=arxiv_id)
    else:
        project = await load_arxiv_project(arxiv_id, private_root)

    parsed = parse_latex_project(project, source_lang="en", target_lang="zh")
    all_blocks = parsed.doc.iter_all_blocks()
    block_counts: dict[str, int] = {}
    for b in all_blocks:
        block_counts[b.block_type.value] = block_counts.get(b.block_type.value, 0) + 1
    tables = [b for b in all_blocks if b.block_type == BlockType.TABLE]
    three_line_tables = [b for b in tables if b.table and b.table.is_three_line]

    db_path = out_dir / "benchmark.db"
    if db_path.exists():
        db_path.unlink()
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
        pipeline = TrackALatexPipeline(brain)
        opts = LatexPipelineOptions(
            source_lang="en",
            target_lang="zh",
            build_translated=True,
            build_bilingual=True,
            max_heal_rounds=4,
            timeout_seconds=timeout_seconds,
        )
        result = await pipeline.run(
            Path(project.root_dir),
            out_dir,
            options=opts,
            output_stem=label,
        )
    finally:
        db.close()

    elapsed = round(time.perf_counter() - t0, 2)
    st = result.translation_result.stage3_stats if result.translation_result else None
    tc = result.translated_compile
    bc = result.bilingual_compile

    def _eval_compiled(comp: Any, *, measure_utb: bool) -> dict[str, Any]:
        if comp is None:
            return {"success": False}
        info: dict[str, Any] = {
            "success": comp.success,
            "engine_used": comp.engine_used,
            "engines_tried": comp.engines_tried,
            "compile_attempts": comp.compile_attempts,
            "forced_pass": comp.forced_pass,
            "page_count": comp.page_count,
            "repaired_blocks": len(comp.repaired_block_ids),
            "fallback_blocks": len(comp.fallback_block_ids),
            "error_count": len(comp.errors),
            "sample_errors": [
                {
                    "file": e.file_path,
                    "line": e.line,
                    "block_id": e.block_id,
                    "message": e.message[:140],
                }
                for e in comp.errors[:5]
            ],
            "synctex_line_records": len(comp.synctex_index.line_records)
            if comp.synctex_index
            else 0,
            "synctex_mapped_blocks": len(comp.synctex_index.block_locations)
            if comp.synctex_index
            else 0,
        }
        if comp.success and comp.pdf_path:
            clean = evaluate_text_layer_cleanliness(comp.pdf_path)
            lt = evaluate_links_and_toc(comp.pdf_path)
            style = evaluate_style_stats(comp.pdf_path)
            info["eval"] = {
                "text_layer_clean": clean["is_clean"],
                "toc_count": lt["toc_count"],
                "toc_invalid": lt["toc_invalid"],
                "links_total": lt["links_total"],
                "links_internal_broken": lt["links_internal_broken"],
                "bold_char_ratio": style["bold_char_ratio"],
                "italic_char_ratio": style["italic_char_ratio"],
                "total_chars": style["total_chars"],
            }
            if measure_utb:
                boxes = extract_page_boxes(comp.pdf_path)
                utb = untranslated_blocks(boxes, target_lang="zh")
                info["eval"]["utb_untranslated"] = utb["untranslated"]
                info["eval"]["utb_total_blocks"] = utb["blocks"]
                info["eval"]["utb_ratio"] = utb["ratio"]
            # Bidirectional SyncTeX round-trip sanity check on first mapped block
            if comp.synctex_index and comp.synctex_index.block_locations:
                first_bid = next(iter(comp.synctex_index.block_locations))
                loc0 = comp.synctex_index.block_locations[first_bid][0]
                cx = (loc0.bbox.x0 + loc0.bbox.x1) / 2.0
                cy = (loc0.bbox.y0 + loc0.bbox.y1) / 2.0
                inv_bid = comp.synctex_index.pdf_to_block(loc0.page_index, cx, cy)
                info["synctex_roundtrip_hit"] = inv_bid is not None
        return info

    return {
        "id": label,
        "arxiv_id": arxiv_id,
        "category": spec["category"],
        "title": spec["title"],
        "document_class": project.document_class,
        "main_tex": project.main_tex,
        "tex_files_total": len(project.tex_files),
        "tex_files_visited": len(parsed.file_order),
        "include_edges": len(project.include_edges),
        "bbl_files": len(project.bbl_files),
        "bib_files": len(project.bib_files),
        "sections_count": len(parsed.doc.sections),
        "blocks_total": len(all_blocks),
        "blocks_translatable": sum(1 for b in all_blocks if b.translatable),
        "block_type_counts": block_counts,
        "tables_total": len(tables),
        "three_line_tables": len(three_line_tables),
        "brain_stats": {
            "total_translatable": st.total_translatable if st else 0,
            "translated_blocks": st.translated_blocks if st else 0,
            "failed_blocks": st.failed_blocks if st else 0,
            "tag_failures": st.tag_failures if st else 0,
            "skipped_blocks": st.skipped_blocks if st else 0,
        },
        "translated_build": _eval_compiled(tc, measure_utb=True),
        "bilingual_build": _eval_compiled(bc, measure_utb=False),
        "elapsed_seconds": elapsed,
    }


async def run_m2_arxiv_benchmark(
    *,
    private_root: Path,
    baseline_output: Path | None = None,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for spec in DEFAULT_ARXIV_BENCHMARKS:
        safe_print(f"[RUN] {spec['id']} ({spec['arxiv_id']}) - {spec['category']}")
        entry = await evaluate_single_arxiv_bundle(
            spec,
            private_root=private_root,
            timeout_seconds=timeout_seconds,
        )
        results.append(entry)
        tb = entry["translated_build"]
        bb = entry["bilingual_build"]
        bs = entry["brain_stats"]
        safe_print(
            f"  Brain: {bs['translated_blocks']}/{bs['total_translatable']} translated "
            f"(failed={bs['failed_blocks']}, tag_fail={bs['tag_failures']})"
        )
        safe_print(
            f"  Translated: ok={tb.get('success')} engine={tb.get('engine_used')} "
            f"pages={tb.get('page_count')} attempts={tb.get('compile_attempts')} "
            f"forced={tb.get('forced_pass')} fb={tb.get('fallback_blocks')} "
            f"synctex_blocks={tb.get('synctex_mapped_blocks')} "
            f"eval={tb.get('eval')}"
        )
        safe_print(
            f"  Bilingual : ok={bb.get('success')} engine={bb.get('engine_used')} "
            f"pages={bb.get('page_count')} attempts={bb.get('compile_attempts')} "
            f"forced={bb.get('forced_pass')} fb={bb.get('fallback_blocks')} "
            f"synctex_blocks={bb.get('synctex_mapped_blocks')} "
            f"eval={bb.get('eval')}"
        )
        if tb.get("sample_errors"):
            safe_print(f"  [WARN] Translated errors: {tb['sample_errors'][:3]}")
        if bb.get("sample_errors"):
            safe_print(f"  [WARN] Bilingual errors: {bb['sample_errors'][:3]}")

    all_ok = all(
        r["translated_build"].get("success") and r["bilingual_build"].get("success")
        for r in results
    )
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "milestone": "M2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "all_builds_succeeded": all_ok,
        "papers_tested": len(results),
        "papers": results,
    }
    if baseline_output is not None:
        _write_json_atomic(baseline_output, report)
        safe_print(f"[OK] Saved M2 arXiv baseline report -> {baseline_output}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M2 Track A benchmark on 3 real arXiv bundles.")
    ap.add_argument(
        "--private-root",
        default=str(_REPO_ROOT / "benchmarks" / "private" / "arxiv"),
        help="Gitignored directory holding downloaded arXiv bundles and build outputs.",
    )
    ap.add_argument(
        "--output",
        default=str(_REPO_ROOT / "benchmarks" / "baselines" / "m2_arxiv_baseline.json"),
        help="Path to write aggregate JSON baseline report (contains no private sources).",
    )
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()

    report = asyncio.run(
        run_m2_arxiv_benchmark(
            private_root=Path(args.private_root),
            baseline_output=Path(args.output),
            timeout_seconds=args.timeout,
        )
    )
    return 0 if report["all_builds_succeeded"] else 1


if __name__ == "__main__":
    sys.exit(main())
