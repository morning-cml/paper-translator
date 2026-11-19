"""命令行入口：脚本化翻译文档（PDF / Word / PowerPoint / Markdown / TXT / SRT）。

示例：
    python translate_cli.py paper.pdf                    # 纯译文，输出 paper_translation.pdf
    python translate_cli.py paper.pdf -o out.pdf --mode bilingual
    python translate_cli.py paper.pdf --mock             # 离线占位翻译（测试排版）
    python translate_cli.py paper.pdf --api-key sk-xxx --model deepseek-v4-pro
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import load_config
from src.paths import OutputError
from src.pipeline import (PageRangeError, check_connection, default_output_path,
                          translate_document, validate_document_paths)
from src.translator import TranslatorError


def main() -> int:
    ap = argparse.ArgumentParser(
        description="科研文档翻译工具（PDF / Word / PowerPoint / Markdown / TXT / SRT）")
    ap.add_argument("input",
                    help="输入文件路径（.pdf .docx .pptx .md .txt .srt）")
    ap.add_argument("-o", "--output", help="输出路径（默认 <输入名>_translation.<原扩展名>，双语模式另带后缀）")
    ap.add_argument("--mode",
                    choices=["translated", "bilingual", "sidebyside", "updown"],
                    help="translated=纯译文；bilingual=双语·前后页；"
                         "sidebyside=双语·左右对照宽页；updown=双语·上下对照长页"
                         "（页宽不变，屏幕上看字最大）")
    ap.add_argument("--model", help="DeepSeek 模型（如 deepseek-v4-flash / deepseek-v4-pro）")
    ap.add_argument("--api-key", dest="api_key", help="DeepSeek API Key")
    ap.add_argument("--glossary", help="术语库 CSV 路径")
    ap.add_argument("--mock", action="store_true", help="使用离线占位翻译（不联网，用于测试）")
    ap.add_argument("--backend", choices=["auto", "pymupdf", "reportlab"],
                    help="回填后端：auto=优先 PyMuPDF；pymupdf=强制；reportlab=兼容覆盖")
    ap.add_argument("--font", dest="font_path", help="中文字体文件路径（ttf/otf），默认自动找 fonts/ 目录")
    ap.add_argument("--pages", type=int, default=None,
                    help="试译模式：只翻译前 N 页（其余页保留原文，便宜预览）")
    ap.add_argument("--page-range", dest="page_range", default=None,
                    help='只翻指定页码，1 起，如 "1-3,5,8-"（单页/区间/开口区间，'
                         "逗号分隔）。给了本项则忽略 --pages；大文档可据此分批翻，"
                         "已译段走缓存不重复计费")
    ap.add_argument("--no-cache", action="store_true",
                    help="禁用持久化翻译缓存（默认开启，同段落重跑不重复计费）")
    ap.add_argument("--refresh-cache", action="store_true",
                    help="忽略已有缓存重新翻译并覆盖旧结果（上次翻得不对时用）")
    ap.add_argument("--domain", help="学科领域（影响翻译口径，默认 计算机科学）")
    ap.add_argument("--no-auto-glossary", action="store_true",
                    help="关闭「本文术语表」（默认开启：译前抽取全文高频术语、"
                         "一次性译出并全篇统一译名，只多花一次请求且进缓存）")
    ap.add_argument("--save-glossary", dest="save_glossary_path", default=None,
                    metavar="CSV", help="把自动抽取的术语表导出到该 CSV，"
                                        "格式同 glossary/cs_terms.csv，可人工挑拣后并入静态库")
    ap.add_argument("--formula-font", dest="formula_font_pattern", default=None,
                    help="追加的数学字体名正则（内置表收不全时用，如 'MyMath|XITS'）")
    ap.add_argument("--formula-char", dest="formula_char_pattern", default=None,
                    help="追加的「必须图像保护」字符正则（如 '[←-⇿]'）")
    ap.add_argument("--source", dest="source_lang",
                    help="源语言代码：auto(默认)/en/zh/ja/ko/de/fr/es/ru/pt/it")
    ap.add_argument("--target", dest="target_lang",
                    help="目标语言代码：zh(默认)/en/ja/ko/de/fr/es/ru/pt/it")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"找不到输入文件：{in_path}")
        return 1

    cfg = load_config(
        output_mode=args.mode,
        model=args.model,
        api_key=args.api_key,
        glossary_path=args.glossary,
        render_backend=args.backend,
        font_path=args.font_path,
        max_pages=args.pages,
        page_range=args.page_range,
        use_cache=(False if args.no_cache else None),
        refresh_cache=(True if args.refresh_cache else None),
        domain=args.domain,
        auto_glossary=(False if args.no_auto_glossary else None),
        save_glossary_path=args.save_glossary_path,
        formula_font_pattern=args.formula_font_pattern,
        formula_char_pattern=args.formula_char_pattern,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
    )
    out_path = Path(args.output) if args.output else default_output_path(args.input, cfg.output_mode)

    def progress(msg: str, frac: float):
        print(f"[{int(frac * 100):3d}%] {msg}")

    try:
        validate_document_paths(str(in_path), str(out_path))
        # 路径有效后再检查服务。离线 Mock 不访问 API。
        if not args.mock:
            ok, msg = check_connection(cfg)
            print(msg)
            if not ok:
                return 2
        res = translate_document(str(in_path), str(out_path), cfg,
                                 mock=args.mock, progress=progress)
    except PageRangeError as e:
        print(f"\n--page-range 有误：{e}")
        return 2
    except (TranslatorError, OutputError) as e:
        print(f"\n翻译失败：{e}")
        return 2
    scope = f"{res['pages']} 页，" if res.get("pages") else ""
    print(f"\n完成：{scope}{res['blocks']} 段，输出 → {res['output']}"
          f"（模式：{res['mode']}，后端：{res.get('backend', '?')}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
