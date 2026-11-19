"""样张脚本、回归测试和后端自测共用的本地论文位置。"""
from __future__ import annotations

import os
from pathlib import Path

PROGRAM_DIR = Path(__file__).resolve().parents[1]
SAMPLE_PDF = PROGRAM_DIR / "samples" / "sample_paper.pdf"
PAPER_NAME = "Observing a robot peer's failures facilitates students' classroom learning.pdf"
PAPER_ENV = "PAPER_TRANSLATOR_TEST_PAPER"


def find_paper(program_dir: Path = PROGRAM_DIR) -> Path | None:
    if override := os.environ.get(PAPER_ENV):
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None

    workspace = program_dir.parent
    for directory in (workspace / "documents" / "originals", workspace / "文档" / "原文",
                      workspace, program_dir):
        candidate = directory / PAPER_NAME
        if candidate.is_file():
            return candidate
    return None
