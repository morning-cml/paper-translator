"""Workbench workspace directory manager and atomic per-job artifact manifest."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import write_text_atomic
from app.db.database import utc_now_iso
from app.ir.enums import TrackType
from app.runtime_paths import user_data_dir
from app.tracks.pdf.renderer import atomic_write_bytes

JobBilingualLayout = Literal["side_by_side", "interleaved", "top_bottom", "latex_inline"]
PDF_BILINGUAL_LAYOUTS: frozenset[str] = frozenset({"side_by_side", "interleaved", "top_bottom"})
LATEX_BILINGUAL_LAYOUTS: frozenset[str] = frozenset(
    {"side_by_side", "interleaved", "top_bottom", "latex_inline"}
)


class JobArtifactManifest(BaseModel):
    """Persistent manifest mapping a job to its input, IR, outputs, and render metadata."""

    job_id: str
    doc_id: str = ""
    track: TrackType
    title: str = ""
    title_is_user_defined: bool = False
    source_name: str = ""
    source_path: str = ""
    arxiv_ref: str | None = None
    latex_project_root: str | None = None
    latex_main_tex: str | None = None

    original_pdf_path: str | None = None
    translated_pdf_path: str | None = None
    bilingual_pdf_path: str | None = None
    bilingual_reflow_pdf_path: str | None = None
    bilingual_html_path: str | None = None
    translated_output_path: str | None = None
    bilingual_output_path: str | None = None
    ir_json_path: str | None = None
    synctex_json_path: str | None = None
    bilingual_synctex_json_path: str | None = None
    alignment_json_path: str | None = None

    bilingual_layout: str = "side_by_side"
    output_mode: str = "dual_pdf"
    enable_yolo: bool = True
    enable_ocr: bool = True
    enable_vlm: bool = False
    enable_critic: bool = False
    pause_for_glossary_review: bool = False

    artifact_version: int = 1
    bilingual_reflow_dirty: bool = False
    partial_render_count: int = 0
    last_rendered_pages: list[int] = Field(default_factory=list)
    failed_block_ids: list[str] = Field(default_factory=list)
    qa_summary: dict[str, Any] = Field(default_factory=dict)
    vlm_report: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class WorkbenchWorkspace:
    """Manages isolated `data/uploads`, `data/outputs`, and `data/exports` directories."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        resolved = user_data_dir() if data_dir is None else Path(data_dir)
        self.data_dir = resolved.resolve()
        self.uploads_dir = self.data_dir / "uploads"
        self.outputs_dir = self.data_dir / "outputs"
        self.exports_dir = self.data_dir / "exports"
        for d in (self.data_dir, self.uploads_dir, self.outputs_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def upload_dir_for_job(self, job_id: str) -> Path:
        p = self.uploads_dir / job_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def output_dir_for_job(self, job_id: str) -> Path:
        p = self.outputs_dir / job_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def manifest_path(self, job_id: str) -> Path:
        return self.output_dir_for_job(job_id) / "manifest.json"

    def save_upload_bytes(self, job_id: str, safe_filename: str, payload: bytes) -> Path:
        dest = self.upload_dir_for_job(job_id) / safe_filename
        return atomic_write_bytes(dest, payload)

    def save_manifest(self, manifest: JobArtifactManifest) -> Path:
        manifest.updated_at = utc_now_iso()
        path = self.manifest_path(manifest.job_id)
        payload = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        return write_text_atomic(path, payload)

    def load_manifest(self, job_id: str) -> JobArtifactManifest | None:
        path = self.outputs_dir / job_id / "manifest.json"
        if not path.is_file():
            return None
        try:
            return JobArtifactManifest.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def export_file_atomic(self, source_path: str | Path, export_filename: str) -> Path:
        """Atomically copy an output artifact into `data/exports/` with locked-file fallback."""
        src = Path(source_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Source artifact missing: {src}")
        target = self.exports_dir / export_filename
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        try:
            shutil.copyfile(src, tmp)
            try:
                os.replace(tmp, target)
                return target
            except PermissionError:
                for n in range(1, 100):
                    alt = target.with_name(f"{target.stem} ({n}){target.suffix}")
                    try:
                        os.replace(tmp, alt)
                        return alt
                    except PermissionError:
                        continue
                raise
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    def cleanup_job_dirs(self, job_id: str) -> None:
        for base in (self.uploads_dir, self.outputs_dir):
            d = base / job_id
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
