"""Multi-signal PDF layout analysis, DocLayout-YOLO ONNX, arbitrary multi-column reading
order, native rotation transforms, running header/footer isolation, reference section state
machine, and RapidOCR scanned-page pipeline.

Guards v1 regressions:
- #8: Arbitrary 1/2/3+ column discovery with narrow gutters (~10pt) and mixed full-width
  bands (e.g. full-width title/abstract over 2-col or 3-col body).
- #14: Explicit Page Header/Footer separation and reference-section state machine immune
  to running headers (`[12]`, `12.`, `7 REFERENCES`, `参考文献`).
- #28: Scanned-page RapidOCR with `det_limit_side_len=2400`, `det_limit_type="max"`,
  `use_cls=False`, discard vertical edge noise (`h > 2w and h > 25pt`), local paper
  background color sampling, and no math false-positives on OCR text.
"""

from __future__ import annotations

import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from app.config import discover_legacy_repo_root
from app.ir.models import BBox
from app.runtime_paths import default_models_dir

MODEL_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.onnx"
DEFAULT_LOCAL_MODEL_PATH = default_models_dir() / MODEL_FILENAME


def discover_legacy_model_path() -> Path | None:
    """Locate optional read-only legacy DocLayout-YOLO ONNX weights, or None if absent."""
    legacy_root = discover_legacy_repo_root()
    if legacy_root is not None:
        cand = legacy_root / "app" / "data" / "models" / MODEL_FILENAME
        if cand.is_file():
            return cand
    return None


DEFAULT_LEGACY_MODEL_PATH: Path | None = discover_legacy_model_path()

DOCSTRUCT_CLASSES: dict[int, str] = {
    0: "title",
    1: "plain_text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}

_REFERENCE_HEADING_RE = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2})?|[IVXLCDM]+)\s*\.?\s*)?"
    r"(?:references?(?:\s*(?:and|&)\s*notes?)?|notes?\s*(?:and|&)\s*references?|"
    r"bibliography|works\s+cited|literature\s+cited|参考文献)\s*:?\s*$",
    re.IGNORECASE,
)
_POST_REFERENCE_HEADING_RE = re.compile(
    r"^(?:(?:[A-Z]\.?\d*|\d{1,2}(?:\.\d{1,2})?)\s*\.?\s*)?"
    r"(?:appendix(?:\s+[A-Z0-9]+)?|appendices|supplementary(?:\s+\w+)?|"
    r"supporting\s+information|author\s+biograph(?:y|ies)|biograph(?:y|ies)|"
    r"acknowledg(?:e)?ments?|附录(?:\s*[A-Z0-9一二三四五六七八九十]+)?)\b",
    re.IGNORECASE,
)
_POST_REF_RUNIN_RE = re.compile(
    r"^(?:acknowledg(?:e)?ments?|funding|author\s+contributions?|"
    r"competing\s+interests?|data\s+and\s+materials\s+availability|"
    r"supplementary\s+materials?)\s*:\s+\S",
    re.IGNORECASE,
)
_BRACKET_REF_START_RE = re.compile(r"^\[\d{1,4}\]\s+\S")
_NUMBERED_REF_START_RE = re.compile(r"^\d{1,4}\.\s+[A-Z\u4e00-\u9fff]")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—]\s*)?(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?(?:\s*[-–—])?$",
    re.IGNORECASE,
)


def clamp_visual_rect(
    rect: pymupdf.Rect | tuple[float, float, float, float], page: pymupdf.Page
) -> BBox:
    """Normalize and clamp a rect ALREADY in visual `page.rect` coordinates (e.g. `get_links`)."""
    r = pymupdf.Rect(rect)
    pw = max(float(page.rect.width), 1.0)
    ph = max(float(page.rect.height), 1.0)
    x0 = max(0.0, min(pw, float(min(r.x0, r.x1))))
    y0 = max(0.0, min(ph, float(min(r.y0, r.y1))))
    x1 = max(x0, min(pw, float(max(r.x0, r.x1))))
    y1 = max(y0, min(ph, float(max(r.y0, r.y1))))
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def to_visual_rect(
    rect: pymupdf.Rect | tuple[float, float, float, float], page: pymupdf.Page
) -> BBox:
    """Convert an unrotated PyMuPDF page coordinate rect into visual display coordinates."""
    r = pymupdf.Rect(rect)
    if page.rotation != 0:
        r = r * page.rotation_matrix
    return clamp_visual_rect(r, page)


def to_unrotated_rect(bbox: BBox, page: pymupdf.Page) -> pymupdf.Rect:
    """Convert a visual display BBox back to PyMuPDF's unrotated page coordinates."""
    r = pymupdf.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
    if page.rotation != 0:
        r = r * page.derotation_matrix
    return r.normalize()


def named_dest_to_visual_point(
    to_val: Any,
    target_page: pymupdf.Page,
) -> tuple[float, float] | None:
    """Convert a `LINK_NAMED` / `resolve_names()` PDF bottom-left `(x, y)` into visual coords.

    In PyMuPDF 1.28, `LINK_GOTO` `to` points are already visual top-left, whereas
    `LINK_NAMED` `to` points (and `doc.resolve_names()`) are raw unrotated PDF bottom-left
    user-space coordinates. Multiplying by `transformation_matrix` converts PDF bottom-left
    to MuPDF unrotated top-left, and `rotation_matrix` maps into visual display space.
    """
    if to_val is None:
        return None
    tx: float | None = None
    ty: float | None = None
    if isinstance(to_val, (tuple, list)) and len(to_val) >= 2:
        tx, ty = float(to_val[0]), float(to_val[1])
    elif hasattr(to_val, "x") and hasattr(to_val, "y"):
        tx, ty = float(to_val.x), float(to_val.y)
    if tx is None or ty is None:
        return None
    pt = pymupdf.Point(tx, ty) * target_page.transformation_matrix
    if target_page.rotation != 0:
        pt = pt * target_page.rotation_matrix
    pw = max(float(target_page.rect.width), 1.0)
    ph = max(float(target_page.rect.height), 1.0)
    return (
        max(0.0, min(pw, float(pt.x))),
        max(0.0, min(ph, float(pt.y))),
    )


def rotate_dir_vector(dx: float, dy: float, rotation: int) -> tuple[float, float]:
    """Rotate a line direction vector `(dx, dy)` by page rotation into visual display space."""
    rot = rotation % 360
    if rot == 90:
        return (-dy, dx)
    if rot == 180:
        return (-dx, -dy)
    if rot == 270:
        return (dy, -dx)
    return (dx, dy)


@dataclass(frozen=True)
class LayoutRegion:
    """Single AI-detected or geometric layout region in visual page coordinates."""

    label: str
    bbox: BBox
    confidence: float = 1.0


@dataclass(frozen=True)
class OCRLineResult:
    """Single OCR-detected text line in visual page coordinates with sampled paper color."""

    text: str
    bbox: BBox
    confidence: float
    bg_rgb: tuple[float, float, float]
    estimated_font_size: float


def resolve_yolo_model_path(explicit: str | Path | None = None) -> Path | None:
    """Locate optional DocLayout-YOLO ONNX weights without modifying read-only legacy assets."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_model = (os.environ.get("PAPER_TRANSLATOR_YOLO_MODEL") or "").strip()
    if env_model:
        candidates.append(Path(env_model))
    candidates.append(default_models_dir() / MODEL_FILENAME)
    legacy = discover_legacy_model_path()
    if legacy is not None:
        candidates.append(legacy)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class DocLayoutYOLODetector:
    """Lazy ONNX DocLayout-YOLO (DocStructBench) detector returning visual-space regions."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        conf_threshold: float = 0.35,
        imgsz: int = 1024,
        render_scale: float = 2.0,
    ) -> None:
        self._path = resolve_yolo_model_path(model_path)
        self._conf = conf_threshold
        self._imgsz = imgsz
        self._scale = render_scale
        self._sess: Any = None
        self._input_name: str = ""
        self._lock = threading.Lock()
        self.error: str | None = None

    @property
    def available(self) -> bool:
        return self._path is not None and self.error is None

    def _ensure_session(self) -> bool:
        if self._sess is not None:
            return True
        if self._path is None or self.error is not None:
            return False
        with self._lock:
            if self._sess is not None:
                return True
            try:
                import onnxruntime as ort

                self._sess = ort.InferenceSession(
                    str(self._path),
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self._sess.get_inputs()[0].name
                return True
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return False

    def detect_page(self, page: pymupdf.Page) -> list[LayoutRegion]:
        """Run DocLayout-YOLO on `page` and return regions in visual `page.rect` coords."""
        if not self._ensure_session():
            return []
        try:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(self._scale, self._scale), alpha=False)
            pil = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            w0, h0 = pil.width, pil.height
            if w0 <= 0 or h0 <= 0:
                return []

            ratio = min(self._imgsz / w0, self._imgsz / h0)
            nw, nh = max(1, int(round(w0 * ratio))), max(1, int(round(h0 * ratio)))
            resized = np.asarray(pil.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
            canvas = np.full((self._imgsz, self._imgsz, 3), 114, dtype=np.uint8)
            dx = (self._imgsz - nw) // 2
            dy = (self._imgsz - nh) // 2
            canvas[dy : dy + nh, dx : dx + nw] = resized
            # BGR channel order + NCHW float32 [0, 1] matching YOLO training pipeline
            blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

            out = self._sess.run(None, {self._input_name: blob})[0]
            det = out[0] if out.ndim == 3 else out
            if det.ndim != 2 or det.shape[-1] < 6:
                raise ValueError(f"Unexpected YOLO output shape: {out.shape}")

            pw = float(page.rect.width)
            ph = float(page.rect.height)
            regions: list[LayoutRegion] = []
            for row in det:
                x1, y1, x2, y2, conf, cls_id = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    int(row[5]),
                )
                if conf < self._conf:
                    continue
                label = DOCSTRUCT_CLASSES.get(cls_id)
                if label is None:
                    continue
                px0 = max(0.0, min(pw, (min(x1, x2) - dx) / ratio / self._scale))
                px1 = max(px0, min(pw, (max(x1, x2) - dx) / ratio / self._scale))
                py0 = max(0.0, min(ph, (min(y1, y2) - dy) / ratio / self._scale))
                py1 = max(py0, min(ph, (max(y1, y2) - dy) / ratio / self._scale))
                if (px1 - px0) < 6.0 or (py1 - py0) < 6.0:
                    continue
                regions.append(
                    LayoutRegion(
                        label=label,
                        bbox=BBox(x0=px0, y0=py0, x1=px1, y1=py1),
                        confidence=round(conf, 4),
                    )
                )
            return regions
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return []


def is_scanned_page(page: pymupdf.Page) -> bool:
    """Detect whether `page` is a scanned raster page lacking an embedded text layer."""
    text = (page.get_text("text") or "").strip()
    alpha_chars = sum(1 for ch in text if ch.isalnum())
    if alpha_chars >= 15:
        return False

    images = page.get_images(full=True)
    if not images:
        return False
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    for img in images:
        xref = img[0]
        try:
            for rect in page.get_image_rects(xref):
                vrect = to_visual_rect(rect, page)
                if (vrect.area / page_area) >= 0.35:
                    return True
        except Exception:
            continue
    return alpha_chars == 0 and len(images) > 0


def sample_border_background_rgb(
    img_rgb: np.ndarray,
    bbox_px: tuple[int, int, int, int],
) -> tuple[float, float, float]:
    """Sample median background RGB in `[0, 1]` from a 3px border ring around `bbox_px` (#28)."""
    h, w = img_rgb.shape[:2]
    x0, y0, x1, y1 = bbox_px
    pad = 4
    ox0 = max(0, x0 - pad)
    oy0 = max(0, y0 - pad)
    ox1 = min(w, x1 + pad)
    oy1 = min(h, y1 + pad)

    samples: list[np.ndarray] = []
    if oy0 < y0 and ox1 > ox0:
        samples.append(img_rgb[oy0:y0, ox0:ox1].reshape(-1, 3))
    if y1 < oy1 and ox1 > ox0:
        samples.append(img_rgb[y1:oy1, ox0:ox1].reshape(-1, 3))
    if ox0 < x0 and y1 > y0:
        samples.append(img_rgb[max(0, y0) : min(h, y1), ox0:x0].reshape(-1, 3))
    if x1 < ox1 and y1 > y0:
        samples.append(img_rgb[max(0, y0) : min(h, y1), x1:ox1].reshape(-1, 3))

    if not samples:
        return (1.0, 1.0, 1.0)
    border = np.concatenate(samples, axis=0)
    if border.size == 0:
        return (1.0, 1.0, 1.0)
    # Use 75th percentile (bright paper bias) to avoid dark adjacent text bleeding into sample
    rgb = np.percentile(border, 75, axis=0) / 255.0
    return (
        float(np.clip(rgb[0], 0.0, 1.0)),
        float(np.clip(rgb[1], 0.0, 1.0)),
        float(np.clip(rgb[2], 0.0, 1.0)),
    )


class ScannedPageOCR:
    """RapidOCR wrapper tuned strictly per v1 lesson #28."""

    def __init__(
        self,
        *,
        det_limit_side_len: int = 2400,
        det_limit_type: str = "max",
        use_cls: bool = False,
        render_dpi: int = 220,
    ) -> None:
        self.det_limit_side_len = det_limit_side_len
        self.det_limit_type = det_limit_type
        self.use_cls = use_cls
        self.render_dpi = render_dpi
        self._engine: Any = None
        self._lock = threading.Lock()
        self.error: str | None = None

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        if self.error is not None:
            return False
        with self._lock:
            if self._engine is not None:
                return True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR(
                    det_limit_side_len=self.det_limit_side_len,
                    det_limit_type=self.det_limit_type,
                    use_cls=self.use_cls,
                )
                return True
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return False

    def ocr_page(self, page: pymupdf.Page) -> list[OCRLineResult]:
        """Run tuned RapidOCR on `page`, discarding vertical margin noise & sampling paper bg."""
        if not self._ensure_engine():
            return []
        scale = self.render_dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        img_rgb = (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, pix.n)[:, :, :3]
            .copy()
        )

        raw_result, _elapse = self._engine(img_rgb, use_cls=self.use_cls)
        if not raw_result:
            return []

        pw = float(page.rect.width)
        ph = float(page.rect.height)
        lines: list[OCRLineResult] = []
        for item in raw_result:
            if len(item) < 3:
                continue
            poly, text, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
            if not text or conf < 0.35:
                continue
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            x0_px, x1_px = int(min(xs)), int(max(xs))
            y0_px, y1_px = int(min(ys)), int(max(ys))

            x0 = max(0.0, min(pw, min(xs) / scale))
            x1 = max(x0, min(pw, max(xs) / scale))
            y0 = max(0.0, min(ph, min(ys) / scale))
            y1 = max(y0, min(ph, max(ys) / scale))
            bw = x1 - x0
            bh = y1 - y0
            if bw <= 1.0 or bh <= 1.0:
                continue
            # V1 lesson #28: discard vertical margin/binding noise
            if bh > 2.0 * bw and bh > 25.0:
                continue

            bg_rgb = sample_border_background_rgb(img_rgb, (x0_px, y0_px, x1_px, y1_px))
            est_size = max(7.0, min(28.0, bh * 0.78))
            lines.append(
                OCRLineResult(
                    text=text,
                    bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
                    confidence=conf,
                    bg_rgb=bg_rgb,
                    estimated_font_size=round(est_size, 2),
                )
            )
        return lines


# ---------------------------------------------------------------------------
# Arbitrary 1/2/3+ Column Band Decomposition & Reading Order (#8)
# ---------------------------------------------------------------------------


@dataclass
class _ColumnSpan:
    col_index: int
    x0: float
    x1: float


def _find_vertical_gutters(
    boxes: list[BBox],
    *,
    page_width: float,
    min_gutter_pt: float = 6.5,
    min_col_width_pt: float = 60.0,
) -> list[float]:
    """Find vertical whitespace gutter x-centers splitting `boxes` into 1, 2, 3, ... columns.

    Uses 1D horizontal coverage projection with deep-valley detection so:
    - Narrow journal gutters (down to ~7-10pt, #8) and 3+ column layouts are discovered cleanly,
    - A small centered author block sitting over the 2-column gutter (e.g. ACM CHI page 1)
      does not mask a 2-column body valley below it!
    """
    if len(boxes) < 2 or page_width <= 2 * min_col_width_pt:
        return []

    # Exclude full-width spanning boxes (> 62% of page width) when probing column gutters
    narrow = [b for b in boxes if b.width < page_width * 0.62]
    if len(narrow) < 2:
        return []

    n_bins = max(int(round(page_width)), 100)
    bin_w = page_width / n_bins
    # Weight each horizontal bin by vertical box height (pt) so tall multi-line body columns
    # are NEVER outweighed by a few short 1-line author blocks straddling the gutter!
    coverage = np.zeros(n_bins, dtype=np.int32)
    for b in narrow:
        # Shrink each box slightly (0.8pt) so tight margins don't bridge 9-10pt gutters
        i0 = max(0, min(n_bins - 1, int((b.x0 + 0.8) / bin_w)))
        i1 = max(i0 + 1, min(n_bins, int((b.x1 - 0.8) / bin_w)))
        weight = max(1, int(round(b.height)))
        coverage[i0:i1] += weight

    nonzero = np.where(coverage > 0)[0]
    if nonzero.size == 0:
        return []
    left_edge = int(nonzero[0])
    right_edge = int(nonzero[-1])

    def _collect_runs(threshold: int) -> list[tuple[float, float]]:
        found: list[tuple[float, float]] = []
        in_gap = False
        gap_start = 0
        for idx in range(left_edge, right_edge + 1):
            if coverage[idx] <= threshold:
                if not in_gap:
                    in_gap = True
                    gap_start = idx
            elif in_gap:
                in_gap = False
                gap_w = (idx - gap_start) * bin_w
                if gap_w >= min_gutter_pt:
                    center_x = ((gap_start + idx) * 0.5) * bin_w
                    found.append((center_x, gap_w))
        return found

    # Pass 1: strict zero-coverage gutters
    gutters = _collect_runs(0)

    # Pass 2: if no strict zero-coverage gutter exists, allow a deep vertical-height valley
    # (<= 22% of smaller flanking column height) so a centered 3-col author grid on page 1
    # never masks a 2-col body below it (both on line-level and block-level inputs)!
    if not gutters and len(narrow) >= 4:
        max_cov = int(coverage.max())
        valley_thresh = max(1, int(max_cov * 0.22))
        for cx, gw in _collect_runs(valley_thresh):
            c_bin = max(left_edge + 1, min(right_edge - 1, int(cx / bin_w)))
            left_peak = int(coverage[left_edge:c_bin].max()) if c_bin > left_edge else 0
            right_peak = int(coverage[c_bin : right_edge + 1].max()) if c_bin < right_edge else 0
            flank_min = min(left_peak, right_peak)
            v_lo = max(left_edge, c_bin - 2)
            v_hi = min(right_edge + 1, c_bin + 3)
            valley_min = int(coverage[v_lo:v_hi].min())
            if flank_min >= 60 and valley_min <= max(1, int(flank_min * 0.25)):
                gutters.append((cx, gw))

    if not gutters:
        return []

    # Keep only gutters that leave genuine columns on both sides with non-crossing boxes
    valid_splits: list[float] = []
    boundaries = [left_edge * bin_w, *[g[0] for g in gutters], (right_edge + 1) * bin_w]
    for i, (cx, _gw) in enumerate(gutters):
        left_x = boundaries[i]
        right_x = boundaries[i + 2]
        if (cx - left_x) < min_col_width_pt or (right_x - cx) < min_col_width_pt:
            continue
        left_cnt = sum(1 for b in narrow if (b.x0 + b.x1) * 0.5 < cx and b.x1 <= cx + 4.0)
        right_cnt = sum(1 for b in narrow if (b.x0 + b.x1) * 0.5 > cx and b.x0 >= cx - 4.0)
        if left_cnt >= 1 and right_cnt >= 1:
            valid_splits.append(cx)

    filtered: list[float] = []
    for cx in sorted(valid_splits):
        if not filtered or (cx - filtered[-1]) >= min_col_width_pt:
            filtered.append(cx)
    return filtered


def order_boxes_reading_flow(
    items: list[tuple[int, BBox]],
    *,
    page_width: float,
    min_gutter_pt: float = 6.5,
) -> list[tuple[int, int]]:
    """Order `(item_id, BBox)` into true visual reading order across arbitrary columns (#8).

    Returns list of `(item_id, column_index)` sorted in reading order.
    Handles mixed full-width bands (title/abstract/spanning figures) interleaved with
    1, 2, 3, or more columns.
    """
    if not items:
        return []
    if len(items) == 1:
        return [(items[0][0], 0)]

    all_boxes = [b for _, b in items]
    # Detect global page column splits from narrow blocks
    global_splits = _find_vertical_gutters(
        all_boxes, page_width=page_width, min_gutter_pt=min_gutter_pt
    )

    if not global_splits:
        ordered = sorted(items, key=lambda it: (round(it[1].y0, 1), round(it[1].x0, 1)))
        return [(idx, 0) for idx, _ in ordered]

    # Classify each item as spanning (crosses a gutter by > 12pt on both sides) or column-bound
    spanning: list[tuple[int, BBox]] = []
    columnar: list[tuple[int, BBox]] = []
    for idx, box in items:
        crosses = any((box.x0 < s - 12.0 and box.x1 > s + 12.0) for s in global_splits)
        if crosses:
            spanning.append((idx, box))
        else:
            columnar.append((idx, box))

    # Re-bucket columnar items cleanly so every columnar item belongs to exactly one band
    spanning.sort(key=lambda it: (it[1].y0, it[1].x0))
    final_bands: list[tuple[str, list[tuple[int, BBox]]]] = []
    span_y_ranges = [(sp_idx, sp_box) for sp_idx, sp_box in spanning]

    def _band_for_y(yc: float) -> int:
        for bi, (_, sb) in enumerate(span_y_ranges):
            if yc < (sb.y0 + sb.y1) * 0.5:
                return bi
        return len(span_y_ranges)

    col_buckets: dict[int, list[tuple[int, BBox]]] = {i: [] for i in range(len(span_y_ranges) + 1)}
    for idx, box in columnar:
        b_idx = _band_for_y((box.y0 + box.y1) * 0.5)
        col_buckets[b_idx].append((idx, box))

    for bi in range(len(span_y_ranges) + 1):
        if col_buckets[bi]:
            final_bands.append(("cols", col_buckets[bi]))
        if bi < len(span_y_ranges):
            final_bands.append(("span", [span_y_ranges[bi]]))

    result: list[tuple[int, int]] = []
    for kind, band_items in final_bands:
        if kind == "span":
            for idx, _ in sorted(band_items, key=lambda it: (it[1].y0, it[1].x0)):
                result.append((idx, 0))
            continue

        # Refine column splits locally for this band (e.g. 2-col top vs 3-col bottom)
        local_splits = (
            _find_vertical_gutters(
                [b for _, b in band_items],
                page_width=page_width,
                min_gutter_pt=min_gutter_pt,
            )
            or global_splits
        )

        def _col_of(box: BBox, splits: list[float]) -> int:
            xc = (box.x0 + box.x1) * 0.5
            col = 0
            for s in splits:
                if xc >= s:
                    col += 1
            return col

        by_col: dict[int, list[tuple[int, BBox]]] = {}
        for idx, box in band_items:
            c = _col_of(box, local_splits)
            by_col.setdefault(c, []).append((idx, box))

        for c in sorted(by_col):
            col_items = sorted(by_col[c], key=lambda it: (round(it[1].y0, 1), round(it[1].x0, 1)))
            for idx, _ in col_items:
                result.append((idx, c))

    return result


# ---------------------------------------------------------------------------
# Running Header / Footer Isolation & Reference Section State Machine (#14)
# ---------------------------------------------------------------------------


def _header_footer_fingerprint(text: str) -> str:
    """Normalize margin text (stripping digits/page numbers) to spot running headers/footers."""
    norm = re.sub(r"\d+", "#", text.strip().lower())
    norm = re.sub(r"\s+", " ", norm)
    return norm


def detect_running_header_footer_fingerprints(
    page_margin_texts: list[list[str]],
) -> set[str]:
    """Identify normalized top/bottom margin texts repeating across >= 2 pages (#14)."""
    if len(page_margin_texts) < 2:
        return set()
    page_freq: Counter[str] = Counter()
    for texts in page_margin_texts:
        seen_on_page: set[str] = set()
        for t in texts:
            fp = _header_footer_fingerprint(t)
            if len(fp) >= 3 and fp not in seen_on_page:
                seen_on_page.add(fp)
                page_freq[fp] += 1
    return {fp for fp, cnt in page_freq.items() if cnt >= 2}


def is_header_or_footer_block(
    text: str,
    bbox: BBox,
    *,
    page_height: float,
    yolo_abandon_boxes: list[BBox],
    repeating_fingerprints: set[str],
    body_font_size: float,
    block_font_size: float,
    page_width: float = 0.0,
) -> bool:
    """Classify Page Header / Footer blocks strictly before body & reference flow (#14).

    Never allows a YOLO `abandon` label inside the body/footnote region (e.g. page-1
    `∗Corresponding Author` at y=76%) to be misclassified as a running header/footer.
    """
    cleaned = text.strip()
    if not cleaned:
        return False

    near_top = bbox.y1 <= page_height * 0.105
    near_bottom = bbox.y0 >= page_height * 0.895
    in_margin = near_top or near_bottom
    in_side_margin = page_width > 0.0 and (
        bbox.x1 <= page_width * 0.07 or bbox.x0 >= page_width * 0.93
    )

    # 1. Standalone page number in top/bottom margin
    if in_margin and _STANDALONE_PAGE_NUM_RE.match(cleaned):
        return True

    # 2. Repeating running header/footer across >= 2 pages
    if in_margin and _header_footer_fingerprint(cleaned) in repeating_fingerprints:
        return True

    # 3. DocLayout-YOLO `abandon` region strictly verified in top/bottom/side margins
    # (or standalone page number) so body-interior footnotes are never swallowed!
    cx = (bbox.x0 + bbox.x1) * 0.5
    cy = (bbox.y0 + bbox.y1) * 0.5
    for ab in yolo_abandon_boxes:
        if (
            ab.x0 - 2.0 <= cx <= ab.x1 + 2.0
            and ab.y0 - 2.0 <= cy <= ab.y1 + 2.0
            and (
                in_margin
                or in_side_margin
                or (_STANDALONE_PAGE_NUM_RE.match(cleaned) is not None)
                or (
                    bbox.y0 >= page_height * 0.86
                    and block_font_size <= body_font_size * 0.90
                    and re.search(r"\bcopyright\b|©|\bpage\s+\d+\b|\d+\s+of\s+\d+", cleaned, re.I)
                    is not None
                )
            )
        ):
            return True

    return False


@dataclass
class ReferenceStateMachine:
    """Document-level state machine tracking Reference/Bibliography sections (#14).

    Strictly ignores `HEADER_FOOTER` blocks so running headers like `"Sun et al."`
    between multi-page references NEVER falsely reset `in_references`.
    """

    in_references: bool = False
    consecutive_ref_entries: int = 0
    _seen_ref_heading: bool = field(default=False, repr=False)

    def feed_block(
        self,
        text: str,
        *,
        is_header_footer: bool,
        is_heading_candidate: bool,
        is_caption: bool = False,
        is_table: bool = False,
    ) -> bool:
        """Process next block in reading order; return True if block belongs to References."""
        # Critical v1 lesson #14: running headers/footers NEVER alter reference state!
        if is_header_footer:
            return False

        cleaned = text.strip()
        if not cleaned:
            return self.in_references

        if _REFERENCE_HEADING_RE.match(cleaned):
            self.in_references = True
            self._seen_ref_heading = True
            self.consecutive_ref_entries = 0
            # The heading itself ("7 REFERENCES" / "References") can be kept as a heading
            return False

        if self.in_references:
            # Exit on explicit post-reference major heading (Appendix / Supplementary) or
            # run-in end-matter section (`Acknowledgments: ...`, `Funding: ...`, etc.)
            if (is_heading_candidate and _POST_REFERENCE_HEADING_RE.match(cleaned)) or (
                _POST_REF_RUNIN_RE.match(cleaned) is not None
            ):
                self.in_references = False
                self.consecutive_ref_entries = 0
                return False
            # Figures/tables/captions inside or after references shouldn't break state
            return not (is_caption or is_table)

        # Heuristic entry without explicit heading: 3+ consecutive numbered/bracketed citations
        if (
            (_BRACKET_REF_START_RE.match(cleaned) or _NUMBERED_REF_START_RE.match(cleaned))
            and re.search(r"\b(?:19|20)\d{2}\b", cleaned)
            and len(cleaned) >= 35
        ):
            self.consecutive_ref_entries += 1
            if self.consecutive_ref_entries >= 3:
                self.in_references = True
                return True
            return False
        self.consecutive_ref_entries = 0
        return False
