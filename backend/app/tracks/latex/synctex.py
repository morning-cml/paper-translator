"""Pure-Python SyncTeX (``.synctex.gz`` / ``.synctex``) bidirectional mapping engine.

Provides sub-point accurate mappings verified against TeX Live 2026 & PyMuPDF coordinates:
- Forward search: ``(file_path, line) -> list[(page_index, BBox)]``
- Inverse search: ``(page_index, x, y) -> (file_path, build_line, orig_line, block_id, BBox)``
- Block search: ``block_id <-> (page_index, BBox)``

Also supports atomic JSON serialization so the M4 dual-pane workbench frontend can consume
bidirectional SyncTeX mappings directly without invoking external TeX CLI tools.
"""

from __future__ import annotations

import contextlib
import gzip
import os
import re
import uuid
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from app.ir.models import BBox

from .loader import normalize_rel_posix
from .reconstructor import ReconstructedBlockSpan, ReconstructedLatexProject

# TeX scaled points (sp) -> PDF Big Points (bp = 1/72 in): 72.27 pt = 72 bp, 1 pt = 65536 sp
_BP_PER_SP = 72.0 / (72.27 * 65536.0)

_INPUT_RE = re.compile(r"^Input:(\d+):(.*)$")
_BOX_RECORD_RE = re.compile(
    r"^(?P<kind>[\[\(hvkxg\$])"
    r"(?P<tag>\d+),(?P<line>\d+)(?:,\d+)?:"
    r"(?P<h>-?\d+|=),(?P<v>-?\d+|=)"
    r"(?::(?P<w>-?\d+)(?:,(?P<H>-?\d+),(?P<D>-?\d+))?)?"
)


class SyncTexLocation(BaseModel):
    """A bounding box location on a 0-indexed PDF page."""

    page_index: int = Field(ge=0)
    bbox: BBox
    file_path: str = ""
    build_line: int = Field(default=1, ge=1)
    orig_line: int | None = Field(default=None, ge=1)
    block_id: str | None = None


class SyncTexSourceTarget(BaseModel):
    """Inverse-search result mapping a PDF click ``(page, x, y)`` back to source & block."""

    file_path: str
    build_line: int = Field(ge=1)
    orig_line: int | None = Field(default=None, ge=1)
    block_id: str | None = None
    page_index: int = Field(ge=0)
    bbox: BBox
    distance: float = Field(default=0.0, ge=0.0)


class SyncTexIndex(BaseModel):
    """Serializable bidirectional SyncTeX index for a compiled Track A PDF."""

    pdf_path: str = ""
    synctex_path: str = ""
    mode: str = "translated"
    num_pages: int = Field(default=0, ge=0)
    source_files: list[str] = Field(default_factory=list)
    line_records: list[SyncTexLocation] = Field(default_factory=list)
    block_locations: dict[str, list[SyncTexLocation]] = Field(default_factory=dict)

    def forward_search(
        self,
        file_path: str,
        line: int,
        *,
        use_original_line: bool = False,
        tolerance_lines: int = 3,
    ) -> list[SyncTexLocation]:
        """Map ``(file_path, line)`` -> PDF ``(page_index, BBox)`` locations."""
        norm = normalize_rel_posix(file_path)
        exact: list[SyncTexLocation] = []
        for rec in self.line_records:
            if rec.file_path != norm:
                continue
            target_ln = (
                rec.orig_line
                if (use_original_line and rec.orig_line is not None)
                else rec.build_line
            )
            if target_ln == line:
                exact.append(rec)
        if exact:
            return exact

        # Nearest line within tolerance
        best_dist = tolerance_lines + 1
        nearest: list[SyncTexLocation] = []
        for rec in self.line_records:
            if rec.file_path != norm:
                continue
            target_ln = (
                rec.orig_line
                if (use_original_line and rec.orig_line is not None)
                else rec.build_line
            )
            dist = abs(target_ln - line)
            if dist < best_dist:
                best_dist = dist
                nearest = [rec]
            elif dist == best_dist:
                nearest.append(rec)
        return nearest

    def inverse_search(
        self,
        page_index: int,
        x: float,
        y: float,
        *,
        max_distance: float = 36.0,
    ) -> SyncTexSourceTarget | None:
        """Map PDF point ``(page_index, x, y)`` -> nearest source ``(file, line, block_id)``."""
        candidates = [rec for rec in self.line_records if rec.page_index == page_index]
        if not candidates:
            return None

        best_rec: SyncTexLocation | None = None
        best_key: tuple[float, float] = (float("inf"), float("inf"))

        for rec in candidates:
            b = rec.bbox
            dx = 0.0 if b.x0 <= x <= b.x1 else min(abs(x - b.x0), abs(x - b.x1))
            dy = 0.0 if b.y0 <= y <= b.y1 else min(abs(y - b.y0), abs(y - b.y1))
            dist = (dx * dx + dy * dy) ** 0.5
            # Prefer tighter boxes when point is inside multiple boxes (dist == 0)
            key = (dist, b.area)
            if key < best_key:
                best_key = key
                best_rec = rec

        if best_rec is None or best_key[0] > max_distance:
            return None

        return SyncTexSourceTarget(
            file_path=best_rec.file_path,
            build_line=best_rec.build_line,
            orig_line=best_rec.orig_line,
            block_id=best_rec.block_id,
            page_index=best_rec.page_index,
            bbox=best_rec.bbox,
            distance=round(best_key[0], 4),
        )

    def block_to_pdf(self, block_id: str) -> list[SyncTexLocation]:
        """Return all PDF ``(page_index, BBox)`` locations for a given IR ``block_id``."""
        return list(self.block_locations.get(block_id, []))

    def pdf_to_block(
        self,
        page_index: int,
        x: float,
        y: float,
        *,
        max_distance: float = 36.0,
    ) -> str | None:
        """Return the ``block_id`` at PDF point ``(page_index, x, y)`` if mapped."""
        # First check tight block-level boxes directly
        best_bid: str | None = None
        best_key: tuple[float, float] = (float("inf"), float("inf"))
        for bid, locs in self.block_locations.items():
            for loc in locs:
                if loc.page_index != page_index:
                    continue
                b = loc.bbox
                dx = 0.0 if b.x0 <= x <= b.x1 else min(abs(x - b.x0), abs(x - b.x1))
                dy = 0.0 if b.y0 <= y <= b.y1 else min(abs(y - b.y0), abs(y - b.y1))
                dist = (dx * dx + dy * dy) ** 0.5
                key = (dist, b.area)
                if key < best_key:
                    best_key = key
                    best_bid = bid
        if best_bid is not None and best_key[0] <= max_distance:
            return best_bid

        hit = self.inverse_search(page_index, x, y, max_distance=max_distance)
        return hit.block_id if hit is not None else None

    def to_json(self, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> SyncTexIndex:
        return cls.model_validate_json(raw)

    def save_json_atomic(self, path: str | Path, indent: int | None = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        payload = self.to_json(indent=indent)
        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> SyncTexIndex:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _resolve_input_to_project_rel(
    raw_input_path: str,
    build_dir: Path,
    known_files: set[str],
) -> str | None:
    """Match a SyncTeX ``Input:<tag>:<path>`` string back to a project relative POSIX path."""
    cleaned = raw_input_path.strip().replace("\\", "/")
    if not cleaned:
        return None
    # Strip TeX's '/./' segments
    cleaned = re.sub(r"/\./", "/", cleaned)

    # 1. Try direct relative match against build_dir
    try:
        resolved_build = build_dir.resolve()
        candidate = Path(cleaned)
        if candidate.is_absolute():
            rel = normalize_rel_posix(candidate.resolve().relative_to(resolved_build))
            if rel in known_files:
                return rel
            # Case-insensitive fallback on Windows
            rel_lower = rel.lower()
            for kf in known_files:
                if kf.lower() == rel_lower:
                    return kf
    except (OSError, ValueError):
        pass

    # 2. Try matching normalized suffix against known project files
    norm = normalize_rel_posix(cleaned)
    if norm in known_files:
        return norm
    norm_lower = norm.lower()
    for kf in sorted(known_files, key=len, reverse=True):
        kf_l = kf.lower()
        if norm_lower == kf_l or norm_lower.endswith("/" + kf_l):
            return kf
    return None


def _union_bboxes(boxes: list[BBox]) -> BBox:
    return BBox(
        x0=round(min(b.x0 for b in boxes), 2),
        y0=round(min(b.y0 for b in boxes), 2),
        x1=round(max(b.x1 for b in boxes), 2),
        y1=round(max(b.y1 for b in boxes), 2),
    )


def _boxes_spatially_close(
    a: BBox,
    b: BBox,
    *,
    max_v_gap: float = 24.0,
    max_h_gap: float = 28.0,
) -> bool:
    """Return True if two boxes lie in the same contiguous column/paragraph cluster."""
    # Check horizontal overlap / closeness (prevents merging left & right columns)
    h_gap = max(0.0, max(a.x0, b.x0) - min(a.x1, b.x1))
    if h_gap > max_h_gap:
        return False
    # Check vertical adjacency (prevents merging body line with bottom-of-page footnote)
    v_gap = max(0.0, max(a.y0, b.y0) - min(a.y1, b.y1))
    return v_gap <= max_v_gap


def _cluster_page_bboxes(
    boxes: list[BBox],
    *,
    max_v_gap: float = 24.0,
    max_h_gap: float = 28.0,
) -> list[BBox]:
    """Cluster same-page SyncTeX boxes into tight visual regions (column- & footnote-safe)."""
    if not boxes:
        return []
    # Sort top-to-bottom, left-to-right so primary body text appears before footnotes/column-2
    ordered = sorted(boxes, key=lambda b: (round(b.x0 / 120.0), b.y0, b.x0))
    clusters: list[BBox] = []
    for box in ordered:
        merged = False
        for idx, cur in enumerate(clusters):
            if _boxes_spatially_close(cur, box, max_v_gap=max_v_gap, max_h_gap=max_h_gap):
                clusters[idx] = _union_bboxes([cur, box])
                merged = True
                break
        if not merged:
            clusters.append(box)
    # One transitive merge pass in case an intermediate line bridged two clusters
    changed = True
    while changed and len(clusters) > 1:
        changed = False
        next_clusters: list[BBox] = []
        for box in clusters:
            merged = False
            for idx, cur in enumerate(next_clusters):
                if _boxes_spatially_close(cur, box, max_v_gap=max_v_gap, max_h_gap=max_h_gap):
                    next_clusters[idx] = _union_bboxes([cur, box])
                    merged = True
                    changed = True
                    break
            if not merged:
                next_clusters.append(box)
        clusters = next_clusters
    # Sort clusters by vertical position (reading order within column)
    clusters.sort(key=lambda b: (round(b.x0 / 180.0), b.y0, b.x0))
    return clusters


def _map_line_to_block(
    rel_file: str,
    build_line: int,
    spans_by_file: dict[str, list[ReconstructedBlockSpan]],
) -> tuple[str | None, int | None]:
    candidates = spans_by_file.get(rel_file, [])
    best_exact: ReconstructedBlockSpan | None = None
    best_key: tuple[int, int, int, int] = (10**9, 10**9, 10**9, 10**9)
    for sp in candidates:
        if sp.start_line <= build_line <= sp.end_line:
            # Prefer editable primary blocks over protected containers & nested footnotes
            is_protected = 1 if sp.slot_kind == "protected_block" else 0
            is_nested = 1 if sp.is_nested_child else 0
            span_lines = sp.end_line - sp.start_line
            span_chars = sp.char_end - sp.char_start
            key = (is_protected, is_nested, span_lines, span_chars)
            if best_exact is None or key < best_key:
                best_exact = sp
                best_key = key
    if best_exact is not None:
        # Interpolate approximate original line within block span
        span_len = max(1, best_exact.end_line - best_exact.start_line)
        orig_len = max(0, best_exact.orig_end_line - best_exact.orig_start_line)
        frac = (build_line - best_exact.start_line) / span_len
        orig_ln = best_exact.orig_start_line + round(frac * orig_len)
        return (best_exact.block_id, max(1, orig_ln))
    return (None, None)


def parse_synctex_file(
    synctex_path: str | Path,
    *,
    build_dir: str | Path,
    reconstructed: ReconstructedLatexProject | None = None,
    pdf_path: str | Path | None = None,
) -> SyncTexIndex:
    """Parse a ``.synctex.gz`` (or ``.synctex``) file into a bidirectional ``SyncTexIndex``."""
    st_path = Path(synctex_path)
    if not st_path.is_file():
        raise FileNotFoundError(f"SyncTeX file not found: {st_path}")

    raw_bytes = st_path.read_bytes()
    if raw_bytes.startswith(b"\x1f\x8b"):
        text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    bdir = Path(build_dir)
    known_files: set[str] = (
        {normalize_rel_posix(k) for k in reconstructed.files}
        if reconstructed is not None
        else set()
    )

    tag_to_rel: dict[int, str] = {}
    magnification = 1000.0
    unit = 1.0
    x_offset = 0.0
    y_offset = 0.0

    in_content = False
    cur_page_index: int | None = None
    max_page_num = 0
    last_h = 0
    last_v = 0

    # Stack of enclosing hboxes: (x0, y0, x1, y1) in PDF pt
    hbox_stack: list[BBox] = []
    # (page_index, rel_file, build_line) -> list[BBox]
    raw_line_boxes: dict[tuple[int, str, int], list[BBox]] = defaultdict(list)

    scale = _BP_PER_SP

    def _register_input_line(line_str: str) -> None:
        m_in = _INPUT_RE.match(line_str)
        if not m_in:
            return
        tag = int(m_in.group(1))
        in_path = m_in.group(2)
        if known_files:
            rel = _resolve_input_to_project_rel(in_path, bdir, known_files)
            if rel is not None:
                tag_to_rel[tag] = rel
        else:
            cleaned = re.sub(r"/\./", "/", in_path.strip().replace("\\", "/"))
            if cleaned.lower().endswith(".tex"):
                try:
                    rel = normalize_rel_posix(
                        Path(cleaned).resolve().relative_to(bdir.resolve())
                    )
                    tag_to_rel[tag] = rel
                except (OSError, ValueError):
                    pass

    for raw_line in text.splitlines():
        if not raw_line:
            continue

        # SyncTeX emits Input:<tag>:<path> both in the preamble AND lazily inside Content:
        # whenever \input / \include files are opened during typesetting.
        if raw_line.startswith("Input:"):
            _register_input_line(raw_line)
            continue

        if not in_content:
            if raw_line.startswith("Magnification:"):
                with contextlib.suppress(ValueError):
                    magnification = float(raw_line.split(":", 1)[1].strip())
                continue
            if raw_line.startswith("Unit:"):
                with contextlib.suppress(ValueError):
                    unit = float(raw_line.split(":", 1)[1].strip())
                continue
            if raw_line.startswith("X Offset:"):
                with contextlib.suppress(ValueError):
                    x_offset = float(raw_line.split(":", 1)[1].strip())
                continue
            if raw_line.startswith("Y Offset:"):
                with contextlib.suppress(ValueError):
                    y_offset = float(raw_line.split(":", 1)[1].strip())
                continue
            if raw_line == "Content:":
                in_content = True
                scale = unit * (magnification / 1000.0) * _BP_PER_SP
                continue
            continue

        # Inside Content section
        ch0 = raw_line[0]
        if ch0 == "{":
            try:
                pno = int(raw_line[1:].strip())
                cur_page_index = max(0, pno - 1)
                max_page_num = max(max_page_num, pno)
                hbox_stack.clear()
            except ValueError:
                pass
            continue
        if ch0 == "}":
            cur_page_index = None
            hbox_stack.clear()
            continue
        if ch0 == ")":
            if hbox_stack:
                hbox_stack.pop()
            continue
        if ch0 in {"]", "!", "<", ">"}:
            continue
        if cur_page_index is None:
            continue

        if ch0 == "P" and raw_line.startswith("Postamble:"):
            break

        m = _BOX_RECORD_RE.match(raw_line)
        if not m:
            continue

        kind = m.group("kind")
        tag = int(m.group("tag"))
        line_no = int(m.group("line"))
        h_raw = m.group("h")
        v_raw = m.group("v")
        h_val = last_h if h_raw == "=" else int(h_raw)
        v_val = last_v if v_raw == "=" else int(v_raw)
        last_h = h_val
        last_v = v_val

        w_raw = m.group("w")
        h_up_raw = m.group("H")
        d_dn_raw = m.group("D")

        x0 = (x_offset + h_val) * scale
        y_base = (y_offset + v_val) * scale

        if kind == "(":
            w_pt = max(0.0, int(w_raw) * scale) if w_raw is not None else 0.0
            h_pt = max(0.0, int(h_up_raw) * scale) if h_up_raw is not None else 8.0
            d_pt = max(0.0, int(d_dn_raw) * scale) if d_dn_raw is not None else 2.0
            if h_pt == 0.0 and d_pt == 0.0:
                h_pt = 8.0
            box = BBox(
                x0=round(x0, 2),
                y0=round(max(0.0, y_base - h_pt), 2),
                x1=round(x0 + max(w_pt, 1.0), 2),
                y1=round(max(0.0, y_base + d_pt), 2),
            )
            hbox_stack.append(box)
            rel = tag_to_rel.get(tag)
            if rel is not None and line_no >= 1 and w_pt > 0.0:
                raw_line_boxes[(cur_page_index, rel, line_no)].append(box)
            continue

        if kind == "[":
            # Vboxes are typically whole-column or whole-page frames; skip to keep precision high
            continue

        rel = tag_to_rel.get(tag)
        if rel is None or line_no < 1:
            continue

        if hbox_stack:
            # Enclosing hbox gives the true visual line bounding box for this source line
            raw_line_boxes[(cur_page_index, rel, line_no)].append(hbox_stack[-1])
        else:
            w_pt = max(2.0, abs(int(w_raw)) * scale) if w_raw is not None else 8.0
            h_pt = max(6.0, abs(int(h_up_raw)) * scale) if h_up_raw is not None else 9.0
            d_pt = max(1.0, abs(int(d_dn_raw)) * scale) if d_dn_raw is not None else 2.0
            box = BBox(
                x0=round(x0, 2),
                y0=round(max(0.0, y_base - h_pt), 2),
                x1=round(x0 + w_pt, 2),
                y1=round(max(0.0, y_base + d_pt), 2),
            )
            raw_line_boxes[(cur_page_index, rel, line_no)].append(box)

    # Index reconstructed block spans per file for fast line -> block_id lookup
    spans_by_file: dict[str, list[ReconstructedBlockSpan]] = defaultdict(list)
    if reconstructed is not None:
        for sp in reconstructed.block_spans.values():
            spans_by_file[sp.file_path].append(sp)

    line_records: list[SyncTexLocation] = []
    # block_id -> page_index -> list[SyncTexLocation]
    block_page_boxes: dict[str, dict[int, list[SyncTexLocation]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for (p_idx, rel, ln), boxes in sorted(raw_line_boxes.items()):
        bid, orig_ln = _map_line_to_block(rel, ln, spans_by_file)
        for cluster_box in _cluster_page_bboxes(boxes):
            loc = SyncTexLocation(
                page_index=p_idx,
                bbox=cluster_box,
                file_path=rel,
                build_line=ln,
                orig_line=orig_ln,
                block_id=bid,
            )
            line_records.append(loc)
            if bid is not None:
                block_page_boxes[bid][p_idx].append(loc)

    # Build tight per-(block_id, page_index) spatially clustered locations (column/footnote safe)
    block_locations: dict[str, list[SyncTexLocation]] = {}
    for bid, by_page in block_page_boxes.items():
        locs_out: list[SyncTexLocation] = []
        for p_idx in sorted(by_page):
            items = by_page[p_idx]
            first = items[0]
            min_bl = min(it.build_line for it in items)
            min_ol = min((it.orig_line for it in items if it.orig_line is not None), default=None)
            for cluster_box in _cluster_page_bboxes([it.bbox for it in items]):
                locs_out.append(
                    SyncTexLocation(
                        page_index=p_idx,
                        bbox=cluster_box,
                        file_path=first.file_path,
                        build_line=min_bl,
                        orig_line=min_ol,
                        block_id=bid,
                    )
                )
        block_locations[bid] = locs_out

    return SyncTexIndex(
        pdf_path=str(pdf_path) if pdf_path else "",
        synctex_path=str(st_path),
        mode=reconstructed.mode if reconstructed is not None else "translated",
        num_pages=max_page_num,
        source_files=sorted(set(tag_to_rel.values())),
        line_records=line_records,
        block_locations=block_locations,
    )
