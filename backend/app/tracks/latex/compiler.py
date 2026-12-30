"""Sandboxed TeX Live 2026 compiler, `.log` error parser, per-block self-healing & atomic output.

Key guarantees:
- Compiles strictly inside an isolated temporary directory; never modifies original project
  files or system TeX configuration.
- Defaults to ``-no-shell-escape`` and enforces ``TEXLIVE_WINDOWS_TRY_EXTERNAL_PERL=0``,
  ``CREATE_NO_WINDOW``, detached stdin pipes, and CP936 console banner filtering on Windows.
- Automatic ``xelatex`` <-> ``lualatex`` engine fallback.
- Maps ``.log`` / ``-file-line-error`` diagnostics back to offending ``BlockNode`` IDs ->
  runs deterministic/callback LaTeX syntax repair retry -> falls back stubborn single blocks
  to original source LaTeX and recompiles so one bad translated block never crashes a paper.
- Atomically persists output PDF & ``.synctex.gz`` (`.part` + ``os.replace``) with locked-file
  rename fallback (``X (1).pdf`` per v1 lesson #33).
"""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from app.ir.models import BlockNode

from .loader import LatexProject, normalize_rel_posix
from .parser import LatexBlockBinding, ParsedLatexDocument
from .preamble import analyze_preamble, discover_texlive_bin_dirs
from .reconstructor import (
    ReconstructedLatexProject,
    escape_latex_text,
    has_balanced_braces,
    join_latex_parts,
    reconstruct_latex_project,
    sanitize_latex_fragment,
)
from .synctex import SyncTexIndex, parse_synctex_file

_CP936_BANNER_RE = re.compile(
    r"^(?:Initial Win CP for \(console input, console output, system\):.*|"
    r"I changed them all to CP\d+.*)\r?$",
    re.MULTILINE,
)

# Matches -file-line-error format: ./main.tex:42: Undefined control sequence.
_FILE_LINE_ERR_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^\r\n:]+?\.tex):(?P<line>\d+):\s*(?P<msg>.+)$",
    re.MULTILINE,
)
_CLASSIC_ERR_RE = re.compile(r"^!\s*(?P<msg>.+)$")
_CLASSIC_LINE_RE = re.compile(r"^l\.(?P<line>\d+)\b(.*)$")
_RUNAWAY_RE = re.compile(r"Runaway argument\?")
_WARNING_RE = re.compile(
    r"^(?:LaTeX|Package\s+\S+|Class\s+\S+|Overfull|Underfull)\s+Warning:.*$",
    re.MULTILINE,
)
_MISSING_CLASS_RE = re.compile(r"LaTeX Error:\s*File `[^']+\.cls' not found\.")

_STALE_AUX_SUFFIXES: frozenset[str] = frozenset(
    {
        ".aux",
        ".log",
        ".out",
        ".toc",
        ".lof",
        ".lot",
        ".fls",
        ".fdb_latexmk",
        ".xdv",
        ".dvi",
        ".nav",
        ".snm",
        ".vrb",
        ".blg",
    }
)

BlockRepairCallback = Callable[
    [BlockNode, str, str],
    str | None | Awaitable[str | None],
]


class LatexDiagnostic(BaseModel):
    """Structured error or warning parsed from a TeX compiler log."""

    file_path: str = ""
    line: int | None = Field(default=None, ge=1)
    message: str
    block_id: str | None = None
    severity: str = "error"


class LatexToolchain(BaseModel):
    """Discovered local TeX Live binaries."""

    bin_dir: str | None = None
    latexmk: str | None = None
    pdflatex: str | None = None
    xelatex: str | None = None
    lualatex: str | None = None
    synctex: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.latexmk and (self.xelatex or self.lualatex))

    @property
    def has_any_engine(self) -> bool:
        return bool(self.latexmk and (self.pdflatex or self.xelatex or self.lualatex))


class LatexCompileResult(BaseModel):
    """Complete outcome of a sandboxed Track A compilation & self-healing run."""

    success: bool
    mode: str
    engine_used: str
    engines_tried: list[str] = Field(default_factory=list)
    compile_attempts: int = 0
    forced_pass: bool = False
    pdf_path: str | None = None
    synctex_path: str | None = None
    synctex_index: SyncTexIndex | None = None
    page_count: int = 0
    repaired_block_ids: list[str] = Field(default_factory=list)
    fallback_block_ids: list[str] = Field(default_factory=list)
    errors: list[LatexDiagnostic] = Field(default_factory=list)
    warnings_count: int = 0
    log_excerpt: str = ""

    @property
    def error_summary(self) -> str:
        """Concise human-readable error summary derived from diagnostics or log excerpt."""
        if self.errors:
            return "; ".join(
                f"{d.file_path}:{d.line}: {d.message}" if d.line else d.message
                for d in self.errors[:3]
            )
        if not self.success and self.log_excerpt:
            lines = [ln.strip() for ln in self.log_excerpt.splitlines() if ln.strip()]
            return lines[-1][:300] if lines else ""
        return ""


def discover_texlive_toolchain(texlive_bin: str | Path | None = None) -> LatexToolchain:
    """Locate local TeX Live binaries without modifying system PATH or TeX config."""
    candidates = discover_texlive_bin_dirs(texlive_bin)

    def _find(tool: str) -> str | None:
        exe_names = (f"{tool}.exe", tool) if os.name == "nt" else (tool,)
        for base in candidates:
            for nm in exe_names:
                p = base / nm
                if p.is_file():
                    return str(p)
        return shutil.which(tool)

    lmk = _find("latexmk")
    pdf = _find("pdflatex")
    xe = _find("xelatex")
    lua = _find("lualatex")
    st = _find("synctex")

    bin_dir: str | None = None
    for found in (lmk, xe, lua, pdf):
        if found:
            bin_dir = str(Path(found).parent)
            break

    return LatexToolchain(
        bin_dir=bin_dir,
        latexmk=lmk,
        pdflatex=pdf,
        xelatex=xe,
        lualatex=lua,
        synctex=st,
    )


def filter_windows_console_banners(text: str) -> str:
    """Strip TeX Live Windows CP936 console codepage noise from captured output."""
    cleaned = _CP936_BANNER_RE.sub("", text)
    return cleaned.strip()


def _normalize_log_file_path(
    raw_file: str,
    build_dir: Path,
    known_files: set[str],
    default_main: str,
) -> str:
    cleaned = raw_file.strip().strip('"').strip("'").replace("\\", "/")
    cleaned = re.sub(r"/\./", "/", cleaned)
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]

    if cleaned in known_files:
        return cleaned

    try:
        p = Path(cleaned)
        if p.is_absolute():
            rel = normalize_rel_posix(p.resolve().relative_to(build_dir.resolve()))
            if rel in known_files:
                return rel
            rel_l = rel.lower()
            for kf in known_files:
                if kf.lower() == rel_l:
                    return kf
    except (OSError, ValueError):
        pass

    norm = normalize_rel_posix(cleaned)
    norm_l = norm.lower()
    for kf in sorted(known_files, key=len, reverse=True):
        kf_l = kf.lower()
        if norm_l == kf_l or norm_l.endswith("/" + kf_l):
            return kf
    return norm or default_main


_LOG_STANDALONE_PREFIXES: tuple[str, ...] = (
    "! ",
    "l.",
    "(",
    "LaTeX ",
    "Package ",
    "Class ",
    "Overfull ",
    "Underfull ",
    "Type ",
    "See ",
    "...",
    "*",
    "[",
    "   ",
    "Here is how much",
    "Output written",
    "Transcript written",
)


def _unwrap_tex_log_lines(log_text: str) -> str:
    """Rejoin TeX's 79-column hard-wrapped `.log` lines so long paths match cleanly."""
    raw_lines = log_text.splitlines()
    if not raw_lines:
        return log_text
    merged: list[str] = []
    i = 0
    n = len(raw_lines)
    while i < n:
        cur = raw_lines[i]
        # TeX wraps lines at max_print_line (default 79 chars, occasionally 78 or 80)
        while (
            len(cur) in (78, 79, 80)
            and i + 1 < n
            and raw_lines[i + 1]
            and not raw_lines[i + 1].startswith(_LOG_STANDALONE_PREFIXES)
        ):
            i += 1
            cur += raw_lines[i]
        merged.append(cur)
        i += 1
    return "\n".join(merged)


def _select_offending_block(
    reconstructed: ReconstructedLatexProject | None,
    rel_file: str,
    line_no: int,
    context_line: str | None = None,
) -> str | None:
    """Pick the most specific offending block at ``(rel_file, line_no)`` using log context."""
    if reconstructed is None:
        return None
    hits = reconstructed.find_blocks_at_line(rel_file, line_no)
    if not hits:
        return None
    if len(hits) == 1 or not context_line:
        return hits[0].block_id

    ctx = context_line.strip()
    if not ctx:
        return hits[0].block_id

    # TeX breaks the `l.<num> <prefix>` line directly at the offending control sequence/token
    tokens: list[str] = []
    cmd_matches = re.findall(r"\\[A-Za-z@]+", ctx)
    if cmd_matches:
        tokens.append(cmd_matches[-1])
    m_tail = re.search(r"[^\s]{3,}$", ctx)
    if m_tail and m_tail.group(0) not in tokens:
        tokens.append(m_tail.group(0))
    if len(ctx) >= 6:
        tail_slice = ctx[-min(16, len(ctx)) :]
        if tail_slice not in tokens:
            tokens.append(tail_slice)

    file_text = reconstructed.files.get(rel_file, "")
    if tokens and file_text:
        # Check nested child blocks (e.g. FOOTNOTE) first: only blame child if token is inside it
        nested = [sp for sp in hits if sp.is_nested_child]
        outer = [sp for sp in hits if not sp.is_nested_child and sp.slot_kind != "protected_block"]
        for tok in tokens:
            for child in nested:
                child_slice = file_text[child.char_start : child.char_end]
                if tok in child_slice:
                    # Confirm token isn't actually occurring in an enclosing block outside child
                    in_outer_outside = False
                    for par in outer:
                        if par.char_start <= child.char_start and child.char_end <= par.char_end:
                            before = file_text[par.char_start : child.char_start]
                            after = file_text[child.char_end : par.char_end]
                            if tok in before or tok in after:
                                in_outer_outside = True
                                break
                    if not in_outer_outside:
                        return child.block_id
            for par in outer:
                if tok in file_text[par.char_start : par.char_end]:
                    return par.block_id

    return hits[0].block_id


def parse_latex_log_errors(
    log_text: str,
    *,
    build_dir: Path,
    known_files: set[str],
    main_tex: str,
    reconstructed: ReconstructedLatexProject | None = None,
) -> tuple[list[LatexDiagnostic], int]:
    """Parse TeX ``.log`` / stdout into structured error diagnostics mapped to ``block_id``s."""
    unwrapped = _unwrap_tex_log_lines(log_text)
    lines = unwrapped.splitlines()
    diagnostics: list[LatexDiagnostic] = []
    seen_keys: set[tuple[str, int | None, str]] = set()

    # 1. Primary: -file-line-error lines (most accurate file + line attribution)
    for idx, raw_ln in enumerate(lines):
        m = _FILE_LINE_ERR_RE.match(raw_ln)
        if not m:
            continue
        rel = _normalize_log_file_path(m.group("file"), build_dir, known_files, main_tex)
        line_no = int(m.group("line"))
        msg = m.group("msg").strip()
        key = (rel, line_no, msg)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        # Look ahead 1-4 lines for TeX's `l.<line> <context>` line to pinpoint nested footnotes
        ctx_line: str | None = None
        for look in range(idx + 1, min(idx + 5, len(lines))):
            m_ctx = _CLASSIC_LINE_RE.match(lines[look])
            if m_ctx:
                ctx_line = m_ctx.group(2)
                break
            if _FILE_LINE_ERR_RE.match(lines[look]) or _CLASSIC_ERR_RE.match(lines[look]):
                break

        block_id = _select_offending_block(reconstructed, rel, line_no, ctx_line)
        diagnostics.append(
            LatexDiagnostic(
                file_path=rel,
                line=line_no,
                message=msg,
                block_id=block_id,
                severity="error",
            )
        )

    # 2. Secondary: classic `! Error` + `l.LINE` with parenthesis file-stack tracking
    file_stack: list[str] = [main_tex]
    pending_err: str | None = None
    for raw_ln in lines:
        # Track TeX log file opens/closes across the full line
        for m_tok in re.finditer(r"\(((?:[A-Za-z]:)?[^\s()]+?\.tex)|\)", raw_ln):
            if m_tok.group(1):
                rel_open = _normalize_log_file_path(
                    m_tok.group(1), build_dir, known_files, main_tex
                )
                if rel_open in known_files:
                    file_stack.append(rel_open)
            elif len(file_stack) > 1:
                file_stack.pop()

        m_bang = _CLASSIC_ERR_RE.match(raw_ln)
        if m_bang:
            pending_err = m_bang.group("msg").strip()
            continue
        if pending_err is not None:
            m_line = _CLASSIC_LINE_RE.match(raw_ln)
            if m_line:
                line_no = int(m_line.group("line"))
                ctx_line = m_line.group(2)
                cur_file = file_stack[-1]
                key = (cur_file, line_no, pending_err)
                # Avoid duplicating an error already captured by -file-line-error on same line
                if key not in seen_keys and not any(
                    d.line == line_no and d.message == pending_err for d in diagnostics
                ):
                    seen_keys.add(key)
                    block_id = _select_offending_block(reconstructed, cur_file, line_no, ctx_line)
                    diagnostics.append(
                        LatexDiagnostic(
                            file_path=cur_file,
                            line=line_no,
                            message=pending_err,
                            block_id=block_id,
                            severity="error",
                        )
                    )
                pending_err = None

    if pending_err is not None and not diagnostics:
        diagnostics.append(
            LatexDiagnostic(
                file_path=file_stack[-1],
                line=None,
                message=pending_err,
                block_id=None,
                severity="error",
            )
        )

    warnings_count = len(_WARNING_RE.findall(unwrapped))
    return diagnostics, warnings_count


def _copy_project_to_sandbox(project_root: Path, build_dir: Path) -> None:
    """Copy project tree into sandbox, dropping stale aux files while keeping .bbl/.bib."""
    for src_path in project_root.rglob("*"):
        rel = src_path.relative_to(project_root)
        dst_path = build_dir / rel
        if src_path.is_dir():
            dst_path.mkdir(parents=True, exist_ok=True)
            continue
        if src_path.suffix.lower() in _STALE_AUX_SUFFIXES or src_path.name.endswith(".synctex.gz"):
            continue
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)


def _remove_stale_main_outputs(build_dir: Path, main_tex: str) -> None:
    """Delete any pre-existing main output PDF/synctex so failed builds never return stale files."""
    stem = Path(main_tex).stem
    rel_parent = Path(main_tex).parent
    for base in (build_dir, build_dir / rel_parent):
        for suffix in (".pdf", ".synctex.gz", ".synctex"):
            cand = base / f"{stem}{suffix}"
            if cand.is_file():
                cand.unlink(missing_ok=True)


def _write_reconstructed_files(reconstructed: ReconstructedLatexProject, build_dir: Path) -> None:
    for rel, content in reconstructed.files.items():
        if rel.lower().endswith(".bbl"):
            continue
        target = build_dir / Path(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")


def _atomic_copy_output(src: Path, dst: Path) -> Path:
    """Atomically copy file via same-dir `.part` + `os.replace`, with locked-file fallback (#33)."""
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _try_write(target: Path) -> Path:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        try:
            with src.open("rb") as rf, tmp.open("wb") as wf:
                shutil.copyfileobj(rf, wf)
                wf.flush()
                os.fsync(wf.fileno())
            os.replace(tmp, target)
            return target
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    try:
        return _try_write(dst)
    except PermissionError:
        # Target PDF may be locked by a PDF viewer on Windows -> save as `X (1).pdf`
        for idx in range(1, 100):
            alt = dst.with_name(f"{dst.stem} ({idx}){dst.suffix}")
            try:
                return _try_write(alt)
            except PermissionError:
                continue
        raise


def _verify_pdf_readable(pdf_path: Path) -> int:
    """Return page count if ``pdf_path`` is a valid, non-empty PDF, else 0."""
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        return 0
    try:
        doc = pymupdf.open(str(pdf_path))
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception:
        return 0


def _locate_built_artifacts(
    build_dir: Path,
    main_tex: str,
) -> tuple[Path | None, Path | None, Path | None]:
    """Locate ``.pdf``, ``.synctex.gz``, and ``.log`` produced in ``build_dir``."""
    stem = Path(main_tex).stem
    rel_parent = Path(main_tex).parent

    pdf_candidates = [
        build_dir / f"{stem}.pdf",
        build_dir / rel_parent / f"{stem}.pdf",
    ]
    st_candidates = [
        build_dir / f"{stem}.synctex.gz",
        build_dir / rel_parent / f"{stem}.synctex.gz",
        build_dir / f"{stem}.synctex",
        build_dir / rel_parent / f"{stem}.synctex",
    ]
    log_candidates = [
        build_dir / f"{stem}.log",
        build_dir / rel_parent / f"{stem}.log",
    ]

    pdf = next((p for p in pdf_candidates if p.is_file()), None)
    st = next((p for p in st_candidates if p.is_file()), None)
    log = next((p for p in log_candidates if p.is_file()), None)
    return (pdf, st, log)


def _deterministic_latex_repair(
    block: BlockNode,
    binding: LatexBlockBinding,
    error_msg: str,
) -> str | None:
    """Attempt deterministic LaTeX syntax repair on an offending translated block.

    Strips fragile inline formatting wrappers and strictly escapes all plain text while
    STRICTLY PRESERVING protected math/citations/commands/footnotes (never silently deleting
    author macros or content). Inserts ``{}`` control-word boundaries via ``join_latex_parts``.
    """
    if not block.translated_spans:
        return None
    parts: list[str] = []
    in_table = binding.slot_kind == "table_cell"
    for sp in block.translated_spans:
        if sp.kind.value in {"inline_math", "cite_anchor", "latex_command", "footnote_ref"}:
            raw = sp.raw_source if sp.raw_source is not None else sp.text
            parts.append(raw)
        else:
            # Drop fragile custom style wrappers and emit cleanly escaped plain text
            parts.append(escape_latex_text(sp.text, in_table_cell=in_table))
    candidate = sanitize_latex_fragment(join_latex_parts(parts), slot_kind=binding.slot_kind)
    if candidate and has_balanced_braces(candidate):
        return candidate
    return None


def _run_latexmk_once(
    *,
    toolchain: LatexToolchain,
    build_dir: Path,
    main_tex: str,
    engine: str,
    timeout_seconds: float,
    allow_shell_escape: bool,
    force: bool = False,
) -> tuple[int, str, str]:
    """Invoke ``latexmk`` once inside ``build_dir`` with Windows-safe isolation."""
    if not toolchain.latexmk:
        raise RuntimeError("latexmk executable not found in local TeX Live installation.")

    if engine == "pdflatex":
        engine_flag = "-pdf"
    elif engine == "lualatex":
        engine_flag = "-lualatex"
    else:
        engine_flag = "-xelatex"
    cmd: list[str] = [
        toolchain.latexmk,
        engine_flag,
        "-file-line-error",
        "-synctex=1",
        "-interaction=nonstopmode",
    ]
    if not allow_shell_escape:
        cmd.append("-no-shell-escape")
    if force:
        cmd.append("-f")
    cmd.append(main_tex)

    env = os.environ.copy()
    if toolchain.bin_dir:
        env["PATH"] = toolchain.bin_dir + os.pathsep + env.get("PATH", "")
    # Critical on Windows where external perl.exe is absent from PATH
    env["TEXLIVE_WINDOWS_TRY_EXTERNAL_PERL"] = "0"
    # Prevent TeX from hard-wrapping long file paths across 79-column .log lines
    env["max_print_line"] = "10000"
    env["error_line"] = "254"
    env["half_error_line"] = "238"

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(build_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
            creationflags=creationflags,
        )
        return (
            proc.returncode,
            filter_windows_console_banners(proc.stdout or ""),
            filter_windows_console_banners(proc.stderr or ""),
        )
    except subprocess.TimeoutExpired as exc:
        out_s = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        return (
            -1,
            filter_windows_console_banners(out_s),
            f"LaTeX compilation timed out after {timeout_seconds:.1f}s ({engine}).",
        )


async def compile_latex_with_self_healing(
    parsed: ParsedLatexDocument,
    output_pdf: str | Path,
    *,
    mode: str = "translated",
    output_synctex: str | Path | None = None,
    target_lang: str | None = None,
    source_lang: str | None = None,
    engine: str | None = None,
    enable_engine_fallback: bool = True,
    max_heal_rounds: int = 3,
    repair_fn: BlockRepairCallback | None = None,
    timeout_seconds: float = 180.0,
    allow_shell_escape: bool = False,
    prefer_ctex: bool = False,
    texlive_bin: str | Path | None = None,
) -> LatexCompileResult:
    """Compile a translated ``ParsedLatexDocument`` in a sandbox with per-block self-healing.

    Never lets a single malformed translated block crash the whole PDF build:
    1. Compiles in an isolated temporary directory using ``latexmk -xelatex/-lualatex``.
    2. Parses ``.log`` line-numbered errors back to offending ``BlockNode`` IDs.
    3. First retries with syntax repair (``repair_fn`` or deterministic sanitizer); if the
       block still triggers a compilation error, falls back that single block to original
       source LaTeX and recompiles.
    4. Automatically falls back between ``xelatex`` and ``lualatex`` if engine-level errors
       prevent PDF generation.
    """
    toolchain = discover_texlive_toolchain(texlive_bin)
    if not toolchain.available:
        return LatexCompileResult(
            success=False,
            mode=mode,
            engine_used=engine or "xelatex",
            errors=[
                LatexDiagnostic(
                    message="TeX Live toolchain (latexmk + xelatex/lualatex) not found.",
                )
            ],
        )

    block_map: dict[str, BlockNode] = {b.block_id: b for b in parsed.doc.iter_all_blocks()}
    project_root = parsed.project.root_path
    out_pdf_target = Path(output_pdf)
    out_st_target = Path(output_synctex) if output_synctex is not None else None

    # Determine engine attempt order
    probe_recon = reconstruct_latex_project(
        parsed,
        mode=mode,
        engine=engine,
        target_lang=target_lang,
        source_lang=source_lang,
        prefer_ctex=prefer_ctex,
    )
    primary_engine = probe_recon.engine
    engines_to_try = [primary_engine]
    if enable_engine_fallback:
        alt = "lualatex" if primary_engine == "xelatex" else "xelatex"
        if (alt == "lualatex" and toolchain.lualatex) or (alt == "xelatex" and toolchain.xelatex):
            engines_to_try.append(alt)

    total_attempts = 0
    engines_tried: list[str] = []
    last_errors: list[LatexDiagnostic] = []
    last_warnings = 0
    last_log_excerpt = ""
    repaired_ids_final: set[str] = set()
    fallback_ids_final: set[str] = set()

    for active_engine in engines_to_try:
        engines_tried.append(active_engine)
        fallback_ids: set[str] = set()
        repaired_overrides: dict[str, str] = {}
        repair_attempted: set[str] = set()

        with tempfile.TemporaryDirectory(prefix="pt_latex_build_") as tmp_str:
            build_dir = Path(tmp_str)
            _copy_project_to_sandbox(project_root, build_dir)
            _remove_stale_main_outputs(build_dir, parsed.project.main_tex)

            max_loops = max(1, max_heal_rounds * 2 + 1)
            for _round in range(max_loops):
                reconstructed = reconstruct_latex_project(
                    parsed,
                    mode=mode,
                    engine=active_engine,
                    target_lang=target_lang,
                    source_lang=source_lang,
                    fallback_block_ids=fallback_ids,
                    repaired_latex_overrides=repaired_overrides,
                    prefer_ctex=prefer_ctex,
                )
                fallback_ids.update(reconstructed.fallback_block_ids)
                _write_reconstructed_files(reconstructed, build_dir)
                _remove_stale_main_outputs(build_dir, reconstructed.main_tex)

                # Clean stale aux/log between self-healing retries so old errors don't linger
                for stale in build_dir.rglob("*"):
                    if stale.is_file() and stale.suffix.lower() in _STALE_AUX_SUFFIXES:
                        stale.unlink(missing_ok=True)

                total_attempts += 1
                rc, stdout_txt, stderr_txt = await asyncio.to_thread(
                    _run_latexmk_once,
                    toolchain=toolchain,
                    build_dir=build_dir,
                    main_tex=reconstructed.main_tex,
                    engine=active_engine,
                    timeout_seconds=timeout_seconds,
                    allow_shell_escape=allow_shell_escape,
                    force=False,
                )

                pdf_built, st_built, log_built = _locate_built_artifacts(
                    build_dir, reconstructed.main_tex
                )
                log_text = (
                    log_built.read_text(encoding="utf-8", errors="replace")
                    if log_built is not None
                    else ""
                )
                combined_log = (log_text + "\n" + stdout_txt + "\n" + stderr_txt).strip()
                known_files = set(reconstructed.files.keys())
                diags, warn_count = parse_latex_log_errors(
                    combined_log,
                    build_dir=build_dir,
                    known_files=known_files,
                    main_tex=reconstructed.main_tex,
                    reconstructed=reconstructed,
                )
                last_errors = diags
                last_warnings = warn_count
                last_log_excerpt = combined_log[-3000:]

                page_count = _verify_pdf_readable(pdf_built) if pdf_built is not None else 0
                if rc == 0 and page_count > 0 and pdf_built is not None:
                    final_pdf = _atomic_copy_output(pdf_built, out_pdf_target)
                    final_st: Path | None = None
                    st_index: SyncTexIndex | None = None
                    if st_built is not None:
                        try:
                            st_index = parse_synctex_file(
                                st_built,
                                build_dir=build_dir,
                                reconstructed=reconstructed,
                                pdf_path=final_pdf,
                            )
                        except Exception:
                            st_index = None
                        if out_st_target is not None:
                            final_st = _atomic_copy_output(st_built, out_st_target)

                    repaired_ids_final = set(repaired_overrides.keys()) - fallback_ids
                    fallback_ids_final = set(fallback_ids)
                    return LatexCompileResult(
                        success=True,
                        mode=mode,
                        engine_used=active_engine,
                        engines_tried=engines_tried,
                        compile_attempts=total_attempts,
                        forced_pass=False,
                        pdf_path=str(final_pdf),
                        synctex_path=str(final_st) if final_st else None,
                        synctex_index=st_index,
                        page_count=page_count,
                        repaired_block_ids=sorted(repaired_ids_final),
                        fallback_block_ids=sorted(fallback_ids_final),
                        errors=[],
                        warnings_count=warn_count,
                        log_excerpt=last_log_excerpt,
                    )

                # Identify offending translatable blocks we can repair or fall back
                offending_bids: list[tuple[str, str]] = []
                seen_bids: set[str] = set()
                for d in diags:
                    bid = d.block_id
                    if not bid or bid in seen_bids or bid in fallback_ids:
                        continue
                    binding = parsed.bindings.get(bid)
                    blk = block_map.get(bid)
                    if (
                        binding is None
                        or blk is None
                        or binding.slot_kind == "protected_block"
                        or not blk.translatable
                    ):
                        continue
                    seen_bids.add(bid)
                    offending_bids.append((bid, d.message))

                if not offending_bids:
                    # No more repairable translated blocks on this engine -> try final -f pass
                    # in case an upstream author warning caused non-zero rc, else switch engine
                    if pdf_built is None or page_count == 0:
                        total_attempts += 1
                        _rc_f, _out_f, _err_f = await asyncio.to_thread(
                            _run_latexmk_once,
                            toolchain=toolchain,
                            build_dir=build_dir,
                            main_tex=reconstructed.main_tex,
                            engine=active_engine,
                            timeout_seconds=timeout_seconds,
                            allow_shell_escape=allow_shell_escape,
                            force=True,
                        )
                        pdf_built, st_built, log_built = _locate_built_artifacts(
                            build_dir, reconstructed.main_tex
                        )
                        page_count = _verify_pdf_readable(pdf_built) if pdf_built is not None else 0

                    if page_count > 0 and pdf_built is not None:
                        # Only accept forced pass if we don't have fatal missing-font / engine crash
                        # or if this is our last engine to try
                        is_last_engine = active_engine == engines_to_try[-1]
                        if not diags or is_last_engine:
                            final_pdf = _atomic_copy_output(pdf_built, out_pdf_target)
                            final_st = None
                            st_index = None
                            if st_built is not None:
                                try:
                                    st_index = parse_synctex_file(
                                        st_built,
                                        build_dir=build_dir,
                                        reconstructed=reconstructed,
                                        pdf_path=final_pdf,
                                    )
                                except Exception:
                                    st_index = None
                                if out_st_target is not None:
                                    final_st = _atomic_copy_output(st_built, out_st_target)
                            repaired_ids_final = set(repaired_overrides.keys()) - fallback_ids
                            fallback_ids_final = set(fallback_ids)
                            return LatexCompileResult(
                                success=True,
                                mode=mode,
                                engine_used=active_engine,
                                engines_tried=engines_tried,
                                compile_attempts=total_attempts,
                                forced_pass=True,
                                pdf_path=str(final_pdf),
                                synctex_path=str(final_st) if final_st else None,
                                synctex_index=st_index,
                                page_count=page_count,
                                repaired_block_ids=sorted(repaired_ids_final),
                                fallback_block_ids=sorted(fallback_ids_final),
                                errors=diags,
                                warnings_count=warn_count,
                                log_excerpt=last_log_excerpt,
                            )
                    break

                # Self-heal offending blocks: first syntax repair, then single-block source fallback
                made_progress = False
                for bid, err_msg in offending_bids:
                    blk = block_map[bid]
                    binding = parsed.bindings[bid]
                    if bid not in repair_attempted:
                        repair_attempted.add(bid)
                        repaired_txt: str | None = None
                        if repair_fn is not None:
                            b_span = reconstructed.block_spans[bid]
                            cur_slice = reconstructed.files[binding.file_path][
                                b_span.char_start : b_span.char_end
                            ]
                            try:
                                maybe = repair_fn(blk, cur_slice, err_msg)
                                if inspect.isawaitable(maybe):
                                    repaired_txt = await maybe
                                else:
                                    repaired_txt = maybe
                            except Exception:
                                repaired_txt = None
                        if repaired_txt is None:
                            repaired_txt = _deterministic_latex_repair(blk, binding, err_msg)
                        if repaired_txt and has_balanced_braces(repaired_txt):
                            repaired_overrides[bid] = repaired_txt
                            made_progress = True
                            continue
                    # Already attempted repair (or repair failed) -> fall back single block
                    repaired_overrides.pop(bid, None)
                    fallback_ids.add(bid)
                    made_progress = True

                if not made_progress:
                    break

            repaired_ids_final = set(repaired_overrides.keys()) - fallback_ids
            fallback_ids_final = set(fallback_ids)

    return LatexCompileResult(
        success=False,
        mode=mode,
        engine_used=engines_tried[-1] if engines_tried else primary_engine,
        engines_tried=engines_tried,
        compile_attempts=total_attempts,
        forced_pass=False,
        pdf_path=None,
        synctex_path=None,
        synctex_index=None,
        page_count=0,
        repaired_block_ids=sorted(repaired_ids_final),
        fallback_block_ids=sorted(fallback_ids_final),
        errors=last_errors,
        warnings_count=last_warnings,
        log_excerpt=last_log_excerpt,
    )


def _select_original_engines(
    project: LatexProject,
    toolchain: LatexToolchain,
) -> list[str]:
    """Pick engine fallback order for compiling an unmodified original LaTeX project."""
    main_src = project.source_files.get(project.main_tex)
    info = analyze_preamble(main_src.content) if main_src is not None else None
    explicit_fontspec = bool(info is not None and "fontspec" in info.packages)
    if info is not None and info.has_pdfoutput:
        preferred = ["pdflatex", "xelatex", "lualatex"]
    elif info is not None and info.has_luatexja:
        preferred = ["lualatex", "xelatex", "pdflatex"]
    elif info is not None and (
        explicit_fontspec
        or info.has_xecjk
        or info.has_ctex
        or info.has_kotex
        or info.has_polyglossia
    ):
        preferred = ["xelatex", "lualatex", "pdflatex"]
    else:
        preferred = ["pdflatex", "xelatex", "lualatex"]

    available_map = {
        "pdflatex": bool(toolchain.pdflatex),
        "xelatex": bool(toolchain.xelatex),
        "lualatex": bool(toolchain.lualatex),
    }
    return [eng for eng in preferred if available_map.get(eng)]


def _compile_original_latex_sync(
    project: LatexProject,
    output_pdf: str | Path,
    *,
    timeout_seconds: float,
    allow_shell_escape: bool,
    texlive_bin: str | Path | None,
) -> LatexCompileResult:
    toolchain = discover_texlive_toolchain(texlive_bin)
    if not toolchain.has_any_engine:
        return LatexCompileResult(
            success=False,
            mode="original",
            engine_used="pdflatex",
            errors=[
                LatexDiagnostic(
                    message="TeX Live toolchain (latexmk + pdflatex/xelatex/lualatex) not found.",
                )
            ],
        )

    engines_to_try = _select_original_engines(project, toolchain)
    if not engines_to_try:
        return LatexCompileResult(
            success=False,
            mode="original",
            engine_used="pdflatex",
            errors=[LatexDiagnostic(message="No usable TeX engine found in toolchain.")],
        )

    project_root = project.root_path
    out_pdf_target = Path(output_pdf)
    known_files = set(project.source_files.keys()) | {project.main_tex}

    total_attempts = 0
    engines_tried: list[str] = []
    last_errors: list[LatexDiagnostic] = []
    last_warnings = 0
    last_log_excerpt = ""
    best_forced: tuple[bytes, str, int, list[LatexDiagnostic], int, str] | None = None
    deadline = time.monotonic() + max(5.0, float(timeout_seconds))

    for active_engine in engines_to_try:
        remaining = deadline - time.monotonic()
        if remaining <= 2.0:
            break
        engines_tried.append(active_engine)
        with tempfile.TemporaryDirectory(prefix="pt_latex_orig_") as tmp_str:
            build_dir = Path(tmp_str)
            _copy_project_to_sandbox(project_root, build_dir)
            _remove_stale_main_outputs(build_dir, project.main_tex)

            total_attempts += 1
            rc, stdout_txt, stderr_txt = _run_latexmk_once(
                toolchain=toolchain,
                build_dir=build_dir,
                main_tex=project.main_tex,
                engine=active_engine,
                timeout_seconds=remaining,
                allow_shell_escape=allow_shell_escape,
                force=False,
            )
            pdf_built, _st_built, log_built = _locate_built_artifacts(build_dir, project.main_tex)
            log_text = (
                log_built.read_text(encoding="utf-8", errors="replace")
                if log_built is not None
                else ""
            )
            combined_log = (log_text + "\n" + stdout_txt + "\n" + stderr_txt).strip()
            diags, warn_count = parse_latex_log_errors(
                combined_log,
                build_dir=build_dir,
                known_files=known_files,
                main_tex=project.main_tex,
                reconstructed=None,
            )
            last_errors = diags
            last_warnings = warn_count
            last_log_excerpt = combined_log[-3000:]

            page_count = _verify_pdf_readable(pdf_built) if pdf_built is not None else 0
            if rc == 0 and page_count > 0 and pdf_built is not None:
                final_pdf = _atomic_copy_output(pdf_built, out_pdf_target)
                return LatexCompileResult(
                    success=True,
                    mode="original",
                    engine_used=active_engine,
                    engines_tried=engines_tried,
                    compile_attempts=total_attempts,
                    forced_pass=False,
                    pdf_path=str(final_pdf),
                    page_count=page_count,
                    errors=[],
                    warnings_count=warn_count,
                    log_excerpt=last_log_excerpt,
                )

            # Engine-independent missing documentclass cannot be cured by `-f` or other engines
            if _MISSING_CLASS_RE.search(combined_log):
                break

            remaining_f = deadline - time.monotonic()
            if page_count == 0 and rc != -1 and remaining_f > 2.0:
                total_attempts += 1
                _rc_f, out_f, err_f = _run_latexmk_once(
                    toolchain=toolchain,
                    build_dir=build_dir,
                    main_tex=project.main_tex,
                    engine=active_engine,
                    timeout_seconds=remaining_f,
                    allow_shell_escape=allow_shell_escape,
                    force=True,
                )
                pdf_built, _st_built, log_built = _locate_built_artifacts(
                    build_dir, project.main_tex
                )
                if log_built is not None:
                    log_text = log_built.read_text(encoding="utf-8", errors="replace")
                combined_log = (log_text + "\n" + out_f + "\n" + err_f).strip()
                diags, warn_count = parse_latex_log_errors(
                    combined_log,
                    build_dir=build_dir,
                    known_files=known_files,
                    main_tex=project.main_tex,
                    reconstructed=None,
                )
                last_errors = diags
                last_warnings = warn_count
                last_log_excerpt = combined_log[-3000:]
                page_count = _verify_pdf_readable(pdf_built) if pdf_built is not None else 0

            if page_count > 0 and pdf_built is not None:
                if not diags:
                    final_pdf = _atomic_copy_output(pdf_built, out_pdf_target)
                    return LatexCompileResult(
                        success=True,
                        mode="original",
                        engine_used=active_engine,
                        engines_tried=engines_tried,
                        compile_attempts=total_attempts,
                        forced_pass=True,
                        pdf_path=str(final_pdf),
                        page_count=page_count,
                        errors=diags,
                        warnings_count=warn_count,
                        log_excerpt=last_log_excerpt,
                    )
                if best_forced is None or (len(diags), -page_count) < (
                    len(best_forced[3]),
                    -best_forced[2],
                ):
                    best_forced = (
                        pdf_built.read_bytes(),
                        active_engine,
                        page_count,
                        diags,
                        warn_count,
                        last_log_excerpt,
                    )

    if best_forced is not None:
        raw_bytes, best_eng, best_pages, best_diags, best_warns, best_log = best_forced
        with tempfile.TemporaryDirectory(prefix="pt_latex_orig_fb_") as fb_tmp:
            fb_file = Path(fb_tmp) / "forced.pdf"
            fb_file.write_bytes(raw_bytes)
            final_pdf = _atomic_copy_output(fb_file, out_pdf_target)
        return LatexCompileResult(
            success=True,
            mode="original",
            engine_used=best_eng,
            engines_tried=engines_tried,
            compile_attempts=total_attempts,
            forced_pass=True,
            pdf_path=str(final_pdf),
            page_count=best_pages,
            errors=best_diags,
            warnings_count=best_warns,
            log_excerpt=best_log,
        )

    return LatexCompileResult(
        success=False,
        mode="original",
        engine_used=engines_tried[-1] if engines_tried else engines_to_try[0],
        engines_tried=engines_tried,
        compile_attempts=total_attempts,
        forced_pass=False,
        pdf_path=None,
        page_count=0,
        errors=last_errors,
        warnings_count=last_warnings,
        log_excerpt=last_log_excerpt,
    )


async def compile_original_latex_project(
    project: LatexProject,
    output_pdf: str | Path,
    *,
    timeout_seconds: float = 120.0,
    allow_shell_escape: bool = False,
    texlive_bin: str | Path | None = None,
) -> LatexCompileResult:
    """Compile an unmodified original ``LatexProject`` in an isolated sandbox directory.

    Automatically selects engine order (``pdflatex`` / ``xelatex`` / ``lualatex``) based on
    preamble directives without altering any source files or system TeX configuration.
    Best-effort: returns ``LatexCompileResult(success=False, ...)`` rather than raising if
    compilation fails.
    """
    return await asyncio.to_thread(
        _compile_original_latex_sync,
        project,
        output_pdf,
        timeout_seconds=timeout_seconds,
        allow_shell_escape=allow_shell_escape,
        texlive_bin=texlive_bin,
    )
