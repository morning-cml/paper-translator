"""Track A input loader: arXiv downloader, safe archive extractor, and project tree resolver.

Supports:
- arXiv IDs (modern ``2305.12345[vN]`` and legacy ``cs/0601001``) and URLs
- Local ``.tar.gz`` / ``.tgz`` / ``.tar`` / ``.zip`` / single gzipped ``.tex`` / single ``.tex``
- Local multi-file LaTeX directories

Security & integrity guarantees:
- Strictly rejects path traversal (``..``), absolute paths, drive letters, null bytes,
  symlinks/hardlinks, device files, and zip/tar bombs during archive extraction.
- Atomic downloads via same-directory ``.part`` files + ``os.replace``.
- Recursive ``\\input`` / ``\\include`` / ``\\subfile`` / ``\\import`` resolution with
  cycle protection and comment/verbatim awareness, preserving the entire original tree
  and BibTeX/``.bbl`` structure untouched.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import posixpath
import re
import shutil
import stat
import tarfile
import tempfile
import uuid
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pymupdf
from pydantic import BaseModel, Field

_MODERN_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_LEGACY_ARXIV_RE = re.compile(r"^[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?$")
_ARXIV_URL_PATH_RE = re.compile(
    r"^/(?:abs|pdf|e-print|src|format|html)/(.+?)(?:\.pdf|\.tar\.gz|\.tgz|\.gz)?$",
    re.IGNORECASE,
)

_DOC_CLASS_RE = re.compile(
    r"\\documentclass(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}",
    re.DOTALL,
)
_BEGIN_DOC_RE = re.compile(r"\\begin\s*\{\s*document\s*\}")
_INCLUDE_CMD_RE = re.compile(
    r"\\(?P<cmd>input|include|subfile|InputIfFileExists)\s*(?:\{\s*(?P<braced>[^}\r\n]+?)\s*\}|(?P<bare>[^\s%{}]+))"
    r"|\\(?P<imp>sub)?import\*?\s*\{\s*(?P<dir>[^}\r\n]*?)\s*\}\s*\{\s*(?P<file>[^}\r\n]+?)\s*\}"
)
_VERBATIM_BLOCK_RE = re.compile(
    r"\\begin\s*\{(verbatim\*?|Verbatim|lstlisting|minted|comment|filecontents\*?)\}"
    r".*?"
    r"\\end\s*\{\1\}",
    re.DOTALL,
)
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")

DEFAULT_ARXIV_USER_AGENT = "PaperTranslator-v2/1.0 (Academic LaTeX Compiler; +local-workbench)"
DEFAULT_MAX_ARCHIVE_FILES = 2000
DEFAULT_MAX_ARCHIVE_BYTES = 250 * 1024 * 1024  # 250 MiB


class ArxivSourceError(RuntimeError):
    """Raised when downloading or validating an arXiv LaTeX source bundle fails."""


class LatexArchiveSecurityError(ValueError):
    """Raised when an archive contains unsafe paths, links, or exceeds extraction limits."""


class LatexProjectError(RuntimeError):
    """Raised when a valid main .tex document cannot be resolved from a LaTeX project."""


class LatexSourceFile(BaseModel):
    """A single UTF-8/decoded .tex source file within a LaTeX project."""

    rel_path: str
    content: str
    encoding: str = "utf-8"
    newline: str = "\n"
    sha256: str = ""


class IncludeEdge(BaseModel):
    """Directed include relationship between two .tex files in a project."""

    parent_file: str
    child_file: str
    command: str
    line: int = Field(default=1, ge=1)


class LatexProject(BaseModel):
    """Loaded multi-file LaTeX project preserving original directory & BibTeX layout."""

    root_dir: str
    main_tex: str
    source_files: dict[str, LatexSourceFile] = Field(default_factory=dict)
    include_edges: list[IncludeEdge] = Field(default_factory=list)
    tex_files: list[str] = Field(default_factory=list)
    bib_files: list[str] = Field(default_factory=list)
    bbl_files: list[str] = Field(default_factory=list)
    style_files: list[str] = Field(default_factory=list)
    document_class: str | None = None
    document_class_options: list[str] = Field(default_factory=list)
    arxiv_id: str | None = None

    @property
    def root_path(self) -> Path:
        return Path(self.root_dir)

    def get_source(self, rel_path: str) -> LatexSourceFile:
        norm = normalize_rel_posix(rel_path)
        return self.source_files[norm]


def normalize_rel_posix(path: str | Path) -> str:
    """Normalize a relative project path to clean POSIX form (no leading './')."""
    raw = str(path).replace("\\", "/").strip()
    norm = posixpath.normpath(raw)
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def parse_arxiv_id(value: str) -> str:
    """Parse and validate a modern or legacy arXiv identifier or arXiv URL.

    Examples:
        ``"1706.03762"`` -> ``"1706.03762"``
        ``"arXiv:2305.12345v2"`` -> ``"2305.12345v2"``
        ``"https://arxiv.org/abs/2305.12345v1"`` -> ``"2305.12345v1"``
        ``"https://arxiv.org/pdf/cs/0601001.pdf"`` -> ``"cs/0601001"``
    """
    raw = value.strip()
    if not raw:
        raise ValueError("arXiv identifier or URL must not be empty.")

    candidate = raw
    if re.match(r"^https?://", raw, re.IGNORECASE):
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if not (host == "arxiv.org" or host.endswith(".arxiv.org")):
            raise ValueError(f"Unsupported arXiv host in URL: {raw!r}")
        m = _ARXIV_URL_PATH_RE.match(parsed.path)
        if not m:
            raise ValueError(f"Could not extract arXiv ID from URL path: {raw!r}")
        candidate = m.group(1).strip("/")
    elif raw.lower().startswith("arxiv:"):
        candidate = raw[6:].strip()

    for suffix in (".pdf", ".tar.gz", ".tgz", ".gz"):
        if candidate.lower().endswith(suffix):
            candidate = candidate[: -len(suffix)]
            break

    if ".." in candidate or "\x00" in candidate or "\\" in candidate:
        raise ValueError(f"Unsafe arXiv identifier: {value!r}")

    if _MODERN_ARXIV_RE.match(candidate) or _LEGACY_ARXIV_RE.match(candidate):
        return candidate

    raise ValueError(f"Invalid arXiv identifier or URL: {value!r}")


def is_arxiv_reference(value: str) -> bool:
    """Return True if ``value`` looks like a valid arXiv ID or arXiv URL."""
    try:
        parse_arxiv_id(value)
        return True
    except ValueError:
        return False


def _write_bytes_atomic(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _detect_payload_extension(data: bytes) -> str:
    head = data[:32]
    if head.startswith(b"%PDF-"):
        return ".pdf"
    stripped_l = data[:512].lstrip().lower()
    if stripped_l.startswith((b"<!doctype html", b"<html", b"<?xml")):
        return ".html"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return ".zip"
    if head.startswith(b"\x1f\x8b"):
        # Distinguish gzipped tar from gzipped single .tex
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                tf.getnames()
            return ".tar.gz"
        except (tarfile.TarError, EOFError, OSError):
            return ".tex.gz"
    if head.startswith(b"BZh"):
        return ".tar.bz2"
    if head.startswith(b"\xfd7zXZ\x00"):
        return ".tar.xz"
    # Check uncompressed tar ustar magic at offset 257
    if len(data) > 265 and data[257:262] == b"ustar":
        return ".tar"
    return ".tex"


async def download_arxiv_source(
    arxiv_id_or_url: str,
    dest_dir: str | Path,
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
) -> Path:
    """Asynchronously download an arXiv e-print source bundle into ``dest_dir``.

    Raises:
        ArxivSourceError: If the paper does not have LaTeX source (PDF-only),
            returns an HTTP/HTML error, or network download fails.
    """
    arxiv_id = parse_arxiv_id(arxiv_id_or_url)
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    urls = [
        f"https://arxiv.org/e-print/{arxiv_id}",
        f"https://export.arxiv.org/e-print/{arxiv_id}",
    ]
    headers = {"User-Agent": DEFAULT_ARXIV_USER_AGENT}

    owns_client = client is None
    active_client = (
        httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers)
        if owns_client
        else client
    )
    last_error: str | None = None
    data: bytes | None = None
    try:
        for url in urls:
            try:
                resp = await active_client.get(
                    url, headers=headers, timeout=timeout, follow_redirects=True
                )
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if resp.status_code == 200 and resp.content:
                data = resp.content
                break
            last_error = f"HTTP {resp.status_code} from {url}"
            if resp.status_code in {404, 410}:
                break
    finally:
        if owns_client:
            await active_client.aclose()

    if data is None:
        raise ArxivSourceError(
            f"Failed to download arXiv source for {arxiv_id!r}: {last_error or 'empty response'}"
        )

    ext = _detect_payload_extension(data)
    if ext == ".pdf":
        raise ArxivSourceError(
            f"arXiv paper {arxiv_id!r} provides a PDF-only submission without LaTeX source."
        )
    if ext == ".html":
        raise ArxivSourceError(
            f"arXiv returned an HTML error/captcha page instead of source for {arxiv_id!r}."
        )

    safe_stem = arxiv_id.replace("/", "_")
    target = out_dir / f"{safe_stem}{ext}"
    return _write_bytes_atomic(target, data)


def _validate_pdf_payload(data: bytes) -> bool:
    """Return True iff ``data`` has ``%PDF-`` magic header and parses as a >=1-page PDF."""
    if not data or not data.startswith(b"%PDF-"):
        return False
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            if len(doc) <= 0:
                return False
            # Touch page 0 geometry to reject truncated/corrupt page trees
            _ = doc[0].rect
            return True
        finally:
            doc.close()
    except Exception:
        return False


async def download_arxiv_pdf(
    arxiv_id_or_url: str,
    dest_path: str | Path,
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
) -> Path:
    """Asynchronously fetch the official arXiv PDF and save atomically.

    Validates both ``%PDF-`` magic header and PyMuPDF readability before atomically
    persisting to ``dest_path`` (if ``dest_path`` is an existing directory, saves as
    ``<safe_arxiv_id>_original.pdf`` inside it).

    Raises:
        ArxivSourceError: If all candidate endpoints fail or return non-PDF/corrupt data.
    """
    arxiv_id = parse_arxiv_id(arxiv_id_or_url)
    dest = Path(dest_path)
    safe_stem = arxiv_id.replace("/", "_")
    target = (dest / f"{safe_stem}_original.pdf") if dest.is_dir() else dest

    urls = [
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://export.arxiv.org/pdf/{arxiv_id}.pdf",
    ]
    headers = {"User-Agent": DEFAULT_ARXIV_USER_AGENT}

    owns_client = client is None
    active_client = (
        httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers)
        if owns_client
        else client
    )
    last_error: str | None = None
    data: bytes | None = None
    try:
        for url in urls:
            try:
                resp = await active_client.get(
                    url, headers=headers, timeout=timeout, follow_redirects=True
                )
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if resp.status_code == 200 and resp.content:
                if _validate_pdf_payload(resp.content):
                    data = resp.content
                    break
                last_error = f"Invalid or non-PDF payload returned from {url}"
                continue
            last_error = f"HTTP {resp.status_code} from {url}"
            if resp.status_code in {404, 410}:
                break
    finally:
        if owns_client:
            await active_client.aclose()

    if data is None:
        raise ArxivSourceError(
            f"Failed to download official arXiv PDF for {arxiv_id!r}: "
            f"{last_error or 'empty response'}"
        )

    return _write_bytes_atomic(target, data)


def _validate_archive_member_path(member_name: str, dest_root: Path) -> Path:
    if not member_name or "\x00" in member_name:
        raise LatexArchiveSecurityError(f"Archive entry has empty or null path: {member_name!r}")
    normalized_raw = member_name.replace("\\", "/")
    if normalized_raw.startswith("/") or _DRIVE_LETTER_RE.match(normalized_raw):
        raise LatexArchiveSecurityError(
            f"Archive entry uses forbidden absolute or drive path: {member_name!r}"
        )
    parts = [p for p in normalized_raw.split("/") if p not in ("", ".")]
    if not parts:
        return dest_root
    for part in parts:
        if part == ".." or _DRIVE_LETTER_RE.match(part):
            raise LatexArchiveSecurityError(
                f"Archive entry attempts path traversal: {member_name!r}"
            )
    resolved_root = dest_root.resolve()
    target = (resolved_root / Path(*parts)).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise LatexArchiveSecurityError(
            f"Archive entry escapes target directory: {member_name!r}"
        ) from exc
    return target


def _extract_tar_safely(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int,
    max_total_bytes: int,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    file_count = 0
    total_bytes = 0
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise LatexArchiveSecurityError(
                    f"Archive contains forbidden symlink/hardlink: {member.name!r}"
                )
            if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                raise LatexArchiveSecurityError(
                    f"Archive contains forbidden special device entry: {member.name!r}"
                )
            if not (member.isfile() or member.isdir()):
                continue
            target = _validate_archive_member_path(member.name, dest_dir)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            file_count += 1
            if file_count > max_files:
                raise LatexArchiveSecurityError(
                    f"Archive exceeds maximum file limit ({max_files})."
                )
            if member.size < 0 or total_bytes + member.size > max_total_bytes:
                raise LatexArchiveSecurityError(
                    f"Archive exceeds maximum uncompressed size ({max_total_bytes} bytes)."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, target.open("wb") as dst_fh:
                while True:
                    chunk = src_fh.read(65536)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_total_bytes:
                        raise LatexArchiveSecurityError(
                            f"Archive stream exceeds maximum size ({max_total_bytes} bytes)."
                        )
                    dst_fh.write(chunk)


def _extract_zip_safely(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int,
    max_total_bytes: int,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    file_count = 0
    total_bytes = 0
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise LatexArchiveSecurityError(
                    f"Zip archive contains forbidden symlink: {info.filename!r}"
                )
            target = _validate_archive_member_path(info.filename, dest_dir)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            file_count += 1
            if file_count > max_files:
                raise LatexArchiveSecurityError(
                    f"Zip archive exceeds maximum file limit ({max_files})."
                )
            if info.file_size < 0 or total_bytes + info.file_size > max_total_bytes:
                raise LatexArchiveSecurityError(
                    f"Zip archive exceeds maximum uncompressed size ({max_total_bytes} bytes)."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, target.open("wb") as dst_fh:
                while True:
                    chunk = src_fh.read(65536)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_total_bytes:
                        raise LatexArchiveSecurityError(
                            f"Zip stream exceeds maximum size ({max_total_bytes} bytes)."
                        )
                    dst_fh.write(chunk)


def _extract_single_gzip_tex(
    gz_path: Path,
    dest_dir: Path,
    *,
    max_total_bytes: int,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = gz_path.name
    for suffix in (".tex.gz", ".gz"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    out_name = f"{stem}.tex" if stem else "main.tex"
    target = _validate_archive_member_path(out_name, dest_dir)
    total = 0
    with gzip.open(gz_path, "rb") as src_fh, target.open("wb") as dst_fh:
        while True:
            chunk = src_fh.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_total_bytes:
                raise LatexArchiveSecurityError(
                    f"Gzipped .tex exceeds maximum size ({max_total_bytes} bytes)."
                )
            dst_fh.write(chunk)


def safe_extract_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
    max_total_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
) -> Path:
    """Safely extract a ``.tar.gz``/``.tar``/``.zip``/gzipped-``.tex``/``.tex`` into ``dest_dir``.

    If the archive unpacks into a single top-level wrapper directory containing the project,
    returns that unpacked root directory; otherwise returns ``dest_dir``.
    """
    src = Path(archive_path)
    if not src.is_file():
        raise FileNotFoundError(f"LaTeX archive or source file not found: {src}")
    out = Path(dest_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_head = src.read_bytes()[:512]
    if raw_head.startswith(b"%PDF-"):
        raise ArxivSourceError(f"Input file is a PDF, not a LaTeX source bundle: {src}")

    if zipfile.is_zipfile(src):
        _extract_zip_safely(
            src, out, max_files=max_files, max_total_bytes=max_total_bytes
        )
    elif tarfile.is_tarfile(src):
        _extract_tar_safely(
            src, out, max_files=max_files, max_total_bytes=max_total_bytes
        )
    elif raw_head.startswith(b"\x1f\x8b"):
        _extract_single_gzip_tex(src, out, max_total_bytes=max_total_bytes)
    else:
        # Treat as plain single .tex source file
        out_name = src.name if src.suffix.lower() == ".tex" else f"{src.stem}.tex"
        target = _validate_archive_member_path(out_name, out)
        shutil.copy2(src, target)

    # Unwrap single top-level folder if present (common in zip/tar exports)
    entries = [p for p in out.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return out


def strip_latex_comments(text: str) -> str:
    """Replace unescaped ``%...`` comments with spaces while preserving line counts."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        eol = ""
        body = line
        if line.endswith("\r\n"):
            body, eol = line[:-2], "\r\n"
        elif line.endswith("\n"):
            body, eol = line[:-1], "\n"
        elif line.endswith("\r"):
            body, eol = line[:-1], "\r"

        bs_count = 0
        cut_idx: int | None = None
        for idx, ch in enumerate(body):
            if ch == "\\":
                bs_count += 1
            elif ch == "%" and (bs_count % 2 == 0):
                cut_idx = idx
                break
            else:
                bs_count = 0
        if cut_idx is not None:
            # Replace comment bytes with spaces so BOTH line counts and char offsets match 1:1
            out_lines.append(body[:cut_idx] + (" " * (len(body) - cut_idx)) + eol)
        else:
            out_lines.append(line)
    return "".join(out_lines)


def _strip_verbatim_preserve_lines(text: str) -> str:
    return _VERBATIM_BLOCK_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        text,
    )


def read_tex_file(path: Path) -> tuple[str, str, str]:
    """Read a ``.tex`` file with UTF-8 / UTF-8-BOM / CP1252 / Latin-1 fallback."""
    raw = path.read_bytes()
    encoding = "utf-8"
    if raw.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                encoding = "cp1252"
                text = raw.decode("cp1252")
            except UnicodeDecodeError:
                encoding = "latin-1"
                text = raw.decode("latin-1")

    newline = "\r\n" if "\r\n" in text else "\n"
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized, encoding, newline


def _resolve_include_target(
    root_dir: Path,
    parent_rel: str,
    target_raw: str,
    import_dir: str | None = None,
) -> str | None:
    cleaned = target_raw.strip().strip('"').strip("'")
    if not cleaned or cleaned.startswith("\\") or "\x00" in cleaned:
        return None
    if import_dir is not None:
        imp_clean = import_dir.strip().strip('"').strip("'")
        cleaned = posixpath.join(imp_clean, cleaned) if imp_clean else cleaned

    parent_dir = posixpath.dirname(parent_rel)
    candidates_raw: list[str] = []
    # TeX resolves \input relative to root first, then relative to current file directory
    for base in ("", parent_dir):
        joined = posixpath.join(base, cleaned) if base else cleaned
        candidates_raw.append(joined)
        if not joined.lower().endswith((".tex", ".bbl", ".sty", ".cls")):
            candidates_raw.append(f"{joined}.tex")

    root_resolved = root_dir.resolve()
    seen: set[str] = set()
    for cand in candidates_raw:
        norm = normalize_rel_posix(cand)
        if norm in seen or norm.startswith("..") or _DRIVE_LETTER_RE.match(norm):
            continue
        seen.add(norm)
        full = (root_resolved / norm).resolve()
        try:
            full.relative_to(root_resolved)
        except ValueError:
            continue
        if full.is_file():
            return norm
    return None


def find_include_references(
    root_dir: Path,
    rel_path: str,
    content: str,
) -> list[IncludeEdge]:
    """Find all active ``\\input`` / ``\\include`` / ``\\subfile`` / ``\\import`` targets."""
    cleaned = _strip_verbatim_preserve_lines(strip_latex_comments(content))
    edges: list[IncludeEdge] = []
    for match in _INCLUDE_CMD_RE.finditer(cleaned):
        line_no = cleaned.count("\n", 0, match.start()) + 1
        if match.group("cmd"):
            cmd = match.group("cmd")
            raw_target = match.group("braced") or match.group("bare") or ""
            resolved = _resolve_include_target(root_dir, rel_path, raw_target)
        else:
            cmd = "subimport" if match.group("imp") else "import"
            imp_dir = match.group("dir") or ""
            raw_target = match.group("file") or ""
            resolved = _resolve_include_target(root_dir, rel_path, raw_target, import_dir=imp_dir)
        if resolved is not None and resolved != rel_path:
            edges.append(
                IncludeEdge(
                    parent_file=rel_path,
                    child_file=resolved,
                    command=cmd,
                    line=line_no,
                )
            )
    return edges


def detect_main_tex(project_dir: str | Path) -> str:
    """Automatically detect the main entry ``.tex`` file in ``project_dir``.

    Scores candidates containing uncommented ``\\documentclass`` and ``\\begin{document}``,
    favoring top-level driver files that include other files and avoiding included fragments.
    """
    root = Path(project_dir).resolve()
    if not root.is_dir():
        raise LatexProjectError(f"LaTeX project directory does not exist: {root}")

    tex_paths = sorted(
        normalize_rel_posix(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".tex"
    )
    if not tex_paths:
        raise LatexProjectError(f"No .tex files found in LaTeX project directory: {root}")

    if len(tex_paths) == 1:
        return tex_paths[0]

    file_texts: dict[str, str] = {}
    included_by_others: set[str] = set()
    include_counts: dict[str, int] = {}

    for rel in tex_paths:
        text, _, _ = read_tex_file(root / rel)
        cleaned = _strip_verbatim_preserve_lines(strip_latex_comments(text))
        file_texts[rel] = cleaned
        edges = find_include_references(root, rel, text)
        include_counts[rel] = len(edges)
        for edge in edges:
            included_by_others.add(edge.child_file)

    preferred_names = {
        "main.tex": 40,
        "paper.tex": 35,
        "ms.tex": 32,
        "manuscript.tex": 30,
        "article.tex": 25,
        "root.tex": 22,
        "submission.tex": 20,
    }

    scored: list[tuple[int, str]] = []
    for rel in tex_paths:
        cleaned = file_texts[rel]
        has_docclass = bool(_DOC_CLASS_RE.search(cleaned))
        has_begin_doc = bool(_BEGIN_DOC_RE.search(cleaned))
        if not (has_docclass and has_begin_doc):
            continue

        score = 100
        depth = rel.count("/")
        score -= depth * 20
        base = posixpath.basename(rel).lower()
        score += preferred_names.get(base, 0)
        if base in {"supp.tex", "supplement.tex", "supplementary.tex", "appendix.tex"}:
            score -= 30
        if rel in included_by_others:
            score -= 50
        score += min(include_counts.get(rel, 0) * 8, 40)
        if "\\maketitle" in cleaned or "\\title" in cleaned:
            score += 15
        if "\\begin{abstract}" in cleaned or "\\abstract" in cleaned:
            score += 10
        if "\\bibliography" in cleaned or "\\printbibliography" in cleaned or "\\input{" in cleaned:
            score += 8
        score += min(len(cleaned) // 2000, 15)
        scored.append((score, rel))

    if not scored:
        # Fallback: pick a file with \begin{document}, else largest root-level .tex
        with_begin = [rel for rel in tex_paths if _BEGIN_DOC_RE.search(file_texts[rel])]
        if with_begin:
            with_begin.sort(key=lambda r: (r.count("/"), -len(file_texts[r]), r))
            return with_begin[0]
        tex_paths.sort(key=lambda r: (r.count("/"), -len(file_texts[r]), r))
        return tex_paths[0]

    scored.sort(key=lambda item: (-item[0], item[1].count("/"), item[1]))
    return scored[0][1]


def _extract_document_class(main_content: str) -> tuple[str | None, list[str]]:
    cleaned = strip_latex_comments(main_content)
    m = _DOC_CLASS_RE.search(cleaned)
    if not m:
        return None, []
    opts_raw = m.group(1) or ""
    cls_name = m.group(2).strip()
    options = [o.strip() for o in opts_raw.split(",") if o.strip()]
    return cls_name, options


def load_latex_project(
    source: str | Path,
    *,
    work_dir: str | Path | None = None,
    main_tex: str | None = None,
    arxiv_id: str | None = None,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
    max_total_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
) -> LatexProject:
    """Load a LaTeX project from a local directory, archive, or single ``.tex`` file."""
    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"LaTeX source path does not exist: {src_path}")

    if src_path.is_dir():
        root = src_path.resolve()
    else:
        extract_dest = (
            Path(work_dir)
            if work_dir is not None
            else Path(tempfile.mkdtemp(prefix="pt_latex_src_"))
        )
        root = safe_extract_archive(
            src_path,
            extract_dest,
            max_files=max_files,
            max_total_bytes=max_total_bytes,
        ).resolve()

    resolved_main = normalize_rel_posix(main_tex) if main_tex else detect_main_tex(root)
    if not (root / resolved_main).is_file():
        raise LatexProjectError(f"Specified main .tex file not found: {resolved_main!r}")

    tex_files: list[str] = []
    bib_files: list[str] = []
    bbl_files: list[str] = []
    style_files: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = normalize_rel_posix(p.relative_to(root))
        suf = p.suffix.lower()
        if suf == ".tex":
            tex_files.append(rel)
        elif suf == ".bib":
            bib_files.append(rel)
        elif suf == ".bbl":
            bbl_files.append(rel)
        elif suf in {".sty", ".cls"}:
            style_files.append(rel)

    # Recursively traverse reachable \input / \include / .bbl graph from main_tex
    source_files: dict[str, LatexSourceFile] = {}
    include_edges: list[IncludeEdge] = []
    visited: set[str] = set()

    def _visit(rel: str) -> None:
        if rel in visited:
            return
        visited.add(rel)
        full = root / rel
        if not full.is_file():
            return
        content, encoding, newline = read_tex_file(full)
        sha = hashlib.sha256(full.read_bytes()).hexdigest()
        source_files[rel] = LatexSourceFile(
            rel_path=rel,
            content=content,
            encoding=encoding,
            newline=newline,
            sha256=sha,
        )
        # Never parse .bbl as translatable source, but keep it in include graph awareness
        if full.suffix.lower() == ".bbl":
            return
        edges = find_include_references(root, rel, content)
        include_edges.extend(edges)
        for edge in edges:
            _visit(edge.child_file)

    _visit(resolved_main)

    doc_class, doc_opts = _extract_document_class(source_files[resolved_main].content)

    return LatexProject(
        root_dir=str(root),
        main_tex=resolved_main,
        source_files=source_files,
        include_edges=include_edges,
        tex_files=tex_files,
        bib_files=bib_files,
        bbl_files=bbl_files,
        style_files=style_files,
        document_class=doc_class,
        document_class_options=doc_opts,
        arxiv_id=arxiv_id,
    )


async def load_arxiv_project(
    arxiv_id_or_url: str,
    dest_dir: str | Path,
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
    main_tex: str | None = None,
) -> LatexProject:
    """Download an arXiv source bundle, safely extract it, and return a loaded ``LatexProject``."""
    arxiv_id = parse_arxiv_id(arxiv_id_or_url)
    base = Path(dest_dir)
    archive_path = await download_arxiv_source(
        arxiv_id,
        base / "archives",
        client=client,
        timeout=timeout,
    )
    safe_stem = arxiv_id.replace("/", "_")
    extract_dir = base / "extracted" / safe_stem
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    return load_latex_project(
        archive_path,
        work_dir=extract_dir,
        main_tex=main_tex,
        arxiv_id=arxiv_id,
    )
