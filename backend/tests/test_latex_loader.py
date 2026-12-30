"""Tests for Track A input loader: arXiv parsing/downloading, safe extraction, main detection."""

from __future__ import annotations

import gzip
import io
import stat
import tarfile
import zipfile
from pathlib import Path

import httpx
import pymupdf
import pytest

from app.tracks.latex.loader import (
    ArxivSourceError,
    LatexArchiveSecurityError,
    detect_main_tex,
    download_arxiv_pdf,
    download_arxiv_source,
    is_arxiv_reference,
    load_latex_project,
    parse_arxiv_id,
    safe_extract_archive,
    strip_latex_comments,
)


def _make_tar_gz(path: Path, entries: list[tuple[str, bytes | None, str]]) -> Path:
    """Create a .tar.gz archive. kind in {'file', 'symlink', 'hardlink'}."""
    with tarfile.open(path, "w:gz") as tf:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name=name)
            if kind == "file":
                payload = data or b""
                info.type = tarfile.REGTYPE
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = (data or b"target").decode("utf-8")
                tf.addfile(info)
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = (data or b"target").decode("utf-8")
                tf.addfile(info)
    return path


def test_parse_arxiv_id_valid_and_invalid() -> None:
    assert parse_arxiv_id("1706.03762") == "1706.03762"
    assert parse_arxiv_id("arXiv:2305.12345v2") == "2305.12345v2"
    assert parse_arxiv_id("https://arxiv.org/abs/2305.12345v1") == "2305.12345v1"
    assert parse_arxiv_id("https://arxiv.org/pdf/1706.03762.pdf") == "1706.03762"
    assert parse_arxiv_id("https://export.arxiv.org/e-print/cs/0601001") == "cs/0601001"
    assert parse_arxiv_id("math.GT/0309136v2") == "math.GT/0309136v2"
    assert is_arxiv_reference("https://arxiv.org/src/1810.04805") is True

    for bad in (
        "",
        "   ",
        "../1706.03762",
        "1706.03762\x00",
        "https://evil.example.com/abs/1706.03762",
        "not-an-arxiv-id",
        "C:\\papers\\main.tex",
    ):
        assert is_arxiv_reference(bad) is False
        with pytest.raises(ValueError):
            parse_arxiv_id(bad)


async def test_download_arxiv_source_formats_and_errors(tmp_path: Path) -> None:
    # Build an in-memory tar.gz payload
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        body = b"\\documentclass{article}\\begin{document}Hello\\end{document}\n"
        ti = tarfile.TarInfo("main.tex")
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    targz_bytes = buf.getvalue()
    gz_tex_bytes = gzip.compress(
        b"\\documentclass{article}\\begin{document}Single\\end{document}\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "1706.03762" in url:
            return httpx.Response(200, content=targz_bytes)
        if "2101.00001" in url:
            return httpx.Response(200, content=gz_tex_bytes)
        if "2101.00002" in url:
            return httpx.Response(200, content=b"%PDF-1.7\n%pdf only submission")
        if "2101.00003" in url:
            return httpx.Response(200, content=b"<!DOCTYPE html><html><body>Error</body></html>")
        return httpx.Response(404, content=b"Not Found")

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        saved_tar = await download_arxiv_source("1706.03762", tmp_path / "dl", client=client)
        assert saved_tar.is_file()
        assert saved_tar.name.endswith(".tar.gz")

        saved_gz = await download_arxiv_source(
            "https://arxiv.org/abs/2101.00001", tmp_path / "dl", client=client
        )
        assert saved_gz.is_file()
        assert saved_gz.name.endswith(".tex.gz")

        with pytest.raises(ArxivSourceError, match="PDF-only"):
            await download_arxiv_source("2101.00002", tmp_path / "dl", client=client)

        with pytest.raises(ArxivSourceError, match="HTML"):
            await download_arxiv_source("2101.00003", tmp_path / "dl", client=client)

        with pytest.raises(ArxivSourceError, match="404"):
            await download_arxiv_source("2101.99999", tmp_path / "dl", client=client)


def test_safe_extract_archive_rejects_traversal_symlinks_and_bombs(tmp_path: Path) -> None:
    # 1. Tar path traversal
    tar_trav = _make_tar_gz(tmp_path / "trav.tar.gz", [("../escape.tex", b"bad", "file")])
    with pytest.raises(LatexArchiveSecurityError, match="traversal"):
        safe_extract_archive(tar_trav, tmp_path / "out_trav")

    # 2. Tar absolute path
    tar_abs = _make_tar_gz(tmp_path / "abs.tar.gz", [("/etc/passwd", b"bad", "file")])
    with pytest.raises(LatexArchiveSecurityError, match="absolute"):
        safe_extract_archive(tar_abs, tmp_path / "out_abs")

    # 3. Tar Windows drive path
    tar_drv = _make_tar_gz(tmp_path / "drv.tar.gz", [("C:/evil.tex", b"bad", "file")])
    with pytest.raises(LatexArchiveSecurityError, match="absolute|drive"):
        safe_extract_archive(tar_drv, tmp_path / "out_drv")

    # 4. Tar symlink & hardlink
    tar_sym = _make_tar_gz(tmp_path / "sym.tar.gz", [("link.tex", b"/etc/passwd", "symlink")])
    with pytest.raises(LatexArchiveSecurityError, match="symlink"):
        safe_extract_archive(tar_sym, tmp_path / "out_sym")

    tar_lnk = _make_tar_gz(tmp_path / "lnk.tar.gz", [("hlink.tex", b"main.tex", "hardlink")])
    with pytest.raises(LatexArchiveSecurityError, match="hardlink|symlink"):
        safe_extract_archive(tar_lnk, tmp_path / "out_lnk")

    # 5. Zip path traversal & symlink
    z_trav = tmp_path / "trav.zip"
    with zipfile.ZipFile(z_trav, "w") as zf:
        zf.writestr("../../escape.tex", "bad")
    with pytest.raises(LatexArchiveSecurityError, match="traversal"):
        safe_extract_archive(z_trav, tmp_path / "out_ztrav")

    z_sym = tmp_path / "sym.zip"
    with zipfile.ZipFile(z_sym, "w") as zf:
        zi = zipfile.ZipInfo("link.tex")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(LatexArchiveSecurityError, match="symlink"):
        safe_extract_archive(z_sym, tmp_path / "out_zsym")

    # 6. Size limit bomb protection
    tar_big = _make_tar_gz(tmp_path / "big.tar.gz", [("a.tex", b"A" * 2048, "file")])
    with pytest.raises(LatexArchiveSecurityError, match="size"):
        safe_extract_archive(tar_big, tmp_path / "out_big", max_total_bytes=512)

    # 7. Valid single gzipped .tex extraction
    gz_single = tmp_path / "single.tex.gz"
    gz_single.write_bytes(
        gzip.compress(b"\\documentclass{article}\\begin{document}Hi\\end{document}\n")
    )
    unpacked = safe_extract_archive(gz_single, tmp_path / "out_single")
    assert (unpacked / "single.tex").is_file()


def test_detect_main_tex_and_recursive_include_cycles(tmp_path: Path) -> None:
    proj_dir = tmp_path / "paper"
    (proj_dir / "sections").mkdir(parents=True)

    # Fragment with commented-out \documentclass should NOT be chosen as main
    (proj_dir / "sections" / "intro.tex").write_text(
        "% \\documentclass{article}\n% \\begin{document}\n"
        "\\section{Introduction}\nHello.\n\\input{sections/method}\n",
        encoding="utf-8",
    )
    # Circular include back to intro.tex + verbatim fake include
    (proj_dir / "sections" / "method.tex").write_text(
        "\\section{Method}\n\\input{sections/intro}\n"
        "\\begin{lstlisting}\n\\input{does_not_exist}\n\\end{lstlisting}\n",
        encoding="utf-8",
    )
    (proj_dir / "supp.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nSupplement.\n\\end{document}\n",
        encoding="utf-8",
    )
    (proj_dir / "main.tex").write_text(
        "\\documentclass[10pt,twocolumn]{article}\n"
        "\\title{Test Paper}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\input{sections/intro}\n"
        "\\bibliography{refs}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (proj_dir / "refs.bib").write_text("@article{k,title={T}}\n", encoding="utf-8")
    (proj_dir / "main.bbl").write_text(
        "\\begin{thebibliography}{1}\\end{thebibliography}\n",
        encoding="utf-8",
    )

    assert detect_main_tex(proj_dir) == "main.tex"

    proj = load_latex_project(proj_dir)
    assert proj.main_tex == "main.tex"
    assert proj.document_class == "article"
    assert proj.document_class_options == ["10pt", "twocolumn"]
    expected_files = {"main.tex", "sections/intro.tex", "sections/method.tex"}
    assert set(proj.source_files.keys()) == expected_files
    assert "refs.bib" in proj.bib_files
    assert "main.bbl" in proj.bbl_files
    assert len(proj.include_edges) == 3

    # Escaped \% must NOT be treated as a comment
    stripped = strip_latex_comments("Accuracy is 95\\% today % real comment\nNext line")
    assert "95\\%" in stripped
    assert "real comment" not in stripped


def test_arxiv_html_url_and_cp1252_decoding(tmp_path: Path) -> None:
    """Modern arXiv /html/ URLs parse cleanly and CP1252 quotes decode without C1 control chars."""
    assert parse_arxiv_id("https://arxiv.org/html/2305.12345v1") == "2305.12345v1"
    assert is_arxiv_reference("https://arxiv.org/html/2305.12345v1") is True

    proj_dir = tmp_path / "cp1252_proj"
    proj_dir.mkdir()
    (proj_dir / "main.tex").write_bytes(
        b"\\documentclass{article}\n\\begin{document}\n"
        b"We study \x93smart quotes\x94 \x97 now.\n"
        b"\\end{document}\n"
    )
    proj = load_latex_project(proj_dir)
    sf = proj.source_files["main.tex"]
    assert sf.encoding == "cp1252"
    assert "\u201csmart quotes\u201d \u2014 now." in sf.content
    assert "\x93" not in sf.content


async def test_download_arxiv_pdf_validation_export_fallback_and_errors(tmp_path: Path) -> None:
    """download_arxiv_pdf validates %PDF- & readability, falls back to export, rejects junk."""
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text((72, 90), "Official arXiv PDF Sentinel", fontsize=14)
    valid_pdf_bytes = doc.tobytes()
    doc.close()

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://arxiv.org/pdf/2305.12345.pdf":
            return httpx.Response(200, content=valid_pdf_bytes)
        if url == "https://arxiv.org/pdf/2305.77777.pdf":
            return httpx.Response(
                302, headers={"Location": "https://arxiv.org/pdf/2305.77777"}
            )
        if url == "https://arxiv.org/pdf/2305.77777":
            return httpx.Response(200, content=valid_pdf_bytes)
        if url == "https://arxiv.org/pdf/cs/0601001.pdf":
            # Primary returns HTML captcha; secondary export.arxiv.org succeeds!
            return httpx.Response(200, content=b"<!DOCTYPE html><html>Captcha</html>")
        if url == "https://export.arxiv.org/pdf/cs/0601001.pdf":
            return httpx.Response(200, content=valid_pdf_bytes)
        if "2305.99991" in url:
            # Truncated/corrupt PDF with %PDF- magic header must be rejected!
            return httpx.Response(200, content=b"%PDF-1.7\ncorrupted-truncated-stream")
        if "2305.99992" in url:
            return httpx.Response(200, content=b"<html><body>Rate limited</body></html>")
        return httpx.Response(404, content=b"Not Found")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        # 1. Explicit target file path
        out_exact = tmp_path / "dl" / "2305.12345_original.pdf"
        saved = await download_arxiv_pdf("2305.12345", out_exact, client=client)
        assert saved == out_exact
        assert saved.is_file()
        assert saved.read_bytes().startswith(b"%PDF-")

        # 2. Directory target + legacy ID + automatic fallback from HTML to export.arxiv.org
        dl_dir = tmp_path / "dl_dir"
        dl_dir.mkdir()
        saved_legacy = await download_arxiv_pdf(
            "https://arxiv.org/abs/cs/0601001", dl_dir, client=client
        )
        assert saved_legacy == dl_dir / "cs_0601001_original.pdf"
        assert saved_legacy.is_file()

        # 3. Corrupt truncated PDF rejected without leaving destination file behind
        bad_corrupt = tmp_path / "dl" / "corrupt_original.pdf"
        with pytest.raises(ArxivSourceError, match="Invalid or non-PDF"):
            await download_arxiv_pdf("2305.99991", bad_corrupt, client=client)
        assert not bad_corrupt.exists()

        # 4. HTML response rejected
        with pytest.raises(ArxivSourceError, match="Invalid or non-PDF"):
            await download_arxiv_pdf("2305.99992", tmp_path / "dl" / "html.pdf", client=client)

        # 5. 404 rejected
        with pytest.raises(ArxivSourceError, match="404"):
            await download_arxiv_pdf("2305.00000", tmp_path / "dl" / "404.pdf", client=client)

        # 6. 302 redirect followed cleanly even on a default AsyncClient(follow_redirects=False)
        out_redir = tmp_path / "dl" / "2305.77777_original.pdf"
        saved_redir = await download_arxiv_pdf("2305.77777", out_redir, client=client)
        assert saved_redir == out_redir
        assert saved_redir.is_file()
        assert saved_redir.read_bytes().startswith(b"%PDF-")
