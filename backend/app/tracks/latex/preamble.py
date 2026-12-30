"""Multi-language and bilingual preamble injection for Track A (TeX Live 2026 XeLaTeX / LuaLaTeX).

Handles:
- Document class & existing package detection (acmart, IEEEtran, NeurIPS, ICLR, ACL, article, etc.)
- Non-destructive sanitization of pdfTeX-only directives (e.g. ``\\pdfoutput=1``, ``cmap``,
  ``mmap``, ``[utf8x]{inputenc}``) on the build copy without altering line counts
- Dynamic probing of local Windows & TeX Live fonts (SimSun/SimHei/KaiTi, Fandol, HaranoAji,
  Malgun Gothic/UnBatang, Times New Roman/Georgia)
- Conflict-free package injection:
  * ``zh``: ``xeCJK`` (or ``ctex`` when requested on compatible classes) under XeLaTeX;
    ``luatexja-fontspec`` under LuaLaTeX
  * ``ja``: ``luatexja-fontspec`` under LuaLaTeX; ``xeCJK`` + Japanese font under XeLaTeX
  * ``ko``: ``kotex`` / ``xeCJK`` + Korean font (Malgun Gothic / UnBatang)
  * ``ru`` / European: ``fontspec`` + ``polyglossia`` (skipped if ``babel`` is already loaded)
- Safe bilingual presentation macros (``\\ptBilingualBlock``, ``\\ptBilingualInline``) with
  clash-free ``xcolor`` loading and native pagination (zero box overflow).
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, Field

from app.languages import normalize_lang_code

from .loader import strip_latex_comments


def discover_texlive_bin_dirs(explicit: str | Path | None = None) -> list[Path]:
    """Auto-discover candidate TeX Live / MiKTeX binary directories across Windows & POSIX.

    Order:
    1. Explicit caller path
    2. `PAPER_TRANSLATOR_TEXLIVE_BIN` / `TEXLIVE_BIN` environment variables
    3. Directories containing `xelatex` / `latexmk` / `lualatex` / `kpsewhich` on PATH
    4. Standard TeX Live (`~/texlive/<year>/bin/windows`, `C:/texlive/<year>/bin/windows`, ...)
       and MiKTeX installation directories (newest year first)
    """
    seen: set[str] = set()
    dirs: list[Path] = []

    def _add(p: Path | None) -> None:
        if p is None:
            return
        try:
            if not p.is_dir():
                return
            key = os.path.normcase(str(p.resolve()))
        except OSError:
            return
        if key not in seen:
            seen.add(key)
            dirs.append(p)

    if explicit is not None:
        _add(Path(explicit))

    for env_key in ("PAPER_TRANSLATOR_TEXLIVE_BIN", "TEXLIVE_BIN"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            _add(Path(raw))

    for tool in ("xelatex", "latexmk", "lualatex", "kpsewhich"):
        found = shutil.which(tool)
        if found:
            _add(Path(found).parent)

    if os.name == "nt":
        tl_roots = [Path.home() / "texlive", Path(r"C:\texlive"), Path(r"D:\texlive")]
        for root in tl_roots:
            if not root.is_dir():
                continue
            try:
                year_dirs = sorted(
                    (p for p in root.iterdir() if p.is_dir()),
                    key=lambda p: p.name,
                    reverse=True,
                )
            except OSError:
                continue
            for yd in year_dirs:
                for sub in ("windows", "win32"):
                    _add(yd / "bin" / sub)
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        prog_files = (os.environ.get("PROGRAMFILES") or r"C:\Program Files").strip()
        if local_app:
            _add(Path(local_app) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64")
        if prog_files:
            _add(Path(prog_files) / "MiKTeX" / "miktex" / "bin" / "x64")
    else:
        for root in (Path.home() / "texlive", Path("/usr/local/texlive")):
            if not root.is_dir():
                continue
            try:
                year_dirs = sorted(
                    (p for p in root.iterdir() if p.is_dir()),
                    key=lambda p: p.name,
                    reverse=True,
                )
            except OSError:
                continue
            for yd in year_dirs:
                bin_parent = yd / "bin"
                if bin_parent.is_dir():
                    try:
                        for sub in sorted(bin_parent.iterdir()):
                            _add(sub)
                    except OSError:
                        continue

    return dirs


def discover_texlive_bin(explicit: str | Path | None = None) -> Path | None:
    """Return the highest-priority discovered TeX Live binary directory, or None."""
    dirs = discover_texlive_bin_dirs(explicit)
    return dirs[0] if dirs else None


DEFAULT_TEXLIVE_BIN: Path | None = discover_texlive_bin()
WINDOWS_FONTS_DIR = Path(os.environ.get("WINDIR") or r"C:\Windows") / "Fonts"

_BEGIN_DOC_RE = re.compile(r"\\begin\s*\{\s*document\s*\}")
_DOC_CLASS_RE = re.compile(r"\\documentclass(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}", re.DOTALL)
_USEPKG_RE = re.compile(
    r"\\(?:usepackage|RequirePackage)(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}",
    re.DOTALL,
)
_PDFOUTPUT_RE = re.compile(r"(?<!\\)\\pdfoutput\s*=\s*\d+")
_PKG_CALL_RE = re.compile(
    r"\\(?P<cmd>usepackage|RequirePackage)(?P<opt>\s*\[[^\]]*\])?\s*\{(?P<pkgs>[^}]*)\}"
)
_PDFTEX_ONLY_PKGS: frozenset[str] = frozenset(
    {"cmap", "mmap", "CJKutf8", "CJK", "fontenc", "inputenc"}
)
_PX_DIMEN_RE = re.compile(
    r"(?:(?:width|height|totalheight|depth|trim|left|right|top|bottom)\s*=\s*"
    r"|\\(?:vspace|hspace|vskip|hskip|kern|raisebox|setlength|addtolength)\*?\s*(?:\{[^}]*\}\s*)?\{?\s*)"
    r"[+-]?\d+(?:\.\d+)?\s*px\b",
    re.IGNORECASE,
)

_CONFERENCE_CLASSES_NO_CTEX: frozenset[str] = frozenset(
    {
        "acmart",
        "IEEEtran",
        "ieeetran",
        "revtex4-1",
        "revtex4-2",
        "svjour3",
        "llncs",
        "beamer",
        "elsarticle",
        "lipics-v2021",
        "sn-jnl",
        "aaai24",
        "aaai25",
    }
)

_POLYGLOSSIA_LANG_MAP: dict[str, str] = {
    "ru": "russian",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
    "pl": "polish",
    "uk": "ukrainian",
    "sv": "swedish",
    "el": "greek",
    "ar": "arabic",
    "tr": "turkish",
    "cs": "czech",
    "vi": "vietnamese",
}

_CYRILLIC_LANGS: frozenset[str] = frozenset({"ru", "uk", "bg", "sr", "mk"})


class PreambleInfo(BaseModel):
    """Detected metadata and package usage in a LaTeX main file's preamble."""

    document_class: str | None = None
    class_options: list[str] = Field(default_factory=list)
    packages: list[str] = Field(default_factory=list)
    has_pdfoutput: bool = False
    has_fontspec: bool = False
    has_xecjk: bool = False
    has_ctex: bool = False
    has_luatexja: bool = False
    has_kotex: bool = False
    has_babel: bool = False
    has_polyglossia: bool = False
    has_xcolor: bool = False
    has_hyperref: bool = False
    has_microtype: bool = False
    has_fontenc: bool = False


class PreambleInjectionResult(BaseModel):
    """Result of injecting multi-language & bilingual macros into a main ``.tex`` file."""

    content: str
    engine: str
    info: PreambleInfo
    packages_injected: list[str] = Field(default_factory=list)
    sanitized_directives: list[str] = Field(default_factory=list)
    line_delta_before_body: int = 0
    injection_snippet: str = ""


def _find_kpsewhich() -> str | None:
    exe_names = ("kpsewhich.exe", "kpsewhich") if os.name == "nt" else ("kpsewhich",)
    for base in discover_texlive_bin_dirs():
        for nm in exe_names:
            candidate = base / nm
            if candidate.is_file():
                return str(candidate)
    return shutil.which("kpsewhich")


@functools.lru_cache(maxsize=64)
def _kpse_exists(filename: str) -> bool:
    kpse = _find_kpsewhich()
    if not kpse:
        return False
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [kpse, filename],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
            creationflags=creationflags,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


@functools.lru_cache(maxsize=32)
def _win_font_exists(filename: str) -> bool:
    if os.name != "nt":
        return False
    return (WINDOWS_FONTS_DIR / filename).is_file()


def _select_zh_font_spec() -> tuple[str, str, str, str]:
    """Return ``(main_font, bold_font, italic_font, sans_font)`` for Chinese."""
    if _win_font_exists("simsun.ttc") and _win_font_exists("simhei.ttf"):
        italic = "KaiTi" if _win_font_exists("simkai.ttf") else "SimSun"
        sans = "Microsoft YaHei" if _win_font_exists("msyh.ttc") else "SimHei"
        return ("SimSun", "SimHei", italic, sans)
    if _kpse_exists("FandolSong-Regular.otf"):
        bold = (
            "FandolHei-Regular.otf"
            if _kpse_exists("FandolHei-Regular.otf")
            else "FandolSong-Regular.otf"
        )
        italic = (
            "FandolKai-Regular.otf"
            if _kpse_exists("FandolKai-Regular.otf")
            else "FandolSong-Regular.otf"
        )
        return ("FandolSong-Regular.otf", bold, italic, bold)
    return ("Noto Serif CJK SC", "Noto Sans CJK SC", "Noto Serif CJK SC", "Noto Sans CJK SC")


def _select_ja_font_spec() -> tuple[str, str]:
    """Return ``(main_font, bold_font)`` for Japanese."""
    if _kpse_exists("HaranoAjiMincho-Regular.otf"):
        bold = (
            "HaranoAjiGothic-Regular.otf"
            if _kpse_exists("HaranoAjiGothic-Regular.otf")
            else "HaranoAjiMincho-Regular.otf"
        )
        return ("HaranoAjiMincho-Regular.otf", bold)
    if _win_font_exists("YuGothR.ttc"):
        return ("Yu Gothic", "Yu Gothic Bold" if _win_font_exists("YuGothB.ttc") else "Yu Gothic")
    return ("IPAexMincho", "IPAexGothic")


def _select_ko_font_spec() -> tuple[str, str]:
    """Return ``(main_font, bold_font)`` for Korean."""
    if _win_font_exists("malgun.ttf"):
        bold = "Malgun Gothic Bold" if _win_font_exists("malgunbd.ttf") else "Malgun Gothic"
        return ("Malgun Gothic", bold)
    if _kpse_exists("UnBatang.ttf"):
        bold = "UnDotum.ttf" if _kpse_exists("UnDotum.ttf") else "UnBatang.ttf"
        return ("UnBatang.ttf", bold)
    return ("Noto Serif CJK KR", "Noto Sans CJK KR")


def _select_cyrillic_latin_font() -> str | None:
    if _win_font_exists("times.ttf"):
        return "Times New Roman"
    if _win_font_exists("georgia.ttf"):
        return "Georgia"
    if _kpse_exists("cmunrm.otf"):
        return "cmunrm.otf"
    return None


def analyze_preamble(main_tex_content: str) -> PreambleInfo:
    """Inspect a main ``.tex`` preamble for document class, packages, and pdfTeX directives."""
    cleaned = strip_latex_comments(main_tex_content)
    m_doc = _BEGIN_DOC_RE.search(cleaned)
    preamble = cleaned[: m_doc.start()] if m_doc else cleaned

    doc_class: str | None = None
    class_opts: list[str] = []
    m_cls = _DOC_CLASS_RE.search(preamble)
    if m_cls:
        class_opts = [o.strip() for o in (m_cls.group(1) or "").split(",") if o.strip()]
        doc_class = m_cls.group(2).strip()

    pkgs: list[str] = []
    seen_pkgs: set[str] = set()
    for m_pkg in _USEPKG_RE.finditer(preamble):
        for raw_name in m_pkg.group(2).split(","):
            name = raw_name.strip()
            if name and name not in seen_pkgs:
                seen_pkgs.add(name)
                pkgs.append(name)

    # acmart automatically loads fontspec, xcolor, hyperref under XeTeX/LuaTeX
    is_acmart = (doc_class or "").lower() == "acmart"
    has_fontspec = "fontspec" in seen_pkgs or is_acmart
    has_xcolor = "xcolor" in seen_pkgs or is_acmart
    has_hyperref = "hyperref" in seen_pkgs or is_acmart

    return PreambleInfo(
        document_class=doc_class,
        class_options=class_opts,
        packages=pkgs,
        has_pdfoutput=bool(_PDFOUTPUT_RE.search(preamble)),
        has_fontspec=has_fontspec,
        has_xecjk="xeCJK" in seen_pkgs,
        has_ctex="ctex" in seen_pkgs or (doc_class or "").startswith("ctex"),
        has_luatexja="luatexja" in seen_pkgs or "luatexja-fontspec" in seen_pkgs,
        has_kotex="kotex" in seen_pkgs or "xetexko" in seen_pkgs or "luatexko" in seen_pkgs,
        has_babel="babel" in seen_pkgs,
        has_polyglossia="polyglossia" in seen_pkgs,
        has_xcolor=has_xcolor,
        has_hyperref=has_hyperref,
        has_microtype="microtype" in seen_pkgs,
        has_fontenc="fontenc" in seen_pkgs,
    )


def has_pdftex_px_units(texts: Iterable[str]) -> bool:
    """Return True if any source text uses ``px`` length units unsupported by XeTeX."""
    for txt in texts:
        cleaned = strip_latex_comments(txt)
        if _PX_DIMEN_RE.search(cleaned):
            return True
    return False


def choose_preferred_engine(
    info: PreambleInfo,
    *,
    target_lang: str,
    source_lang: str = "en",
    bilingual: bool = False,
    project_texts: Iterable[str] | None = None,
) -> str:
    """Choose the best TeX Live 2026 Unicode engine (``xelatex`` or ``lualatex``)."""
    tgt = normalize_lang_code(target_lang, allow_auto=False)
    src = normalize_lang_code(source_lang, allow_auto=True)
    if info.has_luatexja:
        return "lualatex"
    if project_texts is not None and has_pdftex_px_units(project_texts):
        return "lualatex"
    active_cjk = ({tgt} | ({src} if bilingual else set())) & {"zh", "ja", "ko"}
    if len(active_cjk) > 1:
        # xeCJK AutoFallBack natively handles multi-script CJK (zh+ko, ja+ko, zh+ja)
        return "xelatex"
    if tgt == "ja" and _kpse_exists("luatexja.sty"):
        return "lualatex"
    return "xelatex"


def _sanitize_preamble_line(line: str, sanitized_log: list[str]) -> str:
    """Guard pdfTeX-only directives on the same line (preserving exact line numbering)."""
    # Split off trailing comment so we never alter commented-out lines
    bs_count = 0
    comment_pos: int | None = None
    for idx, ch in enumerate(line):
        if ch == "\\":
            bs_count += 1
        elif ch == "%" and (bs_count % 2 == 0):
            comment_pos = idx
            break
        else:
            bs_count = 0

    code = line if comment_pos is None else line[:comment_pos]
    comment = "" if comment_pos is None else line[comment_pos:]

    def _guard_pdfoutput(m: re.Match[str]) -> str:
        sanitized_log.append(m.group(0).strip())
        return (
            r"\ifdefined\pdfoutput\ifx\XeTeXrevision\undefined"
            r"\ifx\directlua\undefined" + m.group(0) + r"\fi\fi\fi"
        )

    def _guard_pkg_call(m: re.Match[str]) -> str:
        cmd = m.group("cmd")
        opt = m.group("opt") or ""
        raw_pkgs = [p.strip() for p in m.group("pkgs").split(",") if p.strip()]
        if not raw_pkgs:
            return m.group(0)
        pdftex_pkgs = [p for p in raw_pkgs if p in _PDFTEX_ONLY_PKGS]
        if not pdftex_pkgs:
            return m.group(0)
        safe_pkgs = [p for p in raw_pkgs if p not in _PDFTEX_ONLY_PKGS]
        guarded_call = f"\\{cmd}{opt}{{{','.join(pdftex_pkgs)}}}"
        sanitized_log.append(guarded_call)
        guarded_part = (
            r"\ifx\XeTeXrevision\undefined\ifx\directlua\undefined"
            + guarded_call
            + r"\fi\fi"
        )
        if not safe_pkgs:
            return guarded_part
        # Preserve non-pdfTeX packages in the same comma list (e.g. \usepackage{amsmath,inputenc})
        safe_call = f"\\{cmd}{{{','.join(safe_pkgs)}}}"
        return f"{safe_call}{guarded_part}"

    new_code = _PDFOUTPUT_RE.sub(_guard_pdfoutput, code)
    new_code = _PKG_CALL_RE.sub(_guard_pkg_call, new_code)
    return new_code + comment


def sanitize_preamble_directives(preamble: str) -> tuple[str, list[str]]:
    """Guard pdfTeX-only directives line-by-line (preserving exact line counts)."""
    sanitized: list[str] = []
    out_lines = [
        _sanitize_preamble_line(ln, sanitized)
        for ln in preamble.splitlines(keepends=True)
    ]
    return "".join(out_lines), sanitized


_sanitize_preamble = sanitize_preamble_directives


def _needs_language_support(lang: str) -> set[str]:
    code = normalize_lang_code(lang, allow_auto=True)
    return set() if code in {"", "auto"} else {code}


def _cjk_fonts_for_lang(lang: str) -> tuple[str, str, str, str]:
    """Return ``(main_font, bold_font, italic_font, sans_font)`` for ``zh``/``ja``/``ko``."""
    if lang == "zh":
        return _select_zh_font_spec()
    if lang == "ja":
        ja_m, ja_b = _select_ja_font_spec()
        return (ja_m, ja_b, ja_m, ja_b)
    ko_m, ko_b = _select_ko_font_spec()
    return (ko_m, ko_b, ko_m, ko_b)


def inject_multilang_preamble(
    main_tex_content: str,
    *,
    target_lang: str = "zh",
    source_lang: str = "en",
    engine: str | None = None,
    bilingual: bool = False,
    prefer_ctex: bool = False,
    cjk_density_compensation: bool = True,
    project_texts: Iterable[str] | None = None,
) -> PreambleInjectionResult:
    """Inject Unicode/CJK/European typesetting packages and optional bilingual macros.

    Always inserts right before ``\\begin{document}`` and reports ``line_delta_before_body``
    so downstream line mapping and compiler self-healing stay exact.
    """
    info = analyze_preamble(main_tex_content)
    tgt = normalize_lang_code(target_lang, allow_auto=False)
    src = normalize_lang_code(source_lang, allow_auto=True)
    chosen_engine = engine or choose_preferred_engine(
        info,
        target_lang=tgt,
        source_lang=src,
        bilingual=bilingual,
        project_texts=project_texts,
    )

    cleaned = strip_latex_comments(main_tex_content)
    m_begin = _BEGIN_DOC_RE.search(cleaned)
    if m_begin is None:
        return PreambleInjectionResult(
            content=main_tex_content,
            engine=chosen_engine,
            info=info,
        )

    begin_pos = m_begin.start()
    raw_preamble = main_tex_content[:begin_pos]
    body_and_after = main_tex_content[begin_pos:]

    sanitized_preamble, sanitized_directives = _sanitize_preamble(raw_preamble)

    active_langs = _needs_language_support(tgt)
    if bilingual:
        active_langs |= _needs_language_support(src)

    snippet_lines: list[str] = [
        "% --- [PaperTranslator v2 Track A] Multi-language preamble injection ---"
    ]
    injected_pkgs: list[str] = []
    doc_cls_lower = (info.document_class or "").lower()
    can_use_ctex = (
        prefer_ctex
        and doc_cls_lower not in {c.lower() for c in _CONFERENCE_CLASSES_NO_CTEX}
        and not info.has_ctex
        and not info.has_xecjk
        and not info.has_luatexja
    )

    cjk_langs = active_langs & {"zh", "ja", "ko"}
    loaded_fontspec_via_cjk = False

    if len(cjk_langs) > 1:
        # Composable multi-CJK bilingual support (e.g. zh<->ko, ja<->ko, zh<->ja)
        primary_cjk = (
            tgt if tgt in cjk_langs else ("zh" if "zh" in cjk_langs else "ja")
        )
        # Prefer Han/Kana as main CJK font and Hangul/other as fallback so Han glyphs stay crisp
        if primary_cjk == "ko" and ("zh" in cjk_langs or "ja" in cjk_langs):
            main_cjk_lang = "zh" if "zh" in cjk_langs else "ja"
        else:
            main_cjk_lang = primary_cjk
        fallback_cjk_langs = [
            lang
            for lang in ("ko", "ja", "zh")
            if lang in cjk_langs and lang != main_cjk_lang
        ]

        main_f, bold_f, italic_f, sans_f = _cjk_fonts_for_lang(main_cjk_lang)
        fb_main, fb_bold, _, fb_sans = _cjk_fonts_for_lang(fallback_cjk_langs[0])

        if chosen_engine == "lualatex":
            if not info.has_luatexja:
                snippet_lines.append(r"\usepackage{luatexja-fontspec}")
                injected_pkgs.append("luatexja-fontspec")
            loaded_fontspec_via_cjk = True
            snippet_lines.append(
                rf"\setmainjfont{{{main_f}}}[BoldFont={{{bold_f}}},ItalicFont={{{italic_f}}},AutoFakeBold=2.0,AutoFakeSlant=0.2]"
            )
            snippet_lines.append(rf"\setsansjfont{{{sans_f}}}[AutoFakeBold=2.0]")
            if "ko" in cjk_langs and not info.has_kotex and _kpse_exists("kotex.sty"):
                snippet_lines.append(r"\usepackage{kotex}")
                injected_pkgs.append("kotex")
                ko_m, ko_b = _select_ko_font_spec()
                snippet_lines.append(
                    rf"\setmainhangulfont{{{ko_m}}}[BoldFont={{{ko_b}}},AutoFakeBold=2.0]"
                )
        else:
            if not info.has_xecjk and not info.has_ctex:
                snippet_lines.append(r"\usepackage{xeCJK}")
                injected_pkgs.append("xeCJK")
            loaded_fontspec_via_cjk = True
            snippet_lines.append(r"\xeCJKsetup{CJKspace=true,AutoFallBack=true}")
            snippet_lines.append(
                rf"\setCJKmainfont{{{main_f}}}[BoldFont={{{bold_f}}},ItalicFont={{{italic_f}}},AutoFakeBold=2.0,AutoFakeSlant=0.2]"
            )
            snippet_lines.append(
                rf"\setCJKfallbackfamilyfont{{\CJKrmdefault}}{{{fb_main}}}[BoldFont={{{fb_bold}}},AutoFakeBold=2.0]"
            )
            snippet_lines.append(rf"\setCJKsansfont{{{sans_f}}}[AutoFakeBold=2.0]")
            snippet_lines.append(
                rf"\setCJKfallbackfamilyfont{{\CJKsfdefault}}{{{fb_sans}}}[AutoFakeBold=2.0]"
            )
            snippet_lines.append(rf"\setCJKmonofont{{{sans_f}}}[AutoFakeBold=2.0]")

    elif "zh" in cjk_langs:
        main_f, bold_f, italic_f, sans_f = _select_zh_font_spec()
        if chosen_engine == "lualatex":
            if not info.has_luatexja:
                snippet_lines.append(r"\usepackage{luatexja-fontspec}")
                injected_pkgs.append("luatexja-fontspec")
            loaded_fontspec_via_cjk = True
            snippet_lines.append(
                rf"\setmainjfont{{{main_f}}}[BoldFont={{{bold_f}}},ItalicFont={{{italic_f}}},AutoFakeBold=2.0,AutoFakeSlant=0.2]"
            )
            snippet_lines.append(rf"\setsansjfont{{{sans_f}}}[AutoFakeBold=2.0]")
        else:
            if can_use_ctex:
                fontset = "windows" if _win_font_exists("simsun.ttc") else "fandol"
                snippet_lines.append(
                    rf"\usepackage[heading=false,scheme=plain,fontset={fontset}]{{ctex}}"
                )
                injected_pkgs.append("ctex")
            else:
                if not info.has_xecjk and not info.has_ctex:
                    snippet_lines.append(r"\usepackage{xeCJK}")
                    injected_pkgs.append("xeCJK")
                snippet_lines.append(r"\xeCJKsetup{CJKspace=true}")
                snippet_lines.append(
                    rf"\setCJKmainfont{{{main_f}}}[BoldFont={{{bold_f}}},ItalicFont={{{italic_f}}},AutoFakeBold=2.0,AutoFakeSlant=0.2]"
                )
                snippet_lines.append(rf"\setCJKsansfont{{{sans_f}}}[AutoFakeBold=2.0]")
                snippet_lines.append(rf"\setCJKmonofont{{{sans_f}}}[AutoFakeBold=2.0]")
            loaded_fontspec_via_cjk = True

    elif "ja" in cjk_langs:
        ja_main, ja_bold = _select_ja_font_spec()
        if chosen_engine == "lualatex":
            if not info.has_luatexja:
                snippet_lines.append(r"\usepackage{luatexja-fontspec}")
                injected_pkgs.append("luatexja-fontspec")
            snippet_lines.append(
                rf"\setmainjfont{{{ja_main}}}[BoldFont={{{ja_bold}}},AutoFakeBold=2.0]"
            )
            snippet_lines.append(rf"\setsansjfont{{{ja_bold}}}[AutoFakeBold=2.0]")
        else:
            if not info.has_xecjk and not info.has_ctex:
                snippet_lines.append(r"\usepackage{xeCJK}")
                injected_pkgs.append("xeCJK")
            snippet_lines.append(
                rf"\setCJKmainfont{{{ja_main}}}[BoldFont={{{ja_bold}}},AutoFakeBold=2.0]"
            )
            snippet_lines.append(rf"\setCJKsansfont{{{ja_bold}}}[AutoFakeBold=2.0]")
        loaded_fontspec_via_cjk = True

    elif "ko" in cjk_langs:
        ko_main, ko_bold = _select_ko_font_spec()
        if not info.has_kotex and _kpse_exists("kotex.sty"):
            snippet_lines.append(r"\usepackage{kotex}")
            injected_pkgs.append("kotex")
            snippet_lines.append(
                rf"\setmainhangulfont{{{ko_main}}}[BoldFont={{{ko_bold}}},AutoFakeBold=2.0]"
            )
        elif chosen_engine == "lualatex":
            if not info.has_luatexja:
                snippet_lines.append(r"\usepackage{luatexja-fontspec}")
                injected_pkgs.append("luatexja-fontspec")
            snippet_lines.append(
                rf"\setmainjfont{{{ko_main}}}[BoldFont={{{ko_bold}}},AutoFakeBold=2.0]"
            )
        else:
            if not info.has_xecjk and not info.has_ctex:
                snippet_lines.append(r"\usepackage{xeCJK}")
                injected_pkgs.append("xeCJK")
            snippet_lines.append(
                rf"\setCJKmainfont{{{ko_main}}}[BoldFont={{{ko_bold}}},AutoFakeBold=2.0]"
            )
        loaded_fontspec_via_cjk = True

    # Independent Cyrillic / European script support (works alongside CJK in bilingual mode!)
    cyrillic_active = bool(active_langs & _CYRILLIC_LANGS)
    poly_lang = _POLYGLOSSIA_LANG_MAP.get(tgt) or next(
        (
            _POLYGLOSSIA_LANG_MAP[lang]
            for lang in sorted(active_langs)
            if lang in _POLYGLOSSIA_LANG_MAP
        ),
        None,
    )
    if cyrillic_active or (not cjk_langs and poly_lang is not None):
        if not info.has_fontspec and not loaded_fontspec_via_cjk:
            snippet_lines.append(r"\usepackage{fontspec}")
            injected_pkgs.append("fontspec")
        if cyrillic_active:
            cyr_font = _select_cyrillic_latin_font()
            if cyr_font:
                snippet_lines.append(rf"\setmainfont{{{cyr_font}}}")
        if (
            not cjk_langs
            and poly_lang is not None
            and not info.has_babel
            and not info.has_polyglossia
            and _kpse_exists("polyglossia.sty")
        ):
            snippet_lines.append(r"\usepackage{polyglossia}")
            snippet_lines.append(rf"\setotherlanguage{{{poly_lang}}}")
            injected_pkgs.append("polyglossia")

    # Gentle CJK reading-density compensation for non-bilingual non-CJK -> CJK builds:
    # Chinese/Japanese/Korean prose packs ~25-35% more meaning per line than English, which both
    # makes dense English \baselineskip feel cramped and causes translated pages to drift ahead
    # of the original PDF. Applying a conservative 1.14 line spread (only when the class/template
    # leaves \baselinestretch at standard ~1.0) improves CJK legibility and narrows page drift
    # without widening tables or breaking float placement.
    if (
        cjk_density_compensation
        and not bilingual
        and tgt in {"zh", "ja", "ko"}
        and src not in {"zh", "ja", "ko"}
    ):
        snippet_lines.extend(
            [
                r"\makeatletter",
                r"\AtBeginDocument{%",
                r"  \ifx\baselinestretch\@empty",
                r"    \linespread{1.14}\selectfont",
                r"  \else",
                r"    \ifdim\baselinestretch\p@<1.06\p@",
                r"      \linespread{1.14}\selectfont",
                r"    \fi",
                r"  \fi",
                r"}",
                r"\makeatother",
            ]
        )
        injected_pkgs.append("pt-cjk-density-spread")

    # Safe automatic overflow guard for translated/bilingual tables:
    # renders at 100% native size when the table fits within \linewidth, and smoothly scales
    # down ONLY when wider than \linewidth so tables never smash into adjacent columns/margins.
    snippet_lines.extend(
        [
            r"\makeatletter",
            r"\@ifpackageloaded{graphicx}{}{\@ifpackageloaded{graphics}{}{\RequirePackage{graphicx}}}",
            r"\@ifundefined{pt@fitbox}{\newsavebox{\pt@fitbox}}{}",
            r"\providecommand{\ptFitBox}[1]{%",
            r"  \sbox{\pt@fitbox}{#1}%",
            r"  \ifdim\wd\pt@fitbox>\dimexpr\linewidth+0.5pt\relax",
            r"    \resizebox{\linewidth}{!}{\usebox{\pt@fitbox}}%",
            r"  \else",
            r"    \usebox{\pt@fitbox}%",
            r"  \fi",
            r"}",
            r"\makeatother",
        ]
    )

    if bilingual:
        snippet_lines.extend(
            [
                r"\makeatletter",
                r"\@ifpackageloaded{xcolor}{}{\RequirePackage{xcolor}}",
                r"\makeatother",
                r"\definecolor{ptBilingualText}{HTML}{1B3B5F}",
                r"\providecommand{\texorpdfstring}[2]{#1}",
                r"\newcommand{\ptBilingualBlock}[1]{%",
                r"  \ifhmode\par\fi\nopagebreak[1]\smallskip%",
                r"  \noindent{\color{ptBilingualText}\small #1}%",
                r"}",
                r"\newcommand{\ptBilingualInline}[1]{{\color{ptBilingualText}#1}}",
                r"\newcommand{\ptBilingualCell}[2]{%",
                r"  \shortstack[l]{#1\\{\color{ptBilingualText}\scriptsize #2}}%",
                r"}",
            ]
        )
        injected_pkgs.append("pt-bilingual-macros")

    snippet_lines.append("% --- [PaperTranslator v2 Track A] End injection ---")

    # Ensure injection starts on a clean new line and ends with a newline before \begin{document}
    prefix_nl = "" if (not sanitized_preamble or sanitized_preamble.endswith("\n")) else "\n"
    injection_block = prefix_nl + "\n".join(snippet_lines) + "\n"
    line_delta = injection_block.count("\n")

    new_content = sanitized_preamble + injection_block + body_and_after
    return PreambleInjectionResult(
        content=new_content,
        engine=chosen_engine,
        info=info,
        packages_injected=injected_pkgs,
        sanitized_directives=sanitized_directives,
        line_delta_before_body=line_delta,
        injection_snippet=injection_block,
    )
