"""HarfBuzz (uharfbuzz) + fontTools multi-script shaping and static font fallback engine.

Guards v1 regressions:
- #4: 100% same-source measurement and PDF glyph rendering (identical font face/bytes
  shared between HarfBuzz advance measurement and PyMuPDF page embedding).
- #5: Strictly static fonts only — rejects variable fonts (`*-VF.ttf` or fonts containing
  an OpenType `fvar` table) so PyMuPDF never falls back to Thin(100)/ExtraLight(200).
- #7: Complete script-aware fallback chains covering CJK-SC, Japanese (Kana/Kanji),
  Korean (Hangul), Latin, Cyrillic, Greek, Monospace, and Math/Symbols with zero tofu.
"""

from __future__ import annotations

import contextlib
import io
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import uharfbuzz as hb
from fontTools.ttLib import TTFont

from app.config import discover_legacy_repo_root
from app.ir.models import TextStyle
from app.languages import normalize_lang_code
from app.runtime_paths import default_font_cache_dir, default_font_dir

DEFAULT_LOCAL_FONT_DIR = default_font_dir()
DEFAULT_FONT_CACHE_DIR = default_font_cache_dir()
WINDOWS_FONT_DIR = Path(os.environ.get("WINDIR") or r"C:\Windows") / "Fonts"
_UNSET: object = object()


def discover_legacy_font_dir() -> Path | None:
    """Locate optional read-only legacy v1 static font directory, or None if absent."""
    legacy_root = discover_legacy_repo_root()
    if legacy_root is not None:
        cand = legacy_root / "app" / "fonts"
        if cand.is_dir():
            return cand
    return None


DEFAULT_LEGACY_FONT_DIR: Path | None = discover_legacy_font_dir()

# CJK / Kana / Hangul / Cyrillic / Latin / Math range helpers
_WHITESPACE_ONLY = frozenset({" ", "\t", "\u00a0", "\u2002", "\u2003", "\u2009", "\u3000"})


def is_variable_font_file(path: Path, font_number: int = 0) -> bool:
    """Return True if `path` is a variable font (by filename suffix or `fvar` table, #5)."""
    name_low = path.name.lower()
    if "-vf." in name_low or "_vf." in name_low or "variable" in name_low:
        return True
    try:
        with TTFont(str(path), fontNumber=font_number, lazy=True) as tt:
            return "fvar" in tt
    except Exception:
        return True


def _extract_cmap_and_face_bytes(
    path: Path,
    font_number: int = 0,
    override_bytes: bytes | None = None,
) -> tuple[frozenset[int], bytes, int]:
    """Load Unicode cmap, HarfBuzz face bytes, and font index for a static font."""
    if override_bytes is not None:
        with TTFont(io.BytesIO(override_bytes), lazy=True) as tt:
            cmap = frozenset(tt.getBestCmap().keys())
        return cmap, override_bytes, 0

    with TTFont(str(path), fontNumber=font_number, lazy=True) as tt:
        cmap = frozenset(tt.getBestCmap().keys())
    raw = path.read_bytes()
    return cmap, raw, font_number


def _bake_italic_cjk_font(src_path: Path, cache_dir: Path | None = None) -> bytes | None:
    """Create a static italic-flagged CJK font (e.g. KaiTi-Italic) so PDF italic metadata
    (`flags & 2` and PostScript name containing `Italic`) is genuinely preserved.
    """
    if not src_path.is_file():
        return None
    cache_file = (cache_dir / f"{src_path.stem}_Italic.ttf") if cache_dir is not None else None
    if cache_file is not None and cache_file.is_file():
        try:
            data = cache_file.read_bytes()
            if len(data) > 10_000:
                return data
        except OSError:
            pass

    try:
        tt = TTFont(str(src_path))
        if "fvar" in tt:
            tt.close()
            return None
        if "OS/2" in tt:
            # Clear REGULAR bit (6) and set ITALIC bit (0)
            tt["OS/2"].fsSelection = (tt["OS/2"].fsSelection & ~0x0040) | 0x0001
        if "head" in tt:
            tt["head"].macStyle |= 0x0002
        if "post" in tt:
            tt["post"].italicAngle = -10.0
        if "name" in tt:
            for rec in tt["name"].names:
                if rec.nameID in (1, 4, 6):
                    try:
                        val = rec.toUnicode()
                    except Exception:
                        continue
                    if "italic" not in val.lower():
                        new_val = f"{val}-Italic" if rec.nameID == 6 else f"{val} Italic"
                        with contextlib.suppress(Exception):
                            rec.string = new_val.encode(rec.getEncoding())
        buf = io.BytesIO()
        tt.save(buf)
        tt.close()
        baked = buf.getvalue()
        if cache_file is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(f".{os.getpid()}.part")
                tmp.write_bytes(baked)
                os.replace(tmp, cache_file)
            except OSError:
                pass
        return baked
    except Exception:
        return None


@dataclass
class StaticFontFace:
    """Single static font face shared identically between HarfBuzz and PyMuPDF."""

    key: str
    pdf_alias: str
    path: Path | None
    font_number: int = 0
    is_bold: bool = False
    is_italic: bool = False
    is_mono: bool = False
    font_bytes: bytes | None = None
    _cmap: frozenset[int] | None = field(default=None, repr=False)
    _hb_font: hb.Font | None = field(default=None, repr=False)
    _upem: int = field(default=1000, repr=False)
    _fitz_font: pymupdf.Font | None = field(default=None, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def _ensure_loaded(self) -> None:
        if self._hb_font is not None and self._cmap is not None:
            return
        with self._lock:
            if self._hb_font is not None and self._cmap is not None:
                return
            if self.font_bytes is not None:
                cmap, raw, idx = _extract_cmap_and_face_bytes(
                    self.path or Path(f"{self.key}.ttf"),
                    font_number=0,
                    override_bytes=self.font_bytes,
                )
            elif self.path is not None and self.path.is_file():
                cmap, raw, idx = _extract_cmap_and_face_bytes(
                    self.path, font_number=self.font_number
                )
            else:
                raise FileNotFoundError(f"Font face {self.key!r} has no readable source.")

            face = hb.Face(raw, idx)
            hfont = hb.Font(face)
            upem = int(face.upem) if face.upem else 1000
            hfont.scale = (upem, upem)

            self._cmap = cmap
            self._hb_font = hfont
            self._upem = upem

    @property
    def cmap(self) -> frozenset[int]:
        self._ensure_loaded()
        assert self._cmap is not None
        return self._cmap

    @property
    def upem(self) -> int:
        self._ensure_loaded()
        return self._upem

    def supports_codepoint(self, cp: int) -> bool:
        return cp in self.cmap

    def shape_advance_units(self, text: str) -> int:
        """Shape `text` with HarfBuzz and return total horizontal advance in font units.

        Uses `kern=False, liga=False` so HarfBuzz advance widths match PyMuPDF's
        per-glyph `insert_text` PDF positioning with 100% fidelity (#4).
        """
        if not text:
            return 0
        self._ensure_loaded()
        assert self._hb_font is not None
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self._hb_font, buf, features={"kern": False, "liga": False})
        return sum(pos.x_advance for pos in buf.glyph_positions)

    def measure_width(self, text: str, font_size: float) -> float:
        """Exact HarfBuzz advance width in PDF points for `text` at `font_size`."""
        if not text or font_size <= 0.0:
            return 0.0
        return self.shape_advance_units(text) * (font_size / self.upem)

    def has_non_zero_glyphs(self, text: str) -> bool:
        """Verify HarfBuzz maps every non-whitespace character to a real glyph (gid != 0)."""
        cleaned = "".join(ch for ch in text if not ch.isspace())
        if not cleaned:
            return True
        self._ensure_loaded()
        assert self._hb_font is not None
        buf = hb.Buffer()
        buf.add_str(cleaned)
        buf.guess_segment_properties()
        hb.shape(self._hb_font, buf, features={"kern": False, "liga": False})
        return all(info.codepoint != 0 for info in buf.glyph_infos)

    def register_on_page(self, page: pymupdf.Page, registered: set[str]) -> str:
        """Lazily register this exact static font on `page` for `page.insert_text`."""
        if self.pdf_alias in registered:
            return self.pdf_alias
        if self.font_bytes is not None:
            page.insert_font(fontname=self.pdf_alias, fontbuffer=self.font_bytes)
        elif self.path is not None:
            if self.font_number != 0:
                # Extract exact TTC sub-face so PyMuPDF uses the identical face index as HarfBuzz
                with self._lock:
                    if self.font_bytes is None:
                        buf = io.BytesIO()
                        with TTFont(str(self.path), fontNumber=self.font_number) as tt:
                            tt.save(buf)
                        self.font_bytes = buf.getvalue()
                page.insert_font(fontname=self.pdf_alias, fontbuffer=self.font_bytes)
            else:
                page.insert_font(fontname=self.pdf_alias, fontfile=str(self.path))
        else:
            raise FileNotFoundError(f"Cannot register font {self.key!r}: no file or buffer.")
        registered.add(self.pdf_alias)
        return self.pdf_alias


@dataclass(frozen=True)
class ShapedRun:
    """Contiguous substring assigned to a single static font face with exact width."""

    face: StaticFontFace
    text: str
    width: float


def _is_cjk_han(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3000 <= cp <= 0x303F
        or 0xFF00 <= cp <= 0xFFEF
    )


def _is_kana(cp: int) -> bool:
    return 0x3040 <= cp <= 0x30FF or 0xFF66 <= cp <= 0xFF9D


def _is_hangul(cp: int) -> bool:
    return 0xAC00 <= cp <= 0xD7A3 or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F


def _is_latin_or_cyrillic_or_greek(cp: int) -> bool:
    return 0x0020 <= cp <= 0x024F or 0x0370 <= cp <= 0x052F or 0x1E00 <= cp <= 0x206F


class FontFallbackEngine:
    """Multi-script static font discovery, fallback itemization, and HarfBuzz shaper."""

    def __init__(
        self,
        *,
        extra_font_dirs: list[Path] | None = None,
        cache_dir: Path | None = _UNSET,  # type: ignore[assignment]
    ) -> None:
        self._cache_dir: Path | None = (
            default_font_cache_dir() if cache_dir is _UNSET else cache_dir
        )
        self._faces: dict[str, StaticFontFace] = {}
        self._units_cache: dict[tuple[str, str], int] = {}
        self._lock = threading.RLock()
        self._discover_static_fonts(extra_font_dirs or [])

    def _find_first(self, dirs: list[Path], filenames: tuple[str, ...]) -> Path | None:
        for d in dirs:
            if not d.is_dir():
                continue
            for name in filenames:
                p = d / name
                if p.is_file() and not is_variable_font_file(p):
                    return p
        return None

    def _register_if_found(
        self,
        key: str,
        pdf_alias: str,
        dirs: list[Path],
        filenames: tuple[str, ...],
        *,
        is_bold: bool = False,
        is_italic: bool = False,
        is_mono: bool = False,
    ) -> None:
        found = self._find_first(dirs, filenames)
        if found is not None:
            self._faces[key] = StaticFontFace(
                key=key,
                pdf_alias=pdf_alias,
                path=found,
                is_bold=is_bold,
                is_italic=is_italic,
                is_mono=is_mono,
            )

    def _discover_static_fonts(self, extra_dirs: list[Path]) -> None:
        env_font_dir_raw = (os.environ.get("PAPER_TRANSLATOR_FONT_DIR") or "").strip()
        env_dirs = [Path(env_font_dir_raw)] if env_font_dir_raw else []
        legacy_dir = discover_legacy_font_dir()
        legacy_dirs = [legacy_dir] if legacy_dir is not None else []
        local_font_dir = default_font_dir()
        cjk_dirs = [*extra_dirs, *env_dirs, local_font_dir, *legacy_dirs, WINDOWS_FONT_DIR]
        win_dirs = [*extra_dirs, *env_dirs, local_font_dir, WINDOWS_FONT_DIR, *legacy_dirs]

        # Chinese (Simplified) — prefers static Noto Serif/Sans from read-only legacy assets
        self._register_if_found(
            "zh_serif_reg",
            "FzhR",
            cjk_dirs,
            ("NotoSerifSC-Regular.ttf", "simsun.ttc", "msyh.ttc"),
        )
        self._register_if_found(
            "zh_sans_bold",
            "FzhB",
            cjk_dirs,
            ("NotoSansSC-Bold.ttf", "simhei.ttf", "msyhbd.ttc"),
            is_bold=True,
        )
        self._register_if_found(
            "zh_fallback_simsun",
            "FzhS",
            win_dirs,
            ("simsun.ttc", "msyh.ttc"),
        )

        # Chinese Italic (KaiTi baked with genuine PDF Italic flags & name!)
        kai_src = self._find_first(win_dirs, ("simkai.ttf",))
        if kai_src is not None:
            baked = _bake_italic_cjk_font(kai_src, self._cache_dir)
            if baked is not None:
                self._faces["zh_italic"] = StaticFontFace(
                    key="zh_italic",
                    pdf_alias="FzhI",
                    path=kai_src,
                    is_italic=True,
                    font_bytes=baked,
                )

        # Japanese (static Yu Gothic / MS Gothic)
        self._register_if_found(
            "ja_reg",
            "FjaR",
            win_dirs,
            ("YuGothR.ttc", "YuGothM.ttc", "msgothic.ttc", "meiryo.ttc"),
        )
        self._register_if_found(
            "ja_bold",
            "FjaB",
            win_dirs,
            ("YuGothB.ttc", "msgothic.ttc"),
            is_bold=True,
        )

        # Korean (static Malgun Gothic — 100% Hangul coverage, #7)
        self._register_if_found(
            "ko_reg",
            "FkoR",
            win_dirs,
            ("malgun.ttf", "gulim.ttc", "batang.ttc"),
        )
        self._register_if_found(
            "ko_bold",
            "FkoB",
            win_dirs,
            ("malgunbd.ttf", "malgun.ttf"),
            is_bold=True,
        )

        # Latin + Cyrillic + Greek Serif (Times New Roman static family)
        self._register_if_found(
            "lat_serif_reg",
            "FlatR",
            win_dirs,
            ("times.ttf", "cambria.ttc", "arial.ttf"),
        )
        self._register_if_found(
            "lat_serif_bold",
            "FlatB",
            win_dirs,
            ("timesbd.ttf", "cambriab.ttf", "arialbd.ttf"),
            is_bold=True,
        )
        self._register_if_found(
            "lat_serif_italic",
            "FlatI",
            win_dirs,
            ("timesi.ttf", "cambriai.ttf", "ariali.ttf"),
            is_italic=True,
        )
        self._register_if_found(
            "lat_serif_bold_italic",
            "FlatBI",
            win_dirs,
            ("timesbi.ttf", "cambriaz.ttf", "arialbi.ttf"),
            is_bold=True,
            is_italic=True,
        )

        # Monospace (Consolas static family)
        self._register_if_found(
            "mono_reg",
            "FmonR",
            win_dirs,
            ("consola.ttf", "cour.ttf"),
            is_mono=True,
        )
        self._register_if_found(
            "mono_bold",
            "FmonB",
            win_dirs,
            ("consolab.ttf", "consola.ttf"),
            is_bold=True,
            is_mono=True,
        )
        self._register_if_found(
            "mono_italic",
            "FmonI",
            win_dirs,
            ("consolai.ttf", "consola.ttf"),
            is_italic=True,
            is_mono=True,
        )

        # Math & Symbols fallback
        self._register_if_found(
            "math_cambria",
            "FmthC",
            win_dirs,
            ("cambria.ttc",),
        )
        self._register_if_found(
            "math_sym",
            "FmthS",
            win_dirs,
            ("seguisym.ttf", "symbol.ttf"),
        )

    @property
    def available_font_keys(self) -> list[str]:
        return sorted(self._faces.keys())

    def get_face(self, key: str) -> StaticFontFace | None:
        return self._faces.get(key)

    def _latin_key(self, bold: bool, italic: bool, mono: bool) -> str:
        if mono:
            if bold and "mono_bold" in self._faces:
                return "mono_bold"
            if italic and "mono_italic" in self._faces:
                return "mono_italic"
            return "mono_reg"
        if bold and italic:
            return "lat_serif_bold_italic"
        if bold:
            return "lat_serif_bold"
        if italic:
            return "lat_serif_italic"
        return "lat_serif_reg"

    def fallback_chain(
        self,
        *,
        target_lang: str = "zh",
        bold: bool = False,
        italic: bool = False,
        monospace: bool = False,
    ) -> list[StaticFontFace]:
        """Return ordered static font fallback chain for `(target_lang, style)`."""
        lang = normalize_lang_code(target_lang, allow_auto=False)
        lat_primary = self._latin_key(bold, italic, monospace)
        keys: list[str] = []

        if monospace:
            keys.append(lat_primary)

        if lang == "zh":
            if bold:
                keys.extend(["zh_sans_bold", "zh_serif_reg"])
            elif italic:
                keys.extend(["zh_italic", "zh_serif_reg"])
            else:
                keys.extend(["zh_serif_reg", "zh_fallback_simsun"])
            keys.extend(
                [
                    lat_primary,
                    "ja_bold" if bold else "ja_reg",
                    "ko_bold" if bold else "ko_reg",
                    "zh_fallback_simsun",
                ]
            )
        elif lang == "ja":
            keys.extend(
                [
                    "ja_bold" if bold else "ja_reg",
                    "zh_sans_bold" if bold else ("zh_italic" if italic else "zh_serif_reg"),
                    lat_primary,
                    "ko_bold" if bold else "ko_reg",
                ]
            )
        elif lang == "ko":
            keys.extend(
                [
                    "ko_bold" if bold else "ko_reg",
                    lat_primary,
                    "zh_sans_bold" if bold else "zh_serif_reg",
                    "ja_bold" if bold else "ja_reg",
                ]
            )
        else:
            # English, European, Cyrillic, etc.: Latin/Cyrillic serif primary first
            keys.extend(
                [
                    lat_primary,
                    "lat_serif_reg",
                    "zh_sans_bold" if bold else ("zh_italic" if italic else "zh_serif_reg"),
                    "ko_bold" if bold else "ko_reg",
                    "ja_bold" if bold else "ja_reg",
                ]
            )

        keys.extend(["lat_serif_reg", "math_cambria", "math_sym", "zh_serif_reg", "ko_reg"])

        seen: set[str] = set()
        chain: list[StaticFontFace] = []
        for k in keys:
            if k in seen:
                continue
            face = self._faces.get(k)
            if face is not None:
                seen.add(k)
                chain.append(face)
        return chain

    def _pick_face_for_char(
        self,
        ch: str,
        *,
        target_lang: str,
        bold: bool,
        italic: bool,
        monospace: bool,
        chain: list[StaticFontFace],
    ) -> StaticFontFace:
        cp = ord(ch)
        if not chain:
            raise RuntimeError("No static fonts available in FontFallbackEngine.")
        if ch in _WHITESPACE_ONLY:
            return chain[0]

        # Script-directed fast routing so italic/bold/mono Latin inside CJK gets true Latin
        # italic/bold/mono font, Hangul ALWAYS routes to Malgun Gothic (#7), Kana to Yu Gothic!
        preferred_keys: list[str] = []
        if monospace and _is_latin_or_cyrillic_or_greek(cp):
            preferred_keys.append(self._latin_key(bold, italic, True))
        elif _is_hangul(cp):
            preferred_keys.extend(["ko_bold" if bold else "ko_reg", "ko_reg"])
        elif _is_kana(cp):
            preferred_keys.extend(["ja_bold" if bold else "ja_reg", "ja_reg"])
        elif _is_latin_or_cyrillic_or_greek(cp) and (italic or bold or target_lang not in {"zh"}):
            # In zh text, italic or monospace Latin gets true italic/mono Latin font;
            # bold/regular Latin in European/Russian/Korean/Japanese gets crisp Latin serif!
            preferred_keys.append(self._latin_key(bold, italic, monospace))
        elif _is_cjk_han(cp) and target_lang == "zh":
            if bold:
                preferred_keys.append("zh_sans_bold")
            elif italic:
                preferred_keys.append("zh_italic")
            else:
                preferred_keys.append("zh_serif_reg")

        for k in preferred_keys:
            face = self._faces.get(k)
            if face is not None and face.supports_codepoint(cp):
                return face

        for face in chain:
            if face.supports_codepoint(cp):
                return face
        return chain[0]

    def itemize_and_shape(
        self,
        text: str,
        *,
        font_size: float,
        target_lang: str = "zh",
        style: TextStyle | None = None,
    ) -> list[ShapedRun]:
        """Split `text` into maximal single-font runs with exact HarfBuzz widths."""
        if not text:
            return []
        st = style or TextStyle()
        chain = self.fallback_chain(
            target_lang=target_lang,
            bold=st.bold,
            italic=st.italic,
            monospace=st.monospace,
        )
        if not chain:
            raise RuntimeError("No static fonts discovered on this machine.")

        runs: list[ShapedRun] = []
        cur_face: StaticFontFace | None = None
        buf_chars: list[str] = []

        for ch in text:
            if (
                ch in _WHITESPACE_ONLY
                and cur_face is not None
                and cur_face.supports_codepoint(ord(" "))
            ):
                face = cur_face
            else:
                face = self._pick_face_for_char(
                    ch,
                    target_lang=target_lang,
                    bold=st.bold,
                    italic=st.italic,
                    monospace=st.monospace,
                    chain=chain,
                )
            if cur_face is None:
                cur_face = face
                buf_chars.append(ch)
            elif face is cur_face:
                buf_chars.append(ch)
            else:
                seg = "".join(buf_chars)
                runs.append(
                    ShapedRun(
                        face=cur_face,
                        text=seg,
                        width=self._cached_measure(cur_face, seg, font_size),
                    )
                )
                cur_face = face
                buf_chars = [ch]

        if cur_face is not None and buf_chars:
            seg = "".join(buf_chars)
            runs.append(
                ShapedRun(
                    face=cur_face,
                    text=seg,
                    width=self._cached_measure(cur_face, seg, font_size),
                )
            )
        return runs

    def _cached_measure(self, face: StaticFontFace, text: str, font_size: float) -> float:
        cache_key = (face.key, text)
        with self._lock:
            units = self._units_cache.get(cache_key)
        if units is None:
            units = face.shape_advance_units(text)
            with self._lock:
                if len(self._units_cache) < 65536:
                    self._units_cache[cache_key] = units
        return units * (font_size / face.upem)

    def measure_text(
        self,
        text: str,
        *,
        font_size: float,
        target_lang: str = "zh",
        style: TextStyle | None = None,
    ) -> float:
        """Exact HarfBuzz advance width (in PDF points) across fallback font runs."""
        if not text or font_size <= 0.0:
            return 0.0
        return sum(
            run.width
            for run in self.itemize_and_shape(
                text, font_size=font_size, target_lang=target_lang, style=style
            )
        )

    def check_zero_tofu(
        self,
        text: str,
        *,
        target_lang: str = "zh",
        style: TextStyle | None = None,
    ) -> list[str]:
        """Return list of visible characters that lack a real glyph in the fallback chain."""
        runs = self.itemize_and_shape(text, font_size=10.0, target_lang=target_lang, style=style)
        missing: list[str] = []
        for run in runs:
            for ch in run.text:
                if ch.isspace():
                    continue
                if not run.face.supports_codepoint(ord(ch)) or not run.face.has_non_zero_glyphs(ch):
                    missing.append(ch)
        return missing


_GLOBAL_FONT_ENGINE: FontFallbackEngine | None = None
_GLOBAL_FONT_ENGINE_KEY: tuple[Path, Path] | None = None
_GLOBAL_FONT_LOCK = threading.Lock()


def get_default_font_engine() -> FontFallbackEngine:
    """Return process-wide cached `FontFallbackEngine` keyed by current runtime font paths."""
    global _GLOBAL_FONT_ENGINE, _GLOBAL_FONT_ENGINE_KEY
    key = (default_font_dir(), default_font_cache_dir())
    if _GLOBAL_FONT_ENGINE is None or key != _GLOBAL_FONT_ENGINE_KEY:
        with _GLOBAL_FONT_LOCK:
            if _GLOBAL_FONT_ENGINE is None or key != _GLOBAL_FONT_ENGINE_KEY:
                _GLOBAL_FONT_ENGINE = FontFallbackEngine()
                _GLOBAL_FONT_ENGINE_KEY = key
    return _GLOBAL_FONT_ENGINE
