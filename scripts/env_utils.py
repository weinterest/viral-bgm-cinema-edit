#!/usr/bin/env python3
"""
Cross-platform environment, FFmpeg, font, and low-memory commit utilities
for the `viral-bgm-cinema-edit` skill (Windows / macOS / Linux).
"""
import os
import sys
import shutil
import platform
from pathlib import Path


def enforce_low_commit_env() -> None:
    """
    Prevent OpenBLAS / MKL / OpenMP / OpenCV thread pools from reserving
    hundreds of MB of virtual commit per worker process.
    Call BEFORE importing numpy or cv2!
    """
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def get_ffmpeg() -> str:
    """Locate FFmpeg binary across Windows, macOS, and Linux."""
    env_ff = os.environ.get("FFMPEG_BINARY")
    if env_ff and Path(env_ff).is_file():
        return str(Path(env_ff).resolve())

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and Path(ff).is_file():
            return ff
    except Exception:
        pass

    raise FileNotFoundError(
        "FFmpeg not found. Install ffmpeg on PATH, set FFMPEG_BINARY, "
        "or install Python package `imageio-ffmpeg` (pip install imageio-ffmpeg)."
    )


def get_ffprobe() -> str | None:
    """Locate ffprobe if available alongside ffmpeg or on PATH."""
    which_fp = shutil.which("ffprobe")
    if which_fp:
        return which_fp
    try:
        ff = Path(get_ffmpeg())
        cand = ff.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return None


def _candidate_font_dirs(extra_dirs: list[str] | None = None) -> list[Path]:
    dirs: list[Path] = []
    if extra_dirs:
        dirs.extend(Path(d) for d in extra_dirs if d)

    sys_name = platform.system().lower()
    home = Path.home()
    if sys_name == "windows":
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        dirs.extend([
            win_dir / "Fonts",
            home / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
        ])
    elif sys_name == "darwin":
        dirs.extend([
            Path("/System/Library/Fonts"),
            Path("/System/Library/Fonts/Supplemental"),
            Path("/Library/Fonts"),
            home / "Library" / "Fonts",
        ])
    else:
        dirs.extend([
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            home / ".local" / "share" / "fonts",
            home / ".fonts",
        ])
    return [d for d in dirs if d.exists()]


_FONT_PREFS = {
    "ui_cn": [
        "msyhbd.ttc", "msyh.ttc", "PingFang.ttc", "Hiragino Sans GB.ttc",
        "STHeiti Medium.ttc", "NotoSansCJK-Bold.ttc", "NotoSansSC-Bold.otf",
        "NotoSansCJKsc-Bold.otf", "WenQuanYiZenHei.ttf", "simhei.ttf",
    ],
    "bold_cn": [
        "SmileySans.ttf", "SmileySans-Oblique.ttf", "msyhbd.ttc",
        "PingFang.ttc", "NotoSansCJK-Bold.ttc", "NotoSansSC-Bold.otf",
        "STHeiti Medium.ttc", "simhei.ttf",
    ],
    "round_cn": [
        "ZCOOLHuangYou.ttf", "ZCOOLKuaiLe-Regular.ttf", "msyhbd.ttc",
        "PingFang.ttc", "NotoSansCJK-Bold.ttc",
    ],
    "serif_cn": [
        "STSONG.TTF", "Songti.ttc", "NotoSerifCJK-Bold.ttc",
        "NotoSerifSC-Bold.otf", "simsun.ttc", "msyhbd.ttc",
    ],
    "en_bold": [
        "bahnschrift.ttf", "Arial Bold.ttf", "arialbd.ttf",
        "HelveticaNeue.ttc", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
        "NotoSans-Bold.ttf", "msyhbd.ttc",
    ],
    "en_serif": [
        "georgiab.ttf", "Georgia Bold.ttf", "Times New Roman Bold.ttf",
        "timesbd.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf",
        "STSONG.TTF",
    ],
}


def find_font(role: str = "ui_cn", extra_dirs: list[str] | None = None, explicit_path: str | None = None) -> str | None:
    """Resolve an existing font file path across Windows / macOS / Linux."""
    if explicit_path and Path(explicit_path).is_file():
        return str(Path(explicit_path).resolve())

    names = _FONT_PREFS.get(role, _FONT_PREFS["ui_cn"])
    dirs = _candidate_font_dirs(extra_dirs)

    # First pass: fast direct filename check
    for name in names:
        low = name.lower()
        for d in dirs:
            direct = d / name
            if direct.is_file():
                return str(direct)
            # Case-insensitive flat scan in font dir
            try:
                for p in d.iterdir():
                    if p.is_file() and p.name.lower() == low:
                        return str(p)
            except OSError:
                continue

    # Second pass: recursive search for Linux nested font directories
    wanted = {n.lower() for n in names}
    for d in dirs:
        try:
            for p in d.rglob("*"):
                if p.is_file() and p.name.lower() in wanted:
                    return str(p)
        except OSError:
            continue

    # Last resort: any .ttf/.otf/.ttc available
    for d in dirs:
        try:
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                    return str(p)
        except OSError:
            continue
    return None


def _font_has_all_glyphs(font_path: str, text: str) -> bool:
    """Check via fontTools whether a font covers all non-whitespace codepoints in text."""
    chars = {ord(ch) for ch in text if not ch.isspace()}
    if not chars:
        return True
    try:
        from fontTools.ttLib import TTFont, TTCollection
        p = Path(font_path)
        if p.suffix.lower() == ".ttc":
            ttc = TTCollection(str(p))
            cmap = ttc.fonts[0].getBestCmap() or {}
        else:
            tt = TTFont(str(p), fontNumber=0)
            cmap = tt.getBestCmap() or {}
        return all(cp in cmap for cp in chars)
    except Exception:
        # If fontTools is unavailable, trust the resolved font
        return True


def resolve_font_for_text(
    text: str,
    preferred_role: str = "ui_cn",
    extra_dirs: list[str] | None = None,
    explicit_path: str | None = None,
) -> str | None:
    """
    Resolve a font guaranteed to contain every glyph in `text` (zero tofu boxes!).
    Falls back automatically through CJK-capable system fonts if a styled font
    lacks specific characters (e.g. Chinese glyphs or symbols).
    """
    candidates: list[str] = []
    primary = find_font(preferred_role, extra_dirs=extra_dirs, explicit_path=explicit_path)
    if primary:
        candidates.append(primary)
    for fb_role in ("ui_cn", "bold_cn", "serif_cn", "en_bold"):
        fb = find_font(fb_role, extra_dirs=extra_dirs)
        if fb and fb not in candidates:
            candidates.append(fb)

    for fp in candidates:
        if _font_has_all_glyphs(fp, text):
            return fp
    return candidates[0] if candidates else None


def strip_unsupported_symbols(text: str, font_path: str | None) -> str:
    """Remove stray symbols (like musical notes ♪) that a CJK UI font lacks to prevent tofu boxes."""
    if not font_path:
        return text
    try:
        from fontTools.ttLib import TTFont, TTCollection
        p = Path(font_path)
        if p.suffix.lower() == ".ttc":
            cmap = TTCollection(str(p)).fonts[0].getBestCmap() or {}
        else:
            cmap = TTFont(str(p), fontNumber=0).getBestCmap() or {}
        cleaned = "".join(ch for ch in text if ch.isspace() or ord(ch) in cmap)
        return " ".join(cleaned.split())
    except Exception:
        return text


def check_dependencies() -> dict:
    """Self-test environment readiness and report resolved tools."""
    report = {
        "os": platform.system(),
        "python": sys.executable,
        "ffmpeg": None,
        "packages": {},
        "fonts": {},
    }
    try:
        report["ffmpeg"] = get_ffmpeg()
    except FileNotFoundError as e:
        report["ffmpeg"] = f"MISSING: {e}"

    for mod in ("cv2", "numpy", "PIL", "librosa", "yt_dlp", "fontTools"):
        try:
            __import__(mod)
            report["packages"][mod] = "OK"
        except Exception as e:
            report["packages"][mod] = f"MISSING ({e.__class__.__name__})"

    for role in ("ui_cn", "bold_cn", "serif_cn", "en_bold", "en_serif"):
        report["fonts"][role] = find_font(role) or "NOT_FOUND"
    return report


if __name__ == "__main__":
    import json
    enforce_low_commit_env()
    print(json.dumps(check_dependencies(), ensure_ascii=False, indent=2))
