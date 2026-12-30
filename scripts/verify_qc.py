#!/usr/bin/env python3
"""
Cross-platform Visual + Audio + Quantitative QC Verifier.

Generates:
  1. 12-panel HD contact grid (`qc_<tag>_grid.jpg`) — auto-adapts tile shape for 16:9 & 9:16.
  2. Compact A/V review proxy (`qc_<tag>_review.mp4`, <=3.5MB) for `read_file` frames+audio QC.
  3. Quantitative spec audit (resolution, FPS, duration, file size, audio stream presence).

Usage:
  python verify_qc.py --video /path/to/final.mp4 --qc-dir /path/to/qc --tag ep01_16x9
  python verify_qc.py --project /path/to/project.json [--ep ep01]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import enforce_low_commit_env, find_font, get_ffmpeg

enforce_low_commit_env()
import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def has_audio_stream(ff: str, mp4_path: str) -> bool:
    r = subprocess.run([ff, "-i", mp4_path], capture_output=True, text=True)
    return "Audio:" in (r.stderr or "")


def verify_one(mp4_path: Path, qc_dir: Path, tag: str, ff: str, font_path: str | None) -> dict:
    qc_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / max(fps, 1.0)
    vertical = h > w

    # 1. 12-panel HD contact grid (16:9 -> 4x3 480x270; 9:16 -> 6x2 270x480)
    if vertical:
        cols, rows, tw, th = 6, 2, 270, 480
    else:
        cols, rows, tw, th = 4, 3, 480, 270

    grid = Image.new("RGB", (cols * tw, rows * th), (12, 12, 16))
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype(font_path, 16) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    sample_ts = np.linspace(0.6, max(1.0, dur - 0.8), 12)
    for idx, ts in enumerate(sample_ts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
        ok, fr = cap.read()
        if not ok:
            continue
        im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        grid.paste(im, (c * tw, r * th))
        if vertical:
            lx, ly = c * tw + tw - 96, r * th + th - 28
        else:
            lx, ly = c * tw + 6, r * th + 6
        draw.rectangle([lx, ly, lx + 90, ly + 22], fill=(0, 0, 0))
        draw.text((lx + 6, ly + 2), f"t={ts:5.2f}s", fill=(255, 235, 110), font=font)
    cap.release()

    grid_jpg = qc_dir / f"qc_{tag}_grid.jpg"
    grid.save(str(grid_jpg), quality=90)

    # 2. Compact A/V review proxy (640x360 or 360x640, <3.5MB)
    proxy_mp4 = qc_dir / f"qc_{tag}_review.mp4"
    scale_expr = "scale=360:640" if vertical else "scale=640:360"
    subprocess.run([
        ff, "-y", "-i", str(mp4_path),
        "-vf", scale_expr, "-r", "24",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-ar", "44100",
        str(proxy_mp4),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    audio_ok = has_audio_stream(ff, str(mp4_path))
    mb = mp4_path.stat().st_size / (1024 * 1024)
    pm = proxy_mp4.stat().st_size / (1024 * 1024)
    res = {
        "file": mp4_path.name,
        "width": w, "height": h, "fps": round(fps, 2), "duration": round(dur, 2),
        "size_mb": round(mb, 2), "audio_ok": audio_ok,
        "grid": str(grid_jpg), "proxy": str(proxy_mp4), "proxy_mb": round(pm, 2),
    }
    status = "PASS" if (min(w, h) >= 1080 and audio_ok and dur > 3.0) else "WARN"
    print(
        f"QC {status}: {tag} | {w}x{h} {fps:.1f}fps {dur:.2f}s {mb:.1f}MB audio={audio_ok} | "
        f"grid={grid_jpg.name} | proxy={proxy_mp4.name} ({pm:.2f}MB)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 12-panel QC grid, A/V proxy, and quantitative check.")
    ap.add_argument("--video", help="Single MP4 file to verify")
    ap.add_argument("--qc-dir", help="Output directory for QC grid & proxy")
    ap.add_argument("--tag", help="Filename tag (e.g. ep01_16x9)")
    ap.add_argument("--project", help="Verify all output MP4s for a project.json")
    args = ap.parse_args()

    ff = get_ffmpeg()
    font_path = find_font("ui_cn")

    if args.video:
        vp = Path(args.video).resolve()
        qc_dir = Path(args.qc_dir).resolve() if args.qc_dir else (vp.parent.parent / "qc")
        tag = args.tag or vp.stem
        verify_one(vp, qc_dir, tag, ff, font_path)
        return

    if args.project:
        proj_path = Path(args.project).resolve()
        cfg = json.loads(proj_path.read_text(encoding="utf-8"))
        root = Path(cfg.get("workspace", proj_path.parent)).resolve()
        out_dir = root / "output"
        qc_dir = root / "qc"
        for mp4 in sorted(out_dir.glob("*.mp4")):
            if mp4.name.endswith((".tmp.mp4", ".vid.mp4")):
                continue
            verify_one(mp4, qc_dir, mp4.stem[:24], ff, font_path)
        return

    ap.error("Specify either --video or --project.")


if __name__ == "__main__":
    main()
