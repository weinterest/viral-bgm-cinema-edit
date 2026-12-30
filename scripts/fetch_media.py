#!/usr/bin/env python3
"""
Cross-platform BGM & HD cinematic clip acquisition helper.
Supports:
  - Bilibili BV IDs / URLs (auto-prefers H.264/HEVC over slow software-decoded AV1)
  - YouTube / generic yt-dlp URLs
  - Local file import / validation (copies or links into workspace assets)

Usage:
  python fetch_media.py --project /path/to/project.json [--workers 4] [--only bgm|clips|all]
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import enforce_low_commit_env, get_ffmpeg

enforce_low_commit_env()
import cv2
cv2.setNumThreads(1)


def _normalize_url(src: str) -> str:
    s = src.strip()
    if s.startswith("BV") and len(s) >= 10 and "/" not in s:
        return f"https://www.bilibili.com/video/{s}"
    return s


def fetch_bgm(item: dict, bgm_dir: Path, ff: str) -> tuple[str, str]:
    name = item["name"]
    src = item["source"]
    dst = bgm_dir / f"{name}.wav"
    if dst.exists() and dst.stat().st_size > 100_000:
        return name, f"SKIP_WAV ({dst.stat().st_size / 1e6:.2f}MB)"

    src_path = Path(src)
    if src_path.is_file():
        cmd = [ff, "-y", "-i", str(src_path), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and dst.exists():
            return name, f"LOCAL_OK ({dst.stat().st_size / 1e6:.2f}MB)"
        return name, f"LOCAL_FAIL: {r.stderr.strip()[-160:]}"

    url = _normalize_url(src)
    tmp_tpl = str(bgm_dir / f"{name}.%(ext)s")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bestaudio/best",
        "--extract-audio", "--audio-format", "wav",
        "--ffmpeg-location", ff,
        "--no-playlist",
        "-o", tmp_tpl,
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and dst.exists():
        return name, f"DL_OK ({dst.stat().st_size / 1e6:.2f}MB)"
    return name, f"DL_FAIL: {r.stderr.strip()[-180:]}"


def fetch_clip(item: dict, clip_dir: Path, ff: str, min_height: int = 720, max_height: int = 1080) -> tuple[str, str]:
    name = item["name"]
    src = item["source"]
    dst = clip_dir / f"{name}.mp4"

    if dst.exists() and dst.stat().st_size > 300_000:
        cap = cv2.VideoCapture(str(dst))
        w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
        dur = cap.get(7) / max(fps, 1.0)
        cap.release()
        return name, f"SKIP {w}x{h} {dur:.1f}s"

    src_path = Path(src)
    if src_path.is_file():
        shutil.copy2(src_path, dst)
        cap = cv2.VideoCapture(str(dst))
        w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
        dur = cap.get(7) / max(fps, 1.0)
        cap.release()
        return name, f"LOCAL_OK {w}x{h} {dur:.1f}s"

    url = _normalize_url(src)
    # Strictly prioritize H.264 / HEVC over AV1 (software libaom-av1 slows scouting & decoding 5-10x)
    fmt = (
        f"bestvideo[height<={max_height}][height>={min_height}][vcodec^=avc1]/"
        f"bestvideo[height<={max_height}][height>={min_height}][vcodec^=hev]/"
        f"bestvideo[height<={max_height}][height>={min_height}][vcodec^=hvc]/"
        f"bestvideo[height<={max_height}][ext=mp4]/"
        f"bestvideo[height<={max_height}]/best[height<={max_height}]/best"
    )
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "--ffmpeg-location", ff,
        "--no-playlist",
        "-o", str(dst),
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and dst.exists():
        cap = cv2.VideoCapture(str(dst))
        w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
        fc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4))
        dur = cap.get(7) / max(fps, 1.0)
        cap.release()
        mb = dst.stat().st_size / (1024 * 1024)
        return name, f"OK {w}x{h} {codec} {fps:.1f}fps {dur:.1f}s ({mb:.1f}MB)"
    return name, f"FAIL: {r.stderr.strip()[-180:]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch BGM & HD movie clips for a viral-bgm-cinema-edit project.")
    ap.add_argument("--project", required=True, help="Path to project.json")
    ap.add_argument("--workers", type=int, default=4, help="Parallel download workers")
    ap.add_argument("--only", choices=["all", "bgm", "clips"], default="all")
    ap.add_argument("--ep", nargs="*", help="Filter to specific episode IDs (e.g. ep01 ep03)")
    args = ap.parse_args()

    proj_path = Path(args.project).resolve()
    cfg = json.loads(proj_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("workspace", proj_path.parent)).resolve()
    bgm_dir = root / "assets" / "bgm"
    clip_dir = root / "assets" / "clips"
    bgm_dir.mkdir(parents=True, exist_ok=True)
    clip_dir.mkdir(parents=True, exist_ok=True)

    ff = get_ffmpeg()
    ep_filter = set(args.ep) if args.ep else None

    if args.only in ("all", "bgm"):
        bgm_items = []
        for ep_id, ep_cfg in cfg.get("episodes", {}).items():
            if ep_filter and ep_id not in ep_filter:
                continue
            if ep_cfg.get("locked"):
                continue
            bgm_src = ep_cfg.get("bgm", {}).get("source")
            if bgm_src:
                bgm_items.append({"name": ep_cfg["bgm"].get("name", ep_id), "source": bgm_src})
        if bgm_items:
            print(f"=== Fetching {len(bgm_items)} BGM track(s) ===", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(bgm_items))) as ex:
                for name, msg in ex.map(lambda it: fetch_bgm(it, bgm_dir, ff), bgm_items):
                    print(f"  [BGM] {name:24s} | {msg}", flush=True)

    if args.only in ("all", "clips"):
        clip_items = []
        for ep_id, ep_cfg in cfg.get("episodes", {}).items():
            if ep_filter and ep_id not in ep_filter:
                continue
            if ep_cfg.get("locked"):
                continue
            for cl in ep_cfg.get("clips", []):
                clip_name = cl["name"]
                if not clip_name.startswith(f"{ep_id}_"):
                    clip_name = f"{ep_id}_{clip_name}"
                clip_items.append({"name": clip_name, "source": cl["source"]})
        if clip_items:
            print(f"=== Fetching {len(clip_items)} HD clip(s) ===", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(fetch_clip, it, clip_dir, ff) for it in clip_items]
                for fut in concurrent.futures.as_completed(futs):
                    name, msg = fut.result()
                    print(f"  [CLIP] {name:26s} | {msg}", flush=True)


if __name__ == "__main__":
    main()
