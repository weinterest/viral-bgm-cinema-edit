#!/usr/bin/env python3
"""
Cross-platform HD Clip Scouter & Visual Contact-Sheet Board Builder.

Scans each episode's video sources, rejects sub-HD clips, auto-detects black letterbox
bars, fast-seeks 3.2s candidate windows, deduplicates visually similar frames, round-robin
interleaves across ALL movies (so every movie is represented equally), and renders high-res
4xN contact-sheet boards (`qc/board_<ep>.jpg`) for visual shot selection via `read_file`.

Usage:
  python scout_clips.py --project /path/to/project.json [--ep ep01 ep03] [--workers 4] [--append]
"""
import argparse
import concurrent.futures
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


def grab_frame(ff: str, path: str, t_sec: float) -> np.ndarray | None:
    cmd = [
        ff, "-threads", "1", "-ss", f"{t_sec:.2f}", "-i", path,
        "-frames:v", "1", "-vf", "scale=320:180",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        raw, _ = p.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        return None
    if len(raw) < 320 * 180 * 3:
        return None
    return np.frombuffer(raw[: 320 * 180 * 3], dtype=np.uint8).reshape((180, 320, 3))


def detect_letterbox(ff: str, path: str, w: int, h: int, dur: float) -> list[int]:
    samples = []
    for frac in (0.20, 0.50, 0.78):
        fr = grab_frame(ff, path, dur * frac)
        if fr is not None:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if g.mean() > 14:
                samples.append(g)
    if not samples:
        return [0, 0, w & ~1, h & ~1]
    p85 = np.percentile(np.stack(samples, 0), 85, axis=0)
    vr = np.where(p85.mean(axis=1) > 15)[0]
    vc = np.where(p85.mean(axis=0) > 15)[0]
    if len(vr) < 80 or len(vc) < 140:
        return [0, 0, w & ~1, h & ~1]
    y0 = int(round(vr[0] / 180.0 * h))
    y1 = int(round((vr[-1] + 1) / 180.0 * h))
    x0 = int(round(vc[0] / 320.0 * w))
    x1 = int(round((vc[-1] + 1) / 320.0 * w))
    if y0 > 12:
        y0 = min(y0 + 6, h // 4)
    if h - y1 > 12:
        y1 = max(y1 - 6, h * 3 // 4)
    if x0 > 12:
        x0 = min(x0 + 6, w // 4)
    if w - x1 > 12:
        x1 = max(x1 - 6, w * 3 // 4)
    x0 -= x0 % 2
    y0 -= y0 % 2
    x1 = x0 + ((x1 - x0) & ~1)
    y1 = y0 + ((y1 - y0) & ~1)
    return [x0, y0, x1, y1]


def probe_window(ff: str, path: str, crop: list[int], t_start: float, win_dur: float = 3.2, min_frames: int = 5) -> dict | None:
    x0, y0, x1, y1 = crop
    cw, ch = max(16, x1 - x0), max(16, y1 - y0)
    sw, sh = 240, 135
    sfps = 4.0
    vf = f"crop={cw}:{ch}:{x0}:{y0},fps={sfps},scale={sw}:{sh}"
    cmd = [
        ff, "-threads", "1", "-ss", f"{t_start:.2f}", "-t", f"{win_dur:.2f}",
        "-i", path, "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        raw, _ = p.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        return None
    fb = sw * sh * 3
    n = len(raw) // fb
    if n < min_frames + 1:
        return None
    frames = np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape((n, sh, sw, 3))

    prev_h, prev_f = None, None
    cuts = [0]
    feats = []
    hists = []
    for i in range(n):
        f = frames[i]
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        hists.append(hist)
        mot = 0.0
        if prev_h is not None:
            corr = cv2.compareHist(prev_h, hist, cv2.HISTCMP_CORREL)
            diff = float(np.mean(np.abs(f.astype(np.float32) - prev_f.astype(np.float32))))
            mot = diff
            if corr < 0.65 or diff > 32.0:
                cuts.append(i)
        prev_h, prev_f = hist, f
        luma = float(np.mean(gray))
        sat = float(np.mean(hsv[:, :, 1]))
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        feats.append((luma, sat, sharp, mot))
    cuts.append(n)

    best = None
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        if a > 0:
            a += 1
        if b < n:
            b -= 1
        if b - a < min_frames:
            continue
        sub_f = feats[a:b]
        ml = float(np.mean([x[0] for x in sub_f]))
        msat = float(np.mean([x[1] for x in sub_f]))
        msh = float(np.mean([x[2] for x in sub_f]))
        mmot = float(np.mean([x[3] for x in sub_f[1:]])) if len(sub_f) > 1 else 0.0
        if ml < 18.0 or ml > 240.0 or mmot < 0.4 or msh < 20.0:
            continue
        t0 = round(t_start + a / sfps, 2)
        t1 = round(t_start + b / sfps, 2)
        mid = (a + b) // 2
        score = (
            min(msh, 500.0) / 500.0 * 0.25
            + min(mmot, 18.0) / 18.0 * 0.35
            + min(msat, 120.0) / 120.0 * 0.20
            + (1.0 - abs(ml - 110.0) / 115.0) * 0.15
            + min((t1 - t0) / 2.8, 1.0) * 0.25
        )
        cand = {
            "t0": t0, "t1": t1, "dur": round(t1 - t0, 2),
            "score": round(score, 3), "motion": round(mmot, 1),
            "mid_thumb": frames[mid].copy(),
            "mid_hist": hists[mid].copy(),
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


def analyze_clip(task: tuple[str, str, str, str, int, int]) -> tuple[str, dict | None]:
    ff, ep_id, name, path, min_long, min_short = task
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return ep_id, {"name": name, "path": path, "w": 0, "h": 0, "dur": 0.0, "shots": [], "rejected": "unreadable"}
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(5) or 30.0
    dur = cap.get(7) / max(fps, 1.0)
    cap.release()

    if max(w, h) < min_long or min(w, h) < min_short or dur < 3.0:
        return ep_id, {
            "name": name, "path": path, "w": w, "h": h, "dur": round(dur, 1),
            "shots": [], "rejected": f"below_hd({w}x{h}, dur={dur:.1f}s)",
        }

    crop = detect_letterbox(ff, path, w, h, dur)
    n_win = 3 if dur < 18 else (8 if dur < 100 else 12)
    min_f = 4 if (dur < 80 or "montage" in name.lower() or "100" in name.lower()) else 5
    starts = np.linspace(max(0.4, dur * 0.05), max(0.8, dur * 0.90 - 3.3), n_win)
    raw_shots = []
    for st in starts:
        res = probe_window(ff, path, crop, float(st), win_dur=3.2, min_frames=min_f)
        if res is not None:
            th = res.pop("mid_thumb")
            hi = res.pop("mid_hist")
            res.update({"clip": name, "path": path, "w": w, "h": h, "crop": crop})
            raw_shots.append((res, th, hi))

    raw_shots.sort(key=lambda x: x[0]["score"], reverse=True)
    kept = []
    for s, th, hi in raw_shots:
        tiny = cv2.resize(th, (32, 18)).astype(np.float32)
        if any(
            cv2.compareHist(hi, kh, cv2.HISTCMP_CORREL) > 0.87 and np.mean(np.abs(tiny - kt)) < 22.0
            for _, _, kh, kt in kept
        ):
            continue
        kept.append((s, th, hi, tiny))
        if len(kept) >= 7:
            break
    kept.sort(key=lambda x: x[0]["t0"])
    return ep_id, {
        "name": name, "path": path, "w": w, "h": h, "dur": round(dur, 1),
        "shots": [(x[0], x[1]) for x in kept],
    }


def render_boards(items: list[tuple[dict, np.ndarray]], qc_dir: Path, prefix: str, font_path: str | None) -> list[str]:
    saved = []
    page_size = 36
    cols = 4
    tw, th = 480, 270
    try:
        font = ImageFont.truetype(font_path, 16) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    for page_idx, start in enumerate(range(0, len(items), page_size), start=1):
        chunk = items[start : start + page_size]
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * tw, rows * th), (14, 14, 18))
        draw = ImageDraw.Draw(canvas)
        for i, (s, fr) in enumerate(chunk):
            im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
            r, c = divmod(i, cols)
            canvas.paste(im, (c * tw, r * th))
            draw.rectangle([c * tw, r * th, c * tw + tw, r * th + 26], fill=(0, 0, 0))
            lbl = f"#{s['id']:03d} {s['clip']} {s['t0']:.1f}-{s['t1']:.1f}s ({s['dur']:.1f}s)"
            draw.text((c * tw + 6, r * th + 4), lbl[:56], fill=(120, 255, 210), font=font)
        suffix = "" if page_idx == 1 else f"_p{page_idx}"
        out_jpg = qc_dir / f"{prefix}{suffix}.jpg"
        canvas.save(str(out_jpg), quality=88)
        saved.append(out_jpg.name)
    return saved


def discover_episode_clips(ep_id: str, ep_cfg: dict, root: Path) -> list[tuple[str, str]]:
    """Collect (clip_name, abs_path) from project.json clips list + assets/clips/<ep_id>_*.mp4."""
    seen_paths: set[str] = set()
    found: list[tuple[str, str]] = []

    def add_one(name: str, p: Path) -> None:
        if p.is_file():
            norm = os.path.normcase(str(p.resolve()))
            if norm not in seen_paths:
                seen_paths.add(norm)
                found.append((name, str(p.resolve())))

    clip_dir = root / "assets" / "clips"
    # 1. Explicit entries in project.json
    for cl in ep_cfg.get("clips", []):
        cname = cl["name"]
        if not cname.startswith(f"{ep_id}_"):
            cname = f"{ep_id}_{cname}"
        if cl.get("path"):
            p = Path(cl["path"])
            add_one(cname, p if p.is_absolute() else (root / p))
        else:
            add_one(cname, clip_dir / f"{cname}.mp4")
            src_p = Path(cl.get("source", ""))
            if src_p.is_file():
                add_one(cname, src_p)

    # 2. Auto-scan clip directories for <ep_id>_*.mp4 / .mov / .mkv
    scan_dirs = [clip_dir] + [
        Path(d) if Path(d).is_absolute() else (root / d)
        for d in ep_cfg.get("extra_clip_dirs", [])
    ]
    for sd in scan_dirs:
        if not sd.exists():
            continue
        for ext in ("*.mp4", "*.mov", "*.mkv"):
            for fp in sorted(sd.glob(f"{ep_id}_{ext}")):
                add_one(fp.stem, fp)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Scout HD clips and render visual contact-sheet boards.")
    ap.add_argument("--project", required=True, help="Path to project.json")
    ap.add_argument("--ep", nargs="*", help="Filter to specific episode IDs")
    ap.add_argument("--workers", type=int, default=4, help="Parallel FFmpeg scouting workers")
    ap.add_argument("--min-long", type=int, default=1440, help="Min long edge in px (default 1440 for true 1080P)")
    ap.add_argument("--min-short", type=int, default=720, help="Min short edge in px (default 720)")
    ap.add_argument("--append", action="store_true", help="Preserve existing shot IDs and append only new clip files as #100+")
    args = ap.parse_args()

    proj_path = Path(args.project).resolve()
    cfg = json.loads(proj_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("workspace", proj_path.parent)).resolve()
    work_dir = root / "work"
    qc_dir = root / "qc"
    work_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    ff = get_ffmpeg()
    font_path = find_font("ui_cn", extra_dirs=cfg.get("font_dirs"))
    ep_filter = set(args.ep) if args.ep else None

    cat_path = work_dir / "clips_catalog.json"
    catalog = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.exists() else {}

    tasks = []
    target_eps = []
    for ep_id, ep_cfg in cfg.get("episodes", {}).items():
        if ep_filter and ep_id not in ep_filter:
            continue
        if ep_cfg.get("locked"):
            print(f"[SKIP LOCKED] {ep_id}", flush=True)
            continue
        target_eps.append(ep_id)
        existing_paths = {
            os.path.normcase(str(Path(s["path"]).resolve()))
            for s in catalog.get(ep_id, [])
        } if args.append else set()
        for cname, cpath in discover_episode_clips(ep_id, ep_cfg, root):
            if args.append and os.path.normcase(str(Path(cpath).resolve())) in existing_paths:
                continue
            tasks.append((ff, ep_id, cname, cpath, args.min_long, args.min_short))

    by_ep: dict[str, list[dict]] = {ep: [] for ep in target_eps}
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(analyze_clip, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                ep_id, info = fut.result()
                if info:
                    by_ep[ep_id].append(info)
                    st = info.get("rejected", f"shots={len(info['shots'])}")
                    print(f"[{ep_id}] {info['name']:24s} | {info['w']}x{info['h']} {info['dur']:5.1f}s | {st}", flush=True)

    for ep_id in target_eps:
        valid = [inf for inf in sorted(by_ep[ep_id], key=lambda x: x["name"]) if "rejected" not in inf and inf["shots"]]
        interleaved = []
        for k in range(7):
            for inf in valid:
                if k < len(inf["shots"]):
                    interleaved.append(inf["shots"][k])

        base_id = (max([s["id"] for s in catalog.get(ep_id, [])] + [99]) + 1) if args.append else 0
        if args.append and base_id < 100:
            base_id = 100
        new_items = []
        for idx, (s, fr) in enumerate(interleaved):
            s2 = dict(s)
            s2["id"] = base_id + idx
            new_items.append((s2, fr))

        board_prefix = f"board_{ep_id}_new" if args.append else f"board_{ep_id}"
        boards = render_boards(new_items, qc_dir, board_prefix, font_path) if new_items else []
        if args.append:
            catalog[ep_id] = catalog.get(ep_id, []) + [x[0] for x in new_items]
        else:
            catalog[ep_id] = [x[0] for x in new_items]
        print(
            f"--> [{ep_id}] catalog={len(catalog[ep_id])} shots (new={len(new_items)} across {len(valid)} HD sources) | boards={boards}",
            flush=True,
        )

    cat_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved catalog: {cat_path}", flush=True)


if __name__ == "__main__":
    main()
