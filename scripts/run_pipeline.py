#!/usr/bin/env python3
"""
Cross-platform Checkpointed Pipeline Orchestrator for `viral-bgm-cinema-edit`.

Features:
  - Strict pre-render storyboard audit (0 internal repeats, 0 cross-episode clip
    reuse, exact beat-slot alignment, locked baseline protection, source breadth check).
  - Content-hashed 5-shot checkpointed chunk rendering: modifying 1 shot's trim or
    swapping 1 shot automatically invalidates ONLY that chunk (~15-20s rebuild) while
    instantly reusing all untouched chunks!
  - Lazy cinema_engine import inside child chunk workers (<20MB parent footprint) +
    auto-retry on transient OS memory commit spikes.
  - Lossless FFmpeg `-c:v copy` concat + 48kHz 192k AAC mastered audio mux.
  - Supports `--aspect 16:9`, `--aspect 9:16`, or `--aspect both` (or per-episode aspect).

Usage:
  python run_pipeline.py --project /path/to/project.json [--ep ep01 ep03] [--aspect 16:9|9:16|both] [--chunk-size 5] [--audit-only]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import enforce_low_commit_env, get_ffmpeg

enforce_low_commit_env()


def apply_trim(shot: dict, trim) -> dict:
    if not trim:
        return dict(shot)
    x0, y0, x1, y1 = shot["crop"]
    cw, ch = x1 - x0, y1 - y0
    tf, bf, lf, rf = [float(v) for v in trim]
    nx0 = int(round(x0 + cw * lf)) & ~1
    nx1 = nx0 + (int(round((x1 - cw * rf) - nx0)) & ~1)
    ny0 = int(round(y0 + ch * tf)) & ~1
    ny1 = ny0 + (int(round((y1 - ch * bf) - ny0)) & ~1)
    s2 = dict(shot)
    s2["crop"] = [nx0, ny0, nx1, ny1]
    return s2


def parse_storyboard_entry(entry) -> tuple[int, list[float] | None, str | None]:
    """
    Accepts either:
      - compact list: [shot_id, trim_or_null, trans_or_null]
      - dict: {"id": 104, "trim": [0, 0.14, 0, 0], "trans": "soft_flash"}
    """
    if isinstance(entry, dict):
        return int(entry["id"]), entry.get("trim"), entry.get("trans")
    if isinstance(entry, (list, tuple)):
        sid = int(entry[0])
        trim = entry[1] if len(entry) > 1 else None
        trans = entry[2] if len(entry) > 2 else None
        return sid, trim, trans
    return int(entry), None, None


def audit_storyboards(cfg: dict, beats: dict, catalog: dict, target_eps: list[str], strict_sources: bool = False) -> None:
    allow_cross = bool(cfg.get("allow_cross_episode", False))
    min_sources_default = int(cfg.get("min_sources_per_episode", 6))
    global_clips: dict[str, str] = {}

    for ep_id, ep_cfg in cfg.get("episodes", {}).items():
        if ep_cfg.get("locked"):
            # Track locked episode clips if listed so new episodes never overlap with accepted baseline!
            for cl in ep_cfg.get("clips", []):
                if cl.get("path"):
                    global_clips[os.path.normcase(str(Path(cl["path"]).resolve()))] = f"{ep_id}(LOCKED)"
            continue
        if ep_id not in target_eps:
            continue
        sb = ep_cfg.get("storyboard", [])
        if ep_id not in beats:
            raise AssertionError(f"[{ep_id}] missing from work/beat_grids.json — run analyze_beats.py --mode grid first!")
        need = int(beats[ep_id]["num_shots"])
        if len(sb) != need:
            raise AssertionError(f"[{ep_id}] storyboard has {len(sb)} shots, but beat grid needs {need}!")
        if ep_id not in catalog:
            raise AssertionError(f"[{ep_id}] missing from work/clips_catalog.json — run scout_clips.py first!")

        id_map = {int(s["id"]): s for s in catalog[ep_id]}
        seen_ids: set[int] = set()
        ep_sources: set[str] = set()
        for idx, raw_e in enumerate(sb):
            sid, _, _ = parse_storyboard_entry(raw_e)
            if sid in seen_ids:
                raise AssertionError(f"[{ep_id}] DUPLICATE shot_id #{sid} at position {idx + 1}!")
            seen_ids.add(sid)
            if sid not in id_map:
                raise AssertionError(f"[{ep_id}] shot_id #{sid} not found in clips_catalog.json!")
            clip_path = os.path.normcase(str(Path(id_map[sid]["path"]).resolve()))
            ep_sources.add(id_map[sid]["clip"])
            if not allow_cross and clip_path in global_clips and global_clips[clip_path] != ep_id:
                raise AssertionError(
                    f"CROSS-EPISODE OVERLAP: {clip_path} used in both {global_clips[clip_path]} and {ep_id}!"
                )
            global_clips[clip_path] = ep_id

        min_src = int(ep_cfg.get("min_sources", min_sources_default))
        warn = ""
        if len(ep_sources) < min_src:
            msg = f"[{ep_id}] source breadth {len(ep_sources)} < target min_sources={min_src}"
            if strict_sources:
                raise AssertionError(msg)
            warn = f"  WARNING: {msg}"
        print(
            f"AUDIT PASS [{ep_id}]: {len(sb)} unique iconic shots across {len(ep_sources)} sources: {sorted(ep_sources)}{warn}",
            flush=True,
        )


def chunk_fingerprint(ep_cfg: dict, beat_info: dict, plan_slice: list[dict], prev_shot: dict | None,
                      cut_slice: list[float], aspect: str) -> str:
    payload = {
        "engine_version": "1.1",
        "aspect": aspect,
        "bar_h": ep_cfg.get("bar_h"),
        "title": beat_info.get("title"),
        "subtitle": beat_info.get("subtitle"),
        "tag": beat_info.get("tag"),
        "drop_aligned": beat_info.get("drop_aligned"),
        "fps": beat_info.get("fps", 30),
        "style_preset": ep_cfg.get("style_preset"),
        "style": ep_cfg.get("style"),
        "drop_text": ep_cfg.get("drop_text"),
        "drop_sub": ep_cfg.get("drop_sub"),
        "epilogue_text": ep_cfg.get("epilogue_text"),
        "epilogue_sub": ep_cfg.get("epilogue_sub"),
        "music_label": ep_cfg.get("music_label"),
        "cuts": cut_slice,
        "shots": plan_slice,
        "prev_shot": prev_shot,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def run_chunk_worker(args) -> None:
    """Child process entrypoint: lazy-imports cinema_engine and renders one micro-chunk."""
    from cinema_engine import render_episode

    proj_path = Path(args.project).resolve()
    cfg = json.loads(proj_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("workspace", proj_path.parent)).resolve()
    work_dir = root / "work"
    beats = json.loads((work_dir / "beat_grids.json").read_text(encoding="utf-8"))
    catalog = json.loads((work_dir / "clips_catalog.json").read_text(encoding="utf-8"))

    ep_id = args.chunk_ep
    ep_cfg = cfg["episodes"][ep_id]
    id_map = {int(s["id"]): s for s in catalog[ep_id]}
    plan = []
    for raw_e in ep_cfg["storyboard"]:
        sid, trim, tr = parse_storyboard_entry(raw_e)
        s = apply_trim(id_map[sid], trim)
        if tr:
            s["trans"] = tr
        plan.append(s)

    render_episode(
        ep_id=ep_id,
        beat_info=beats[ep_id],
        shot_plan=plan,
        ep_cfg=ep_cfg,
        out_mp4=args.chunk_out,
        aspect=args.chunk_aspect,
        shot_slice=(args.chunk_s0, args.chunk_s1),
        extra_font_dirs=cfg.get("font_dirs"),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit, chunk-render, mux, and QC viral-bgm-cinema-edit projects.")
    ap.add_argument("--project", required=True, help="Path to project.json")
    ap.add_argument("--ep", nargs="*", help="Filter to specific episode IDs")
    ap.add_argument("--aspect", choices=["16:9", "9:16", "both"], default=None,
                    help="Override target aspect ratio (defaults to episode/project setting or 9:16 Douyin vertical)")
    ap.add_argument("--chunk-size", type=int, default=5, help="Shots per checkpointed micro-chunk (default 5)")
    ap.add_argument("--retries", type=int, default=6, help="Max auto-retries per chunk on OS memory spikes")
    ap.add_argument("--audit-only", action="store_true", help="Run storyboard audit without rendering")
    ap.add_argument("--strict-sources", action="store_true", help="Fail audit if unique sources < min_sources")
    ap.add_argument("--skip-qc", action="store_true", help="Skip generating QC grid & proxy after render")
    # Internal worker args
    ap.add_argument("--chunk-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--chunk-ep", help=argparse.SUPPRESS)
    ap.add_argument("--chunk-s0", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--chunk-s1", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--chunk-aspect", help=argparse.SUPPRESS)
    ap.add_argument("--chunk-out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.chunk_worker:
        run_chunk_worker(args)
        return

    proj_path = Path(args.project).resolve()
    cfg = json.loads(proj_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("workspace", proj_path.parent)).resolve()
    work_dir = root / "work"
    out_dir = root / "output"
    seg_dir = work_dir / "segs"
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    beats = json.loads((work_dir / "beat_grids.json").read_text(encoding="utf-8"))
    catalog = json.loads((work_dir / "clips_catalog.json").read_text(encoding="utf-8"))

    all_eps = list(cfg.get("episodes", {}).keys())
    target_eps = [e for e in (args.ep or all_eps) if e in cfg.get("episodes", {}) and not cfg["episodes"][e].get("locked")]
    for e in (args.ep or all_eps):
        if e in cfg.get("episodes", {}) and cfg["episodes"][e].get("locked"):
            print(f"[PROTECTED LOCKED BASELINE] Skipping {e} — untouched!", flush=True)

    audit_storyboards(cfg, beats, catalog, target_eps, strict_sources=args.strict_sources)
    if args.audit_only:
        return

    ff = get_ffmpeg()
    qc_script = str(Path(__file__).resolve().parent / "verify_qc.py")
    this_script = str(Path(__file__).resolve())

    for ep_id in target_eps:
        ep_cfg = cfg["episodes"][ep_id]
        ep_aspect_cfg = args.aspect or ep_cfg.get("aspect") or cfg.get("aspect", "9:16")
        aspects = ["16:9", "9:16"] if ep_aspect_cfg == "both" else [ep_aspect_cfg]

        id_map = {int(s["id"]): s for s in catalog[ep_id]}
        full_plan = []
        for raw_e in ep_cfg["storyboard"]:
            sid, trim, tr = parse_storyboard_entry(raw_e)
            s = apply_trim(id_map[sid], trim)
            if tr:
                s["trans"] = tr
            full_plan.append(s)
        n_shots = len(full_plan)
        cuts = beats[ep_id]["cuts"]

        for aspect in aspects:
            t0 = time.time()
            atag = aspect.replace(":", "x")
            print(f"=== Checkpointed Render [{ep_id} | {aspect}] {beats[ep_id]['title']} ({n_shots} shots) ===", flush=True)
            seg_files: list[Path] = []
            for s0 in range(0, n_shots, args.chunk_size):
                s1 = min(n_shots, s0 + args.chunk_size)
                seg_mp4 = seg_dir / f"{ep_id}_{atag}_s{s0:02d}_{s1:02d}.mp4"
                sha_file = seg_dir / f"{ep_id}_{atag}_s{s0:02d}_{s1:02d}.sha"
                seg_files.append(seg_mp4)

                prev_s = full_plan[s0 - 1] if s0 > 0 else None
                want_sha = chunk_fingerprint(ep_cfg, beats[ep_id], full_plan[s0:s1], prev_s, cuts[s0 : s1 + 1], aspect)
                if seg_mp4.exists() and seg_mp4.stat().st_size > 120_000 and sha_file.exists():
                    if sha_file.read_text(encoding="utf-8").strip() == want_sha:
                        print(f"  [{ep_id} {aspect}] chunk {s0:02d}-{s1:02d} CACHED OK ({want_sha[:8]})", flush=True)
                        continue

                ok = False
                for attempt in range(1, args.retries + 1):
                    r = subprocess.run([
                        sys.executable, this_script,
                        "--project", str(proj_path),
                        "--chunk-worker",
                        "--chunk-ep", ep_id,
                        "--chunk-s0", str(s0),
                        "--chunk-s1", str(s1),
                        "--chunk-aspect", aspect,
                        "--chunk-out", str(seg_mp4),
                    ], capture_output=True, text=True)
                    if r.returncode == 0 and seg_mp4.exists() and seg_mp4.stat().st_size > 120_000:
                        sha_file.write_text(want_sha, encoding="utf-8")
                        print(
                            f"  [{ep_id} {aspect}] chunk {s0:02d}-{s1:02d} OK "
                            f"(try {attempt}, {seg_mp4.stat().st_size / 1e6:.1f}MB, {want_sha[:8]})",
                            flush=True,
                        )
                        ok = True
                        break
                    tail_err = (r.stderr or r.stdout or "").strip()[-160:]
                    print(f"  [{ep_id} {aspect}] chunk {s0:02d}-{s1:02d} retry {attempt}: {tail_err}", flush=True)
                    time.sleep(4)
                if not ok:
                    raise RuntimeError(f"Chunk [{ep_id} {aspect}] {s0}-{s1} failed after {args.retries} retries!")

            # Lossless concat + 48kHz mastered AAC audio mux
            list_txt = seg_dir / f"{ep_id}_{atag}_concat.txt"
            with open(list_txt, "w", encoding="utf-8") as lf:
                for sf in seg_files:
                    lf.write("file '" + str(sf).replace("\\", "/") + "'\n")

            base_out = ep_cfg.get("output_name", f"{ep_id}_edit_1080P.mp4")
            if aspect == "9:16" and "9x16" not in base_out and "竖屏" not in base_out:
                stem, ext = os.path.splitext(base_out)
                final_name = f"{stem}_9x16竖屏{ext}"
            else:
                final_name = base_out

            out_mp4 = out_dir / final_name
            tmp_out = out_dir / (final_name + ".tmp.mp4")
            subprocess.run([
                ff, "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt),
                "-i", beats[ep_id]["hook_wav"],
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart", "-shortest", str(tmp_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            if out_mp4.exists():
                out_mp4.unlink()
            tmp_out.rename(out_mp4)
            mb = out_mp4.stat().st_size / (1024 * 1024)
            print(f"RENDERED OK: {final_name} ({mb:.1f} MB) in {time.time() - t0:.1f}s!", flush=True)

            if not args.skip_qc:
                subprocess.run([
                    sys.executable, qc_script,
                    "--video", str(out_mp4),
                    "--qc-dir", str(root / "qc"),
                    "--tag", f"{ep_id}_{atag}",
                ], check=True)


if __name__ == "__main__":
    main()
