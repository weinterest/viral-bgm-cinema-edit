#!/usr/bin/env python3
"""
Cross-platform BGM Auditioning, -14 LUFS Mastering & 4-Act Beat Grid Generator.

Two modes:
  1. `--mode audition`:
     Scans full BGM tracks, finds top 30s high-energy hook windows, and writes compact
     64kbps mono `work/<ep>_audition.mp3` files so the agent/user can ear-audition
     exact `start_sec`, `duration`, and `drop_sec` before cutting.
  2. `--mode grid`:
     Masters each ear-auditioned hook to -14 LUFS 48kHz stereo WAV (`work/<ep>_bgm_master.wav`),
     runs librosa HPSS + 30-160Hz STFT kick-bass extraction + ±45ms onset beat snapping,
     and builds the 4-act phrase-aligned V3 cut grid (`work/beat_grids.json`).

Usage:
  python analyze_beats.py --project /path/to/project.json --mode audition [--ep ep01]
  python analyze_beats.py --project /path/to/project.json --mode grid [--ep ep01]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import enforce_low_commit_env, get_ffmpeg

enforce_low_commit_env()
import numpy as np
import librosa


def resolve_bgm_path(ep_id: str, ep_cfg: dict, root: Path) -> Path:
    bgm_cfg = ep_cfg.get("bgm", {})
    if bgm_cfg.get("wav"):
        p = Path(bgm_cfg["wav"])
        return p if p.is_absolute() else (root / p).resolve()
    name = bgm_cfg.get("name", ep_id)
    cand = root / "assets" / "bgm" / f"{name}.wav"
    if cand.is_file():
        return cand
    src = bgm_cfg.get("source", "")
    if src and Path(src).is_file():
        return Path(src).resolve()
    raise FileNotFoundError(f"[{ep_id}] BGM audio not found at {cand} or bgm.wav/bgm.source")


def run_audition(cfg: dict, root: Path, ff: str, ep_filter: set[str] | None) -> None:
    work_dir = root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    for ep_id, ep_cfg in cfg.get("episodes", {}).items():
        if ep_filter and ep_id not in ep_filter:
            continue
        if ep_cfg.get("locked"):
            print(f"[SKIP LOCKED] {ep_id}", flush=True)
            continue
        wav_path = resolve_bgm_path(ep_id, ep_cfg, root)
        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        dur = len(y) / sr
        hop = 512
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
        tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
        bpm = float(np.atleast_1d(tempo)[0])

        win_sec = min(32.0, max(10.0, dur * 0.7))
        cands = []
        for st in np.arange(0.0, max(0.5, dur - win_sec + 0.1), 2.0):
            m = (times >= st) & (times < st + win_sec)
            if m.sum() < 8:
                continue
            er = float(np.mean(rms[m]))
            eo = float(np.mean(onset_env[m]))
            m1 = (times >= st) & (times < st + 5.0)
            m2 = (times >= st + 5.0) & (times < st + win_sec)
            contrast = float(np.mean(rms[m2]) - np.mean(rms[m1])) if m1.sum() and m2.sum() else 0.0
            score = er * 3.0 + eo * 0.25 + max(0.0, contrast) * 1.5
            cands.append((score, float(st), er, eo))
        cands.sort(reverse=True)
        top_wins = []
        for sc, st, er, eo in cands:
            if all(abs(st - w["start"]) >= 18.0 for w in top_wins):
                top_wins.append({"start": round(st, 2), "score": round(sc, 3), "rms": round(er, 4), "onset": round(eo, 3)})
            if len(top_wins) >= 3:
                break

        mp3_out = work_dir / f"{ep_id}_audition.mp3"
        if not mp3_out.exists():
            subprocess.run(
                [ff, "-y", "-i", str(wav_path), "-ac", "1", "-ar", "22050", "-b:a", "64k", str(mp3_out)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )

        report[ep_id] = {
            "source_audio": str(wav_path),
            "audition_mp3": str(mp3_out),
            "duration": round(dur, 2),
            "bpm": round(bpm, 2),
            "top_windows": top_wins,
        }
        print(f"[AUDITION] {ep_id:10s} | dur={dur:6.1f}s | BPM={bpm:6.1f} | top_starts={[w['start'] for w in top_wins]} -> {mp3_out.name}", flush=True)

    out_p = work_dir / "bgm_audition.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved audition report: {out_p}", flush=True)


def nearest_beat(beats: list[float], target: float, max_dist: float = 0.30) -> float:
    if not beats:
        return round(target, 4)
    arr = np.array(beats, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - target)))
    if abs(arr[idx] - target) <= max_dist:
        return round(float(arr[idx]), 4)
    return round(target, 4)


def default_4act_plan(duration: float, drop_aligned: float, bpm: float) -> list[list[float]]:
    """Derive a balanced 4-act viral editing pacing plan when custom `acts` is omitted."""
    # High-tempo tracks (>148 BPM) treat 2 beats as 1 perceived pulse
    fast = bpm > 148.0
    s_slow = 4 if fast else 3
    s_mid = 3 if fast else 2
    s_fast = 2 if fast else 2

    if drop_aligned >= 3.0 and drop_aligned <= duration * 0.45:
        a1 = drop_aligned
        rem = duration - a1
        a2 = round(a1 + rem * 0.42, 2)
        a3 = round(a1 + rem * 0.82, 2)
    elif drop_aligned > duration * 0.45 and drop_aligned < duration - 4.0:
        a1 = round(drop_aligned * 0.38, 2)
        a2 = drop_aligned
        a3 = round(drop_aligned + (duration - drop_aligned) * 0.72, 2)
    else:
        a1 = round(duration * 0.24, 2)
        a2 = round(duration * 0.56, 2)
        a3 = round(duration * 0.82, 2)

    return [
        [a1, s_slow, 1.55],
        [a2, s_mid,  1.25],
        [a3, s_fast, 0.95],
        [duration, s_slow, 1.45],
    ]


def build_phrase_cuts(beats: list[float], duration: float, acts: list[list[float]], drop_aligned: float) -> list[float]:
    """Build 20-28 lively, musical, 4-act phrase-aligned cuts with breathing room."""
    b_arr = [float(b) for b in beats if 0.1 < b < duration - 0.7]
    cuts = [0.0]
    seg_start = 0.0
    for seg_end, step_beats, min_gap in acts:
        step_beats = max(1, int(step_beats))
        act_beats = [b for b in b_arr if seg_start + 0.30 < b <= seg_end + 0.08]
        if seg_start > 0.5:
            bnd = nearest_beat(b_arr, seg_start, 0.25)
            if bnd - cuts[-1] >= 0.55:
                cuts.append(bnd)
        i = 0
        while i < len(act_beats):
            bt = act_beats[i]
            if bt - cuts[-1] >= min_gap and (seg_end - bt) >= min(min_gap * 0.55, 0.50):
                cuts.append(round(bt, 4))
                i += step_beats
            else:
                i += 1
        seg_start = seg_end

    # Guarantee an exact cut right on the main musical drop (when drop_aligned >= 1.5s)
    if 1.5 <= drop_aligned <= duration - 1.2:
        if all(abs(c - drop_aligned) > 0.25 for c in cuts):
            cuts.append(round(drop_aligned, 4))
            cuts.sort()

    clean = [cuts[0]]
    for c in cuts[1:]:
        if c - clean[-1] >= 0.65 and (duration - c) >= 1.10:
            clean.append(c)
    if duration - clean[-1] > 2.85:
        mid_t = (clean[-1] + duration) * 0.5
        sp = nearest_beat(b_arr, mid_t, 0.35)
        if sp - clean[-1] >= 1.10 and duration - sp >= 1.10:
            clean.append(sp)
    clean.append(round(duration, 4))
    return clean


def run_grid(cfg: dict, root: Path, ff: str, ep_filter: set[str] | None) -> None:
    work_dir = root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    fps = int(cfg.get("fps", 30))

    grid_path = work_dir / "beat_grids.json"
    out_data = json.loads(grid_path.read_text(encoding="utf-8")) if grid_path.exists() else {}

    for ep_id, ep_cfg in cfg.get("episodes", {}).items():
        if ep_filter and ep_id not in ep_filter:
            continue
        if ep_cfg.get("locked"):
            print(f"[SKIP LOCKED] {ep_id}", flush=True)
            continue

        bgm_cfg = ep_cfg.get("bgm", {})
        wav_path = resolve_bgm_path(ep_id, ep_cfg, root)
        start_sec = float(bgm_cfg.get("start_sec", 0.0))
        duration = float(bgm_cfg.get("duration", 32.0))
        drop_sec = float(bgm_cfg.get("drop_sec", 6.0))
        fade_in = float(bgm_cfg.get("fade_in", 0.15))
        fade_out = float(bgm_cfg.get("fade_out", 1.2))
        target_lufs = float(bgm_cfg.get("lufs", -14.0))

        hook_wav = work_dir / f"{ep_id}_bgm_master.wav"
        af = (
            f"loudnorm=I={target_lufs:.1f}:TP=-1.0:LRA=8,"
            f"afade=t=in:st=0:d={fade_in:.3f},"
            f"afade=t=out:st={max(0.1, duration - fade_out):.3f}:d={fade_out:.3f}"
        )
        subprocess.run([
            ff, "-y",
            "-ss", f"{start_sec:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(wav_path),
            "-af", af,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(hook_wav),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        y, sr = librosa.load(str(hook_wav), sr=22050, mono=True)
        _, y_perc = librosa.effects.hpss(y)
        hop = 256  # ~11.6ms temporal precision
        onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)
        onset_norm = np.clip(onset_env / (np.percentile(onset_env, 98) + 1e-6), 0.0, 1.5)

        # 30-160Hz sub-bass kick-drum impact envelope for beat-reactive zoom & equalizer
        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
        bass_mask = (freqs >= 30) & (freqs <= 160)
        bass_env = np.mean(S[bass_mask, :], axis=0)
        bass_diff = np.maximum(0.0, np.diff(bass_env, prepend=bass_env[0]))
        bass_punch = np.clip(bass_diff / (np.percentile(bass_diff, 97) + 1e-6), 0.0, 1.5)

        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop, tightness=120
        )
        bpm = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
        env_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop)

        snapped_beats = []
        beat_strengths = []
        for bt in beat_times:
            win = np.where(np.abs(env_times - bt) <= 0.045)[0]
            if len(win):
                bi = win[np.argmax(onset_env[win])]
                snapped_beats.append(round(float(env_times[bi]), 4))
                beat_strengths.append(round(float(onset_norm[bi]), 3))
            else:
                snapped_beats.append(round(float(bt), 4))
                beat_strengths.append(0.5)

        n_frames = int(round(duration * fps))
        frame_t = np.arange(n_frames) / float(fps)
        frame_bass = np.interp(frame_t, env_times, bass_punch)
        frame_onset = np.interp(frame_t, env_times, onset_norm)

        drop_aligned = nearest_beat(snapped_beats, drop_sec, max_dist=0.25)
        acts = ep_cfg.get("acts") or default_4act_plan(duration, drop_aligned, bpm)
        cuts = build_phrase_cuts(snapped_beats, duration, acts, drop_aligned)
        durs = [round(cuts[i + 1] - cuts[i], 2) for i in range(len(cuts) - 1)]

        out_data[ep_id] = {
            "id": ep_id,
            "platform": ep_cfg.get("platform", ""),
            "title": ep_cfg.get("title", ep_id),
            "artist": ep_cfg.get("artist", ""),
            "subtitle": ep_cfg.get("subtitle", ""),
            "tag": ep_cfg.get("tag", ""),
            "duration": duration,
            "fps": fps,
            "hook_wav": str(hook_wav),
            "bpm": round(bpm, 2),
            "drop_sec": drop_sec,
            "drop_aligned": round(drop_aligned, 4),
            "n_frames": n_frames,
            "beats": snapped_beats,
            "beat_strengths": beat_strengths,
            "cuts": cuts,
            "num_shots": len(cuts) - 1,
            "frame_bass": [round(float(x), 3) for x in frame_bass],
            "frame_onset": [round(float(x), 3) for x in frame_onset],
        }
        print(
            f"[GRID] {ep_id:8s} | {ep_cfg.get('title', ep_id):22s} | BPM={bpm:5.1f} | "
            f"drop={drop_aligned:5.2f}s | shots={len(durs):2d} | "
            f"avg={duration/len(durs):.2f}s (min={min(durs):.2f}s max={max(durs):.2f}s)",
            flush=True,
        )

    grid_path.write_text(json.dumps(out_data, ensure_ascii=False), encoding="utf-8")
    print(f"Saved beat grids: {grid_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze BGM hooks, master -14 LUFS WAV, and build 4-act beat grids.")
    ap.add_argument("--project", required=True, help="Path to project.json")
    ap.add_argument("--mode", choices=["audition", "grid"], required=True)
    ap.add_argument("--ep", nargs="*", help="Filter to specific episode IDs")
    args = ap.parse_args()

    proj_path = Path(args.project).resolve()
    cfg = json.loads(proj_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("workspace", proj_path.parent)).resolve()
    ff = get_ffmpeg()
    ep_filter = set(args.ep) if args.ep else None

    if args.mode == "audition":
        run_audition(cfg, root, ff, ep_filter)
    else:
        run_grid(cfg, root, ff, ep_filter)


if __name__ == "__main__":
    main()
