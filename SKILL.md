---
name: viral-bgm-cinema-edit
description: >-
  End-to-end cross-platform (Windows/macOS/Linux; 16:9 horizontal & 9:16 vertical)
  automated workflow for producing beat-synced 1080P+ HD cinematic movie/anime
  montage edits for trending BGM tracks on Douyin, TikTok, Xiaohongshu, Bilibili,
  Reels, and Shorts. Use when the user asks to discover trending BGMs, cut
  beat-synced movie/anime AMV/MAD edits, build viral short-video montages, or
  batch-produce 1080P horizontal/vertical rhythm edits with visual & audio QC.
---

# Viral BGM Cinema Edit — End-to-End Automated Pipeline

Produce studio-grade **`1080×1920` (9:16 vertical — DEFAULT for Douyin / TikTok / Xiaohongshu / Reels / Shorts)** and/or `1920×1080` (16:9 horizontal)
beat-synced cinematic movie/anime edits driven by a single declarative `project.json`
manifest. Encodes the **V3 All-Star Director Standard**: 4-act narrative arc,
6–10 iconic same-universe sources per video, 20–28 unique peak shots, 0 internal
repeats, 0 cross-video reuse, `-14 LUFS` mastered audio, zero-tofu CJK/Latin
typography, content-hashed checkpointed chunk rendering, and mandatory visual + audio QC.

## Prerequisites & Cross-Platform Setup

Check runtime readiness (FFmpeg, Python packages, OS fonts) on Windows, macOS, or Linux:

```bash
python ./scripts/env_utils.py
```

Required Python packages: `opencv-python`, `numpy`, `pillow`, `librosa`, `yt-dlp`,
`fonttools`, and `imageio-ffmpeg` (if `ffmpeg` is not on `PATH`).

> **Cross-OS Portability**: All scripts use `sys.executable`, auto-resolve `ffmpeg`
> (`$FFMPEG_BINARY` -> `PATH` -> `imageio-ffmpeg`), auto-discover CJK/Latin system
> fonts with `fontTools` glyph verification, and enforce single-thread OpenBLAS/OpenCV
> to prevent virtual memory commit spikes. Copy this skill folder to `~/.agents/skills/`
> (or `~/.gemini/config/skills/` in Antigravity) on any Windows, macOS, or Linux machine.

---

## 6-Stage Production Workflow

### Stage 0 — Initialize `project.json` & Discover Trending BGMs

1. If the user asks for current trending BGMs (Douyin / TikTok / Xiaohongshu / Bilibili),
   run web search for the latest chart hits and confirm the track lineup, vibe, and target
   aspect ratio (**default `9:16` vertical `1080×1920` for Douyin** unless the user
   explicitly asks for `16:9` or `both`).
2. Copy [project_config.example.json](./examples/project_config.example.json) into the
   target workspace as `project.json` and populate each episode's `title`, `artist`,
   `bgm.source`, `style_preset` (see [style-presets.md](./references/style-presets.md)),
   `aspect`, and `clips` list (target **6–10 iconic same-universe sources** per episode —
   never mix clashing aesthetics like live-action and 2D anime in the same edit).
3. Mark any already-accepted baseline episodes with `"locked": true` so the pipeline
   strictly protects them from modification or clip overlap.

### Stage 1 — Fetch BGM & HD Clips

```bash
python ./scripts/fetch_media.py --project /path/to/project.json --workers 4
```

- Automatically prioritizes H.264 (`avc1`) / HEVC (`hev`) over software-decoded AV1
  (`av01`) for 5–10x faster scouting and rendering.
- Accepts Bilibili BV IDs, YouTube/web URLs, or local media file paths.

### Stage 2 — Ear-Audition BGM & Generate 4-Act Beat Grids

1. Scan tracks and export compact audition MP3s:
   ```bash
   python ./scripts/analyze_beats.py --project /path/to/project.json --mode audition
   ```
2. **Mandatory Ear Audition**: Inspect `work/<ep>_audition.mp3` with `read_file`
   (`AudioOptions`) to verify the exact viral chorus hook `start_sec`, `duration`
   (typically `30–38s`), and explosive `drop_sec`. Update `project.json` with those exact
   timings and (optionally) custom 4-act pacing `acts`.
3. Master `-14 LUFS` 48kHz stereo WAVs and compute snapped beats + 30–160Hz kick-bass
   envelopes + 4-act cut grids (`work/beat_grids.json`):
   ```bash
   python ./scripts/analyze_beats.py --project /path/to/project.json --mode grid
   ```

### Stage 3 — Scout HD Clips & Visually Inspect Contact-Sheet Boards

```bash
python ./scripts/scout_clips.py --project /path/to/project.json --workers 4
```

- Rejects sub-HD sources (`max(w,h) < 1440` or `min(w,h) < 720` by default).
- Auto-detects letterbox bars, extracts up to 7 diverse peak-motion windows per source,
  round-robin interleaves across all sources, and renders `qc/board_<ep>.jpg` (and `_p2.jpg`
  if >36 candidates).
- Use `--append` when adding more movies later so existing shot IDs stay stable and new
  candidates append starting at `#100`.
- **Mandatory Eyes-On Rule (Zero Blind Cutting)**: Inspect EVERY `qc/board_<ep>*.jpg`
  at `high` resolution via `read_file` before writing the storyboard.

### Stage 4 — Author 4-Act Iconic Storyboard & Run Hard Audit

Populate each episode's `"storyboard"` array in `project.json` with exact shot count
matching `beat_grids.json["<ep>"]["num_shots"]`. Format per entry:
`[shot_id, [trim_top, trim_bottom, trim_left, trim_right] | null, transition | null]`.

Follow [quality-rubric.md](./references/quality-rubric.md) for 4-act narrative structure,
iconic-only selection, and subtitle/watermark trim recipes. Verify zero repeats, zero
cross-episode overlap, and source breadth before rendering:

```bash
python ./scripts/run_pipeline.py --project /path/to/project.json --audit-only
```

### Stage 5 — Content-Hashed Checkpointed Render

```bash
# Default: 9:16 vertical 1080x1920 (Douyin / TikTok / Xiaohongshu / Reels / Shorts)
python ./scripts/run_pipeline.py --project /path/to/project.json
# Optional horizontal 16:9 or dual-format output:
python ./scripts/run_pipeline.py --project /path/to/project.json --aspect 16:9
python ./scripts/run_pipeline.py --project /path/to/project.json --aspect both
```

- Renders in 5-shot checkpointed micro-chunks (`work/segs/`) with SHA-256 content hashes,
  lazy worker imports (`<20MB` parent footprint), 2-frame streaming decode, and automatic
  retry on transient OS memory spikes.
- Concatenates losslessly (`-c:v copy`), muxes `-14 LUFS` 48kHz 192k AAC audio with
  `+faststart`, and automatically invokes [verify_qc.py](./scripts/verify_qc.py).

### Stage 6 — Mandatory Dual Visual + Audio QC & Instant Partial Polish

1. Inspect `qc/qc_<ep>_<aspect>_grid.jpg` (`high`) AND `qc/qc_<ep>_<aspect>_review.mp4`
   (`FPS=1`, `low`, `frames+audio` — max 2 review videos per turn) via `read_file`.
2. Check every deliverable against the checklist in [quality-rubric.md](./references/quality-rubric.md):
   beat alignment, iconic-only visuals, zero stray subtitles/watermarks/tofu glyphs,
   unified aesthetic world, and seamless chunk joins.
3. **15-Second Partial Polish**: If any single shot has a residual subtitle, watermark,
   or off-theme frame, adjust ONLY that shot's `trim` or `id` in `project.json` and re-run
   `run_pipeline.py --project project.json --ep <ep>`. Content hashing automatically
   re-renders ONLY the affected 5-shot chunk, reuses all other chunks in 0s, and re-runs QC.
   Always re-verify the patched time window via `read_file` before final delivery.

---

## Reference Index

- [scripts/env_utils.py](./scripts/env_utils.py) — Cross-platform FFmpeg, font/glyph check, and low-commit guards
- [scripts/fetch_media.py](./scripts/fetch_media.py) — Multi-source BGM & H.264/HEVC HD clip fetcher
- [scripts/analyze_beats.py](./scripts/analyze_beats.py) — Hook auditioning, `-14 LUFS` mastering & 4-act beat grids
- [scripts/scout_clips.py](./scripts/scout_clips.py) — Parallel HD letterbox crop, window probing & visual boards
- [scripts/cinema_engine.py](./scripts/cinema_engine.py) — 16:9 / 9:16 streaming render engine & 8 color LUTs
- [scripts/run_pipeline.py](./scripts/run_pipeline.py) — Hard audit, content-hashed chunk renderer & lossless muxer
- [scripts/verify_qc.py](./scripts/verify_qc.py) — 12-panel HD grid, A/V review proxy & quantitative spec audit
- [references/style-presets.md](./references/style-presets.md) — Color grading LUTs, transitions & platform aspect guides
- [references/quality-rubric.md](./references/quality-rubric.md) — V3 director standards, QC checklist & troubleshooting
- [examples/project_config.example.json](./examples/project_config.example.json) — Declarative project manifest template
