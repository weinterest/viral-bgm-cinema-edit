# V3 All-Star Director Standards, QC Rubric & Troubleshooting

## 1. Creative & Narrative Quality Standards

1. **Unified Aesthetic World (No Clashing Styles)**:
   - Keep every episode inside one cohesive visual universe (e.g. pure HK action cinema, pure Chinese fantasy animation, pure Japanese anime, pure live-action winter romance).
   - Never mix 2D anime and live-action randomly inside one montage unless explicitly requested as a multiverse theme.
2. **All-Star Source Breadth & Iconic-Only Selection**:
   - Target **6–10 distinct iconic movies/shows** and **20–28 unique shots** per 30–38s edit.
   - Reject ordinary transitional filler AND excessive empty landscape/building wallpapers (pretty backgrounds without recognizable character faces, iconic actions, or story payoff dilute memorability). Every cut must carry an instant-recognition memory hook.
   - **Hard Zero-Repeat Policy**: 0 duplicate shot IDs inside an episode; 0 cross-episode clip overlap across a batch (including zero reuse from any `"locked": true` accepted baseline episode).
3. **4-Act Director Narrative Arc**:
   - **Act 1 (Setup / Build-up)**: 3–5 slightly slower atmospheric shots (`1.4–2.0s` each) matching intro melody/vocals and carrying the intro title card cleanly before the main drop.
   - **Act 2 (Drop / Theme Reveal)**: Exact beat-locked `drop_boom` + kinetic `drop_text` banner right on the musical drop/chorus entry; rhythmic 2–3 beat cuts (`1.1–1.5s`).
   - **Act 3 (Climax Escalation)**: Highest-energy iconic action/emotion payoffs; tighter rhythmic phrasing (`0.9–1.2s`) with selective `snap_zoom` and directional `whip_left`/`whip_right` accents.
   - **Act 4 (Unforgettable Mic-Drop Finale)**: Never end on generic scenery or dark unrecognizable silhouettes! Reserve the single greatest emotional/character payoff in the edit for the final 2–3 shots (e.g. a famous farewell smile, iconic reunion gaze, tearful triumph, or full-circle callback to Act 1), optionally paired with a sleek lower-third `epilogue_text` / `epilogue_sub` closing whisper card over the final ~2.5s.

---

## 2. Anti-Watermark, Anti-Subtitle & Typography Rules

- **Top-corner platform logos** (e.g. Bilibili / TV station stamps): Usually sit within top `7%` of source frames. In `16:9`, `bar_h=88` (`8.1%`) masks most top-corner stamps automatically; for stubborn stamps, add per-shot `trim: [0.07, 0.0, 0.0, 0.0]`.
- **Hardcoded bottom subtitles**: Trim bottom `13%–16%` (`trim: [0.0, 0.15, 0.0, 0.0]`). For larger stacked bilingual subtitles or end-slate banners, use `trim: [0.04, 0.24, 0.0, 0.0]` to re-center the hero subject cleanly.
- **Vertical split-screen / left-margin text**: Trim left `12%–18%` (`trim: [0.0, 0.0, 0.16, 0.0]`).
- **Zero Tofu (`□`) Guarantee**:
  - Never insert special symbols like `♪` into `music_label` or `tag` (many CJK UI fonts lack `♪`; the live 4-bar audio spectrum already indicates music!).
  - `env_utils.resolve_font_for_text()` validates every codepoint via `fontTools` and strips missing glyphs automatically.

---

## 3. Mandatory Visual & Audio QC Checklist (Stage 6)

Inspect BOTH `qc_<ep>_<aspect>_grid.jpg` (`MediaResolution="high"`) AND `qc_<ep>_<aspect>_review.mp4` (`FPS=1`, `MediaResolution="low"`, `ContentLayers=["frames", "audio"]`; max 2 review videos per turn):

- [ ] **Resolution & Spec**: `1920×1080` (16:9) or `1080×1920` (9:16), `30.0 fps`, audio stream present (`48kHz stereo AAC`), duration matches mastered hook.
- [ ] **Beat Sync & Hook Timing**: Intro title clears before the main drop; `drop_boom` and `drop_text` land precisely on the chorus/bass impact; cuts ride the musical groove without feeling frantic or off-beat.
- [ ] **Clean Frames**: Zero residual hardcoded subtitles, zero corner/mid-frame watermarks, zero black letterbox edges, zero tofu `□` boxes.
- [ ] **Thematic Consistency**: Zero off-season/off-genre frames (e.g. spring cherry blossoms in a winter Christmas cut).
- [ ] **Chunk Join Continuity**: Zero flashes, freezes, or timestamp glitches across 5-shot chunk boundaries.
- [ ] **Locked Baselines Intact**: Confirm timestamps/sizes of all `"locked": true` baseline files remained untouched.

---

## 4. Known Pitfalls & Built-In Engineering Fixes

| Symptom | Root Cause | Built-In Fix |
| :--- | :--- | :--- |
| `ArrayMemoryError` / `OpenBLAS error` / FFmpeg `BrokenPipeError` on Windows | Host virtual commit ceiling + OpenBLAS/OpenCV spawning 16–32 thread buffers + `np.mgrid` `int64` allocation | `enforce_low_commit_env()` (`OPENBLAS_NUM_THREADS=1`, `cv2.setNumThreads(1)`), separable 1D `build_vignette`, 2-frame `ShotFrameStreamer`, lazy worker import, 5-shot hashed chunks with 6 auto-retries. If a machine is extremely memory-constrained, lower `--chunk-size 3`. |
| Extremely slow scouting / decoding (>15s per clip) | Downloaded `av01` (AV1) stream decoded on CPU via `libaom-av1` | `fetch_media.py` strictly prefers `vcodec^=avc1` / `hev` before falling back to generic `mp4`. |
| Frame-rate explosion on 60fps / VFR clips | Decoder emits 60+ fps into fixed-count buffer | `ShotFrameStreamer` locks decoder output with `-r <fps>` and reads monotonically 1 frame at a time. |
| `scipy` ABI crash on NumPy 2.x environments | Binary mismatch in some Conda/pip installs | Pipeline never imports `scipy` directly; uses `numpy`, `cv2`, `PIL`, and `librosa`. |
| Single bad shot spotted during final QC | Residual subtitle/watermark on 1 frame | Edit only that shot's `[id, trim, trans]` in `project.json` and re-run `run_pipeline.py --ep <ep>`: SHA-256 chunk caching rebuilds ONLY that 5-shot chunk in ~15–20s. |
