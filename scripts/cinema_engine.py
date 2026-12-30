#!/usr/bin/env python3
"""
Cross-platform 1080P Streaming Beat-Synced Cinema Rendering Engine.
Supports both 16:9 horizontal (1920x1080) and 9:16 vertical (1080x1920)
with ultra-low memory commit (<180MB per worker), 8 cinema color presets,
velocity ramps, whip-pan/dissolve/drop-boom transitions, zero-tofu CJK/Latin
typography, and optional winter snow bokeh particles.
"""
import gc
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import (
    enforce_low_commit_env,
    get_ffmpeg,
    resolve_font_for_text,
    strip_unsupported_symbols,
)

enforce_low_commit_env()
import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASPECT_PRESETS = {
    "16:9": {"width": 1920, "height": 1080, "bar_h": 88,  "vertical": False},
    "9:16": {"width": 1080, "height": 1920, "bar_h": 150, "vertical": True},
}

STYLE_PRESETS = {
    "hk_noir": {
        "grade": "hk_noir",
        "grain": 2.6,
        "flash_rgb": [255, 220, 175],
        "accent_rgb": [255, 90, 50],
        "shake_mult": 0.78,
        "rgb_split": 4,
        "zoom_mult": 1.05,
        "snow": False,
        "title_font_role": "bold_cn",
        "transition_mode": "dynamic",
    },
    "sweet_pastel": {
        "grade": "sweet_pastel",
        "grain": 1.8,
        "flash_rgb": [255, 240, 245],
        "accent_rgb": [255, 130, 175],
        "shake_mult": 0.45,
        "rgb_split": 2,
        "zoom_mult": 1.10,
        "snow": False,
        "title_font_role": "round_cn",
        "transition_mode": "dynamic",
    },
    "guofeng_jade": {
        "grade": "guofeng_jade",
        "grain": 1.8,
        "flash_rgb": [255, 232, 185],
        "accent_rgb": [235, 185, 85],
        "shake_mult": 0.55,
        "rgb_split": 3,
        "zoom_mult": 1.00,
        "snow": False,
        "title_font_role": "serif_cn",
        "transition_mode": "dynamic",
    },
    "indie_warm": {
        "grade": "indie_warm",
        "grain": 2.0,
        "flash_rgb": [255, 248, 225],
        "accent_rgb": [255, 195, 65],
        "shake_mult": 0.45,
        "rgb_split": 2,
        "zoom_mult": 0.95,
        "snow": False,
        "title_font_role": "en_bold",
        "transition_mode": "dynamic",
    },
    "starlight_dream": {
        "grade": "starlight_dream",
        "grain": 1.4,
        "flash_rgb": [230, 245, 255],
        "accent_rgb": [110, 210, 255],
        "shake_mult": 0.35,
        "rgb_split": 2,
        "zoom_mult": 0.95,
        "snow": False,
        "title_font_role": "en_bold",
        "transition_mode": "dynamic",
    },
    "winter_gold": {
        "grade": "winter_gold",
        "grain": 1.8,
        "flash_rgb": [255, 242, 220],
        "accent_rgb": [255, 215, 130],
        "shake_mult": 0.12,
        "rgb_split": 0,
        "zoom_mult": 0.72,
        "snow": True,
        "title_font_role": "en_serif",
        "transition_mode": "romantic",
    },
    "cyber_neon": {
        "grade": "cyber_neon",
        "grain": 2.2,
        "flash_rgb": [190, 245, 255],
        "accent_rgb": [0, 235, 255],
        "shake_mult": 0.72,
        "rgb_split": 5,
        "zoom_mult": 1.08,
        "snow": False,
        "title_font_role": "en_bold",
        "transition_mode": "dynamic",
    },
    "retro_film": {
        "grade": "retro_film",
        "grain": 3.0,
        "flash_rgb": [255, 236, 200],
        "accent_rgb": [240, 170, 90],
        "shake_mult": 0.25,
        "rgb_split": 1,
        "zoom_mult": 0.85,
        "snow": False,
        "title_font_role": "serif_cn",
        "transition_mode": "romantic",
    },
}


def build_grade_luts(grade_name: str) -> np.ndarray:
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)

    def scurve(v, strength=0.18):
        return np.clip(v + strength * np.sin(2.0 * np.pi * v) * (-0.5), 0.0, 1.0)

    if grade_name == "hk_noir":
        r = np.clip(scurve(x, 0.28) * 1.06 + 0.015 * (x ** 1.6), 0, 1)
        g = np.clip(scurve(x, 0.24) * 1.00 + 0.020 * (1 - x) * x, 0, 1)
        b = np.clip(scurve(x, 0.22) * 0.94 + 0.055 * ((1 - x) ** 1.8), 0, 1)
    elif grade_name == "sweet_pastel":
        r = np.clip(0.03 + scurve(x, 0.14) * 1.04, 0, 1)
        g = np.clip(0.025 + scurve(x, 0.12) * 1.00, 0, 1)
        b = np.clip(0.035 + scurve(x, 0.10) * 0.97, 0, 1)
    elif grade_name == "guofeng_jade":
        r = np.clip(scurve(x, 0.25) * 1.05 + 0.03 * (x ** 2), 0, 1)
        g = np.clip(scurve(x, 0.22) * 1.02 + 0.025 * (1 - x) * x, 0, 1)
        b = np.clip(scurve(x, 0.20) * 0.96 + 0.035 * ((1 - x) ** 1.6), 0, 1)
    elif grade_name == "indie_warm":
        r = np.clip(0.015 + scurve(x, 0.22) * 1.05, 0, 1)
        g = np.clip(0.010 + scurve(x, 0.20) * 1.01, 0, 1)
        b = np.clip(0.008 + scurve(x, 0.18) * 0.94, 0, 1)
    elif grade_name == "starlight_dream":
        r = np.clip(0.015 + scurve(x, 0.20) * 1.02 + 0.02 * (x ** 2), 0, 1)
        g = np.clip(0.015 + scurve(x, 0.18) * 1.02, 0, 1)
        b = np.clip(0.030 + scurve(x, 0.16) * 1.06, 0, 1)
    elif grade_name == "winter_gold":
        r = np.clip(0.020 + scurve(x, 0.18) * 1.05 + 0.03 * (x ** 1.8), 0, 1)
        g = np.clip(0.020 + scurve(x, 0.16) * 1.01, 0, 1)
        b = np.clip(0.035 + scurve(x, 0.14) * 1.02 + 0.03 * ((1 - x) ** 1.7), 0, 1)
    elif grade_name == "cyber_neon":
        r = np.clip(scurve(x, 0.26) * 1.03 + 0.035 * ((1 - x) ** 1.6) * x, 0, 1)
        g = np.clip(scurve(x, 0.22) * 0.99 + 0.030 * (x ** 1.4), 0, 1)
        b = np.clip(0.025 + scurve(x, 0.22) * 1.06, 0, 1)
    elif grade_name == "retro_film":
        r = np.clip(0.035 + scurve(x, 0.16) * 1.03, 0, 1)
        g = np.clip(0.028 + scurve(x, 0.15) * 0.98, 0, 1)
        b = np.clip(0.022 + scurve(x, 0.14) * 0.90 + 0.035 * ((1 - x) ** 1.9), 0, 1)
    else:
        r = g = b = x

    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    lut[:, 0, 0] = np.clip(b * 255.0, 0, 255).astype(np.uint8)
    lut[:, 0, 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    lut[:, 0, 2] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
    return lut


def build_vignette(w: int, h: int, strength: float = 0.26) -> np.ndarray:
    """Separable 1D broadcast vignette (~7.9MB total, zero int64 mgrid spike)."""
    nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    r2 = nx * nx + ny * ny
    np.clip((r2 - 0.35) / 1.45, 0.0, 1.0, out=r2)
    r2 **= 1.6
    r2 *= np.float32(-strength)
    r2 += np.float32(1.0)
    return r2[:, :, None]


class ShotFrameStreamer:
    """
    Ultra-low-RAM (~12MB flat) monotonic 1080P shot streamer.
    Reads decoded frames 1-by-1 from FFmpeg pipe locked to `-r <fps>`,
    keeping ONLY (f_prev, f_curr) in preallocated buffers.
    """
    def __init__(self, ff: str, path: str, crop: list[int], t0: float, t1: float,
                 needed_times: list[float], shared_bufs: tuple, w: int, h: int, fps: int):
        self.dec_fps = float(fps)
        self.w = w
        self.h = h
        self.fb = w * h * 3
        self.needed_times = needed_times
        x0, y0, x1, y1 = crop
        cw, ch = max(16, x1 - x0), max(16, y1 - y0)
        cw -= cw % 2
        ch -= ch % 2
        t_lo = min(needed_times) if needed_times else t0
        t_hi = max(needed_times) if needed_times else t1
        self.t_start = max(0.0, t_lo - 0.06)
        span = min(4.5, max(0.30, (t_hi - self.t_start) + 0.14))
        # Center-weighted cover crop (0.44 vertical bias preserves heads/eyes nicely!)
        vf = (
            f"crop={cw}:{ch}:{x0}:{y0},"
            f"scale={w}:{h}:force_original_aspect_ratio=increase:force_divisible_by=2:flags=lanczos,"
            f"crop={w}:{h}:(in_w-{w})/2:(in_h-{h})*0.44"
        )
        cmd = [
            ff, "-threads", "1",
            "-ss", f"{self.t_start:.3f}", "-t", f"{span:.3f}",
            "-i", path, "-vf", vf,
            "-r", f"{self.dec_fps:.3f}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.cur_idx = -1
        self.buf_a, self.buf_b, self.blend_dst = shared_bufs
        self.f_prev = None
        self.f_curr = None
        self.eof = False
        self._advance()

    def _read_exact(self, target_arr: np.ndarray) -> bool:
        mv = memoryview(target_arr).cast("B")
        got = 0
        while got < self.fb:
            n = self.proc.stdout.readinto(mv[got:])
            if not n:
                return False
            got += n
        return True

    def _advance(self) -> bool:
        if self.eof:
            return False
        nxt = self.buf_a if (self.f_curr is self.buf_b or self.f_curr is None) else self.buf_b
        if not self._read_exact(nxt):
            self.eof = True
            return False
        self.f_prev = self.f_curr
        self.f_curr = nxt
        self.cur_idx += 1
        return True

    def get_frame(self, out_idx: int) -> np.ndarray:
        if self.f_curr is None:
            return np.zeros((self.h, self.w, 3), dtype=np.uint8)
        ts = self.needed_times[min(out_idx, len(self.needed_times) - 1)]
        rel_f = max(0.0, (ts - self.t_start) * self.dec_fps)
        i0 = int(math.floor(rel_f))
        i1 = i0 + 1
        frac = rel_f - i0
        while self.cur_idx < i1 and not self.eof:
            self._advance()
        if self.cur_idx == i1 and self.f_prev is not None:
            if frac < 0.08:
                return self.f_prev
            if frac > 0.92:
                return self.f_curr
            cv2.addWeighted(self.f_prev, 1.0 - frac, self.f_curr, frac, 0.0, dst=self.blend_dst)
            return self.blend_dst
        return self.f_curr

    def close(self) -> None:
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.f_prev = None
        self.f_curr = None


def velocity_ramp_times(t0: float, t1: float, n_out: int, fps: int, mode: str = "agile_ramp") -> list[float]:
    avail = max(0.25, t1 - t0)
    u = np.linspace(0.0, 1.0, max(2, n_out), dtype=np.float64)
    if mode == "agile_ramp":
        s = u + (0.52 / (2.0 * math.pi)) * np.sin(2.0 * math.pi * u)
        span = min(avail, (n_out / fps) * 1.12)
    elif mode == "burst_fast":
        s = u + (0.35 / (2.0 * math.pi)) * np.sin(2.0 * math.pi * u)
        span = min(avail, (n_out / fps) * 1.30)
    else:
        s = u
        span = min(avail, (n_out / fps) * 0.92)
    slack = max(0.0, avail - span)
    base_t = t0 + slack * 0.25
    return [base_t + float(val) * span for val in s]


def affine_camera(frame: np.ndarray, zoom: float = 1.0, tx: float = 0.0, ty: float = 0.0,
                  rot_deg: float = 0.0, dst: np.ndarray | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    if abs(zoom - 1.0) < 1e-4 and abs(tx) < 0.2 and abs(ty) < 0.2 and abs(rot_deg) < 0.02:
        return frame
    min_z = 1.0 + (abs(tx) / (w * 0.5)) + (abs(ty) / (h * 0.5)) + abs(rot_deg) * 0.022
    z = max(zoom, min_z)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, z)
    M[0, 2] += tx
    M[1, 2] += ty
    if dst is not None:
        cv2.warpAffine(frame, M, (w, h), dst=dst, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return dst
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_rgb_split(frame: np.ndarray, shift_px: float, dst: np.ndarray | None = None) -> np.ndarray:
    s = int(round(shift_px))
    if s <= 0:
        return frame
    out = dst if dst is not None else frame.copy()
    if dst is not None:
        np.copyto(out, frame)
    out[:, s:, 2] = frame[:, :-s, 2]
    out[:, :-s, 0] = frame[:, s:, 0]
    return out


def directional_blur(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    mag = int(max(abs(dx), abs(dy)))
    if mag < 3:
        return frame
    k = min(35, mag | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    if abs(dx) >= abs(dy):
        kernel[k // 2, :] = 1.0 / k
    else:
        kernel[:, k // 2] = 1.0 / k
    return cv2.filter2D(frame, -1, kernel)


def whip_transition(f_prev: np.ndarray, f_next: np.ndarray, progress: float, direction: str = "left") -> np.ndarray:
    h, w = f_next.shape[:2]
    p = 3 * progress * progress - 2 * progress * progress * progress
    blur_amt = int(28 * math.sin(math.pi * progress))
    canvas = np.empty_like(f_next)

    if direction == "left":
        shift = int(round(w * p))
        if shift <= 0:
            return f_prev
        if shift >= w:
            return f_next
        canvas[:, : w - shift] = f_prev[:, shift:]
        canvas[:, w - shift :] = f_next[:, :shift]
        return directional_blur(canvas, blur_amt, 0)
    if direction == "right":
        shift = int(round(w * p))
        if shift <= 0:
            return f_prev
        if shift >= w:
            return f_next
        canvas[:, shift:] = f_prev[:, : w - shift]
        canvas[:, :shift] = f_next[:, w - shift :]
        return directional_blur(canvas, blur_amt, 0)
    if direction == "up":
        shift = int(round(h * p))
        if shift <= 0:
            return f_prev
        if shift >= h:
            return f_next
        canvas[: h - shift, :] = f_prev[shift:, :]
        canvas[h - shift :, :] = f_next[:shift, :]
        return directional_blur(canvas, 0, blur_amt)
    shift = int(round(h * p))
    if shift <= 0:
        return f_prev
    if shift >= h:
        return f_next
    canvas[shift:, :] = f_prev[: h - shift, :]
    canvas[:shift, :] = f_next[h - shift :, :]
    return directional_blur(canvas, 0, blur_amt)


def _fit_font(draw: ImageDraw.ImageDraw, text: str, font_path: str | None, max_size: int, max_width: int) -> ImageFont.FreeTypeFont:
    size = max_size
    while size >= 20:
        try:
            f = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
        except Exception:
            return ImageFont.load_default()
        tb = draw.textbbox((0, 0), text, font=f)
        if (tb[2] - tb[0]) <= max_width:
            return f
        size -= 4
    return ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()


def render_title_overlay_rgba(
    w: int, h: int, title: str, subtitle: str, tag: str,
    title_font_role: str, accent_rgb: tuple[int, int, int],
    extra_font_dirs: list[str] | None = None, explicit_font: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    vert = h > w

    fp_title = resolve_font_for_text(title, title_font_role, extra_font_dirs, explicit_font)
    fp_sub = resolve_font_for_text(subtitle, "ui_cn", extra_font_dirs)
    fp_tag = resolve_font_for_text(tag, "ui_cn", extra_font_dirs)

    title = strip_unsupported_symbols(title, fp_title)
    subtitle = strip_unsupported_symbols(subtitle, fp_sub)
    tag = strip_unsupported_symbols(tag, fp_tag)

    f_title = _fit_font(draw, title, fp_title, 86 if vert else 116, int(w * 0.84))
    f_sub = _fit_font(draw, subtitle, fp_sub, 28 if vert else 34, int(w * 0.86))
    f_tag = _fit_font(draw, tag, fp_tag, 22 if vert else 23, int(w * 0.76))

    cy = int(h * (0.45 if vert else 0.49))
    if tag:
        tb = draw.textbbox((0, 0), tag, font=f_tag)
        tw_tag, th_tag = tb[2] - tb[0], tb[3] - tb[1]
        px, py = w // 2 - tw_tag // 2 - 20, cy - (96 if vert else 118)
        draw.rounded_rectangle(
            [px, py, px + tw_tag + 40, py + th_tag + 18], radius=18,
            fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 225),
        )
        draw.text((w // 2 - tw_tag // 2, py + 7), tag, font=f_tag, fill=(14, 14, 18, 255))

    tb2 = draw.textbbox((0, 0), title, font=f_title)
    tw2, th2 = tb2[2] - tb2[0], tb2[3] - tb2[1]
    tx2, ty2 = w // 2 - tw2 // 2, cy - (44 if vert else 58)
    for dx, dy, a in [(0, 6, 150), (0, 12, 85), (3, 3, 140)]:
        draw.text((tx2 + dx, ty2 + dy), title, font=f_title, fill=(0, 0, 0, a))
    draw.text((tx2, ty2), title, font=f_title, fill=(255, 255, 255, 255))

    line_w = min(int(w * 0.34), max(180, tw2 // 2))
    draw.rectangle(
        [w // 2 - line_w // 2, ty2 + th2 + 22, w // 2 + line_w // 2, ty2 + th2 + 26],
        fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 230),
    )

    if subtitle:
        tb3 = draw.textbbox((0, 0), subtitle, font=f_sub)
        tw3 = tb3[2] - tb3[0]
        tx3, ty3 = w // 2 - tw3 // 2, ty2 + th2 + 40
        draw.text((tx3 + 2, ty3 + 3), subtitle, font=f_sub, fill=(0, 0, 0, 175))
        draw.text((tx3, ty3), subtitle, font=f_sub, fill=(242, 242, 246, 245))

    arr = np.array(im)
    bgr = arr[:, :, [2, 1, 0]].copy()
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def render_drop_banner_rgba(
    w: int, h: int, drop_text: str, drop_sub: str,
    title_font_role: str, accent_rgb: tuple[int, int, int],
    extra_font_dirs: list[str] | None = None, explicit_font: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    vert = h > w

    fp_main = resolve_font_for_text(drop_text, title_font_role, extra_font_dirs, explicit_font)
    fp_sub = resolve_font_for_text(drop_sub, "en_bold", extra_font_dirs)
    drop_text = strip_unsupported_symbols(drop_text, fp_main)
    drop_sub = strip_unsupported_symbols(drop_sub, fp_sub)

    f_main = _fit_font(draw, drop_text, fp_main, 82 if vert else 108, int(w * 0.84))
    f_sub = _fit_font(draw, drop_sub, fp_sub, 24 if vert else 28, int(w * 0.84))

    tb = draw.textbbox((0, 0), drop_text, font=f_main)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx, ty = w // 2 - tw // 2, h // 2 - th // 2 - 22
    for dx, dy, a in [(0, 6, 170), (4, 4, 150)]:
        draw.text((tx + dx, ty + dy), drop_text, font=f_main, fill=(0, 0, 0, a))
    draw.text((tx, ty), drop_text, font=f_main, fill=(255, 255, 255, 255))

    if drop_sub:
        tb2 = draw.textbbox((0, 0), drop_sub, font=f_sub)
        tw2 = tb2[2] - tb2[0]
        tx2, ty2 = w // 2 - tw2 // 2, ty + th + 20
        draw.text((tx2 + 2, ty2 + 2), drop_sub, font=f_sub, fill=(0, 0, 0, 170))
        draw.text((tx2, ty2), drop_sub, font=f_sub, fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 250))

    arr = np.array(im)
    bgr = arr[:, :, [2, 1, 0]].copy()
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def render_music_badge_rgba(
    badge_w: int, music_label: str, extra_font_dirs: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    im = Image.new("RGBA", (badge_w, 44), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    fp = resolve_font_for_text(music_label, "ui_cn", extra_font_dirs)
    label = strip_unsupported_symbols(music_label, fp)
    f = _fit_font(draw, label, fp, 21, badge_w - 56)
    draw.text((46, 9), label, font=f, fill=(238, 238, 244, 225))
    arr = np.array(im)
    bgr = arr[:, :, [2, 1, 0]].copy()
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def alpha_blend_full(frame_bgr: np.ndarray, ov_bgr_u8: np.ndarray, ov_alpha_f32: np.ndarray,
                     opacity: float = 1.0, work_buf: np.ndarray | None = None) -> np.ndarray:
    if opacity <= 0.01:
        return frame_bgr
    if work_buf is not None and work_buf.shape == frame_bgr.shape:
        np.copyto(work_buf, frame_bgr)
        op = np.float32(opacity)
        work_buf *= (np.float32(1.0) - ov_alpha_f32 * op)
        for r0 in range(0, frame_bgr.shape[0], 180):
            r1 = min(frame_bgr.shape[0], r0 + 180)
            work_buf[r0:r1] += ov_bgr_u8[r0:r1].astype(np.float32) * (ov_alpha_f32[r0:r1] * op)
        np.clip(work_buf, 0, 255, out=work_buf)
        np.copyto(frame_bgr, work_buf, casting="unsafe")
        return frame_bgr
    a = ov_alpha_f32 * np.float32(opacity)
    res = frame_bgr.astype(np.float32) * (1.0 - a) + ov_bgr_u8.astype(np.float32) * a
    return np.clip(res, 0, 255).astype(np.uint8)


def render_snow_layer(frame_bgr: np.ndarray, t_sec: float, w: int, h: int, rng_seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(rng_seed)
    n_flakes = 85
    x0 = rng.uniform(0, w, n_flakes)
    y0 = rng.uniform(0, h, n_flakes)
    spd_y = rng.uniform(48, 155, n_flakes)
    spd_x = rng.uniform(-22, 32, n_flakes)
    rad = rng.choice([2, 3, 4, 6], size=n_flakes, p=[0.42, 0.30, 0.18, 0.10])
    phase = rng.uniform(0, 6.28, n_flakes)

    overlay = frame_bgr.copy()
    for i in range(n_flakes):
        cx = int((x0[i] + spd_x[i] * t_sec + 18.0 * math.sin(t_sec * 1.4 + phase[i])) % w)
        cy = int((y0[i] + spd_y[i] * t_sec) % h)
        cv2.circle(overlay, (cx, cy), int(rad[i]), (255, 250, 245), -1, lineType=cv2.LINE_AA)
    return cv2.addWeighted(frame_bgr, 0.62, overlay, 0.38, 0.0)


def render_epilogue_overlay_rgba(
    w: int, h: int, bar_h: int, ep_text: str, ep_sub: str,
    title_font_role: str, accent_rgb: tuple[int, int, int],
    extra_font_dirs: list[str] | None = None, explicit_font: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower-third cinema closing whisper card (lingering finale without blocking faces)."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    vert = h > w
    fp_main = resolve_font_for_text(ep_text, title_font_role, extra_font_dirs, explicit_font)
    fp_sub = resolve_font_for_text(ep_sub, "en_bold", extra_font_dirs)
    ep_text = strip_unsupported_symbols(ep_text, fp_main)
    ep_sub = strip_unsupported_symbols(ep_sub, fp_sub)

    f_main = _fit_font(draw, ep_text, fp_main, 48 if vert else 58, int(w * 0.82))
    f_sub = _fit_font(draw, ep_sub, fp_sub, 20 if vert else 24, int(w * 0.82))
    tb = draw.textbbox((0, 0), ep_text, font=f_main)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = w // 2 - tw // 2
    ty = h - bar_h - (220 if vert else 142)
    for dx, dy, a in [(0, 4, 190), (2, 2, 160), (0, 8, 95)]:
        draw.text((tx + dx, ty + dy), ep_text, font=f_main, fill=(0, 0, 0, a))
    draw.text((tx, ty), ep_text, font=f_main, fill=(255, 255, 255, 248))

    rw = min(int(w * 0.28), max(140, tw // 2))
    draw.rectangle([w // 2 - rw // 2, ty + th + 14, w // 2 + rw // 2, ty + th + 17],
                   fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 225))
    if ep_sub:
        tb2 = draw.textbbox((0, 0), ep_sub, font=f_sub)
        tw2 = tb2[2] - tb2[0]
        tx2, ty2 = w // 2 - tw2 // 2, ty + th + 26
        draw.text((tx2 + 2, ty2 + 2), ep_sub, font=f_sub, fill=(0, 0, 0, 185))
        draw.text((tx2, ty2), ep_sub, font=f_sub, fill=(238, 238, 244, 235))

    arr = np.array(im)
    bgr = arr[:, :, [2, 1, 0]].copy()
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def resolve_style(ep_cfg: dict) -> dict:
    preset_name = ep_cfg.get("style_preset", "indie_warm")
    base = dict(STYLE_PRESETS.get(preset_name, STYLE_PRESETS["indie_warm"]))
    overrides = ep_cfg.get("style", {})
    base.update(overrides)
    base.setdefault("drop_text", ep_cfg.get("drop_text", ep_cfg.get("title", "")))
    base.setdefault("drop_sub", ep_cfg.get("drop_sub", ""))
    base.setdefault("epilogue_text", ep_cfg.get("epilogue_text", ""))
    base.setdefault("epilogue_sub", ep_cfg.get("epilogue_sub", ""))
    artist = ep_cfg.get("artist", "")
    default_music = f"{ep_cfg.get('title', '')} · {artist}".strip(" ·")
    base.setdefault("music_label", ep_cfg.get("music_label", default_music))
    return base


def render_episode(
    ep_id: str,
    beat_info: dict,
    shot_plan: list[dict],
    ep_cfg: dict,
    out_mp4: str,
    aspect: str = "9:16",
    shot_slice: tuple[int, int] | None = None,
    extra_font_dirs: list[str] | None = None,
) -> None:
    """
    Render complete episode or chunked `shot_slice=(s_start, s_end)` video-only MP4.
    Supports 16:9 (1920x1080) and 9:16 (1080x1920) cleanly.
    """
    ff = get_ffmpeg()
    ap = ASPECT_PRESETS.get(aspect, ASPECT_PRESETS["16:9"])
    W, H = int(ap["width"]), int(ap["height"])
    BAR_H = int(ep_cfg.get("bar_h", ap["bar_h"]))
    vertical = bool(ap["vertical"])
    FPS = int(beat_info.get("fps", 30))

    style = resolve_style(ep_cfg)
    lut = build_grade_luts(style["grade"])
    vignette_mask = build_vignette(W, H, strength=0.26)

    cuts = beat_info["cuts"]
    n_frames = int(beat_info["n_frames"])
    frame_bass = np.array(beat_info["frame_bass"], dtype=np.float32)
    frame_onset = np.array(beat_info["frame_onset"], dtype=np.float32)
    drop_f = int(round(float(beat_info["drop_aligned"]) * FPS))
    accent_rgb = tuple(style["accent_rgb"])
    explicit_font = style.get("title_font_path")

    title_bgr, title_a = render_title_overlay_rgba(
        W, H, beat_info["title"], beat_info.get("subtitle", ""), beat_info.get("tag", ""),
        style.get("title_font_role", "ui_cn"), accent_rgb, extra_font_dirs, explicit_font,
    )
    drop_bgr, drop_a = render_drop_banner_rgba(
        W, H, style["drop_text"], style["drop_sub"],
        style.get("title_font_role", "ui_cn"), accent_rgb, extra_font_dirs, explicit_font,
    )
    epilogue_bgr = epilogue_a = None
    if style.get("epilogue_text"):
        epilogue_bgr, epilogue_a = render_epilogue_overlay_rgba(
            W, H, BAR_H, style["epilogue_text"], style.get("epilogue_sub", ""),
            style.get("title_font_role", "ui_cn"), accent_rgb, extra_font_dirs, explicit_font,
        )
    badge_w = min(700, W - 84)
    badge_bgr, badge_a = render_music_badge_rgba(badge_w, style["music_label"], extra_font_dirs)

    cut_frames = [int(round(c * FPS)) for c in cuts]
    cut_frames[0] = 0
    cut_frames[-1] = n_frames

    whip_dirs = ["left", "right"]
    shot_transitions = []
    for i, sp in enumerate(shot_plan):
        seg_len = cut_frames[i + 1] - cut_frames[i]
        if sp.get("trans"):
            shot_transitions.append(sp["trans"])
        elif i == 0:
            shot_transitions.append("none")
        elif abs(cut_frames[i] - drop_f) <= 2:
            shot_transitions.append("drop_boom")
        elif style.get("transition_mode") == "romantic":
            shot_transitions.append("dissolve" if i % 2 == 1 else "soft_flash")
        elif seg_len <= 18:
            shot_transitions.append("snap_zoom")
        elif i % 4 == 0:
            shot_transitions.append(f"whip_{whip_dirs[(i // 4) % 2]}")
        elif i % 4 == 2:
            shot_transitions.append("soft_flash")
        else:
            shot_transitions.append("clean_cut")

    # Preallocate static working buffers ONCE (zero per-frame allocations!)
    shared_dec_bufs = (
        np.empty((H, W, 3), dtype=np.uint8),
        np.empty((H, W, 3), dtype=np.uint8),
        np.empty((H, W, 3), dtype=np.uint8),
    )
    warp_dst = np.empty((H, W, 3), dtype=np.uint8)
    split_dst = np.empty((H, W, 3), dtype=np.uint8)
    lut_dst = np.empty((H, W, 3), dtype=np.uint8)
    tail_bufs = [np.empty((H, W, 3), dtype=np.uint8) for _ in range(3)]
    work_f32 = np.empty((H, W, 3), dtype=np.float32)
    g_full = np.empty((H, W), dtype=np.float32)
    out_u8 = np.empty((H, W, 3), dtype=np.uint8)

    def open_shot_streamer(i: int) -> ShotFrameStreamer:
        sp = shot_plan[i]
        f0, f1 = cut_frames[i], cut_frames[i + 1]
        seg_len = max(1, f1 - f0)
        pad_tail = 3 if i < len(shot_plan) - 1 else 0
        total_need = seg_len + pad_tail
        if f0 < drop_f - 4:
            vmode = "smooth_push"
        elif seg_len <= 18:
            vmode = "burst_fast"
        else:
            vmode = "agile_ramp"
        ts_list = velocity_ramp_times(sp["t0"], sp["t1"], total_need, FPS, mode=vmode)
        return ShotFrameStreamer(ff, sp["path"], sp["crop"], sp["t0"], sp["t1"], ts_list, shared_dec_bufs, W, H, FPS)

    s_begin = shot_slice[0] if shot_slice else 0
    s_end = shot_slice[1] if shot_slice else len(shot_plan)
    gf_begin = cut_frames[s_begin]
    gf_end = cut_frames[s_end]

    tmp_vid = out_mp4 + ".vid.mp4"
    err_log = out_mp4 + ".ffmpeg.log"
    cmd = [
        ff, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-profile:v", "high",
        "-crf", "18", "-x264-params", "rc-lookahead=4:ref=1:bframes=0",
        "-pix_fmt", "yuv420p",
        tmp_vid,
    ]
    err_fp = open(err_log, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fp)

    zoom_impulse = 0.0
    flash_impulse = 0.0
    split_impulse = 0.0
    shake_impulse = 0.0
    rng = np.random.RandomState(100 + abs(hash(ep_id)) % 1000 + s_begin * 17)
    grain_bank = [rng.normal(0, style["grain"], (H // 2, W // 2)).astype(np.float32) for _ in range(4)]
    accent_bgr = (accent_rgb[2], accent_rgb[1], accent_rgb[0])
    flash_bgr_vec = np.array([style["flash_rgb"][2], style["flash_rgb"][1], style["flash_rgb"][0]], dtype=np.float32)

    cur_shot = s_begin
    has_tail = False
    if s_begin > 0 and (shot_transitions[s_begin].startswith("whip_") or shot_transitions[s_begin] == "dissolve"):
        prev_st = open_shot_streamer(s_begin - 1)
        prev_len = cut_frames[s_begin] - cut_frames[s_begin - 1]
        for k in range(3):
            np.copyto(tail_bufs[k], prev_st.get_frame(prev_len + k))
        prev_st.close()
        has_tail = True
    streamer = open_shot_streamer(s_begin)

    try:
        for gf in range(gf_begin, gf_end):
            while cur_shot < s_end - 1 and gf >= cut_frames[cur_shot + 1]:
                prev_len = cut_frames[cur_shot + 1] - cut_frames[cur_shot]
                for k in range(3):
                    np.copyto(tail_bufs[k], streamer.get_frame(prev_len + k))
                has_tail = True
                streamer.close()
                cur_shot += 1
                streamer = open_shot_streamer(cur_shot)

            f0 = cut_frames[cur_shot]
            f1 = cut_frames[cur_shot + 1]
            local_f = gf - f0
            seg_len = max(1, f1 - f0)
            prog = local_f / max(1, seg_len - 1)
            trans = shot_transitions[cur_shot]

            bass = float(frame_bass[min(gf, len(frame_bass) - 1)])
            onset = float(frame_onset[min(gf, len(frame_onset) - 1)])

            if local_f == 0 and cur_shot > 0:
                if trans == "drop_boom":
                    zoom_impulse = max(zoom_impulse, 0.11 * style["zoom_mult"])
                    flash_impulse = 0.52
                    split_impulse = float(style["rgb_split"]) * 1.25
                    shake_impulse = 10.0 * style["shake_mult"]
                elif trans == "soft_flash":
                    zoom_impulse = max(zoom_impulse, 0.055 * style["zoom_mult"])
                    flash_impulse = 0.28
                    split_impulse = float(style["rgb_split"]) * 0.45
                    shake_impulse = 3.0 * style["shake_mult"]
                elif trans == "snap_zoom":
                    zoom_impulse = max(zoom_impulse, 0.070 * style["zoom_mult"])
                    flash_impulse = 0.14
                    split_impulse = float(style["rgb_split"]) * 0.65
                    shake_impulse = 4.5 * style["shake_mult"]
                elif trans.startswith("whip_"):
                    zoom_impulse = max(zoom_impulse, 0.045 * style["zoom_mult"])
                    shake_impulse = 2.8 * style["shake_mult"]
                elif trans == "clean_cut":
                    zoom_impulse = max(zoom_impulse, 0.038 * style["zoom_mult"])
                    flash_impulse = 0.0
                elif trans == "dissolve":
                    zoom_impulse = max(zoom_impulse, 0.020 * style["zoom_mult"])
            elif bass > 0.78 and gf >= drop_f - 2:
                zoom_impulse = max(zoom_impulse, 0.022 * min(bass, 1.2) * style["zoom_mult"])

            frame = streamer.get_frame(local_f)

            if cur_shot > 0 and has_tail and local_f < 3:
                prev_f = tail_bufs[local_f]
                if trans.startswith("whip_"):
                    wdir = trans.split("_", 1)[1]
                    frame = whip_transition(prev_f, frame, (local_f + 1) / 4.0, direction=wdir)
                elif trans == "dissolve":
                    alpha_d = (local_f + 1) / 4.0
                    cv2.addWeighted(prev_f, 1.0 - alpha_d, frame, alpha_d, 0.0, dst=split_dst)
                    frame = split_dst

            base_push = 1.015 + 0.045 * prog if (cur_shot % 2 == 0) else 1.060 - 0.042 * prog
            exit_boost = 0.0
            if cur_shot < len(shot_plan) - 1 and (f1 - gf) <= 2:
                next_t = shot_transitions[cur_shot + 1]
                if next_t in ("drop_boom", "flash_zoom"):
                    exit_boost = 0.045 * (3 - (f1 - gf))

            tot_zoom = base_push + zoom_impulse + exit_boost
            tx = float(rng.uniform(-shake_impulse, shake_impulse)) if shake_impulse > 0.5 else 0.0
            ty = float(rng.uniform(-shake_impulse * 0.7, shake_impulse * 0.7)) if shake_impulse > 0.5 else 0.0
            rot = float(rng.uniform(-0.7, 0.7) * (shake_impulse / 10.0)) if shake_impulse > 1.5 else 0.0
            frame = affine_camera(frame, zoom=tot_zoom, tx=tx, ty=ty, rot_deg=rot, dst=warp_dst)

            if split_impulse >= 1.2:
                frame = apply_rgb_split(frame, split_impulse, dst=split_dst)

            cv2.LUT(frame, lut, dst=lut_dst)
            frame = lut_dst

            np.copyto(work_f32, frame)
            work_f32 *= vignette_mask
            cv2.resize(grain_bank[gf % len(grain_bank)], (W, H), dst=g_full, interpolation=cv2.INTER_NEAREST)
            work_f32 += g_full[:, :, None]
            if flash_impulse > 0.02:
                work_f32 *= np.float32(1.0 - flash_impulse * 0.45)
                work_f32 += flash_bgr_vec * np.float32(flash_impulse * 0.85)
            np.clip(work_f32, 0, 255, out=work_f32)
            np.copyto(out_u8, work_f32, casting="unsafe")
            frame = out_u8

            if style.get("snow"):
                frame = render_snow_layer(frame, gf / float(FPS), W, H)

            # Intro Title Overlay
            title_end_f = min(int(3.1 * FPS), max(int(2.1 * FPS), drop_f - 4))
            if gf < title_end_f:
                op = gf / 10.0 if gf < 10 else ((title_end_f - gf) / 10.0 if gf > title_end_f - 10 else 1.0)
                frame = alpha_blend_full(frame, title_bgr, title_a, op, work_buf=work_f32)

            # Main Drop Impact Kinetic Banner
            if drop_f >= int(2.5 * FPS) and drop_f <= gf < drop_f + 34 and style.get("drop_text"):
                df = gf - drop_f
                op = df / 4.0 if df < 4 else ((34 - df) / 10.0 if df > 24 else 1.0)
                frame = alpha_blend_full(frame, drop_bgr, drop_a, op * 0.94, work_buf=work_f32)

            # Optional Lingering Cinema Epilogue Whisper Card over final ~2.6s
            if epilogue_bgr is not None:
                epi_start = max(drop_f + 45, n_frames - int(2.6 * FPS))
                if gf >= epi_start:
                    ef = gf - epi_start
                    op = min(1.0, ef / 14.0)
                    frame = alpha_blend_full(frame, epilogue_bgr, epilogue_a, op * 0.92, work_buf=work_f32)

            # Cinema Matte Bars (cleanly mask corner watermarks & anchor HUD)
            if BAR_H > 0:
                frame[:BAR_H, :, :] = 8
                frame[H - BAR_H :, :, :] = 8

            # Music Badge + Live 4-Bar Audio Spectrum
            # Vertical 9:16 places badge at lower edge of top matte bar (below mobile status bar & safe from bottom captions);
            # Horizontal 16:9 places badge cleanly inside bottom-left cinema matte bar.
            bx = 42
            by = max(0, BAR_H - 54) if vertical else (H - BAR_H + (BAR_H - 44) // 2)
            by = max(0, min(H - 44, by))
            roi = frame[by : by + 44, bx : bx + badge_w]
            frame[by : by + 44, bx : bx + badge_w] = alpha_blend_full(roi, badge_bgr, badge_a, 0.92)
            eq_vals = [
                0.30 + 0.70 * min(1.0, bass * 0.95),
                0.25 + 0.75 * min(1.0, onset * 0.85),
                0.35 + 0.65 * min(1.0, (bass * 0.6 + onset * 0.5)),
                0.20 + 0.80 * min(1.0, onset * 0.70 + 0.2 * abs(math.sin(gf * 0.35))),
            ]
            for bi, val in enumerate(eq_vals):
                bh = max(4, int(round(22 * val)))
                x_bar = bx + 6 + bi * 8
                cv2.rectangle(frame, (x_bar, by + 31 - bh), (x_bar + 4, by + 31), accent_bgr, -1)

            # Thin accent progress bar
            prog_w = int(round(W * (gf / max(1, n_frames - 1))))
            frame[H - 4 : H, :prog_w, :] = accent_bgr

            # Cinema fade in / fade out
            if gf < 6:
                np.copyto(work_f32, frame)
                work_f32 *= np.float32(gf / 6.0)
                np.copyto(out_u8, work_f32, casting="unsafe")
                frame = out_u8
            elif gf > n_frames - 18:
                fade = max(0.0, (n_frames - 1 - gf) / 18.0)
                np.copyto(work_f32, frame)
                work_f32 *= np.float32(fade)
                np.copyto(out_u8, work_f32, casting="unsafe")
                frame = out_u8

            proc.stdin.write(memoryview(frame))

            zoom_impulse *= 0.70
            flash_impulse *= 0.66
            split_impulse *= 0.68
            shake_impulse *= 0.64
    finally:
        streamer.close()

    proc.stdin.close()
    rc = proc.wait()
    err_fp.close()
    err = ""
    if os.path.exists(err_log):
        err = Path(err_log).read_text(encoding="utf-8", errors="ignore")
        os.remove(err_log)
    if rc != 0:
        raise RuntimeError(f"FFmpeg encode failed ({rc}): {err[-400:]}")
    if os.path.exists(out_mp4):
        os.remove(out_mp4)
    os.rename(tmp_vid, out_mp4)
    gc.collect()
