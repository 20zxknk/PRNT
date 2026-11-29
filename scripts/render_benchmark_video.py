"""Render the White Stake and Gold Stake benchmark charts, as PNGs or an animated video.

The comparison numbers for other agents are hard-coded below (`ACT1_EXISTING`, `ACT2_EXISTING`);
PRNT's own scores come from `--white-score` and `--gold-score`.

Rendering uses PyCairo + PangoCairo; video output pipes frames and synthesized sound effects to
FFmpeg (1080p, 60 fps, H.264 + AAC). These are system packages, not project dependencies, so run
it with a Python that has `pycairo` and `PyGObject` installed:

    python3 scripts/render_benchmark_video.py --stills assets/   # white_stake.png, gold_stake.png
    python3 scripts/render_benchmark_video.py demos/benchmark.mp4
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import cairo
import gi
import numpy as np

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402

WIDTH = 1920
HEIGHT = 1080
FPS = 60
DURATION = 14.5
TOTAL_FRAMES = int(round(DURATION * FPS))
SAMPLE_RATE = 48_000


def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


# Light-mode palette
BG_WHITE = hex_rgb("#FFFFFF")
TEXT_DARK = hex_rgb("#0F172A")
TEXT_BODY = hex_rgb("#334155")
TEXT_MUTED = hex_rgb("#94A3B8")
GRID_COLOR = hex_rgb("#E2E8F0")
AXIS_COLOR = hex_rgb("#CBD5E1")

PRNT_PURPLE = hex_rgb("#7C3AED")  # PRNT bars


@dataclass(frozen=True)
class BarItem:
    name: str
    value: float
    color: tuple[float, float, float]
    is_ours: bool = False
    decimals: int = 0
    ghost: bool = False  # drawn at reduced opacity (reference / past result)
    value_text: str | None = None  # overrides the numeric label (e.g. "untested")


ACT1_EXISTING = [
    BarItem("AnteZero", 94.0, hex_rgb("#2563EB")),  # Royal Blue
    BarItem("Michael-OvO", 69.5, hex_rgb("#0D9488")),  # Teal
    BarItem("Gemini 3 Pro", 60.0, hex_rgb("#4285F4")),  # Google Blue
    BarItem("BalatroNET", 48.5, hex_rgb("#F59E0B")),  # Amber
    BarItem("Gemini 3 Flash", 33.3, hex_rgb("#4285F4")),  # Google Blue
    BarItem("GPT-5.2", 19.0, hex_rgb("#10A37F")),  # OpenAI Emerald
    BarItem("Claude Opus 4.5", 13.0, hex_rgb("#D97757")),  # Anthropic Coral
    BarItem("taggarttufte", 2.35, hex_rgb("#EC4899")),  # Pink
]
ACT1_OURS = BarItem("PRNT", 92.9, PRNT_PURPLE, is_ours=True)

ACT2_EXISTING = [
    BarItem("PRNT (250M)", 16.8, PRNT_PURPLE, decimals=1, ghost=True),
    BarItem("AnteZero v0.2", 12.0, hex_rgb("#2563EB"), decimals=1),  # Royal Blue
    BarItem("LLMs", 0.0, hex_rgb("#94A3B8"), value_text="untested"),  # Cool Slate
]
ACT2_OURS = BarItem("PRNT", 17.7, PRNT_PURPLE, is_ours=True, decimals=1)


# ---------------------------------------------------------------------------
# Clean Minimalist UI Sound Design (48 kHz Stereo)
# ---------------------------------------------------------------------------


def _mix_stereo(
    buf: np.ndarray, mono: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0
) -> None:
    """Mix a mono signal into stereo `buf` (N, 2) using equal-power panning (-1..+1)."""
    i0 = int(round(start_s * SAMPLE_RATE))
    if i0 >= len(buf):
        return
    n = min(len(mono), len(buf) - i0)
    if n <= 0:
        return
    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi / 4.0)
    gl = math.cos(angle) * gain
    gr = math.sin(angle) * gain
    seg = mono[:n]
    buf[i0 : i0 + n, 0] += seg * gl
    buf[i0 : i0 + n, 1] += seg * gr


def _fft_bandpass(x: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Zero-phase smooth cosine-tapered FFT bandpass filter."""
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(x)
    mask = np.ones_like(freqs)
    if lo_hz > 0:
        lo_w = max(40.0, lo_hz * 0.4)
        mask *= np.clip((freqs - (lo_hz - lo_w)) / (2.0 * lo_w), 0.0, 1.0)
    if hi_hz < SAMPLE_RATE / 2:
        hi_w = max(80.0, hi_hz * 0.35)
        mask *= 1.0 - np.clip((freqs - (hi_hz - hi_w)) / (2.0 * hi_w), 0.0, 1.0)
    mask = 0.5 - 0.5 * np.cos(math.pi * mask)
    return np.fft.irfft(spec * mask, n=n)


def _synth_bar_pop(freq_hz: float, dur: float = 0.14) -> np.ndarray:
    """Warm, tactile Apple/Linear-style glassy marimba pop (no harsh clicks)."""
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Slight downward pitch bend on attack gives organic tactile "plop" feel
    inst_freq = freq_hz * (1.0 + 0.14 * np.exp(-t / 0.012))
    phase = 2.0 * math.pi * np.cumsum(inst_freq) / SAMPLE_RATE

    body = (
        0.78 * np.sin(phase) * np.exp(-t / 0.048)
        + 0.18 * np.sin(2.0 * phase) * np.exp(-t / 0.022)
        + 0.06 * np.sin(3.0 * phase) * np.exp(-t / 0.011)
    )
    # Smooth 3.5ms attack
    atk = np.clip(t / 0.0035, 0.0, 1.0)
    atk = np.sin(atk * math.pi / 2.0) ** 2
    fade_out = np.clip((dur - t) / 0.015, 0.0, 1.0)
    return body * atk * fade_out


def _synth_whoosh(
    dur: float, lo_hz: float, hi_hz: float, rng: np.random.Generator, brightness: float = 1.0
) -> np.ndarray:
    """Silky, airy stereo-friendly UI glide whoosh (filtered pink-ish noise + soft tone)."""
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / dur

    white = rng.standard_normal(n)
    # Pink-ish tilt via 1/sqrt(f)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    spec /= np.maximum(freqs, 40.0) ** 0.55
    pink = np.fft.irfft(spec, n=n)

    low_band = _fft_bandpass(pink, lo_hz, hi_hz * 0.55)
    high_band = _fft_bandpass(pink, hi_hz * 0.45, hi_hz * 1.45 * brightness)

    # Smooth bell-shaped envelope peaking slightly before midpoint
    env_low = np.sin(math.pi * (u**0.85)) ** 1.7
    env_high = np.sin(math.pi * np.clip((u - 0.10) / 0.85, 0.0, 1.0)) ** 2.2
    sig = low_band * env_low * 1.4 + high_band * env_high * 0.75
    peak = np.max(np.abs(sig)) + 1e-9
    return sig / peak


def _synth_rise_swell(dur: float, f0: float, f1: float) -> np.ndarray:
    """Smooth rising harmonic swell synced to our purple bar shooting up."""
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / dur

    # Ease-out pitch glide matching bar motion
    ease = 1.0 - (1.0 - u) ** 2.6
    freq = f0 + (f1 - f0) * ease
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE

    # Warm fundamental + fifth + soft octave shimmer
    tone = 0.62 * np.sin(phase) + 0.25 * np.sin(phase * 1.5) + 0.13 * np.sin(phase * 2.0)
    env = (np.sin(math.pi * u) ** 1.35) * (0.25 + 0.75 * ease)
    return tone * env


def _synth_chime_chord(
    freqs_hz: list[float], dur: float = 1.9, sub_hz: float | None = None
) -> np.ndarray:
    """Clean, glossy Apple-keynote glass/Rhodes lock-in chord."""
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros(n, dtype=np.float64)

    for idx, f in enumerate(freqs_hz):
        # Tiny 12ms arpeggiated micro-strum makes chords sound lush & expensive
        delay = idx * 0.012
        tt = np.maximum(0.0, t - delay)
        active = (t >= delay).astype(np.float64)
        atk = np.sin(np.clip(tt / 0.008, 0.0, 1.0) * math.pi / 2.0) ** 2
        decay = np.exp(-tt / (0.62 - 0.05 * idx))
        bell = (
            0.74 * np.sin(2.0 * math.pi * f * tt)
            + 0.18 * np.sin(2.0 * math.pi * (2.0 * f) * tt) * np.exp(-tt / 0.22)
            + 0.08 * np.sin(2.0 * math.pi * (3.0 * f) * tt) * np.exp(-tt / 0.09)
        )
        out += active * atk * decay * bell / len(freqs_hz)

    if sub_hz is not None:
        atk_s = np.sin(np.clip(t / 0.015, 0.0, 1.0) * math.pi / 2.0) ** 2
        out += 0.34 * atk_s * np.sin(2.0 * math.pi * sub_hz * t) * np.exp(-t / 0.42)

    tail_fade = np.clip((dur - t) / 0.15, 0.0, 1.0)
    return out * tail_fade


def _add_subtle_studio_reverb(stereo: np.ndarray, wet: float = 0.15) -> np.ndarray:
    """Lightweight multi-tap stereo early-reflection / warm room sheen."""
    taps_l = [(0.023, 0.34), (0.047, 0.24), (0.083, 0.16), (0.131, 0.09), (0.197, 0.05)]
    taps_r = [(0.029, 0.34), (0.053, 0.24), (0.091, 0.16), (0.143, 0.09), (0.211, 0.05)]
    rev = np.zeros_like(stereo)
    n = len(stereo)
    for d_s, g in taps_l:
        k = int(round(d_s * SAMPLE_RATE))
        if k < n:
            rev[k:, 0] += stereo[: n - k, 0] * g
            rev[k:, 1] += stereo[: n - k, 0] * (g * 0.35)
    for d_s, g in taps_r:
        k = int(round(d_s * SAMPLE_RATE))
        if k < n:
            rev[k:, 1] += stereo[: n - k, 1] * g
            rev[k:, 0] += stereo[: n - k, 1] * (g * 0.35)
    # Warm low-pass on reverb tail so highs stay silky
    rev[:, 0] = _fft_bandpass(rev[:, 0], 60.0, 4200.0)
    rev[:, 1] = _fft_bandpass(rev[:, 1], 60.0, 4200.0)
    return stereo * (1.0 - wet * 0.3) + rev * wet


def render_audio_wav(wav_path: Path) -> None:
    """Synthesize frame-synced minimalist UI soundtrack to 48 kHz 16-bit stereo WAV."""
    rng = np.random.default_rng(2026)
    n_samples = int(round(DURATION * SAMPLE_RATE))
    buf = np.zeros((n_samples, 2), dtype=np.float64)

    # --- Act 1: White Stake (0.0s - 6.95s) ---
    # Soft opening tap as title appears
    _mix_stereo(buf, _synth_bar_pop(587.33, 0.12), 0.05, gain=0.14, pan=-0.15)

    # 7 staggered bars rising (C major pentatonic descending contour, soft left->right pan)
    act1_notes = [659.25, 587.33, 523.25, 440.00, 392.00, 329.63, 293.66]
    for i, freq in enumerate(act1_notes):
        t0 = 0.30 + i * 0.13
        pan = -0.55 + (i / 6.0) * 1.10
        _mix_stereo(buf, _synth_bar_pop(freq, 0.15), t0, gain=0.28, pan=pan)

    # Bars smoothly glide right to open slot #2 (2.55s - 3.45s)
    _mix_stereo(
        buf, _synth_whoosh(0.85, 180.0, 1400.0, rng, brightness=0.85), 2.52, gain=0.19, pan=0.10
    )

    # Our purple bar rises at slot #2 (3.25s - 4.45s)
    _mix_stereo(buf, _synth_rise_swell(0.95, 220.0, 440.0), 3.25, gain=0.22, pan=-0.30)
    # Clean bright major-9th lock-in chime as the PRNT bar lands
    _mix_stereo(
        buf,
        _synth_chime_chord([523.25, 659.25, 783.99, 1174.66], dur=1.65, sub_hz=130.81),
        4.10,
        gain=0.44,
        pan=-0.22,
    )

    # --- Transition Act 1 -> Act 2 (6.30s - 7.05s) ---
    _mix_stereo(
        buf, _synth_whoosh(0.75, 160.0, 1600.0, rng, brightness=0.95), 6.32, gain=0.22, pan=0.0
    )
    _mix_stereo(buf, _synth_bar_pop(659.25, 0.13), 7.00, gain=0.14, pan=-0.15)

    # --- Act 2: Gold Stake (6.95s - 14.5s) ---
    # 5 staggered bars rising (D major pentatonic descending, left->right stereo pan)
    act2_notes = [587.33, 554.37, 440.00, 369.99, 293.66]
    for i, freq in enumerate(act2_notes):
        t0 = 7.35 + i * 0.15
        pan = -0.50 + (i / 4.0) * 1.00
        _mix_stereo(buf, _synth_bar_pop(freq, 0.16), t0, gain=0.28, pan=pan)

    # All 5 bars slide right to make room for #1 (9.35s - 10.25s)
    _mix_stereo(
        buf, _synth_whoosh(0.90, 170.0, 1550.0, rng, brightness=0.95), 9.32, gain=0.23, pan=0.15
    )

    # HERO #1 REVEAL: Our purple bar surges to 15.0% in slot #1 (10.05s - 11.45s)
    _mix_stereo(buf, _synth_rise_swell(1.15, 196.0, 440.0), 10.05, gain=0.28, pan=-0.35)
    # Rich, warm, uplifting #1 lock-in chord (Dmaj9 + deep warm sub D3)
    _mix_stereo(
        buf,
        _synth_chime_chord([440.00, 587.33, 739.99, 880.00, 1318.51], dur=2.55, sub_hz=146.83),
        11.02,
        gain=0.58,
        pan=-0.25,
    )

    # Add subtle studio space + smooth global fade-out at end
    buf = _add_subtle_studio_reverb(buf, wet=0.16)
    fade_n = int(0.25 * SAMPLE_RATE)
    buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    # Gentle soft limiting + normalize to -1.5 dBFS (zero clipping)
    peak = float(np.max(np.abs(buf))) + 1e-9
    target_peak = 10.0 ** (-1.5 / 20.0)  # ~0.841
    buf = np.tanh((buf / peak) * 1.15) / math.tanh(1.15) * target_peak

    pcm = np.clip(np.round(buf * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Vector renderer
# ---------------------------------------------------------------------------


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_quint(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 5


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def prog(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp01((t - t0) / (t1 - t0))


def top_rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    if h <= 0.5:
        return
    r = min(r, w * 0.5, h)
    ctx.new_sub_path()
    ctx.move_to(x, y + h)
    ctx.line_to(x, y + r)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.line_to(x + w - r, y)
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.line_to(x + w, y + h)
    ctx.close_path()


def draw_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    *,
    font: str = "Adwaita Sans Bold 20",
    color: tuple[float, float, float] = TEXT_DARK,
    alpha: float = 1.0,
    align: str = "left",
    valign: str = "top",
) -> tuple[float, float]:
    if alpha <= 0.002 or not text:
        return (0.0, 0.0)
    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(Pango.FontDescription(font))
    layout.set_text(text, -1)
    w, h = layout.get_pixel_size()
    dx = x - w / 2.0 if align == "center" else (x - w if align == "right" else x)
    dy = y - h / 2.0 if valign == "middle" else (y - h if valign == "bottom" else y)

    ctx.save()
    ctx.set_source_rgba(color[0], color[1], color[2], clamp01(alpha))
    ctx.move_to(dx, dy)
    PangoCairo.show_layout(ctx, layout)
    ctx.restore()
    return (float(w), float(h))


def draw_grid(
    ctx: cairo.Context,
    *,
    plot_left: float,
    plot_right: float,
    plot_top: float,
    plot_bottom: float,
    y_max: float,
    ticks: list[float],
    alpha: float,
) -> None:
    if alpha <= 0.002:
        return
    plot_h = plot_bottom - plot_top
    for tick in ticks:
        y = plot_bottom - (tick / y_max) * plot_h
        is_zero = tick == 0
        ctx.save()
        col = AXIS_COLOR if is_zero else GRID_COLOR
        ctx.set_source_rgba(col[0], col[1], col[2], alpha)
        ctx.set_line_width(1.6 if is_zero else 1.0)
        ctx.move_to(plot_left, y)
        ctx.line_to(plot_right, y)
        ctx.stroke()
        ctx.restore()

        draw_text(
            ctx,
            f"{int(tick)}%",
            plot_left - 20.0,
            y,
            font="Adwaita Sans Medium 14",
            color=TEXT_MUTED,
            alpha=alpha,
            align="right",
            valign="middle",
        )


def draw_bar(
    ctx: cairo.Context,
    item: BarItem,
    *,
    cx: float,
    bar_w: float,
    plot_top: float,
    plot_bottom: float,
    y_max: float,
    rise: float,
    alpha: float,
) -> None:
    if alpha <= 0.002:
        return
    if item.ghost:
        alpha *= 0.4
    plot_h = plot_bottom - plot_top
    disp_val = item.value * rise
    bar_h = (disp_val / y_max) * plot_h
    if item.value == 0.0 and rise > 0.01:
        bar_h = 5.0 * rise
    bx = cx - bar_w / 2.0
    by = plot_bottom - bar_h

    if bar_h > 0.5:
        ctx.save()
        top_rounded_rect(ctx, bx, by, bar_w, bar_h, 9.0)
        ctx.set_source_rgba(item.color[0], item.color[1], item.color[2], alpha)
        ctx.fill()
        ctx.restore()

    if item.decimals == 1:
        val_str = f"{disp_val:.1f}%"
    else:
        val_str = f"{disp_val:.1f}%" if (0 < item.value < 10) else f"{round(disp_val)}%"

    if item.value_text is not None:
        val_str = item.value_text
    val_y = min(plot_bottom - 16.0, by - 14.0)
    draw_text(
        ctx,
        val_str,
        cx,
        val_y,
        font="Adwaita Sans Bold 22" if item.is_ours else "Adwaita Sans SemiBold 18",
        color=PRNT_PURPLE if item.is_ours else TEXT_DARK,
        alpha=alpha * clamp01(rise * 2.4),
        align="center",
        valign="bottom",
    )

    draw_text(
        ctx,
        item.name,
        cx,
        plot_bottom + 24.0,
        font="Adwaita Sans Bold 16" if item.is_ours else "Adwaita Sans Medium 15",
        color=PRNT_PURPLE if item.is_ours else TEXT_BODY,
        alpha=alpha,
        align="center",
        valign="top",
    )


def render_act1(ctx: cairo.Context, t: float) -> None:
    fade_in = ease_out_cubic(prog(t, 0.0, 0.45))
    fade_out = 1.0 - ease_in_out_cubic(prog(t, 6.3, 6.95))
    a = fade_in * fade_out
    if a <= 0.002:
        return

    y_shift = (1.0 - fade_in) * 10.0 - (1.0 - fade_out) * 8.0
    ours_slide = ease_in_out_cubic(prog(t, 2.55, 3.45))
    ours_rise = ease_out_quint(prog(t, 3.25, 4.45))

    draw_text(
        ctx,
        "Balatro White Stake",
        130.0,
        82.0 + y_shift,
        font="Adwaita Sans Bold 40",
        color=TEXT_DARK,
        alpha=a,
    )

    plot_left, plot_right = 195.0, 1790.0
    plot_top, plot_bottom = 220.0, 910.0
    y_max = 100.0
    draw_grid(
        ctx,
        plot_left=plot_left,
        plot_right=plot_right,
        plot_top=plot_top,
        plot_bottom=plot_bottom,
        y_max=y_max,
        ticks=[0, 20, 40, 60, 80, 100],
        alpha=a,
    )

    inner_l, inner_r = plot_left + 32.0, plot_right - 32.0
    span = inner_r - inner_l

    def slot_cx(idx: int, total: int) -> float:
        return inner_l + (span / total) * (idx + 0.5)

    bar_w = 132.0 + (116.0 - 132.0) * ours_slide

    for i, item in enumerate(ACT1_EXISTING):
        n_existing = len(ACT1_EXISTING)
        ours_slot1 = sum(1 for it in ACT1_EXISTING if it.value > ACT1_OURS.value)
        start_cx = slot_cx(i, n_existing)
        end_cx = slot_cx(i if i < ours_slot1 else i + 1, n_existing + 1)
        cx = start_cx + (end_cx - start_cx) * ours_slide
        t0 = 0.30 + i * 0.13
        rise = ease_out_cubic(prog(t, t0, t0 + 0.85))
        draw_bar(
            ctx,
            item,
            cx=cx,
            bar_w=bar_w,
            plot_top=plot_top,
            plot_bottom=plot_bottom,
            y_max=y_max,
            rise=rise,
            alpha=a,
        )

    if ours_rise > 0.001:
        draw_bar(
            ctx,
            ACT1_OURS,
            cx=slot_cx(
                sum(1 for it in ACT1_EXISTING if it.value > ACT1_OURS.value),
                len(ACT1_EXISTING) + 1,
            ),
            bar_w=bar_w,
            plot_top=plot_top,
            plot_bottom=plot_bottom,
            y_max=y_max,
            rise=ours_rise,
            alpha=a,
        )


def render_act2(ctx: cairo.Context, t: float) -> None:
    fade_in = ease_out_cubic(prog(t, 6.95, 7.50))
    if fade_in <= 0.002:
        return

    y_shift = (1.0 - fade_in) * 10.0
    ours_slide = ease_in_out_cubic(prog(t, 9.35, 10.25))
    ours_rise = ease_out_quint(prog(t, 10.05, 11.45))

    draw_text(
        ctx,
        "Balatro Gold Stake",
        130.0,
        82.0 + y_shift,
        font="Adwaita Sans Bold 40",
        color=TEXT_DARK,
        alpha=fade_in,
    )

    plot_left, plot_right = 195.0, 1790.0
    plot_top, plot_bottom = 220.0, 910.0
    top_val = max([ACT2_OURS.value] + [it.value for it in ACT2_EXISTING])
    if top_val <= 18.0:
        y_max, step = 20.0, 5
    elif top_val <= 23.0:
        y_max, step = 25.0, 5
    else:
        y_max, step = float(math.ceil(top_val * 1.08 / 10.0) * 10), 10
    ticks = list(range(0, int(y_max) + 1, step))
    draw_grid(
        ctx,
        plot_left=plot_left,
        plot_right=plot_right,
        plot_top=plot_top,
        plot_bottom=plot_bottom,
        y_max=y_max,
        ticks=ticks,
        alpha=fade_in,
    )

    inner_l, inner_r = plot_left + 44.0, plot_right - 44.0
    span = inner_r - inner_l

    def slot_cx(idx: int, total: int) -> float:
        return inner_l + (span / total) * (idx + 0.5)

    bar_w = 160.0 + (142.0 - 160.0) * ours_slide
    ours_slot = sum(1 for item in ACT2_EXISTING if item.value > ACT2_OURS.value)

    for i, item in enumerate(ACT2_EXISTING):
        n_existing = len(ACT2_EXISTING)
        start_cx = slot_cx(i, n_existing)
        end_cx = slot_cx(i if i < ours_slot else i + 1, n_existing + 1)
        cx = start_cx + (end_cx - start_cx) * ours_slide
        t0 = 7.35 + i * 0.15
        rise = ease_out_cubic(prog(t, t0, t0 + 0.85))
        draw_bar(
            ctx,
            item,
            cx=cx,
            bar_w=bar_w,
            plot_top=plot_top,
            plot_bottom=plot_bottom,
            y_max=y_max,
            rise=rise,
            alpha=fade_in,
        )

    if ours_rise > 0.001:
        draw_bar(
            ctx,
            ACT2_OURS,
            cx=slot_cx(ours_slot, len(ACT2_EXISTING) + 1),
            bar_w=bar_w,
            plot_top=plot_top,
            plot_bottom=plot_bottom,
            y_max=y_max,
            rise=ours_rise,
            alpha=fade_in,
        )


def render_stills(white_png: Path, gold_png: Path) -> None:
    """Render the fully-settled final frame of each chart as a lossless PNG."""
    for path, t, act in ((white_png, 6.0, render_act1), (gold_png, 14.4, render_act2)):
        path.parent.mkdir(parents=True, exist_ok=True)
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
        ctx = cairo.Context(surface)
        fo = cairo.FontOptions()
        fo.set_antialias(cairo.ANTIALIAS_GRAY)
        fo.set_hint_style(cairo.HINT_STYLE_SLIGHT)
        ctx.set_font_options(fo)
        ctx.set_source_rgb(*BG_WHITE)
        ctx.rectangle(0, 0, WIDTH, HEIGHT)
        ctx.fill()
        act(ctx, t)
        surface.flush()
        surface.write_to_png(str(path))
        print(f"Saved {path}")


def render_video(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "sfx.wav"
        render_audio_wav(wav_path)

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            "-threads",
            "4",
            str(out_path),
        ]

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
        ctx = cairo.Context(surface)
        fo = cairo.FontOptions()
        fo.set_antialias(cairo.ANTIALIAS_SUBPIXEL)
        fo.set_hint_style(cairo.HINT_STYLE_SLIGHT)
        ctx.set_font_options(fo)

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        try:
            for frame in range(TOTAL_FRAMES):
                t = frame / FPS
                ctx.set_source_rgb(*BG_WHITE)
                ctx.rectangle(0, 0, WIDTH, HEIGHT)
                ctx.fill()

                if t < 7.0:
                    render_act1(ctx, t)
                if t >= 6.95:
                    render_act2(ctx, t)

                surface.flush()
                proc.stdin.write(surface.get_data())

                if (frame + 1) % 240 == 0 or frame + 1 == TOTAL_FRAMES:
                    dt = time.perf_counter() - t_start
                    pct = 100.0 * (frame + 1) / TOTAL_FRAMES
                    print(
                        f"Rendered {frame + 1}/{TOTAL_FRAMES} ({pct:.0f}%) in {dt:.1f}s",
                        flush=True,
                    )
        finally:
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                print(stderr, file=sys.stderr)
                raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done! Saved {out_path} ({size_mb:.2f} MB) in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Render the benchmark charts as PNGs or a video.")
    p.add_argument(
        "out",
        nargs="?",
        type=Path,
        default=Path("demos/balatro_benchmark_index_311m_final.mp4"),
    )
    p.add_argument(
        "--white-score", type=float, default=92.9, help="Our 15-deck White Stake win rate (pct)"
    )
    p.add_argument(
        "--gold-score", type=float, default=17.7, help="Our 15-deck Gold Stake win rate (pct)"
    )
    p.add_argument(
        "--stills",
        type=Path,
        default=None,
        help="Write final-frame PNGs (white_stake.png, gold_stake.png) here instead of a video",
    )
    args = p.parse_args()
    ACT1_OURS = BarItem("PRNT", args.white_score, PRNT_PURPLE, is_ours=True)
    ACT2_OURS = BarItem("PRNT", args.gold_score, PRNT_PURPLE, is_ours=True, decimals=1)
    if args.stills is not None:
        render_stills(args.stills / "white_stake.png", args.stills / "gold_stake.png")
    else:
        render_video(args.out)
