"""
Sample-accurate 48kHz Clap Audio Synthesizer & FFmpeg Video Exporter.

Supports three MP4 video export modes:
  1. 'overlay'       : Original gameplay video (-c:v copy, lossless & ultra-fast) + mixed clap audio
  2. 'generated'     : Newly rendered 60fps rhythm-analysis chart video (measure lines, beat snap colors,
                       HUD readout) + mixed source/clap audio
  3. 'side_by_side'  : Original gameplay video on the left + synchronized rhythm-analysis chart on the right
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import subprocess
import wave
import cv2
import imageio_ffmpeg
import numpy as np
from scipy import signal as sp_signal
from scipy.io import wavfile


SAMPLE_RATE = 48000

# ArrowVortex / BMS / StepMania standard musical subdivision colors (BGR for OpenCV)
SUBDIV_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    4:  (82, 82, 226),    # 1/4  Red
    8:  (228, 144, 72),   # 1/8  Blue
    12: (224, 108, 158),  # 1/12 Violet (Triplet)
    16: (56, 196, 232),   # 1/16 Yellow
    24: (172, 104, 222),  # 1/24 Pink/Magenta (6-tuplet)
    32: (54, 136, 232),   # 1/32 Orange
    48: (184, 201, 54),   # 1/48 Cyan / Mint
    64: (68, 224, 146),   # 1/64 Lime Green
}


def get_ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def build_percussion_sample(preset: str = "woodblock", sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Generate clean, low-latency studio transient percussion samples in float32 [-1, 1]
    designed specifically to cut through dense rhythm-game mixes without masking kicks/snares.
    """
    rng = np.random.default_rng(42)

    if preset == "clap":
        # Classic multi-tap Assist Clap (micro-bursts at 0ms, 6.5ms, 13ms + airy bandpass decay)
        dur = 0.075
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        noise = rng.standard_normal(n)
        sos = sp_signal.butter(3, [950.0 / (sr / 2), 3600.0 / (sr / 2)], btype="bandpass", output="sos")
        filtered = sp_signal.sosfilt(sos, noise)
        env = (
            0.75 * np.exp(-t / 0.0045)
            + 0.70 * np.where(t >= 0.0065, np.exp(-(t - 0.0065) / 0.0045), 0.0)
            + 0.95 * np.where(t >= 0.0130, np.exp(-(t - 0.0130) / 0.0160), 0.0)
        )
        punch = 0.45 * np.sin(2.0 * np.pi * 1250.0 * t) * np.exp(-t / 0.003)
        out = filtered * env + punch
    elif preset == "rimshot":
        # Crisp woody rimshot for Side / 8B Trigger distinction
        dur = 0.045
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        body = (
            0.75 * np.sin(2.0 * np.pi * 1580.0 * t) * np.exp(-t / 0.0055)
            + 0.55 * np.sin(2.0 * np.pi * 2380.0 * t) * np.exp(-t / 0.0035)
            + 0.40 * np.sin(2.0 * np.pi * 690.0 * t) * np.exp(-t / 0.0075)
        )
        snap = rng.standard_normal(n) * np.exp(-t / 0.0022) * 0.45
        out = body + snap
    elif preset == "click":
        # Ultra-tight digital analysis tick (ideal for 32nd bursts & high-BPM speedcore)
        dur = 0.018
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        out = (
            0.85 * np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.0024)
            + 0.50 * np.sin(2.0 * np.pi * 4100.0 * t) * np.exp(-t / 0.0012)
        )
    else:
        # Default 'woodblock': pitched dual-formant woodblock transient (clear pitch, zero smear)
        dur = 0.038
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        f_sweep = 1040.0 + 380.0 * np.exp(-t / 0.0018)
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
        out = (
            0.85 * np.sin(phase) * np.exp(-t / 0.0072)
            + 0.42 * np.sin(phase * 1.52) * np.exp(-t / 0.0040)
            + 0.30 * rng.standard_normal(n) * np.exp(-t / 0.0014)
        )

    peak = float(np.max(np.abs(out))) + 1e-9
    return (out / peak * 0.92).astype(np.float32)


def load_custom_wav_sample(wav_path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load and resample an external .wav clap effect to mono float32 at `sr`."""
    file_sr, data = wavfile.read(str(wav_path))
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float32) - 128.0) / 128.0
    else:
        arr = data.astype(np.float32)

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if file_sr != sr and len(arr) > 4:
        target_len = max(1, int(round(len(arr) * float(sr) / float(file_sr))))
        arr = sp_signal.resample(arr, target_len).astype(np.float32)
    peak = float(np.max(np.abs(arr))) + 1e-9
    return (arr[:sr] / peak * 0.92).astype(np.float32)


def synthesize_clap_track(
    notes: List[Dict[str, Any]],
    duration_sec: float,
    preset: str = "woodblock",
    distinct_side_trigger: bool = True,
    metronome_guide: bool = False,
    base_bpm: float = 160.0,
    offset_ms: float = 0.0,
    custom_sample: Optional[np.ndarray] = None,
    sr: int = SAMPLE_RATE,
    clap_offset_ms: float = 0.0,
) -> np.ndarray:
    """
    Synthesize a stereo float32 clap track (shape [N, 2]) at 48,000 Hz with 0.02ms sample accuracy.
    `clap_offset_ms` shifts clap & metronome hits relative to music/video (negative = earlier, positive = later).
    """
    total_samples = max(int(math.ceil(duration_sec * sr)) + sr, sr)
    mix_l = np.zeros(total_samples, dtype=np.float32)
    mix_r = np.zeros(total_samples, dtype=np.float32)

    main_snd = custom_sample if custom_sample is not None else build_percussion_sample(preset, sr=sr)
    side_snd = build_percussion_sample("rimshot" if preset != "rimshot" else "clap", sr=sr)
    metro_hi = build_percussion_sample("click", sr=sr) * 0.42
    metro_lo = sp_signal.resample(metro_hi, int(len(metro_hi) * 1.32)).astype(np.float32) * 0.72

    # Group notes within 2ms into simultaneous hit events so chords don't clip or phase-comb
    shift_ms = float(clap_offset_ms)
    sorted_notes = sorted(notes, key=lambda n: float(n["time_ms"]))
    grouped_events: List[Tuple[float, List[Dict[str, Any]]]] = []
    for n in sorted_notes:
        t_ms = float(n["time_ms"]) + shift_ms
        if t_ms < 0:
            continue
        if grouped_events and abs(t_ms - grouped_events[-1][0]) <= 1.8:
            grouped_events[-1][1].append(n)
        else:
            grouped_events.append((t_ms, [n]))

    for t_ms, grp in grouped_events:
        idx = int(round((t_ms / 1000.0) * sr))
        if idx < 0 or idx >= total_samples - 8:
            continue

        has_main = any(g.get("role", "main") == "main" for g in grp)
        has_special = any(g.get("role", "main") in ("side", "trigger") for g in grp)
        chord_boost = 1.14 if len(grp) >= 2 else 1.0

        if distinct_side_trigger and has_special:
            # Slight stereo spatial hint for L vs R side/trigger!
            has_left = any(g.get("lane") in ("SL", "TL") for g in grp)
            has_right = any(g.get("lane") in ("SR", "TR") for g in grp)
            pan_l = 1.08 if has_left and not has_right else (0.78 if has_right and not has_left else 0.95)
            pan_r = 1.08 if has_right and not has_left else (0.78 if has_left and not has_right else 0.95)

            end_s = min(total_samples, idx + len(side_snd))
            sl = end_s - idx
            mix_l[idx:end_s] += side_snd[:sl] * (0.92 * pan_l * chord_boost)
            mix_r[idx:end_s] += side_snd[:sl] * (0.92 * pan_r * chord_boost)
            if has_main:
                end_m = min(total_samples, idx + len(main_snd))
                ml = end_m - idx
                mix_l[idx:end_m] += main_snd[:ml] * 0.72
                mix_r[idx:end_m] += main_snd[:ml] * 0.72
        else:
            end_m = min(total_samples, idx + len(main_snd))
            ml = end_m - idx
            mix_l[idx:end_m] += main_snd[:ml] * chord_boost
            mix_r[idx:end_m] += main_snd[:ml] * chord_boost

    if metronome_guide and base_bpm > 1.0:
        beat_sec = 60.0 / float(base_bpm)
        t_cur = max(0.0, (float(offset_ms) + shift_ms) / 1000.0)
        beat_idx = 0
        while t_cur < duration_sec:
            idx = int(round(t_cur * sr))
            snd = metro_hi if (beat_idx % 4 == 0) else metro_lo
            if 0 <= idx < total_samples - len(snd):
                mix_l[idx:idx + len(snd)] += snd
                mix_r[idx:idx + len(snd)] += snd
            t_cur += beat_sec
            beat_idx += 1

    target_len = int(round(duration_sec * sr))
    stereo = np.stack([mix_l[:target_len], mix_r[:target_len]], axis=1)
    return stereo


def extract_media_audio_pcm(media_path: Path, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, float]:
    """
    Decode audio track from any video/audio file using bundled FFmpeg into float32 stereo [N, 2].
    If the video has no audio stream, returns silent stereo matching the video duration.
    """
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-i", str(media_path),
        "-vn",
        "-ac", "2",
        "-ar", str(sr),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode == 0 and len(proc.stdout) >= 8:
        pcm = np.frombuffer(proc.stdout, dtype=np.float32)
        n_frames = len(pcm) // 2
        stereo = pcm[:n_frames * 2].reshape(n_frames, 2).copy()
        return stereo, float(n_frames) / float(sr)

    # Fallback: check video duration via OpenCV if silent video
    cap = cv2.VideoCapture(str(media_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    dur = max(1.0, float(frames) / float(fps))
    n_frames = int(round(dur * sr))
    return np.zeros((n_frames, 2), dtype=np.float32), dur


def write_mixed_wav(
    out_wav: Path,
    base_audio: Optional[np.ndarray],
    clap_audio: np.ndarray,
    music_gain: float = 0.85,
    clap_gain: float = 1.10,
    sr: int = SAMPLE_RATE,
) -> Path:
    """Mix original song audio + clap track with soft ceiling limiter and save 16-bit PCM WAV."""
    n = len(clap_audio)
    if base_audio is not None and len(base_audio) > 0:
        n = max(len(base_audio), len(clap_audio))
        mix = np.zeros((n, 2), dtype=np.float32)
        mix[:len(base_audio)] += base_audio * float(music_gain)
        mix[:len(clap_audio)] += clap_audio * float(clap_gain)
    else:
        mix = clap_audio * float(clap_gain)

    # Transparent soft-knee limiter above 0.92 so loud hits never hard-clip
    abs_m = np.abs(mix)
    over = abs_m > 0.90
    if np.any(over):
        mix = np.where(over, np.sign(mix) * (0.90 + 0.09 * np.tanh((abs_m - 0.90) / 0.15)), mix)
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), sr, pcm16)
    return out_wav


def export_overlay_video(
    source_video: Path,
    out_mp4: Path,
    notes: List[Dict[str, Any]],
    base_bpm: float,
    offset_ms: float = 0.0,
    preset: str = "woodblock",
    distinct_side_trigger: bool = True,
    metronome_guide: bool = False,
    music_gain: float = 0.85,
    clap_gain: float = 1.15,
    custom_sample: Optional[np.ndarray] = None,
    clap_offset_ms: float = 0.0,
) -> Path:
    """
    Mode 1: Overlay sample-accurate clap sounds onto an existing gameplay video
    using `-c:v copy` (lossless original video stream, completes in seconds).
    """
    base_audio, dur_sec = extract_media_audio_pcm(source_video)
    clap_audio = synthesize_clap_track(
        notes=notes,
        duration_sec=dur_sec,
        preset=preset,
        distinct_side_trigger=distinct_side_trigger,
        metronome_guide=metronome_guide,
        base_bpm=base_bpm,
        offset_ms=offset_ms,
        custom_sample=custom_sample,
        clap_offset_ms=clap_offset_ms,
    )
    tmp_wav = out_mp4.with_suffix(".mix_tmp.wav")
    try:
        write_mixed_wav(tmp_wav, base_audio, clap_audio, music_gain=music_gain, clap_gain=clap_gain)
        ffmpeg = get_ffmpeg()
        cmd = [
            ffmpeg, "-y", "-nostdin", "-v", "error",
            "-i", str(source_video),
            "-i", str(tmp_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg mux failed: {proc.stderr}")
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
    return out_mp4


def _get_lane_order(mode: str) -> List[Tuple[str, str, int]]:
    """Returns [(lane_id, role, width_px), ...] for the rendered rhythm-analysis gear."""
    m = mode.upper()
    if m == "4B":
        return [("SL", "side", 34), ("1", "main", 58), ("2", "main", 58), ("3", "main", 58), ("4", "main", 58), ("SR", "side", 34)]
    if m == "5B":
        return [("SL", "side", 32), ("1", "main", 50), ("2", "main", 50), ("3", "main", 52), ("4", "main", 50), ("5", "main", 50), ("SR", "side", 32)]
    if m == "6B":
        return [("SL", "side", 30), ("1", "main", 44), ("2", "main", 44), ("3", "main", 44), ("4", "main", 44), ("5", "main", 44), ("6", "main", 44), ("SR", "side", 30)]
    # 8B
    return [
        ("SL", "side", 24), ("TL", "trigger", 30),
        ("1", "main", 40), ("2", "main", 40), ("3", "main", 40),
        ("4", "main", 40), ("5", "main", 40), ("6", "main", 40),
        ("TR", "trigger", 30), ("SR", "side", 24),
    ]


def _djmax_key_color_bgr(mode: str, lane: str) -> Tuple[int, int, int]:
    if lane in ("TL", "TR"):
        return (62, 58, 232)
    if lane in ("SL", "SR"):
        return (226, 198, 52)
    idx = int(lane)
    if mode.upper() == "4B":
        return (236, 238, 244) if idx in (1, 4) else (235, 146, 58)
    if mode.upper() == "5B":
        if idx == 3:
            return (62, 206, 240)
        return (236, 238, 244) if idx in (1, 5) else (235, 146, 58)
    if idx in (2, 5):
        return (235, 146, 58)
    return (236, 238, 244)


def _build_timing_segments(
    base_bpm: float,
    offset_ms: float,
    bpm_changes: Optional[List[Dict[str, float]]] = None,
) -> List[Tuple[float, float, float]]:
    """Build [(start_measure, start_ms, bpm), ...] matching parser.compute_timing_map."""
    base = max(1.0, float(base_bpm))
    segs: List[Tuple[float, float, float]] = [(0.0, float(offset_ms), base)]
    if not bpm_changes:
        return segs
    for ch in sorted(bpm_changes, key=lambda x: float(x.get("measure", 0.0))):
        m = max(0.0, float(ch.get("measure", 0.0)))
        nb = max(1.0, float(ch.get("bpm", base)))
        prev_m, prev_ms, prev_bpm = segs[-1]
        if m <= prev_m + 1e-9:
            segs[-1] = (prev_m, prev_ms, nb)
        else:
            cur_ms = prev_ms + (m - prev_m) * (60000.0 / prev_bpm) * 4.0
            segs.append((m, cur_ms, nb))
    return segs


def _measure_pos_to_ms(m_float: float, segs: List[Tuple[float, float, float]]) -> float:
    chosen = segs[0]
    for seg in segs:
        if m_float >= seg[0] - 1e-9:
            chosen = seg
        else:
            break
    m0, ms0, bpm = chosen
    return ms0 + (m_float - m0) * (60000.0 / bpm) * 4.0


def _ms_to_measure_pos(t_ms: float, segs: List[Tuple[float, float, float]]) -> Tuple[float, float]:
    chosen = segs[0]
    for seg in segs:
        if t_ms >= seg[1] - 1e-6:
            chosen = seg
        else:
            break
    m0, ms0, bpm = chosen
    m_float = m0 + (t_ms - ms0) / ((60000.0 / bpm) * 4.0)
    return m_float, bpm


def draw_analysis_chart_panel(
    canvas: np.ndarray,
    x_off: int,
    width: int,
    height: int,
    t_ms: float,
    notes: List[Dict[str, Any]],
    mode: str,
    base_bpm: float,
    offset_ms: float,
    scroll_speed: float = 2.4,
    scroll_mode: str = "cmod",
    color_mode: str = "subdivision",
    bpm_changes: Optional[List[Dict[str, float]]] = None,
    show_soflan: bool = True,
    timing_segs: Optional[List[Tuple[float, float, float]]] = None,
) -> None:
    """
    Draw a single frame of the Rhythm Analysis Falling-Note Viewport into `canvas[:, x_off:x_off+width]`.
    Clean utilitarian dark workstation rendering (no cheesy glows or gradients).
    """
    panel = canvas[:, x_off:x_off + width]
    panel[:] = (18, 19, 22)

    lanes = _get_lane_order(mode)
    gear_w = sum(w for _, _, w in lanes)
    gx0 = max(16, (width - gear_w) // 2 - 48)
    gx1 = gx0 + gear_w
    judge_y = int(height * 0.84)

    # Gear track background
    cv2.rectangle(panel, (gx0, 0), (gx1, height), (12, 13, 15), -1)

    # Lane X lookup & vertical lane dividers
    lane_x: Dict[str, Tuple[int, int, str]] = {}
    cx = gx0
    for lid, role, lw in lanes:
        lane_x[lid] = (cx, cx + lw, role)
        if role == "trigger":
            cv2.rectangle(panel, (cx, 0), (cx + lw, judge_y), (16, 13, 20), -1)
        elif role == "side":
            cv2.rectangle(panel, (cx, 0), (cx + lw, judge_y), (17, 17, 14), -1)
        cv2.line(panel, (cx, 0), (cx, height), (34, 37, 43), 1)
        # Lane label below judgment line
        cv2.putText(
            panel, lid, (cx + max(4, lw // 2 - 7), judge_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (128, 134, 145), 1, cv2.LINE_AA
        )
        cx += lw
    cv2.line(panel, (gx0, 0), (gx0, height), (92, 98, 110), 1)
    cv2.line(panel, (gx1, 0), (gx1, height), (92, 98, 110), 1)

    # Pixels per millisecond based on scroll_speed
    px_per_ms = 0.32 * float(scroll_speed)
    visible_ahead_ms = judge_y / px_per_ms
    visible_behind_ms = (height - judge_y) / px_per_ms

    # Draw scrolling measure & beat lines (SOFLAN-aware, supports both CMOD and XMOD!)
    segs = timing_segs if timing_segs is not None else _build_timing_segments(base_bpm, offset_ms, bpm_changes)
    is_xmod = str(scroll_mode).lower() == "xmod"
    cur_m_f, cur_bpm = _ms_to_measure_pos(t_ms, segs)
    base_meas_ms = (60000.0 / max(1.0, float(base_bpm))) * 4.0
    px_per_meas = base_meas_ms * px_per_ms

    def _pos_to_y(m_val: float, ms_val: float) -> int:
        if is_xmod:
            return int(round(judge_y - (m_val - cur_m_f) * px_per_meas))
        return int(round(judge_y - (ms_val - t_ms) * px_per_ms))

    if is_xmod:
        first_m = max(0, int(math.floor(cur_m_f - (height - judge_y) / px_per_meas)))
        last_m = max(0, int(math.ceil(cur_m_f + judge_y / px_per_meas)))
    else:
        m_behind, _ = _ms_to_measure_pos(t_ms - visible_behind_ms, segs)
        m_ahead, _ = _ms_to_measure_pos(t_ms + visible_ahead_ms, segs)
        first_m = max(0, int(math.floor(m_behind)))
        last_m = max(0, int(math.ceil(m_ahead)))

    for m_idx in range(first_m, last_m + 1):
        for sub in range(16):
            mf = m_idx + sub / 16.0
            st = 0.0 if is_xmod else _measure_pos_to_ms(mf, segs)
            sy = _pos_to_y(mf, st)
            if sy < 0 or sy > judge_y + 6:
                continue
            if sub == 0:
                cv2.line(panel, (gx0, sy), (gx1, sy), (135, 140, 152), 1)
                cv2.putText(
                    panel, f"M{m_idx + 1:03d}", (max(4, gx0 - 44), sy - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (145, 150, 162), 1, cv2.LINE_AA
                )
            elif sub % 4 == 0:
                cv2.line(panel, (gx0, sy), (gx1, sy), (58, 62, 70), 1)
            elif sub % 2 == 0:
                cv2.line(panel, (gx0, sy), (gx1, sy), (32, 35, 40), 1)

    # Optional green SOFLAN (BPM change) horizontal lines & badges
    if show_soflan and bpm_changes:
        for ch in bpm_changes:
            bm = float(ch.get("measure", 0.0))
            bbpm = float(ch.get("bpm", base_bpm))
            bt = 0.0 if is_xmod else _measure_pos_to_ms(bm, segs)
            by = _pos_to_y(bm, bt)
            if by < -12 or by > judge_y + 10:
                continue
            cv2.line(panel, (gx0 - 4, by), (gx1 + 4, by), (107, 194, 46), 2)
            bpm_lbl = f"BPM {int(round(bbpm))}" if abs(bbpm - round(bbpm)) < 1e-3 else f"BPM {bbpm:.1f}"
            (tw, _th), _ = cv2.getTextSize(bpm_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            bx = (gx1 + 6) if (gx1 + 16 + tw <= width - 4) else (gx0 + 4)
            cv2.rectangle(panel, (bx, by - 9), (bx + tw + 8, by + 7), (18, 23, 14), -1)
            cv2.rectangle(panel, (bx, by - 9), (bx + tw + 8, by + 7), (107, 194, 46), 1)
            cv2.putText(panel, bpm_lbl, (bx + 4, by + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 230, 94), 1, cv2.LINE_AA)

    # Judgment line
    cv2.line(panel, (gx0 - 4, judge_y), (gx1 + 4, judge_y), (42, 162, 224), 2)

    # Draw visible notes
    note_h = 8
    active_subdivs: List[int] = []
    for n in notes:
        nt = float(n["time_ms"])
        et = float(n.get("end_time_ms", nt))
        nm_start = float(n.get("measure", 0)) + float(n.get("pos", 0.0))
        nm_end = nm_start + float(n.get("duration", 0.0))
        if is_xmod:
            if nm_end < first_m - 0.5 or nm_start > last_m + 0.5:
                continue
        else:
            if et < t_ms - 80.0 or nt > t_ms + visible_ahead_ms + 40.0:
                continue
        lid = n["lane"]
        if lid not in lane_x:
            continue
        lx0, lx1, _ = lane_x[lid]
        y_head = _pos_to_y(nm_start, nt)

        if color_mode == "subdivision":
            col = SUBDIV_COLORS_BGR.get(int(n.get("subdivision", 16)), (180, 185, 195))
        else:
            col = _djmax_key_color_bgr(mode, lid)

        if n.get("kind") == "long" and et > nt + 1.0:
            y_tail = _pos_to_y(nm_end, et)
            y_draw_head = min(judge_y, y_head)
            if y_draw_head > y_tail:
                body_c = tuple(int(c * 0.48) for c in col)
                cv2.rectangle(panel, (lx0 + 3, max(0, y_tail)), (lx1 - 3, y_draw_head), body_c, -1)
                cv2.rectangle(panel, (lx0 + 3, max(0, y_tail)), (lx1 - 3, max(0, y_tail) + 4), col, -1)

        if nt >= t_ms - 28.0:
            cv2.rectangle(panel, (lx0 + 2, y_head - note_h), (lx1 - 2, y_head), col, -1)

        # Crisp rectangular hit indicator right on judgment line when struck
        if -8.0 <= (t_ms - nt) <= 55.0:
            active_subdivs.append(int(n.get("subdivision", 4)))
            alpha = 1.0 - max(0.0, (t_ms - nt)) / 55.0
            flash_c = tuple(min(255, int(c * (0.65 + 0.5 * alpha))) for c in col)
            cv2.rectangle(panel, (lx0 + 1, judge_y - 4), (lx1 - 1, judge_y + 4), flash_c, -1)

    # Right-side crisp HUD / Subdivision Legend
    hud_x = gx1 + 18
    if hud_x + 108 <= width:
        cur_m = max(1, int(math.floor(cur_m_f)) + 1)
        bpm_col = (150, 230, 94) if abs(cur_bpm - float(base_bpm)) > 0.05 else (218, 222, 230)
        cv2.putText(panel, f"{mode}  {cur_bpm:.1f} BPM", (hud_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, bpm_col, 1, cv2.LINE_AA)
        cv2.putText(panel, f"MEASURE {cur_m:03d}", (hud_x, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 154, 165), 1, cv2.LINE_AA)
        cv2.putText(panel, f"{t_ms / 1000.0:06.2f} s", (hud_x, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 154, 165), 1, cv2.LINE_AA)

        if active_subdivs:
            finest = max(active_subdivs)
            c_sub = SUBDIV_COLORS_BGR.get(finest, (200, 200, 200))
            cv2.rectangle(panel, (hud_x, 88), (hud_x + 88, 112), (28, 30, 35), -1)
            cv2.rectangle(panel, (hud_x, 88), (hud_x + 4, 112), c_sub, -1)
            cv2.putText(panel, f"1/{finest} BEAT", (hud_x + 11, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.40, c_sub, 1, cv2.LINE_AA)

        if color_mode == "subdivision":
            ly = 144
            cv2.putText(panel, "BEAT GRID", (hud_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (118, 124, 135), 1, cv2.LINE_AA)
            for idx_s, d in enumerate([4, 8, 12, 16, 24, 32, 48, 64]):
                ry = ly + 18 + idx_s * 19
                sc = SUBDIV_COLORS_BGR[d]
                cv2.rectangle(panel, (hud_x, ry - 8), (hud_x + 12, ry), sc, -1)
                lbl = f"1/{d}" + (" (3T)" if d in (12, 24, 48) else "")
                cv2.putText(panel, lbl, (hud_x + 18, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 180, 190), 1, cv2.LINE_AA)


def export_generated_or_sbs_video(
    out_mp4: Path,
    notes: List[Dict[str, Any]],
    mode: str,
    base_bpm: float,
    offset_ms: float = 0.0,
    source_media: Optional[Path] = None,
    side_by_side: bool = False,
    scroll_speed: float = 2.4,
    scroll_mode: str = "cmod",
    color_mode: str = "subdivision",
    preset: str = "woodblock",
    distinct_side_trigger: bool = True,
    metronome_guide: bool = False,
    music_gain: float = 0.85,
    clap_gain: float = 1.15,
    fps: float = 60.0,
    custom_sample: Optional[np.ndarray] = None,
    bpm_changes: Optional[List[Dict[str, float]]] = None,
    show_soflan: bool = True,
    clap_offset_ms: float = 0.0,
) -> Path:
    """
    Mode 2 ('generated') & Mode 3 ('side_by_side'):
    Stream rendered 60fps frames directly into bundled FFmpeg with mixed 48kHz clap audio.
    """
    base_audio: Optional[np.ndarray] = None
    cap: Optional[cv2.VideoCapture] = None

    max_note_sec = max((float(n.get("end_time_ms", n["time_ms"])) for n in notes), default=4000.0) / 1000.0 + 1.8

    if source_media is not None and source_media.exists():
        base_audio, media_dur = extract_media_audio_pcm(source_media)
        dur_sec = max(media_dur, min(max_note_sec, media_dur + 0.5))
        if side_by_side:
            cap = cv2.VideoCapture(str(source_media))
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            if src_fps and 15.0 <= src_fps <= 120.0:
                fps = float(src_fps)
    else:
        dur_sec = max(2.5, max_note_sec)
        side_by_side = False

    out_h = 720
    chart_w = 560 if side_by_side else 960
    left_w = 720 if side_by_side else 0
    out_w = left_w + chart_w

    clap_audio = synthesize_clap_track(
        notes=notes,
        duration_sec=dur_sec,
        preset=preset,
        distinct_side_trigger=distinct_side_trigger,
        metronome_guide=metronome_guide,
        base_bpm=base_bpm,
        offset_ms=offset_ms,
        custom_sample=custom_sample,
        clap_offset_ms=clap_offset_ms,
    )

    tmp_wav = out_mp4.with_suffix(".render_tmp.wav")
    write_mixed_wav(tmp_wav, base_audio, clap_audio, music_gain=music_gain, clap_gain=clap_gain)

    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps:.4f}",
        "-i", "pipe:0",
        "-i", str(tmp_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k",
        "-shortest",
        str(out_mp4),
    ]

    timing_segs = _build_timing_segments(base_bpm, offset_ms, bpm_changes)
    total_frames = max(1, int(round(dur_sec * fps)))
    frame_buf = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            t_ms = (float(f_idx) / fps) * 1000.0
            if side_by_side and cap is not None:
                ok, vframe = cap.read()
                if ok and vframe is not None:
                    vh, vw = vframe.shape[:2]
                    scale = min(left_w / float(vw), out_h / float(vh))
                    nw, nh = max(1, int(vw * scale)), max(1, int(vh * scale))
                    resized = cv2.resize(vframe, (nw, nh), interpolation=cv2.INTER_AREA)
                    frame_buf[:, :left_w] = (10, 11, 13)
                    yo = (out_h - nh) // 2
                    xo = (left_w - nw) // 2
                    frame_buf[yo:yo + nh, xo:xo + nw] = resized
                cv2.line(frame_buf, (left_w - 1, 0), (left_w - 1, out_h), (46, 50, 58), 1)

            draw_analysis_chart_panel(
                frame_buf,
                x_off=left_w,
                width=chart_w,
                height=out_h,
                t_ms=t_ms,
                notes=notes,
                mode=mode,
                base_bpm=base_bpm,
                offset_ms=offset_ms,
                scroll_speed=scroll_speed,
                scroll_mode=scroll_mode,
                color_mode=color_mode,
                bpm_changes=bpm_changes,
                show_soflan=show_soflan,
                timing_segs=timing_segs,
            )
            proc.stdin.write(frame_buf.tobytes())
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg video encode failed: {stderr_out}")
    finally:
        if cap is not None:
            cap.release()
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)

    return out_mp4


def generate_demo_gameplay_mp4(
    out_mp4: Path,
    notes: List[Dict[str, Any]],
    mode: str,
    base_bpm: float,
    offset_ms: float = 600.0,
) -> Path:
    """
    Create a synthetic silent-clap 'original gameplay video' (with synth backing music ONLY, NO claps yet!)
    so users can immediately test Mode 1 ('기존 영상에 클랩음 대입') & Mode 3 ('2분할 비교 영상') out of the box!
    """
    sr = SAMPLE_RATE
    max_note_sec = max((float(n.get("end_time_ms", n["time_ms"])) for n in notes), default=4000.0) / 1000.0 + 1.4
    dur_sec = max(3.0, max_note_sec)
    n_samples = int(round(dur_sec * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Synthesize a subtle electronic synth backing track (kick + bass + synth lead on notes, WITHOUT sharp claps)
    music = np.zeros(n_samples, dtype=np.float32)
    beat_sec = 60.0 / float(base_bpm)
    bt = float(offset_ms) / 1000.0
    while bt < dur_sec:
        idx = int(round(bt * sr))
        klen = min(int(0.16 * sr), n_samples - idx)
        if idx >= 0 and klen > 16:
            kt = np.arange(klen, dtype=np.float64) / sr
            kick_f = 52.0 + 115.0 * np.exp(-kt / 0.018)
            kick = 0.38 * np.sin(2.0 * np.pi * np.cumsum(kick_f) / sr) * np.exp(-kt / 0.09)
            music[idx:idx + klen] += kick.astype(np.float32)
        bt += beat_sec

    scale_freqs = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25]
    for i, n in enumerate(notes):
        idx = int(round((float(n["time_ms"]) / 1000.0) * sr))
        dur_n = max(0.08, (float(n.get("end_time_ms", n["time_ms"])) - float(n["time_ms"])) / 1000.0)
        slen = min(int(dur_n * sr), n_samples - idx)
        if idx >= 0 and slen > 16:
            st = np.arange(slen, dtype=np.float64) / sr
            freq = scale_freqs[(hash(n["lane"]) + i) % len(scale_freqs)]
            tone = 0.14 * np.sin(2.0 * np.pi * freq * st) * np.exp(-st / max(0.09, dur_n * 0.8))
            music[idx:idx + slen] += tone.astype(np.float32)

    stereo_music = np.stack([music, music], axis=1)
    tmp_wav = out_mp4.with_suffix(".demo_music.wav")
    write_mixed_wav(tmp_wav, stereo_music, np.zeros_like(stereo_music), music_gain=1.0, clap_gain=0.0)

    ffmpeg = get_ffmpeg()
    w, h, fps = 854, 480, 60.0
    cmd = [
        ffmpeg, "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.2f}",
        "-i", "pipe:0",
        "-i", str(tmp_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_mp4),
    ]
    total_frames = max(1, int(round(dur_sec * fps)))
    buf = np.zeros((h, w, 3), dtype=np.uint8)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            t_ms = (float(f_idx) / fps) * 1000.0
            draw_analysis_chart_panel(
                buf, 0, w, h, t_ms, notes, mode, base_bpm, offset_ms,
                scroll_speed=2.2, color_mode="djmax"
            )
            proc.stdin.write(buf.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Demo MP4 encode failed: {err}")
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
    return out_mp4
