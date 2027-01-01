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
import re
import subprocess
import uuid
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
    192: (176, 162, 154), # Other / Non-64th Gray
}

SUBDIV_SIMPLE_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    4:  (82, 82, 226),    # 1/4  Red
    8:  (228, 144, 72),   # 1/8  Blue
    12: (224, 108, 158),  # 3T   Violet
    16: (56, 196, 232),   # 1/16 Yellow
    24: (224, 108, 158),  # 3T   Violet
    32: (176, 162, 154),  # 32+  Gray
    48: (224, 108, 158),  # 3T   Violet
    64: (176, 162, 154),  # 32+  Gray
    192: (176, 162, 154), # 32+  Gray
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
    try:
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
        if len(arr) == 0:
            raise ValueError("빈 WAV 파일입니다.")
        if file_sr != sr and len(arr) > 4:
            target_len = max(1, int(round(len(arr) * float(sr) / float(file_sr))))
            arr = sp_signal.resample(arr, target_len).astype(np.float32)
    except ValueError as ve:
        if "빈 WAV" in str(ve):
            raise
        # Fallback to bundled FFmpeg for ADPCM / extensible / non-standard WAV formats
        proc = subprocess.run(
            [
                get_ffmpeg(), "-nostdin", "-v", "error", "-i", str(wav_path),
                "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0 or len(proc.stdout) < 4:
            raise ValueError(f"WAV 디코딩 실패: {ve}") from ve
        arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) == 0:
        raise ValueError("빈 WAV 파일입니다.")
    peak = float(np.max(np.abs(arr))) + 1e-9
    return (arr[:sr] / peak * 0.92).astype(np.float32)


def _prepare_clap_events(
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
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[int, np.ndarray, float, float]]:
    """
    Build a sorted list of (start_sample_idx, mono_sample_arr, gain_l, gain_r) hit events.
    Shared by both in-memory `synthesize_clap_track` and O(1)-RAM chunked streaming exports.
    """
    main_snd = custom_sample if custom_sample is not None else build_percussion_sample(preset, sr=sr)
    side_snd = build_percussion_sample("rimshot" if preset != "rimshot" else "clap", sr=sr)
    metro_hi = build_percussion_sample("click", sr=sr) * 0.42
    metro_lo = sp_signal.resample(metro_hi, int(len(metro_hi) * 1.32)).astype(np.float32) * 0.72

    # Group notes within 1.8ms into simultaneous hit events so chords don't clip or phase-comb
    shift_ms = float(clap_offset_ms)
    valid_notes: List[Tuple[float, Dict[str, Any]]] = []
    for n in notes:
        if not isinstance(n, dict):
            continue
        raw_t = n.get("time_ms")
        if raw_t is None:
            continue
        try:
            tf = float(raw_t)
        except (ValueError, TypeError):
            continue
        if math.isfinite(tf):
            valid_notes.append((tf, n))
    valid_notes.sort(key=lambda x: x[0])
    grouped_events: List[Tuple[float, List[Dict[str, Any]]]] = []
    for raw_t_ms, n in valid_notes:
        t_ms = raw_t_ms + shift_ms
        if t_ms < 0:
            continue
        if grouped_events and abs(t_ms - grouped_events[-1][0]) <= 1.8:
            grouped_events[-1][1].append(n)
        else:
            grouped_events.append((t_ms, [n]))

    events: List[Tuple[int, np.ndarray, float, float]] = []
    for t_ms, grp in grouped_events:
        idx = int(round((t_ms / 1000.0) * sr))
        if idx < 0:
            continue

        has_main = any(g.get("role", "main") == "main" for g in grp)
        has_special = any(g.get("role", "main") in ("side", "trigger") for g in grp)
        chord_boost = 1.14 if len(grp) >= 2 else 1.0

        if distinct_side_trigger and has_special:
            # Slight stereo spatial hint for L vs R side/trigger
            has_left = any(g.get("lane") in ("SL", "TL") for g in grp)
            has_right = any(g.get("lane") in ("SR", "TR") for g in grp)
            pan_l = 1.08 if has_left and not has_right else (0.78 if has_right and not has_left else 0.95)
            pan_r = 1.08 if has_right and not has_left else (0.78 if has_left and not has_right else 0.95)
            events.append((idx, side_snd, 0.92 * pan_l * chord_boost, 0.92 * pan_r * chord_boost))
            if has_main:
                events.append((idx, main_snd, 0.72, 0.72))
        else:
            events.append((idx, main_snd, chord_boost, chord_boost))

    if metronome_guide and base_bpm > 1.0 and duration_sec > 0.0:
        segs_m = _build_timing_segments(float(base_bpm), float(offset_ms), bpm_changes)
        dur_ms = float(duration_sec) * 1000.0
        max_beats = int(dur_ms / 15.0) + 1024
        beat_idx = 0
        while beat_idx < max_beats:
            t_beat_ms = _measure_pos_to_ms(beat_idx * 0.25, segs_m) + shift_ms
            if t_beat_ms >= dur_ms:
                break
            if t_beat_ms >= 0.0:
                idx = int(round((t_beat_ms / 1000.0) * sr))
                snd = metro_hi if (beat_idx % 4 == 0) else metro_lo
                events.append((idx, snd, 1.0, 1.0))
            beat_idx += 1

    events.sort(key=lambda e: e[0])
    return events


def _render_clap_events_into_chunk(
    chunk: np.ndarray,
    chunk_start: int,
    events: List[Tuple[int, np.ndarray, float, float]],
    gain: float = 1.0,
) -> None:
    """Add all clap/metronome events overlapping [chunk_start, chunk_start + len(chunk)) in-place."""
    if gain == 0.0 or not events:
        return
    c_len = len(chunk)
    chunk_end = chunk_start + c_len
    for ev_start, snd, gl, gr in events:
        if ev_start >= chunk_end:
            break
        ev_end = ev_start + len(snd)
        if ev_end <= chunk_start:
            continue
        ov_start = max(chunk_start, ev_start)
        ov_end = min(chunk_end, ev_end)
        s0 = ov_start - ev_start
        s1 = ov_end - ev_start
        c0 = ov_start - chunk_start
        c1 = ov_end - chunk_start
        seg = snd[s0:s1]
        chunk[c0:c1, 0] += seg * (gl * gain)
        chunk[c0:c1, 1] += seg * (gr * gain)


def _limit_and_convert_chunk_int16(chunk: np.ndarray) -> np.ndarray:
    """Apply transparent soft-knee ceiling limiter (>0.90) in-place on a small chunk and convert to int16."""
    abs_m = np.abs(chunk)
    over = abs_m > 0.90
    if np.any(over):
        chunk[over] = np.sign(chunk[over]) * (0.90 + 0.09 * np.tanh((abs_m[over] - 0.90) / 0.15))
    np.multiply(chunk, 32767.0, out=chunk)
    np.clip(chunk, -32768.0, 32767.0, out=chunk)
    return chunk.astype(np.int16)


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
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """
    Synthesize a stereo float32 clap track (shape [N, 2]) at 48,000 Hz with 0.02ms sample accuracy.
    `clap_offset_ms` shifts clap & metronome hits relative to music/video (negative = earlier, positive = later).
    """
    target_len = max(1, int(round(duration_sec * sr)))
    stereo = np.zeros((target_len, 2), dtype=np.float32)
    events = _prepare_clap_events(
        notes=notes,
        duration_sec=duration_sec,
        preset=preset,
        distinct_side_trigger=distinct_side_trigger,
        metronome_guide=metronome_guide,
        base_bpm=base_bpm,
        offset_ms=offset_ms,
        custom_sample=custom_sample,
        sr=sr,
        clap_offset_ms=clap_offset_ms,
        bpm_changes=bpm_changes,
    )
    _render_clap_events_into_chunk(stereo, 0, events, gain=1.0)
    return stereo


_RE_AUDIO_STREAM = re.compile(
    r"^\s*Stream #0:\d+(?:\[[^\]]+\])?(?:\([^)]*\))?:\s*Audio:",
    re.MULTILINE,
)
_RE_VIDEO_STREAM = re.compile(
    r"^\s*Stream #0:\d+(?:\[[^\]]+\])?(?:\([^)]*\))?:\s*Video:",
    re.MULTILINE,
)
_RE_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RE_TIME_PROGRESS = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")


def _hms_to_sec(h: str, m: str, s: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


def _probe_media_info(media_path: Path) -> Dict[str, Any]:
    """Fast single-call FFmpeg stderr probe for stream counts and container duration."""
    ffmpeg = get_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-i", str(media_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    stderr = proc.stderr or ""
    n_audio = len(_RE_AUDIO_STREAM.findall(stderr))
    has_video = any(
        _RE_VIDEO_STREAM.match(line) and "(attached pic)" not in line.lower()
        for line in stderr.splitlines()
    )
    container_dur: Optional[float] = None
    m_dur = _RE_DURATION.search(stderr)
    if m_dur:
        d = _hms_to_sec(m_dur.group(1), m_dur.group(2), m_dur.group(3))
        if math.isfinite(d) and d > 0.0:
            container_dur = d
    return {
        "n_audio": n_audio,
        "has_video": has_video,
        "container_dur": container_dur,
    }


def _probe_video_duration_sec(media_path: Path, container_dur: Optional[float] = None) -> float:
    """
    Determine reliable video duration in seconds, safely handling duration-less / crash-truncated MKVs
    where OpenCV's CAP_PROP_FRAME_COUNT returns 0 or huge negative garbage values.
    """
    if container_dur is not None and math.isfinite(container_dur) and container_dur > 0.0:
        return float(container_dur)

    # Check OpenCV metadata only when both fps and frame count are sane positive finite numbers
    cap = cv2.VideoCapture(str(media_path))
    try:
        cv_fps = cap.get(cv2.CAP_PROP_FPS)
        cv_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if (
        cv_fps is not None
        and cv_frames is not None
        and math.isfinite(cv_fps)
        and math.isfinite(cv_frames)
        and 1.0 <= cv_fps <= 1000.0
        and 0.0 < cv_frames < 1e9
    ):
        dur = float(cv_frames) / float(cv_fps)
        if dur > 0.0:
            return dur

    # Fast packet-level null remux (no video decode) to derive exact duration of duration-less MKVs
    ffmpeg = get_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-i", str(media_path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    times = _RE_TIME_PROGRESS.findall(proc.stderr or "")
    if times:
        h, m, s = times[-1]
        dur = _hms_to_sec(h, m, s)
        if math.isfinite(dur) and dur > 0.0:
            return dur

    return 1.0


def _select_best_audio_stream(media_path: Path, n_audio: int) -> int:
    """
    When a recording (e.g. 2-track OBS MKV) has multiple audio streams and the default track
    is a silent microphone, quickly sample each track at 8kHz mono and pick the highest-RMS track.
    """
    ffmpeg = get_ffmpeg()

    def _measure_tracks(limit_sec: Optional[int]) -> List[float]:
        rms_list: List[float] = []
        for idx in range(n_audio):
            cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(media_path), "-map", f"0:a:{idx}", "-vn"]
            if limit_sec is not None:
                cmd += ["-t", str(limit_sec)]
            cmd += ["-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1"]
            proc = subprocess.run(cmd, capture_output=True, timeout=60)
            if proc.returncode == 0 and len(proc.stdout) >= 4:
                samples = np.frombuffer(proc.stdout, dtype=np.float32)
                rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) > 0 else 0.0
            else:
                rms = 0.0
            rms_list.append(rms)
        return rms_list

    # Fast 30s probe first; if all tracks are silent in the first 30s, scan full tracks
    rms_scores = _measure_tracks(30)
    if max(rms_scores, default=0.0) < 1e-6:
        rms_scores = _measure_tracks(None)

    best_idx = int(np.argmax(rms_scores)) if rms_scores else 0
    return best_idx


def _read_exact(stream: Any, n_bytes: int) -> bytes:
    """Read exactly n_bytes from a binary pipe stream, returning fewer only at EOF."""
    chunks: List[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")


def extract_media_audio_pcm(media_path: Path, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, float]:
    """
    Decode audio track from any video/audio file using bundled FFmpeg into float32 stereo [N, 2].
    - Preserves audio stream start_time alignment (pads leading silence via aresample=async=1:first_pts=0).
    - Automatically selects the non-silent / loudest audio stream on multi-track OBS recordings.
    - If the video has no audio stream, returns silent stereo matching the true video duration
      (including duration-less / crash-truncated MKVs).
    """
    ffmpeg = get_ffmpeg()
    info = _probe_media_info(media_path)
    n_audio = info["n_audio"]

    if n_audio > 0:
        stream_idx = 0 if n_audio == 1 else _select_best_audio_stream(media_path, n_audio)
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v", "error",
            "-i", str(media_path),
            "-map", f"0:a:{stream_idx}",
            "-vn",
            "-af", "aresample=async=1:first_pts=0",
            "-ac", "2",
            "-ar", str(sr),
            "-f", "f32le",
            "pipe:1",
        ]
        # Stream directly into a single bytearray so np.frombuffer yields a writable array with ZERO .copy()
        buf = bytearray()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf.extend(chunk)
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if rc == 0 and len(buf) >= 8:
            n_frames = len(buf) // 8
            usable = n_frames * 8
            if len(buf) != usable:
                del buf[usable:]
            stereo = np.frombuffer(buf, dtype=np.float32).reshape(n_frames, 2)
            return stereo, float(n_frames) / float(sr)

    # Fallback: silent stereo matching true video duration (guards duration-less MKVs)
    dur = max(1.0, _probe_video_duration_sec(media_path, container_dur=info["container_dur"]))
    n_frames = int(round(dur * sr))
    return np.zeros((n_frames, 2), dtype=np.float32), dur


def _stream_mix_media_to_wav(
    out_wav: Path,
    source_media: Optional[Path],
    notes: List[Dict[str, Any]],
    min_dur_sec: float,
    preset: str = "woodblock",
    distinct_side_trigger: bool = True,
    metronome_guide: bool = False,
    base_bpm: float = 160.0,
    offset_ms: float = 0.0,
    music_gain: float = 0.85,
    clap_gain: float = 1.15,
    custom_sample: Optional[np.ndarray] = None,
    clap_offset_ms: float = 0.0,
    sr: int = SAMPLE_RATE,
    media_info: Optional[Dict[str, Any]] = None,
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """
    O(1)-memory streaming audio mixer: decodes source media audio in 4-second chunks from FFmpeg,
    synthesizes overlapping clap/metronome hits directly into each chunk, applies the soft-knee
    limiter in-place, and writes 16-bit PCM WAV frames directly to disk.
    Returns total written duration in seconds.
    """
    info = media_info
    if source_media is not None and source_media.exists() and info is None:
        info = _probe_media_info(source_media)

    n_audio = info["n_audio"] if (info is not None and source_media is not None and source_media.exists()) else 0
    # Estimate upper bound for metronome generation (covers both min_dur_sec and container_dur)
    metro_dur = max(float(min_dur_sec), float(info["container_dur"] or 0.0) if info else 0.0)
    events = _prepare_clap_events(
        notes=notes,
        duration_sec=metro_dur,
        preset=preset,
        distinct_side_trigger=distinct_side_trigger,
        metronome_guide=metronome_guide,
        base_bpm=base_bpm,
        offset_ms=offset_ms,
        custom_sample=custom_sample,
        sr=sr,
        clap_offset_ms=clap_offset_ms,
        bpm_changes=bpm_changes,
    )

    chunk_frames = sr * 4  # 4s = 192,000 stereo float32 frames (~1.5 MB)
    chunk_bytes = chunk_frames * 8
    min_total_frames = max(1, int(round(max(0.0, float(min_dur_sec)) * sr)))
    mg = float(music_gain)
    cg = float(clap_gain)

    dec_proc: Optional[subprocess.Popen] = None
    if n_audio > 0 and source_media is not None:
        stream_idx = 0 if n_audio == 1 else _select_best_audio_stream(source_media, n_audio)
        dec_cmd = [
            get_ffmpeg(),
            "-nostdin",
            "-v", "error",
            "-i", str(source_media),
            "-map", f"0:a:{stream_idx}",
            "-vn",
            "-af", "aresample=async=1:first_pts=0",
            "-ac", "2",
            "-ar", str(sr),
            "-f", "f32le",
            "pipe:1",
        ]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    written_frames = 0
    try:
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)

            audio_eof = dec_proc is None
            while (not audio_eof) or (written_frames < min_total_frames):
                if not audio_eof and dec_proc is not None and dec_proc.stdout is not None:
                    raw = _read_exact(dec_proc.stdout, chunk_bytes)
                    got_frames = len(raw) // 8
                    if got_frames < chunk_frames:
                        audio_eof = True
                    if got_frames > 0:
                        rem_min = max(0, min_total_frames - written_frames)
                        out_frames = got_frames if not audio_eof else max(got_frames, min(chunk_frames, rem_min))
                        mix = np.zeros((out_frames, 2), dtype=np.float32)
                        if mg != 0.0:
                            src_arr = np.frombuffer(raw[:got_frames * 8], dtype=np.float32).reshape(got_frames, 2)
                            np.multiply(src_arr, mg, out=mix[:got_frames])
                        _render_clap_events_into_chunk(mix, written_frames, events, gain=cg)
                        wf.writeframes(_limit_and_convert_chunk_int16(mix).tobytes())
                        written_frames += out_frames
                        continue

                # Audio EOF reached (or silent/no-audio source); pad remaining frames up to min_total_frames
                rem = min_total_frames - written_frames
                if rem <= 0:
                    break
                out_frames = min(chunk_frames, rem)
                mix = np.zeros((out_frames, 2), dtype=np.float32)
                _render_clap_events_into_chunk(mix, written_frames, events, gain=cg)
                wf.writeframes(_limit_and_convert_chunk_int16(mix).tobytes())
                written_frames += out_frames
    finally:
        if dec_proc is not None:
            try:
                if dec_proc.stdout is not None:
                    dec_proc.stdout.close()
                if dec_proc.stderr is not None:
                    dec_proc.stderr.close()
                if dec_proc.poll() is None:
                    dec_proc.terminate()
                    dec_proc.wait(timeout=3)
            except Exception:
                try:
                    dec_proc.kill()
                except Exception:
                    pass

    return float(written_frames) / float(sr)


def write_mixed_wav(
    out_wav: Path,
    base_audio: Optional[np.ndarray],
    clap_audio: np.ndarray,
    music_gain: float = 0.85,
    clap_gain: float = 1.10,
    sr: int = SAMPLE_RATE,
) -> Path:
    """Mix original song audio + clap track in 4s chunks with soft ceiling limiter and save 16-bit PCM WAV."""
    n_base = len(base_audio) if (base_audio is not None and len(base_audio) > 0) else 0
    n_clap = len(clap_audio)
    n_total = max(n_base, n_clap)
    mg = float(music_gain)
    cg = float(clap_gain)
    chunk_frames = sr * 4  # ~1.5 MB per chunk

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for pos in range(0, n_total, chunk_frames):
            end = min(n_total, pos + chunk_frames)
            c_len = end - pos
            mix = np.zeros((c_len, 2), dtype=np.float32)
            if base_audio is not None and pos < n_base and mg != 0.0:
                b_len = min(c_len, n_base - pos)
                mix[:b_len] += base_audio[pos:pos + b_len] * mg
            if pos < n_clap and cg != 0.0:
                cl_len = min(c_len, n_clap - pos)
                mix[:cl_len] += clap_audio[pos:pos + cl_len] * cg
            wf.writeframes(_limit_and_convert_chunk_int16(mix).tobytes())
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
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """
    Mode 1: Overlay sample-accurate clap sounds onto an existing gameplay video
    using `-c:v copy` (lossless original video stream, completes in seconds).
    """
    info = _probe_media_info(source_video)
    if not info.get("has_video", False):
        raise ValueError("영상 트랙이 없는 파일입니다. '채보 MP4' 또는 'WAV' 출력을 이용해 주세요.")
    video_dur = _probe_video_duration_sec(source_video, container_dur=info["container_dur"])
    tmp_wav = out_mp4.with_suffix(f".{uuid.uuid4().hex[:6]}.mix_tmp.wav")
    try:
        _stream_mix_media_to_wav(
            out_wav=tmp_wav,
            source_media=source_video,
            notes=notes,
            min_dur_sec=video_dur,
            preset=preset,
            distinct_side_trigger=distinct_side_trigger,
            metronome_guide=metronome_guide,
            base_bpm=base_bpm,
            offset_ms=offset_ms,
            music_gain=music_gain,
            clap_gain=clap_gain,
            custom_sample=custom_sample,
            clap_offset_ms=clap_offset_ms,
            media_info=info,
            bpm_changes=bpm_changes,
        )
        ffmpeg = get_ffmpeg()
        # Pad audio infinitely with silence (-af apad) so -shortest always terminates on the exact
        # end of the video stream (never truncating the video tail when source audio is shorter).
        cmd = [
            ffmpeg, "-y", "-nostdin", "-v", "error",
            "-i", str(source_video),
            "-i", str(tmp_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-af", "apad",
            "-c:a", "aac", "-b:a", "256k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            # Fallback to fast H.264 re-encode when source video codec (e.g. VP8/XVID/FLV) cannot mux into MP4 via copy
            # Pad odd dimensions to even so yuv420p/libx264 never fails on cropped screen recordings!
            cmd_enc = [
                ffmpeg, "-y", "-nostdin", "-v", "error",
                "-i", str(source_video),
                "-i", str(tmp_wav),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=black",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-af", "apad",
                "-c:a", "aac", "-b:a", "256k",
                "-shortest",
                str(out_mp4),
            ]
            proc2 = subprocess.run(cmd_enc, capture_output=True, text=True, timeout=600)
            if proc2.returncode != 0:
                raise RuntimeError(f"FFmpeg mux failed: {proc.stderr or proc2.stderr}")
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
    try:
        idx = int(lane)
    except (ValueError, TypeError):
        return (236, 238, 244)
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
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build timing segments with bridge-safe display BPM and bounce-free Schumaker ramp interpolation."""
    base = max(1.0, float(base_bpm))
    segs: List[Dict[str, Any]] = [{
        "measure": 0.0,
        "start_ms": float(offset_ms),
        "bpm": base,
        "display_bpm": base,
        "is_bridge": False,
        "is_ramp_step": False,
        "ramp_id": None,
        "ramp_start_measure": None,
        "ramp_from_bpm": None,
        "sch": None,
        "pchip": None,
        "disp_glide": None,
    }]
    if bpm_changes:
        clean_bcs: List[Tuple[float, float, Dict[str, Any]]] = []
        for ch in bpm_changes:
            if not isinstance(ch, dict):
                continue
            try:
                mv = float(ch.get("measure"))
                bv = float(ch.get("bpm"))
            except (ValueError, TypeError):
                continue
            if not (math.isfinite(mv) and math.isfinite(bv)):
                continue
            clean_bcs.append((max(0.0, mv), max(1.0, min(1200.0, bv)), ch))
        clean_bcs.sort(key=lambda t: t[0])
        for m, nb, ch in clean_bcs:
            is_br = bool(ch.get("is_bridge"))
            is_rs = bool(ch.get("is_ramp_step"))
            rid = ch.get("ramp_id")
            r_sm = ch.get("ramp_start_measure")
            r_fb = ch.get("ramp_from_bpm")
            prev = segs[-1]
            disp_b = prev["display_bpm"] if is_br else nb
            if m <= prev["measure"] + 1e-9:
                segs[-1] = {
                    **prev,
                    "bpm": nb,
                    "display_bpm": disp_b,
                    "is_bridge": is_br,
                    "is_ramp_step": is_rs,
                    "ramp_id": rid,
                    "ramp_start_measure": r_sm,
                    "ramp_from_bpm": r_fb,
                }
            else:
                cur_ms = prev["start_ms"] + (m - prev["measure"]) * (60000.0 / prev["bpm"]) * 4.0
                segs.append({
                    "measure": m,
                    "start_ms": cur_ms,
                    "bpm": nb,
                    "display_bpm": disp_b,
                    "is_bridge": is_br,
                    "is_ramp_step": is_rs,
                    "ramp_id": rid,
                    "ramp_start_measure": r_sm,
                    "ramp_from_bpm": r_fb,
                    "sch": None,
                    "pchip": None,
                    "disp_glide": None,
                })

    # Attach strictly monotonic Schumaker 2-piece linear slowness (`s = 240000 / BPM`) splines
    # across each gradual ramp group: guarantees ZERO mid-ramp BPM reversal/bounce AND O(1)
    # exact closed-form quadratic/sqrt inverse (< 1e-11 ms) while preserving exact knot times!
    # Falls back to monotone PCHIP only on non-monotonic sub-intervals where s_avg isn't bracketed.
    n = len(segs)
    i = 0
    while i < n:
        rid = segs[i]["ramp_id"]
        if rid is not None and segs[i]["is_ramp_step"]:
            j = i
            while j + 1 < n and segs[j + 1]["ramp_id"] == rid:
                j += 1
            # Stop ramp spline span right before any trailing internal `is_bridge` inside the ramp
            j_pc = i
            while j_pc < j and segs[j_pc]["is_ramp_step"] and not segs[j_pc]["is_bridge"]:
                j_pc += 1
            if j_pc - i >= 1 and segs[j]["ramp_start_measure"] is not None:
                from_b = float(segs[j]["ramp_from_bpm"] if segs[j]["ramp_from_bpm"] is not None else segs[max(0, i - 1)]["display_bpm"])
                to_b = float(segs[j]["bpm"])
                is_accel = to_b >= from_b
                # Build initial spans (merging tied contiguous steps within 0.15 BPM), then apply
                # exact duration-conserving PAVA pooling in slowness space so any jittery/non-monotonic
                # ramp steps (including legacy saved charts) merge into strictly monotonic spans with
                # 0.00ms total duration error and ZERO PCHIP needle spikes!
                spans: List[List[Any]] = []
                k = i
                while k < j_pc:
                    k_end = k + 1
                    while k_end < j_pc and abs(segs[k_end]["bpm"] - segs[k]["bpm"]) <= 0.15:
                        k_end += 1
                    m0 = segs[k]["measure"]
                    m1 = segs[k_end]["measure"]
                    t0 = segs[k]["start_ms"]
                    t1 = segs[k_end]["start_ms"]
                    dm = m1 - m0
                    h = t1 - t0
                    if dm > 1e-9 and h > 1e-3:
                        spans.append([k, k_end, m0, m1, t0, t1, dm, h, h / dm])
                        # Enforce monotonic slowness (`s` decreasing on accel, increasing on decel)
                        while len(spans) >= 2:
                            sa_prev = spans[-2][8]
                            sa_cur = spans[-1][8]
                            viol = (sa_prev <= sa_cur + 1e-4) if is_accel else (sa_prev >= sa_cur - 1e-4)
                            if not viol:
                                break
                            sp2 = spans.pop()
                            sp1 = spans[-1]
                            sp1[1] = sp2[1]
                            sp1[3] = sp2[3]
                            sp1[5] = sp2[5]
                            sp1[6] = sp1[3] - sp1[2]
                            sp1[7] = sp1[5] - sp1[4]
                            sp1[8] = sp1[7] / sp1[6]
                    k = k_end
                s_from = 240000.0 / max(1.0, from_b)
                s_to = 240000.0 / max(1.0, to_b)
                # Merge any boundary span that overshoots s_to / s_from back into its neighbor
                # so the ramp curve NEVER exceeds [from_b, to_b] (0.00 BPM overshoot)!
                while len(spans) >= 2 and ((is_accel and spans[-1][8] <= s_to + 1e-4) or ((not is_accel) and spans[-1][8] >= s_to - 1e-4)):
                    sp2 = spans.pop()
                    sp1 = spans[-1]
                    sp1[1] = sp2[1]; sp1[3] = sp2[3]; sp1[5] = sp2[5]
                    sp1[6] = sp1[3] - sp1[2]; sp1[7] = sp1[5] - sp1[4]; sp1[8] = sp1[7] / sp1[6]
                while len(spans) >= 2 and ((is_accel and spans[0][8] >= s_from - 1e-4) or ((not is_accel) and spans[0][8] <= s_from + 1e-4)):
                    sp1 = spans.pop(0)
                    sp2 = spans[0]
                    sp2[0] = sp1[0]; sp2[2] = sp1[2]; sp2[4] = sp1[4]
                    sp2[6] = sp2[3] - sp2[2]; sp2[7] = sp2[5] - sp2[4]; sp2[8] = sp2[7] / sp2[6]
                m_cnt = len(spans)
                if m_cnt >= 1:
                    s_avg = [sp[8] for sp in spans]
                    s_knot = [0.0] * (m_cnt + 1)
                    s_knot[0] = max(s_from, s_avg[0]) if is_accel else min(s_from, s_avg[0])
                    s_knot[m_cnt] = min(s_to, s_avg[-1]) if is_accel else max(s_to, s_avg[-1])
                    for idx in range(1, m_cnt):
                        dm_l = spans[idx - 1][6]
                        dm_r = spans[idx][6]
                        s_knot[idx] = (dm_r * s_avg[idx - 1] + dm_l * s_avg[idx]) / max(1e-9, dm_l + dm_r)
                    # Cap extreme endpoint asymmetry (`xiEdge < 0.22`) so a trailing bridge or steep end
                    # never creates a 17 BPM/frame vertical cliff in the last 9% of a beat!
                    if m_cnt >= 2:
                        d_in_l = abs(s_knot[1] - s_avg[0])
                        if d_in_l > 1e-6 and abs(s_knot[0] - s_avg[0]) > 3.5 * d_in_l:
                            s_knot[0] = s_avg[0] + (3.5 * d_in_l if is_accel else -3.5 * d_in_l)
                        d_in_r = abs(s_avg[-1] - s_knot[m_cnt - 1])
                        if d_in_r > 1e-6 and abs(s_knot[m_cnt] - s_avg[-1]) > 3.5 * d_in_r:
                            s_knot[m_cnt] = s_avg[-1] + (-3.5 * d_in_r if is_accel else 3.5 * d_in_r)
                    for idx, (k0, k1, m0, m1, t0, t1, dm, h, sa) in enumerate(spans):
                        s0 = s_knot[idx]
                        s1 = s_knot[idx + 1]
                        lo_s, hi_s = (s0, s1) if s0 <= s1 else (s1, s0)
                        if hi_s - lo_s > 1e-6 and (lo_s + 1e-4 * (hi_s - lo_s) < sa < hi_s - 1e-4 * (hi_s - lo_s)):
                            xi = (s1 - sa) / (s1 - s0)
                            h1 = dm * xi * 0.5 * (s0 + sa)
                            sch = (t0, h, m0, dm, s0, sa, s1, xi, h1)
                            for kk in range(k0, k1):
                                segs[kk]["sch"] = sch
                                if kk > k0:
                                    u = max(0.0, min(1.0, (segs[kk]["measure"] - m0) / dm))
                                    if u <= xi:
                                        dt = dm * u * (s0 + 0.5 * (sa - s0) * (u / xi))
                                    else:
                                        v = u - xi
                                        dt = h1 + dm * v * (sa + 0.5 * (s1 - sa) * (v / (1.0 - xi)))
                                    segs[kk]["start_ms"] = t0 + dt
                        else:
                            # Constant average slowness across this merged span (never shoots PCHIP needles!)
                            b_span = max(1.0, 240000.0 / sa)
                            for kk in range(k0, k1):
                                segs[kk]["bpm"] = b_span
                                segs[kk]["display_bpm"] = b_span
                                if kk > k0:
                                    segs[kk]["start_ms"] = t0 + (segs[kk]["measure"] - m0) * sa
                    # Keep trailing internal ramp bridge display BPM smoothly gliding into ramp arrival BPM
                    if j_pc < j and segs[j_pc]["is_bridge"]:
                        b_end_sch = max(1.0, 240000.0 / max(1e-6, s_knot[m_cnt]))
                        t_br0 = segs[j_pc]["start_ms"]
                        t_br1 = segs[j]["start_ms"]
                        if t_br1 > t_br0 + 1.0:
                            segs[j_pc]["disp_glide"] = (t_br0, t_br1 - t_br0, b_end_sch, to_b)
                        segs[j_pc]["display_bpm"] = to_b
            i = j + 1
        else:
            i += 1
    return segs


def _measure_pos_to_ms(m_float: float, segs: List[Dict[str, Any]]) -> float:
    chosen = segs[0]
    for seg in segs:
        if m_float >= seg["measure"] - 1e-9:
            chosen = seg
        else:
            break
    sch = chosen.get("sch")
    if sch is not None:
        t0, h, m0, dm, s0, sa, s1, xi, h1 = sch
        u = max(0.0, min(1.0, (m_float - m0) / dm))
        if u <= xi:
            dt = dm * u * (s0 + 0.5 * (sa - s0) * (u / xi))
        else:
            v = u - xi
            dt = h1 + dm * v * (sa + 0.5 * (s1 - sa) * (v / (1.0 - xi)))
        return float(t0 + dt)
    pc = chosen["pchip"]
    if pc is not None:
        h, m0, m1, v0, v1 = pc
        if m_float <= m0 + 1e-12:
            return float(chosen["start_ms"])
        if m_float >= m1 - 1e-12:
            return float(chosen["start_ms"] + h)
        u = max(0.0, min(1.0, (m_float - m0) / max(1e-9, m1 - m0)))
        lo, hi = 0.0, 1.0
        for _ in range(8):
            u2 = u * u
            u3 = u2 * u
            val = (2.0 * u3 - 3.0 * u2 + 1.0) * m0 + (u3 - 2.0 * u2 + u) * h * v0 + (-2.0 * u3 + 3.0 * u2) * m1 + (u3 - u2) * h * v1
            err = val - m_float
            if abs(err) < 1e-9:
                break
            if err < 0.0:
                lo = u
            else:
                hi = u
            deriv = (6.0 * u2 - 6.0 * u) * m0 + (3.0 * u2 - 4.0 * u + 1.0) * h * v0 + (-6.0 * u2 + 6.0 * u) * m1 + (3.0 * u2 - 2.0 * u) * h * v1
            if deriv > 1e-9:
                u_n = u - err / deriv
                u = u_n if (lo < u_n < hi) else 0.5 * (lo + hi)
            else:
                u = 0.5 * (lo + hi)
        return float(chosen["start_ms"] + u * h)
    return float(chosen["start_ms"] + (m_float - chosen["measure"]) * (60000.0 / chosen["bpm"]) * 4.0)


def _ms_to_measure_pos(t_ms: float, segs: List[Dict[str, Any]]) -> Tuple[float, float]:
    chosen = segs[0]
    for seg in segs:
        if t_ms >= seg["start_ms"] - 1e-6:
            chosen = seg
        else:
            break
    sch = chosen.get("sch")
    if sch is not None:
        t0, h, m0, dm, s0, sa, s1, xi, h1 = sch
        dt = max(0.0, min(h, t_ms - t0))
        if dt <= h1:
            c = dt / dm
            a = (sa - s0) / xi
            disc = max(1e-12, s0 * s0 + 2.0 * a * c)
            s_cur = math.sqrt(disc)
            u = (2.0 * c) / (s0 + s_cur)
        else:
            c = (dt - h1) / dm
            a = (s1 - sa) / (1.0 - xi)
            disc = max(1e-12, sa * sa + 2.0 * a * c)
            s_cur = math.sqrt(disc)
            u = xi + (2.0 * c) / (sa + s_cur)
        return float(m0 + u * dm), float(max(1.0, 240000.0 / s_cur))
    pc = chosen["pchip"]
    if pc is not None:
        h, m0, m1, v0, v1 = pc
        u = max(0.0, min(1.0, (t_ms - chosen["start_ms"]) / h))
        u2 = u * u
        u3 = u2 * u
        m_float = (2.0 * u3 - 3.0 * u2 + 1.0) * m0 + (u3 - 2.0 * u2 + u) * h * v0 + (-2.0 * u3 + 3.0 * u2) * m1 + (u3 - u2) * h * v1
        dm_dt = ((6.0 * u2 - 6.0 * u) * m0 + (3.0 * u2 - 4.0 * u + 1.0) * h * v0 + (-6.0 * u2 + 6.0 * u) * m1 + (3.0 * u2 - 2.0 * u) * h * v1) / h
        return float(m_float), float(max(1.0, dm_dt * 240000.0))
    m_float = chosen["measure"] + (t_ms - chosen["start_ms"]) / ((60000.0 / chosen["bpm"]) * 4.0)
    dg = chosen.get("disp_glide")
    if dg is not None:
        t0_g, h_g, b0_g, b1_g = dg
        ug = max(0.0, min(1.0, (t_ms - t0_g) / max(1e-6, h_g)))
        return float(m_float), float(b0_g + (b1_g - b0_g) * ug)
    return float(m_float), float(chosen["display_bpm"])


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
    timing_segs: Optional[List[Dict[str, Any]]] = None,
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

    # Pixels per millisecond based on scroll_speed (clamped so <=0 or NaN never divides by zero)
    raw_spd = float(scroll_speed)
    safe_spd = max(0.25, min(12.0, raw_spd if math.isfinite(raw_spd) else 2.4))
    px_per_ms = 0.32 * safe_spd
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

    # Optional green SOFLAN (BPM change) horizontal lines, gradual ramp bands & badges
    if show_soflan and bpm_changes:
        has_right_hud = (gx1 + 18 + 108) <= width
        hud_clear_y = (
            336 if color_mode == "subdivision" else (262 if color_mode == "subdivision_simple" else 124)
        ) if has_right_hud else 0

        def _fmt_bpm_lbl(v: float) -> str:
            return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"

        for ch in bpm_changes:
            if ch.get("is_bridge") or ch.get("is_ramp_step"):
                continue
            bm = float(ch.get("measure", 0.0))
            bbpm = float(ch.get("bpm", base_bpm))
            bt = 0.0 if is_xmod else _measure_pos_to_ms(bm, segs)
            by = _pos_to_y(bm, bt)
            r_start = ch.get("ramp_start_measure")
            if r_start is not None and float(r_start) < bm - 1e-4:
                rs = float(r_start)
                from_b = float(ch.get("ramp_from_bpm", base_bpm))
                rt = 0.0 if is_xmod else _measure_pos_to_ms(rs, segs)
                ry_s = _pos_to_y(rs, rt)
                top_y = min(by, ry_s)
                bot_y = max(by, ry_s)
                if bot_y < -12 or top_y > judge_y + 10:
                    continue
                is_accel = bbpm >= from_b
                band_bgr = np.array([150, 205, 40] if is_accel else [245, 165, 65], dtype=np.float32)
                line_bgr = (155, 215, 45) if is_accel else (245, 175, 75)
                bg_badge = (24, 30, 14) if is_accel else (34, 24, 14)
                txt_bgr = (180, 240, 110) if is_accel else (255, 205, 130)
                ct = max(0, top_y)
                cb = min(judge_y, bot_y)
                if cb > ct:
                    roi_b = panel[ct:cb, gx0:gx1].astype(np.float32)
                    panel[ct:cb, gx0:gx1] = np.clip(roi_b * 0.86 + band_bgr * 0.14, 0, 255).astype(np.uint8)
                    cv2.rectangle(panel, (gx0, ct), (gx0 + 3, cb), line_bgr, -1)
                if -10 <= ry_s <= judge_y + 8:
                    for dx in range(gx0 - 3, gx1 + 3, 8):
                        cv2.line(panel, (dx, ry_s), (min(gx1 + 3, dx + 4), ry_s), line_bgr, 1)
                if -10 <= by <= judge_y + 8:
                    cv2.line(panel, (gx0 - 4, by), (gx1 + 4, by), line_bgr, 2)
                arrow = "+" if is_accel else "-"
                bpm_lbl = f"{_fmt_bpm_lbl(from_b)}->{_fmt_bpm_lbl(bbpm)} ({arrow})"
                badge_y = by if (12 <= by <= judge_y - 10) else max(14, min(judge_y - 12, ct + 12))
                (tw, _th), _ = cv2.getTextSize(bpm_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                badge_w = tw + 8
                if (gx1 + 8 + badge_w <= width - 4) and not (has_right_hud and badge_y <= hud_clear_y):
                    bx = gx1 + 6
                else:
                    bx = max(gx0 + 6, gx1 - badge_w - 4)
                cv2.rectangle(panel, (bx, badge_y - 9), (bx + badge_w, badge_y + 7), bg_badge, -1)
                cv2.rectangle(panel, (bx, badge_y - 9), (bx + badge_w, badge_y + 7), line_bgr, 1)
                cv2.putText(panel, bpm_lbl, (bx + 4, badge_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, txt_bgr, 1, cv2.LINE_AA)
                continue

            if by < -12 or by > judge_y + 10:
                continue
            cv2.line(panel, (gx0 - 4, by), (gx1 + 4, by), (107, 194, 46), 2)
            bpm_lbl = f"BPM {_fmt_bpm_lbl(bbpm)}"
            (tw, _th), _ = cv2.getTextSize(bpm_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            badge_w = tw + 8
            if (gx1 + 8 + badge_w <= width - 4) and not (has_right_hud and by <= hud_clear_y):
                bx = gx1 + 6
            else:
                bx = max(gx0 + 4, gx1 - badge_w - 4)
            cv2.rectangle(panel, (bx, by - 9), (bx + badge_w, by + 7), (18, 23, 14), -1)
            cv2.rectangle(panel, (bx, by - 9), (bx + badge_w, by + 7), (107, 194, 46), 1)
            cv2.putText(panel, bpm_lbl, (bx + 4, by + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 230, 94), 1, cv2.LINE_AA)

    # Judgment line
    cv2.line(panel, (gx0 - 4, judge_y), (gx1 + 4, judge_y), (42, 162, 224), 2)

    # Draw visible notes
    note_h = 8
    active_subdivs: List[int] = []
    for n in notes:
        if not isinstance(n, dict):
            continue
        try:
            nt = float(n.get("time_ms") if n.get("time_ms") is not None else 0.0)
            raw_et = n.get("end_time_ms")
            et = float(raw_et) if raw_et is not None else nt
            nm_start = float(n.get("measure") or 0) + float(n.get("pos") or 0.0)
            nm_end = nm_start + max(0.0, float(n.get("duration") or 0.0))
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(nt) and math.isfinite(et)):
            continue
        if is_xmod:
            if nm_end < first_m - 0.5 or nm_start > last_m + 0.5:
                continue
        else:
            if et < t_ms - 80.0 or nt > t_ms + visible_ahead_ms + 40.0:
                continue
        lid = str(n.get("lane", ""))
        if lid not in lane_x:
            continue
        lx0, lx1, _ = lane_x[lid]
        y_head = _pos_to_y(nm_start, nt)

        try:
            sub_i = int(n.get("subdivision") or 16)
        except (ValueError, TypeError):
            sub_i = 16
        if color_mode == "subdivision":
            col = SUBDIV_COLORS_BGR.get(sub_i, (176, 162, 154))
        elif color_mode == "subdivision_simple":
            col = SUBDIV_SIMPLE_COLORS_BGR.get(sub_i, (176, 162, 154))
        else:
            col = _djmax_key_color_bgr(mode, lid)

        if n.get("kind") == "long" and et > nt + 1.0:
            y_tail = _pos_to_y(nm_end, et)
            y_draw_head = min(judge_y, y_head)
            if y_draw_head > y_tail:
                body_c = tuple(int(c * 0.48) for c in col)
                cv2.rectangle(panel, (lx0 + 3, max(0, y_tail)), (lx1 - 3, y_draw_head), body_c, -1)
                if y_tail >= 0:
                    cv2.rectangle(panel, (lx0 + 3, y_tail), (lx1 - 3, min(y_draw_head, y_tail + 4)), col, -1)

        if nt >= t_ms - 28.0:
            cv2.rectangle(panel, (lx0 + 2, y_head - note_h), (lx1 - 2, y_head), col, -1)

        # Crisp rectangular hit indicator right on judgment line when struck
        if -8.0 <= (t_ms - nt) <= 55.0:
            active_subdivs.append(sub_i)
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
            pal = SUBDIV_SIMPLE_COLORS_BGR if color_mode == "subdivision_simple" else SUBDIV_COLORS_BGR
            c_sub = pal.get(finest, (176, 162, 154))
            cv2.rectangle(panel, (hud_x, 88), (hud_x + 88, 112), (28, 30, 35), -1)
            cv2.rectangle(panel, (hud_x, 88), (hud_x + 4, 112), c_sub, -1)
            sub_txt = "OTHER BEAT" if finest >= 192 else f"1/{finest} BEAT"
            cv2.putText(panel, sub_txt, (hud_x + 11, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.40, c_sub, 1, cv2.LINE_AA)

        if color_mode in ("subdivision", "subdivision_simple"):
            ly = 144
            cv2.putText(panel, "BEAT GRID", (hud_x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (118, 124, 135), 1, cv2.LINE_AA)
            legend_items = (
                [(4, "1/4"), (8, "1/8"), (16, "1/16"), (12, "3T (12/24/48)"), (192, "32+ / Other")]
                if color_mode == "subdivision_simple"
                else [(d, "Other" if d >= 192 else (f"1/{d}" + (" (3T)" if d in (12, 24, 48) else ""))) for d in (4, 8, 12, 16, 24, 32, 48, 64, 192)]
            )
            pal = SUBDIV_SIMPLE_COLORS_BGR if color_mode == "subdivision_simple" else SUBDIV_COLORS_BGR
            for idx_s, (d, lbl) in enumerate(legend_items):
                ry = ly + 18 + idx_s * 19
                sc = pal[d]
                cv2.rectangle(panel, (hud_x, ry - 8), (hud_x + 12, ry), sc, -1)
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
    dec_proc: Optional[subprocess.Popen] = None

    note_end_vals = []
    for n in notes:
        if not isinstance(n, dict):
            continue
        try:
            v_e = float(n.get("end_time_ms") if n.get("end_time_ms") is not None else (n.get("time_ms") or 0.0))
            if math.isfinite(v_e) and v_e >= 0.0:
                note_end_vals.append(v_e)
        except (ValueError, TypeError):
            continue
    max_note_sec = min(1800.0, (max(note_end_vals, default=4000.0) / 1000.0) + 1.8)
    out_fps = float(max(15.0, min(120.0, float(fps) if math.isfinite(fps) else 60.0)))

    tmp_wav = out_mp4.with_suffix(f".{uuid.uuid4().hex[:6]}.render_tmp.wav")
    if source_media is not None and source_media.exists():
        info = _probe_media_info(source_media)
        video_dur = _probe_video_duration_sec(source_media, container_dur=info["container_dur"]) if info["has_video"] else 0.0
        est_media_dur = max(video_dur, float(info["container_dur"] or 0.0))
        min_dur = max(est_media_dur, min(max_note_sec, est_media_dur + 0.5)) if est_media_dur > 0.0 else max(2.5, max_note_sec)
        audio_dur = _stream_mix_media_to_wav(
            out_wav=tmp_wav,
            source_media=source_media,
            notes=notes,
            min_dur_sec=min_dur,
            preset=preset,
            distinct_side_trigger=distinct_side_trigger,
            metronome_guide=metronome_guide,
            base_bpm=base_bpm,
            offset_ms=offset_ms,
            music_gain=music_gain,
            clap_gain=clap_gain,
            custom_sample=custom_sample,
            clap_offset_ms=clap_offset_ms,
            media_info=info,
            bpm_changes=bpm_changes,
        )
        media_dur = max(audio_dur, video_dur)
        dur_sec = max(media_dur, min(max_note_sec, media_dur + 0.5))
        if side_by_side and not info["has_video"]:
            side_by_side = False
    else:
        dur_sec = max(2.5, max_note_sec)
        side_by_side = False
        _stream_mix_media_to_wav(
            out_wav=tmp_wav,
            source_media=None,
            notes=notes,
            min_dur_sec=dur_sec,
            preset=preset,
            distinct_side_trigger=distinct_side_trigger,
            metronome_guide=metronome_guide,
            base_bpm=base_bpm,
            offset_ms=offset_ms,
            music_gain=0.0,
            clap_gain=clap_gain,
            custom_sample=custom_sample,
            clap_offset_ms=clap_offset_ms,
            bpm_changes=bpm_changes,
        )

    out_h = 720
    chart_w = 560 if side_by_side else 960
    left_w = 720 if side_by_side else 0
    out_w = left_w + chart_w

    ffmpeg = get_ffmpeg()
    if side_by_side and source_media is not None:
        # Normalize any source framerate (>120fps, 144fps, VFR, etc.) to exact CFR at out_fps
        # and letterbox-scale in FFmpeg so the left panel stays 100% locked to chart & audio time.
        vf = (
            f"fps=fps={out_fps:.6f}:start_time=0,"
            f"scale={left_w}:{out_h}:force_original_aspect_ratio=decrease,"
            f"pad={left_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=#0d0b0a"
        )
        dec_cmd = [
            ffmpeg, "-nostdin", "-v", "error",
            "-i", str(source_media),
            "-map", "0:v:0",
            "-an",
            "-vf", vf,
            "-pix_fmt", "bgr24",
            "-f", "rawvideo",
            "pipe:1",
        ]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    cmd = [
        ffmpeg, "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{out_fps:.4f}",
        "-i", "pipe:0",
        "-i", str(tmp_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-af", "apad",
        "-c:a", "aac", "-b:a", "256k",
        "-shortest",
        str(out_mp4),
    ]

    timing_segs = _build_timing_segments(base_bpm, offset_ms, bpm_changes)
    total_frames = max(1, int(round(dur_sec * out_fps)))
    frame_buf = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    if side_by_side:
        frame_buf[:, :left_w] = (10, 11, 13)
    left_frame_bytes = left_w * out_h * 3
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            t_ms = (float(f_idx) / out_fps) * 1000.0
            if side_by_side and dec_proc is not None and dec_proc.stdout is not None:
                raw_left = _read_exact(dec_proc.stdout, left_frame_bytes)
                if len(raw_left) == left_frame_bytes:
                    frame_buf[:, :left_w] = np.frombuffer(raw_left, dtype=np.uint8).reshape(out_h, left_w, 3)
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
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        if dec_proc is not None:
            try:
                if dec_proc.stdout is not None:
                    dec_proc.stdout.close()
                if dec_proc.stderr is not None:
                    dec_proc.stderr.close()
                if dec_proc.poll() is None:
                    dec_proc.terminate()
                    dec_proc.wait(timeout=3)
            except Exception:
                try:
                    dec_proc.kill()
                except Exception:
                    pass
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
