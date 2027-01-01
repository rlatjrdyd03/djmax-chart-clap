"""
Gameplay Video -> Chart & Clap Extractor for DJMAX RESPECT V (4B / 5B / 6B / 8B).

Uses FFmpeg ROI cropping into compact Space-Time Kymographs (T x Y x 3 per lane)
with:
  - Temporal median background subtraction (eliminates static gear & stripe patterns)
  - Duplicate-frame detection (handles Windows 30fps screen recordings cleanly)
  - Consensus frame-to-frame shift tracking (no broken tracks on dropped frames)
  - Local sliding-window velocity estimation (tracks SOFLAN while eliminating
    per-frame capture jitter to sub-millisecond chord precision)
  - Inter-lane gap probing for occlusion-free Side Track (SL/SR) & 8B Trigger (TL/TR) detection
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math
import re
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.linalg import spsolve as sp_spsolve

from parser import quantize_measure_pos


def _find_runs_1d(mask: np.ndarray, min_len: int = 5) -> List[Tuple[int, int]]:
    if mask.size == 0:
        return []
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.astype(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s + 1) >= min_len]


def _fast_median_small(vals: List[float]) -> float:
    """Bit-identical median for small non-empty 1D float lists without NumPy dispatch overhead."""
    n = len(vals)
    if n == 1:
        return float(vals[0])
    s = sorted(vals)
    mid = n >> 1
    return float(s[mid]) if (n & 1) else 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _max_abs_diff_3c(arr_f32: np.ndarray, bg_f32: np.ndarray) -> np.ndarray:
    """SIMD-friendly 3-channel max(|arr - bg|) avoiding slow strided np.max(..., axis=2)."""
    c0, c1, c2 = cv2.split(arr_f32)
    d0 = c0 - bg_f32[None, :, 0]
    d1 = c1 - bg_f32[None, :, 1]
    d2 = c2 - bg_f32[None, :, 2]
    np.abs(d0, out=d0)
    np.abs(d1, out=d1)
    np.abs(d2, out=d2)
    return cv2.max(cv2.max(d0, d1), d2)


def _find_runs_1d_subpixel(
    mask: np.ndarray,
    min_len: int = 5,
    diff_1d: Optional[np.ndarray] = None,
    thresh: float = 55.0,
) -> List[Tuple[int, int, float, float]]:
    if mask.size == 0 or not mask.any():
        return []
    chg = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    Y = mask.size
    if mask[0]:
        starts = np.concatenate(([0], chg[1::2]))
        ends = np.concatenate((chg[0::2] - 1, [Y - 1])) if mask[-1] else (chg[0::2] - 1)
    else:
        starts = chg[0::2]
        ends = np.concatenate((chg[1::2] - 1, [Y - 1])) if mask[-1] else (chg[1::2] - 1)
    out: List[Tuple[int, int, float, float]] = []
    for s_raw, e_raw in zip(starts, ends):
        s, e = int(s_raw), int(e_raw)
        if (e - s + 1) < min_len:
            continue
        yt_f = float(s)
        yb_f = float(e)
        if diff_1d is not None:
            if e + 1 < Y:
                v0 = float(diff_1d[e])
                v1 = float(diff_1d[e + 1])
                if v0 > thresh >= v1 and (v0 - v1) > 1e-3:
                    yb_f = float(e) + (v0 - thresh) / (v0 - v1)
            if s - 1 >= 0:
                u0 = float(diff_1d[s])
                u1 = float(diff_1d[s - 1])
                if u0 > thresh >= u1 and (u0 - u1) > 1e-3:
                    yt_f = float(s) - (u0 - thresh) / (u0 - u1)
        out.append((s, e, yt_f, yb_f))
    return out


def _snap_nominal_fps(raw_fps: float) -> Tuple[float, str]:
    """Snap a probed frame rate to its exact nominal CFR value & FFmpeg `-r` string."""
    if not math.isfinite(raw_fps) or raw_fps <= 1.0 or raw_fps > 1000.0:
        return 60.0, "60"
    ntsc_table = (
        (24000.0 / 1001.0, "24000/1001"),
        (30000.0 / 1001.0, "30000/1001"),
        (60000.0 / 1001.0, "60000/1001"),
        (120000.0 / 1001.0, "120000/1001"),
    )
    for val, s in ntsc_table:
        if abs(raw_fps - val) <= 0.025:
            return val, s
    for std in (24, 25, 30, 48, 50, 60, 75, 90, 100, 120, 144, 165, 240):
        if abs(raw_fps - float(std)) <= 0.05:
            return float(std), str(std)
    return round(raw_fps, 4), f"{raw_fps:.4f}"


def _probe_video_ffmpeg(video_path: Path) -> Dict[str, Any]:
    """Fast header probe via bundled FFmpeg stderr (parses resolution, duration, avg fps, nominal tbr)."""
    out: Dict[str, Any] = {
        "width": 0,
        "height": 0,
        "duration_sec": 0.0,
        "avg_fps": 0.0,
        "tbr_fps": 0.0,
    }
    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        p = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=15,
        )
        err = p.stderr or ""
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
        if m_dur:
            out["duration_sec"] = (
                int(m_dur.group(1)) * 3600.0
                + int(m_dur.group(2)) * 60.0
                + float(m_dur.group(3))
            )
        for line in err.splitlines():
            if "Video:" in line and "(attached pic)" not in line.lower():
                m_res = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:\s*\[|,|\s|$)", line)
                if m_res:
                    out["width"] = int(m_res.group(1))
                    out["height"] = int(m_res.group(2))
                m_fps = re.search(r",\s*([\d.]+)\s+fps\b", line)
                if m_fps:
                    out["avg_fps"] = float(m_fps.group(1))
                m_tbr = re.search(r",\s*([\d.]+)(k?)\s+tbr\b", line)
                if m_tbr:
                    tbr_val = float(m_tbr.group(1)) * (1000.0 if m_tbr.group(2) == "k" else 1.0)
                    if 5.0 <= tbr_val <= 300.0:
                        out["tbr_fps"] = tbr_val
                break
    except Exception:
        pass
    return out


def _count_frames_fast_ffmpeg(video_path: Path) -> Tuple[int, float]:
    """Stream-copy packet count via FFmpeg (no pixel decode) for duration-less MKV / crash-truncated files."""
    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        p = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "info", "-i", str(video_path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=30,
        )
        err = p.stderr or ""
        frames = 0
        dur = 0.0
        for m_f in re.finditer(r"frame=\s*(\d+)", err):
            frames = int(m_f.group(1))
        for m_t in re.finditer(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", err):
            dur = int(m_t.group(1)) * 3600.0 + int(m_t.group(2)) * 60.0 + float(m_t.group(3))
        return frames, dur
    except Exception:
        return 0, 0.0


def _sample_frames_ffmpeg(
    video_path: Path,
    sw: int,
    sh: int,
    dur_sec: float,
    target_n: int = 36,
) -> List[np.ndarray]:
    """Sequential single-pass frame sampler via FFmpeg (works even on cue-less/duration-less MKVs)."""
    samples: List[np.ndarray] = []
    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        sample_fps = (float(target_n + 8) / max(2.0, dur_sec)) if dur_sec > 2.0 else 0.8
        sample_fps = max(0.20, min(6.0, sample_fps))
        cmd = [
            ffmpeg, "-nostdin", "-v", "error", "-i", str(video_path),
            "-vf", f"fps={sample_fps:.4f},scale={sw}:{sh}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        frame_bytes = sw * sh * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 4)
        assert proc.stdout is not None
        try:
            while len(samples) < 56:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                samples.append(np.frombuffer(raw, dtype=np.uint8).reshape(sh, sw, 3).copy())
        finally:
            proc.stdout.close()
            try:
                proc.terminate()
            except Exception:
                pass
            proc.wait(timeout=5)
        if len(samples) >= 12:
            a = max(0, int(len(samples) * 0.14))
            b = min(len(samples), max(a + 12, int(len(samples) * 0.86)))
            samples = samples[a:b]
    except Exception:
        pass
    return samples


def _get_video_info(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"영상 파일을 열 수 없습니다: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cv_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()

    raw_n_ok = bool(math.isfinite(raw_n) and 0 < raw_n < 10**8)
    n_frames = int(raw_n) if raw_n_ok else 0
    if not math.isfinite(cv_fps) or cv_fps <= 1.0 or cv_fps > 1000.0:
        cv_fps = 0.0

    ff = _probe_video_ffmpeg(video_path)
    if w <= 0 and ff["width"] > 0:
        w = int(ff["width"])
    if h <= 0 and ff["height"] > 0:
        h = int(ff["height"])

    # Prefer nominal stream rate (tbr) over VFR avg_frame_rate so dropped-frame MP4s don't time-scale
    if ff["tbr_fps"] > 0.0:
        fps, _ = _snap_nominal_fps(ff["tbr_fps"])
    elif ff["avg_fps"] > 0.0:
        fps, _ = _snap_nominal_fps(ff["avg_fps"])
    elif cv_fps > 0.0:
        fps, _ = _snap_nominal_fps(cv_fps)
    else:
        fps = 60.0

    dur = (n_frames / fps) if (fps > 0 and n_frames > 0) else 0.0
    pkt_frames = 0
    pkt_dur = 0.0
    # MKV/WebM headers store only nominal DefaultDuration (hiding VFR dropped frames!), so do a
    # ~40ms zero-decode packet count when container omits frame count or is MKV/WebM.
    is_mkv_like = video_path.suffix.lower() in (".mkv", ".webm")
    if (not raw_n_ok) or is_mkv_like:
        pkt_frames, pkt_dur = _count_frames_fast_ffmpeg(video_path)
        if pkt_frames > 0:
            n_frames = pkt_frames
        if pkt_dur > 0.0:
            dur = pkt_dur
    if (n_frames <= 0 or dur <= 0.0) and ff["duration_sec"] > 0.0:
        dur = float(ff["duration_sec"])
        if n_frames <= 0:
            n_frames = int(round(dur * fps))
    if n_frames <= 0 or dur <= 0.0:
        ff_n, ff_d = _count_frames_fast_ffmpeg(video_path)
        if ff_n > 0:
            n_frames = ff_n
        if ff_d > 0.0:
            dur = ff_d
        elif n_frames > 0 and fps > 0:
            dur = n_frames / fps

    true_avg_fps = (pkt_frames / pkt_dur) if (pkt_frames > 0 and pkt_dur > 1.0) else (
        (n_frames / ff["duration_sec"]) if (raw_n_ok and n_frames > 0 and ff["duration_sec"] > 1.0) else 0.0
    )
    is_vfr = bool(
        (
            ff["avg_fps"] > 0.0
            and fps > 0.0
            and (abs(ff["avg_fps"] - fps) / fps) >= 0.0015
        )
        or (
            true_avg_fps > 0.0
            and fps > 0.0
            and (abs(true_avg_fps - fps) / fps) >= 0.0025
        )
    )

    return {
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frame_count": n_frames,
        "duration_sec": round(dur, 3),
        "seekable": raw_n_ok,
        "is_vfr": is_vfr,
    }


def auto_detect_gear_roi(video_path: Path, mode: str = "4B") -> Dict[str, Any]:
    """
    Sample ~28 frames from the middle 15%..85% of the video to locate:
      - Exact falling-note highway X bounds [x0, x1]
      - Upper clean scan boundary y0
      - Horizontal judgment line y_judge
    Returns normalized (0..1) and pixel coordinates plus video metadata.
    """
    info = _get_video_info(video_path)
    w, h, n = info["width"], info["height"], info["frame_count"]
    if w < 160 or h < 120:
        return {
            **info,
            "roi": {
                "x0": int(w * 0.35),
                "y0": int(h * 0.08),
                "x1": int(w * 0.65),
                "y_judge": int(h * 0.72),
            },
            "auto_detected": False,
        }

    # Normalize primarily by screen HEIGHT (target sh ~ 540, capped at sw <= 1920)
    # so 16:9, 16:10, 4:3, 21:9, and 32:9 super-ultrawide all preserve crisp gear geometry!
    ds = max(1.0, h / 540.0, w / 1920.0)
    sw, sh = max(160, int(round(w / ds))), max(120, int(round(h / ds)))
    samples: List[np.ndarray] = []
    # Only use cv2 random seeking when the container has a valid frame index; cue-less/duration-less MKVs
    # decode corrupted P-frames on random seek, so sample them sequentially via FFmpeg instead.
    if n >= 10 and info.get("seekable", True):
        cap = cv2.VideoCapture(str(video_path))
        try:
            idxs = np.linspace(int(n * 0.10), int(n * 0.90), 40, dtype=int)
            for fi in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if ok and fr is not None:
                    samples.append(cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA))
        finally:
            cap.release()

    # Fallback to sequential FFmpeg sampling if seeking failed or returned identical frames (cue-less/duration-less MKV)
    seek_stuck = False
    if len(samples) >= 5:
        diffs_chk = [float(np.mean(np.abs(samples[i].astype(np.int16) - samples[0].astype(np.int16)))) for i in range(1, min(len(samples), 8))]
        if max(diffs_chk) < 0.5:
            seek_stuck = True
    if len(samples) < 8 or seek_stuck:
        ff_samps = _sample_frames_ffmpeg(video_path, sw, sh, float(info.get("duration_sec") or 0.0), target_n=36)
        if len(ff_samps) >= 5:
            samples = ff_samps

    if len(samples) < 5:
        return {
            **info,
            "roi": {
                "x0": int(w * 0.35),
                "y0": int(h * 0.08),
                "x1": int(w * 0.65),
                "y_judge": int(h * 0.72),
            },
            "auto_detected": False,
        }

    stack = np.stack(samples, axis=0).astype(np.int16)
    n_samps = len(samples)
    y_scan_a, y_scan_b = int(sh * 0.06), int(sh * 0.56)
    max_hw = int(min(sw * (0.96 if sw < sh else 0.72), sh * 0.74))
    min_hw = max(36, int(sh * 0.18))
    gap_tol = max(6, int(sh * 0.06))
    edge_step = max(2, int(round(sh * 4.0 / 540.0)))

    def _eval_frame_subset(idxs_sub: List[int]):
        sub_st = stack[idxs_sub]
        bg_s = np.rint(np.median(sub_st, axis=0)).astype(np.int16)
        del_s = sub_st - bg_s[None, :, :, :]
        df_s = np.max(np.abs(del_s), axis=3)
        vp_s = np.maximum(0, np.max(del_s, axis=3))
        vn_s = np.maximum(0, np.max(-del_s, axis=3))
        n_s = len(idxs_sub)
        hp100 = (vp_s > 100).sum(axis=0)
        hp45 = (vp_s > 45).sum(axis=0)
        hn45 = (vn_s > 45).sum(axis=0)
        cf100 = ((vp_s[:, y_scan_a:y_scan_b, :] > 100).sum(axis=1) >= 4).sum(axis=0)
        mcf = min(3, max(2, n_s // 6))
        ve_s = (np.abs(vp_s[:, edge_step:, :].astype(np.int16) - vp_s[:, :-edge_step, :].astype(np.int16)) > 70).sum(axis=0)
        mnh = max(4, int(n_s * 0.72))
        bm_s = (hp100 >= 1) & (hp100 <= mnh) & (cf100[None, :] >= mcf) & (hn45 <= np.maximum(2, (hp45 * 0.55).astype(np.int32)))
        nm_s = (hp45 >= 2) & (hp45 <= mnh) & (hn45 <= np.maximum(2, (hp45 * 0.55).astype(np.int32)))
        sm_s = (df_s > 55).sum(axis=0) >= 2
        return bg_s, df_s, vp_s, vn_s, hp100, hp45, hn45, ve_s, bm_s, nm_s, sm_s

    def _find_best_highway(active_2d: np.ndarray, ve_2d: np.ndarray, use_edge_score: bool = True) -> Tuple[Optional[Tuple[int, int]], float, bool]:
        col_hits = active_2d[y_scan_a:y_scan_b, :].sum(axis=0)
        col_mask = col_hits > max(10, int((y_scan_b - y_scan_a) * 0.12))
        x_runs = _find_runs_1d(col_mask, min_len=max(8, int(sh * 0.05)))
        merged_x: List[Tuple[int, int]] = []
        for s, e in x_runs:
            if merged_x and s - merged_x[-1][1] <= gap_tol:
                merged_x[-1] = (merged_x[-1][0], e)
            else:
                merged_x.append((s, e))

        ey_b = min(ve_2d.shape[0], y_scan_b)
        moat_min = max(5, int(round(sh * 0.012)))
        gear_wide_thr = int(sh * 0.44)
        best_cand: Optional[Tuple[int, int]] = None
        best_sc = -1.0
        best_clipped = False
        for s, e in merged_x:
            rw = e - s + 1
            if rw < min_hw:
                continue
            if rw <= max_hw:
                w_a, w_b = s, e
                if use_edge_score and ey_b > y_scan_a and rw > gear_wide_thr:
                    sub_cw = ve_2d[y_scan_a:ey_b, s : e + 1].sum(axis=0).astype(np.float64)
                    zero_runs = _find_runs_1d(sub_cw <= 0.0, min_len=moat_min)
                    if zero_runs:
                        parts: List[Tuple[int, int]] = []
                        p_cur = 0
                        for zs, ze in zero_runs:
                            if zs > p_cur:
                                parts.append((p_cur, zs - 1))
                            p_cur = ze + 1
                        if p_cur < rw:
                            parts.append((p_cur, rw - 1))
                        valid_parts = [(pa, pb) for pa, pb in parts if (pb - pa + 1) >= min_hw]
                        if valid_parts:
                            pa_best, pb_best = max(valid_parts, key=lambda pr: float(sub_cw[pr[0] : pr[1] + 1].sum()))
                            if float(sub_cw[pa_best : pb_best + 1].sum()) >= 0.70 * max(1.0, float(sub_cw.sum())):
                                w_a, w_b = s + pa_best, s + pb_best
                if use_edge_score and ey_b > y_scan_a:
                    sc = float(ve_2d[y_scan_a:ey_b, w_a : w_b + 1].sum()) + 0.25 * float(col_hits[w_a : w_b + 1].sum())
                else:
                    sc = float(col_hits[w_a : w_b + 1].sum())
                if sc > best_sc:
                    best_sc = sc
                    best_cand = (w_a, w_b)
                    best_clipped = False
            else:
                # If BGA noise bridged onto the gear, pick the densest gear-sized sub-window
                win = min(rw, int(sh * 0.48))
                col_w = (ve_2d[y_scan_a:ey_b, s : e + 1].sum(axis=0) if (use_edge_score and ey_b > y_scan_a) else col_hits[s : e + 1]).astype(np.float64)
                csum = np.concatenate(([0.0], np.cumsum(col_w)))
                win_sums = csum[win:] - csum[:-win]
                bi = int(np.argmax(win_sums))
                w_a, w_b = s + bi, s + bi + win - 1
                # Trim outer BGA overflow separated by the static metal gear frame (a >=5px zero-edge moat)
                sub_cw = col_w[bi : bi + win]
                zero_runs = _find_runs_1d(sub_cw <= 0.0, min_len=moat_min)
                if zero_runs:
                    parts = []
                    p_cur = 0
                    for zs, ze in zero_runs:
                        if zs > p_cur:
                            parts.append((p_cur, zs - 1))
                        p_cur = ze + 1
                    if p_cur < win:
                        parts.append((p_cur, win - 1))
                    valid_parts = [(pa, pb) for pa, pb in parts if (pb - pa + 1) >= min_hw]
                    if valid_parts:
                        pa_best, pb_best = max(valid_parts, key=lambda pr: float(sub_cw[pr[0] : pr[1] + 1].sum()))
                        w_a, w_b = s + bi + pa_best, s + bi + pb_best
                sc = float(col_w[w_a - s : w_b - s + 1].sum())
                if sc > best_sc:
                    best_sc = sc
                    best_cand = (w_a, w_b)
                    best_clipped = True
        return best_cand, best_sc, best_clipped

    # Filter out non-gameplay frames (intro/outro/loading/result).
    # First check scene clusters (handles recordings where lobby + result > 50% of total duration so the
    # global median flips to lobby/result instead of gameplay!), falling back seamlessly to the adaptive
    # global-median filter for normal & moving-BGA recordings.
    bg_init = np.rint(np.median(stack, axis=0)).astype(np.int16)
    diffs_init = np.max(np.abs(stack - bg_init[None, :, :, :]), axis=3)
    frame_diff50 = np.array([float((diffs_init[i] > 50).mean()) for i in range(n_samps)], dtype=np.float64)
    del diffs_init
    p25_f50 = float(np.percentile(frame_diff50, 25))
    f50_lim = min(0.60, max(0.22, p25_f50 * 2.5 + 0.14)) if p25_f50 < 0.20 else 0.60
    valid_frames = [i for i in range(n_samps) if frame_diff50[i] < f50_lim]
    if len(valid_frames) < max(10, n_samps // 2):
        valid_frames = [i for i in range(n_samps) if frame_diff50[i] < 0.60]
    if len(valid_frames) < max(12, n_samps // 2):
        valid_frames = list(range(n_samps))

    # Scene-cluster check: group tiny 48x27 thumbnails to separate distinct steady screens (lobby vs gameplay vs result)
    thumbs = np.stack([cv2.resize(s, (48, 27), interpolation=cv2.INTER_AREA) for s in samples], axis=0).astype(np.int16)
    clusters: List[List[int]] = []
    for idx_f in range(n_samps):
        placed = False
        for cl in clusters:
            if float(np.mean(np.abs(thumbs[idx_f] - thumbs[cl[0]]))) < 26.0:
                cl.append(idx_f)
                placed = True
                break
        if not placed:
            clusters.append([idx_f])
    big_clusters = [cl for cl in clusters if len(cl) >= 5]
    if len(big_clusters) >= 2 and max(len(cl) for cl in big_clusters) < int(n_samps * 0.72):
        # Evaluate PURE scene clusters (excluding mixed valid_frames which cross lobby+gameplay!)
        # and select the one with the cleanest, unclipped narrow falling-note highway!
        best_cl_score = -1.0
        best_cl_vf = valid_frames
        for cl_idx_set in big_clusters:
            _bg_c, _df_c, vp_c, _vn_c, _h100_c, _hp_c, _hn_c, ve_c, bm_c, nm_c, _sm_c = _eval_frame_subset(cl_idx_set)
            bx_c, bsc_c, clipped_c = _find_best_highway(bm_c, ve_c, use_edge_score=True)
            if bx_c is None:
                bx_c, bsc_c, clipped_c = _find_best_highway(nm_c, ve_c, use_edge_score=True)
            if bx_c is not None and bsc_c > 0:
                sx_a, sx_b = bx_c
                rw_c = sx_b - sx_a + 1
                ey_b = min(ve_c.shape[0], y_scan_b)
                in_edge = float(ve_c[y_scan_a:ey_b, sx_a : sx_b + 1].sum())
                tot_edge = float(ve_c[y_scan_a:ey_b, :].sum())
                contain = in_edge / max(1.0, tot_edge)
                # Real falling-note highways span the full upper band (y_scan_a..y_scan_b) with
                # discrete narrow note bars (unclipped gear width, high spatial containment),
                # unlike animated song-select lobby cards that span the screen width and get clipped!
                row_cov = float((bm_c[y_scan_a:y_scan_b, sx_a : sx_b + 1].sum(axis=1) > max(4, int(rw_c * 0.08))).mean())
                vp_in = vp_c[:, y_scan_a:y_scan_b, sx_a : sx_b + 1]
                hx_in = float((np.abs(vp_in[:, :, 2:] - vp_in[:, :, :-2]) > 65).mean())
                w_bonus = 1.0 if (int(sh * 0.28) <= rw_c <= int(sh * 0.50)) else 0.35
                clip_pen = 0.12 if clipped_c else 1.0
                cl_score = (in_edge / float(len(cl_idx_set))) * (0.15 + 0.85 * contain) * (row_cov ** 2) * (0.2 + 8.0 * hx_in) * w_bonus * clip_pen
                if cl_score > best_cl_score:
                    best_cl_score = cl_score
                    best_cl_vf = cl_idx_set
        valid_frames = best_cl_vf

    bg, vdiffs, vpos, vneg, hit_pos_100, hit_pos, hit_neg, v_edge, bright_mask, note_mask, sym_mask = _eval_frame_subset(valid_frames)
    del stack
    n_vf = len(valid_frames)

    active_mask = bright_mask
    best_x, _, _ = _find_best_highway(bright_mask, v_edge, use_edge_score=True)
    if best_x is None:
        active_mask = note_mask
        best_x, _, _ = _find_best_highway(note_mask, v_edge, use_edge_score=True)
    if best_x is None:
        active_mask = sym_mask
        best_x, _, _ = _find_best_highway(sym_mask, v_edge, use_edge_score=False)

    if best_x is None:
        return {
            **info,
            "roi": {
                "x0": int(w * 0.35),
                "y0": int(h * 0.08),
                "x1": int(w * 0.65),
                "y_judge": int(h * 0.72),
            },
            "auto_detected": False,
        }

    sx0, sx1 = best_x
    # Find vertical active span inside [sx0..sx1]:
    # Once [sx0..sx1] is locked, even a fast 228+ BPM song has bright note hits (vpos > 75) on >=1 frame
    # across the entire visible upper highway (while staying 0 above any opaque SUDDEN+ lane cover).
    if active_mask is bright_mask or active_mask is note_mask:
        row_src = ((vpos[:, :, sx0 : sx1 + 1] > 75).sum(axis=0) >= 1) | (hit_pos[:, sx0 : sx1 + 1] >= 2)
    else:
        row_src = active_mask[:, sx0 : sx1 + 1]
    row_hits = row_src.sum(axis=1)
    y_runs_raw = _find_runs_1d(row_hits > max(6, int((sx1 - sx0) * 0.12)), min_len=max(8, int(sh * 0.06)))
    y_runs: List[Tuple[int, int]] = []
    y_gap_tol = max(12, int(sh * 0.14))
    for rs, re in y_runs_raw:
        if rs > int(sh * 0.80):
            continue
        if y_runs and rs < int(sh * 0.65) and (rs - y_runs[-1][1] <= y_gap_tol):
            y_runs[-1] = (y_runs[-1][0], re)
        else:
            y_runs.append((rs, re))
    y_runs = [r for r in y_runs if (r[1] - r[0]) >= int(sh * 0.25)]
    if y_runs:
        sy0, sy_end = max(y_runs, key=lambda r: r[1] - r[0])
    else:
        sy0, sy_end = int(sh * 0.07), int(sh * 0.68)

    # Locate crisp static horizontal judgment bar in median bg across the 54%..80% vertical band.
    # Using per-pixel max RGB channel (instead of grayscale mean) ensures vivid colored judgment bars
    # (neon green, cyan, pink, red) score equally with white bars while wider 19px local contrast
    # + -0.85*row_std rejects both lower white deck borders and discrete key buttons!
    j_lo = int(sh * 0.54)
    j_hi = min(int(sh * 0.80), max(j_lo + 10, sy_end + int(sh * 0.05)))
    sy_judge = min(sy_end, int(sh * 0.78))
    if j_hi > j_lo + 4:
        strip_bg = bg[j_lo:j_hi, sx0 + 4 : max(sx0 + 6, sx1 - 4)].astype(np.float32)
        row_maxc = strip_bg.max(axis=2)
        row_val = row_maxc.mean(axis=1)
        row_std = row_maxc.std(axis=1)
        k_j = max(9, int(round(sh * 19.0 / 540.0)) | 1)
        pad_j = k_j // 2
        kern = np.ones(k_j, dtype=np.float32) / float(k_j)
        local_avg = np.convolve(np.pad(row_val, (pad_j, pad_j), mode="edge"), kern, mode="valid")
        score_j = (row_val - local_avg) + 0.35 * row_val - 0.85 * row_std
        pk_i = int(np.argmax(score_j))
        pk_v = float(score_j[pk_i])
        # Twin-border judgment-bar stabilization: DJMAX judgment bars often have bright top+bottom borders
        # (~5 rows apart at sh=540); crf34/rescaling can flip raw argmax by +10px onto the bottom border.
        # Walking to the top border of the contiguous peak ridge (score >= 0.45 * peak) locks onto the
        # exact same upper judgment edge across clean, crf34, and padded captures (<1px drift).
        if pk_v > 0.0:
            rad_j = max(6, int(round(sh * 0.015)))
            thr_j = pk_v * 0.45
            a_j = pk_i
            while a_j > max(0, pk_i - rad_j) and float(score_j[a_j - 1]) >= thr_j:
                a_j -= 1
            # If the ridge spans multiple rows (twin-border bar), lock onto its top border peak in [a_j .. a_j+2]
            top_hi = min(len(score_j), a_j + 3)
            sy_judge = float(j_lo + a_j + int(np.argmax(score_j[a_j:top_hi])))
        else:
            sy_judge = float(j_lo + pk_i)

    # Convert back to full pixel coordinates (sy0 slightly below top gear border)
    x0 = max(0, int(round(sx0 * ds)) - 2)
    x1 = min(w - 1, int(round((sx1 + 1) * ds)) + 2)
    y0 = max(int(round(h * 0.05)), int(round(sy0 * ds)))
    y_judge = min(h - 2, max(y0 + 120, int(round(sy_judge * ds))))

    # Auto-detect key mode (4B / 5B / 6B / 8B) directly from the already-sampled frames!
    # Resizes highway interior [sx0..sx1] to width 240 (= LCM of 4, 5, 6) so lane boundaries
    # align to exact integer columns (60, 48, 40), then checks wide 3-lane crimson trigger bars for 8B.
    detected_mode = str(mode or "4B").upper()
    if detected_mode not in ("4B", "5B", "6B", "8B"):
        detected_mode = "4B"
    try:
        hw_w = sx1 - sx0 + 1
        hy_a = max(0, sy0 + int((sy_judge - sy0) * 0.05))
        hy_b = max(hy_a + 12, sy0 + int((sy_judge - sy0) * 0.78))
        if hw_w >= 24 and hy_b > hy_a + 10 and len(valid_frames) >= 4:
            tw = 240
            th = max(48, hy_b - hy_a)
            crops_m = [
                cv2.resize(samples[i][hy_a:hy_b, sx0 : sx1 + 1], (tw, th), interpolation=cv2.INTER_LINEAR)
                for i in valid_frames
            ]
            st_m = np.stack(crops_m, axis=0).astype(np.float32)
            bg_m = np.median(st_m, axis=0)
            del_m = st_m - bg_m[None, :, :, :]
            df_m = np.max(np.abs(del_m), axis=3)
            vp_m = np.max(np.clip(del_m, 0.0, 255.0), axis=3)

            bm, gm, rm = st_m[:, :, :, 0], st_m[:, :, :, 1], st_m[:, :, :, 2]
            is_g_px = (gm > 140.0) & ((gm - rm) > 65.0) & (rm < 105.0)
            # Only mask green pixels belonging to half-gear-spanning Side Tracks (>72% half-width)
            # so green main-note skins (e.g. EZ2 green center lanes) still count for 4B/5B/6B mode detection!
            side_l_m = is_g_px[:, :, 6:114].mean(axis=2) > 0.72
            side_r_m = is_g_px[:, :, 126:234].mean(axis=2) > 0.72
            is_g_m = np.zeros_like(is_g_px, dtype=bool)
            is_g_m[:, :, :120] = side_l_m[:, :, None] & is_g_px[:, :, :120]
            is_g_m[:, :, 120:] = side_r_m[:, :, None] & is_g_px[:, :, 120:]
            is_r_px = (df_m > 45.0) & (rm > 125.0) & (gm < 115.0) & ((rm - gm) > 65.0) & ((rm - bm) > 20.0)
            # Distinguish true 8B 3-lane continuous trigger bars from 4B/5B/6B red main-note skins:
            # an 8B trigger bar spans >72% of its half-gear AND crosses BOTH 6B inter-lane gaps continuously!
            trig_l = (
                (is_r_px[:, :, 6:114].mean(axis=2) > 0.72)
                & (is_r_px[:, :, 38:42].mean(axis=2) > 0.50)
                & (is_r_px[:, :, 78:82].mean(axis=2) > 0.50)
            )
            trig_r = (
                (is_r_px[:, :, 126:234].mean(axis=2) > 0.72)
                & (is_r_px[:, :, 158:162].mean(axis=2) > 0.50)
                & (is_r_px[:, :, 198:202].mean(axis=2) > 0.50)
            )
            # Only mask red pixels belonging to actual continuous trigger bars so red main notes still count for 4B/5B/6B!
            is_r_bar = np.zeros_like(is_r_px, dtype=bool)
            is_r_bar[:, :, :120] = trig_l[:, :, None] & is_r_px[:, :, :120]
            is_r_bar[:, :, 120:] = trig_r[:, :, None] & is_r_px[:, :, 120:]
            main_m = (vp_m > 55.0) & (~is_g_m) & (~is_r_bar)

            vp_clean = np.where((~is_g_m) & (~is_r_bar), vp_m, 0.0)
            dx_note = np.abs(vp_clean[:, :, 2:] - vp_clean[:, :, :-2]) > 40.0
            hx = np.zeros(tw, dtype=np.float64)
            hx[1:-1] = dx_note.mean(axis=(0, 1))
            hx_n = hx / max(1e-6, float(np.max(hx)))

            occ = main_m.mean(axis=(0, 1))
            occ_n = occ / max(1e-6, float(np.max(occ)))

            bg_gray = bg_m.mean(axis=2)
            bg_e = np.zeros(tw, dtype=np.float64)
            bg_e[1:-1] = np.abs(bg_gray[:, 2:] - bg_gray[:, :-2]).mean(axis=0)
            bg_en = bg_e / max(1e-6, float(np.max(bg_e)))

            m_scores: Dict[int, float] = {}
            for N in (4, 5, 6):
                step = tw // N
                b_edge = float(np.mean([np.max(hx_n[k * step - 4 : k * step + 5]) for k in range(1, N)]))
                c_edge = float(np.mean([np.mean(hx_n[int((k + 0.5) * step) - 4 : int((k + 0.5) * step) + 5]) for k in range(N)]))
                b_occ = float(np.mean([np.min(occ_n[k * step - 4 : k * step + 5]) for k in range(1, N)]))
                c_occ = float(np.mean([np.mean(occ_n[int((k + 0.5) * step) - 4 : int((k + 0.5) * step) + 5]) for k in range(N)]))
                b_bg = float(np.mean([np.max(bg_en[k * step - 4 : k * step + 5]) for k in range(1, N)]))
                c_bg = float(np.mean([np.mean(bg_en[int((k + 0.5) * step) - 4 : int((k + 0.5) * step) + 5]) for k in range(N)]))
                m_scores[N] = 1.0 * (b_edge - c_edge) + 0.8 * (c_occ - b_occ) + 0.35 * (b_bg - c_bg)

            best_N = max(m_scores, key=lambda k_n: m_scores[k_n])
            if best_N == 6:
                trig_rows = int((trig_l | trig_r).sum())
                trig_frames = int((trig_l.any(axis=1) | trig_r.any(axis=1)).sum())
                detected_mode = "8B" if (trig_frames >= 2 or trig_rows >= 6) else "6B"
            else:
                detected_mode = f"{best_N}B"
    except Exception:
        pass

    return {
        **info,
        "roi": {"x0": x0, "y0": y0, "x1": x1, "y_judge": y_judge},
        "detected_mode": detected_mode,
        "auto_detected": True,
    }


def _estimate_bpm_and_offset(
    notes: List[Dict[str, Any]],
    user_bpm: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Estimate base BPM (if not provided by user) and phase-aligned offset_ms
    from extracted note timestamps, using chord/long-note salience so 1/4
    downbeats never flip onto 1/8 offbeats.
    """
    if not notes:
        return float(user_bpm or 160.0), 0.0

    # Group simultaneous chord hits (<= 22ms) into unique onset events with musical salience weights
    sorted_n = sorted(notes, key=lambda n: float(n["time_ms"]))
    uniq: List[float] = []
    weights: List[float] = []
    i = 0
    while i < len(sorted_n):
        t0 = float(sorted_n[i]["time_ms"])
        j = i + 1
        while j < len(sorted_n) and (float(sorted_n[j]["time_ms"]) - t0) <= 22.0:
            j += 1
        grp = sorted_n[i:j]
        avg_t = float(np.mean([float(x["time_ms"]) for x in grp]))
        chord_sz = len(grp)
        has_long = any(x.get("kind") == "long" for x in grp)
        w_evt = 1.0 + 0.65 * (chord_sz - 1) + (0.65 if has_long else 0.0)
        uniq.append(avg_t)
        weights.append(w_evt)
        i = j

    if user_bpm is not None and float(user_bpm) >= 20.0:
        bpm = float(user_bpm)
    else:
        # Stage 1: Coarse IOI shortlist over 75..250 BPM
        if len(uniq) < 8:
            bpm = 160.0
        else:
            iois = np.diff(uniq)
            valid = iois[(iois >= 70.0) & (iois <= 800.0)]
            if len(valid) < 12:
                # Fallback for ultra-fast (>420 BPM, 1/8 < 70ms) or ultra-slow (<75 BPM, 1/4 > 800ms) charts
                valid = iois[(iois >= 28.0) & (iois <= 1200.0)]
            if len(valid) < 5:
                bpm = 160.0
            else:
                coarse16: List[Tuple[float, float]] = []
                coarse12: List[Tuple[float, float]] = []
                coarse8: List[Tuple[float, float]] = []
                for cand in np.linspace(80.0, 240.0, 321):  # 0.5 BPM grid
                    beat_ms = 60000.0 / cand
                    q_step = beat_ms / 4.0  # 1/16 note
                    t_step = beat_ms / 3.0  # 1/12 triplet / swing
                    e_step = beat_ms / 2.0  # 1/8 half-beat (immune to arbitrary swing ratio!)
                    rem16 = np.abs(valid - np.round(valid / q_step) * q_step)
                    rem12 = np.abs(valid - np.round(valid / t_step) * t_step)
                    rem8 = np.abs(valid - np.round(valid / e_step) * e_step)
                    tol16 = min(10.0, q_step * 0.14)
                    tol12 = min(10.0, t_step * 0.12)
                    tol8 = min(10.0, e_step * 0.09)
                    # Add tiny continuous proximity tie-breaker so clean single-IOI plateaus peak at exact center
                    sc16 = float(np.mean(rem16 < tol16)) + 0.05 * float(np.mean(np.maximum(0.0, 1.0 - rem16 / tol16)))
                    sc12 = float(np.mean(rem12 < tol12)) + 0.05 * float(np.mean(np.maximum(0.0, 1.0 - rem12 / tol12)))
                    sc8 = float(np.mean(rem8 < tol8)) + 0.05 * float(np.mean(np.maximum(0.0, 1.0 - rem8 / tol8)))
                    coarse16.append((sc16, float(cand)))
                    coarse12.append((sc12, float(cand)))
                    coarse8.append((sc8, float(cand)))
                def _pick_nms_peaks(scored: List[Tuple[float, float]], k: int, min_sep: float = 2.0) -> List[float]:
                    scored.sort(key=lambda x: -x[0])
                    picked: List[float] = []
                    for _sc, bv in scored:
                        if all(abs(bv - p) >= min_sep for p in picked):
                            picked.append(bv)
                            if len(picked) >= k:
                                break
                    return picked

                peaks16 = _pick_nms_peaks(coarse16, 10)
                peaks12 = _pick_nms_peaks(coarse12, 6)
                peaks8 = _pick_nms_peaks(coarse8, 6)
                # Always include 2/3 & 1/2 musical sub-harmonics of the top peaks so swing/bounce songs
                # (e.g. 126 BPM whose 1.5x harmonic 189 BPM dominates 1/16 IOIs) always enter Stage 2!
                sub_harms: List[float] = []
                for p_b in peaks16[:6]:
                    for mult in (2.0 / 3.0, 0.5):
                        sh = round(p_b * mult * 2.0) / 2.0
                        if 75.0 <= sh <= 240.0:
                            sub_harms.append(sh)
                top_cands = list(dict.fromkeys(peaks16 + peaks12 + peaks8 + sub_harms))

                # Stage 2: Global phase-coherence lock across the full song!
                arr_all = np.array(uniq, dtype=np.float64)
                fine_grid = set()
                for c in top_cands:
                    for off in np.linspace(-1.5, 1.5, 31):  # 0.1 BPM steps
                        val = round(c + off, 1)
                        if 75.0 <= val <= 250.0:
                            fine_grid.add(val)

                best_bpm = top_cands[0]
                best_coh = -1.0
                for cand in sorted(fine_grid):
                    beat_ms = 60000.0 / cand
                    ang1 = arr_all * (2.0 * math.pi / beat_ms)
                    r1 = float(abs(np.mean(np.exp(1j * ang1))))
                    r2 = float(abs(np.mean(np.exp(1j * (2.0 * ang1)))))
                    r4 = float(abs(np.mean(np.exp(1j * (4.0 * ang1)))))
                    int_bonus = 0.018 if abs(cand - round(cand)) < 1e-6 else 0.0
                    range_bonus = 0.03 if 100.0 <= cand <= 215.0 else 0.0
                    coh = 0.45 * r1 + 0.35 * r2 + 0.20 * r4 + int_bonus + range_bonus
                    if coh > best_coh:
                        best_coh = coh
                        best_bpm = float(cand)

                # Stage 3: 0.01 BPM precision polish (catches decimal-BPM songs like MarbleBlue 198.22 BPM
                # while keeping integer BPM songs strictly integer via the integer/tenth bonuses!)
                if len(arr_all) >= 40 and (arr_all[-1] - arr_all[0]) >= 40000.0:
                    best_b2 = best_bpm
                    best_c2 = -1.0
                    for off2 in np.linspace(-0.09, 0.09, 19):
                        c2 = round(best_bpm + float(off2), 2)
                        if not (75.0 <= c2 <= 250.0):
                            continue
                        bms2 = 60000.0 / c2
                        a2 = arr_all * (2.0 * math.pi / bms2)
                        r1 = float(abs(np.mean(np.exp(1j * a2))))
                        r2 = float(abs(np.mean(np.exp(1j * (2.0 * a2)))))
                        r4 = float(abs(np.mean(np.exp(1j * (4.0 * a2)))))
                        if abs(c2 - round(c2)) < 1e-6:
                            b_pref = 0.022
                        elif abs(c2 * 10.0 - round(c2 * 10.0)) < 1e-6:
                            b_pref = 0.010
                        else:
                            b_pref = 0.0
                        coh2 = 0.45 * r1 + 0.35 * r2 + 0.20 * r4 + b_pref
                        if coh2 > best_c2:
                            best_c2 = coh2
                            best_b2 = c2
                    bpm = round(best_b2, 2)
                else:
                    bpm = round(best_bpm, 1)

                # Windowed integer-BPM anti-tilt guard: a mid-song phase jump (OBS frame drop or brief
                # gimmick warp) can tilt global phasor coherence by ~0.1 BPM off an exact integer BPM
                # (e.g. 153.0 -> 152.9). Compare 20s-windowed local 1/16+1/12 grid median error against
                # `round(bpm)`: real decimal-BPM songs (e.g. MarbleBlue 198.22) achieve ~0.5ms vs ~5ms at
                # 198.0 in every window, whereas phase-jumped integer songs win cleanly at `round(bpm)`!
                b_int_cand = float(round(bpm))
                if (
                    abs(bpm - b_int_cand) > 1e-6
                    and abs(bpm - b_int_cand) <= 0.30
                    and len(arr_all) >= 60
                    and (arr_all[-1] - arr_all[0]) >= 50000.0
                ):
                    def _win_grid_err(b_val: float, w_arr: np.ndarray) -> float:
                        s16_w = 60000.0 / b_val / 4.0
                        s12_w = 60000.0 / b_val / 3.0
                        ang16 = w_arr * (2.0 * math.pi / s16_w)
                        ph_w = math.atan2(float(np.mean(np.sin(ang16))), float(np.mean(np.cos(ang16))))
                        off_w = (ph_w / (2.0 * math.pi)) * s16_w
                        e16_w = np.abs(((w_arr - off_w + s16_w * 0.5) % s16_w) - s16_w * 0.5)
                        e12_w = np.abs(((w_arr - off_w + s12_w * 0.5) % s12_w) - s12_w * 0.5)
                        return float(np.median(np.minimum(e16_w, e12_w)))
                    t_w0, t_w1 = float(arr_all[0]), float(arr_all[-1])
                    e_cur_l, e_int_l = [], []
                    ws_t = t_w0
                    while ws_t < t_w1 - 8000.0:
                        w_sub = arr_all[(arr_all >= ws_t) & (arr_all < ws_t + 20000.0)]
                        if len(w_sub) >= 15:
                            e_cur_l.append(_win_grid_err(bpm, w_sub))
                            e_int_l.append(_win_grid_err(b_int_cand, w_sub))
                        ws_t += 15000.0
                    if len(e_cur_l) >= 3:
                        wins_int = sum(1 for ei, ec in zip(e_int_l, e_cur_l) if ei + 0.45 < ec)
                        med_int_w = float(np.median(e_int_l))
                        med_cur_w = float(np.median(e_cur_l))
                        if (
                            wins_int >= max(3, int(math.ceil(0.65 * len(e_cur_l))))
                            and med_int_w <= 2.5
                            and med_int_w + 0.65 < med_cur_w
                        ):
                            bpm = b_int_cand

                # High-BPM (>240 BPM, up to 480 BPM) un-halving:
                # Stage 1..3 searches 80..240 BPM so normal 120..240 BPM songs never wrongly double.
                # However, genuine 250..480 BPM songs (e.g. Marry me, Nightmare 250..284, Rhapsody 280,
                # Carrot Carrot 337, or 400+ BPM speedcore) get halved to 120..240 BPM, shifting their
                # primary 1/16 grid onto odd 1/32 ticks — destructively canceling r4 while boosting r8!
                if 120.0 <= bpm <= 240.0 and len(uniq) >= 30:
                    iois_hi = iois[(iois >= 24.0) & (iois <= 800.0)]
                    if len(iois_hi) >= 20:
                        bms_h = 60000.0 / bpm
                        st16 = bms_h / 4.0
                        st24 = bms_h / 6.0
                        st32 = st16 * 0.5
                        f16 = float(np.mean(np.abs(iois_hi - st16) <= min(10.0, st16 * 0.15)))
                        f24 = float(np.mean(np.abs(iois_hi - st24) <= min(8.0, st24 * 0.16)))
                        f32 = float(np.mean(np.abs(iois_hi - st32) <= min(8.0, st32 * 0.16)))
                        a_h = arr_all * (2.0 * math.pi / bms_h)
                        r2_h = float(abs(np.mean(np.exp(1j * (2.0 * a_h)))))
                        r4_h = float(abs(np.mean(np.exp(1j * (4.0 * a_h)))))
                        r8_h = float(abs(np.mean(np.exp(1j * (8.0 * a_h)))))
                        if bpm <= 175.0:
                            cond_stream = (f32 >= 0.10 and (f32 / max(0.01, f16)) >= 0.18 and r8_h > r4_h)
                            cond_jazz = (
                                r8_h >= 0.68 * r4_h
                                and r2_h < 0.15
                                and f16 >= 0.35
                                and f24 >= 0.12
                                and f32 >= 0.035
                                and (f24 + f32) >= 0.20
                            )
                            do_unhalve = cond_stream or cond_jazz
                        else:
                            # Stricter guard for >350..480 BPM so normal 180..240 BPM songs never false-double
                            do_unhalve = (
                                f32 >= 0.16
                                and (f32 / max(0.01, f16)) >= 0.25
                                and r8_h > r4_h * 1.15
                            )
                        if do_unhalve:
                            bpm = round(bpm * 2.0, 2)
                            if abs(bpm - round(bpm)) <= 0.45:
                                bpm = float(round(bpm))

    # Find the exact beat phase in [0, beat_ms) maximizing salience-weighted 1/4 downbeats
    beat_ms = 60000.0 / max(1.0, bpm)
    arr = np.array(uniq, dtype=np.float64)
    w_arr = np.array(weights, dtype=np.float64)
    n_lock = max(12, int(len(arr) * 0.80))
    arr_lock = arr[:n_lock]
    w_lock = w_arr[:n_lock]
    # Give opening chord (if >=2 notes or long) extra anchor weight so beat 1 aligns naturally
    if len(w_lock) > 0 and weights[0] >= 1.6:
        w_lock = w_lock.copy()
        w_lock[0] += 4.0

    best_phase = 0.0
    best_phase_score = -1.0
    half_b = beat_ms * 0.5
    tol_ms = min(16.0, beat_ms * 0.07)
    for ph in np.linspace(0.0, beat_ms, 180, endpoint=False):
        rel = (arr_lock - ph) % beat_ms
        d_quarter = np.minimum(rel, beat_ms - rel)
        d_eighth = np.abs(rel - half_b)
        sc = float(np.sum(w_lock[d_quarter < tol_ms])) * 1.55 + float(np.sum(w_lock[d_eighth < tol_ms]))
        if sc > best_phase_score:
            best_phase_score = sc
            best_phase = float(ph)

    # Refine best_phase to sub-millisecond median of quarter-beat inliers
    rel_b = ((arr_lock - best_phase + half_b) % beat_ms) - half_b
    inl_q = rel_b[np.abs(rel_b) < tol_ms]
    if len(inl_q) >= 3:
        best_phase = (best_phase + float(np.median(inl_q))) % beat_ms

    # If the song opens with a prominent chord or long note (weight >= 1.6) that landed on the 1/8 offbeat
    # of a near-symmetric syncopated chart (e.g. In My Dream), prefer the phase that anchors Beat 1 on 0.0!
    first_t = uniq[0]
    if weights[0] >= 1.6:
        first_rel = (first_t - best_phase) % beat_ms
        if abs(first_rel - half_b) < tol_ms:
            alt_ph = (best_phase + half_b) % beat_ms
            rel_alt = (arr_lock - alt_ph) % beat_ms
            dq_alt = np.minimum(rel_alt, beat_ms - rel_alt)
            de_alt = np.abs(rel_alt - half_b)
            sc_alt = float(np.sum(w_lock[dq_alt < tol_ms])) * 1.55 + float(np.sum(w_lock[de_alt < tol_ms]))
            if sc_alt >= best_phase_score * 0.88:
                best_phase = alt_ph
                rel_b2 = ((arr_lock - best_phase + half_b) % beat_ms) - half_b
                inl_q2 = rel_b2[np.abs(rel_b2) < tol_ms]
                if len(inl_q2) >= 3:
                    best_phase = (best_phase + float(np.median(inl_q2))) % beat_ms

    k_beats = int(round((first_t - best_phase) / beat_ms))
    offset_ms = round(best_phase + k_beats * beat_ms, 2)
    if offset_ms > first_t + tol_ms:
        offset_ms = round(offset_ms - beat_ms, 2)
    return bpm, max(0.0, offset_ms)


def _detect_video_soflan_plateaus(
    v_times: np.ndarray,
    v_vals: np.ndarray,
    trim_t0: int,
    trim_t1: int,
    fps: float,
    v_fallback: float,
    dy_exact: Optional[np.ndarray] = None,
    is_dup: Optional[np.ndarray] = None,
) -> List[Tuple[float, float, float]]:
    """
    Segment local highway scroll velocity into piecewise-constant speed plateaus
    [(start_ms, end_ms, v_px_per_frame), ...] and refine EVERY transition boundary
    to single-frame (+-16ms) accuracy using raw frame-to-frame `dy_exact`!
    """
    if len(v_times) < 12 or trim_t1 <= trim_t0:
        return [(trim_t0 * 1000.0 / fps, trim_t1 * 1000.0 / fps, v_fallback)]

    # Build clean per-frame velocity signal `v_frame[t]` from non-duplicate `dy_exact`!
    T_len = len(dy_exact) if dy_exact is not None else (trim_t1 + 1)
    v_frame = np.full(T_len, np.nan, dtype=np.float64)
    if dy_exact is not None and is_dup is not None:
        last_u = -1
        for t in range(trim_t0, min(trim_t1 + 1, T_len)):
            if is_dup[t]:
                continue
            if last_u >= 0 and not np.isnan(dy_exact[t]) and dy_exact[t] > 0.5:
                dt_u = t - last_u
                if 1 <= dt_u <= 4:
                    v_frame[t] = float(dy_exact[t]) / float(dt_u)
            last_u = t

    step_fr = max(4, int(round(fps * 0.20)))
    grid_t = np.arange(trim_t0, trim_t1 + 1, step_fr, dtype=np.float64)
    grid_v = np.zeros(len(grid_t), dtype=np.float64)
    half_win = max(10.0, fps * 0.45)
    for i, tc in enumerate(grid_t):
        # Prefer sharp single-frame `v_frame` when available, fallback to multi-frame `v_vals`
        lo_f = max(trim_t0, int(round(tc - half_win)))
        hi_f = min(T_len, int(round(tc + half_win)) + 1)
        vf_sub = v_frame[lo_f:hi_f]
        vf_ok = vf_sub[~np.isnan(vf_sub)]
        if len(vf_ok) >= 4:
            grid_v[i] = float(np.median(vf_ok))
        else:
            lo = int(np.searchsorted(v_times, tc - half_win, side="left"))
            hi = int(np.searchsorted(v_times, tc + half_win, side="right"))
            if hi - lo >= 4:
                grid_v[i] = float(np.median(v_vals[lo:hi]))
            else:
                grid_v[i] = grid_v[i - 1] if i > 0 else v_fallback

    # 3-point median smoothing removes single-frame glitches while preserving short 1.0s SOFLAN dips
    if len(grid_v) >= 3:
        sm = grid_v.copy()
        for i in range(len(grid_v)):
            sm[i] = float(np.median(grid_v[max(0, i - 1) : min(len(grid_v), i + 2)]))
        grid_v = sm

    # Detect sustained speed changes (>= 1.8% relative jump catches subtle 190->185 / 190->200 SOFLANs!)
    segs: List[List[Any]] = [[0, 0, [grid_v[0]]]]
    for i in range(1, len(grid_v)):
        cur_med = float(np.median(segs[-1][2]))
        if abs(grid_v[i] - cur_med) / max(1.0, cur_med) >= 0.018:
            segs.append([i, i, [grid_v[i]]])
        else:
            segs[-1][1] = i
            segs[-1][2].append(grid_v[i])

    # Two-tier duration filter: >= 4.0% jumps need >= 0.55s (catches short 3-beat SOFLAN steps like 222->212->200),
    # while subtle shifts (1.8%..4.0%) need >= 1.8s sustained — or >= 1.05s when raw `v_frame` inside the
    # segment is dense and ultra-clean (IQR/med < 0.012), preserving crisp short subtle steps (e.g. 210->215)
    # without risking false splits on noisy constant-BPM recordings.
    step_sec = step_fr / max(1.0, fps)
    min_pts_big = max(2, int(round(0.55 / step_sec)))
    min_pts_sub = max(5, int(round(1.80 / step_sec)))
    min_pts_sub_clean = max(4, int(round(1.05 / step_sec)))

    def _need_pts_for_seg(seg_item: List[Any], rel_d: float) -> int:
        if rel_d >= 0.04:
            return min_pts_big
        fa_s = max(trim_t0, int(round(grid_t[seg_item[0]])))
        fb_s = min(T_len, int(round(grid_t[seg_item[1]])) + step_fr)
        if fb_s > fa_s:
            vf_s = v_frame[fa_s:fb_s]
            ok_s = vf_s[~np.isnan(vf_s)]
            if len(ok_s) >= 15:
                q25_s, q75_s = np.percentile(ok_s, [25, 75])
                if (q75_s - q25_s) / max(1.0, float(np.median(ok_s))) < 0.012:
                    return min_pts_sub_clean
        return min_pts_sub

    merged: List[List[Any]] = []
    for s in segs:
        cur_v = float(np.median(s[2]))
        if merged:
            prev_v = float(np.median(merged[-1][2]))
            rel_diff = abs(cur_v - prev_v) / max(1.0, prev_v)
            need_pts = _need_pts_for_seg(s, rel_diff)
            if rel_diff < 0.018 or len(s[2]) < need_pts:
                merged[-1][1] = s[1]
                merged[-1][2].extend(s[2])
                continue
        merged.append(s)

    if len(merged) >= 2:
        rel0 = abs(float(np.median(merged[0][2])) - float(np.median(merged[1][2]))) / max(1.0, float(np.median(merged[1][2])))
        need0 = _need_pts_for_seg(merged[0], rel0)
        if len(merged[0][2]) < need0:
            merged[1][0] = merged[0][0]
            merged[1][2] = merged[0][2] + merged[1][2]
            merged.pop(0)

    # Convert to initial frame boundaries [f_bounds[0], f_bounds[1], ..., f_bounds[K]]
    K = len(merged)
    f_bounds: List[int] = [trim_t0]
    for idx_s in range(1, K):
        f_bounds.append(int(round(grid_t[merged[idx_s][0]])))
    f_bounds.append(trim_t1)

    # Single-frame L1 step-change refinement on raw `v_frame` (nails DJMAX XMOD transitions to +-1 frame = +-16ms!)
    if K >= 2 and np.sum(~np.isnan(v_frame)) >= 20:
        for _pass in range(2):
            plat_vs = []
            for idx_s in range(K):
                a_f, b_f = f_bounds[idx_s], f_bounds[idx_s + 1]
                pad = min(4, max(0, (b_f - a_f) // 6))
                sub = v_frame[a_f + pad : max(a_f + pad + 1, b_f - pad)]
                ok = sub[~np.isnan(sub)]
                plat_vs.append(float(np.median(ok)) if len(ok) >= 3 else float(np.median(merged[idx_s][2])))

            search_rad = max(18, int(round(fps * 1.1)))
            for idx_s in range(1, K):
                v_l, v_r = plat_vs[idx_s - 1], plat_vs[idx_s]
                f_lo = max(f_bounds[idx_s - 1] + 10, f_bounds[idx_s] - search_rad)
                f_hi = min(f_bounds[idx_s + 1] - 10, f_bounds[idx_s] + search_rad)
                if f_hi <= f_lo + 2:
                    continue
                sub = v_frame[f_lo:f_hi]
                valid_m = ~np.isnan(sub)
                if int(valid_m.sum()) < 6:
                    continue
                err_l = np.where(valid_m, np.abs(sub - v_l), 0.0)
                err_r = np.where(valid_m, np.abs(sub - v_r), 0.0)
                # Total L1 cost if step happens at local index `j`: sum(err_l[:j]) + sum(err_r[j:])
                cs_l = np.concatenate(([0.0], np.cumsum(err_l)))
                cs_r = np.concatenate((np.cumsum(err_r[::-1])[::-1], [0.0]))
                tot_cost = cs_l + cs_r
                best_j = int(np.argmin(tot_cost))
                # Step happens right before the first frame of the new speed -> f_lo + best_j - 1
                f_bounds[idx_s] = max(f_lo, f_lo + best_j - 1)

    # Recompute ultra-clean, zero-blur plateau speed `v_i` strictly inside [f_bounds[i]+3 .. f_bounds[i+1]-3]
    # and merge any adjacent plateaus whose refined speeds converge within < 1.8%.
    def _clean_plat_v(a_f: int, b_f: int, fallback_v: float) -> float:
        pad = min(4, max(0, (b_f - a_f) // 8))
        sub = v_frame[a_f + pad : max(a_f + pad + 1, b_f - pad)]
        ok = sub[~np.isnan(sub)]
        return float(np.median(ok)) if len(ok) >= 3 else fallback_v

    refined_plats: List[List[Any]] = []
    for idx_s in range(K):
        a_f, b_f = f_bounds[idx_s], f_bounds[idx_s + 1]
        v_clean = _clean_plat_v(a_f, b_f, float(np.median(merged[idx_s][2])))
        refined_plats.append([a_f, b_f, v_clean])

    m_changed = True
    while m_changed and len(refined_plats) >= 2:
        m_changed = False
        for idx_m in range(len(refined_plats) - 1):
            a0, b0, v0 = refined_plats[idx_m]
            a1, b1, v1 = refined_plats[idx_m + 1]
            if abs(v1 - v0) / max(1.0, min(v0, v1)) < 0.018:
                w0, w1 = max(1.0, float(b0 - a0)), max(1.0, float(b1 - a1))
                v_fb = (v0 * w0 + v1 * w1) / (w0 + w1)
                v_new = _clean_plat_v(a0, b1, v_fb)
                refined_plats[idx_m] = [a0, b1, v_new]
                refined_plats.pop(idx_m + 1)
                m_changed = True
                break

    out: List[Tuple[float, float, float]] = [
        (a_f * (1000.0 / fps), b_f * (1000.0 / fps), v_c) for a_f, b_f, v_c in refined_plats
    ]
    return out


def _extract_barlines_fast(
    lanes_arr: Dict[str, np.ndarray],
    diffs_main: Dict[str, np.ndarray],
    lane_bgs: Dict[str, np.ndarray],
    gaps_arr: Dict[str, np.ndarray],
    lane_keys: List[str],
    bg_slice_idx: np.ndarray,
    trim_t0: int,
    trim_t1: int,
    y_scan_lim: int,
    y_judge_ds: float,
    fps: float,
    v_nom: float,
    S_pw: Optional[np.ndarray] = None,
    S_pw_idx: Optional[np.ndarray] = None,
    phi_pw: Optional[np.ndarray] = None,
    hp_rad: int = 3,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """
    Fast single-pass horizontal barline extractor reusing already-decoded lane & gap kymographs.
    Uses a 3-point vertical halo guard to reject note edges and 8B crimson triggers (0% FP)
    and an adaptive bimodal high-pass gate to isolate true DJMAX measure lines.
    """
    T, Y, _ = lanes_arr[lane_keys[0]].shape
    y_a = max(6, int(round(Y * 0.12)))
    y_b = min(Y - 4, y_scan_lim - 4, int(round(Y * 0.62)))
    if y_b - y_a < 90:
        y_a = max(6, int(round(Y * 0.06)))
        y_b = min(Y - 4, y_scan_lim - 4)
    H = y_b - y_a
    r = hp_rad
    t_len = trim_t1 - trim_t0 + 1
    if t_len < 10 or H <= 2 * r + 4:
        return [], 0.0, 1.0
    Hm = H - 2 * r

    hp_acc = np.zeros((t_len, Hm), dtype=np.float32)
    wf_acc = np.zeros((t_len, Hm), dtype=np.int16)
    cnt_acc = np.zeros((t_len, Hm), dtype=np.int16)

    for k in lane_keys:
        g_sub = lanes_arr[k][trim_t0 : trim_t1 + 1, y_a:y_b, 1]
        gd = g_sub - lane_bgs[k][y_a:y_b, 1][None, :]
        hp_k = gd[:, r:-r] - 0.5 * (gd[:, : -2 * r] + gd[:, 2 * r :])
        d_sub = diffs_main[k][trim_t0 : trim_t1 + 1, y_a:y_b]
        # 3-point vertical halo guard eliminates note-border & 8B crimson trigger halos
        nn = (d_sub[:, r:-r] < 48.0) & (d_sub[:, : -2 * r] < 48.0) & (d_sub[:, 2 * r :] < 48.0)
        hp_k *= nn
        hp_acc += hp_k
        cnt_acc += nn
        nn &= hp_k > 5.0
        wf_acc += nn

    for gk, garr in gaps_arr.items():
        if gk in ("C3L", "C3R"):
            continue
        sub = garr[trim_t0 : trim_t1 + 1, y_a:y_b, :]
        bg = np.median(garr[bg_slice_idx, y_a:y_b, :], axis=0)
        d_max = np.abs(sub[:, :, 0] - bg[None, :, 0])
        np.maximum(d_max, np.abs(sub[:, :, 1] - bg[None, :, 1]), out=d_max)
        np.maximum(d_max, np.abs(sub[:, :, 2] - bg[None, :, 2]), out=d_max)
        gd = sub[:, :, 1] - bg[None, :, 1]
        hp_k = gd[:, r:-r] - 0.5 * (gd[:, : -2 * r] + gd[:, 2 * r :])
        nn = (d_max[:, r:-r] < 48.0) & (d_max[:, : -2 * r] < 48.0) & (d_max[:, 2 * r :] < 48.0)
        hp_k *= nn
        hp_acc += hp_k
        cnt_acc += nn
        nn &= hp_k > 5.0
        wf_acc += nn

    c_div = np.maximum(1, cnt_acc).astype(np.float32)
    hp_acc /= c_div
    wf_band = wf_acc.astype(np.float32) / c_div

    bg_rel = bg_slice_idx[(bg_slice_idx >= trim_t0) & (bg_slice_idx <= trim_t1)] - trim_t0
    if len(bg_rel) >= 8:
        hp_acc -= np.median(hp_acc[bg_rel], axis=0)[None, :]

    K_tot = len(lane_keys) + sum(1 for gk in gaps_arr if gk not in ("C3L", "C3R"))
    min_cnt = max(2, int(round(K_tot * 0.30)))

    step_n = max(1, t_len // 120)
    hp_s = hp_acc[::step_n, :]
    cnt_s = cnt_acc[::step_n, :]
    valid_bg = hp_s[cnt_s >= min_cnt]
    if len(valid_bg) >= 32:
        med_bg = float(np.median(valid_bg))
        noise_mad = max(0.05, float(np.median(np.abs(valid_bg - med_bg))) * 1.4826)
    else:
        noise_mad = 1.0

    y_off = y_a + r
    bar_m = (hp_acc > 10.0) & (wf_band >= 0.65) & (cnt_acc >= min_cnt)
    is_pk = np.zeros_like(bar_m)
    is_pk[:, 1:-1] = (
        bar_m[:, 1:-1]
        & (hp_acc[:, 1:-1] >= hp_acc[:, :-2])
        & (hp_acc[:, 1:-1] > hp_acc[:, 2:])
    )
    pk_ts, pk_ys = np.where(is_pk)
    if len(pk_ts) == 0:
        return [], 0.0, noise_mad

    ym = hp_acc[pk_ts, pk_ys - 1]
    y0_v = hp_acc[pk_ts, pk_ys]
    yp = hp_acc[pk_ts, pk_ys + 1]
    denom = ym - 2.0 * y0_v + yp
    delta = np.clip(
        np.where(denom < -1e-3, 0.5 * (ym - yp) / np.where(denom < -1e-3, denom, -1.0), 0.0),
        -0.75,
        0.75,
    )
    pk_yf = pk_ys.astype(np.float64) + delta + float(y_off)
    pk_wf = wf_band[pk_ts, pk_ys]

    pts_by_t: Dict[int, List[Tuple[float, float, float]]] = {}
    for ti, yf, hv, wv in zip(pk_ts.tolist(), pk_yf.tolist(), y0_v.tolist(), pk_wf.tolist()):
        pts_by_t.setdefault(ti + trim_t0, []).append((yf, hv, wv))

    active: List[List[Tuple[int, float, float, float]]] = []
    done: List[List[Tuple[int, float, float, float]]] = []
    for t in range(trim_t0, trim_t1 + 1):
        fpts = pts_by_t.get(t, ())
        if fpts:
            used = [False] * len(fpts)
            for tr in active:
                dt_f = t - tr[-1][0]
                if dt_f <= 0 or dt_f > 5:
                    continue
                seg = tr[-min(5, len(tr)) :]
                v_est = (
                    (seg[-1][1] - seg[0][1]) / max(1.0, float(seg[-1][0] - seg[0][0]))
                    if len(seg) >= 2
                    else v_nom
                )
                pred_y = tr[-1][1] + v_est * dt_f
                tol = (
                    max(6.0, 0.35 * max(v_nom, abs(v_est)) * dt_f)
                    if len(tr) >= 2
                    else max(10.0, 0.85 * v_nom * dt_f)
                )
                best_j, best_err = -1, 1e9
                for j, (yc, _hv, _wv) in enumerate(fpts):
                    if used[j]:
                        continue
                    dy = yc - tr[-1][1]
                    if dy < max(1.0, 0.15 * v_nom * dt_f) or dy > 3.2 * v_nom * dt_f:
                        continue
                    err = abs(yc - pred_y)
                    if err < tol and err < best_err:
                        best_err, best_j = err, j
                if best_j >= 0:
                    used[best_j] = True
                    tr.append((t, fpts[best_j][0], fpts[best_j][1], fpts[best_j][2]))
            keep = []
            for tr in active:
                if t - tr[-1][0] > 5:
                    if len(tr) >= 4:
                        done.append(tr)
                else:
                    keep.append(tr)
            active = keep
            for j, (yc, hv, wv) in enumerate(fpts):
                if not used[j] and yc < y_b - 25:
                    active.append([(t, yc, hv, wv)])
        elif active:
            keep = []
            for tr in active:
                if t - tr[-1][0] > 5:
                    if len(tr) >= 4:
                        done.append(tr)
                else:
                    keep.append(tr)
            active = keep
    for tr in active:
        if len(tr) >= 4:
            done.append(tr)

    valid: List[Dict[str, Any]] = []
    for tr in done:
        ts = np.array([p[0] for p in tr], dtype=np.float64)
        ys = np.array([p[1] for p in tr], dtype=np.float64)
        if ys[-1] - ys[0] < max(40.0, H * 0.22):
            continue
        v_all, c_all = np.polyfit(ts, ys, 1)
        if v_all < max(1.5, 0.18 * v_nom) or v_all > 3.2 * v_nom:
            continue
        if float(np.median(np.abs(ys - (v_all * ts + c_all)))) > 3.5:
            continue
        n_tail = min(len(ts), max(4, int(round(fps * 0.15))))
        v_tail, c_tail = np.polyfit(ts[-n_tail:], ys[-n_tail:], 1)
        if not (0.20 * v_nom <= v_tail <= 3.5 * v_nom):
            v_tail, c_tail = v_all, c_all
        t_cross_fr = float((y_judge_ds - c_tail) / v_tail)
        v_cross = float(v_tail)
        if S_pw is not None and S_pw_idx is not None and len(S_pw) >= 2:
            ts_t = np.clip(np.round(ts[-n_tail:]).astype(np.int64), 0, len(S_pw) - 2)
            v_spw_med = float(np.median(S_pw[ts_t + 1] - S_pw[ts_t]))
            if v_spw_med > 0.5 and abs(v_tail - v_spw_med) / max(1.0, v_tail) <= 0.06:
                phi_b_bar = phi_pw[ts_t] if phi_pw is not None else 0.0
                s_tgt = S_pw[ts_t] + phi_b_bar + (y_judge_ds - ys[-n_tail:])
                if float(np.max(s_tgt)) <= float(S_pw[-1]):
                    t_cross_fr = float(np.median(np.interp(s_tgt, S_pw, S_pw_idx)))
                    f_cr = max(0, min(len(S_pw) - 2, int(round(t_cross_fr))))
                    v_cr = float(S_pw[f_cr + 1] - S_pw[f_cr])
                    if 0.20 * v_nom <= v_cr <= 3.5 * v_nom:
                        v_cross = v_cr
        valid.append({
            "t_cross_ms": float(t_cross_fr * (1000.0 / fps)),
            "v_all": float(v_all),
            "v_tail": float(v_cross),
            "med_hp": float(np.median([p[2] for p in tr])),
            "med_wf": float(np.median([p[3] for p in tr])),
            "n_obs": len(tr),
            "obs": [(int(p[0]), float(p[1])) for p in tr],
        })

    valid.sort(key=lambda x: x["t_cross_ms"])
    dedup: List[Dict[str, Any]] = []
    for vt in valid:
        if dedup and vt["t_cross_ms"] - dedup[-1]["t_cross_ms"] < 150.0:
            if vt["n_obs"] > dedup[-1]["n_obs"]:
                dedup[-1] = vt
        else:
            dedup.append(vt)

    if len(dedup) < 6:
        return [], 0.0, noise_mad

    ref_hp = float(np.percentile([x["med_hp"] for x in dedup], 85))
    hp_cut = max(12.0, 0.55 * ref_hp)
    clean = [x for x in dedup if x["med_hp"] >= hp_cut and x["med_wf"] >= 0.72 and x["n_obs"] >= 5]
    return clean, ref_hp, noise_mad


def _gate_barlines(
    clean: List[Dict[str, Any]],
    ref_hp: float,
    noise_mad: float,
    fps: float,
    notes: List[Dict[str, Any]],
    soflan_segs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Fail-safe confidence gate for tracked in-game horizontal barlines.
    Returns (True, info) only when barline periodicity, SNR, coverage, and meter match
    standard 4/4 DJMAX charts cleanly; otherwise signals exact Run 5 fallback.
    """
    if len(clean) < 10:
        return False, {"reason": f"too_few_clean({len(clean)})"}

    ts = np.array([t["t_cross_ms"] for t in clean], dtype=np.float64)
    vs = np.array([t["v_all"] for t in clean], dtype=np.float64)
    dts = np.diff(ts)
    v_mid = 0.5 * (vs[:-1] + vs[1:])
    ds = (dts * fps / 1000.0) * v_mid

    p0 = float(np.median(ds))
    if p0 <= 1.0:
        return False, {"reason": "bad_p_meas"}
    if float(np.mean(np.abs(ds - 0.5 * p0) <= 0.08 * p0)) >= 0.25:
        p0 *= 0.5
    inl = ds[np.abs(ds - p0) <= 0.10 * p0]
    p_meas = float(np.median(inl)) if len(inl) >= 3 else p0
    if p_meas <= 1.0:
        return False, {"reason": "bad_p_meas"}
    ds_iqr = float((np.percentile(inl, 75) - np.percentile(inl, 25)) / max(1.0, p_meas)) if len(inl) >= 4 else 1.0
    ratio = ds / max(1.0, p_meas)
    near_int_frac = float(np.mean(np.abs(ratio - np.maximum(1.0, np.round(ratio))) <= 0.08))
    fp_frac = float(np.mean(ratio < 0.75))
    snr = ref_hp / max(0.05, noise_mad)

    one_mask = np.abs(ratio - 1.0) <= 0.08
    if not np.any(one_mask):
        return False, {"reason": "no_1bar_intervals"}
    bar_bpms = np.where(one_mask, 240000.0 / np.maximum(1.0, dts), -1.0)

    best_span = (0, 0)
    cur_s = -1
    cur_med = 0.0
    for i in range(len(bar_bpms)):
        b_i = float(bar_bpms[i])
        if b_i > 0.0:
            if cur_s < 0:
                cur_s = i
                cur_med = b_i
            elif abs(b_i - cur_med) / max(1.0, cur_med) <= 0.015:
                cur_med = float(np.median(bar_bpms[cur_s : i + 1]))
            else:
                if (i - cur_s) > (best_span[1] - best_span[0]):
                    best_span = (cur_s, i)
                cur_s = i
                cur_med = b_i
        else:
            if cur_s >= 0:
                if (i - cur_s) > (best_span[1] - best_span[0]):
                    best_span = (cur_s, i)
                cur_s = -1
    if cur_s >= 0 and (len(bar_bpms) - cur_s) > (best_span[1] - best_span[0]):
        best_span = (cur_s, len(bar_bpms))

    s_dom, e_dom = best_span
    if e_dom <= s_dom:
        return False, {"reason": "no_dom_span"}

    dom_bar_bpm = 240000.0 * (e_dom - s_dom) / max(1.0, float(ts[e_dom] - ts[s_dom]))
    seg_dom_bpm: Optional[float] = None
    if soflan_segs:
        t_dom_mid = 0.5 * (float(ts[s_dom]) + float(ts[e_dom]))
        s_match = soflan_segs[0]
        for sc_g in soflan_segs:
            if t_dom_mid >= float(sc_g["start_ms"]) - 1e-3:
                s_match = sc_g
            else:
                break
        seg_dom_bpm = float(s_match["bpm"])
    dom_notes = [n for n in notes if ts[s_dom] <= float(n["time_ms"]) <= ts[e_dom]]
    seg_matches_mult = (
        seg_dom_bpm is not None
        and any(abs((seg_dom_bpm / max(1.0, dom_bar_bpm)) - cm) / cm <= 0.08 for cm in (0.5, 1.0, 2.0))
    )
    if seg_matches_mult:
        note_dom_bpm = seg_dom_bpm
    elif len(dom_notes) >= 20:
        note_dom_bpm, _ = _estimate_bpm_and_offset(dom_notes, user_bpm=None)
    else:
        note_dom_bpm = dom_bar_bpm
    mult_raw = note_dom_bpm / max(1.0, dom_bar_bpm)
    bar_mult: Optional[float] = None
    for cand_m in (0.5, 1.0, 2.0):
        if abs(mult_raw - cand_m) / cand_m <= 0.10:
            bar_mult = cand_m
            break
    if bar_mult is None:
        return False, {"reason": f"odd_meter_mult({mult_raw:.3f})"}

    tot_b_est = float(np.sum(np.maximum(1.0, np.round(ratio)))) + 1.0
    cov = len(clean) / max(1.0, tot_b_est)

    # High-speed (e.g. 240 BPM @ 5.8x) barlines cross the scan band in ~12 frames, slightly
    # raising per-track v_all IQR to ~0.028 even with 0% FP & SNR > 400. Allow up to 0.035
    # strictly when periodicity, zero-FP, and SNR are all overwhelming.
    iqr_lim = 0.035 if (near_int_frac >= 0.92 and fp_frac <= 0.01 and snr >= 50.0) else 0.025
    gate_ok = (
        len(clean) >= 10
        and ref_hp >= 14.0
        and snr >= 15.0
        and ds_iqr <= iqr_lim
        and near_int_frac >= 0.88
        and fp_frac <= 0.05
        and cov >= 0.40
    )
    info = {
        "clean": clean,
        "p_meas": p_meas,
        "bar_mult": bar_mult,
        "dom_bar_bpm": float(dom_bar_bpm),
        "ref_hp": ref_hp,
        "snr": snr,
        "ds_iqr": ds_iqr,
        "near_int_frac": near_int_frac,
        "fp_frac": fp_frac,
        "cov": cov,
        "fps": fps,
        "reason": "ok" if gate_ok else f"gate(hp={ref_hp:.1f},snr={snr:.1f},iqr={ds_iqr:.4f},int={near_int_frac:.2f},fp={fp_frac:.2f},cov={cov:.2f})",
    }
    return gate_ok, info


def _calibrate_barline_parallax_px(
    clean: List[Dict[str, Any]],
    notes: List[Dict[str, Any]],
    p_meas: float,
    bar_mult: float,
    fps: float,
) -> float:
    """
    Salience-weighted circular grid search for the constant vertical pixel parallax `dy_bar_px`
    between barline vertical center `yc` and main-note bottom edge `yb` at the judgment line.
    """
    main_n = sorted([n for n in notes if n.get("role") == "main"], key=lambda x: float(x["time_ms"]))
    if len(main_n) < 12 or len(clean) < 4:
        return 0.0
    uniq_t: List[float] = []
    uniq_w: List[float] = []
    i = 0
    while i < len(main_n):
        t0 = float(main_n[i]["time_ms"])
        j = i + 1
        while j < len(main_n) and (float(main_n[j]["time_ms"]) - t0) <= 18.0:
            j += 1
        grp = main_n[i:j]
        uniq_t.append(float(np.mean([float(x["time_ms"]) for x in grp])))
        has_l = any(x.get("kind") == "long" for x in grp)
        uniq_w.append(1.0 + 0.65 * (len(grp) - 1) + (0.65 if has_l else 0.0))
        i = j
    u_ts = np.array(uniq_t, dtype=np.float64)
    u_ws = np.array(uniq_w, dtype=np.float64)

    ts = np.array([t["t_cross_ms"] for t in clean], dtype=np.float64)
    vs = np.array([t["v_all"] for t in clean], dtype=np.float64)
    dts = np.diff(ts)
    v_mid = 0.5 * (vs[:-1] + vs[1:])
    ds = (dts * fps / 1000.0) * v_mid
    beats_per_bar = 4.0 * bar_mult

    rel_px_list: List[float] = []
    w_list: List[float] = []
    beat_px_list: List[float] = []
    for k in range(len(dts)):
        if abs(ds[k] - p_meas) / max(1.0, p_meas) > 0.04:
            continue
        if abs(vs[k + 1] - vs[k]) / max(1.0, vs[k]) > 0.03:
            continue
        t0, t1 = ts[k], ts[k + 1]
        lo = int(np.searchsorted(u_ts, t0 - 30.0, side="left"))
        hi = int(np.searchsorted(u_ts, t1 - 30.0, side="right"))
        if hi <= lo:
            continue
        beat_ms = dts[k] / beats_per_bar
        px_per_ms = float(v_mid[k]) * fps / 1000.0
        beat_px = beat_ms * px_per_ms
        for idx_u in range(lo, hi):
            r_ms = (u_ts[idx_u] - t0) % beat_ms
            rel_px_list.append(r_ms * px_per_ms)
            w_list.append(u_ws[idx_u])
            beat_px_list.append(beat_px)

    if len(rel_px_list) < 12:
        return 0.0
    rel_px = np.array(rel_px_list, dtype=np.float64)
    ws = np.array(w_list, dtype=np.float64)
    b_px = float(np.median(beat_px_list))
    half_b = 0.5 * b_px

    tol_px = min(4.5, b_px * 0.04)
    best_dy = 0.0
    best_sc = -1.0
    for dy_cand in np.linspace(-38.0, 12.0, 201):
        d = (rel_px - dy_cand) % b_px
        dq = np.minimum(d, b_px - d)
        de = np.abs(d - half_b)
        sc = float(np.sum(ws[dq < tol_px])) * 1.6 + float(np.sum(ws[de < tol_px]))
        if sc > best_sc:
            best_sc = sc
            best_dy = float(dy_cand)

    d_ref = ((rel_px - best_dy + half_b) % b_px) - half_b
    inl = d_ref[np.abs(d_ref) < tol_px]
    if len(inl) >= 5:
        best_dy = best_dy + float(np.median(inl))
    return float(best_dy)


def _refine_ramp_knots_with_notes(
    q_ts: List[float],
    notes: List[Dict[str, Any]],
    b_lo: float,
    b_hi: float,
) -> Tuple[List[float], bool]:
    """
    Fail-closed note-anchored refinement of quarter-measure (1-beat) ramp knots `q_ts`:
    XMOD optical flow (`S_r` / `S_pw`) locates each beat knot within ~+-15ms across curved ramps,
    while actual notes inside the ramp pin each interior beat knot to ~1ms.
    Only accepts refined knots when every resulting 1-beat BPM stays inside `[b_lo, b_hi]` AND
    note 1/16|1/24 residuals strictly improve (p90 drops >=2.0ms, median drops >=0.5ms, max does not worsen).
    """
    n_q = len(q_ts) - 1
    if not (2 <= n_q <= 24) or not notes:
        return q_ts, False

    t_start = float(q_ts[0])
    t_end = float(q_ts[-1])
    r_ch_ts: List[float] = []
    for rn in notes:
        rt = float(rn["time_ms"])
        if (t_start - 20.0) <= rt <= (t_end + 20.0):
            if not r_ch_ts or abs(rt - r_ch_ts[-1]) > 5.0:
                r_ch_ts.append(rt)
    if len(r_ch_ts) < 4:
        return q_ts, False

    def _eval_knots(kts: List[float]) -> Tuple[float, float, float]:
        es = []
        for rt in r_ch_ts:
            kk = 0
            for j in range(len(kts) - 1):
                if rt >= kts[j] - 1e-6:
                    kk = j
                else:
                    break
            dt_iv = max(60.0, kts[kk + 1] - kts[kk])
            u = (rt - kts[kk]) / dt_iv
            e16 = abs((u * 4.0) - round(u * 4.0)) * (dt_iv * 0.25)
            e24 = abs((u * 6.0) - round(u * 6.0)) * (dt_iv / 6.0)
            es.append(min(e16, e24))
        arr_e = np.array(es, dtype=np.float64)
        return float(np.median(arr_e)), float(np.percentile(arr_e, 90)), float(np.max(arr_e))

    med_b, p90_b, max_b = _eval_knots(q_ts)
    if p90_b < 4.5 or max_b < 6.5:
        return q_ts, False

    q_cand = list(q_ts)
    for _it in range(3):
        q_next = list(q_cand)
        for kq in range(1, n_q):
            t_lo_k = q_cand[kq - 1]
            t_mid_k = q_cand[kq]
            t_hi_k = q_cand[kq + 1]
            near_beat = [rt for rt in r_ch_ts if abs(rt - t_mid_k) <= 22.0]
            if near_beat:
                q_next[kq] = min(near_beat, key=lambda x: abs(x - t_mid_k))
                continue
            ds = []
            for rt in r_ch_ts:
                if t_lo_k < rt < t_mid_k:
                    dt_l = max(60.0, t_mid_k - t_lo_k)
                    u = (rt - t_lo_k) / dt_l
                    uq = round(u * 4.0) / 4.0
                    if uq >= 0.25:
                        res = rt - (t_lo_k + uq * dt_l)
                        if abs(res) <= 22.0:
                            ds.append(res / uq)
                elif t_mid_k < rt < t_hi_k:
                    dt_r = max(60.0, t_hi_k - t_mid_k)
                    u = (rt - t_mid_k) / dt_r
                    uq = round(u * 4.0) / 4.0
                    if uq <= 0.75:
                        res = rt - (t_mid_k + uq * dt_r)
                        if abs(res) <= 22.0:
                            ds.append(res / max(0.25, 1.0 - uq))
            if ds:
                d_sh = float(np.clip(np.median(ds), -22.0, 22.0))
                q_next[kq] = q_ts[kq] + float(np.clip((t_mid_k + d_sh) - q_ts[kq], -24.0, 24.0))
        q_cand = q_next

    for kq in range(1, len(q_cand)):
        dt_q = q_cand[kq] - q_cand[kq - 1]
        if dt_q <= 60.0:
            return q_ts, False
        bq = 60000.0 / dt_q
        if not (b_lo <= bq <= b_hi):
            return q_ts, False

    med_a, p90_a, max_a = _eval_knots(q_cand)
    if p90_a <= p90_b - 2.0 and med_a <= med_b - 0.5 and max_a <= max_b + 0.5:
        return q_cand, True
    return q_ts, False


def _project_monotonic_ramp_knots(
    q_ts: List[float],
    b_start: float,
    b_end: float,
    notes: Optional[List[Dict[str, Any]]] = None,
) -> List[float]:
    """
    Duration-conserving monotonic projection (PAVA + water-filling) of 1-beat ramp knot timestamps.
    Guarantees every interior step BPM progresses monotonically from `b_start` toward `b_end` without
    reversals or overshoots (e.g. accelerating ramps never spike high and decelerate at the end),
    while preserving `q_ts[0]` and `q_ts[-1]` to 0.00ms.
    Fail-closed: keeps original knots if active notes inside the ramp would significantly degrade.
    """
    n = len(q_ts) - 1
    if n < 2 or abs(b_end - b_start) < 2.0:
        return q_ts
    dts = np.diff(np.asarray(q_ts, dtype=np.float64))
    t_tot = float(q_ts[-1] - q_ts[0])
    if t_tot <= 60.0 * n or bool(np.any(dts <= 30.0)):
        return q_ts

    accel = b_end > b_start
    vals = (-dts) if accel else dts.copy()
    blocks: List[List[float]] = []  # [sum_val, count]
    for v in vals:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    mono = np.empty(n, dtype=np.float64)
    pos = 0
    for s_v, cnt in blocks:
        c_i = int(round(cnt))
        mono[pos : pos + c_i] = s_v / cnt
        pos += c_i
    if accel:
        mono = -mono

    # Water-filling clamp into [beat_min, beat_max] preserving EXACT sum == t_tot and monotonicity
    mean_dt = t_tot / float(n)
    b_lo_ref = min(b_start, b_end)
    b_hi_ref = max(b_start, b_end)
    dt_min = min(60000.0 / b_hi_ref, mean_dt * 0.999)
    dt_max = max(60000.0 / b_lo_ref, mean_dt * 1.001)
    if float(mono.min()) < dt_min or float(mono.max()) > dt_max:
        lo_l = dt_min - float(mono.max())
        hi_l = dt_max - float(mono.min())
        for _ in range(48):
            mid_l = 0.5 * (lo_l + hi_l)
            s_m = float(np.clip(mono + mid_l, dt_min, dt_max).sum())
            if s_m < t_tot:
                lo_l = mid_l
            else:
                hi_l = mid_l
        mono = np.clip(mono + 0.5 * (lo_l + hi_l), dt_min, dt_max)
        mono *= t_tot / max(1e-9, float(mono.sum()))

    q_new = [float(q_ts[0])]
    acc = float(q_ts[0])
    for dt_k in mono:
        acc += float(dt_k)
        q_new.append(acc)
    q_new[-1] = float(q_ts[-1])

    if notes:
        t0, t1 = float(q_ts[0]), float(q_ts[-1])
        r_ts = [float(rn["time_ms"]) for rn in notes if (t0 - 15.0) <= float(rn["time_ms"]) <= (t1 + 15.0)]
        if len(r_ts) >= 4:
            def _p90_res(kts: List[float]) -> float:
                es = []
                for rt in r_ts:
                    kk = 0
                    for j in range(len(kts) - 1):
                        if rt >= kts[j] - 1e-6:
                            kk = j
                        else:
                            break
                    dt_iv = max(60.0, kts[kk + 1] - kts[kk])
                    u = (rt - kts[kk]) / dt_iv
                    e16 = abs((u * 4.0) - round(u * 4.0)) * (dt_iv * 0.25)
                    e24 = abs((u * 6.0) - round(u * 6.0)) * (dt_iv / 6.0)
                    es.append(min(e16, e24))
                return float(np.percentile(es, 90))
            p90_old = _p90_res(q_ts)
            p90_new = _p90_res(q_new)
            # Measure how badly `q_ts` violates monotonic bounds (overshoot or backward reversal).
            # When `q_ts` contains severe jitter spikes (>= 4 BPM overshoot or >= 5 BPM reversal),
            # relax the note-residual gate so genuine monotonic projection cleans up fake sawtooths!
            bpms_raw = 60000.0 / np.maximum(30.0, dts)
            rev_bpm = float(np.max(bpms_raw[:-1] - bpms_raw[1:])) if accel else float(np.max(bpms_raw[1:] - bpms_raw[:-1]))
            over_bpm = max(0.0, float(np.max(bpms_raw)) - b_hi_ref, b_lo_ref - float(np.min(bpms_raw)))
            has_spike = (rev_bpm >= 3.0) or (over_bpm >= 1.5)
            p90_cap = max(16.0, p90_old + 10.0) if has_spike else max(9.5, p90_old + 5.0)
            if p90_new > p90_cap:
                return q_ts

    return q_new


def _apply_surgical_barline_hybrid(
    clean: List[Dict[str, Any]],
    ref_hp: float,
    noise_mad: float,
    fps: float,
    notes: List[Dict[str, Any]],
    eff_bpm: float,
    eff_offset: float,
    soflan_segs: List[Dict[str, Any]],
    detected_bpm_changes: List[Dict[str, Any]],
    user_base_bpm: Optional[float] = None,
    S_pw: Optional[np.ndarray] = None,
    S_pw_idx: Optional[np.ndarray] = None,
    bar_spatial_out: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int, float, float, List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray, set, List[str]]:
    """
    Surgical In-Game Barline Hybrid Tracker fused on top of the note-velocity SOFLAN clock:
      - OP1_RAMP: replaces drifted continuous curved ramps with barline-anchored S_pw / Hermite 0.5m steps
      - OP2_EMPTY_GAP: replaces guessed empty-gap bridges with one clean barline-locked jump
      - OP3_SEGLOCK: applies barline-verified segment phase lock when interior barlines & notes agree
    Falls back cleanly with zero mutations whenever barline quality fails the confidence gate.
    """
    zero_drift = np.zeros(len(notes), dtype=np.float64)
    ok, info = _gate_barlines(clean, ref_hp, noise_mad, fps, notes, soflan_segs=soflan_segs)
    if not ok:
        return (
            False,
            len(clean),
            eff_bpm,
            eff_offset,
            soflan_segs,
            detected_bpm_changes,
            zero_drift,
            set(),
            [f"FALLBACK:{info.get('reason', 'unknown')}"],
        )

    segs = [dict(s) for s in soflan_segs]
    p_meas = float(info["p_meas"])
    bar_mult = float(info["bar_mult"])

    dy_bar_px = _calibrate_barline_parallax_px(clean, notes, p_meas, bar_mult, fps)
    t_bar = np.array(
        [t["t_cross_ms"] + (dy_bar_px / max(1.0, t["v_tail"])) * (1000.0 / fps) for t in clean],
        dtype=np.float64,
    )
    v_bar = np.array([t["v_all"] for t in clean], dtype=np.float64)
    M = len(t_bar)

    b_idx = np.zeros(M, dtype=np.int64)
    for i in range(M - 1):
        dt_fr = (t_bar[i + 1] - t_bar[i]) * fps / 1000.0
        dk_mid = dt_fr * (0.5 * (v_bar[i] + v_bar[i + 1])) / p_meas
        if abs(v_bar[i + 1] - v_bar[i]) / max(1.0, max(v_bar[i], v_bar[i + 1])) > 0.05:
            err_mid = abs(dk_mid - max(1.0, round(dk_mid)))
            dk_0 = dt_fr * v_bar[i] / p_meas
            dk_1 = dt_fr * v_bar[i + 1] / p_meas
            if err_mid > 0.12:
                err_0 = abs(dk_0 - max(1.0, round(dk_0)))
                err_1 = abs(dk_1 - max(1.0, round(dk_1)))
                if err_1 <= err_0 and err_1 < 0.10:
                    dk_mid = dk_1
                elif err_0 < 0.10:
                    dk_mid = dk_0
        b_idx[i + 1] = b_idx[i] + max(1, int(round(dk_mid)))
    m_bar_rel = b_idx.astype(np.float64) * bar_mult

    def _t2m(s_list: List[Dict[str, Any]], t_ms: float) -> Tuple[float, float]:
        s = s_list[0]
        for sc in s_list:
            if t_ms >= sc["start_ms"] - 1e-3:
                s = sc
            else:
                break
        return s["start_m"] + (t_ms - s["start_ms"]) / (240000.0 / s["bpm"]), s["bpm"]

    def _m2t(s_list: List[Dict[str, Any]], m_v: float) -> float:
        s = s_list[0]
        for sc in s_list:
            if m_v >= sc["start_m"] - 1e-6:
                s = sc
            else:
                break
        return s["start_ms"] + (m_v - s["start_m"]) * (240000.0 / s["bpm"])

    dts = np.diff(t_bar)
    dms = np.diff(m_bar_rel)
    bpm_bar = 240000.0 * dms / np.maximum(1.0, dts)

    # Double-barline charts (`bar_mult >= 1.9`) have 2x longer intervals (half relative jitter,
    # 2x larger per-interval ramp delta), so use a tighter 0.8% plateau tolerance to avoid
    # merging gentle ramp steps into false 2-bar plateaus.
    span_tol = 0.008 if bar_mult >= 1.9 else 0.012
    spans: List[Dict[str, Any]] = []
    for i in range(M - 1):
        b_i = float(bpm_bar[i])
        if spans and abs(b_i - spans[-1]["med_bpm"]) / max(1.0, spans[-1]["med_bpm"]) <= span_tol:
            spans[-1]["e"] = i + 1
            spans[-1]["bpms"].append(b_i)
            spans[-1]["med_bpm"] = float(np.median(spans[-1]["bpms"]))
        else:
            spans.append({"s": i, "e": i + 1, "bpms": [b_i], "med_bpm": b_i})
    for sp in spans:
        s_i, e_i = sp["s"], sp["e"]
        sp["dm_tot"] = float(m_bar_rel[e_i] - m_bar_rel[s_i])
        sp["n_int"] = e_i - s_i
        b_ex = 240000.0 * sp["dm_tot"] / max(1.0, float(t_bar[e_i] - t_bar[s_i]))
        sp["bpm"] = float(round(b_ex)) if abs(b_ex - round(b_ex)) <= 0.42 else round(b_ex, 2)
        sp["is_plat"] = (sp["n_int"] >= 2) or (sp["dm_tot"] >= 2.0 * max(1.0, bar_mult))

    first_nt = float(notes[0]["time_ms"]) if notes else float(t_bar[0])
    open_sp = next((sp for sp in spans if sp["is_plat"] and t_bar[sp["e"]] >= first_nt), spans[0])
    r5_ms = [_t2m(segs, float(t_bar[i]))[0] - float(m_bar_rel[i]) for i in range(open_sp["s"], open_sp["e"] + 1)]
    m_shift = round(float(np.median(r5_ms)) * 4.0) / 4.0
    m_bar_abs = m_bar_rel + m_shift
    if bar_spatial_out is not None:
        bar_spatial_out["p_meas"] = float(p_meas)
        bar_spatial_out["bar_mult"] = float(bar_mult)
        bar_spatial_out["m_bar_abs"] = m_bar_abs.copy()
        bar_spatial_out["clean"] = clean

    ops_log: List[str] = []
    segs_modified = False

    # OP 1: Barline-Anchored Continuous Curved Ramp Lock
    plat_idxs = [idx for idx, sp in enumerate(spans) if sp["is_plat"]]
    for pi in range(len(plat_idxs) - 1):
        sp_L = spans[plat_idxs[pi]]
        sp_R = spans[plat_idxs[pi + 1]]
        i_L, i_R = sp_L["e"], sp_R["s"]
        n_gap = i_R - i_L
        B_L, B_R = float(sp_L["bpm"]), float(sp_R["bpm"])
        if n_gap >= 3 and abs(B_R - B_L) / max(1.0, B_L) >= 0.08:
            gap_bpms = [float(bpm_bar[k]) for k in range(i_L, i_R)]
            b_dir = 1.0 if B_R > B_L else -1.0
            seq_b = [B_L] + gap_bpms + [B_R]
            if all(((seq_b[j + 1] - seq_b[j]) * b_dir) >= -1.0 for j in range(len(seq_b) - 1)):
                r5_ramp_errs = [abs(_m2t(segs, float(m_bar_abs[k])) - float(t_bar[k])) for k in range(i_L, i_R + 1)]
                max_r5_err = max(r5_ramp_errs)
                if 15.0 < max_r5_err <= 4000.0:
                    m_start_r = float(m_bar_abs[i_L])
                    m_end_r = float(m_bar_abs[i_R])
                    before = [dict(s) for s in segs if s["start_m"] < m_start_r - 0.51]
                    while (
                        len(before) >= 2
                        and before[-1]["start_m"] >= float(m_bar_abs[sp_L["s"]])
                        and abs(before[-1]["bpm"] - B_L) / max(1.0, B_L) > 0.02
                    ):
                        before.pop()
                    if not before:
                        before = [dict(segs[0])]
                    # Align ramp measure boundaries to `t_bar[i_L]` on `before[-1]`'s running clock
                    # (prevents quarter/eighth-beat pickup shifts from stretching the first ramp bar into a fake dip!)
                    b_pre_mpm = 240000.0 / float(before[-1]["bpm"])
                    m_start_clk = float(before[-1]["start_m"]) + (float(t_bar[i_L]) - float(before[-1]["start_ms"])) / b_pre_mpm
                    dm_bar_shift_4 = round((m_start_clk - m_start_r) * 4.0) / 4.0
                    dm_bar_shift_8 = round((m_start_clk - m_start_r) * 8.0) / 8.0
                    if abs(m_start_clk - (m_start_r + dm_bar_shift_4)) > 0.08 and abs(m_start_clk - (m_start_r + dm_bar_shift_8)) < 0.04:
                        dm_bar_shift = dm_bar_shift_8
                    else:
                        dm_bar_shift = dm_bar_shift_4
                    if abs(dm_bar_shift) > 0.0 and abs(dm_bar_shift) <= 0.75:
                        m_start_r += dm_bar_shift
                        m_end_r += dm_bar_shift
                    else:
                        dm_bar_shift = 0.0
                    after = [dict(s) for s in segs if s["start_m"] > m_end_r + 0.1]
                    t_L_clk = before[-1]["start_ms"] + (m_start_r - before[-1]["start_m"]) * b_pre_mpm
                    mpm_R = 240000.0 / B_R
                    t_R_bar = float(
                        np.median([t_bar[k] - (m_bar_abs[k] - m_bar_abs[i_R]) * mpm_R for k in range(sp_R["s"], sp_R["e"] + 1)])
                    )
                    # Preserve the constant measure-phase offset between raw barlines and the note clock
                    # (`dm_phase = off_L / mpm_L` -> `off_R_clk = off_L * (B_L / B_R)`) so fractional-pickup
                    # songs (e.g. Krush M70..73) never compress or stretch the ramp by a pickup offset!
                    off_L = float(t_L_clk) - float(t_bar[i_L])
                    off_R_clk = off_L * (B_L / max(1.0, B_R)) if abs(off_L) <= 350.0 else 0.0
                    t_R_tgt = t_R_bar + off_R_clk
                    if (
                        abs(B_L - float(before[-1]["bpm"])) / max(1.0, float(before[-1]["bpm"])) > 0.15
                        or abs(t_L_clk - float(t_bar[i_L])) > 2500.0
                        or t_R_tgt <= t_L_clk + 200.0
                    ):
                        continue

                    k_lo = max(0, i_L - 1)
                    k_hi = min(M - 1, i_R + 1)
                    km = m_bar_abs[k_lo : k_hi + 1].copy() + dm_bar_shift
                    kt = t_bar[k_lo : k_hi + 1].copy()
                    # Propagate endpoint clock-vs-barline offset smoothly across interior barlines
                    # so shifting `kt[i_L]` and `kt[i_R]` preserves exact real barline durations!
                    off_R = float(t_R_tgt) - float(t_bar[i_R])
                    for ki in range(len(kt)):
                        m_ki = float(km[ki])
                        if m_ki <= m_start_r + 1e-6:
                            kt[ki] += off_L
                        elif m_ki >= m_end_r - 1e-6:
                            kt[ki] += off_R
                        else:
                            u_ki = (m_ki - m_start_r) / max(1e-6, m_end_r - m_start_r)
                            kt[ki] += off_L + u_ki * (off_R - off_L)
                    kt[i_L - k_lo] = t_L_clk
                    kt[i_R - k_lo] = t_R_tgt
                    dm_k = np.diff(km)
                    sec = np.diff(kt) / np.maximum(1e-6, dm_k)
                    slopes = np.zeros(len(km), dtype=np.float64)
                    slopes[0] = 240000.0 / B_L
                    slopes[-1] = 240000.0 / B_R
                    for j in range(1, len(km) - 1):
                        if sec[j - 1] * sec[j] > 0.0:
                            slopes[j] = 2.0 / (1.0 / sec[j - 1] + 1.0 / sec[j])
                        else:
                            slopes[j] = 0.5 * (sec[j - 1] + sec[j])

                    def _hermite_t(m_q: float) -> float:
                        idx_h = int(np.searchsorted(km, m_q, side="right")) - 1
                        idx_h = max(0, min(len(km) - 2, idx_h))
                        h = km[idx_h + 1] - km[idx_h]
                        u = (m_q - km[idx_h]) / max(1e-9, h)
                        h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
                        h10 = u**3 - 2.0 * u**2 + u
                        h01 = -2.0 * u**3 + 3.0 * u**2
                        h11 = u**3 - u**2
                        return float(
                            h00 * kt[idx_h]
                            + h10 * h * slopes[idx_h]
                            + h01 * kt[idx_h + 1]
                            + h11 * h * slopes[idx_h + 1]
                        )

                    t_spw_ms = (
                        S_pw_idx.astype(np.float64) * (1000.0 / fps)
                        if (S_pw is not None and S_pw_idx is not None and len(S_pw) >= 2 and len(S_pw) == len(S_pw_idx))
                        else None
                    )

                    def _ramp_t(m_q: float) -> float:
                        idx_h = int(np.searchsorted(km, m_q, side="right")) - 1
                        idx_h = max(0, min(len(km) - 2, idx_h))
                        h = km[idx_h + 1] - km[idx_h]
                        u = (m_q - km[idx_h]) / max(1e-9, h)
                        if u <= 1e-9:
                            return float(kt[idx_h])
                        if u >= 1.0 - 1e-9:
                            return float(kt[idx_h + 1])
                        if t_spw_ms is not None and t_spw_ms[0] <= kt[idx_h] and kt[idx_h + 1] <= t_spw_ms[-1]:
                            s0 = float(np.interp(kt[idx_h], t_spw_ms, S_pw))
                            s1 = float(np.interp(kt[idx_h + 1], t_spw_ms, S_pw))
                            if s1 - s0 > 1.0:
                                return float(np.interp(s0 + u * (s1 - s0), S_pw, t_spw_ms))
                        return _hermite_t(m_q)

                    new_ramp: List[Dict[str, Any]] = []
                    cur_t = t_L_clk
                    # Adaptive 0.5m / 0.25m ramp chunking: split a 0.5m chunk into two 0.25m (1-beat)
                    # chunks ONLY when midpoint curvature exceeds 3.5ms, slashing curved-ramp errors 4x!
                    n_q_r = max(2, int(round((m_end_r - m_start_r) * 4.0)))
                    q_ms_r = [m_start_r + kq * 0.25 for kq in range(n_q_r)] + [m_end_r]
                    q_ts_r = [t_L_clk] + [_ramp_t(mq) for mq in q_ms_r[1:-1]] + [t_R_tgt]
                    b_lo_ok = max(25.0, 0.65 * min(B_L, B_R))
                    b_hi_ok = min(640.0, 1.35 * max(B_L, B_R))
                    b_lo_ref = max(b_lo_ok, 0.94 * min(B_L, B_R))
                    b_hi_ref = min(b_hi_ok, 1.06 * max(B_L, B_R))
                    q_ts_r, op1_ref = _refine_ramp_knots_with_notes(q_ts_r, notes, b_lo_ref, b_hi_ref)
                    q_ts_r = _project_monotonic_ramp_knots(q_ts_r, B_L, B_R, notes)
                    curv_thr_r = 1.8 if op1_ref else 3.5
                    r_chunks: List[Tuple[float, float, float]] = []
                    qi = 0
                    while qi < n_q_r:
                        if qi + 2 <= n_q_r:
                            mid_lin = 0.5 * (q_ts_r[qi] + q_ts_r[qi + 2])
                            if abs(q_ts_r[qi + 1] - mid_lin) > curv_thr_r:
                                r_chunks.append((q_ms_r[qi], q_ms_r[qi + 1], q_ts_r[qi + 1]))
                                r_chunks.append((q_ms_r[qi + 1], q_ms_r[qi + 2], q_ts_r[qi + 2]))
                            else:
                                r_chunks.append((q_ms_r[qi], q_ms_r[qi + 2], q_ts_r[qi + 2]))
                            qi += 2
                        else:
                            r_chunks.append((q_ms_r[qi], q_ms_r[qi + 1], q_ts_r[qi + 1]))
                            qi += 1
                    ramp_sane = True
                    for m_a, m_b, t_b_tgt in r_chunks:
                        dm_h = max(0.125, m_b - m_a)
                        dt_h = max(60.0, t_b_tgt - cur_t)
                        b_h = round((dm_h * 240000.0) / dt_h, 2)
                        if not (b_lo_ok <= b_h <= b_hi_ok):
                            ramp_sane = False
                            break
                        new_ramp.append({"start_ms": cur_t, "start_m": m_a, "bpm": b_h, "is_ramp_step": True})
                        cur_t += (dm_h * 240000.0) / b_h
                    if not ramp_sane:
                        continue
                    new_ramp.append({"start_ms": cur_t, "start_m": m_end_r, "bpm": B_R})
                    if after:
                        t_r_end = cur_t + (after[0]["start_m"] - m_end_r) * mpm_R
                        shift_a = t_r_end - after[0]["start_ms"]
                        for s_a in after:
                            s_a["start_ms"] += shift_a
                    segs = before + new_ramp + after
                    segs_modified = True
                    ops_log.append(f"OP1_RAMP(M{m_start_r:.1f}..{m_end_r:.1f},maxErr={max_r5_err:.0f}ms)")

    # OP 2: Barline-Locked Empty-Gap Direct Jump Cleanup
    for pi in range(len(plat_idxs) - 1):
        sp_L = spans[plat_idxs[pi]]
        sp_R = spans[plat_idxs[pi + 1]]
        i_L, i_R = sp_L["e"], sp_R["s"]
        if i_L != i_R:
            continue
        B_L, B_R = float(sp_L["bpm"]), float(sp_R["bpm"])
        if abs(B_R - B_L) < 2.0:
            continue
        m_jump = float(m_bar_abs[i_R])
        mpm_R = 240000.0 / B_R
        t_R_tgt = float(
            np.median([t_bar[k] - (m_bar_abs[k] - m_jump) * mpm_R for k in range(sp_R["s"], sp_R["e"] + 1)])
        )
        t_R_r5 = _m2t(segs, m_jump)
        n_near = sum(1 for n in notes if abs(float(n["time_ms"]) - t_R_tgt) <= 450.0)
        r5_bridge_segs = [s for s in segs if (float(m_bar_abs[sp_L["s"]]) < s["start_m"] <= m_jump + 1.0)]
        if n_near == 0 and abs(t_R_r5 - t_R_tgt) <= 180.0 and (len(r5_bridge_segs) >= 2 or abs(t_R_r5 - t_R_tgt) > 4.0):
            mpm_L = 240000.0 / B_L
            t_L_tgt = float(
                np.median([t_bar[k] - (m_bar_abs[k] - m_jump) * mpm_L for k in range(sp_L["s"], sp_L["e"] + 1)])
            )
            before = [dict(s) for s in segs if s["start_m"] < m_jump - 1.5]
            if not before:
                b_open = float(user_base_bpm) if (user_base_bpm is not None and abs(B_L - float(user_base_bpm)) >= 0.5) else B_L
                before = [{"start_ms": t_L_tgt - m_jump * (240000.0 / b_open), "start_m": 0.0, "bpm": b_open}]
            else:
                if len(before) == 1 and abs(before[0]["bpm"] - B_L) < 0.5:
                    before[0]["start_ms"] = t_R_tgt - m_jump * mpm_L
            after = [dict(s) for s in segs if s["start_m"] > m_jump + 1.5]
            t_j_clk = before[-1]["start_ms"] + (m_jump - before[-1]["start_m"]) * (240000.0 / before[-1]["bpm"])
            new_jump = [{"start_ms": t_j_clk, "start_m": m_jump, "bpm": B_R}]
            if after:
                t_a_new = t_j_clk + (after[0]["start_m"] - m_jump) * mpm_R
                shift_a = t_a_new - after[0]["start_ms"]
                for s_a in after:
                    s_a["start_ms"] += shift_a
            segs = before + new_jump + after
            segs_modified = True
            ops_log.append(f"OP2_EMPTY_GAP(M{m_jump:.2f}:{B_L:.0f}->{B_R:.0f},err={t_R_r5 - t_R_tgt:+.1f}ms)")

    # OP 4: Barline-Proven Plateau BPM Correction (fixes subtle +-5 BPM modulations & LN-wall BPM drift,
    # e.g. 290->285->280 or 224->220 when barlines tightly agree across >=2..3 intervals and R5 drifted!)
    for pi_idx, sp in enumerate(spans):
        if not sp["is_plat"] or sp["dm_tot"] < 2.5:
            continue
        if not (sp["n_int"] >= 3 or (sp["n_int"] >= 2 and sp["dm_tot"] >= 6.0)):
            continue
        m_s = float(m_bar_abs[sp["s"]])
        m_e = float(m_bar_abs[sp["e"]])
        if m_s <= 0.5:
            continue
        b_med_raw = float(np.median(sp["bpms"]))
        b_bar = float(round(b_med_raw)) if abs(b_med_raw - round(b_med_raw)) <= 0.45 else round(b_med_raw, 2)
        if not (15.0 <= b_bar <= 640.0):
            continue
        n_tight_b = sum(1 for bv in sp["bpms"] if abs(bv - b_bar) / max(1.0, b_bar) <= 0.008)
        if n_tight_b < max(2, len(sp["bpms"]) - 1):
            continue
        t_s_b = float(t_bar[sp["s"]])
        t_e_b = float(t_bar[sp["e"]])
        b_r5_samples = [_t2m(segs, float(tq))[1] for tq in np.linspace(t_s_b + 100.0, t_e_b - 100.0, 7)]
        b_r5 = float(np.median(b_r5_samples))
        if abs(b_r5 - b_bar) < 2.0:
            continue
        sp_nts = [float(n["time_ms"]) for n in notes if (t_s_b - 30.0) <= float(n["time_ms"]) <= (t_e_b + 30.0)]
        if len(sp_nts) < 6:
            continue
        mpm_b = 240000.0 / b_bar
        t_s_tgt = float(
            np.median([t_bar[k] - (m_bar_abs[k] - m_s) * mpm_b for k in range(sp["s"], sp["e"] + 1)])
        )
        e_bef_l, e_aft_l = [], []
        for nt in sp_nts:
            mb, bb = _t2m(segs, nt)
            mp_b = 240000.0 / max(1.0, bb)
            e16_b = abs((((mb * 16.0 + 0.5) % 1.0) - 0.5) * (mp_b / 16.0))
            e24_b = abs((((mb * 24.0 + 0.5) % 1.0) - 0.5) * (mp_b / 24.0))
            e_bef_l.append(min(e16_b, e24_b))
            ma = m_s + (nt - t_s_tgt) / mpm_b
            e16_a = abs((((ma * 16.0 + 0.5) % 1.0) - 0.5) * (mpm_b / 16.0))
            e24_a = abs((((ma * 24.0 + 0.5) % 1.0) - 0.5) * (mpm_b / 24.0))
            e_aft_l.append(min(e16_a, e24_a))
        med_bef, p90_bef = float(np.median(e_bef_l)), float(np.percentile(e_bef_l, 90))
        med_aft, p90_aft = float(np.median(e_aft_l)), float(np.percentile(e_aft_l, 90))
        if not (p90_aft <= 4.5 and p90_aft <= p90_bef - 1.5 and med_aft <= med_bef + 0.1):
            continue
        before = [dict(s) for s in segs if s["start_m"] < m_s - 0.30]
        if not before:
            continue
        t_s_clk = before[-1]["start_ms"] + (m_s - before[-1]["start_m"]) * (240000.0 / before[-1]["bpm"])
        if abs(t_s_clk - t_s_tgt) > 120.0:
            continue
        # Bridge the last 0.25m before `m_s` so the barline-proven plateau starts at exact `t_s_tgt` (0.0ms)
        # without shifting downstream `after` segments off their measured timestamps!
        pre_bridge: List[Dict[str, Any]] = []
        t_plat_start = t_s_clk
        if abs(t_s_clk - t_s_tgt) > 2.0 and (m_s - before[-1]["start_m"]) >= 0.50:
            b_ref_mid = 0.5 * (float(before[-1]["bpm"]) + float(b_bar))
            best_pre: Optional[Tuple[float, float, float, float]] = None
            for dm_pb in (0.25, 0.5, 1.0):
                if (m_s - dm_pb) < before[-1]["start_m"] + 0.25 - 1e-6:
                    continue
                m_br = m_s - dm_pb
                t_br = before[-1]["start_ms"] + (m_br - before[-1]["start_m"]) * (240000.0 / before[-1]["bpm"])
                if dm_pb > 0.25:
                    # Only widen beyond 0.25m if the extra span has no notes
                    if any((t_br + 10.0) < float(n["time_ms"]) < (t_s_tgt - 10.0) for n in notes):
                        continue
                dt_br = t_s_tgt - t_br
                if dt_br > 60.0:
                    b_br = round((dm_pb * 240000.0) / dt_br, 2)
                    if 15.0 <= b_br <= 640.0:
                        score_pb = abs(b_br - b_ref_mid)
                        if best_pre is None or score_pb < best_pre[0]:
                            best_pre = (score_pb, m_br, t_br, b_br)
            if best_pre is not None:
                _, m_br, t_br, b_br = best_pre
                pre_bridge.append({"start_ms": t_br, "start_m": m_br, "bpm": b_br, "is_bridge": True})
                t_plat_start = t_br + ((m_s - m_br) * 240000.0) / b_br
        is_last_sp = (sp["e"] == M - 1) or (pi_idx == len(spans) - 1)
        if is_last_sp:
            segs = before + pre_bridge + [{"start_ms": t_plat_start, "start_m": m_s, "bpm": b_bar}]
        else:
            t_e_clk = t_plat_start + (m_e - m_s) * mpm_b
            b_after = float(_t2m(segs, t_e_b + 400.0)[1])
            after = [dict(s) for s in segs if s["start_m"] > m_e + 0.05]
            new_mid = [
                {"start_ms": t_plat_start, "start_m": m_s, "bpm": b_bar},
                {"start_ms": t_e_clk, "start_m": m_e, "bpm": b_after},
            ]
            if after:
                # Re-anchor cleanly at `after[0]` without shifting downstream timestamps:
                # absorb any <=25ms clock mismatch over `[m_e, after[0]["start_m"]]` (or reject if large).
                t_a_exp = t_e_clk + (after[0]["start_m"] - m_e) * (240000.0 / b_after)
                if abs(t_a_exp - after[0]["start_ms"]) > 25.0:
                    continue
                dm_to_a = after[0]["start_m"] - m_e
                if dm_to_a >= 1.0 and abs(t_a_exp - after[0]["start_ms"]) > 1.5:
                    b_after_adj = round((dm_to_a * 240000.0) / max(60.0, after[0]["start_ms"] - t_e_clk), 2)
                    if abs(b_after_adj - b_after) <= 1.0:
                        new_mid[-1]["bpm"] = b_after_adj
            segs = before + pre_bridge + new_mid + after
        segs_modified = True
        ops_log.append(f"OP4_PLAT_BPM(M{m_s:.1f}..{m_e:.1f}:{b_r5:.1f}->{b_bar:.1f},p90 {p90_bef:.1f}->{p90_aft:.1f}ms)")

    if segs_modified:
        dedup_segs: List[Dict[str, Any]] = []
        for s in segs:
            if dedup_segs and abs(float(s["bpm"]) - float(dedup_segs[-1]["bpm"])) < 0.05:
                continue
            dedup_segs.append(s)
        segs = dedup_segs

    # OP 3: Barline-Verified Segment Phase Lock
    barline_local_drift = np.zeros(len(notes), dtype=np.float64)
    barline_locked_segs: set = set()
    for si, sc in enumerate(segs):
        t_s0 = float(sc["start_ms"])
        t_s1 = float(segs[si + 1]["start_ms"]) if (si + 1 < len(segs)) else 1e12
        in_bars = [k for k in range(M) if (t_s0 + 100.0) <= t_bar[k] <= (t_s1 - 100.0)]
        if not in_bars:
            continue
        mpm_s = 240000.0 / float(sc["bpm"])
        errs_s = []
        for k in in_bars:
            m_k_r5 = float(sc["start_m"]) + (t_bar[k] - t_s0) / mpm_s
            dm = ((m_k_r5 - m_bar_abs[k] + 0.5) % 1.0) - 0.5
            errs_s.append(dm * mpm_s)
        med_e = float(np.median(errs_s))
        if 4.5 <= abs(med_e) <= 45.0:
            s16 = mpm_s / 16.0
            s24 = mpm_s / 24.0
            lo_t = -1e12 if si == 0 else (t_s0 - 1e-3)
            seg_note_idx = [ni for ni, n in enumerate(notes) if lo_t <= float(n["time_ms"]) < (t_s1 - 1e-3)]
            if len(seg_note_idx) >= 4:
                ts_n = np.array([float(notes[ni]["time_ms"]) for ni in seg_note_idx], dtype=np.float64)
                m_bef = float(sc["start_m"]) + (ts_n - t_s0) / mpm_s
                m_aft = float(sc["start_m"]) + ((ts_n - med_e) - t_s0) / mpm_s
                e16_bef = float(np.median(np.abs((((m_bef * 16.0 + 0.5) % 1.0) - 0.5) * s16)))
                e24_bef = float(np.median(np.abs((((m_bef * 24.0 + 0.5) % 1.0) - 0.5) * s24)))
                # Center barline-measured `med_e` within +-5.0ms using the segment's own note residuals
                # (1..3 barlines can sit on one edge of a 144Hz-vs-60fps +-3.5ms capture beat).
                r16_aft = (((m_aft * 16.0 + 0.5) % 1.0) - 0.5) * s16
                r24_aft = (((m_aft * 24.0 + 0.5) % 1.0) - 0.5) * s24
                r_best = np.where(np.abs(r24_aft) < np.abs(r16_aft), r24_aft, r16_aft)
                near_r = r_best[np.abs(r_best) <= 9.0]
                d_lock_op3 = med_e
                if len(near_r) >= max(4, int(0.5 * len(seg_note_idx))):
                    d_ref = float(np.clip(np.mean(near_r), -5.0, 5.0))
                    d_lock_op3 = med_e + d_ref
                    m_aft = float(sc["start_m"]) + ((ts_n - d_lock_op3) - t_s0) / mpm_s
                e16_aft = float(np.median(np.abs((((m_aft * 16.0 + 0.5) % 1.0) - 0.5) * s16)))
                e24_aft = float(np.median(np.abs((((m_aft * 24.0 + 0.5) % 1.0) - 0.5) * s24)))
                e_before, e_after = (e24_bef, e24_aft) if (e24_aft < e16_aft) else (e16_bef, e16_aft)
                if e_after < e_before - 1.5 and e_after < min(e16_bef, e24_bef) - 1.0 and e_after <= 4.0:
                    for ni in seg_note_idx:
                        barline_local_drift[ni] = d_lock_op3
                    barline_locked_segs.add(si)
                    ops_log.append(f"OP3_SEGLOCK(S{si:02d} M{sc['start_m']:.2f}:{d_lock_op3:+.1f}ms)")

    if segs_modified:
        out_base_bpm = float(segs[0]["bpm"])
        out_offset = float(segs[0]["start_ms"])
        out_changes = [
            {
                "measure": round(float(s["start_m"]), 4),
                "bpm": round(float(s["bpm"]), 2),
                **({"is_bridge": True} if s.get("is_bridge") else {}),
                **({"is_ramp_step": True} if s.get("is_ramp_step") else {}),
            }
            for s in segs[1:]
        ]
    else:
        out_base_bpm = eff_bpm
        out_offset = eff_offset
        segs = soflan_segs
        out_changes = detected_bpm_changes

    return (
        True,
        M,
        out_base_bpm,
        out_offset,
        segs,
        out_changes,
        barline_local_drift,
        barline_locked_segs,
        ops_log,
    )


def _recover_corrupted_plateaus(
    pre_plateaus: List[Tuple[float, float, float]],
    parsed_notes: List[Dict[str, Any]],
    soflan_segs: List[Dict[str, Any]],
    barline_local_drift: np.ndarray,
    barline_locked_segs: set,
    ops_log: List[str],
    v_open: Optional[float] = None,
    base_bpm_ref: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray, set, bool]:
    """
    Fail-closed Independent Plateau Self-Recovery:
    If an extreme upstream gimmick (0-BPM Freeze/Stop, Warp, Blackout, or odd-meter jump)
    corrupts downstream timing so a sustained constant-speed plateau (>=2.0s, >=12 notes)
    suffers p90 > 5.0ms, independently estimate (bpm_indep, off_indep) from that plateau's
    OWN notes alone and hard-recover it to ~0.0ms via a boundary bridge — preventing
    cascading post-SOFLAN misdetections with 0% risk to already-clean plateaus.
    """
    if len(pre_plateaus) < 2 or len(parsed_notes) < 20 or not soflan_segs:
        return soflan_segs, [], barline_local_drift, barline_locked_segs, False

    segs = [dict(s) for s in soflan_segs]
    drift = barline_local_drift.copy()
    locked = set(barline_locked_segs)
    modified = False

    def _t2m_loc(s_list: List[Dict[str, Any]], t_ms: float) -> Tuple[float, float]:
        sc = s_list[0]
        for s_i in s_list:
            if t_ms >= s_i["start_ms"] - 1e-3:
                sc = s_i
            else:
                break
        return sc["start_m"] + (t_ms - sc["start_ms"]) / (240000.0 / sc["bpm"]), sc["bpm"]

    for p_idx in range(1, len(pre_plateaus)):
        ps_ms, pe_ms, _pv = pre_plateaus[p_idx]
        if (pe_ms - ps_ms) < 2000.0:
            continue
        p_idx_list = [
            i for i, n in enumerate(parsed_notes)
            if (ps_ms + 120.0) <= float(n["time_ms"]) <= (pe_ms - 120.0)
        ]
        if len(p_idx_list) < 12:
            continue

        # Never overwrite an existing genuine continuous ramp (short `is_ramp_step` micro-steps
        # with dm <= 1.55m, excluding long flat arrival plateaus) covering >=35% of this plateau.
        ramp_ov_ms = 0.0
        for s_i, s_seg in enumerate(segs):
            if not s_seg.get("is_ramp_step"):
                continue
            s0 = float(s_seg["start_ms"])
            s1 = float(segs[s_i + 1]["start_ms"]) if s_i + 1 < len(segs) else (pe_ms + 1000.0)
            dm_seg = (float(segs[s_i + 1]["start_m"]) - float(s_seg["start_m"])) if s_i + 1 < len(segs) else 99.0
            if dm_seg > 1.55:
                continue
            ov = min(s1, pe_ms) - max(s0, ps_ms)
            if ov > 0.0:
                ramp_ov_ms += ov
        if ramp_ov_ms >= 0.35 * max(1.0, pe_ms - ps_ms):
            continue

        # 1) Measure current 1/16|1/24 error under existing soflan_segs + drift
        cur_errs = []
        for ni in p_idx_list:
            tc = float(parsed_notes[ni]["time_ms"]) - float(drift[ni])
            ma, bb = _t2m_loc(segs, tc)
            mpm = 240000.0 / max(1.0, bb)
            e16 = abs((((ma * 16.0 + 0.5) % 1.0) - 0.5) * (mpm / 16.0))
            e24 = abs((((ma * 24.0 + 0.5) % 1.0) - 0.5) * (mpm / 24.0))
            cur_errs.append(min(e16, e24))
        p90_cur = float(np.percentile(cur_errs, 90))
        if p90_cur <= 5.0:
            continue

        # 2) Independently estimate (b_ind, off_ind) from THIS plateau's own notes alone,
        #    also scanning integer BPMs within +-7% of the physical XMOD velocity BPM
        #    `base_bpm_ref * (pv / v_open)` (which handles 1-frame integer scroll-speed bias
        #    like 15.69->16.00 px/f, sparse 3-beat LN walls with >800ms IOIs, and prevents
        #    triplet endings from aliasing to a 3/4 harmonic like 165 vs 220 BPM).
        p_notes_view = [parsed_notes[ni] for ni in p_idx_list]
        _, b_loc_ref = _t2m_loc(segs, 0.5 * (ps_ms + pe_ms))

        def _eval_cand_bpm(b_val: float) -> Tuple[float, float, float]:
            _, off_v = _estimate_bpm_and_offset(p_notes_view, user_bpm=b_val)
            mpm_v = 240000.0 / b_val
            errs_v = []
            for ni in p_idx_list:
                ma_v = (float(parsed_notes[ni]["time_ms"]) - off_v) / mpm_v
                e16_v = abs((((ma_v * 16.0 + 0.5) % 1.0) - 0.5) * (mpm_v / 16.0))
                e24_v = abs((((ma_v * 24.0 + 0.5) % 1.0) - 0.5) * (mpm_v / 24.0))
                errs_v.append(min(e16_v, e24_v))
            return off_v, float(np.median(errs_v)), float(np.percentile(errs_v, 90))

        # Count distinct chord onsets (>25ms apart) & span so short sparse plateaus cannot overfit
        p_ts_sorted = sorted(float(parsed_notes[ni]["time_ms"]) for ni in p_idx_list)
        n_uniq_ch = 0
        last_ch_t = -1e9
        for t_p in p_ts_sorted:
            if t_p - last_ch_t > 25.0:
                n_uniq_ch += 1
                last_ch_t = t_p
        p_span_ms = (p_ts_sorted[-1] - p_ts_sorted[0]) if len(p_ts_sorted) >= 2 else 0.0

        best_choice: Optional[Tuple[float, float, float, float, bool]] = None
        if (
            v_open is not None
            and base_bpm_ref is not None
            and v_open > 0.5
            and _pv > 0.5
            and n_uniq_ch >= 5
            and p_span_ms >= 1500.0
        ):
            bv_raw = float(base_bpm_ref) * (float(_pv) / float(v_open))
            bv_lo = max(15, int(math.floor(bv_raw * 0.93)))
            bv_hi = min(640, int(math.ceil(bv_raw * 1.07)))
            vel_best: Optional[Tuple[float, float, float, float]] = None
            for b_int in range(bv_lo, bv_hi + 1):
                b_c = float(b_int)
                off_c, med_c, p90_c = _eval_cand_bpm(b_c)
                if p90_c <= 3.0 and med_c <= 1.2 and p90_c <= 0.40 * p90_cur:
                    if vel_best is None or (p90_c < vel_best[3] - 0.15) or (
                        abs(p90_c - vel_best[3]) <= 0.15
                        and (med_c < vel_best[2] - 0.08 or (abs(med_c - vel_best[2]) <= 0.08 and abs(b_c - bv_raw) < abs(vel_best[0] - bv_raw)))
                    ):
                        vel_best = (b_c, off_c, med_c, p90_c)
            if vel_best is not None:
                best_choice = (vel_best[0], vel_best[1], vel_best[2], vel_best[3], True)

        if best_choice is None:
            b_est, _ = _estimate_bpm_and_offset(p_notes_view, user_bpm=None)
            b_est_q = float(round(b_est)) if abs(b_est - round(b_est)) <= 0.45 else round(float(b_est), 2)
            if 15.0 <= b_est_q <= 640.0:
                b_oct_ref = (
                    float(base_bpm_ref) * (float(_pv) / float(v_open))
                    if (v_open is not None and base_bpm_ref is not None and v_open > 0.5 and _pv > 0.5)
                    else b_loc_ref
                )
                prev_seg_b = None
                for s_i_pr in range(len(segs) - 1, -1, -1):
                    s_pr = segs[s_i_pr]
                    s_t0 = float(s_pr["start_ms"])
                    if s_t0 >= ps_ms - 80.0 or s_pr.get("is_bridge"):
                        continue
                    s_t1 = float(segs[s_i_pr + 1]["start_ms"]) if s_i_pr + 1 < len(segs) else ps_ms
                    if (s_t1 - s_t0) >= 1500.0:
                        prev_seg_b = float(s_pr["bpm"])
                        break
                prev_pv = 0.0
                for pk_pr in range(p_idx - 1, -1, -1):
                    if (pre_plateaus[pk_pr][1] - pre_plateaus[pk_pr][0]) >= 1500.0:
                        prev_pv = float(pre_plateaus[pk_pr][2])
                        break
                same_prev_half_octave = (
                    prev_seg_b is not None
                    and prev_pv > 0.5
                    and abs(b_est_q * 0.5 - prev_seg_b) / max(1.0, prev_seg_b) <= 0.02
                    and (float(_pv) / prev_pv) < 1.55
                )
                if (0.46 <= (b_est_q / max(1.0, b_loc_ref)) <= 0.54 or 0.42 <= (b_est_q / max(1.0, b_oct_ref)) <= 0.58) and (b_est_q * 2.0 <= 640.0):
                    b_est_q *= 2.0
                elif (
                    1.85 <= (b_est_q / max(1.0, b_loc_ref)) <= 2.15
                    or 1.72 <= (b_est_q / max(1.0, b_oct_ref)) <= 2.35
                    or same_prev_half_octave
                    or (
                        b_est_q / max(1.0, b_oct_ref) >= 1.50
                        and abs(b_est_q * 0.5 - b_oct_ref) < 0.45 * abs(b_est_q - b_oct_ref)
                    )
                ) and (b_est_q * 0.5 >= 15.0):
                    b_est_q *= 0.5
                off_c, med_c, p90_c = _eval_cand_bpm(b_est_q)
                if p90_c <= 2.8 and med_c <= 1.2 and p90_c <= 0.50 * p90_cur:
                    best_choice = (b_est_q, off_c, med_c, p90_c, False)

        if best_choice is None:
            continue
        b_ind, off_ind, med_ind, p90_ind, _ = best_choice
        mpm_ind = 240000.0 / b_ind
        beat_ind = mpm_ind * 0.25

        # 3) Splice self-healed plateau cleanly at the first beat >= ps_ms (bridging any arbitrary Freeze/Warp!)
        first_pt = float(parsed_notes[p_idx_list[0]]["time_ms"])
        k_beat = int(math.floor((first_pt - off_ind) / beat_ind + 0.05))
        t_start_new = off_ind + k_beat * beat_ind
        while t_start_new > first_pt + 2.0:
            t_start_new -= beat_ind
        before = [dict(s) for s in segs if s["start_ms"] < t_start_new - 80.0]
        if not before:
            continue
        prev_s = before[-1]
        m_at_t = prev_s["start_m"] + (t_start_new - prev_s["start_ms"]) / (240000.0 / prev_s["bpm"])
        m_start_4 = max(prev_s["start_m"] + 0.25, round(m_at_t * 4.0) / 4.0)
        t_prev_4 = prev_s["start_ms"] + (m_start_4 - prev_s["start_m"]) * (240000.0 / prev_s["bpm"])
        m_start_8 = max(prev_s["start_m"] + 0.125, round(m_at_t * 8.0) / 8.0)
        t_prev_8 = prev_s["start_ms"] + (m_start_8 - prev_s["start_m"]) * (240000.0 / prev_s["bpm"])
        if abs(t_start_new - t_prev_4) > 30.0 and abs(t_start_new - t_prev_8) < 20.0:
            m_start_new = m_start_8
            t_prev_at_m = t_prev_8
        else:
            m_start_new = m_start_4
            t_prev_at_m = t_prev_4

        bridge_segs: List[Dict[str, Any]] = []
        if abs(t_start_new - t_prev_at_m) > 1.5:
            # Choose bridge width (0.25m..2.0m) closest to neighboring BPMs so bridge BPM stays smooth!
            b_in_mid = 0.5 * (float(prev_s["bpm"]) + float(b_ind))
            best_in: Optional[Tuple[int, float, float, float, float, float]] = None
            for dm_br in (0.25, 0.5, 1.0, 1.5, 2.0):
                if m_start_new - dm_br >= prev_s["start_m"] - 1e-6:
                    m_br = m_start_new - dm_br
                    t_br = prev_s["start_ms"] + (m_br - prev_s["start_m"]) * (240000.0 / prev_s["bpm"])
                    dt_br = t_start_new - t_br
                    if dt_br > 40.0:
                        b_br = round((dm_br * 240000.0) / dt_br, 2)
                        if 15.0 <= b_br <= 680.0:
                            has_n_in = 1 if (dm_br > 0.25 and any((t_br + 10.0) < float(n["time_ms"]) < (t_start_new - 10.0) for n in parsed_notes)) else 0
                            cand_in = (has_n_in, abs(b_br - b_in_mid), dm_br, m_br, t_br, b_br)
                            if best_in is None or cand_in[:2] < best_in[:2]:
                                best_in = cand_in
            if best_in is None:
                continue
            _, _, dm_br, m_br, t_br, b_br = best_in
            if m_br <= prev_s["start_m"] + 1e-4:
                before[-1]["bpm"] = b_br
                before[-1]["is_bridge"] = True
            else:
                bridge_segs = [{"start_ms": t_br, "start_m": m_br, "bpm": b_br, "is_bridge": True}]
            t_start_new = t_br + (dm_br * 240000.0) / b_br

        last_pt_rec = float(parsed_notes[p_idx_list[-1]]["time_ms"])
        after_orig_idxs = [
            si for si, s in enumerate(segs)
            if s["start_ms"] > pe_ms - 80.0
            or (
                s["start_ms"] > max(t_start_new + 400.0, last_pt_rec - 15.0)
                and (float(segs[si + 1]["start_ms"]) if si + 1 < len(segs) else 1e12) > pe_ms + 300.0
            )
        ]
        after = [dict(segs[si]) for si in after_orig_idxs]
        exit_bridge: List[Dict[str, Any]] = []
        # Prefer preserving downstream barline-aligned `start_m` via a smooth exit bridge (zero shift
        # to downstream measure numbers & barline SLAM!), falling back to `dm_shift_a` only on large warps.
        if after:
            last_pt = float(parsed_notes[p_idx_list[-1]]["time_ms"])
            m_last_pt = m_start_new + (last_pt - t_start_new) / mpm_ind
            m_after_0 = m_start_new + (after[0]["start_ms"] - t_start_new) / mpm_ind
            exit_bridged = False
            if abs(m_after_0 - after[0]["start_m"]) <= 0.45:
                t_pred_a0 = t_start_new + (after[0]["start_m"] - m_start_new) * mpm_ind
                if abs(t_pred_a0 - after[0]["start_ms"]) <= 1.5:
                    exit_bridged = True
                else:
                    b_out_mid = 0.5 * (float(b_ind) + float(after[0]["bpm"]))
                    best_out: Optional[Tuple[float, float, float, float]] = None
                    for dm_eb in (0.25, 0.5, 1.0, 1.5, 2.0):
                        m_eb = after[0]["start_m"] - dm_eb
                        if m_eb >= max(m_start_new + 0.25, m_last_pt + 0.05):
                            t_eb = t_start_new + (m_eb - m_start_new) * mpm_ind
                            dt_eb = after[0]["start_ms"] - t_eb
                            if dt_eb > 40.0:
                                b_eb = round((dm_eb * 240000.0) / dt_eb, 2)
                                if 15.0 <= b_eb <= 680.0:
                                    b_hi_lim = 1.30 * max(float(b_ind), float(after[0]["bpm"]))
                                    b_lo_lim = 0.75 * min(float(b_ind), float(after[0]["bpm"]))
                                    if b_lo_lim <= b_eb <= b_hi_lim:
                                        sc_out = abs(b_eb - b_out_mid)
                                        if best_out is None or sc_out < best_out[0]:
                                            best_out = (sc_out, m_eb, t_eb, b_eb)
                    if best_out is not None:
                        _, m_eb, t_eb, b_eb = best_out
                        exit_bridge = [{"start_ms": t_eb, "start_m": round(m_eb, 4), "bpm": b_eb, "is_bridge": True}]
                        exit_bridged = True
            if not exit_bridged:
                m_after_4 = max(m_start_new + 0.25, round(m_after_0 * 4.0) / 4.0)
                m_after_8 = max(m_start_new + 0.125, round(m_after_0 * 8.0) / 8.0)
                m_after_q = m_after_8 if (abs(m_after_0 - m_after_4) > 0.08 and abs(m_after_0 - m_after_8) < 0.04) else m_after_4
                dm_shift_a = m_after_q - after[0]["start_m"]
                for s_a in after:
                    s_a["start_m"] = round(s_a["start_m"] + dm_shift_a, 4)

        new_mid = [{"start_ms": t_start_new, "start_m": m_start_new, "bpm": b_ind}] + exit_bridge
        new_after_start = len(before) + len(bridge_segs) + len(new_mid)
        old_after_start = after_orig_idxs[0] if after_orig_idxs else len(segs)
        new_locked: set = set()
        for lk_i in locked:
            if lk_i < len(before) - 1:
                new_locked.add(lk_i)
            elif lk_i >= old_after_start:
                new_locked.add(lk_i + (new_after_start - old_after_start))
        new_locked.add(len(before) + len(bridge_segs))
        locked = new_locked

        segs = before + bridge_segs + new_mid + after
        for ni in p_idx_list:
            drift[ni] = 0.0
        modified = True
        ops_log.append(f"OP5_INDEP_RECOVER(P{p_idx} M{m_start_new:.2f}:{b_ind:.1f}BPM,p90 {p90_cur:.1f}->{p90_ind:.1f}ms)")

    if not modified:
        return soflan_segs, [], barline_local_drift, barline_locked_segs, False

    dedup: List[Dict[str, Any]] = []
    for s in segs:
        if dedup and abs(float(s["bpm"]) - float(dedup[-1]["bpm"])) < 0.05:
            continue
        dedup.append(s)
    out_changes = [
        {
            "measure": round(float(s["start_m"]), 4),
            "bpm": round(float(s["bpm"]), 2),
            **({"is_bridge": True} if s.get("is_bridge") else {}),
            **({"is_ramp_step": True} if s.get("is_ramp_step") else {}),
        }
        for s in dedup[1:]
    ]
    return dedup, out_changes, drift, locked, True


def _finalize_ramp_groups(
    base_bpm: float,
    bpm_changes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group genuine continuous ramp micro-steps (`is_ramp_step=True`) into clean visual ranges.

    Preserves every entry's exact (`measure`, `bpm`) so timing/clap/metronome reconstruction is
    bit-for-bit identical (0.00ms change). Only runs emitted as continuous ramps by R5 / OP1_RAMP
    are grouped; discrete/short-interval step changes never carry `is_ramp_step` and remain
    independent single-line markers.
    """
    if not bpm_changes:
        return []
    items = [dict(bc) for bc in sorted(bpm_changes, key=lambda x: float(x.get("measure", 0.0)))]
    n = len(items)
    cur_bpm = float(base_bpm)
    rid = 0
    i = 0
    while i < n:
        it = items[i]
        if not it.get("is_ramp_step"):
            if not it.get("is_bridge"):
                cur_bpm = float(it.get("bpm", cur_bpm))
            i += 1
            continue

        from_bpm = cur_bpm
        # Collect contiguous `is_ramp_step` entries (max 1.5m internal gap)
        j = i
        while j + 1 < n:
            nxt = items[j + 1]
            gap_m = float(nxt["measure"]) - float(items[j]["measure"])
            if nxt.get("is_ramp_step") and gap_m <= 1.55:
                j += 1
            elif (
                nxt.get("is_bridge")
                and j + 2 < n
                and items[j + 2].get("is_ramp_step")
                and (float(items[j + 2]["measure"]) - float(items[j]["measure"])) <= 1.55
            ):
                j += 2
            else:
                break

        # Check whether a non-ramp arrival plateau immediately follows `j` (optionally across 1 bridge)
        cand_arr = j + 1
        if (
            cand_arr < n
            and items[cand_arr].get("is_bridge")
            and cand_arr + 1 < n
            and not items[cand_arr + 1].get("is_bridge")
            and not items[cand_arr + 1].get("is_ramp_step")
            and (float(items[cand_arr + 1]["measure"]) - float(items[j]["measure"])) <= 1.05
        ):
            cand_arr += 1

        use_external = (
            cand_arr < n
            and not items[cand_arr].get("is_bridge")
            and not items[cand_arr].get("is_ramp_step")
            and (float(items[cand_arr]["measure"]) - float(items[j]["measure"])) <= 1.05
        )

        if use_external:
            arr_idx = cand_arr
            step_idxs = list(range(i, arr_idx))
        else:
            # Self-terminated ramp (e.g., last R5 segment already landed on the target plateau BPM)
            arr_idx = j
            step_idxs = list(range(i, j))

        n_ramp_steps = sum(1 for k in step_idxs if items[k].get("is_ramp_step"))
        start_m = float(items[i]["measure"])
        end_m = float(items[arr_idx]["measure"])
        to_bpm = float(items[arr_idx]["bpm"])

        if n_ramp_steps >= 2 and (end_m - start_m) >= 0.5 - 1e-4 and abs(to_bpm - from_bpm) >= 4.0:
            rid += 1
            for k in step_idxs:
                items[k]["ramp_id"] = rid
            items[arr_idx].pop("is_ramp_step", None)
            items[arr_idx]["ramp_id"] = rid
            items[arr_idx]["ramp_start_measure"] = round(start_m, 4)
            items[arr_idx]["ramp_from_bpm"] = round(from_bpm, 2)
            cur_bpm = to_bpm
            i = arr_idx + 1
        else:
            # Too short or negligible net shift -> keep every step visible individually (fail conservative)
            for k in range(i, j + 1):
                items[k].pop("is_ramp_step", None)
            if not items[j].get("is_bridge"):
                cur_bpm = float(items[j]["bpm"])
            i = j + 1

    return items


def _enforce_continuous_soflan_clock(
    soflan_segs: List[Dict[str, Any]],
    parsed_notes: List[Dict[str, Any]],
    barline_locked_segs: set,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set, bool]:
    """
    Enforce strict running-clock continuity across every segment in `soflan_segs` so that
    reconstructing timestamps from `(base_bpm, offset_ms, bpm_changes)` in the web UI,
    metronome, and video exporter matches `soflan_segs[i]['start_ms']` to < 0.05ms.
    Eliminates post-SOFLAN clap-vs-metronome and CMOD/XMOD grid desyncs.
    """
    if len(soflan_segs) <= 1:
        return soflan_segs, [], barline_locked_segs, False

    raw = [dict(s) for s in soflan_segs]
    out: List[Dict[str, Any]] = [raw[0]]
    new_locked: set = set([0] if 0 in barline_locked_segs else [])
    modified = False

    i = 1
    while i < len(raw):
        cur = raw[i]
        prev = out[-1]
        mpm_prev = 240000.0 / max(1.0, float(prev["bpm"]))
        dm = float(cur["start_m"]) - float(prev["start_m"])
        if dm <= 1e-6:
            # Coincident measure boundary: keep latest BPM without creating zero-width segment
            out[-1] = dict(cur)
            out[-1]["start_m"] = prev["start_m"]
            out[-1]["start_ms"] = prev["start_ms"]
            if i in barline_locked_segs:
                new_locked.add(len(out) - 1)
            modified = True
            i += 1
            continue

        t_pred = float(prev["start_ms"]) + dm * mpm_prev
        err_ms = float(cur["start_ms"]) - t_pred
        if abs(err_ms) <= 1.5:
            cur["start_ms"] = t_pred
            if i in barline_locked_segs:
                new_locked.add(len(out))
            out.append(cur)
            i += 1
            continue

        modified = True
        # 1) First check whether shifting `cur` and downstream segments by an exact 1/4 or 1/8 measure
        #    restores clock continuity with zero bridge needed (e.g. Stolen Memory +153.7ms == +0.125m!).
        m_exact = float(prev["start_m"]) + (float(cur["start_ms"]) - float(prev["start_ms"])) / mpm_prev
        snapped = False
        for q_div in (4.0, 8.0):
            m_sn = max(float(prev["start_m"]) + (1.0 / q_div), round(m_exact * q_div) / q_div)
            t_sn = float(prev["start_ms"]) + (m_sn - float(prev["start_m"])) * mpm_prev
            if abs(t_sn - float(cur["start_ms"])) <= 6.0:
                dm_sh = m_sn - float(cur["start_m"])
                for k_d in range(i, len(raw)):
                    raw[k_d]["start_m"] = round(float(raw[k_d]["start_m"]) + dm_sh, 4)
                err_ms = float(cur["start_ms"]) - t_sn
                t_pred = t_sn
                snapped = True
                break

        if snapped and abs(err_ms) <= 2.5:
            cur["start_ms"] = t_pred
            if i in barline_locked_segs:
                new_locked.add(len(out))
            out.append(cur)
            i += 1
            continue

        # 2) Absorb remaining discontinuity via the smoothest empty-gap (or widest) internal bridge
        #    ending at `cur["start_m"]`, keeping bridge BPM as close as possible to neighboring BPMs.
        b_mid = 0.5 * (float(prev["bpm"]) + float(cur["bpm"]))
        best_br: Optional[Tuple[int, float, float, float, float, float]] = None
        for dm_br in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            m_br = float(cur["start_m"]) - dm_br
            if m_br < float(prev["start_m"]) - 1e-6:
                continue
            t_br = float(prev["start_ms"]) + (m_br - float(prev["start_m"])) * mpm_prev
            dt_br = float(cur["start_ms"]) - t_br
            if dt_br <= 45.0:
                continue
            b_br = round((dm_br * 240000.0) / dt_br, 2)
            if not (15.0 <= b_br <= 680.0):
                continue
            n_in = sum(1 for rn in parsed_notes if (t_br + 12.0) < float(rn["time_ms"]) < (float(cur["start_ms"]) - 12.0))
            cand = (n_in, abs(b_br - b_mid), dm_br, m_br, t_br, b_br)
            if best_br is None or cand[:2] < best_br[:2]:
                best_br = cand

        if best_br is not None:
            _, _, dm_br, m_br, t_br, b_br = best_br
            if m_br <= float(prev["start_m"]) + 1e-4:
                out[-1]["bpm"] = b_br
                if len(out) > 1:
                    out[-1]["is_bridge"] = True
                cur["start_ms"] = float(out[-1]["start_ms"]) + (float(cur["start_m"]) - float(out[-1]["start_m"])) * (240000.0 / b_br)
            else:
                out.append({"start_ms": t_br, "start_m": round(m_br, 4), "bpm": b_br, "is_bridge": True})
                cur["start_ms"] = t_br + (dm_br * 240000.0) / b_br
        else:
            cur["start_ms"] = t_pred

        if i in barline_locked_segs:
            new_locked.add(len(out))
        out.append(cur)
        i += 1

    if not modified:
        return soflan_segs, [], barline_locked_segs, False

    out_changes = [
        {
            "measure": round(float(s["start_m"]), 4),
            "bpm": round(float(s["bpm"]), 2),
            **({"is_bridge": True} if s.get("is_bridge") else {}),
            **({"is_ramp_step": True} if s.get("is_ramp_step") else {}),
        }
        for s in out[1:]
    ]
    return out, out_changes, new_locked, True


def _collapse_micro_transition_steps(
    soflan_segs: List[Dict[str, Any]],
    parsed_notes: List[Dict[str, Any]],
    barline_locked_segs: set,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set, bool]:
    """
    Collapse isolated <=0.55-measure monotonic micro-transition chips wedged between two
    long flat plateaus (>=1.55m each) into a single duration-conserving step boundary.
    Never touches real continuous ramps (whose adjacent steps are <=1.55m apart), bridges,
    or non-monotonic dips/peaks, and fails closed if local note residuals would degrade.
    """
    if len(soflan_segs) < 3:
        return soflan_segs, [], barline_locked_segs, False

    segs = [dict(s) for s in soflan_segs]
    locked = set(barline_locked_segs)
    modified = False

    def _local_note_err(t_lo: float, t_hi: float, s_a: Dict[str, Any], s_b: Optional[Dict[str, Any]], s_c: Optional[Dict[str, Any]]) -> Tuple[float, float]:
        sub_segs = [s for s in (s_a, s_b, s_c) if s is not None]
        errs = []
        for rn in parsed_notes:
            tn = float(rn["time_ms"])
            if not (t_lo <= tn <= t_hi):
                continue
            ch = sub_segs[0]
            for ss in sub_segs:
                if tn >= float(ss["start_ms"]) - 1e-3:
                    ch = ss
                else:
                    break
            mpm = 240000.0 / max(1.0, float(ch["bpm"]))
            ma = float(ch["start_m"]) + (tn - float(ch["start_ms"])) / mpm
            e16 = abs((((ma * 16.0 + 0.5) % 1.0) - 0.5) * (mpm / 16.0))
            e24 = abs((((ma * 24.0 + 0.5) % 1.0) - 0.5) * (mpm / 24.0))
            errs.append(min(e16, e24))
        if not errs:
            return 0.0, 0.0
        return float(np.percentile(errs, 90)), float(np.max(errs))

    i = 1
    while i < len(segs) - 1:
        sL = segs[i - 1]
        sC = segs[i]
        sR = segs[i + 1]
        if sL.get("is_bridge") or sC.get("is_bridge") or sR.get("is_bridge"):
            i += 1
            continue
        mL, m0, m1 = float(sL["start_m"]), float(sC["start_m"]), float(sR["start_m"])
        dmL = m0 - mL
        dmC = m1 - m0
        dmR = (float(segs[i + 2]["start_m"]) - m1) if (i + 2 < len(segs)) else 99.0
        # Require BOTH neighbors to be sustained flat plateaus (>1.55m, so never inside a real ramp!)
        # and the middle segment to be a tiny <=0.55m monotonic transition chip.
        if dmL < 1.55 or dmR < 1.55 or dmC <= 1e-4 or dmC > 0.55:
            i += 1
            continue
        bL, bC, bR = float(sL["bpm"]), float(sC["bpm"]), float(sR["bpm"])
        if abs(bR - bL) < 3.0 or not (min(bL, bR) + 0.1 < bC < max(bL, bR) - 0.1):
            i += 1
            continue

        tL, t0, t1 = float(sL["start_ms"]), float(sC["start_ms"]), float(sR["start_ms"])
        s_L = 240000.0 / bL
        s_C = 240000.0 / bC
        s_R = 240000.0 / bR
        a_exact = dmC * (s_C - s_R) / (s_L - s_R)
        m_exact = m0 + a_exact
        # Snap split boundary inside [m0, m1] to nearest 1/8-measure (preferring 1/4-measure if close)
        q4 = min(m1, max(m0, round(m_exact * 4.0) / 4.0))
        q8 = min(m1, max(m0, round(m_exact * 8.0) / 8.0))
        m_q = q4 if abs(m_exact - q4) <= 0.025 else q8
        dt_new = (m_q - m0) * s_L + (m1 - m_q) * s_R
        dt_old = t1 - t0
        if abs(dt_new - dt_old) > 4.0:
            i += 1
            continue

        dmL_new = m_q - mL
        t_split_tgt = t1 - (m1 - m_q) * s_R
        dtL_new = t_split_tgt - tL
        if dmL_new < 1.0 or dtL_new <= 60.0:
            i += 1
            continue
        bL_new = round((dmL_new * 240000.0) / dtL_new, 2)
        if abs(bL_new - bL) > 0.6 or not (15.0 <= bL_new <= 680.0):
            i += 1
            continue
        t_split_act = tL + dmL_new * (240000.0 / bL_new)
        t1_pred = t_split_act + (m1 - m_q) * s_R
        if abs(t1_pred - t1) > 0.5:
            i += 1
            continue

        sL_new = {**sL, "bpm": bL_new}
        sR_new = {**sR, "start_m": round(m_q, 4), "start_ms": t_split_act}
        p90_b, max_b = _local_note_err(tL - 10.0, t1 + 15.0, sL, sC, sR)
        p90_a, max_a = _local_note_err(tL - 10.0, t1 + 15.0, sL_new, sR_new, None)
        if p90_a > max(4.0, p90_b + 1.0) or max_a > max(8.5, max_b + 2.5):
            i += 1
            continue

        segs[i - 1] = sL_new
        segs[i + 1] = sR_new
        segs.pop(i)
        locked = {idx if idx < i else idx - 1 for idx in locked if idx != i}
        modified = True
        # Stay at current `i` to inspect next segment cleanly

    if not modified:
        return soflan_segs, [], barline_locked_segs, False

    out_changes = [
        {
            "measure": round(float(s["start_m"]), 4),
            "bpm": round(float(s["bpm"]), 2),
            **({"is_bridge": True} if s.get("is_bridge") else {}),
            **({"is_ramp_step": True} if s.get("is_ramp_step") else {}),
        }
        for s in segs[1:]
    ]
    return segs, out_changes, locked, True


def extract_chart_from_video(
    video_path: Path,
    mode: str = "4B",
    roi: Optional[Dict[str, float]] = None,
    base_bpm: Optional[float] = None,
    detect_side: bool = True,
    detect_trigger: bool = True,
    max_subdivision: int = 64,
    quantize_to_bpm: bool = True,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extract notes (main taps, long notes, SL/SR sides, 8B TL/TR triggers) directly from
    a gameplay recording using FFmpeg ROI streaming + Space-Time Kymograph velocity tracking.
    """
    mode = mode.upper()
    if mode not in ("4B", "5B", "6B", "8B"):
        mode = "4B"
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}[mode]

    if roi is None:
        probe = auto_detect_gear_roi(video_path, mode=mode)
        roi = probe["roi"]
        info = probe
    else:
        info = _get_video_info(video_path)

    w_vid, h_vid = int(info.get("width", 0)), int(info.get("height", 0))
    if w_vid < 80 or h_vid < 80:
        raise ValueError("영상 트랙이 없거나 해상도가 너무 작습니다.")
    src_fps = float(info["fps"]) if info.get("fps") else 60.0
    # Normalize high-fps OBS recordings (e.g. 120/144fps capture of a 60Hz game) to exact 60fps CFR
    # and pin ALL streams (including VFR MP4s & NTSC 59.94) to strict CFR via `-vf fps=<fps>`.
    if src_fps > 65.0:
        if abs(src_fps - (120000.0 / 1001.0)) <= 0.04:
            fps, pipe_fps_str = 60000.0 / 1001.0, "60000/1001"
        else:
            fps, pipe_fps_str = 60.0, "60"
    else:
        fps, pipe_fps_str = _snap_nominal_fps(src_fps)
    required_roi = ("x0", "x1", "y0", "y_judge")
    if not isinstance(roi, dict) or any(k not in roi for k in required_roi):
        raise ValueError("ROI에 필수 좌표(x0, x1, y0, y_judge)가 모두 포함되어야 합니다.")
    try:
        rx0 = float(roi["x0"])
        rx1 = float(roi["x1"])
        ry0 = float(roi["y0"])
        ryj = float(roi["y_judge"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"ROI 좌표가 유효한 숫자가 아닙니다: {exc}") from exc
    if not all(math.isfinite(v) for v in (rx0, rx1, ry0, ryj)):
        raise ValueError("ROI 좌표에 유한하지 않은 값(NaN/Inf)이 포함되어 있습니다.")
    if rx1 <= rx0 + 20.0 or ryj <= ry0 + 40.0:
        raise ValueError("ROI 영역이 너무 작거나 시작/끝 좌표가 뒤집혀 있습니다.")
    x0 = max(0, min(w_vid - 40, int(round(rx0))))
    x1 = max(x0 + 40, min(w_vid, int(round(rx1))))
    y0 = max(0, min(h_vid - 80, int(round(ry0))))
    y_judge_px = max(y0 + 80, min(h_vid - 2, int(round(ryj))))

    cw = x1 - x0
    # Crop slightly past y_judge so notes crossing the judgment line stay cleanly visible
    y_crop_end = min(h_vid, y_judge_px + max(8, int(round((y_judge_px - y0) * 0.02))))
    ch = y_crop_end - y0
    y_judge_rel = float(y_judge_px - y0)

    # Target downsampled ROI height ~520..600px (2x speed & noise smoothing with ~0.4ms precision)
    scale_y = max(1.0, ch / 560.0)
    scale_x = max(1.0, cw / 360.0)
    ch_ds = max(160, int(round(ch / scale_y)))
    cw_ds = max(80, int(round(cw / scale_x)))
    y_judge_ds = y_judge_rel * (ch_ds / float(ch))

    # Compute main lane inner X slices, 3 horizontal sub-strips (strictly inside [0.18..0.82] so hollow/pulsing
    # circular rings & narrow-core neon pill skins keep full contrast without any adjacent-lane keybeam bleed),
    # and inter-lane gap slices (in downsampled cw_ds coordinates).
    lane_w_ds = cw_ds / float(main_count)
    lane_slices: List[Tuple[str, int, int]] = []
    lane_sub_slices: List[Tuple[str, int, int, int]] = []
    for i in range(main_count):
        k_ln = str(i + 1)
        ax = int(round((i + 0.18) * lane_w_ds))
        bx = max(ax + 2, int(round((i + 0.82) * lane_w_ds)))
        lane_slices.append((k_ln, ax, bx))
        s0 = ax
        s1 = max(s0 + 1, int(round((i + 0.40) * lane_w_ds)))
        s2 = max(s1 + 1, int(round((i + 0.60) * lane_w_ds)))
        s3 = max(s2 + 1, bx)
        lane_sub_slices.append((k_ln, 0, s0, s1))
        lane_sub_slices.append((k_ln, 1, s1, s2))
        lane_sub_slices.append((k_ln, 2, s2, s3))

    # Inter-lane gap slices cleanly isolate half-width Side (SL/SR) & 8B Trigger (TL/TR) notes!
    # Keep gap probe very narrow (center ~3px of the inter-lane gap) so it never touches adjacent main lanes.
    # For 8B (6 main lanes), also probe the inner gap (L2|L3 for TL, L4|L5 for TR) so a simultaneous
    # white tap on L1/L6 never masks the trigger head!
    gap_slices: List[Tuple[str, int, int]] = []
    lx_div = int(round(1.0 * lane_w_ds))
    gw = max(1, int(round(lane_w_ds * 0.018)))
    gap_slices.append(("L", max(0, lx_div - gw), min(cw_ds, lx_div + gw + 1)))
    rx_div = int(round((main_count - 1.0) * lane_w_ds))
    gap_slices.append(("R", max(0, rx_div - gw), min(cw_ds, rx_div + gw + 1)))
    if mode in ("6B", "8B"):
        lx2_div = int(round(2.0 * lane_w_ds))
        rx2_div = int(round((main_count - 2.0) * lane_w_ds))
        gap_slices.append(("L2", max(0, lx2_div - gw), min(cw_ds, lx2_div + gw + 1)))
        gap_slices.append(("R2", max(0, rx2_div - gw), min(cw_ds, rx2_div + gw + 1)))
    if mode == "5B":
        # In 5B, SL covers lanes 1, 2, and the LEFT half of Lane 3; SR covers the RIGHT half of Lane 3, 4, 5.
        # Probing Lane 3's left/right halves separately prevents half-covered SL/SR side tracks from
        # bleeding into Lane 3 as fake long notes while still catching real Lane 3 notes over SL/SR!
        c3l_a = int(round(2.14 * lane_w_ds))
        c3l_b = max(c3l_a + 2, int(round(2.42 * lane_w_ds)))
        c3r_a = int(round(2.58 * lane_w_ds))
        c3r_b = max(c3r_a + 2, int(round(2.86 * lane_w_ds)))
        gap_slices.append(("C3L", c3l_a, min(cw_ds, c3l_b)))
        gap_slices.append(("C3R", c3r_a, min(cw_ds, c3r_b)))
    if mode == "4B":
        # Narrow center-gap slice (L2|L3) boosts 4B horizontal barline visibility across dense chords
        # (~0.05s overhead; ignored by side/trigger extraction).
        mx_div = int(round(2.0 * lane_w_ds))
        gap_slices.append(("M", max(0, mx_div - gw), min(cw_ds, mx_div + gw + 1)))

    # Stream cropped & scaled frames directly from bundled FFmpeg.
    # Insert `fps={pipe_fps_str},` ONLY when normalizing high-fps (>65fps) or VFR (skipped/dropped frames)
    # so clean CFR streams (e.g. 1k-tbn VP9/MP4) decode 1:1 with zero PTS-boundary resampling jitter.
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    need_cfr_filter = (src_fps > 65.0) or bool(info.get("is_vfr", False))
    vf_chain = f"crop={cw}:{ch}:{x0}:{y0},scale={cw_ds}:{ch_ds}:flags=area"
    if need_cfr_filter:
        vf_chain = f"fps={pipe_fps_str}," + vf_chain
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(video_path),
        "-vf", vf_chain,
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    batch_frames = 64
    frame_bytes = cw_ds * ch_ds * 3
    batch_bytes = frame_bytes * batch_frames
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=batch_bytes)

    kymo_main: Dict[str, List[np.ndarray]] = {k: [] for k, _, _ in lane_slices}
    kymo_sub: Dict[Tuple[str, int], List[np.ndarray]] = {(k, si): [] for k, si, _, _ in lane_sub_slices}
    kymo_gap: Dict[str, List[np.ndarray]] = {k: [] for k, _, _ in gap_slices}
    assert proc.stdout is not None
    try:
        rem = b""
        while True:
            chunk = proc.stdout.read(batch_bytes)
            if not chunk:
                break
            buf = (rem + chunk) if rem else chunk
            n_full = len(buf) // frame_bytes
            if n_full == 0:
                rem = buf
                continue
            use_len = n_full * frame_bytes
            rem = buf[use_len:]
            # OpenCV C++ SIMD cv2.reduce(REDUCE_AVG, CV_32F) is ~3x faster than NumPy mean(axis=1)
            # and bit-identical to exact float32 horizontal averaging across every lane & gap slice.
            fr_2d = np.frombuffer(buf, dtype=np.uint8, count=use_len).reshape(n_full * ch_ds, cw_ds, 3)
            for k, ax, bx in lane_slices:
                kymo_main[k].append(cv2.reduce(fr_2d[:, ax:bx, :], 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F).reshape(n_full, ch_ds, 3))
            for k, si, ax, bx in lane_sub_slices:
                kymo_sub[(k, si)].append(cv2.reduce(fr_2d[:, ax:bx, :], 1, cv2.REDUCE_AVG).reshape(n_full, ch_ds, 3))
            for k, ax, bx in gap_slices:
                kymo_gap[k].append(cv2.reduce(fr_2d[:, ax:bx, :], 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F).reshape(n_full, ch_ds, 3))
    finally:
        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()

    if not kymo_main["1"]:
        raise ValueError("영상에서 충분한 프레임을 읽지 못했습니다.")

    lanes_arr = {k: np.concatenate(v, axis=0) for k, v in kymo_main.items()}
    lanes_sub_arr = {ks: np.concatenate(v, axis=0) for ks, v in kymo_sub.items()}
    gaps_arr = {k: np.concatenate(v, axis=0) for k, v in kymo_gap.items()}
    del kymo_main, kymo_sub, kymo_gap
    T = int(lanes_arr["1"].shape[0])
    if T < 10:
        raise ValueError("영상에서 충분한 프레임을 읽지 못했습니다.")
    Y = ch_ds

    # 1. Detect pixel-duplicate frames (common in 30fps Windows Snipping Tool recordings)
    is_dup = np.zeros(T, dtype=bool)
    lane_keys = [str(i + 1) for i in range(main_count)]
    if T > 1:
        max_diff = np.zeros(T - 1, dtype=np.float32)
        for k in lane_keys:
            d_k = np.abs(np.diff(lanes_arr[k], axis=0)).max(axis=(1, 2))
            np.maximum(max_diff, d_k, out=max_diff)
        is_dup[1:] = max_diff < 4.0
    unique_ts = np.where(~is_dup)[0]
    if len(unique_ts) < 8:
        unique_ts = np.arange(T)

    # 2. Two-pass outlier-robust temporal median background subtraction + Automatic Gameplay Window (Intro/Outro Trim!)
    bg_cand_idx = unique_ts[int(len(unique_ts) * 0.10) : max(1, int(len(unique_ts) * 0.80)) : max(1, len(unique_ts) // 80)]
    if len(bg_cand_idx) < 5:
        bg_cand_idx = unique_ts[:: max(1, len(unique_ts) // 30)]

    # Measure gameplay vs loading/result strictly on the upper 65% of the highway
    # so active-play MAX 100% text / circular hit explosions near y_judge never false-trim real gameplay!
    y_trim_hi = max(40, int(round(Y * 0.65)))
    # Pass 1: exclude non-gameplay (lobby/menu/loading/result) outlier frames before computing initial lane_bgs.
    # Sample evenly across the RAW timeline (not `unique_ts`, which skips empty-highway breaks and would
    # over-weight brief full-screen Side/Trigger walls!) and cluster scenes when lobby+result > 28% of video.
    bg_slice_idx = bg_cand_idx
    raw_cand_idx = np.linspace(int(T * 0.05), max(1, int(T * 0.95) - 1), min(80, max(12, T // 15)), dtype=int)
    raw_cand_idx = np.unique(raw_cand_idx)
    if len(raw_cand_idx) >= 12:
        sig_list = [lanes_arr[k][raw_cand_idx, :y_trim_hi:max(1, y_trim_hi // 16), :] for k in lane_keys]
        sigs = np.concatenate(sig_list, axis=1)  # (S, Np, 3)
        roi_clusters: List[List[int]] = []
        for si_c in range(len(raw_cand_idx)):
            placed = False
            for rcl in roi_clusters:
                if float(np.mean(np.abs(sigs[si_c] - sigs[rcl[0]]))) < 24.0:
                    rcl.append(si_c)
                    placed = True
                    break
            if not placed:
                roi_clusters.append([si_c])
        min_cl_sz = max(6, int(len(raw_cand_idx) * 0.14))
        big_rcls = [rcl for rcl in roi_clusters if len(rcl) >= min_cl_sz]
        if len(big_rcls) >= 2 and max(len(rcl) for rcl in big_rcls) < int(len(raw_cand_idx) * 0.72):
            best_rcl = None
            best_rscore = -1.0
            for rcl in big_rcls:
                r_idxs = raw_cand_idx[rcl]
                # Reject clusters whose backdrop is a vivid Side Track or 8B Trigger wall!
                med_bgr = np.median(sigs[rcl], axis=(0, 1))
                b_m, g_m, r_m = float(med_bgr[0]), float(med_bgr[1]), float(med_bgr[2])
                if (g_m > 140.0 and (g_m - r_m) > 65.0 and r_m < 105.0) or (r_m > 125.0 and g_m < 110.0 and (r_m - g_m) > 65.0):
                    continue
                # Gameplay cluster exhibits crisp upward bright-note spikes (vpos > 80) with vertical edges!
                r_sc = 0.0
                for k in lane_keys:
                    sub_r = lanes_arr[k][r_idxs, :y_trim_hi, :]
                    bg_r = np.median(sub_r, axis=0)
                    vp_r = np.max(np.maximum(0.0, sub_r - bg_r[None, :, :]), axis=2)
                    ve_r = np.abs(vp_r[:, 4:] - vp_r[:, :-4]) > 65.0
                    ok_fr = (vp_r > 80.0).mean(axis=1) < 0.55
                    if np.any(ok_fr):
                        r_sc += float(ve_r[ok_fr].mean())
                if r_sc > best_rscore:
                    best_rscore = r_sc
                    best_rcl = r_idxs
            if best_rcl is not None and best_rscore > 0.0005:
                bg_slice_idx = best_rcl
        else:
            samp_diff = np.zeros(len(bg_cand_idx), dtype=np.float32)
            for k in lane_keys:
                sub_u = lanes_arr[k][bg_cand_idx, :y_trim_hi, :]
                bg0_u = np.median(sub_u, axis=0)
                d0 = np.max(np.abs(sub_u - bg0_u[None, :, :]), axis=2)
                samp_diff += (d0 > 45.0).mean(axis=1) / float(main_count)
            inliers = bg_cand_idx[samp_diff < 0.55]
            if len(inliers) >= 8 and len(inliers) < len(bg_cand_idx):
                bg_slice_idx = inliers

    # Detect whether this recording actually has a translucent gear with moving BGA bleed:
    # Measure temporal spread (p85 - p15) of empty-lane 20th-percentile luminance across `bg_slice_idx`.
    # Opaque gears (RESPECT V, Arcaea, CLASSIC, etc.) stay rock-steady (spread ~ 0..4), keeping
    # auto_trim & contrast 100% bit-for-bit untouched; translucent gears + moving BGA oscillate >= 12!
    has_translucent_bga = False
    if len(bg_slice_idx) >= 8:
        bga_spreads: List[float] = []
        for k in lane_keys:
            p20_bg = np.percentile(lanes_arr[k][bg_slice_idx, :y_trim_hi, :], 20, axis=1)  # (S, 3)
            sp_k = float(np.max(np.percentile(p20_bg, 85, axis=0) - np.percentile(p20_bg, 15, axis=0)))
            bga_spreads.append(sp_k)
        if float(np.median(bga_spreads)) >= 12.0:
            has_translucent_bga = True

    def _smooth_bga_drift(delta_3d: np.ndarray) -> np.ndarray:
        """
        Estimate per-frame smooth translucent-BGA bleed (T, 1, 3) ONLY when `has_translucent_bga` is True.
        """
        if not has_translucent_bga:
            return np.zeros((delta_3d.shape[0], 1, 3), dtype=np.float32)
        d_u = delta_3d[:, :y_trim_hi, :]
        p20 = np.percentile(d_u, 20, axis=1).astype(np.float32)  # (T, 3)
        mag = np.max(np.abs(p20), axis=1)                        # (T,)
        cand = (mag > 10.0) & (mag < 80.0)
        if not np.any(cand):
            return np.zeros((delta_3d.shape[0], 1, 3), dtype=np.float32)
        drift = np.zeros((delta_3d.shape[0], 1, 3), dtype=np.float32)
        c_idx = np.where(cand)[0]
        # Verify >= 35% of upper rows sit uniformly near p20 (smooth BGA sheet, not discrete notes/LNs)
        res = np.max(np.abs(d_u[c_idx] - p20[c_idx, None, :]), axis=2)
        is_sheet = (res < 20.0).mean(axis=1) >= 0.35
        if np.any(is_sheet):
            ok_idx = c_idx[is_sheet]
            drift[ok_idx, 0, :] = p20[ok_idx]
        return drift

    lane_bgs: Dict[str, np.ndarray] = {}
    frac_diff_all = np.zeros(T, dtype=np.float32)
    near_bg_all = np.zeros(T, dtype=np.float32)
    dark_diff_all = np.zeros(T, dtype=np.float32)
    note_wall_frac = np.zeros(T, dtype=np.float32)
    for k in lane_keys:
        arr = lanes_arr[k]
        bg = np.median(arr[bg_slice_idx], axis=0)
        lane_bgs[k] = bg
        arr_u = arr[:, :y_trim_hi, :]
        bg_u = bg[:y_trim_hi, :]
        if has_translucent_bga:
            delta_u = arr_u - bg_u[None, :, :]
            drift_u = _smooth_bga_drift(delta_u)
            delta_u_adj = delta_u - drift_u
            diff = _max_abs_diff_3c(delta_u_adj, np.zeros_like(bg_u))
            luma_d = delta_u_adj.mean(axis=2)
        else:
            c0_u, c1_u, c2_u = cv2.split(arr_u)
            d0_u = c0_u - bg_u[None, :, 0]
            d1_u = c1_u - bg_u[None, :, 1]
            d2_u = c2_u - bg_u[None, :, 2]
            luma_d = (d0_u + d1_u + d2_u) * (1.0 / 3.0)
            np.abs(d0_u, out=d0_u)
            np.abs(d1_u, out=d1_u)
            np.abs(d2_u, out=d2_u)
            diff = cv2.max(cv2.max(d0_u, d1_u), d2_u)
        frac_diff_all += (diff > 45.0).mean(axis=1) / float(main_count)
        near_bg_all += (diff < 18.0).mean(axis=1) / float(main_count)
        # During gameplay, notes are brighter than dark gear bg; result/fade/menu makes bg pixels darker!
        dark_diff_all += (luma_d < -15.0).mean(axis=1) / float(main_count)
        # Track vivid green Side (SL+SR) or crimson/magenta 8B Trigger (TL+TR) full-screen long-note walls
        # so multi-second ending/mid-song walls are never mistaken for loading/result screens!
        # (Mid-song white/gold main-lane LN walls are bridged cleanly by bridge_gap=4.5s without letting
        # bright white song-loading jackets at the start/end bypass auto_trim!)
        b_c, g_c, r_c = arr_u[:, :, 0], arr_u[:, :, 1], arr_u[:, :, 2]
        is_g_wall = (g_c > 145.0) & (g_c > b_c + 8.0) & (r_c < 100.0) & ((g_c - r_c) > 75.0)
        is_r_wall = (mode == "8B") & (r_c > 125.0) & (g_c < 110.0) & ((r_c - g_c) > 65.0) & ((r_c - b_c) > 15.0)
        note_wall_frac += (is_g_wall | is_r_wall).mean(axis=1) / float(main_count)

    # Detect non-gameplay frames (lobby / song-loading jacket / black fade / CLEAR / result screen)
    # Real gameplay exposes bare gear background matching `bg` within +-18, whereas loading jackets /
    # lobbies / result screens stay off-background (`near_bg_all < 0.25`) continuously.
    sust_win = max(6, int(round(fps * 0.45)))
    high_frac = ((frac_diff_all > 0.68) & (note_wall_frac < 0.35)).astype(np.float32)
    sust_high = np.convolve(high_frac, np.ones(sust_win, dtype=np.float32) / float(sust_win), mode="same") > 0.80
    low_bg = ((near_bg_all < 0.25) & (note_wall_frac < 0.35)).astype(np.float32)
    sust_low_bg = np.convolve(low_bg, np.ones(sust_win, dtype=np.float32) / float(sust_win), mode="same") > 0.70
    dark_high = (dark_diff_all > 0.25).astype(np.float32)
    sust_dark = np.convolve(dark_high, np.ones(sust_win, dtype=np.float32) / float(sust_win), mode="same") > 0.70
    is_gameplay = ((~sust_dark) & (~sust_high) & (~sust_low_bg)) | (note_wall_frac >= 0.40)
    # Bridge brief <= 4.5s full-screen long-note walls / BGA flashes inside gameplay,
    # but NEVER bridge dark/black fades, retry loading transitions, or ESC pause menus!
    gp_runs = _find_runs_1d(is_gameplay, min_len=max(10, int(round(fps * 1.0))))
    merged_gp: List[Tuple[int, int]] = []
    bridge_gap = max(12, int(round(fps * 4.5)))
    min_dark_break = max(6, int(round(fps * 0.6)))
    for s, e in gp_runs:
        if merged_gp and (s - merged_gp[-1][1]) <= bridge_gap:
            prev_e = merged_gp[-1][1]
            gap_len = s - prev_e - 1
            is_dark_break = (
                gap_len >= min_dark_break
                and float(np.mean(dark_diff_all[prev_e + 1 : s] > 0.30)) >= 0.45
            )
            if not is_dark_break:
                merged_gp[-1] = (merged_gp[-1][0], e)
                continue
        merged_gp.append((s, e))

    if merged_gp:
        auto_t0, auto_t1 = max(merged_gp, key=lambda r: r[1] - r[0])
        # Tighten exact fade-in / fade-out boundary frames where gear is still blending with loading/result screen
        while auto_t0 < auto_t1 and near_bg_all[auto_t0] < 0.35 and note_wall_frac[auto_t0] < 0.30:
            auto_t0 += 1
        # When gameplay follows an intro/loading screen, finish clearing downward gear-shutter reveal animations
        # (which otherwise drop from y=35% to y=100% right after auto_t0 and mimic a phantom chord!)
        if auto_t0 > int(round(fps * 0.5)):
            shutter_lim = min(auto_t1, auto_t0 + int(round(fps * 0.55)))
            if float(np.max(near_bg_all[auto_t0 : min(auto_t1 + 1, auto_t0 + int(round(fps * 0.85)))])) >= 0.70:
                while auto_t0 < shutter_lim and near_bg_all[auto_t0] < 0.65 and note_wall_frac[auto_t0] < 0.30:
                    auto_t0 += 1
        while auto_t1 > auto_t0 and near_bg_all[auto_t1] < 0.35 and note_wall_frac[auto_t1] < 0.30:
            auto_t1 -= 1
    else:
        auto_t0, auto_t1 = 0, T - 1

    # Combine automatic gameplay bounds with optional manual start_sec / end_sec trim
    if start_sec is not None and end_sec is not None and float(end_sec) <= float(start_sec):
        raise ValueError("구간 종료 시간(초)은 시작 시간보다 커야 합니다.")
    if end_sec is not None and float(end_sec) <= 0.0:
        raise ValueError("구간 종료 시간(초)은 0보다 커야 합니다.")
    if start_sec is not None and float(start_sec) * fps >= float(max(0, T - 2)):
        raise ValueError("구간 시작 시간(초)이 영상 전체 길이를 초과합니다.")
    trim_t0 = auto_t0
    trim_t1 = auto_t1
    if start_sec is not None and float(start_sec) >= 0.0:
        trim_t0 = max(0, min(T - 2, int(round(float(start_sec) * fps))))
    if end_sec is not None and float(end_sec) > 0.0:
        end_t = min(T - 1, max(1, int(round(float(end_sec) * fps))))
        # If user set ONLY end_sec earlier than auto_t0 (e.g. wanting [0..end_sec]), start from 0 instead of 1-frame slice
        if start_sec is None and end_t <= trim_t0:
            trim_t0 = 0
        trim_t1 = min(T - 1, max(trim_t0 + 1, end_t))
    if trim_t1 <= trim_t0:
        trim_t0 = max(0, min(trim_t0, T - 2))
        trim_t1 = min(T - 1, trim_t0 + 1)

    # Recompute clean temporal median bg strictly inside [trim_t0, trim_t1]
    valid_u = unique_ts[(unique_ts >= trim_t0) & (unique_ts <= trim_t1)]
    if len(valid_u) >= 8:
        bg_slice_idx = valid_u[:: max(1, len(valid_u) // 80)]
        unique_ts = valid_u

    # Step 2a-0: Precompute main-lane backgrounds & bright-bg-normalized contrast maps `diffs_main`
    # BEFORE Side Track & 8B Trigger confirmation so both half-gear overlays can verify spanned main lanes:
    #   1) Reject dark achromatic drop-shadows / black note outlines below bright notes on light/illustrated
    #      gears (upper bg median >= 55) where `|arr - bg| > 55` only because the shadow is darker than bg.
    #   2) Normalize contrast headroom `thr_y = clip((255 - bg_max) * 0.30, 32, 55)` on bright gears so
    #      alpha-blended note edges trigger at a consistent sub-pixel position (exact 1.0x on dark gears!).
    def _compute_lane_contrast(arr_in: np.ndarray, bg_in: np.ndarray) -> np.ndarray:
        bg_max = np.max(bg_in, axis=1)[None, :]
        is_bright = float(np.median(bg_max[0, :y_trim_hi])) >= 55.0
        c0, c1, c2 = cv2.split(arr_in)
        d0 = c0 - bg_in[None, :, 0]
        d1 = c1 - bg_in[None, :, 1]
        d2 = c2 - bg_in[None, :, 2]
        if has_translucent_bga:
            delta_arr = np.stack((d0, d1, d2), axis=2)
            drift = _smooth_bga_drift(delta_arr)
            if np.any(drift):
                # Subtract ONLY positive bright BGA bleed (clamping negative dips to 0 so dark BGA troughs
                # never artificially inflate dim translucent BGA stripes above the note threshold!)
                pos_dr = np.maximum(0.0, drift)
                d0 -= pos_dr[:, :, 0]
                d1 -= pos_dr[:, :, 1]
                d2 -= pos_dr[:, :, 2]
        if is_bright:
            pos_diff = cv2.max(cv2.max(d0, d1), d2)
            np.maximum(pos_diff, 0.0, out=pos_diff)
            np.abs(d0, out=d0)
            np.abs(d1, out=d1)
            np.abs(d2, out=d2)
            diff_raw = cv2.max(cv2.max(d0, d1), d2)
            arr_max = cv2.max(cv2.max(c0, c1), c2)
            arr_min = cv2.min(cv2.min(c0, c1), c2)
            is_dark_shadow = (pos_diff < 20.0) & ((arr_max - arr_min) < 40.0) & (arr_max < (bg_max - 20.0))
            diff_clean = np.where(is_dark_shadow, pos_diff, diff_raw)
            thr_y = np.clip((255.0 - bg_max) * 0.30, 32.0, 55.0)
            diff_clean *= (55.0 / thr_y)
            return diff_clean
        np.abs(d0, out=d0)
        np.abs(d1, out=d1)
        np.abs(d2, out=d2)
        return cv2.max(cv2.max(d0, d1), d2)

    def _compute_lane_contrast_u8(arr_u8: np.ndarray, bg_f32: np.ndarray) -> np.ndarray:
        if has_translucent_bga:
            return _compute_lane_contrast(arr_u8.astype(np.float32), bg_f32)
        bg_max = np.max(bg_f32, axis=1)[None, :]
        if float(np.median(bg_max[0, :y_trim_hi])) >= 55.0:
            c0, c1, c2 = cv2.split(arr_u8)
            arr_max_u8 = cv2.max(cv2.max(c0, c1), c2)
            arr_min_u8 = cv2.min(cv2.min(c0, c1), c2)
            sat_low = (arr_max_u8 - arr_min_u8) < 40
            d0 = c0.astype(np.float32)
            d0 -= bg_f32[None, :, 0]
            d1 = c1.astype(np.float32)
            d1 -= bg_f32[None, :, 1]
            d2 = c2.astype(np.float32)
            d2 -= bg_f32[None, :, 2]
            pos_diff = cv2.max(cv2.max(d0, d1), d2)
            np.maximum(pos_diff, 0.0, out=pos_diff)
            np.abs(d0, out=d0)
            np.abs(d1, out=d1)
            np.abs(d2, out=d2)
            diff_raw = cv2.max(cv2.max(d0, d1), d2)
            is_dark_shadow = (pos_diff < 20.0) & sat_low & (arr_max_u8 < (bg_max - 20.0))
            diff_clean = np.where(is_dark_shadow, pos_diff, diff_raw)
            thr_y = np.clip((255.0 - bg_max) * 0.30, 32.0, 55.0)
            diff_clean *= (55.0 / thr_y)
            return diff_clean
        bg_u8 = np.clip(np.rint(bg_f32), 0, 255).astype(np.uint8)
        d3 = cv2.absdiff(arr_u8, np.broadcast_to(bg_u8[None, :, :], arr_u8.shape))
        c0, c1, c2 = cv2.split(d3)
        return cv2.max(cv2.max(c0, c1), c2).astype(np.float32)

    diffs_main: Dict[str, np.ndarray] = {}
    diffs_sub_peak_raw: Dict[str, np.ndarray] = {}
    sub_bgs: Dict[Tuple[str, int], np.ndarray] = {}
    for k in lane_keys:
        arr = lanes_arr[k]
        bg = np.median(arr[bg_slice_idx], axis=0)
        lane_bgs[k] = bg
        diffs_main[k] = _compute_lane_contrast(arr, bg)
        # Always compute 3-slice sub-peaks so side-track de-bleed on main lanes stays clean even when detect_side=False
        peak_s = np.zeros((T, Y), dtype=np.float32)
        for si in (0, 1, 2):
            arr_s = lanes_sub_arr[(k, si)]
            bg_s = np.median(arr_s[bg_slice_idx], axis=0).astype(np.float32)
            sub_bgs[(k, si)] = bg_s
            np.maximum(peak_s, _compute_lane_contrast_u8(arr_s, bg_s), out=peak_s)
        diffs_sub_peak_raw[k] = peak_s
    # Keep untouched full-lane contrast strictly for barline extraction & bottom-fx surge detection
    diffs_main_bar: Dict[str, np.ndarray] = dict(diffs_main)

    # Precompute per-lane activity boolean (True whenever a lane holds a note, side track, or trigger)
    lane_active_map: Dict[str, np.ndarray] = {
        k: (
            np.maximum(diffs_main[k], diffs_sub_peak_raw[k] * 0.85) > 45.0
            if k in diffs_sub_peak_raw
            else (diffs_main[k] > 45.0)
        )
        for k in lane_keys
    }

    # Step 2a-1: Detect Side Tracks (SL / SR) FIRST from inter-lane gaps WITH full half-gear span
    # confirmation so wide lime-green main notes (e.g. SCHOOL BUS, O.N.G.E.K.I., EZ2, TAPSONIC) brushing
    # one gap NEVER spawn fake Side Tracks, while real green/mint/teal Side Tracks spanning all lanes of
    # their half-gear pass 100% cleanly!
    masks_side: Dict[str, np.ndarray] = {}
    diffs_side: Dict[str, np.ndarray] = {}
    gap_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    k_open_ln_s = np.ones((1, max(25, int(round(Y * 0.062)))), dtype=np.uint8)
    k_seed_dil_s = np.ones((3, 7), dtype=np.uint8)
    k_sand_s = np.ones((1, 29), dtype=np.uint8)
    for side_key, side_name in [("L", "SL"), ("R", "SR")]:
        arr = gaps_arr[side_key]
        bg = np.median(arr[bg_slice_idx], axis=0)
        diff = _max_abs_diff_3c(arr, bg)
        b_c, g_c, r_c = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        gap_cache[side_key] = (diff, b_c, g_c, r_c, bg)
        # Always build `masks_side` so main-lane side-bleed suppression & 5B Lane-3 de-bleed stay accurate
        # even when `detect_side=False`; emission of SL/SR notes is gated below at `runs_side`.
        if True:
            is_red = (r_c > 125.0) & (g_c < 115.0) & ((r_c - g_c) > 60.0) & ((r_c - b_c) > 15.0)
            ms1 = (diff > 45.0) & (g_c > b_c + 8.0) & (b_c >= 0.42 * g_c) & ((g_c - r_c) > 65.0) & (r_c < 105.0) & (~is_red)
            alt_key_s = side_key + "2"
            if mode in ("6B", "8B") and alt_key_s in gaps_arr:
                span_s = ("1", "2", "3") if side_key == "L" else ("4", "5", "6")
                arr2_s = gaps_arr[alt_key_s]
                bg2_s = np.median(arr2_s[bg_slice_idx], axis=0)
                diff2_s = _max_abs_diff_3c(arr2_s, bg2_s)
                b2_s, g2_s, r2_s = arr2_s[:, :, 0], arr2_s[:, :, 1], arr2_s[:, :, 2]
                is_red2 = (r2_s > 125.0) & (g2_s < 115.0) & ((r2_s - g2_s) > 60.0) & ((r2_s - b2_s) > 15.0)
                ms2 = (diff2_s > 45.0) & (g2_s > b2_s + 8.0) & (b2_s >= 0.42 * g2_s) & ((g2_s - r2_s) > 65.0) & (r2_s < 105.0) & (~is_red2)
                n_act_s = (
                    lane_active_map[span_s[0]].astype(np.int8)
                    + lane_active_map[span_s[1]].astype(np.int8)
                    + lane_active_map[span_s[2]].astype(np.int8)
                )
                n_grn_s = np.zeros((T, Y), dtype=np.int8)
                ms_outer_grn = np.zeros((T, Y), dtype=bool)
                grn_lane_diff = np.zeros((T, Y), dtype=np.float32)
                for s_idx, sk_s in enumerate(span_s):
                    al_s = lanes_arr[sk_s]
                    dl_s = diffs_main[sk_s]
                    bl_s, gl_s, rl_s = al_s[:, :, 0], al_s[:, :, 1], al_s[:, :, 2]
                    mg_l = (dl_s > 45.0) & (gl_s > bl_s + 8.0) & (bl_s >= 0.42 * gl_s) & ((gl_s - rl_s) > 65.0) & (rl_s < 105.0)
                    n_grn_s += mg_l.astype(np.int8)
                    if s_idx in (0, 2):
                        ms_outer_grn |= mg_l
                    np.maximum(grn_lane_diff, np.where(mg_l, dl_s, 0.0), out=grn_lane_diff)
                ms = ((ms1 & ms2) | ((ms1 | ms2) & ms_outer_grn)) & (n_act_s == 3)
                if mode == "6B":
                    teal1 = (diff > 45.0) & (g_c >= 0.85 * b_c) & ((g_c - r_c) > 80.0) & (r_c < 75.0) & (g_c > 95.0) & (~is_red)
                    teal2 = (diff2_s > 45.0) & (g2_s >= 0.85 * b2_s) & ((g2_s - r2_s) > 80.0) & (r2_s < 75.0) & (g2_s > 95.0) & (~is_red2)
                    ms = ms | (teal1 & teal2 & (n_act_s == 3))
                if trim_t0 > 0:
                    ms[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    ms[trim_t1 + 1 :, :] = False
                # Bridge double-occluded long Side Tracks (e.g. 2-lane main LNs over SL/SR) cleanly from `ms` seeds
                ms_occl = (n_act_s == 3) & (n_grn_s == 1)
                if trim_t0 > 0:
                    ms_occl[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    ms_occl[trim_t1 + 1 :, :] = False
                ms_sand = cv2.morphologyEx(ms.astype(np.uint8), cv2.MORPH_CLOSE, k_sand_s).astype(bool) & ms_occl
                ms_occl_long = cv2.morphologyEx(ms_occl.astype(np.uint8), cv2.MORPH_OPEN, k_open_ln_s).astype(bool)
                ms_br = ms_sand
                if np.any(ms_occl_long) and np.any(ms):
                    sd_s = cv2.dilate(ms.astype(np.uint8), k_seed_dil_s).astype(bool)
                    n_cs, cc_s = cv2.connectedComponents((ms | ms_occl_long).astype(np.uint8), connectivity=8)
                    if n_cs > 1:
                        hl_s = np.unique(cc_s[sd_s & (cc_s > 0)])
                        if len(hl_s) > 0:
                            lut_s = np.zeros(n_cs, dtype=bool)
                            lut_s[hl_s] = True
                            ms_br = ms_br | (lut_s[cc_s] & ms_occl_long)
                ms = ms | ms_br
                diff = np.maximum(np.maximum(diff, np.where(ms2 | (ms & (diff < 45.0)), diff2_s, 0.0)), np.where(ms_br, grn_lane_diff, 0.0))
            else:
                # 4B (L1+L2 / L3+L4) or 5B (L1+L2 / L4+L5): require both spanned outer lanes active
                req_s = ("1", "2") if side_key == "L" else (("3", "4") if mode == "4B" else ("4", "5"))
                ms = ms1 & lane_active_map[req_s[0]] & lane_active_map[req_s[1]]
                if trim_t0 > 0:
                    ms[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    ms[trim_t1 + 1 :, :] = False
            # Close thin horizontal gaps (white "SIDE TRACK" warning text strokes / hit-sparks)
            # carved across Side Track bodies so long side tracks never split or truncate tails!
            k_close_s = max(9, min(25, int(round(Y * 0.032)) | 1))
            ms = cv2.morphologyEx(
                ms.astype(np.uint8),
                cv2.MORPH_CLOSE,
                np.ones((1, k_close_s), dtype=np.uint8),
            ).astype(bool)
            masks_side[side_name] = ms
            diffs_side[side_name] = diff

    # Vertically dilated (+-4px) half-gear side coverage for gating `is_green_side` on main lanes
    k_side_dil = np.ones((1, 9), dtype=np.uint8)
    sl_side_cov = (
        cv2.dilate(masks_side["SL"].astype(np.uint8), k_side_dil).astype(bool)
        if ("SL" in masks_side)
        else np.zeros((T, Y), dtype=bool)
    )
    sr_side_cov = (
        cv2.dilate(masks_side["SR"].astype(np.uint8), k_side_dil).astype(bool)
        if ("SR" in masks_side)
        else np.zeros((T, Y), dtype=bool)
    )
    if mode == "4B":
        lane_side_cov = {"1": sl_side_cov, "2": sl_side_cov, "3": sr_side_cov, "4": sr_side_cov}
    elif mode == "5B":
        lane_side_cov = {
            "1": sl_side_cov,
            "2": sl_side_cov,
            "3": (sl_side_cov | sr_side_cov),
            "4": sr_side_cov,
            "5": sr_side_cov,
        }
    else:
        lane_side_cov = {
            "1": sl_side_cov,
            "2": sl_side_cov,
            "3": sl_side_cov,
            "4": sr_side_cov,
            "5": sr_side_cov,
            "6": sr_side_cov,
        }

    # Step 2a-2: For 8B, confirm true 3-lane Triggers via exact physical 3-lane span + DJMAX default
    # crimson-rose color invariant (measured across 4.6M+ real pixels: B/R in [0.18..0.65], G/R < 0.20,
    # R - B > 30, B - G >= 28):
    # - Eliminates 100% of fake triggers from pure-red main notes (CHUNITHM/X-MAS/S.F./ALiCE B/R < 0.08),
    # - Eliminates 100% of fake triggers from glossy warm-red main notes (O.N.G.E.K.I. B - G <= 24),
    # - Eliminates 100% of fake triggers from neon-magenta outlines (TECHNIKA 1 B/R = 1.00),
    # - Eliminates 100% of fake triggers from hot-pink borders (TEKKEN G/R = 0.255),
    # - Resilient to wide overhanging notes (CHUNITHM yellow L2, GROOVE COASTER L2+L3 LNs) bleeding into
    #   inter-lane gaps via 2-lane pure-crimson confirmation + adjacent crimson-bleed gap confirmation!
    trig_gap_base: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]] = {}
    tl_trig_cov = np.zeros((T, Y), dtype=bool)
    tr_trig_cov = np.zeros((T, Y), dtype=bool)
    if mode == "8B":
        k_trig_zone = np.ones((3, 5), dtype=np.uint8)
        k_open_ln = k_open_ln_s
        k_seed_dil = k_seed_dil_s
        for side_key, trig_name in [("L", "TL"), ("R", "TR")]:
            diff_g1, b_g1, g_g1, r_g1, _bg_g1 = gap_cache[side_key]
            mt1 = (
                (diff_g1 > 45.0)
                & (r_g1 > 125.0)
                & (g_g1 < 115.0)
                & ((r_g1 - g_g1) > 65.0)
                & ((r_g1 - b_g1) > 30.0)
                & (b_g1 >= 0.16 * r_g1)
                & ((b_g1 - g_g1) >= 28.0)
                & (g_g1 < 0.20 * r_g1)
            )
            mt1_bleed = (
                (diff_g1 > 45.0)
                & (r_g1 > 150.0)
                & ((r_g1 - g_g1) > 85.0)
                & ((r_g1 - b_g1) > 40.0)
                & ((b_g1 - g_g1) >= 14.0)
            )
            diff_g1_t = np.where(mt1, diff_g1, 0.0)
            span_lanes = ("1", "2", "3") if side_key == "L" else ("4", "5", "6")
            lane_mt_map: Dict[str, np.ndarray] = {}
            n_red_lanes = np.zeros((T, Y), dtype=np.int8)
            n_active_lanes = np.zeros((T, Y), dtype=np.int8)
            lane_red_diff = np.zeros((T, Y), dtype=np.float32)
            for sk_ln in span_lanes:
                if sk_ln in lanes_arr:
                    arr_l = lanes_arr[sk_ln]
                    diff_l = diffs_main[sk_ln]
                    n_active_lanes += lane_active_map[sk_ln].astype(np.int8)
                    b_l, g_l, r_l = arr_l[:, :, 0], arr_l[:, :, 1], arr_l[:, :, 2]
                    mt_l = (
                        (diff_l > 45.0)
                        & (r_l > 125.0)
                        & (g_l < 115.0)
                        & ((r_l - g_l) > 65.0)
                        & ((r_l - b_l) > 30.0)
                        & (b_l >= 0.16 * r_l)
                        & ((b_l - g_l) >= 28.0)
                        & (g_l < 0.20 * r_l)
                    )
                    lane_mt_map[sk_ln] = mt_l
                    n_red_lanes += mt_l.astype(np.int8)
                    np.maximum(lane_red_diff, np.where(mt_l, diff_l, 0.0), out=lane_red_diff)

            alt_key = side_key + "2"
            if alt_key in gaps_arr:
                arr2 = gaps_arr[alt_key]
                bg2 = np.median(arr2[bg_slice_idx], axis=0)
                diff2 = _max_abs_diff_3c(arr2, bg2)
                b2, g2, r2 = arr2[:, :, 0], arr2[:, :, 1], arr2[:, :, 2]
                mt2 = (
                    (diff2 > 45.0)
                    & (r2 > 125.0)
                    & (g2 < 115.0)
                    & ((r2 - g2) > 65.0)
                    & ((r2 - b2) > 30.0)
                    & (b2 >= 0.16 * r2)
                    & ((b2 - g2) >= 28.0)
                    & (g2 < 0.20 * r2)
                )
                mt2_bleed = (
                    (diff2 > 45.0)
                    & (r2 > 150.0)
                    & ((r2 - g2) > 85.0)
                    & ((r2 - b2) > 40.0)
                    & ((b2 - g2) >= 14.0)
                )
                mt_outer_red = lane_mt_map[span_lanes[0]] | lane_mt_map[span_lanes[2]]
                # Gap 1 is L(1|2) on left or R(5|6) on right; Gap 2 is L2(2|3) on left or R2(4|5) on right.
                outer_adj_1 = lane_mt_map[span_lanes[0]] if side_key == "L" else lane_mt_map[span_lanes[2]]
                outer_adj_2 = lane_mt_map[span_lanes[2]] if side_key == "L" else lane_mt_map[span_lanes[0]]
                mt_overhang = (n_red_lanes >= 2) | (outer_adj_1 & mt1_bleed) | (outer_adj_2 & mt2_bleed)
                mt_conf = ((mt1 & mt2) | ((mt1 | mt2) & mt_outer_red) | mt_overhang) & (n_active_lanes == 3)
                if trim_t0 > 0:
                    mt_conf[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    mt_conf[trim_t1 + 1 :, :] = False
                # Bridge BOTH: (a) interior 2-lane wide-note tap chords sandwiched strictly between two
                # `mt_conf` sections of the same long trigger, and (b) >=35px double-occluded long triggers!
                mt_occl_cand = (n_active_lanes == 3) & (n_red_lanes == 1)
                if trim_t0 > 0:
                    mt_occl_cand[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    mt_occl_cand[trim_t1 + 1 :, :] = False
                mt_sand = cv2.morphologyEx(mt_conf.astype(np.uint8), cv2.MORPH_CLOSE, k_sand_s).astype(bool) & mt_occl_cand
                mt_occl_long = cv2.morphologyEx(mt_occl_cand.astype(np.uint8), cv2.MORPH_OPEN, k_open_ln).astype(bool)
                mt_bridge = mt_sand
                if np.any(mt_occl_long) and np.any(mt_conf):
                    mt_seed_dil = cv2.dilate(mt_conf.astype(np.uint8), k_seed_dil).astype(bool)
                    n_cc, cc_map = cv2.connectedComponents((mt_conf | mt_occl_long).astype(np.uint8), connectivity=8)
                    if n_cc > 1:
                        hit_lbls = np.unique(cc_map[mt_seed_dil & (cc_map > 0)])
                        if len(hit_lbls) > 0:
                            keep_lut = np.zeros(n_cc, dtype=bool)
                            keep_lut[hit_lbls] = True
                            mt_bridge = mt_bridge | (keep_lut[cc_map] & mt_occl_long)
                mt_conf = mt_conf | mt_bridge
                t_zone = cv2.dilate(mt_conf.astype(np.uint8), k_trig_zone).astype(bool)
                mt_gap = mt_conf | ((mt1 | mt2) & (n_active_lanes == 3) & t_zone)
                diff_tr = np.where(
                    mt_gap,
                    np.maximum(
                        np.maximum(diff_g1_t, np.where(mt2, diff2, 0.0)),
                        np.where(mt_bridge | mt_overhang, lane_red_diff, 0.0),
                    ),
                    0.0,
                )
            else:
                mt_gap = mt1 & (n_active_lanes == 3)
                if trim_t0 > 0:
                    mt_gap[:trim_t0, :] = False
                if trim_t1 + 1 < T:
                    mt_gap[trim_t1 + 1 :, :] = False
                t_zone = cv2.dilate(mt_gap.astype(np.uint8), k_trig_zone).astype(bool)
                diff_tr = np.where(mt_gap, diff_g1_t, 0.0)
            trig_gap_base[trig_name] = (mt_gap, diff_tr, t_zone, lane_mt_map)
            cov_t = cv2.dilate(mt_gap.astype(np.uint8), k_side_dil).astype(bool)
            if trig_name == "TL":
                tl_trig_cov = cov_t
            else:
                tr_trig_cov = cov_t
    lane_trig_cov = {
        "1": tl_trig_cov,
        "2": tl_trig_cov,
        "3": tl_trig_cov,
        "4": tr_trig_cov,
        "5": tr_trig_cov,
        "6": tr_trig_cov,
    }

    # Step 2a-3: Build main-lane masks excluding ONLY gap-confirmed Side Tracks and 8B Triggers,
    # combining full-lane contrast with 0.85x peak sub-strip contrast (exact bit-for-bit full-lane
    # match on flat bar skins while keeping hollow/pulsing circular rings & neon-core pills solid!).
    masks_main: Dict[str, np.ndarray] = {}
    diffs_main_eff: Dict[str, np.ndarray] = {}
    for k in lane_keys:
        arr = lanes_arr[k]
        diff = diffs_main[k]
        b_c, g_c, r_c = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        is_green_side = (g_c > 145.0) & (g_c > b_c + 8.0) & (b_c >= 0.42 * g_c) & (r_c < 100.0) & ((g_c - r_c) > 75.0) & lane_side_cov[k]
        is_red_trig = (
            (mode == "8B")
            & (r_c > 115.0)
            & (g_c < 115.0)
            & ((r_c - g_c) > 55.0)
            & ((r_c - b_c) > 30.0)
            & (b_c >= 0.16 * r_c)
            & ((b_c - g_c) >= 28.0)
            & (g_c < 0.20 * r_c)
            & lane_trig_cov[k]
        )
        s_cov_k = lane_side_cov[k]
        has_s_cov = bool(np.any(s_cov_k))
        t_cov_k = lane_trig_cov[k]
        has_t_cov = bool(mode == "8B" and np.any(t_cov_k))
        if k in diffs_sub_peak_raw and not has_s_cov and not has_t_cov:
            # Zero Side/Trigger overlap on this lane -> Pass-1 sub-strip peak is 100% bit-identical!
            diff_sub_clean = diffs_sub_peak_raw[k]
            for si in (0, 1, 2):
                lanes_sub_arr.pop((k, si), None)
        elif k in diffs_sub_peak_raw:
            # Recompute sub-strip contrast strictly on frames overlapping Side/Trigger (~1% of frames)
            ov_k = (s_cov_k | t_cov_k) if (has_s_cov and has_t_cov) else (s_cov_k if has_s_cov else t_cov_k)
            ov_t = np.any(ov_k, axis=1)
            diff_sub_clean = diffs_sub_peak_raw[k].copy()
            s_ov = s_cov_k[ov_t] if has_s_cov else None
            t_ov = t_cov_k[ov_t] if has_t_cov else None
            ov_peak = np.zeros((int(ov_t.sum()), Y), dtype=np.float32)
            for si in (0, 1, 2):
                arr_s = lanes_sub_arr.pop((k, si))
                arr_s_ov = arr_s[ov_t]
                ds_ov = _compute_lane_contrast_u8(arr_s_ov, sub_bgs[(k, si)])
                if s_ov is not None:
                    px_s = arr_s_ov[s_ov].astype(np.float32)
                    bs, gs, rs = px_s[:, 0], px_s[:, 1], px_s[:, 2]
                    is_gs = (gs > 145.0) & (gs > bs + 8.0) & (bs >= 0.42 * gs) & (rs < 100.0) & ((gs - rs) > 75.0)
                    if np.any(is_gs):
                        sub_v = ds_ov[s_ov]
                        sub_v[is_gs] = 0.0
                        ds_ov[s_ov] = sub_v
                if t_ov is not None:
                    px_t = arr_s_ov[t_ov].astype(np.float32)
                    bt, gt, rt = px_t[:, 0], px_t[:, 1], px_t[:, 2]
                    is_rs = (
                        (rt > 115.0)
                        & (gt < 115.0)
                        & ((rt - gt) > 55.0)
                        & ((rt - bt) > 30.0)
                        & (bt >= 0.16 * rt)
                        & ((bt - gt) >= 28.0)
                        & (gt < 0.20 * rt)
                    )
                    if np.any(is_rs):
                        sub_v = ds_ov[t_ov]
                        sub_v[is_rs] = 0.0
                        ds_ov[t_ov] = sub_v
                np.maximum(ov_peak, ds_ov, out=ov_peak)
            diff_sub_clean[ov_t] = ov_peak
        else:
            diff_sub_clean = np.zeros((T, Y), dtype=np.float32)
            for si in (0, 1, 2):
                arr_s = lanes_sub_arr.pop((k, si))
                bg_s = np.median(arr_s[bg_slice_idx], axis=0).astype(np.float32)
                ds_k = _compute_lane_contrast_u8(arr_s, bg_s)
                if has_s_cov:
                    px_s = arr_s[s_cov_k].astype(np.float32)
                    bs, gs, rs = px_s[:, 0], px_s[:, 1], px_s[:, 2]
                    is_gs = (gs > 145.0) & (gs > bs + 8.0) & (bs >= 0.42 * gs) & (rs < 100.0) & ((gs - rs) > 75.0)
                    if np.any(is_gs):
                        sub_v = ds_k[s_cov_k]
                        sub_v[is_gs] = 0.0
                        ds_k[s_cov_k] = sub_v
                if has_t_cov:
                    px_t = arr_s[t_cov_k].astype(np.float32)
                    bt, gt, rt = px_t[:, 0], px_t[:, 1], px_t[:, 2]
                    is_rs = (
                        (rt > 115.0)
                        & (gt < 115.0)
                        & ((rt - gt) > 55.0)
                        & ((rt - bt) > 30.0)
                        & (bt >= 0.16 * rt)
                        & ((bt - gt) >= 28.0)
                        & (gt < 0.20 * rt)
                    )
                    if np.any(is_rs):
                        sub_v = ds_k[t_cov_k]
                        sub_v[is_rs] = 0.0
                        ds_k[t_cov_k] = sub_v
                np.maximum(diff_sub_clean, ds_k, out=diff_sub_clean)
        diff_full_clean = np.where(is_green_side | is_red_trig, 0.0, diff)
        diff_comb = np.maximum(diff_full_clean, diff_sub_clean * 0.85)
        m_k = diff_comb > 55.0
        if trim_t0 > 0:
            m_k[:trim_t0, :] = False
        if trim_t1 + 1 < T:
            m_k[trim_t1 + 1 :, :] = False
        masks_main[k] = m_k
        diffs_main_eff[k] = diff_comb
    del lanes_sub_arr, diffs_sub_peak_raw, lane_active_map

    # Step 2a-4: Finalize 8B Trigger masks (TL / TR) by bridging chord occlusions strictly inside `t_zone`
    masks_trig: Dict[str, np.ndarray] = {}
    diffs_trig: Dict[str, np.ndarray] = {}
    if mode == "8B" and detect_trigger:
        for side_key, trig_name in [("L", "TL"), ("R", "TR")]:
            mt_gap, diff_tr, t_zone, lane_mt_map = trig_gap_base[trig_name]
            mt = mt_gap.copy()
            for sk_ln, mt_l_raw in lane_mt_map.items():
                mt_l = t_zone & mt_l_raw
                mt = mt | mt_l
                diff_tr = np.maximum(diff_tr, np.where(mt_l, diffs_main[sk_ln], 0.0))
            if trim_t0 > 0:
                mt[:trim_t0, :] = False
            if trim_t1 + 1 < T:
                mt[trim_t1 + 1 :, :] = False
            masks_trig[trig_name] = mt
            diffs_trig[trig_name] = diff_tr

        # Bridge 8B Trigger taps (TL/TR, rendered ON TOP of SL/SR) that briefly cut across a continuous
        # long Side Track — strictly inside +-3px vertically dilated `masks_trig` (bridges 1..2px YUV420
        # cyan<->crimson anti-aliased boundary seams without ever bridging empty gaps between Side Tracks!)
        if detect_side:
            k_close_tr_s = np.ones((1, max(35, int(round(Y * 0.085)) | 1)), dtype=np.uint8)
            k_tr_seam = np.ones((1, 7), dtype=np.uint8)
            for s_nm, t_nm in (("SL", "TL"), ("SR", "TR")):
                if s_nm in masks_side and t_nm in masks_trig:
                    tr_zone_s = cv2.dilate(masks_trig[t_nm].astype(np.uint8), k_tr_seam).astype(bool)
                    ms_tr_br = (
                        cv2.morphologyEx(masks_side[s_nm].astype(np.uint8), cv2.MORPH_CLOSE, k_close_tr_s).astype(bool)
                        & tr_zone_s
                    )
                    if np.any(ms_tr_br):
                        masks_side[s_nm] = masks_side[s_nm] | ms_tr_br
                        diffs_side[s_nm] = np.where(ms_tr_br, np.maximum(diffs_side[s_nm], 100.0), diffs_side[s_nm])

    # 5B Center-Lane (Lane 3) Side-Track De-bleed:
    # Because SL covers the left half of Lane 3 and SR covers the right half, averaging across full
    # Lane 3 turns half-cyan + half-purple bg into a mid-blue/teal smudge that looks like a fake Lane 3 LN
    # (and at direct SL->SR transitions, +-2px dilated sl_cov & sr_cov overlap too!).
    # Read Lane 3 from C3R under SL-only, C3L under SR-only, and require BOTH halves under SL&SR overlap!
    if mode == "5B" and "C3L" in gaps_arr and "C3R" in gaps_arr and "SL" in masks_side and "SR" in masks_side:
        def _dilate_y2(m2d: np.ndarray) -> np.ndarray:
            out_m = m2d.copy()
            for sh_y in (-2, -1, 1, 2):
                if sh_y > 0:
                    out_m[:, sh_y:] |= m2d[:, :-sh_y]
                else:
                    out_m[:, :sh_y] |= m2d[:, -sh_y:]
            return out_m

        sl_cov = _dilate_y2(masks_side["SL"])
        sr_cov = _dilate_y2(masks_side["SR"])
        only_sl = sl_cov & (~sr_cov)
        only_sr = sr_cov & (~sl_cov)
        both_side = sl_cov & sr_cov
        half_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for half_key in ("C3L", "C3R"):
            arr_h = gaps_arr[half_key]
            bg_h = np.median(arr_h[bg_slice_idx], axis=0)
            diff_h = _compute_lane_contrast(arr_h, bg_h)
            bh, gh, rh = arr_h[:, :, 0], arr_h[:, :, 1], arr_h[:, :, 2]
            is_g_h = (gh > 145.0) & (gh > bh + 8.0) & (bh >= 0.42 * gh) & (rh < 100.0) & ((gh - rh) > 75.0)
            m_h = (diff_h > 55.0) & (~is_g_h)
            if trim_t0 > 0:
                m_h[:trim_t0, :] = False
            if trim_t1 + 1 < T:
                m_h[trim_t1 + 1 :, :] = False
            half_res[half_key] = (m_h, diff_h)
        for cov_mask, half_key in ((only_sl, "C3R"), (only_sr, "C3L")):
            if not np.any(cov_mask):
                continue
            m_h, diff_h = half_res[half_key]
            masks_main["3"] = np.where(cov_mask, m_h, masks_main["3"])
            diffs_main["3"] = np.where(cov_mask, diff_h, diffs_main["3"])
            diffs_main_eff["3"] = np.where(cov_mask, diff_h, diffs_main_eff["3"])
        if np.any(both_side):
            m_l, d_l = half_res["C3L"]
            m_r, d_r = half_res["C3R"]
            m_both = m_l & m_r
            d_both = np.minimum(d_l, d_r)
            masks_main["3"] = np.where(both_side, m_both, masks_main["3"])
            diffs_main["3"] = np.where(both_side, d_both, diffs_main["3"])
            diffs_main_eff["3"] = np.where(both_side, d_both, diffs_main_eff["3"])
        del half_res
    # Release temporary gap/trigger caches immediately (lanes_arr/gaps_arr/lane_bgs stay for barlines)
    del gap_cache, trig_gap_base

    # 2b. Auto-detect bottom hit-effect / MAX 100% / keybeam clutter zone in active-play videos:
    # In clean recordings, per-row activity stays flat (~1.0x upper highway) all the way to y_judge.
    # In active-play videos with big hit explosions & judgment text, bottom rows surge to >2.15x upper activity.
    # Clipping masks above the explosion zone lets notes track cleanly across the upper highway while still
    # projecting hit & tail timestamps to the true y_judge_ds!
    y_scan_lim = Y
    fx_clip_active = False
    if len(valid_u) >= 16:
        sample_u = valid_u[:: max(1, len(valid_u) // 120)]
        row_act = np.mean([(diffs_main[k][sample_u] > 45.0).mean(axis=0) for k in lane_keys], axis=0)
        up_a, up_b = int(Y * 0.08), max(int(Y * 0.08) + 12, int(Y * 0.52))
        base_act = float(np.median(row_act[up_a:up_b]))
        kern_r = np.ones(9, dtype=np.float32) / 9.0
        row_act_s = np.convolve(row_act.astype(np.float32), kern_r, mode="same")
        surge_thr = max(0.30, base_act * 2.15)
        y_j_i = min(Y - 1, max(up_b + 10, int(round(y_judge_ds))))
        bot_band = row_act_s[max(up_b, y_j_i - 28) : max(up_b + 1, y_j_i - 3)]
        if len(bot_band) >= 6 and float(bot_band.mean()) > surge_thr:
            # Walk upward from y_judge to find where the contiguous hit-effect surge begins
            y_fx_top = y_j_i - 4
            while y_fx_top > int(Y * 0.50) and float(row_act_s[y_fx_top - 1]) > max(0.24, base_act * 1.75):
                y_fx_top -= 1
            if y_fx_top < y_j_i - 18:
                # Extra 6% upward margin clears floating judgment text ("MAX 100%") sitting right above hit explosions
                y_scan_lim = max(int(Y * 0.48), y_fx_top - max(12, int(round(Y * 0.06))))
                fx_clip_active = True
                for k in lane_keys:
                    masks_main[k][:, y_scan_lim:] = False
                for k in masks_side:
                    masks_side[k][:, y_scan_lim:] = False
                for k in masks_trig:
                    masks_trig[k][:, y_scan_lim:] = False

    # Pre-extract 1D runs with sub-pixel edge interpolation for all frames.
    # For main lanes, bridge 1..3px internal dark rings/hollow centers strictly when at least one
    # piece is a <=9px thin arc/rim sliver (fixes GROOVE COASTER & TECHNIKA 1 without ever merging
    # two separate >=14px notes on dense jackhammers or active-play videos!).
    def _merge_hollow_runs(runs: List[Tuple[int, int, float, float]]) -> List[Tuple[int, int, float, float]]:
        if len(runs) < 2:
            return runs
        out_r: List[Tuple[int, int, float, float]] = [runs[0]]
        for cur in runs[1:]:
            prev = out_r[-1]
            gap = cur[0] - prev[1] - 1
            h_prev = prev[1] - prev[0] + 1
            h_cur = cur[1] - cur[0] + 1
            h_min, h_max = (h_prev, h_cur) if h_prev < h_cur else (h_cur, h_prev)
            if (gap <= 3 and h_min <= 11 and h_max >= 32) or (gap <= 3 and h_min <= 9 and h_max >= 28) or (gap <= 2 and h_min <= 9 and h_max <= 15):
                out_r[-1] = (prev[0], cur[1], prev[2], cur[3])
            else:
                out_r.append(cur)
        return out_r

    min_run_px = max(4, int(round(Y * 0.0085)))
    runs_main = {
        k: [_merge_hollow_runs(_find_runs_1d_subpixel(masks_main[k][t], min_run_px, diffs_main_eff[k][t], 55.0)) for t in range(T)]
        for k in lane_keys
    }
    runs_side = {
        k: [_find_runs_1d_subpixel(m[t], min_run_px, diffs_side[k][t], 45.0) for t in range(T)]
        for k, m in masks_side.items()
    } if detect_side else {}
    runs_trig = {
        k: [_find_runs_1d_subpixel(m[t], min_run_px, diffs_trig[k][t], 45.0) for t in range(T)]
        for k, m in masks_trig.items()
    } if (mode == "8B" and detect_trigger) else {}
    del diffs_main_eff, diffs_side, diffs_trig

    # 3. Auto-estimate nominal scroll velocity v_nom (px per 1/fps frame) via falling-edge correlation!
    # Correlating ONLY note-bottom edges (1 -> 0 downward transitions, smoothed by [0.5, 1.0, 0.5] so
    # fractional velocities like 20.4 px/frame merge cleanly without aliasing) on adjacent dt==1 frames:
    # - Eliminates the (Y - dy) triangle bias that dragged v_nom to dy=2 during bright BGA flashes/LN walls,
    # - Eliminates top<->bottom cross-correlation peaks at v_nom +- tap_h,
    # - Eliminates dt==2 harmonic peaks at 2*v_nom!
    max_dy = min(180, Y // 3)
    scores = np.zeros(max_dy, dtype=np.float64)
    step_cc = max(1, len(unique_ts) // 350)
    k_sm3 = np.array([0.5, 1.0, 0.5], dtype=np.float32)
    for allow_dt in (1, 2):
        for idx in range(0, len(unique_ts) - 1, step_cc):
            t1, t2 = int(unique_ts[idx]), int(unique_ts[idx + 1])
            dt = t2 - t1
            if dt != allow_dt:
                continue
            for k in lane_keys:
                a = masks_main[k][t1]
                b = masks_main[k][t2]
                sa, sb = int(a.sum()), int(b.sum())
                if sa < 4 or sb < 4 or sa > int(Y * 0.65) or sb > int(Y * 0.65):
                    continue
                ea = (a[:-1] & (~a[1:])).astype(np.float32)
                eb = (b[:-1] & (~b[1:])).astype(np.float32)
                if ea.sum() < 1 or eb.sum() < 1:
                    continue
                eb_s = np.convolve(eb, k_sm3, mode="same")
                if dt == 1:
                    for dy in range(2, max_dy):
                        scores[dy] += float(np.dot(ea[:-dy], eb_s[dy:]))
                else:
                    for dy in range(2, max_dy):
                        dy2 = dy * 2
                        if dy2 < len(ea):
                            scores[dy] += 0.5 * float(np.dot(ea[:-dy2], eb_s[dy2:]))
        if float(scores[2:].max()) >= 12.0:
            break
    v_nom = float(np.argmax(scores[2:]) + 2) if float(scores[2:].max()) > 0 else 20.0

    # 4. Compute exact per-step consensus dy AND local sliding-window velocity v_local(t)
    frame_dy = np.full(T, v_nom, dtype=np.float32)
    has_measured_dy = np.zeros(T, dtype=bool)
    step_v_pairs: List[Tuple[int, float]] = []
    prev_t = int(unique_ts[0])
    for t_val in unique_ts[1:]:
        t = int(t_val)
        dt = t - prev_t
        cands: List[float] = []
        if dt <= 6:
            for k in lane_keys:
                r1 = runs_main[k][prev_t]
                r2 = runs_main[k][t]
                if not r1 or not r2:
                    continue
                for _yt1, yb1, _yt1f, yb1f in r1:
                    if yb1 >= y_scan_lim - 8:
                        continue
                    for _yt2, yb2, _yt2f, yb2f in r2:
                        if yb2 >= y_scan_lim - 8:
                            continue
                        dy = float(yb2f - yb1f)
                        if 0.20 * v_nom <= dy <= 2.6 * v_nom * dt:
                            cands.append(dy)
        if cands:
            med_dy = _fast_median_small(cands)
            frame_dy[t] = med_dy
            if len(cands) >= 2 or (dt <= 3 and abs(med_dy - v_nom * dt) <= 0.35 * v_nom * dt):
                has_measured_dy[t] = True
        else:
            frame_dy[t] = v_nom * dt
        prev_t = t

    # Measure robust multi-frame velocity v_local over ~0.16s spans (cancels 30fps phase jitter!)
    # Skip stationary UI boxes (e.g. countdown key guides "LEFT Shift / A S D" sitting at identical y
    # across consecutive frames) so fading key guides before Note 1 never inject bogus 5 px/frame velocities!
    static_tol = min(1.5, max(0.5, 0.25 * v_nom))

    def _is_static_run(r_list_adj: List[Tuple[int, int, float, float]], yt_f: float, yb_f: float) -> bool:
        for _ayt, _ayb, ayt_f, ayb_f in r_list_adj:
            if abs(ayb_f - yb_f) < static_tol and abs(ayt_f - yt_f) < static_tol:
                return True
        return False

    span = max(4, int(round(fps * 0.16)))  # ~5 frames at 30fps, ~10 frames at 60fps
    for t in range(0, T - span):
        if is_dup[t] or is_dup[t + span]:
            continue
        t_adj1 = t + 1 if (t + 1 < T and not is_dup[t + 1]) else (t + 2 if t + 2 < T else t)
        t_adj2 = t + span - 1 if (t + span - 1 >= 0 and not is_dup[t + span - 1]) else (t + span - 2 if t + span - 2 >= 0 else t + span)
        for k in lane_keys:
            r1 = runs_main[k][t]
            r2 = runs_main[k][t + span]
            if not r1 or not r2:
                continue
            r1_adj = runs_main[k][t_adj1] if t_adj1 != t else []
            r2_adj = runs_main[k][t_adj2] if t_adj2 != (t + span) else []
            for _yt1, yb1, yt1f, yb1f in r1:
                if yb1 > y_scan_lim - v_nom * span * 0.85:
                    continue
                if r1_adj and _is_static_run(r1_adj, yt1f, yb1f):
                    continue
                for _yt2, yb2, yt2f, yb2f in r2:
                    if yb2 >= y_scan_lim - 8:
                        continue
                    if r2_adj and _is_static_run(r2_adj, yt2f, yb2f):
                        continue
                    v_cand = (yb2f - yb1f) / float(span)
                    if 0.25 * v_nom <= v_cand <= 3.0 * v_nom:
                        step_v_pairs.append((t + span // 2, v_cand))

    v_times = np.array([p[0] for p in step_v_pairs], dtype=np.float64) if step_v_pairs else np.array([0.0])
    v_vals = np.array([p[1] for p in step_v_pairs], dtype=np.float64) if step_v_pairs else np.array([v_nom])
    v_global = float(np.median(v_vals)) if len(v_vals) > 0 else v_nom

    def local_velocity_at(t_center: float) -> float:
        if len(v_times) < 5:
            return v_global
        win = max(45.0, fps * 2.5)
        lo = int(np.searchsorted(v_times, t_center - win, side="left"))
        hi = int(np.searchsorted(v_times, t_center + win, side="right"))
        if hi - lo >= 8:
            return float(np.median(v_vals[lo:hi]))
        return v_global

    # 4b. Sub-pixel Scroll-Tape Frame Clock t_true[t]:
    # Screen recorders (especially 30fps Windows Snipping Tool) bounce between 0, 2, 3, 4 game ticks per frame
    # (creating ±16.7ms capture phase jumps even in CFR MP4s). Measuring exact sub-pixel consensus dy(t) between
    # adjacent frames reconstructs the true game-engine scroll clock to ~0.15ms precision!
    has_main_notes = np.zeros(T, dtype=bool)
    for t in range(trim_t0, trim_t1 + 1):
        has_main_notes[t] = any(len(runs_main[k][t]) > 0 for k in lane_keys)

    dy_exact = np.full(T, np.nan, dtype=np.float64)
    for t in range(max(1, trim_t0 + 1), trim_t1 + 1):
        if not (has_main_notes[t - 1] and has_main_notes[t]):
            continue
        if is_dup[t]:
            dy_exact[t] = 0.0
            continue
        dys_f: List[float] = []
        for k in lane_keys:
            r1 = runs_main[k][t - 1]
            r2 = runs_main[k][t]
            if not r1 or not r2:
                continue
            for _yt1, yb1, yt1f, yb1f in r1:
                if not (6 < yb1 < y_scan_lim - 8):
                    continue
                if _is_static_run(r2, yt1f, yb1f):
                    continue
                for _yt2, yb2, yt2f, yb2f in r2:
                    if not (6 < yb2 < y_scan_lim - 8):
                        continue
                    if _is_static_run(r1, yt2f, yb2f):
                        continue
                    dy = yb2f - yb1f
                    if 0.22 * v_global <= dy <= 3.5 * v_global:
                        dys_f.append(dy)
        if dys_f:
            best_c = 0
            best_v = np.nan
            dy_tol = max(1.0, Y * (2.0 / 560.0))
            if len(dys_f) == 1:
                best_c = 1
                best_v = float(dys_f[0])
            else:
                for v_c in dys_f:
                    in_c = [x for x in dys_f if abs(x - v_c) <= dy_tol]
                    lc = len(in_c)
                    if lc > best_c:
                        best_c = lc
                        best_v = _fast_median_small(in_c)
            if best_c >= 2 or (best_c == 1 and abs(best_v - v_global) < (0.35 if fx_clip_active else 0.75) * v_global):
                dy_exact[t] = best_v

    valid_dy = ~np.isnan(dy_exact)
    seg_slopes: List[Tuple[int, int, float]] = []
    t_cur = trim_t0
    while t_cur <= trim_t1:
        if not valid_dy[t_cur]:
            t_cur += 1
            continue
        t_s = t_cur
        while t_cur <= trim_t1 and valid_dy[t_cur]:
            t_cur += 1
        seg_len = t_cur - t_s
        if seg_len >= max(40, int(round(fps * 1.5))):
            s_loc = np.cumsum(dy_exact[t_s:t_cur])
            slope_s, _ = np.polyfit(np.arange(seg_len, dtype=np.float64), s_loc, 1)
            if slope_s > 0.25 * v_global:
                seg_slopes.append((t_s, t_cur, float(slope_s)))

    # Check if scroll speed is constant across gameplay (non-SOFLAN) so scroll-tape clock is 100% distortion-free
    use_scroll_tape = False
    v_tape = v_global
    t_true = np.arange(T, dtype=np.float64)
    if seg_slopes:
        v_tape = float(np.average([s for _, _, s in seg_slopes], weights=[e - s0 for s0, e, _ in seg_slopes]))
        max_seg_dev = max(abs(s - v_tape) / max(1.0, v_tape) for _, _, s in seg_slopes)
        # Check windowed-median local velocities sampled densely across gameplay (catches short 6..10s
        # mid-song SOFLANs like Axium Crisis as well as subtle +-2% full-section shifts like Stolen Memory!)
        sample_ts = np.linspace(trim_t0 + 30, max(trim_t0 + 31, trim_t1 - 30), 36)
        loc_vs_tight: List[float] = []
        win_tight = max(30.0, fps * 1.2)
        for st in sample_ts:
            lo_t = int(np.searchsorted(v_times, float(st) - win_tight, side="left"))
            hi_t = int(np.searchsorted(v_times, float(st) + win_tight, side="right"))
            if hi_t - lo_t >= 6:
                loc_vs_tight.append(float(np.median(v_vals[lo_t:hi_t])))
        loc_vs = [local_velocity_at(float(st)) for st in sample_ts]
        soflan_spread = (float(np.percentile(loc_vs, 90)) - float(np.percentile(loc_vs, 10))) / max(1.0, v_tape)
        max_loc_excursion = ((max(loc_vs_tight) - min(loc_vs_tight)) / max(1.0, v_tape)) if len(loc_vs_tight) >= 4 else 0.0
        if max_seg_dev < 0.020 and soflan_spread < 0.022 and max_loc_excursion < 0.055:
            use_scroll_tape = True
            phi = np.zeros(T, dtype=np.float64)
            t_cur = trim_t0
            while t_cur <= trim_t1:
                if not valid_dy[t_cur]:
                    t_cur += 1
                    continue
                t_s = t_cur
                while t_cur <= trim_t1 and valid_dy[t_cur]:
                    t_cur += 1
                pr = np.cumsum(dy_exact[t_s:t_cur] - v_tape)
                pr_centered = pr - float(np.median(pr))
                # Real CFR recorder jitter stays within +-2.0 frames; larger drift means noisy BGA/occlusion corrupted cumsum
                if float(np.max(np.abs(pr_centered))) / max(1.0, v_tape) <= 2.0:
                    phi[t_s:t_cur] = pr_centered
            t_true = np.arange(T, dtype=np.float64) + (phi / max(1.0, v_tape))

    # 4c. On SOFLAN videos (not use_scroll_tape), pre-compute exact 1-frame speed plateaus
    # and integrate the exact piecewise scroll tape S_pw[t] so notes & long-note tails crossing
    # abrupt BPM jumps (e.g. 146 -> 230 BPM mid-flight) project to y_judge with ~1ms accuracy!
    pre_plateaus: List[Tuple[float, float, float]] = []
    plat_ranges: List[Tuple[int, int, float]] = []
    step_jump_frames: List[int] = []
    S_pw: Optional[np.ndarray] = None
    S_pw_idx: Optional[np.ndarray] = None
    phi_pw: Optional[np.ndarray] = None
    if not use_scroll_tape:
        active_frs = np.where(has_main_notes)[0]
        if len(active_frs) >= 10:
            fa_0 = max(trim_t0, int(active_frs[0]))
            fa_1 = min(trim_t1, int(active_frs[-1]))
            pre_plateaus = _detect_video_soflan_plateaus(
                v_times, v_vals, fa_0, max(fa_0 + 10, fa_1), fps, v_global,
                dy_exact=dy_exact, is_dup=is_dup,
            )
            if len(pre_plateaus) >= 2:
                pad_f = int(round(fps * 3.0))
                v_pw = np.full(T + pad_f, pre_plateaus[-1][2], dtype=np.float64)
                for p_idx, (ps_ms, pe_ms, pv) in enumerate(pre_plateaus):
                    f_a = 0 if p_idx == 0 else max(0, min(T + pad_f, int(round(ps_ms * fps / 1000.0))))
                    f_b = (T + pad_f) if (p_idx + 1 == len(pre_plateaus)) else max(f_a, min(T + pad_f, int(round(pe_ms * fps / 1000.0))))
                    v_p_val = max(0.5, float(pv))
                    v_pw[f_a:f_b] = v_p_val
                    plat_ranges.append((f_a, min(T, f_b), v_p_val))
                    if p_idx > 0:
                        v_prev = max(0.5, float(pre_plateaus[p_idx - 1][2]))
                        if abs(v_p_val - v_prev) / max(1.0, min(v_p_val, v_prev)) >= 0.15:
                            step_jump_frames.append(f_a)
                # Inside continuous acceleration/deceleration ramps (where real `dy_exact` smoothly
                # deviates from coarse `v_pw` over a sustained >=0.2s span), track 9-frame median `dy_exact`
                # so mid-ramp notes project to `y_judge_ds` to ~1ms without touching crisp 1-frame step SOFLANs.
                is_ramp_pw = np.zeros(T, dtype=bool)
                ok_dy = (~np.isnan(dy_exact)) & (dy_exact > 0.5) & (dy_exact < max(160.0, 4.0 * v_global))
                if int(ok_dy.sum()) >= 20:
                    idx_all = np.arange(T, dtype=np.float64)
                    v_dy_filled = np.interp(idx_all, idx_all[ok_dy], dy_exact[ok_dy])
                    pad4 = np.pad(v_dy_filled, (4, 4), mode="edge")
                    v_dy_med = np.median(np.lib.stride_tricks.sliding_window_view(pad4, 9), axis=1)
                    dev_mask = np.abs(v_dy_med - v_pw[:T]) > np.maximum(0.8, 0.035 * v_pw[:T])
                    min_ramp_fr = max(8, int(round(fps * 0.2)))
                    d_i = 0
                    while d_i < T:
                        if not dev_mask[d_i]:
                            d_i += 1
                            continue
                        d_j = d_i
                        while d_j < T and dev_mask[d_j]:
                            d_j += 1
                        if (d_j - d_i) >= min_ramp_fr:
                            # Require dense REAL dy_exact measurements inside the span so empty
                            # main-lane gaps (e.g. during solo Side Track walls) interpolated from
                            # 1-2 noisy edge frames NEVER overwrite a clean constant-speed plateau!
                            n_real_dy = int(ok_dy[d_i:d_j].sum())
                            if n_real_dy >= min_ramp_fr and (n_real_dy / float(d_j - d_i)) >= 0.50:
                                r_a = max(0, d_i - 6)
                                r_b = min(T, d_j + 6)
                                v_pw[r_a:r_b] = np.maximum(0.5, v_dy_med[r_a:r_b])
                                is_ramp_pw[r_a:r_b] = True
                        d_i = d_j

                # Per-plateau sub-pixel scroll-tape phase `phi_pw`: removes 144Hz-vs-60fps (±6.94ms)
                # & OBS capture-clock phase jitter inside every constant-speed plateau of SOFLAN videos,
                # WITHOUT mutating `v_pw` or `S_pw` (preserving exact plateau timing on VFR/dup-frame videos).
                S_pw = np.concatenate(([0.0], np.cumsum(v_pw)))
                S_pw_idx = np.arange(len(S_pw), dtype=np.float64)
                phi_pw = np.zeros(len(S_pw), dtype=np.float64)
                min_slope_len = max(30, int(round(fps * 1.0)))
                for f_a, f_b, v_p_val in plat_ranges:
                    p_lo = max(trim_t0, f_a + 4)
                    p_hi = min(trim_t1 + 1, f_b - 4)
                    if p_hi - p_lo < 12:
                        continue
                    # Reject unpaired duplicate-frame 0.0 entries whose following double-step frame is missing
                    # (otherwise cumsum accumulates a spurious -16.7ms step on dup-heavy VFR/screen captures!).
                    vdy_p = valid_dy[p_lo:p_hi].copy() & (~is_ramp_pw[p_lo:p_hi])
                    for k_z in range(len(vdy_p)):
                        t_z = p_lo + k_z
                        if vdy_p[k_z] and dy_exact[t_z] < 0.2:
                            nxt_ok = (
                                (t_z + 1 < p_hi)
                                and valid_dy[t_z + 1]
                                and (not is_ramp_pw[t_z + 1])
                                and (dy_exact[t_z + 1] >= 1.35 * v_p_val)
                            )
                            if not nxt_ok:
                                vdy_p[k_z] = False
                    # Skip phi_pw on VFR/frame-duplicated captures (where frames duplicate WHILE notes are falling);
                    # clean CFR 60fps OBS recordings only have `is_dup` during empty rests (active_dup_frac ~0%).
                    has_n_p = has_main_notes[p_lo:p_hi]
                    if np.any(has_n_p) and float(np.mean(is_dup[p_lo:p_hi][has_n_p])) > 0.015:
                        continue
                    slopes_p: List[Tuple[float, int]] = []
                    runs_p: List[Tuple[int, int]] = []
                    tc_p = 0
                    n_p = len(vdy_p)
                    while tc_p < n_p:
                        if not vdy_p[tc_p]:
                            tc_p += 1
                            continue
                        ts_p = tc_p
                        while tc_p < n_p and vdy_p[tc_p]:
                            tc_p += 1
                        rlen = tc_p - ts_p
                        abs_s, abs_e = p_lo + ts_p, p_lo + tc_p
                        if rlen >= 4:
                            runs_p.append((abs_s, abs_e))
                        if rlen >= min_slope_len:
                            s_r = np.cumsum(dy_exact[abs_s:abs_e])
                            sl_r, _ = np.polyfit(np.arange(rlen, dtype=np.float64), s_r, 1)
                            if abs(sl_r - v_p_val) / max(1.0, v_p_val) <= 0.025:
                                slopes_p.append((float(sl_r), rlen))
                    v_ref_p = (
                        float(np.average([s for s, _ in slopes_p], weights=[w for _, w in slopes_p]))
                        if slopes_p
                        else v_p_val
                    )
                    for abs_s, abs_e in runs_p:
                        dy_run = dy_exact[abs_s:abs_e]
                        nd_m = ~is_dup[abs_s:abs_e]
                        # True single-frame transitions (excluding both dup 0.0 and post-dup 2*v frames):
                        # separates real 144Hz-vs-60fps capture beats from VFR duplicate-frame pairs!
                        if abs_s > 0:
                            prev_nd = ~is_dup[abs_s - 1 : abs_e - 1]
                        else:
                            prev_nd = np.ones(abs_e - abs_s, dtype=bool)
                            if abs_e > 1:
                                prev_nd[1:] = ~is_dup[0 : abs_e - 1]
                        sf_dy = dy_run[nd_m & prev_nd]
                        # Only activate per-run scroll-tape phase correction when single-frame transitions
                        # exhibit real discrete capture jitter (>= 0.15 frame); clean runs stay at phi_pw=0!
                        if len(sf_dy) < 6 or float(np.percentile(np.abs(sf_dy - v_ref_p), 95)) < 0.15 * max(1.0, v_ref_p):
                            continue
                        pr_p = np.cumsum(dy_run - v_ref_p)
                        # Linearly detrend long runs on non-dup frames so tiny 0.02px/fr slope error
                        # can never integrate into a +-10ms ramp over 1000 frames!
                        if int(nd_m.sum()) >= 20:
                            xs_r = np.arange(len(pr_p), dtype=np.float64)
                            sl_pr, ic_pr = np.polyfit(xs_r[nd_m], pr_p[nd_m], 1)
                            pr_det = pr_p - (sl_pr * xs_r + ic_pr)
                            pr_c = pr_det - float(np.median(pr_det[nd_m]))
                        else:
                            pr_c = pr_p - float(np.median(pr_p[nd_m]))
                        if float(np.max(np.abs(pr_c[nd_m]))) / max(1.0, v_ref_p) <= 1.25:
                            phi_pw[abs_s:abs_e] = pr_c

    # 5. Velocity-linked multi-frame note tracker
    shared_tap_h: List[float] = []

    def track_stream(
        runs_by_t: List[List[Tuple[int, int, float, float]]],
        lane_name: str,
        role: str,
        ref_tap_h: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        active: List[Dict[str, Any]] = []
        finished: List[Dict[str, Any]] = []
        prev_u = int(unique_ts[0])
        # Leave clear margin above thick white/gold/metallic judgment bars (often 5..12px tall)
        # so held long-note bodies ALWAYS cross y_head_lim cleanly before clipping against the bar!
        y_bot_clip = min(float(y_scan_lim - 4), float(y_judge_ds) - max(10.0, Y * 0.020))
        # Side-track hit-sparks rise ~14% of gear height above y_judge, clipping yb while held;
        # freeze obs_bot once a track's head enters the hit-spark or judgment-bar margin so held
        # long notes NEVER append stationary clipped yb frames that drag t_hit late or kill 3s+ LNs!
        y_head_lim = (
            min(y_bot_clip, float(Y) * 0.85)
            if role == "side"
            else min(y_bot_clip, float(y_judge_ds) - max(12.0, Y * 0.025))
        )
        full_span_yb_floor = y_head_lim - max(16.0, Y * 0.04)

        for u_idx, t_val in enumerate(unique_ts):
            t = int(t_val)
            dt = t - prev_u
            dy_step = float(frame_dy[t]) if (dt <= 6 and has_measured_dy[t]) else (float(frame_dy[t]) if dt <= 3 else (v_global * dt))
            runs = runs_by_t[t]
            used = [False] * len(runs)
            still_active: List[Dict[str, Any]] = []

            for tr in active:
                age = t - tr["last_t"]
                u_age = u_idx - tr["last_u_idx"]
                is_full_span = (tr["last_yt"] <= 6 and (tr["head_done"] or tr["last_yb"] >= y_head_lim - 6.0))
                # Full-screen solid long notes look pixel-identical across frames, causing `is_dup`
                # to skip many raw frames until the tail appears — use unique-frame age for those!
                # Also tolerate brief 2..6-frame OBS/game micro-stutters (`age <= 7`) when `u_age <= 4`.
                if (u_age > 4) or ((not is_full_span) and age > 7):
                    finished.append(tr)
                    continue
                if tr["last_t"] == prev_u and dt >= 2 and has_measured_dy[t]:
                    pred_shift = max(1.0, float(frame_dy[t]))
                elif use_scroll_tape:
                    pred_shift = max(1.0, float((t_true[t] - t_true[tr["last_t"]]) * v_tape))
                else:
                    pred_shift = dy_step if tr["last_t"] == prev_u else (v_global * age)
                pred_yb = tr["last_yb"] + pred_shift
                pred_yt = tr["last_yt"] + pred_shift
                tol = max(Y * 0.020, 0.35 * pred_shift)
                best_j = -1
                best_err = 1e9
                for j, (yt, yb, yt_f, yb_f) in enumerate(runs):
                    if used[j]:
                        continue
                    if (not tr["head_done"]) and tr["last_yb"] < y_head_lim - 2.0 and yb_f < y_head_lim:
                        err = abs(yb_f - pred_yb)
                    elif tr["last_yt"] <= 6 and (tr["head_done"] or tr["last_yb"] >= y_head_lim - 6.0 or pred_yb >= y_head_lim - 4.0) and yb_f >= full_span_yb_floor:
                        # Long note spanning top-to-judgment-line (including head-crossing & post-dup tail entry!)
                        tail_lim = max(14.0, 2.5 * (v_tape if use_scroll_tape else v_global)) if is_full_span else max(14.0, 2.5 * pred_shift)
                        err = 0.0 if yt <= tail_lim else 1e9
                    else:
                        err = abs(yt_f - pred_yt)
                    if err < tol and err < best_err:
                        best_err = err
                        best_j = j

                if best_j >= 0:
                    yt, yb, yt_f, yb_f = runs[best_j]
                    used[best_j] = True
                    # Physical guard: if a long note's bottom edge stops advancing near the lower highway
                    # (e.g. thick decorative judgment frame or lower cover), freeze obs_bot immediately!
                    if (
                        (not tr["head_done"])
                        and yt <= 6
                        and tr["last_yb"] >= y_head_lim - Y * 0.12
                        and pred_shift >= 4.0
                        and (yb_f - tr["last_yb"]) <= max(2.0, 0.20 * pred_shift)
                    ):
                        tr["head_done"] = True
                        if len(tr["obs_bot"]) >= 2 and abs(tr["obs_bot"][-1][1] - yb_f) <= 2.5:
                            tr["obs_bot"].pop()
                    if yb_f >= y_head_lim:
                        tr["head_done"] = True
                    if (not tr["head_done"]) and (6 < yb_f < y_head_lim):
                        tr["obs_bot"].append((t, yb_f))
                    if 6 < yt_f < y_bot_clip:
                        tr["obs_top"].append((t, yt_f))
                    vis_h = yb_f - yt_f + 1.0
                    tr["max_vis_h"] = max(tr["max_vis_h"], vis_h)
                    if 6 < yt and (not tr["head_done"]) and yb_f < y_head_lim:
                        tr["heights"].append(vis_h)
                    tr["last_t"] = t
                    tr["last_u_idx"] = u_idx
                    tr["last_yt"] = yt_f
                    tr["last_yb"] = yb_f
                    still_active.append(tr)
                else:
                    if (not is_full_span) and (tr["last_yb"] + pred_shift > Y + 8):
                        finished.append(tr)
                    elif u_age <= 2:
                        still_active.append(tr)
                    else:
                        finished.append(tr)

            active = still_active
            for j, (yt, yb, yt_f, yb_f) in enumerate(runs):
                if used[j]:
                    continue
                if yt > Y * 0.72:
                    continue
                head_done_init = (yb_f >= y_head_lim)
                active.append({
                    "obs_bot": [(t, yb_f)] if ((not head_done_init) and (6 < yb_f < y_head_lim)) else [],
                    "obs_top": [(t, yt_f)] if (6 < yt_f < y_bot_clip) else [],
                    "heights": [yb_f - yt_f + 1.0] if ((not head_done_init) and 6 < yt and yb_f < y_head_lim) else [],
                    "max_vis_h": yb_f - yt_f + 1.0,
                    "head_done": head_done_init,
                    "last_t": t,
                    "last_u_idx": u_idx,
                    "last_yt": yt_f,
                    "last_yb": yb_f,
                })
            prev_u = t

        finished.extend(active)

        # Pre-filter to genuine downward-moving note tracks BEFORE estimating tap_h so stationary UI
        # overlays (e.g. center-lane COMBO digits) never collapse tap_h and turn taps into fake longs!
        min_obs = 4
        min_last_y = min(Y * 0.55, y_bot_clip - Y * 0.14)
        min_last_y_beam = min(min_last_y, Y * 0.42)
        valid_tracks: List[Dict[str, Any]] = []
        for tr in finished:
            obs_b = tr["obs_bot"]
            if len(obs_b) < min_obs:
                continue
            # Real falling notes always start in the upper highway and travel downward at note speed;
            # rejects static countdown key guides ("A S D/L ; '", "LEFT/RIGHT Shift") & COMBO digits!
            y_travel = float(obs_b[-1][1] - obs_b[0][1])
            dt_tr = max(1.0, float(obs_b[-1][0] - obs_b[0][0]))
            v_tr = y_travel / dt_tr
            if y_travel < Y * 0.18 or obs_b[0][1] > Y * 0.62:
                continue
            if v_tr < max(1.5, 0.15 * v_global) or v_tr > max(55.0, 2.6 * v_global):
                continue
            if obs_b[-1][1] < min_last_y:
                # Allow tracks cleanly observed across the upper highway before entering a live
                # active-play keybeam (e.g. rapid 1/16 jacks hitting a continuous beam around y=50%)!
                strong_fall = (
                    obs_b[-1][1] >= min_last_y_beam
                    and len(obs_b) >= 6
                    and y_travel >= Y * 0.24
                    and (0.70 * v_global <= v_tr <= 1.35 * v_global)
                )
                if not strong_fall:
                    continue
            valid_tracks.append(tr)

        if role == "main" and len(valid_tracks) >= 8:
            # Real main-lane notes always enter near the top of the visible playfield (automatically
            # adapting to SUDDEN+ top lane covers via the 25th-percentile entry row!). Tracks that
            # materialize out of thin air far below the entry line are mid-highway keybeam/COMBO/BGA ghosts,
            # unless they travel smoothly at exact note scroll speed (0.85..1.15 * v_global across >=4 frames,
            # e.g. emerging after a momentary OBS frame freeze, 8B trigger/keybeam occlusion, or shortened
            # SUDDEN+ highway — whereas non-scrolling BGA/keybeam illusions drift well below 0.85 * v_global).
            y_entry_ref = float(np.percentile([tr["obs_bot"][0][1] for tr in valid_tracks], 25))
            y_entry_strict = y_entry_ref + max(Y * 0.34, 3.5 * v_global)
            y_entry_loose = y_entry_ref + (
                max(Y * 0.48, 4.5 * v_global) if has_translucent_bga else max(Y * 0.65, 5.5 * v_global)
            )
            kept_vt: List[Dict[str, Any]] = []
            for tr in valid_tracks:
                ob = tr["obs_bot"]
                y0_tr = float(ob[0][1])
                if y0_tr <= y_entry_strict:
                    kept_vt.append(tr)
                elif y0_tr <= y_entry_loose and len(ob) >= 4:
                    v_tr = float(ob[-1][1] - ob[0][1]) / max(1.0, float(ob[-1][0] - ob[0][0]))
                    if 0.90 * v_global <= v_tr <= 1.10 * v_global:
                        # Require smooth frame-to-frame motion at v_global, not just an accidental
                        # endpoint average caused by a stationary COMBO digit jumping onto a
                        # downward-expanding keybeam/BGA behind a retreating long-note tail!
                        step_vs = [
                            float(ob[i][1] - ob[i - 1][1]) / max(1.0, float(ob[i][0] - ob[i - 1][0]))
                            for i in range(1, len(ob))
                        ]
                        step_v_med = float(np.median(step_vs))
                        tol_sv = max(1.5, 0.18 * v_global)
                        inlier_frac = sum(1 for sv in step_vs if abs(sv - v_global) <= tol_sv) / max(1, len(step_vs))
                        if (0.88 * v_global <= step_v_med <= 1.12 * v_global) and (inlier_frac >= 0.60):
                            kept_vt.append(tr)
            valid_tracks = kept_vt

        all_h = [float(np.median(tr["heights"])) for tr in valid_tracks if len(tr["heights"]) >= 3]
        if role == "main" and all_h:
            tap_h = float(np.percentile(all_h, 25))
            shared_tap_h.append(tap_h)
        elif role == "trigger" and len(all_h) >= 4:
            # Trigger bars can be >=1.2x taller than thin pencil/pixel main notes (e.g. 26px triggers
            # vs 12..15px main notes); adopt their own tap height when in the tap band (<= 7.5% H)!
            own_tap_h = float(np.percentile(all_h, 20))
            if own_tap_h <= Y * 0.075 and (ref_tap_h is None or own_tap_h >= float(ref_tap_h) * 1.20):
                tap_h = own_tap_h
            else:
                tap_h = float(ref_tap_h) if ref_tap_h is not None else own_tap_h
        elif ref_tap_h is not None:
            tap_h = ref_tap_h
        else:
            tap_h = float(np.percentile(all_h, 25)) if all_h else max(10.0, Y * 0.05)

        out: List[Dict[str, Any]] = []
        for tr in valid_tracks:
            obs_b = tr["obs_bot"]

            if use_scroll_tape:
                tb_idx = np.array([int(p[0]) for p in obs_b], dtype=np.int64)
                yb = np.array([p[1] for p in obs_b], dtype=np.float64)
                # Side track bodies lack a main note's protruding lower bezel (~0.23 * tap_h)
                y_edge_bias = (0.23 * ref_tap_h) if (role == "side" and ref_tap_h is not None) else 0.0
                t_hits = t_true[tb_idx] + (y_judge_ds - (yb + y_edge_bias)) / max(1.0, v_tape)
                t_hit_fr = float(np.median(t_hits))
                v_use = v_tape
            elif S_pw is not None and S_pw_idx is not None:
                # Exact piecewise SOFLAN physics: integrate S_pw(t_obs) + (y_judge - y_obs) across any BPM jumps;
                # if a note's flight crosses a crisp >=15% step-jump boundary `f_jmp` and has >=4 clean post-jump
                # observations, project strictly from post-jump frames so +-1..2fr L1 boundary jitter never biases it!
                tb_idx = np.array([int(p[0]) for p in obs_b], dtype=np.int64)
                yb = np.array([p[1] for p in obs_b], dtype=np.float64)
                if step_jump_frames:
                    for f_jmp in step_jump_frames:
                        if tb_idx[0] < f_jmp <= tb_idx[-1]:
                            post_m = tb_idx >= (f_jmp + 2)
                            if int(post_m.sum()) >= 4:
                                tb_idx = tb_idx[post_m]
                                yb = yb[post_m]
                            break
                y_edge_bias = (0.23 * ref_tap_h) if (role == "side" and ref_tap_h is not None) else 0.0
                s_target = S_pw[tb_idx] + (y_judge_ds - (yb + y_edge_bias))
                t_hits = np.interp(s_target, S_pw, S_pw_idx)
                t_hit_fr = float(np.median(t_hits))
                v_use = float(S_pw[min(len(S_pw) - 1, int(tb_idx[-1]) + 1)] - S_pw[int(tb_idx[-1])])
                if phi_pw is not None:
                    s_target_phi = S_pw[tb_idx] + phi_pw[tb_idx] + (y_judge_ds - (yb + y_edge_bias))
                    t_hit_phi_fr = float(np.median(np.interp(s_target_phi, S_pw, S_pw_idx)))
                else:
                    t_hit_phi_fr = t_hit_fr
            else:
                # 1-parameter median projection using local consensus velocity
                t_mid = float(obs_b[-1][0])
                v_loc = local_velocity_at(t_mid)
                if v_loc <= 1.0:
                    continue
                tb = np.array([p[0] for p in obs_b], dtype=np.float64)
                yb = np.array([p[1] for p in obs_b], dtype=np.float64)
                y_edge_bias = (0.23 * ref_tap_h) if (role == "side" and ref_tap_h is not None) else 0.0
                yb_adj = yb + y_edge_bias
                n_tail = min(len(tb), max(4, int(round(fps * 0.12))))
                v_near, c_near = np.polyfit(tb[-n_tail:], yb_adj[-n_tail:], 1)
                if abs(v_near - v_loc) / max(1.0, v_loc) > 0.06 and 0.25 * v_global < v_near < 3.5 * v_global:
                    t_hit_fr = (y_judge_ds - c_near) / v_near
                    v_use = v_near
                else:
                    t_hits = tb + (y_judge_ds - yb_adj) / v_loc
                    t_hit_fr = float(np.median(t_hits))
                    v_use = v_loc

            t_hit_ms = round(t_hit_fr * (1000.0 / fps), 2)
            t_hit_phi_ms = round(t_hit_phi_fr * (1000.0 / fps), 2) if (not use_scroll_tape and S_pw is not None and S_pw_idx is not None) else t_hit_ms
            if t_hit_ms < 0:
                continue

            med_h = float(np.median(tr["heights"])) if tr["heights"] else float(tr["max_vis_h"])
            max_h = float(tr["max_vis_h"])
            obs_t = tr["obs_top"]
            # Genuine long note: visible body taller than 1.28x main tap height (immune to 1-frame COMBO /
            # keybeam overlap spikes whenever >=4 free-floating height samples confirm med_h <= 1.25*tap_h!),
            # OR tail persisting well beyond a single tap note's crossing time!
            tail_lag = (obs_t[-1][0] - obs_b[-1][0]) if obs_t else 0
            tap_tail_fr = (tap_h + max(0.0, y_bot_clip - y_head_lim)) / max(1.0, v_use)
            min_ln_tail_lag = max(4, int(math.ceil(tap_tail_fr + 2.5)))
            free_tap_confirmed = (len(tr["heights"]) >= 4 and med_h <= tap_h * 1.25)
            tall_by_max = (
                (max_h > tap_h * 1.45)
                if (len(tr["heights"]) < 4)
                else ((not free_tap_confirmed) and (max_h > tap_h * (2.40 if fx_clip_active else 1.45)))
            )
            is_long = (med_h > tap_h * 1.28) or tall_by_max or ((not free_tap_confirmed) and len(obs_t) >= min_obs and tail_lag >= min_ln_tail_lag)
            end_ms = t_hit_ms
            if is_long:
                if len(obs_t) >= 2:
                    if use_scroll_tape:
                        tt_idx = np.array([int(p[0]) for p in obs_t], dtype=np.int64)
                        yt = np.array([p[1] for p in obs_t], dtype=np.float64)
                        t_end_fr = float(np.median(t_true[tt_idx] + (y_judge_ds - yt) / max(1.0, v_tape)))
                    elif S_pw is not None and S_pw_idx is not None:
                        tt_idx = np.array([int(p[0]) for p in obs_t], dtype=np.int64)
                        yt = np.array([p[1] for p in obs_t], dtype=np.float64)
                        s_end = S_pw[tt_idx] + (y_judge_ds - yt)
                        t_end_fr = float(np.median(np.interp(s_end, S_pw, S_pw_idx)))
                    else:
                        tt = np.array([p[0] for p in obs_t], dtype=np.float64)
                        yt = np.array([p[1] for p in obs_t], dtype=np.float64)
                        v_end = local_velocity_at(float(obs_t[-1][0]))
                        t_end_fr = float(np.median(tt + (y_judge_ds - yt) / max(1.0, v_end)))
                    raw_end_ms = t_end_fr * (1000.0 / fps)
                    # Reject false long notes caused by brief 1-frame barline/UI overlap spikes
                    # or tap-height underestimation (scales naturally to tall circular orbs!)
                    tap_dur_ms = (tap_h / max(1.0, v_use)) * (1000.0 / fps)
                    is_false_spike = (
                        (
                            len(obs_t) >= 3
                            and tail_lag < min_ln_tail_lag
                            and (
                                (med_h < Y * 0.060 and (raw_end_ms - t_hit_ms) < 28.0)
                                or (med_h <= tap_h * 1.35 and (raw_end_ms - t_hit_ms) < max(28.0, tap_dur_ms * 1.18))
                            )
                        )
                        or (
                            fx_clip_active
                            and (raw_end_ms - t_hit_ms) < 55.0
                            and med_h <= tap_h * 1.45
                        )
                    )
                    if is_false_spike:
                        is_long = False
                    else:
                        end_ms = round(max(t_hit_ms + 75.0, raw_end_ms), 2)
                else:
                    est_dur = (max(max_h - tap_h, tap_h) / max(1.0, v_use)) * (1000.0 / fps)
                    end_ms = round(t_hit_ms + max(75.0, est_dur), 2)

            out.append({
                "id": 0,
                "lane": lane_name,
                "role": role,
                "kind": "long" if (is_long and end_ms > t_hit_ms + 40.0) else "tap",
                "time_ms": t_hit_ms,
                "end_time_ms": end_ms if (is_long and end_ms > t_hit_ms + 40.0) else t_hit_ms,
                "_t_phi": t_hit_phi_ms,
                "_v_px_ms": round(max(1.0, float(v_use)) * fps / 1000.0, 5),
                "_obs": [(int(p[0]), float(p[1])) for p in obs_b],
                "measure": 0,
                "pos": 0.0,
                "raw_pos": 0.0,
                "subdivision": 4,
                "duration": 0.0,
            })

        # Deduplicate rare double-detections within 35ms AND merge any split long-note fragments
        # whose start falls inside an active long note on the exact same lane!
        out.sort(key=lambda x: x["time_ms"])
        deduped: List[Dict[str, Any]] = []
        for n in out:
            if deduped:
                prev = deduped[-1]
                if abs(n["time_ms"] - prev["time_ms"]) < 35.0:
                    if n["kind"] == "long" and prev["kind"] != "long":
                        deduped[-1] = n
                    elif n["kind"] == "long" and prev["kind"] == "long":
                        prev["end_time_ms"] = max(prev["end_time_ms"], n["end_time_ms"])
                    continue
                # A second note cannot begin on the same lane while a long note is still being held;
                # for 8B triggers (spanning 3 main lanes), also bridge <= 30ms 3-lane chord occlusions.
                ln_gap_tol = 30.0 if (role == "trigger" and n["kind"] == "long") else -18.0
                if prev["kind"] == "long" and n["time_ms"] < prev["end_time_ms"] + ln_gap_tol:
                    if n["kind"] == "long":
                        prev["end_time_ms"] = max(prev["end_time_ms"], n["end_time_ms"])
                    continue
            deduped.append(n)
        return deduped

    parsed_notes: List[Dict[str, Any]] = []
    for k in lane_keys:
        parsed_notes.extend(track_stream(runs_main[k], k, "main"))
    main_tap_ref = float(np.median(shared_tap_h)) if shared_tap_h else None
    for s_name, s_runs in runs_side.items():
        parsed_notes.extend(track_stream(s_runs, s_name, "side", ref_tap_h=main_tap_ref))
    for t_name, t_runs in runs_trig.items():
        parsed_notes.extend(track_stream(t_runs, t_name, "trigger", ref_tap_h=main_tap_ref))

    parsed_notes.sort(key=lambda x: (x["time_ms"], x["lane"]))
    # Drop any spurious notes whose projected hit time falls outside trimmed gameplay window
    trim_start_ms = (trim_t0 / fps) * 1000.0
    trim_end_ms = (trim_t1 / fps) * 1000.0 + 180.0
    parsed_notes = [n for n in parsed_notes if (trim_start_ms - 80.0) <= n["time_ms"] <= trim_end_ms]

    # 5a. Fail-closed per-plateau validation gate for `phi_pw`:
    # Only adopt per-plateau scroll-tape jitter correction on a plateau when it PROVABLY reduces
    # main-note beat-grid scatter (p90 drops >= 0.8ms and median does not worsen), preventing any
    # cumsum glitch from ever regressing clean SOFLAN recordings!
    if phi_pw is not None and pre_plateaus and parsed_notes:
        for f_a, f_b, _vp in plat_ranges:
            t_lo_p = (f_a + 4) * (1000.0 / fps)
            t_hi_p = (f_b - 4) * (1000.0 / fps)
            if t_hi_p - t_lo_p < 2000.0:
                phi_pw[f_a:f_b] = 0.0
                continue
            p_main = [n for n in parsed_notes if n["role"] == "main" and t_lo_p <= n["time_ms"] <= t_hi_p]
            adopt_phi = False
            if len(p_main) >= 20:
                b_p, o_raw = _estimate_bpm_and_offset(p_main, user_bpm=None)
                p_phi_view = [{"time_ms": n["_t_phi"], "kind": n["kind"], "role": n["role"]} for n in p_main]
                _, o_phi = _estimate_bpm_and_offset(p_phi_view, user_bpm=b_p)
                s16_p = (60000.0 / max(1.0, b_p)) / 4.0
                s12_p = (60000.0 / max(1.0, b_p)) / 3.0
                ts_r = np.array([float(n["time_ms"]) for n in p_main], dtype=np.float64)
                ts_p = np.array([float(n["_t_phi"]) for n in p_main], dtype=np.float64)
                er = np.minimum(
                    np.abs(((ts_r - o_raw + s16_p * 0.5) % s16_p) - s16_p * 0.5),
                    np.abs(((ts_r - o_raw + s12_p * 0.5) % s12_p) - s12_p * 0.5),
                )
                ep = np.minimum(
                    np.abs(((ts_p - o_phi + s16_p * 0.5) % s16_p) - s16_p * 0.5),
                    np.abs(((ts_p - o_phi + s12_p * 0.5) % s12_p) - s12_p * 0.5),
                )
                # Exclude genuine 1/24 / 1/32 / 1/48 notes (>12ms from s16 & s12 in BOTH raw and phi)
                # so dense 32nd-note sections don't blind the 144Hz-vs-60fps capture-beat gate (OR keeps regressions in!).
                gm_phi = (er <= 12.0) | (ep <= 12.0)
                if int(gm_phi.sum()) >= 20 and float(gm_phi.mean()) >= 0.72:
                    er_ev, ep_ev = er[gm_phi], ep[gm_phi]
                else:
                    er_ev, ep_ev = er, ep
                med_r, p90_r = float(np.median(er_ev)), float(np.percentile(er_ev, 90))
                med_p, p90_p = float(np.median(ep_ev)), float(np.percentile(ep_ev, 90))
                tail_r = int((er_ev > 6.5).sum())
                tail_p = int((ep_ev > 6.5).sum())
                max_shift_98 = float(np.percentile(np.abs(ts_p - ts_r), 98))
                if (
                    p90_p <= 5.5
                    and med_p <= 1.8
                    and max_shift_98 <= 9.5
                    and (p90_p <= p90_r - 0.8)
                    and (med_p <= med_r + 0.1)
                    and (tail_p <= tail_r)
                ):
                    adopt_phi = True
            if adopt_phi:
                for n in parsed_notes:
                    if t_lo_p <= n["time_ms"] <= t_hi_p:
                        dt_sh = float(n["_t_phi"]) - float(n["time_ms"])
                        n["time_ms"] = float(n["_t_phi"])
                        n["end_time_ms"] = round(max(n["time_ms"], float(n["end_time_ms"]) + dt_sh), 2)
            else:
                phi_pw[f_a:f_b] = 0.0
        parsed_notes.sort(key=lambda x: (x["time_ms"], x["lane"]))
    for n in parsed_notes:
        n.pop("_t_phi", None)

    # 5b. Auto-calibrate Side / Trigger head-edge bias in PIXELS (`dy_px`) relative to simultaneous Main notes:
    # Physical bezel height difference is a constant pixel offset, so converting `dt * v_local -> dy_px` and
    # shifting each note by `bias_px / v_local` stays exact across 2x BPM jumps (e.g. 132->240, 90->162 BPM)!
    main_ts_ref = np.array([n["time_ms"] for n in parsed_notes if n["role"] == "main"], dtype=np.float64)
    v_nom_px_ms = max(0.05, float(v_tape if use_scroll_tape else v_global) * fps / 1000.0)
    if len(main_ts_ref) >= 10:
        for role_cal in ("side", "trigger"):
            role_notes = [n for n in parsed_notes if n["role"] == role_cal]
            if len(role_notes) < 2:
                continue
            deltas_px: List[float] = []
            for rn in role_notes:
                idx_m = int(np.searchsorted(main_ts_ref, rn["time_ms"]))
                best_dt = 1e9
                for cand_i in (idx_m - 1, idx_m):
                    if 0 <= cand_i < len(main_ts_ref):
                        dt_m = rn["time_ms"] - float(main_ts_ref[cand_i])
                        if abs(dt_m) < abs(best_dt):
                            best_dt = dt_m
                if abs(best_dt) <= 18.0:
                    v_rn = float(rn.get("_v_px_ms") or v_nom_px_ms)
                    deltas_px.append(best_dt * v_rn)
            if len(deltas_px) >= 2:
                bias_px = float(np.median(deltas_px))
                spread_px = float(np.median(np.abs(np.array(deltas_px) - bias_px)))
                eq_bias_ms = abs(bias_px) / v_nom_px_ms
                eq_spread_ms = spread_px / v_nom_px_ms
                ok_cal = (2.0 <= eq_bias_ms <= 16.0 and eq_spread_ms <= 2.5) or (
                    len(deltas_px) >= 8 and 1.0 <= eq_bias_ms <= 16.0 and eq_spread_ms <= 1.8
                )
                if ok_cal:
                    for rn in role_notes:
                        v_rn = max(0.05, float(rn.get("_v_px_ms") or v_nom_px_ms))
                        dt_corr_rn = bias_px / v_rn
                        rn["time_ms"] = round(max(0.0, rn["time_ms"] - dt_corr_rn), 2)
                        rn["end_time_ms"] = round(max(rn["time_ms"], rn["end_time_ms"] - dt_corr_rn), 2)
        parsed_notes.sort(key=lambda x: (x["time_ms"], x["lane"]))
    for n in parsed_notes:
        n.pop("_v_px_ms", None)

    # 6. Align simultaneous chord notes within <= 4.5ms to their mean timestamp (removes sub-pixel quantization)
    i = 0
    while i < len(parsed_notes):
        j = i + 1
        while j < len(parsed_notes) and (parsed_notes[j]["time_ms"] - parsed_notes[i]["time_ms"]) <= 4.5:
            j += 1
        if j - i > 1:
            avg_t = round(float(np.mean([parsed_notes[k]["time_ms"] for k in range(i, j)])), 2)
            for k in range(i, j):
                dt_shift = avg_t - parsed_notes[k]["time_ms"]
                parsed_notes[k]["time_ms"] = avg_t
                if parsed_notes[k]["kind"] == "long":
                    parsed_notes[k]["end_time_ms"] = round(parsed_notes[k]["end_time_ms"] + dt_shift, 2)
                else:
                    parsed_notes[k]["end_time_ms"] = avg_t
        i = j

    # 7. Estimate BPM + offset + automatic video SOFLAN (BPM changes from exact 1-frame scroll speed plateaus!)
    detected_bpm_changes: List[Dict[str, Any]] = []
    plateaus: List[Tuple[float, float, float]] = []
    if not use_scroll_tape and parsed_notes:
        # Restrict SOFLAN plateau scan strictly to the active note window (first note .. last note)
        # so empty pre-song / post-song frames before the opening note can never create a bogus M0.125 plateau!
        first_n_fr = max(trim_t0, int(math.floor(parsed_notes[0]["time_ms"] * fps / 1000.0)) - int(round(fps * 0.25)))
        last_n_fr = min(trim_t1, int(math.ceil(parsed_notes[-1]["end_time_ms"] * fps / 1000.0)) + int(round(fps * 0.25)))
        plateaus = _detect_video_soflan_plateaus(
            v_times, v_vals, first_n_fr, max(first_n_fr + 10, last_n_fr), fps, v_global,
            dy_exact=dy_exact, is_dup=is_dup,
        )

    # Collapse sparse/empty noise plateaus (e.g. a 1..3s long-note-only intro with <8 main notes and <12%
    # speed wobble) into their adjacent plateau so empty hold sections never trigger fake SOFLAN ramps!
    if len(plateaus) >= 2 and parsed_notes:
        main_ts = np.array([float(n["time_ms"]) for n in parsed_notes if n.get("role") == "main"], dtype=np.float64)
        changed = True
        while changed and len(plateaus) >= 2:
            changed = False
            for pi_s in range(len(plateaus)):
                ps_s, pe_s, pv_s = plateaus[pi_s]
                n_in = int(np.sum((main_ts >= ps_s) & (main_ts <= pe_s)))
                if n_in >= 8:
                    continue
                # Check if this sparse plateau is a <6-note blip sandwiched between two same-speed plateaus
                # (e.g. 150 -> [0-note 112 blip during long hold] -> 150) — ALWAYS merge regardless of blip speed!
                same_speed_sandwich = (
                    pi_s > 0
                    and pi_s + 1 < len(plateaus)
                    and n_in < 6
                    and abs(plateaus[pi_s - 1][2] - plateaus[pi_s + 1][2]) / max(1.0, plateaus[pi_s - 1][2]) < 0.03
                )
                # Find closest-speed adjacent neighbor
                nbrs = []
                if pi_s > 0:
                    nbrs.append((abs(pv_s - plateaus[pi_s - 1][2]) / max(1.0, plateaus[pi_s - 1][2]), pi_s - 1))
                if pi_s + 1 < len(plateaus):
                    nbrs.append((abs(pv_s - plateaus[pi_s + 1][2]) / max(1.0, plateaus[pi_s + 1][2]), pi_s + 1))
                nbrs.sort()
                # Preserve genuine slow-BPM SOFLAN steps (e.g. 100 -> 90 -> 80) that have >=4 main notes,
                # last >=1.5s, and differ by >=6.5% from neighbors (not an empty hold-only wobble or sandwich blip!)
                is_real_slow_step = (
                    (not same_speed_sandwich)
                    and n_in >= 4
                    and (pe_s - ps_s) >= 1500.0
                    and bool(nbrs)
                    and nbrs[0][0] >= 0.065
                )
                if same_speed_sandwich or ((not is_real_slow_step) and nbrs and nbrs[0][0] < 0.12):
                    ni = (pi_s - 1) if same_speed_sandwich else nbrs[0][1]
                    ns_n, ne_n, nv_n = plateaus[ni]
                    plateaus[ni] = (min(ns_n, ps_s), max(ne_n, pe_s), nv_n)
                    plateaus.pop(pi_s)
                    if pi_s < ni:
                        ni -= 1
                    # Also merge newly adjacent neighbors if they share the same speed (<1.8% diff)
                    if ni > 0 and abs(plateaus[ni][2] - plateaus[ni - 1][2]) / max(1.0, plateaus[ni - 1][2]) < 0.018:
                        a_s, a_e, a_v = plateaus[ni - 1]
                        b_s, b_e, b_v = plateaus[ni]
                        w_a, w_b = max(1.0, a_e - a_s), max(1.0, b_e - b_s)
                        plateaus[ni - 1] = (a_s, b_e, (a_v * w_a + b_v * w_b) / (w_a + w_b))
                        plateaus.pop(ni)
                    elif ni + 1 < len(plateaus) and abs(plateaus[ni][2] - plateaus[ni + 1][2]) / max(1.0, plateaus[ni][2]) < 0.018:
                        a_s, a_e, a_v = plateaus[ni]
                        b_s, b_e, b_v = plateaus[ni + 1]
                        w_a, w_b = max(1.0, a_e - a_s), max(1.0, b_e - b_s)
                        plateaus[ni] = (a_s, b_e, (a_v * w_a + b_v * w_b) / (w_a + w_b))
                        plateaus.pop(ni + 1)
                    changed = True
                    break

    # Constant-BPM sanity gate: if a single constant BPM fits EVERY detected plateau AND all 6 time slices
    # cleanly (global med <= 3.5ms, p85 <= 7.5ms, every plateau with >=8 notes fits within 5.5ms),
    # then any brief speed blip (e.g. COMBO tick or 4-lane LN wall) is noise — stay on exact constant BPM!
    # Checking per-plateau ensures genuine opening/ending/short SOFLANs (Misty Er'A, STOP, Axium Crisis)
    # are NEVER erased by fast main sections in the same time slice!
    if len(plateaus) >= 2 and len(parsed_notes) >= 30:
        cand_bpm, cand_off = _estimate_bpm_and_offset(parsed_notes, user_bpm=base_bpm)
        all_ts = np.array([float(n["time_ms"]) for n in parsed_notes], dtype=np.float64)
        s16 = 60000.0 / max(1.0, cand_bpm) / 4.0
        s12 = 60000.0 / max(1.0, cand_bpm) / 3.0
        e16 = np.abs(((all_ts - cand_off + s16 * 0.5) % s16) - s16 * 0.5)
        e12 = np.abs(((all_ts - cand_off + s12 * 0.5) % s12) - s12 * 0.5)
        e_min = np.minimum(e16, e12)
        g_med = float(np.median(e_min))
        g_p85 = float(np.percentile(e_min, 85))
        if g_med <= 3.5 and g_p85 <= 7.5 and float(np.mean(e_min <= 10.0)) >= 0.88:
            t_lo_g, t_hi_g = float(all_ts[0]), float(all_ts[-1])
            edges = np.linspace(t_lo_g, t_hi_g, 7)
            v_dom_g = max(plateaus, key=lambda p: p[1] - p[0])[2]
            slice_ok = True
            for ps_g, pe_g, _pv_g in plateaus:
                pm = (all_ts >= ps_g + 120.0) & (all_ts <= pe_g - 80.0)
                n_pm = int(pm.sum())
                ratio_g = _pv_g / max(1.0, v_dom_g)
                # Preserve genuine sustained harmonic SOFLANs (e.g. 1/2x half-speed, 2/3x, 3/2x) whose
                # notes also fit 1/16 or 1/12 of the base BPM but clearly hold >=22% different scroll speed!
                is_sustained_harmonic_soflan = (
                    n_pm >= 10
                    and (pe_g - ps_g) >= 1800.0
                    and (ratio_g <= 0.78 or ratio_g >= 1.28)
                )
                if (
                    (n_pm >= 8 and float(np.median(e_min[pm])) > 5.5)
                    or (n_pm >= 1 and ratio_g >= 2.0)
                    or is_sustained_harmonic_soflan
                ):
                    slice_ok = False
                    break
            if slice_ok:
                for si in range(6):
                    sm = (all_ts >= edges[si]) & (all_ts <= edges[si + 1])
                    if int(sm.sum()) >= 8 and float(np.median(e_min[sm])) > 5.5:
                        slice_ok = False
                        break
            if slice_ok:
                plateaus = []

    if len(plateaus) >= 2:
        # Guard against spurious sparse opening plateaus (e.g. residual loading-fade phantom notes or
        # empty countdown frames before real gameplay that would corrupt base_bpm/offset and cascade).
        while len(plateaus) >= 2:
            richest_chk = max(
                plateaus,
                key=lambda p: sum(1 for n in parsed_notes if p[0] <= n["time_ms"] <= p[1]),
            )
            if plateaus[0] is richest_chk:
                break
            open_n_chk = [n for n in parsed_notes if plateaus[0][0] <= n["time_ms"] <= plateaus[0][1]]
            next_n_after = next((float(n["time_ms"]) for n in parsed_notes if n["time_ms"] > plateaus[0][1]), None)
            is_empty_lead = len(open_n_chk) == 0
            is_phantom_lead = (
                1 <= len(open_n_chk) <= 2
                and next_n_after is not None
                and (next_n_after - float(open_n_chk[-1]["time_ms"])) >= 2500.0
            )
            if is_empty_lead or is_phantom_lead:
                if is_phantom_lead and float(open_n_chk[-1]["time_ms"]) <= (trim_t0 / max(1.0, fps)) * 1000.0 + 1800.0:
                    # Drop confirmed key-guide / loading-fade phantom notes that lie before the real chart
                    # so they don't get clamped onto M001+0.0000 with multi-second negative sync error!
                    p0_end_ms = float(plateaus[0][1])
                    parsed_notes = [n for n in parsed_notes if float(n["time_ms"]) > p0_end_ms]
                plateaus.pop(0)
                continue
            ratio_chk = plateaus[0][2] / max(1.0, richest_chk[2])
            if len(open_n_chk) < 10 and (ratio_chk < 0.42 or ratio_chk > 2.30):
                plateaus[1] = (plateaus[0][0], plateaus[1][1], plateaus[1][2])
                plateaus.pop(0)
                continue
            # Also catch sparse long-note-biased openings (e.g. CRAVING 6B 10-note LN intro whose
            # optical-flow velocity reads ~13% low -> fake 131 BPM) when `open_n_chk` locks cleanly
            # onto `plateaus[1]`'s BPM and decisively rejects the velocity-implied BPM!
            if 5 <= len(open_n_chk) < 25 and abs(plateaus[0][2] - plateaus[1][2]) / max(1.0, plateaus[1][2]) >= 0.05:
                next_n_chk = [n for n in parsed_notes if (plateaus[1][0] + 100.0) <= n["time_ms"] <= (plateaus[1][1] - 80.0)]
                if len(next_n_chk) >= 25:
                    b_nxt, off_nxt = _estimate_bpm_and_offset(next_n_chk, user_bpm=None)
                    b_raw0 = b_nxt * (plateaus[0][2] / max(1.0, plateaus[1][2]))
                    if 40.0 <= b_raw0 <= 520.0 and abs(b_raw0 - b_nxt) / max(1.0, b_nxt) >= 0.045:
                        _, off_r0 = _estimate_bpm_and_offset(open_n_chk, user_bpm=b_raw0)
                        o_ts = np.array([float(n["time_ms"]) for n in open_n_chk], dtype=np.float64)
                        s16_n, s12_n = 60000.0 / b_nxt / 4.0, 60000.0 / b_nxt / 3.0
                        en = np.minimum(
                            np.abs(((o_ts - off_nxt + s16_n * 0.5) % s16_n) - s16_n * 0.5),
                            np.abs(((o_ts - off_nxt + s12_n * 0.5) % s12_n) - s12_n * 0.5),
                        )
                        s16_0, s12_0 = 60000.0 / b_raw0 / 4.0, 60000.0 / b_raw0 / 3.0
                        e0 = np.minimum(
                            np.abs(((o_ts - off_r0 + s16_0 * 0.5) % s16_0) - s16_0 * 0.5),
                            np.abs(((o_ts - off_r0 + s12_0 * 0.5) % s12_0) - s12_0 * 0.5),
                        )
                        med_n, p90_n = float(np.median(en)), float(np.percentile(en, 90))
                        med_0, p90_0 = float(np.median(e0)), float(np.percentile(e0, 90))
                        # Also check quarter-beat/eighth-beat phasor coherence on LN-heavy openings where
                        # low optical-flow velocity adds a constant projection shift to all LN timestamps!
                        ln_frac_0 = sum(1 for n in open_n_chk if n.get("kind") == "long") / float(len(open_n_chk))
                        def _coh12(b_v: float) -> float:
                            av = o_ts * (2.0 * math.pi / (60000.0 / b_v))
                            return 0.65 * float(abs(np.mean(np.exp(1j * av)))) + 0.35 * float(abs(np.mean(np.exp(1j * (2.0 * av)))))
                        is_ln_drag_match = (
                            ln_frac_0 >= 0.70
                            and plateaus[0][2] < plateaus[1][2]
                            and _coh12(b_nxt) >= 0.80
                            and _coh12(b_nxt) >= _coh12(b_raw0) + 0.35
                        )
                        if (
                            (med_n <= 2.5 and p90_n <= 5.5 and (med_n + 2.5 < med_0) and (p90_n < 0.55 * p90_0))
                            or is_ln_drag_match
                        ):
                            plateaus[1] = (plateaus[0][0], plateaus[1][1], plateaus[1][2])
                            plateaus.pop(0)
                            continue
            break

    barline_hybrid_active = False
    barline_count = 0
    barline_ops: List[str] = []

    if len(plateaus) >= 2:
        # Build clean per-frame velocity signal `v_frame_s` from non-duplicate `dy_exact`
        # so ramp detection can distinguish genuine continuous ramps from crisp 1-frame step SOFLANs & empty gaps.
        v_frame_s = np.full(len(dy_exact), np.nan, dtype=np.float64)
        last_u_s = -1
        for t_s_i in range(trim_t0, min(trim_t1 + 1, len(dy_exact))):
            if is_dup[t_s_i]:
                continue
            if last_u_s >= 0 and not np.isnan(dy_exact[t_s_i]) and dy_exact[t_s_i] > 0.5:
                dt_u_s = t_s_i - last_u_s
                if 1 <= dt_u_s <= 4:
                    v_frame_s[t_s_i] = float(dy_exact[t_s_i]) / float(dt_u_s)
            last_u_s = t_s_i

        # SOFLAN song: estimate base_bpm from a SINGLE contiguous plateau — NEVER pool disjoint plateaus
        # separated by a mid-song SOFLAN, because the intervening speed change shifts global beat phase
        # and would bend an exact integer BPM (e.g. Axium Crisis 170.0 -> 170.1 across its 85..95s slowdown)!
        v_open = plateaus[0][2]
        open_notes = [n for n in parsed_notes if plateaus[0][0] <= n["time_ms"] <= plateaus[0][1]]

        if base_bpm is not None:
            eff_bpm = float(base_bpm)
            _, eff_offset = _estimate_bpm_and_offset(open_notes or parsed_notes, user_bpm=eff_bpm)
        elif len(open_notes) >= 35 and (open_notes[-1]["time_ms"] - open_notes[0]["time_ms"]) >= 8000.0:
            eff_bpm, eff_offset = _estimate_bpm_and_offset(open_notes, user_bpm=None)
            # Slow-opening octave check: a slow <100 BPM opening (e.g. STOP 90 -> 162 BPM) can be
            # octave-doubled (180 -> 325 BPM) by the [100..215] BPM range bonus on `open_notes`.
            # Cross-check against the dominant plateau whenever implied dominant BPM exceeds 250!
            richest_o = max(
                plateaus,
                key=lambda p: sum(1 for n in parsed_notes if p[0] <= n["time_ms"] <= p[1]),
            )
            if richest_o is not plateaus[0] and (richest_o[2] / max(1.0, v_open)) >= 1.35:
                implied_dom = eff_bpm * (richest_o[2] / max(1.0, v_open))
                if implied_dom > 250.0:
                    dom_ns = [n for n in parsed_notes if richest_o[0] <= n["time_ms"] <= richest_o[1]]
                    if len(dom_ns) >= 80:
                        dom_bpm_chk, _ = _estimate_bpm_and_offset(dom_ns, user_bpm=None)
                        if 0.47 <= (dom_bpm_chk / max(1.0, implied_dom)) <= 0.53:
                            raw_half = dom_bpm_chk * (v_open / max(1.0, richest_o[2]))
                            eff_bpm = float(round(raw_half)) if abs(raw_half - round(raw_half)) <= 0.45 else (round(raw_half * 2.0) / 2.0)
                            _, eff_offset = _estimate_bpm_and_offset(open_notes, user_bpm=eff_bpm)
        else:
            richest_p = max(
                plateaus,
                key=lambda p: sum(1 for n in parsed_notes if p[0] <= n["time_ms"] <= p[1]),
            )
            base_notes = [n for n in parsed_notes if richest_p[0] <= n["time_ms"] <= richest_p[1]]
            eff_bpm_dom, _ = _estimate_bpm_and_offset(base_notes or parsed_notes, user_bpm=None)
            raw_open_bpm = eff_bpm_dom * (v_open / max(1.0, richest_p[2]))
            while raw_open_bpm > 520.0:
                raw_open_bpm *= 0.5
            # Sanity gate: a sparse opening plateau must not bend base_bpm outside [0.5, 2.0]x dominant plateau
            if len(open_notes) < 20 and (
                raw_open_bpm < 0.50 * eff_bpm_dom
                or raw_open_bpm > 2.00 * eff_bpm_dom
                or raw_open_bpm < 55.0
            ):
                raw_open_bpm = eff_bpm_dom
            eff_bpm = float(round(raw_open_bpm)) if abs(raw_open_bpm - round(raw_open_bpm)) <= 0.45 else (round(raw_open_bpm * 2.0) / 2.0)
            _, eff_offset = _estimate_bpm_and_offset(open_notes if len(open_notes) >= 8 else (base_notes or parsed_notes), user_bpm=eff_bpm)

        # Build piecewise-linear musical timing segments from exact 1-frame speed plateaus!
        # Because `ps_ms` is now accurate to +-1 frame (+-16ms, << 1/8 beat ~200ms!),
        # snapping `seg_start_m` directly to the nearest 1/8 beat (0.125 measure) around `ps_ms`
        # nails BOTH transition measure AND BPM to exact official values with zero drift cascade!
        soflan_segs: List[Dict[str, Any]] = []
        plat_seg_idx: List[int] = []
        cur_m_abs = 0.0
        cur_t_ms = eff_offset
        for pi, (ps_ms, pe_ms, pv) in enumerate(plateaus):
            if pi == 0:
                bpm_i = float(eff_bpm)
                seg_start_t = eff_offset
                seg_start_m = 0.0
            else:
                raw_bpm = float(eff_bpm) * (pv / max(1.0, v_open))
                # Snap to exact integer BPM when within 0.45 BPM (DJMAX BPMs are almost always integers!)
                if abs(raw_bpm - round(raw_bpm)) <= 0.45:
                    bpm_i = float(round(raw_bpm))
                else:
                    bpm_i = round(raw_bpm * 2.0) / 2.0
                bpm_i = max(15.0, min(640.0, bpm_i))

                # Refine `bpm_i` via local phase coherence ONLY on long plateaus (>= 2.5s, >= 12 notes)
                plat_notes = [n for n in parsed_notes if (ps_ms + 120.0) <= n["time_ms"] <= (pe_ms - 80.0)]
                if len(plat_notes) >= 12:
                    p_ts = np.array(sorted(set(round(float(n["time_ms"]), 1) for n in plat_notes)), dtype=np.float64)
                    if len(p_ts) >= 8 and (p_ts[-1] - p_ts[0]) >= 2500.0:
                        best_b_loc, best_c_loc = bpm_i, -1.0
                        for db in np.linspace(-1.0, 1.0, 21):
                            bc = round(bpm_i + db, 1)
                            if bc < 20.0:
                                continue
                            bms = 60000.0 / bc
                            a1 = p_ts * (2.0 * math.pi / bms)
                            sc_b = 0.5 * float(abs(np.mean(np.exp(1j * a1)))) + 0.3 * float(abs(np.mean(np.exp(1j * 2.0 * a1)))) + 0.2 * float(abs(np.mean(np.exp(1j * 4.0 * a1))))
                            if abs(bc - round(bc)) < 1e-6:
                                sc_b += 0.025
                            if sc_b > best_c_loc:
                                best_c_loc = sc_b
                                best_b_loc = bc
                        if abs(best_b_loc - bpm_i) <= 0.8:
                            bpm_i = best_b_loc

                prev_ms_per_m = (60000.0 / soflan_segs[-1]["bpm"]) * 4.0
                raw_m_abs = cur_m_abs + max(0.0, ps_ms - cur_t_ms) / prev_ms_per_m
                # Prefer exact quarter-beat (1/4-measure) transitions whenever within +-0.08 measure
                # (DJMAX BPM changes overwhelmingly land on quarter-beats; avoiding spurious odd 1/8 snaps
                # prevents half-beat phase inversion that shifts 1/12 triplets -> 1/48 and breaks e4 tracking!).
                q4_m = max(cur_m_abs + 0.25, round(raw_m_abs * 4.0) / 4.0)
                q8_m = max(cur_m_abs + 0.125, round(raw_m_abs * 8.0) / 8.0)
                if abs(raw_m_abs - q4_m) <= 0.08:
                    seg_start_m = q4_m
                else:
                    seg_start_m = q8_m
                seg_start_t = cur_t_ms + (seg_start_m - cur_m_abs) * prev_ms_per_m

                # If an odd 1/8-measure snap puts a plateau's notes half a beat off quarter-beat (`true_off`)
                # while the nearest 1/4-measure snap aligns both quarter-beat and 1/16 phase cleanly, snap to 1/4!
                if len(plat_notes) >= 10 and abs(((seg_start_m * 4.0) % 1.0) - 0.5) < 0.05:
                    nb_chk = 60000.0 / bpm_i
                    n16_chk = nb_chk * 0.25
                    _, toff_chk = _estimate_bpm_and_offset(plat_notes, user_bpm=bpm_i)
                    pts_q = np.array([float(n["time_ms"]) for n in plat_notes], dtype=np.float64)
                    exp_q8 = seg_start_t + 0.5 * nb_chk
                    qerr_8 = abs(((exp_q8 - toff_chk + nb_chk * 0.5) % nb_chk) - nb_chk * 0.5)
                    if qerr_8 > 0.25 * nb_chk:
                        best_q4_m, best_q4_t, best_q4_e = seg_start_m, seg_start_t, 1e9
                        for dk4 in (0, -1, 1):
                            cm4 = max(cur_m_abs + 0.25, q4_m + dk4 * 0.25)
                            ct4 = cur_t_ms + (cm4 - cur_m_abs) * prev_ms_per_m
                            qerr_4 = abs(((ct4 - toff_chk + nb_chk * 0.5) % nb_chk) - nb_chk * 0.5)
                            if qerr_4 <= 0.15 * nb_chk:
                                e16_4 = float(np.median(np.abs(((pts_q - ct4 + n16_chk * 0.5) % n16_chk) - n16_chk * 0.5)))
                                if e16_4 <= 4.5 and e16_4 < best_q4_e:
                                    best_q4_e = e16_4
                                    best_q4_m = cm4
                                    best_q4_t = ct4
                        if best_q4_e <= 4.5:
                            seg_start_m = best_q4_m
                            seg_start_t = best_q4_t

                # Ramp-recovery XMOD integral resolver: ONLY trigger when the notes in a long stable plateau
                # (>=3s, >=12 notes) are genuinely OFF `seg_start_t`'s 1/16-beat grid (median |err16| > 4.2ms),
                # OR when an odd 1/8-measure snap inverted quarter-beat (`e4`) phase by half a beat.
                # Distinguish genuine continuous ramps (real intermediate-velocity frames in `v_frame_s`)
                # from crisp step-SOFLANs or empty-gap transitions so clean steps are NEVER shredded into micro-steps!
                if (pe_ms - ps_ms) >= 3000.0 and len(plat_notes) >= 12:
                    new_beat_ms = 60000.0 / bpm_i
                    new_16_ms = new_beat_ms * 0.25
                    frac_q = (seg_start_m * 4.0) % 1.0
                    expected_q_t = seg_start_t + ((1.0 - frac_q) % 1.0) * new_beat_ms
                    p_ts_chk = np.array([float(n["time_ms"]) for n in plat_notes], dtype=np.float64)
                    e16_chk = ((p_ts_chk - expected_q_t + new_16_ms * 0.5) % new_16_ms) - new_16_ms * 0.5
                    med_e16_existing = float(np.median(np.abs(e16_chk)))
                    _, true_off = _estimate_bpm_and_offset(plat_notes, user_bpm=bpm_i)
                    q_err_existing = abs(((expected_q_t - true_off + new_beat_ms * 0.5) % new_beat_ms) - new_beat_ms * 0.5)
                    half_beat_inverted = (frac_q > 0.01) and (q_err_existing > 0.25 * new_beat_ms)
                    # Also detect a 1/16-measure quarter-beat phase shift (e.g. after an unsegmented <0.55s speed dip)
                    # where `med_e16 == 0` hides the shift, <35% of notes land on 1/4 or 1/8, and `true_off` jumps
                    # 1/8 alignment by >= +25% (preventing 1/12 triplets from cascading onto 1/48!).
                    new_8_ms = new_beat_ms * 0.5
                    e8_cur = np.abs(((p_ts_chk - expected_q_t + new_8_ms * 0.5) % new_8_ms) - new_8_ms * 0.5)
                    e8_true = np.abs(((p_ts_chk - true_off + new_8_ms * 0.5) % new_8_ms) - new_8_ms * 0.5)
                    frac8_cur = float(np.mean(e8_cur <= 6.0))
                    frac8_true = float(np.mean(e8_true <= 6.0))
                    q16_shifted = (q_err_existing >= 0.20 * new_beat_ms) and (frac8_cur < 0.35) and (frac8_true >= frac8_cur + 0.25)
                    if med_e16_existing > 4.2 or half_beat_inverted or q16_shifted:
                        # Find the last stable pre-ramp plateau index `a_idx` without walking back over crisp step plateaus!
                        a_idx = pi - 1
                        while a_idx > 0 and (plateaus[a_idx][1] - plateaus[a_idx][0]) < 4500.0:
                            pa_s, pa_e, _pa_v = plateaus[a_idx]
                            fa_a = max(trim_t0, int(round(pa_s * fps / 1000.0)) + 2)
                            fb_a = min(len(v_frame_s), int(round(pa_e * fps / 1000.0)) - 2)
                            vf_a = v_frame_s[fa_a:fb_a] if fb_a > fa_a else np.empty(0)
                            vf_a_ok = vf_a[~np.isnan(vf_a)]
                            is_flat_v = False
                            if len(vf_a_ok) >= 8:
                                q25_a, q75_a = np.percentile(vf_a_ok, [25, 75])
                                if (q75_a - q25_a) / max(1.0, float(np.median(vf_a_ok))) < 0.025:
                                    is_flat_v = True
                            if is_flat_v:
                                a_notes = [n for n in parsed_notes if (pa_s + 80.0) <= n["time_ms"] <= (pa_e - 60.0)]
                                if len(a_notes) < 6:
                                    break
                                a_seg_chk = plat_seg_idx[a_idx] if a_idx < len(plat_seg_idx) else min(a_idx, len(soflan_segs) - 1)
                                a_bpm_chk = float(soflan_segs[a_seg_chk]["bpm"])
                                _, a_off_chk = _estimate_bpm_and_offset(a_notes, user_bpm=a_bpm_chk)
                                a_16 = (60000.0 / max(1.0, a_bpm_chk)) * 0.25
                                a_ts = np.array([float(n["time_ms"]) for n in a_notes], dtype=np.float64)
                                a_e16 = np.abs(((a_ts - a_off_chk + a_16 * 0.5) % a_16) - a_16 * 0.5)
                                if float(np.median(a_e16)) <= 3.5:
                                    break
                            a_idx -= 1

                        a_seg_i = plat_seg_idx[a_idx] if a_idx < len(plat_seg_idx) else min(a_idx, len(soflan_segs) - 1)
                        anchor_seg = soflan_segs[a_seg_i]
                        anchor_bpm = float(anchor_seg["bpm"])
                        v_a = float(plateaus[a_idx][2])
                        v_i = float(pv)
                        v_dir = 1.0 if (v_i > v_a) else -1.0
                        dv_abs = abs(v_i - v_a)
                        v_lo_mid = min(v_a, v_i) + 0.15 * dv_abs
                        v_hi_mid = max(v_a, v_i) - 0.15 * dv_abs
                        f_chk0 = max(trim_t0, int(round((plateaus[a_idx][1] - 500.0) * fps / 1000.0)))
                        f_chk1 = min(len(v_frame_s), int(round((ps_ms + 1500.0) * fps / 1000.0)))
                        vf_mid_win = v_frame_s[f_chk0:f_chk1] if f_chk1 > f_chk0 else np.empty(0)
                        mid_idx = np.where((~np.isnan(vf_mid_win)) & (vf_mid_win >= v_lo_mid) & (vf_mid_win <= v_hi_mid))[0]
                        is_real_ramp = False
                        if (
                            med_e16_existing > 4.2
                            and abs(bpm_i - anchor_bpm) / max(1.0, anchor_bpm) >= 0.04
                            and len(mid_idx) >= 12
                            and (float(mid_idx[-1] - mid_idx[0]) / max(1.0, fps)) >= 0.45
                        ):
                            # Require BOTH dense intermediate frames (>=50% of valid frames in span) AND
                            # genuine monotonic velocity progression (rules out scattered step noise & flat intermediate steps!)
                            span_vf = vf_mid_win[mid_idx[0] : mid_idx[-1] + 1]
                            span_ok = span_vf[~np.isnan(span_vf)]
                            if len(span_ok) >= 12 and (len(mid_idx) / float(len(span_ok))) >= 0.50:
                                k_third = max(3, len(span_ok) // 3)
                                v_first_med = float(np.median(span_ok[:k_third]))
                                v_last_med = float(np.median(span_ok[-k_third:]))
                                if ((v_last_med - v_first_med) * v_dir) >= 0.25 * dv_abs:
                                    is_real_ramp = True

                        if is_real_ramp:
                            # Genuine continuous acceleration/deceleration ramp: locate exact ramp start/end from `v_frame_s`
                            anchor_mpm = (60000.0 / anchor_bpm) * 4.0
                            f_s_lo = max(trim_t0, int(round(max(anchor_seg["start_ms"] + 200.0, plateaus[a_idx][1] - 1500.0) * fps / 1000.0)))
                            f_s_hi = min(len(v_frame_s), int(round((ps_ms + 500.0) * fps / 1000.0)))
                            ramp_start_approx_ms = max(anchor_seg["start_ms"] + 200.0, plateaus[a_idx][1] - 1200.0)
                            if f_s_hi > f_s_lo + 4:
                                vf_st = v_frame_s[f_s_lo:f_s_hi]
                                st_valid = np.where(~np.isnan(vf_st))[0]
                                for vi_k in range(len(st_valid) - 2):
                                    vals3 = vf_st[st_valid[vi_k : vi_k + 3]]
                                    dev3 = ((vals3 - v_a) * v_dir) > (0.025 * v_a)
                                    if int(dev3.sum()) >= 2:
                                        f_dev_start = f_s_lo + int(st_valid[vi_k])
                                        ramp_start_approx_ms = max(anchor_seg["start_ms"] + 200.0, f_dev_start * (1000.0 / fps) - 80.0)
                                        break
                            m_ramp_0 = math.floor((anchor_seg["start_m"] + (ramp_start_approx_ms - anchor_seg["start_ms"]) / anchor_mpm) * 2.0) / 2.0
                            m_ramp_0 = max(anchor_seg["start_m"] + 0.5, m_ramp_0)
                            t_ramp_0 = anchor_seg["start_ms"] + (m_ramp_0 - anchor_seg["start_m"]) * anchor_mpm

                            # Locate FIRST sustained settlement where `v_frame_s` stays within 2.5% of `v_i`
                            # for 8 consecutive valid frames (immune to single-frame tracking glitches later in the plateau!).
                            t_scan_max = min(pe_ms - 200.0, ps_ms + 8000.0)
                            f_e_lo = max(trim_t0, int(round(max(t_ramp_0, ps_ms - 500.0) * fps / 1000.0)))
                            f_e_hi = min(len(v_frame_s), int(round(t_scan_max * fps / 1000.0)))
                            t_v_settle: Optional[float] = None
                            if f_e_hi > f_e_lo + 10:
                                vf_en = v_frame_s[f_e_lo:f_e_hi]
                                en_valid = np.where(~np.isnan(vf_en))[0]
                                if len(en_valid) >= 8:
                                    en_vals = vf_en[en_valid]
                                    in_band = np.abs(en_vals - v_i) <= (0.025 * v_i)
                                    run_ok = 0
                                    for ei_k in range(len(in_band)):
                                        if in_band[ei_k]:
                                            run_ok += 1
                                            if run_ok >= 8:
                                                t_v_settle = (f_e_lo + int(en_valid[ei_k - 7])) * (1000.0 / fps)
                                                break
                                        else:
                                            run_ok = 0

                            # Integrate actual `dy_exact` from `t_ramp_0` across the full ramp until plateau `pi` settles
                            f_r0 = max(trim_t0, int(math.floor(t_ramp_0 * fps / 1000.0)) - 15)
                            f_r1 = min(trim_t1, int(math.ceil(t_scan_max * fps / 1000.0)))
                            if f_r1 > f_r0 + 30:
                                dy_r = dy_exact[f_r0 : f_r1 + 1].copy()
                                # Guard against duplicate-frame 0.0 whose paired double-step frame was NaN
                                for rk in range(len(dy_r)):
                                    if not np.isnan(dy_r[rk]) and dy_r[rk] < 0.2:
                                        nxt = dy_r[rk + 1] if (rk + 1 < len(dy_r)) else np.nan
                                        if np.isnan(nxt) or nxt < 1.35 * min(v_open, pv):
                                            dy_r[rk] = np.nan
                                nans_r = np.isnan(dy_r)
                                if int((~nans_r).sum()) >= 15:
                                    idx_r = np.arange(len(dy_r), dtype=np.float64)
                                    dy_r[nans_r] = np.interp(idx_r[nans_r], idx_r[~nans_r], dy_r[~nans_r])
                                    S_r = np.cumsum(dy_r)
                                    px_per_meas = 4.0 * v_open * fps * (60.0 / float(eff_bpm))
                                    s_at_t0 = float(np.interp(t_ramp_0 * fps / 1000.0 - f_r0, idx_r, S_r))
                                    # Locate where the ramp has ACTUALLY finished settling onto plateau `pi`'s exact
                                    # `true_off` 1/16-beat grid, using `t_v_settle` strictly as an upper cap (never pushing `t_chk` late!).
                                    t_probe_cap = min(pe_ms - 100.0, max(ps_ms + 600.0, t_v_settle + 600.0)) if t_v_settle is not None else min(pe_ms - 100.0, ps_ms + 4000.0)
                                    t_probe_end = t_probe_cap
                                    t_chk = ps_ms
                                    while t_chk <= min(t_scan_max - 1500.0, t_probe_cap):
                                        win_ns = [float(n["time_ms"]) for n in plat_notes if t_chk <= n["time_ms"] <= t_chk + 1500.0]
                                        if len(win_ns) >= 4:
                                            w_arr = np.array(win_ns, dtype=np.float64)
                                            w_e16 = np.abs(((w_arr - true_off + new_16_ms * 0.5) % new_16_ms) - new_16_ms * 0.5)
                                            if float(w_e16[0]) <= 4.0 and float(np.percentile(w_e16, 85)) <= 4.5:
                                                t_probe_end = min(t_probe_cap, t_chk + 400.0)
                                                break
                                        t_chk += 200.0
                                    s_at_end = float(np.interp(t_probe_end * fps / 1000.0 - f_r0, idx_r, S_r))
                                    dm_total = (s_at_end - s_at_t0) / max(1.0, px_per_meas)
                                    # Use 1/4-measure (1-beat) total span quantization so short odd-beat ramps
                                    # (e.g. 3-beat decel 185->175) never force 4 beats into 3 beats and overshoot BPM!
                                    n_q_steps = max(2, int(round(dm_total * 4.0)))
                                    dm_exact_m = n_q_steps * 0.25
                                    t_end_raw = float(np.interp(s_at_t0 + dm_exact_m * px_per_meas, S_r, idx_r) + f_r0) * (1000.0 / fps)
                                    m_end_exact = m_ramp_0 + dm_exact_m
                                    k_q_end = int(round((t_end_raw - true_off) / new_beat_ms))
                                    t_end_exact = true_off + k_q_end * new_beat_ms
                                    # If `true_off` is half a beat (1/8-measure) out of phase with a short ramp's
                                    # continuous downbeat (e.g. pickup-shifted songs like Krush/CRAVING), snap to
                                    # the exact half-beat grid point instead of ripping `t_end_exact` by +-0.5 beat!
                                    if n_q_steps <= 12 and abs(t_end_exact - t_end_raw) > 0.36 * new_beat_ms:
                                        k_h_end = int(round((t_end_raw - true_off) / (0.5 * new_beat_ms)))
                                        t_end_half = true_off + k_h_end * (0.5 * new_beat_ms)
                                        if abs(t_end_half - t_end_raw) < 0.14 * new_beat_ms:
                                            t_end_exact = t_end_half
                                    # Re-align `dm_exact_m` if `t_end_exact` snapped by ~1 beat relative to XMOD integral
                                    s_at_end_exact = float(np.interp(t_end_exact * fps / 1000.0 - f_r0, idx_r, S_r))
                                    n_q_aligned = max(2, int(round(((s_at_end_exact - s_at_t0) / max(1.0, px_per_meas)) * 4.0)))
                                    if abs(n_q_aligned - n_q_steps) == 1:
                                        n_q_steps = n_q_aligned
                                        dm_exact_m = n_q_steps * 0.25
                                        m_end_exact = m_ramp_0 + dm_exact_m
                                    # Adaptive 0.5m / 0.25m chunking driven by actual XMOD integral curvature:
                                    # split a 0.5m chunk into two 0.25m (1-beat) steps ONLY when midpoint curvature
                                    # exceeds 3.5ms, eliminating 10..16ms curved-ramp residuals while keeping gentle ramps lean!
                                    s_span = max(1.0, s_at_end_exact - s_at_t0)
                                    q_ts_all = [t_ramp_0]
                                    for kq in range(1, n_q_steps):
                                        s_q = s_at_t0 + s_span * (kq / float(n_q_steps))
                                        q_ts_all.append(float(np.interp(s_q, S_r, idx_r) + f_r0) * (1000.0 / fps))
                                    q_ts_all.append(t_end_exact)
                                    b_prev_r = float(anchor_seg["bpm"])
                                    b_next_r = 60000.0 / max(1.0, float(new_beat_ms))
                                    q_ts_all, ramp_refined = _refine_ramp_knots_with_notes(
                                        q_ts_all,
                                        parsed_notes,
                                        max(15.0, 0.94 * min(b_prev_r, b_next_r)),
                                        min(640.0, 1.06 * max(b_prev_r, b_next_r)),
                                    )
                                    q_ts_all = _project_monotonic_ramp_knots(q_ts_all, b_prev_r, b_next_r, parsed_notes)
                                    curv_thr_r5 = 1.8 if ramp_refined else 3.5
                                    chunk_ms: List[float] = []
                                    step_ts: List[float] = [t_ramp_0]
                                    qi = 0
                                    while qi < n_q_steps:
                                        if qi + 2 <= n_q_steps:
                                            mid_lin = 0.5 * (q_ts_all[qi] + q_ts_all[qi + 2])
                                            if abs(q_ts_all[qi + 1] - mid_lin) > curv_thr_r5:
                                                chunk_ms.extend([0.25, 0.25])
                                                step_ts.extend([q_ts_all[qi + 1], q_ts_all[qi + 2]])
                                            else:
                                                chunk_ms.append(0.5)
                                                step_ts.append(q_ts_all[qi + 2])
                                            qi += 2
                                        else:
                                            chunk_ms.append(0.25)
                                            step_ts.append(q_ts_all[qi + 1])
                                            qi += 1

                                    # Trim previous coarse ramp segments after `a_seg_i`
                                    soflan_segs = soflan_segs[: a_seg_i + 1]
                                    detected_bpm_changes = [bc for bc in detected_bpm_changes if bc["measure"] <= anchor_seg["start_m"] + 1e-6]

                                    # Emit piecewise ramp steps with strict running-clock continuity
                                    # so reconstructing timestamps from `detected_bpm_changes` alone hits `t_end_exact` at 0.00ms.
                                    seg_t_acc = t_ramp_0
                                    m_k = m_ramp_0
                                    for sk, cm in enumerate(chunk_ms):
                                        dt_k = step_ts[sk + 1] - seg_t_acc
                                        if dt_k <= 60.0:
                                            seg_t_acc += (cm * 240000.0) / float(soflan_segs[-1]["bpm"])
                                            m_k += cm
                                            continue
                                        bpm_k = float(round((cm * 240000.0) / dt_k, 2))
                                        bpm_k = max(15.0, min(640.0, bpm_k))
                                        thresh = 0.3 if (sk == len(chunk_ms) - 1) else 0.8
                                        if abs(bpm_k - soflan_segs[-1]["bpm"]) >= thresh:
                                            soflan_segs.append({"start_ms": seg_t_acc, "start_m": m_k, "bpm": bpm_k, "is_ramp_step": True})
                                            detected_bpm_changes.append({"measure": round(float(m_k), 4), "bpm": bpm_k, "is_ramp_step": True})
                                        seg_t_acc += (cm * 240000.0) / float(soflan_segs[-1]["bpm"])
                                        m_k += cm

                                    seg_start_m = m_end_exact
                                    seg_start_t = seg_t_acc
                        else:
                            # NOT a continuous ramp (crisp step or empty-gap transition): NEVER shred into 0.5m micro-steps!
                            # 1) First test nearby 1/4-measure snaps (+-2 beats) around `raw_m_abs` requiring BOTH
                            #    1/16 alignment (<=3.5ms) AND quarter-beat phase alignment (`q_err <= 0.15 * beat`).
                            best_m_snap, best_t_snap, best_e16_snap = seg_start_m, seg_start_t, 1e9
                            base_4 = round(raw_m_abs * 4.0) / 4.0
                            cand_list = [max(cur_m_abs + 0.25, base_4 + dk * 0.25) for dk in (0, -1, 1, -2, 2)]
                            cand_list += [max(cur_m_abs + 0.125, base_4 + dk * 0.125) for dk in (-1, 1)]
                            for cand_m in cand_list:
                                cand_t = cur_t_ms + (cand_m - cur_m_abs) * prev_ms_per_m
                                frac_c = (cand_m * 4.0) % 1.0
                                exp_q_c = cand_t + ((1.0 - frac_c) % 1.0) * new_beat_ms
                                q_err_c = abs(((exp_q_c - true_off + new_beat_ms * 0.5) % new_beat_ms) - new_beat_ms * 0.5)
                                if q_err_c > 0.15 * new_beat_ms:
                                    continue
                                e16_c = np.abs(((p_ts_chk - exp_q_c + new_16_ms * 0.5) % new_16_ms) - new_16_ms * 0.5)
                                med_c = float(np.median(e16_c))
                                pen_c = 0.0 if frac_c < 0.01 else 0.5
                                if med_c + pen_c < best_e16_snap:
                                    best_e16_snap = med_c + pen_c
                                    best_m_snap = cand_m
                                    best_t_snap = cand_t
                            if best_e16_snap <= 3.5:
                                seg_start_m = best_m_snap
                                seg_start_t = best_t_snap
                            else:
                                # 2) If transitioning across an empty gap (>= 0.5s with zero notes near the boundary,
                                # e.g. silent tempo change or pause), bridge ONLY that empty gap with a single
                                # continuous-clock segment so active notes land on `true_off` at 0.00ms!
                                first_plat_t = float(plat_notes[0]["time_ms"])
                                win_lo_g = max(cur_t_ms, ps_ms - 2500.0)
                                win_hi_g = first_plat_t + 100.0
                                gap_ts = sorted(float(n["time_ms"]) for n in parsed_notes if win_lo_g <= float(n["time_ms"]) <= win_hi_g)
                                best_gap_ms = 0.0
                                gap_t0, gap_t1 = cur_t_ms, first_plat_t
                                if len(gap_ts) >= 2:
                                    for gi in range(len(gap_ts) - 1):
                                        dg = gap_ts[gi + 1] - gap_ts[gi]
                                        if dg > best_gap_ms:
                                            best_gap_ms = dg
                                            gap_t0, gap_t1 = gap_ts[gi], gap_ts[gi + 1]
                                else:
                                    prev_note_ts = [float(n["time_ms"]) for n in parsed_notes if float(n["time_ms"]) < first_plat_t - 1.0]
                                    last_prev_t = prev_note_ts[-1] if prev_note_ts else cur_t_ms
                                    best_gap_ms = first_plat_t - last_prev_t
                                    gap_t0, gap_t1 = last_prev_t, first_plat_t
                                if best_gap_ms >= 500.0:
                                    m_after_last = cur_m_abs + max(0.0, gap_t0 - cur_t_ms) / prev_ms_per_m
                                    m_gap_0 = max(cur_m_abs + 0.25, math.ceil((m_after_last + 1e-4) * 4.0) / 4.0)
                                    t_gap_0 = cur_t_ms + (m_gap_0 - cur_m_abs) * prev_ms_per_m
                                    k_b_end = int(math.floor((gap_t1 - 10.0 - true_off) / new_beat_ms))
                                    t_gap_1 = true_off + k_b_end * new_beat_ms
                                    dt_gap = t_gap_1 - t_gap_0
                                    if dt_gap >= 250.0:
                                        dm_gap = max(0.25, round((dt_gap / prev_ms_per_m) * 4.0) / 4.0)
                                        bpm_bridge = float(round((dm_gap * 240000.0) / dt_gap, 2))
                                        if 15.0 <= bpm_bridge <= 640.0:
                                            t_no_bridge = t_gap_0 + (dm_gap * 240000.0) / float(soflan_segs[-1]["bpm"])
                                            if abs(t_no_bridge - t_gap_1) > 2.5 and abs(bpm_bridge - soflan_segs[-1]["bpm"]) >= 0.05:
                                                soflan_segs.append({"start_ms": t_gap_0, "start_m": m_gap_0, "bpm": bpm_bridge, "is_bridge": True})
                                                detected_bpm_changes.append({"measure": round(float(m_gap_0), 4), "bpm": bpm_bridge, "is_bridge": True})
                                            seg_start_m = m_gap_0 + dm_gap
                                            seg_start_t = t_gap_0 + (dm_gap * 240000.0) / float(soflan_segs[-1]["bpm"])
                                elif q16_shifted and (seg_start_m - 0.25) >= (cur_m_abs + 0.25 - 1e-6):
                                    # 3) Smoothest transition bridge (searching 0.25m..2.0m empty gaps first so
                                    #    a phase shift never spikes BPM to 380+ over active notes!).
                                    dt_shift = ((true_off - expected_q_t + new_beat_ms * 0.5) % new_beat_ms) - new_beat_ms * 0.5
                                    t_tgt_br = seg_start_t + dt_shift
                                    b_mid_r5 = 0.5 * (float(soflan_segs[-1]["bpm"]) + float(bpm_i))
                                    best_r5_br: Optional[Tuple[int, float, float, float, float, float]] = None
                                    for dm_br in (0.25, 0.5, 1.0, 1.5, 2.0):
                                        m_br0 = seg_start_m - dm_br
                                        if m_br0 < cur_m_abs + 0.25 - 1e-6:
                                            continue
                                        t_br0 = cur_t_ms + (m_br0 - cur_m_abs) * prev_ms_per_m
                                        dt_br = t_tgt_br - t_br0
                                        if dt_br < 120.0:
                                            continue
                                        bpm_br = float(round((dm_br * 240000.0) / dt_br, 2))
                                        if not (15.0 <= bpm_br <= 640.0) or abs(bpm_br - soflan_segs[-1]["bpm"]) < 0.5:
                                            continue
                                        has_n_br = 1 if any((t_br0 + 12.0) < float(rn["time_ms"]) < (t_tgt_br - 12.0) for rn in parsed_notes) else 0
                                        cand_r5 = (has_n_br, abs(bpm_br - b_mid_r5), dm_br, m_br0, t_br0, bpm_br)
                                        if best_r5_br is None or cand_r5[:2] < best_r5_br[:2]:
                                            best_r5_br = cand_r5
                                    if best_r5_br is not None:
                                        _, _, dm_br, m_br0, t_br0, bpm_br = best_r5_br
                                        soflan_segs.append({"start_ms": t_br0, "start_m": round(m_br0, 4), "bpm": bpm_br, "is_bridge": True})
                                        detected_bpm_changes.append({"measure": round(float(m_br0), 4), "bpm": bpm_br, "is_bridge": True})
                                        seg_start_t = t_br0 + (dm_br * 240000.0) / bpm_br
                                elif best_e16_snap < med_e16_existing - 1.0:
                                    seg_start_m = best_m_snap
                                    seg_start_t = best_t_snap

                if abs(bpm_i - soflan_segs[-1]["bpm"]) >= 1.0:
                    detected_bpm_changes.append({"measure": round(float(seg_start_m), 4), "bpm": float(bpm_i)})
            soflan_segs.append({"start_ms": seg_start_t, "start_m": seg_start_m, "bpm": bpm_i})
            plat_seg_idx.append(len(soflan_segs) - 1)
            cur_t_ms = seg_start_t
            cur_m_abs = seg_start_m

        # Surgical In-Game Horizontal Barline Hybrid Tracker (runs only on SOFLAN videos;
        # automatically falls back to Run 5 note-velocity segments when barlines fail the gate or error).
        bar_spatial_info: Dict[str, Any] = {}
        try:
            bar_tracks, bar_ref_hp, bar_noise_mad = _extract_barlines_fast(
                lanes_arr,
                diffs_main,
                lane_bgs,
                gaps_arr,
                lane_keys,
                bg_slice_idx,
                trim_t0,
                trim_t1,
                y_scan_lim,
                y_judge_ds,
                fps,
                v_nom,
                S_pw=S_pw,
                S_pw_idx=S_pw_idx,
                phi_pw=phi_pw,
            )
            (
                barline_hybrid_active,
                barline_count,
                eff_bpm,
                eff_offset,
                soflan_segs,
                detected_bpm_changes,
                barline_local_drift,
                barline_locked_segs,
                barline_ops,
            ) = _apply_surgical_barline_hybrid(
                bar_tracks,
                bar_ref_hp,
                bar_noise_mad,
                fps,
                parsed_notes,
                eff_bpm,
                eff_offset,
                soflan_segs,
                detected_bpm_changes,
                user_base_bpm=base_bpm,
                S_pw=S_pw,
                S_pw_idx=S_pw_idx,
                bar_spatial_out=bar_spatial_info,
            )
        except Exception:
            barline_hybrid_active = False
            barline_count = 0
            barline_local_drift = np.zeros(len(parsed_notes), dtype=np.float64)
            barline_locked_segs = set()
            barline_ops = ["FALLBACK:exception"]

        # Fail-closed Independent Plateau Self-Recovery (guards against arbitrary Freeze/Warp/Blackout cascades)
        soflan_segs, rec_changes, barline_local_drift, barline_locked_segs, rec_mod = _recover_corrupted_plateaus(
            pre_plateaus,
            parsed_notes,
            soflan_segs,
            barline_local_drift,
            barline_locked_segs,
            barline_ops,
            v_open=v_open,
            base_bpm_ref=eff_bpm,
        )
        if rec_mod:
            detected_bpm_changes = rec_changes
            eff_bpm = float(soflan_segs[0]["bpm"])
            eff_offset = float(soflan_segs[0]["start_ms"])

        # Enforce strict clock continuity across `soflan_segs` -> `detected_bpm_changes` so
        # clap, metronome, CMOD grid, and XMOD scroll agree to < 0.05ms across every SOFLAN!
        soflan_segs, cont_changes, barline_locked_segs, cont_mod = _enforce_continuous_soflan_clock(
            soflan_segs, parsed_notes, barline_locked_segs
        )
        if cont_mod:
            detected_bpm_changes = cont_changes
            eff_bpm = float(soflan_segs[0]["bpm"])
            eff_offset = float(soflan_segs[0]["start_ms"])

        # Clean isolated <=0.55m monotonic transition chips between long flat plateaus (0.00ms drift)
        soflan_segs, chip_changes, barline_locked_segs, chip_mod = _collapse_micro_transition_steps(
            soflan_segs, parsed_notes, barline_locked_segs
        )
        if chip_mod:
            detected_bpm_changes = chip_changes
            eff_bpm = float(soflan_segs[0]["bpm"])
            eff_offset = float(soflan_segs[0]["start_ms"])

        def time_to_m_abs(t_ms: float) -> Tuple[float, float]:
            seg = soflan_segs[0]
            for s_c in soflan_segs:
                if t_ms >= s_c["start_ms"] - 1e-3:
                    seg = s_c
                else:
                    break
            mpm = (60000.0 / seg["bpm"]) * 4.0
            return max(0.0, seg["start_m"] + (t_ms - seg["start_ms"]) / mpm), mpm

        def m_abs_to_time(m_abs_val: float) -> float:
            seg = soflan_segs[0]
            for s_c in soflan_segs:
                if m_abs_val >= s_c["start_m"] - 1e-6:
                    seg = s_c
                else:
                    break
            mpm = (60000.0 / seg["bpm"]) * 4.0
            return seg["start_ms"] + (m_abs_val - seg["start_m"]) * mpm

        # Re-lock post-SOFLAN phase offsets (e.g. half-speed `y_judge_ds` parallax or brief step-boundary
        # phase offsets) strictly WITHIN each `soflan_segs` segment (never crossing BPM boundaries!):
        # 1) Per-segment coherent `e16` circular-mode lock (handles short & offbeat 0.5x plateaus safely
        #    while preserving real 1-zures / 1/48 / 1/64 via tight >=65% cluster coherence).
        # 2) Segment-bounded sliding `e4` mode tracking for any remaining long-segment capture clock drift.
        note_ts_arr = np.array([float(n["time_ms"]) for n in parsed_notes], dtype=np.float64)
        local_drift = barline_local_drift.copy()
        if len(note_ts_arr) >= 6:
            seg_ids = np.zeros(len(note_ts_arr), dtype=np.int32)
            seg_groups: Dict[int, List[int]] = {}
            for idx_d, t_v in enumerate(note_ts_arr):
                sid = 0
                for s_i, s_c in enumerate(soflan_segs):
                    if t_v >= s_c["start_ms"] - 1e-3:
                        sid = s_i
                    else:
                        break
                seg_ids[idx_d] = sid
                seg_groups.setdefault(sid, []).append(idx_d)

            locked_segs: set = set(barline_locked_segs)
            for sid, idxs in seg_groups.items():
                if sid in locked_segs or len(idxs) < 6:
                    continue
                mpm_s = (60000.0 / float(soflan_segs[sid]["bpm"])) * 4.0
                s16_s = mpm_s / 16.0
                ma_seg = np.empty(len(idxs), dtype=np.float64)
                for k_i, idx_d in enumerate(idxs):
                    ma_d, _ = time_to_m_abs(float(note_ts_arr[idx_d]))
                    ma_seg[k_i] = ma_d

                def _try_seg_phase_lock(div_n: float, period_ms: float, min_frac: float, max_iqr: float, cap_ms: float) -> Optional[float]:
                    err_seg = (((ma_seg * div_n + 0.5) % 1.0) - 0.5) * period_ms
                    best_c_l = 0
                    best_d_l = 0.0
                    for v0 in err_seg:
                        diffs = ((err_seg - v0 + period_ms * 0.5) % period_ms) - period_ms * 0.5
                        inl_m = np.abs(diffs) <= 4.5
                        cnt = int(inl_m.sum())
                        if cnt > best_c_l:
                            best_c_l = cnt
                            cand_d = float(v0 + np.median(diffs[inl_m]))
                            best_d_l = ((cand_d + period_ms * 0.5) % period_ms) - period_ms * 0.5
                    frac_l = best_c_l / float(len(idxs))
                    if frac_l >= min_frac and 3.0 <= abs(best_d_l) <= cap_ms:
                        inl_diffs = ((err_seg - best_d_l + period_ms * 0.5) % period_ms) - period_ms * 0.5
                        inl_vals = inl_diffs[np.abs(inl_diffs) <= 4.5]
                        iqr_l = float(np.percentile(inl_vals, 75) - np.percentile(inl_vals, 25)) if len(inl_vals) >= 4 else 0.0
                        if frac_l >= (min_frac + 0.05) or iqr_l <= max_iqr:
                            return best_d_l
                    return None

                # Try 1/16-measure coherent lock first; allow wider cap (up to 0.45*s16) on large ultra-tight segments
                cap_16_hi = min(28.0, 0.45 * s16_s) if len(idxs) >= 12 else min(28.0, 0.35 * s16_s)
                d_lock = _try_seg_phase_lock(16.0, s16_s, 0.65, 4.5, min(28.0, 0.35 * s16_s))
                if d_lock is None and cap_16_hi > min(28.0, 0.35 * s16_s) + 0.5:
                    d_lock = _try_seg_phase_lock(16.0, s16_s, 0.75, 4.0, cap_16_hi)
                if d_lock is None and len(idxs) >= 20 and min(45.0, 0.45 * s16_s) > cap_16_hi + 0.5:
                    d_lock = _try_seg_phase_lock(16.0, s16_s, 0.80, 3.5, min(45.0, 0.45 * s16_s))
                # On slow / 0.5x plateaus (s16 >= 100ms, i.e. BPM <= 150), standard 16th-note streams become 1/32
                # notes (~67ms spacing), so also test coherent 1/32-measure phase lock!
                if d_lock is None and s16_s >= 100.0:
                    s32_s = mpm_s / 32.0
                    d_lock = _try_seg_phase_lock(32.0, s32_s, 0.72, 4.0, min(24.0, 0.35 * s32_s))
                if d_lock is not None:
                    # Re-center bimodal capture-beat locks (e.g. 144Hz-vs-60fps +-3.4ms sawtooth where
                    # mode-picking landed on one peak, leaving residuals at [-6.5, +0.8]ms instead of +-3.6ms).
                    if len(idxs) >= 40:
                        e16_l = (((ma_seg * 16.0 - (d_lock / s16_s) + 0.5) % 1.0) - 0.5) * s16_s
                        inl_l = np.abs(e16_l) <= 10.5
                        if float(inl_l.mean()) >= 0.78:
                            ev_l = e16_l[inl_l]
                            p90_lb = float(np.percentile(np.abs(ev_l), 90))
                            if p90_lb >= 5.0:
                                d_adj = 0.5 * (float(np.percentile(ev_l, 10)) + float(np.percentile(ev_l, 90)))
                                if 1.5 <= abs(d_adj) <= 4.5:
                                    ev_la = ev_l - d_adj
                                    p90_la = float(np.percentile(np.abs(ev_la), 90))
                                    if p90_la <= 4.5 and p90_la <= p90_lb - 1.2 and int((np.abs(ev_la) > 6.5).sum()) <= int((np.abs(ev_l) > 6.5).sum()):
                                        d_lock += d_adj
                    for idx_d in idxs:
                        local_drift[idx_d] = d_lock
                    locked_segs.add(sid)
                elif len(idxs) >= 40:
                    # Bimodal capture-beat centering for unlocked large plateaus (e.g. [-6.5, +0.5]ms)
                    e16_s = (((ma_seg * 16.0 + 0.5) % 1.0) - 0.5) * s16_s
                    inl_bm = np.abs(e16_s) <= 10.5
                    if float(inl_bm.mean()) >= 0.78:
                        ev_bm = e16_s[inl_bm]
                        p90_bef = float(np.percentile(np.abs(ev_bm), 90))
                        if p90_bef >= 5.0:
                            d_mid = 0.5 * (float(np.percentile(ev_bm, 10)) + float(np.percentile(ev_bm, 90)))
                            if 1.8 <= abs(d_mid) <= 4.5:
                                ev_aft = ev_bm - d_mid
                                p90_aft = float(np.percentile(np.abs(ev_aft), 90))
                                tail_bef = int((np.abs(ev_bm) > 6.5).sum())
                                tail_aft = int((np.abs(ev_aft) > 6.5).sum())
                                if p90_aft <= 4.5 and p90_aft <= p90_bef - 1.2 and tail_aft <= tail_bef:
                                    for idx_d in idxs:
                                        local_drift[idx_d] = d_mid
                                    locked_segs.add(sid)

            if len(note_ts_arr) >= 16:
                e4_arr = np.zeros(len(note_ts_arr), dtype=np.float64)
                cap_arr = np.zeros(len(note_ts_arr), dtype=np.float64)
                for idx_d, t_v in enumerate(note_ts_arr):
                    ma_d, mpm_d = time_to_m_abs(float(t_v))
                    b4_d = mpm_d * 0.25
                    e4_arr[idx_d] = (((ma_d * 4.0 + 0.5) % 1.0) - 0.5) * b4_d
                    cap_arr[idx_d] = min(18.0, b4_d * 0.14)
                for sid, idxs in seg_groups.items():
                    if sid in locked_segs or len(idxs) < 5:
                        continue
                    seg_lo_i, seg_hi_i = idxs[0], idxs[-1] + 1
                    for idx_d in idxs:
                        t_c = note_ts_arr[idx_d]
                        lo = max(seg_lo_i, int(np.searchsorted(note_ts_arr, t_c - 2500.0, side="left")))
                        hi = min(seg_hi_i, int(np.searchsorted(note_ts_arr, t_c + 2500.0, side="right")))
                        win_e4 = e4_arr[lo:hi]
                        cand = win_e4[np.abs(win_e4) <= cap_arr[idx_d]]
                        if len(cand) >= 5:
                            best_c = 0
                            best_d = 0.0
                            for v0 in cand:
                                inl = cand[np.abs(cand - v0) <= 4.5]
                                if len(inl) > best_c:
                                    best_c = len(inl)
                                    best_d = float(np.median(inl))
                            if best_c >= 5 and abs(best_d) >= 3.5:
                                local_drift[idx_d] = best_d
        vid_max_div = min(32, max_subdivision) if fps < 55.0 else max_subdivision
        allowed_divs = [d for d in [4, 8, 12, 16, 24, 32, 48, 64] if d <= vid_max_div]
        q_measure_px = 180.0
    else:
        eff_bpm, eff_offset = _estimate_bpm_and_offset(parsed_notes, user_bpm=base_bpm)
        # Constant-BPM physical barline octave verification (auto-BPM mode only):
        # `_estimate_bpm_and_offset` searches [80..240] with a [100..215] preference, so genuine
        # ultra-slow (<100 BPM, e.g. Away 78 BPM, The Lost Story 70 BPM) charts can octave-double,
        # and sparse ultra-fast (>240 BPM) charts can stay halved. When in-game 4/4 horizontal
        # barlines pass strict periodicity/SNR/zero-FP gates and land squarely on 0.5x (<105 BPM)
        # or 2.0x (>240 BPM) of `eff_bpm`, lock to the game's true physical BPM octave!
        if base_bpm is None and len(parsed_notes) >= 20:
            try:
                c_bars, c_ref_hp, c_noise_mad = _extract_barlines_fast(
                    lanes_arr,
                    diffs_main,
                    lane_bgs,
                    gaps_arr,
                    lane_keys,
                    bg_slice_idx,
                    trim_t0,
                    trim_t1,
                    y_scan_lim,
                    y_judge_ds,
                    fps,
                    v_nom,
                )
                c_ok, c_info = _gate_barlines(
                    c_bars,
                    c_ref_hp,
                    c_noise_mad,
                    fps,
                    parsed_notes,
                    soflan_segs=[{"start_ms": eff_offset, "start_m": 0.0, "bpm": eff_bpm}],
                )
                if (
                    c_ok
                    and len(c_info.get("clean") or []) >= 12
                    and float(c_info.get("near_int_frac", 0.0)) >= 0.90
                    and float(c_info.get("fp_frac", 1.0)) <= 0.02
                    and float(c_info.get("cov", 0.0)) >= 0.45
                ):
                    dom_b = float(c_info.get("dom_bar_bpm", 0.0))
                    if 40.0 <= dom_b < 105.0 and abs(dom_b / max(1.0, eff_bpm * 0.5) - 1.0) <= 0.015:
                        half_b = round(eff_bpm * 0.5, 2)
                        if abs(half_b - round(half_b)) <= 0.05:
                            half_b = float(round(half_b))
                        eff_bpm, eff_offset = _estimate_bpm_and_offset(parsed_notes, user_bpm=half_b)
                        barline_count = len(c_info["clean"])
                        barline_ops.append(f"CONST_OCTAVE_HALF({half_b * 2.0:.1f}->{eff_bpm:.1f} via bar={dom_b:.2f})")
                    elif 240.0 < dom_b <= 640.0 and abs(dom_b / max(1.0, eff_bpm * 2.0) - 1.0) <= 0.015:
                        dbl_b = round(eff_bpm * 2.0, 2)
                        if abs(dbl_b - round(dbl_b)) <= 0.05:
                            dbl_b = float(round(dbl_b))
                        eff_bpm, eff_offset = _estimate_bpm_and_offset(parsed_notes, user_bpm=dbl_b)
                        barline_count = len(c_info["clean"])
                        barline_ops.append(f"CONST_OCTAVE_DBL({dbl_b * 0.5:.1f}->{eff_bpm:.1f} via bar={dom_b:.2f})")
            except Exception:
                pass
        ms_per_measure = (60000.0 / max(1.0, eff_bpm)) * 4.0
        beat4_ms = ms_per_measure / 4.0

        # Compensate slow Windows capture-clock drift or cross-gap segment phase offsets using circular
        # quarter-beat mode tracking (1/4 beats are never aliased by 1/8, 1/12, 1/16, 1/24, 1/32, 1/48, 1/64!)
        note_ts_arr = np.array([float(n["time_ms"]) for n in parsed_notes], dtype=np.float64)
        local_drift = np.zeros(len(note_ts_arr), dtype=np.float64)
        if len(note_ts_arr) >= 16:
            e4_arr = ((note_ts_arr - eff_offset + beat4_ms * 0.5) % beat4_ms) - beat4_ms * 0.5
            # Allow tracking recording frame-drop / stutter phase shifts up to ~22% of a beat
            # (strictly < 1/16 beat = 25%, so it can never alias offbeat 1/8 or 1/16 notes!)
            drift_cap = min(58.0, beat4_ms * 0.22)
            for idx_d in range(len(note_ts_arr)):
                t_c = note_ts_arr[idx_d]
                lo = int(np.searchsorted(note_ts_arr, t_c - 3500.0, side="left"))
                hi = int(np.searchsorted(note_ts_arr, t_c + 3500.0, side="right"))
                win_e4 = e4_arr[lo:hi]
                cand = win_e4[np.abs(win_e4) <= drift_cap]
                if len(cand) >= 4:
                    best_c = 0
                    best_d = 0.0
                    for v0 in cand:
                        inl = cand[np.abs(cand - v0) <= 6.0]
                        if len(inl) > best_c:
                            best_c = len(inl)
                            best_d = float(np.median(inl))
                    if best_c >= 3:
                        local_drift[idx_d] = best_d

        def time_to_m_abs(t_ms: float) -> Tuple[float, float]:
            return max(0.0, (t_ms - eff_offset) / ms_per_measure), ms_per_measure

        def m_abs_to_time(m_abs_val: float) -> float:
            return eff_offset + m_abs_val * ms_per_measure

        vid_max_div = max_subdivision if (use_scroll_tape or fps >= 55.0) else min(32, max_subdivision)
        allowed_divs = [d for d in [4, 8, 12, 16, 24, 32, 48, 64] if d <= vid_max_div]
        q_measure_px = 240.0 if use_scroll_tape else 150.0

    # 9b. Context-aware chord unification + beat-level binary/triplet refinement (with 1-zure protection!)
    # Precompute drift-corrected times & measure positions for all notes.
    n_notes = len(parsed_notes)
    t_corrs = [parsed_notes[i]["time_ms"] - float(local_drift[i]) for i in range(n_notes)]
    m_abs_list = [0.0] * n_notes
    mpm_list = [2000.0] * n_notes
    for i in range(n_notes):
        ma, lmpm = time_to_m_abs(t_corrs[i])
        m_abs_list[i] = ma
        mpm_list[i] = lmpm

    # Step 1: Tight chord clustering (<= 3.5ms main-to-main, <= 5.0ms involving side/trigger).
    # Real 1-zures (even 240 BPM 1/128 = 7.8ms) are >= 7ms apart, so tight thresholds NEVER merge 1-zures!
    order_idx = sorted(range(n_notes), key=lambda i: t_corrs[i])
    chords: List[List[int]] = []
    for i in order_idx:
        if chords:
            cur = chords[-1]
            cur_lanes = {parsed_notes[j]["lane"] for j in cur}
            if parsed_notes[i]["lane"] not in cur_lanes:
                anchor_t = float(np.median([t_corrs[j] for j in cur]))
                has_non_main = (parsed_notes[i]["role"] != "main") or any(parsed_notes[j]["role"] != "main" for j in cur)
                chord_tol_ms = 5.0 if has_non_main else 3.5
                if abs(t_corrs[i] - anchor_t) <= chord_tol_ms:
                    cur.append(i)
                    continue
        chords.append([i])

    # Initial per-chord quantization (all notes in a simultaneous chord share exact same grid & color)
    chord_meta: List[Dict[str, Any]] = []
    for grp in chords:
        main_members = [j for j in grp if parsed_notes[j]["role"] == "main"]
        ref_members = main_members if main_members else grp
        c_t = float(np.median([t_corrs[j] for j in ref_members]))
        c_m_abs = float(np.median([m_abs_list[j] for j in ref_members]))
        c_mpm = float(np.median([mpm_list[j] for j in ref_members]))
        m_idx = int(math.floor(c_m_abs + 1e-7))
        raw_p = max(0.0, c_m_abs - m_idx)
        vid_min_offgrid_px = 0.0 if fps >= 55.0 else 1.15
        vid_min_offgrid_m = (7.0 / max(200.0, c_mpm)) if fps >= 55.0 else 0.0
        carry, q_pos, subdiv = quantize_measure_pos(
            raw_p,
            measure_px=q_measure_px,
            allowed_divs=allowed_divs,
            min_offgrid_px=vid_min_offgrid_px,
            min_offgrid_m=vid_min_offgrid_m,
        )
        m_idx = max(0, m_idx + carry)
        chord_meta.append({
            "grp": grp,
            "t": c_t,
            "m_abs": c_m_abs,
            "mpm": c_mpm,
            "beat_id": int(math.floor((m_idx + q_pos) * 4.0 + 1e-6)),
            "m_idx": m_idx,
            "raw_p": raw_p,
            "q_pos": q_pos,
            "subdiv": int(subdiv),
        })

    # Step 2: Beat-level Binary (4/8/16/32/64) vs Triplet (12/24/48) context refinement,
    # explicitly skipping 1-zure / flam pairs (6.5..25.0ms apart from an adjacent chord).
    bin_divs = [d for d in (4, 8, 16, 32, 64) if d in allowed_divs]
    tri_divs = [d for d in (4, 12, 24, 48) if d in allowed_divs]
    if len(chord_meta) >= 3 and len(bin_divs) >= 3 and len(tri_divs) >= 2:
        by_beat: Dict[int, List[int]] = {}
        for ci, cm in enumerate(chord_meta):
            by_beat.setdefault(cm["beat_id"], []).append(ci)

        # Mark 1-zure / flam chords so contextual refinement never pulls intentional zures onto a wrong grid
        is_zure_chord = [False] * len(chord_meta)
        for ci in range(len(chord_meta)):
            t_cur = chord_meta[ci]["t"]
            if ci > 0 and 6.5 <= (t_cur - chord_meta[ci - 1]["t"]) <= 25.0:
                is_zure_chord[ci] = True
            if ci + 1 < len(chord_meta) and 6.5 <= (chord_meta[ci + 1]["t"] - t_cur) <= 25.0:
                is_zure_chord[ci] = True

        for b_id, c_idxs in by_beat.items():
            # Count triplet (12/24/48) & binary (8/16/32) chords in current beat and +-1 neighbor beats
            tri_in_beat = [ci for ci in c_idxs if chord_meta[ci]["subdiv"] in (12, 24, 48)]
            bin_in_beat = [ci for ci in c_idxs if chord_meta[ci]["subdiv"] in (8, 16, 32)]
            tri_neighbors = sum(
                1
                for nb in (b_id - 1, b_id + 1)
                for ci in by_beat.get(nb, ())
                if chord_meta[ci]["subdiv"] in (12, 24, 48)
            )

            # Case A: Lone isolated 24/48 triplet intruder inside a binary beat with zero triplet neighbors
            if len(tri_in_beat) == 1 and len(bin_in_beat) >= 1 and tri_neighbors == 0:
                ci = tri_in_beat[0]
                cm = chord_meta[ci]
                if (not is_zure_chord[ci]) and cm["subdiv"] in (24, 48):
                    orig_m_idx = int(math.floor(cm["m_abs"] + 1e-7))
                    c_b, q_b, d_b = quantize_measure_pos(cm["raw_p"], measure_px=q_measure_px, allowed_divs=bin_divs)
                    if d_b in (8, 16, 32, 64):
                        err_ms = abs((orig_m_idx + c_b + q_b) - cm["m_abs"]) * cm["mpm"]
                        max_snap = 6.5 if cm["subdiv"] == 48 else 5.5
                        if err_ms <= max_snap:
                            cm["m_idx"] = max(0, orig_m_idx + c_b)
                            cm["q_pos"] = q_b
                            cm["subdiv"] = int(d_b)

            # Case B: Genuine triplet beat (>= 2 triplet chords in beat) with a single slipped binary chord
            elif len(tri_in_beat) >= 2 and len(bin_in_beat) == 1:
                ci = bin_in_beat[0]
                cm = chord_meta[ci]
                if (not is_zure_chord[ci]) and cm["subdiv"] in (16, 32, 64):
                    orig_m_idx = int(math.floor(cm["m_abs"] + 1e-7))
                    c_t2, q_t2, d_t2 = quantize_measure_pos(cm["raw_p"], measure_px=q_measure_px, allowed_divs=tri_divs)
                    if d_t2 in (12, 24, 48):
                        err_ms = abs((orig_m_idx + c_t2 + q_t2) - cm["m_abs"]) * cm["mpm"]
                        if err_ms <= 5.5:
                            cm["m_idx"] = max(0, orig_m_idx + c_t2)
                            cm["q_pos"] = q_t2
                            cm["subdiv"] = int(d_t2)

    # Step 3: Isolated Non-192-Tick Boundary Noise Filter (strictly preserves real 1-zures & 192-tick patterns!)
    # Real DJMAX 1-zures / polyrhythms / swing bounce are either within <=35ms of a neighbor chord (flam/zure),
    # part of a consecutive 192-tick run, OR dead-on the 192-tick .pt grid (|e192| <= 1.4ms).
    # Absorb ONLY isolated 7.0..9.2ms boundary jitter that fails all three criteria onto its nearest standard grid!
    std_divs_3 = [d for d in (4, 8, 12, 16, 24, 32) if d in allowed_divs]
    if fps >= 55.0 and len(chord_meta) >= 3 and std_divs_3:
        n_cm = len(chord_meta)
        e192_arr = np.zeros(n_cm, dtype=np.float64)
        for ci, cm in enumerate(chord_meta):
            t192 = cm["raw_p"] * 192.0
            e192_arr[ci] = abs(t192 - round(t192)) * (cm["mpm"] / 192.0)
        for ci, cm in enumerate(chord_meta):
            if cm["subdiv"] != 192:
                continue
            if e192_arr[ci] < 1.5:
                continue
            t_cur = cm["t"]
            near_prev = (ci > 0) and ((t_cur - chord_meta[ci - 1]["t"]) <= 35.0)
            near_next = (ci + 1 < n_cm) and ((chord_meta[ci + 1]["t"] - t_cur) <= 35.0)
            if near_prev or near_next:
                continue
            adj_192_tight = (
                (ci > 0 and chord_meta[ci - 1]["subdiv"] == 192 and e192_arr[ci - 1] <= 1.5)
                or (ci + 1 < n_cm and chord_meta[ci + 1]["subdiv"] == 192 and e192_arr[ci + 1] <= 1.5)
            )
            if adj_192_tight:
                continue
            orig_m_idx = int(math.floor(cm["m_abs"] + 1e-7))
            c_s, q_s, d_s = quantize_measure_pos(cm["raw_p"], measure_px=q_measure_px, allowed_divs=std_divs_3)
            if d_s in (4, 8, 12, 16, 24, 32):
                err_s_ms = abs((orig_m_idx + c_s + q_s) - cm["m_abs"]) * cm["mpm"]
                if err_s_ms <= 9.2:
                    cm["m_idx"] = max(0, orig_m_idx + c_s)
                    cm["q_pos"] = q_s
                    cm["subdiv"] = int(d_s)

    # Step 4: Same-Frame Spatial Co-Visible Note-Graph Refinement (DJMAX XMOD physics!)
    # In XMOD, 1 measure = constant `px_per_m` across the ENTIRE song regardless of BPM jumps, ramps,
    # freezes, or 144Hz-vs-60fps capture timestamp jitter (cancels to 0.00px inside the same frame!).
    # Fail-closed: only activates when global `px_per_m` is proven constant (IQR <= 1.2%), and only
    # refines `subdiv in (48, 64, 192)` chords backed by >=2 co-visible standard-grid anchors agreeing
    # within <=1.5px MAD whose spatial position lands within <=2.5ms of a strictly cleaner standard grid
    # (100% preserves real 1-zures, 7/96 swings, and genuine 1/48 & 1/64 notes!).
    std_divs_sp = [d for d in (4, 8, 12, 16, 24, 32) if d in allowed_divs]
    if fps >= 55.0 and len(chord_meta) >= 12 and std_divs_sp:
        obs_maps = [dict(n.get("_obs", ())) for n in parsed_notes]
        # Map each note index to its current chord quantization
        note_cm_idx = {}
        for ci, cm in enumerate(chord_meta):
            for j in cm["grp"]:
                note_cm_idx[j] = ci

        # Calibrate constant per-role vertical bezel offset `dy_rel` directly in same-frame pixels
        dy_rel_sp: Dict[str, float] = {"main": 0.0}
        for r_cal in ("trigger", "side"):
            diffs_r: List[float] = []
            for cm in chord_meta:
                mains_c = [j for j in cm["grp"] if parsed_notes[j]["role"] == "main"]
                roles_c = [j for j in cm["grp"] if parsed_notes[j]["role"] == r_cal]
                if mains_c and roles_c:
                    om = obs_maps[mains_c[0]]
                    for j_r in roles_c:
                        or_m = obs_maps[j_r]
                        for fr in (om.keys() & or_m.keys()):
                            diffs_r.append(or_m[fr] - om[fr])
            dy_rel_sp[r_cal] = float(np.median(diffs_r)) if len(diffs_r) >= 8 else 0.0

        # Calibrate global XMOD `px_per_m` from co-visible clean 1/4, 1/8, 1/16 main-note pairs
        ppm_cands: List[float] = []
        for i in range(n_notes):
            if parsed_notes[i]["role"] != "main":
                continue
            ci_i = note_cm_idx.get(i)
            if ci_i is None or chord_meta[ci_i]["subdiv"] not in (4, 8, 16):
                continue
            mi = chord_meta[ci_i]["m_idx"] + chord_meta[ci_i]["q_pos"]
            oi = obs_maps[i]
            if len(oi) < 4:
                continue
            for j in range(i + 1, min(n_notes, i + 15)):
                if parsed_notes[j]["role"] != "main":
                    continue
                ci_j = note_cm_idx.get(j)
                if ci_j is None or chord_meta[ci_j]["subdiv"] not in (4, 8, 16):
                    continue
                mj = chord_meta[ci_j]["m_idx"] + chord_meta[ci_j]["q_pos"]
                dm = mj - mi
                if dm < 0.06:
                    continue
                if dm > 0.60:
                    break
                oj = obs_maps[j]
                common = oi.keys() & oj.keys()
                if len(common) >= 4:
                    med_dy = float(np.median([oi[fr] - oj[fr] for fr in common]))
                    if med_dy > 15.0:
                        ppm_cands.append(med_dy / dm)

        if len(ppm_cands) >= 30:
            px_per_m_sp = float(np.median(ppm_cands))
            ppm_iqr_pct = 100.0 * float(np.percentile(ppm_cands, 75) - np.percentile(ppm_cands, 25)) / max(1.0, px_per_m_sp)
            if px_per_m_sp >= 120.0 and ppm_iqr_pct <= 1.2:
                n_cm_sp = len(chord_meta)
                for ci, cm in enumerate(chord_meta):
                    if cm["subdiv"] not in (48, 64, 192):
                        continue
                    # Protect tight flam/1-zure pairs on 192-tick chords
                    if cm["subdiv"] == 192:
                        t_cur_sp = cm["t"]
                        if (ci > 0 and (t_cur_sp - chord_meta[ci - 1]["t"]) <= 35.0) or (
                            ci + 1 < n_cm_sp and (chord_meta[ci + 1]["t"] - t_cur_sp) <= 35.0
                        ):
                            continue
                    m_raw_c = cm["m_abs"]
                    ests_sp: List[float] = []
                    for i_m in cm["grp"]:
                        oi = obs_maps[i_m]
                        if len(oi) < 3:
                            continue
                        dy_i = dy_rel_sp.get(parsed_notes[i_m]["role"], 0.0)
                        for j_a in range(max(0, i_m - 18), min(n_notes, i_m + 19)):
                            if j_a in cm["grp"]:
                                continue
                            ci_a = note_cm_idx.get(j_a)
                            if ci_a is None or chord_meta[ci_a]["subdiv"] not in (4, 8, 12, 16):
                                continue
                            if abs(chord_meta[ci_a]["t"] - cm["t"]) < 6.0:
                                continue
                            oa = obs_maps[j_a]
                            common = oi.keys() & oa.keys()
                            if len(common) < 3:
                                continue
                            dy_a = dy_rel_sp.get(parsed_notes[j_a]["role"], 0.0)
                            ma = chord_meta[ci_a]["m_idx"] + chord_meta[ci_a]["q_pos"]
                            med_dy_a = float(np.median([(oa[fr] - dy_a) - (oi[fr] - dy_i) for fr in common]))
                            m_est = ma + med_dy_a / px_per_m_sp
                            if abs(m_est - m_raw_c) <= 0.045:
                                ests_sp.append(m_est)
                    if len(ests_sp) >= 2:
                        med_m_sp = float(np.median(ests_sp))
                        mad_px_sp = float(np.median(np.abs(np.array(ests_sp) - med_m_sp))) * px_per_m_sp
                        if mad_px_sp <= 1.5:
                            m_sp_i = int(math.floor(med_m_sp + 1e-7))
                            rem_sp = max(0.0, med_m_sp - m_sp_i)
                            best_d_sp = 0
                            best_q_sp = 0.0
                            best_e_sp = 1e9
                            best_c_sp = 0
                            for d_cand in std_divs_sp:
                                if d_cand >= cm["subdiv"]:
                                    continue
                                k_sp = int(round(rem_sp * d_cand))
                                q_sp = float(k_sp) / float(d_cand)
                                e_sp_ms = abs(rem_sp - q_sp) * cm["mpm"]
                                if e_sp_ms < best_e_sp - 1e-6:
                                    best_e_sp = e_sp_ms
                                    g_sp = math.gcd(abs(k_sp), d_cand)
                                    rd_sp = d_cand // g_sp if g_sp > 0 else d_cand
                                    best_d_sp = 4 if rd_sp in (1, 2) else (12 if rd_sp in (3, 6) else rd_sp)
                                    if q_sp >= 1.0 - 1e-7:
                                        best_c_sp, best_q_sp = 1, 0.0
                                    else:
                                        best_c_sp, best_q_sp = 0, round(max(0.0, q_sp), 6)
                            if best_d_sp > 0 and best_e_sp <= 2.5:
                                cm["m_idx"] = max(0, m_sp_i + best_c_sp)
                                cm["raw_p"] = round(rem_sp, 5)
                                cm["q_pos"] = best_q_sp
                                cm["subdiv"] = int(best_d_sp)
                                cm["spatial_locked"] = True

                # Step 4b: Pure Barline-Anchored Multi-Hop Spatial Pose-Graph SLAM (Huber IRLS)
                # Inside steep multi-step ramps (e.g. 20-step +5 BPM ramps where the entire ramp's time phase
                # drifted by 20..70ms so even 1-hop neighbors snapped to wrong 1/16 slots), solve each
                # co-visible connected component anchored PURELY to physical in-game barlines (0.1ms precision!).
                if barline_hybrid_active and "clean" in bar_spatial_info:
                    slam_refined_cnt = 0
                    try:
                        clean_b_sp = bar_spatial_info["clean"]
                        m_bar_abs_sp = bar_spatial_info["m_bar_abs"]
                        fr_bars_sp: Dict[int, List[Tuple[float, float]]] = {}
                        for kb, btr in enumerate(clean_b_sp):
                            mk_b = float(m_bar_abs_sp[kb])
                            for fr_b, yb_b in btr.get("obs", ()):
                                fr_bars_sp.setdefault(fr_b, []).append((mk_b, yb_b))

                        ch_obs_sp: List[Dict[int, float]] = []
                        for cm in chord_meta:
                            f_vals_c: Dict[int, List[float]] = {}
                            for j_m in cm["grp"]:
                                dy_jm = dy_rel_sp.get(parsed_notes[j_m]["role"], 0.0)
                                for fr_m, y_m in obs_maps[j_m].items():
                                    f_vals_c.setdefault(fr_m, []).append(y_m - dy_jm)
                            ch_obs_sp.append({fr_m: float(np.median(vs)) for fr_m, vs in f_vals_c.items()})

                        dy_b_samps: List[float] = []
                        for ci, cm in enumerate(chord_meta):
                            if cm["subdiv"] in (4, 8):
                                mc_0 = cm["m_idx"] + cm["q_pos"]
                                for fr_c, yc_c in ch_obs_sp[ci].items():
                                    for mk_b, yb_b in fr_bars_sp.get(fr_c, ()):
                                        if -1.0 <= (mc_0 - mk_b) <= 1.0:
                                            dy_b_samps.append((yb_b - yc_c) - (mc_0 - mk_b) * px_per_m_sp)

                        if len(dy_b_samps) >= 15:
                            dy_b0_sp = float(np.median(dy_b_samps))
                            # Build rigid pairwise chord edges + barline unary anchors
                            adj_sp: List[List[int]] = [[] for _ in range(n_cm_sp)]
                            pair_edges_sp: List[Tuple[int, int, float, float]] = []
                            for ci in range(n_cm_sp):
                                oi_c = ch_obs_sp[ci]
                                if len(oi_c) < 3:
                                    continue
                                for cj in range(ci + 1, min(n_cm_sp, ci + 14)):
                                    oj_c = ch_obs_sp[cj]
                                    if len(oj_c) < 3:
                                        continue
                                    com_c = oi_c.keys() & oj_c.keys()
                                    if len(com_c) >= 3:
                                        dys_c = [oi_c[fr_x] - oj_c[fr_x] for fr_x in com_c]
                                        mdy_c = float(np.median(dys_c))
                                        if float(np.median(np.abs(np.array(dys_c) - mdy_c))) <= 1.5:
                                            dm_c = mdy_c / px_per_m_sp
                                            if abs(dm_c - (chord_meta[cj]["m_abs"] - chord_meta[ci]["m_abs"])) <= 0.12:
                                                pair_edges_sp.append((ci, cj, dm_c, min(16.0, 2.0 * len(com_c))))
                                                adj_sp[ci].append(cj)
                                                adj_sp[cj].append(ci)

                            bar_anc_sp: Dict[int, float] = {}
                            for ci in range(n_cm_sp):
                                bc_c: List[float] = []
                                m_raw_ci = chord_meta[ci]["m_abs"]
                                for fr_c, yc_c in ch_obs_sp[ci].items():
                                    for mk_b, yb_b in fr_bars_sp.get(fr_c, ()):
                                        me_c = mk_b + ((yb_b - yc_c) - dy_b0_sp) / px_per_m_sp
                                        if abs(me_c - m_raw_ci) <= 0.25:
                                            bc_c.append(me_c)
                                if len(bc_c) >= 3:
                                    mb_c = float(np.median(bc_c))
                                    if float(np.median(np.abs(np.array(bc_c) - mb_c))) * px_per_m_sp <= 1.5:
                                        bar_anc_sp[ci] = mb_c

                            # Solve each connected component that has >=2 barline anchors and >=1 high-subdiv chord
                            visited_sp = [False] * n_cm_sp
                            for c_start in range(n_cm_sp):
                                if visited_sp[c_start] or not adj_sp[c_start]:
                                    continue
                                comp: List[int] = []
                                q_bfs = [c_start]
                                visited_sp[c_start] = True
                                while q_bfs:
                                    u_c = q_bfs.pop()
                                    comp.append(u_c)
                                    for v_c in adj_sp[u_c]:
                                        if not visited_sp[v_c]:
                                            visited_sp[v_c] = True
                                            q_bfs.append(v_c)
                                comp_bars = [u_c for u_c in comp if u_c in bar_anc_sp]
                                if len(comp_bars) < 2:
                                    continue
                                if not any(chord_meta[u_c]["subdiv"] in (48, 64, 192) for u_c in comp):
                                    continue
                                comp.sort()
                                loc_map = {u_c: li for li, u_c in enumerate(comp)}
                                comp_set = set(comp)
                                nc_loc = len(comp)
                                loc_edges = [
                                    (loc_map[ci], loc_map[cj], dm_c, w_c)
                                    for ci, cj, dm_c, w_c in pair_edges_sp
                                    if ci in comp_set and cj in comp_set
                                ]
                                x_loc = np.array([chord_meta[u_c]["m_abs"] for u_c in comp], dtype=np.float64)
                                for _it_s in range(6):
                                    rs_l, cs_l, vs_l = [], [], []
                                    rhs_l = np.full(nc_loc, 0.0, dtype=np.float64)
                                    diag_l = np.full(nc_loc, 1e-6, dtype=np.float64)
                                    rhs_l += 1e-6 * x_loc
                                    for a_l, b_l, dm_l, w0_l in loc_edges:
                                        r_l = (x_loc[b_l] - x_loc[a_l]) - dm_l
                                        w_l = w0_l if abs(r_l) <= 0.002 else (w0_l * 0.002 / abs(r_l))
                                        diag_l[a_l] += w_l
                                        diag_l[b_l] += w_l
                                        rs_l.extend([a_l, b_l])
                                        cs_l.extend([b_l, a_l])
                                        vs_l.extend([-w_l, -w_l])
                                        rhs_l[a_l] -= w_l * dm_l
                                        rhs_l[b_l] += w_l * dm_l
                                    for u_b in comp_bars:
                                        a_b = loc_map[u_b]
                                        m_b_tgt = bar_anc_sp[u_b]
                                        r_b = x_loc[a_b] - m_b_tgt
                                        w_b = 20.0 if abs(r_b) <= 0.0025 else (20.0 * 0.0025 / abs(r_b))
                                        diag_l[a_b] += w_b
                                        rhs_l[a_b] += w_b * m_b_tgt
                                    rs_l.extend(range(nc_loc))
                                    cs_l.extend(range(nc_loc))
                                    vs_l.extend(diag_l.tolist())
                                    A_l = sp_sparse.coo_matrix((vs_l, (rs_l, cs_l)), shape=(nc_loc, nc_loc)).tocsc()
                                    x_loc = sp_spsolve(A_l, rhs_l)

                                # Verify component-wide rigid fit before touching any chord
                                pair_res_px = [abs((x_loc[b_l] - x_loc[a_l]) - dm_l) * px_per_m_sp for a_l, b_l, dm_l, _ in loc_edges]
                                bar_res_px = [abs(x_loc[loc_map[u_b]] - bar_anc_sp[u_b]) * px_per_m_sp for u_b in comp_bars]
                                if (not pair_res_px) or float(np.median(pair_res_px)) > 1.2 or float(np.median(bar_res_px)) > 1.5:
                                    continue

                                for li, u_c in enumerate(comp):
                                    cm = chord_meta[u_c]
                                    s_old = cm["subdiv"]
                                    if s_old not in (32, 48, 64, 192):
                                        continue
                                    if s_old == 192:
                                        t_cu = cm["t"]
                                        if (u_c > 0 and (t_cu - chord_meta[u_c - 1]["t"]) <= 35.0) or (
                                            u_c + 1 < n_cm_sp and (chord_meta[u_c + 1]["t"] - t_cu) <= 35.0
                                        ):
                                            continue
                                    if abs(x_loc[li] - cm["m_abs"]) > 0.25:
                                        continue
                                    m_si = int(math.floor(x_loc[li] + 1e-7))
                                    rem_si = max(0.0, x_loc[li] - m_si)
                                    best_d_sl, best_q_sl, best_e_sl, best_c_sl = 0, 0.0, 1e9, 0
                                    for d_cand in std_divs_sp:
                                        if d_cand >= s_old:
                                            continue
                                        k_sl = int(round(rem_si * d_cand))
                                        q_sl = float(k_sl) / float(d_cand)
                                        e_sl_ms = abs(rem_si - q_sl) * cm["mpm"]
                                        if e_sl_ms < best_e_sl - 1e-6:
                                            best_e_sl = e_sl_ms
                                            g_sl = math.gcd(abs(k_sl), d_cand)
                                            rd_sl = d_cand // g_sl if g_sl > 0 else d_cand
                                            best_d_sl = 4 if rd_sl in (1, 2) else (12 if rd_sl in (3, 6) else rd_sl)
                                            if q_sl >= 1.0 - 1e-7:
                                                best_c_sl, best_q_sl = 1, 0.0
                                            else:
                                                best_c_sl, best_q_sl = 0, round(max(0.0, q_sl), 6)
                                    e_lim_sl = 1.2 if s_old == 32 else 2.5
                                    if best_d_sl > 0 and best_e_sl <= e_lim_sl:
                                        cm["m_idx"] = max(0, m_si + best_c_sl)
                                        cm["raw_p"] = round(rem_si, 5)
                                        cm["q_pos"] = best_q_sl
                                        cm["subdiv"] = int(best_d_sl)
                                        cm["spatial_locked"] = True
                                        slam_refined_cnt += 1
                    except Exception:
                        pass
                    if slam_refined_cnt > 0:
                        barline_ops.append(f"STEP4B_SLAM(chords={slam_refined_cnt})")

    for n in parsed_notes:
        n.pop("_obs", None)

    # Map refined chord quantization back to each individual note
    note_q: Dict[int, Tuple[int, float, float, int, bool]] = {}
    for cm in chord_meta:
        sp_lk = bool(cm.get("spatial_locked", False))
        for j in cm["grp"]:
            note_q[j] = (cm["m_idx"], cm["raw_p"], cm["q_pos"], cm["subdiv"], sp_lk)

    subdiv_counts: Dict[str, int] = {}
    role_counts = {"main": 0, "side": 0, "trigger": 0, "long": 0}
    for idx, n in enumerate(parsed_notes):
        n["id"] = idx
        t_corr = t_corrs[idx]
        m_idx, raw_p, q_pos, subdiv, is_sp_locked = note_q[idx]

        dur_ms = max(0.0, n["end_time_ms"] - n["time_ms"])
        if n["kind"] == "long":
            end_m_abs, _ = time_to_m_abs(t_corr + dur_ms)
            dur_m = round(max(0.01, end_m_abs - (m_idx + q_pos)), 6)
        else:
            dur_m = 0.0

        n["measure"] = int(m_idx)
        n["raw_pos"] = round(float(raw_p), 5)
        n["subdivision"] = int(subdiv)
        n["duration"] = dur_m
        if quantize_to_bpm:
            q_time_ms = m_abs_to_time(m_idx + q_pos)
            # Soft-snap within +-22ms of drift-corrected beat; if a large recording hitch shifted
            # video time (>12ms), preserve actual video sync for claps while keeping exact beat pos!
            if abs(q_time_ms - t_corr) <= 22.0:
                n["pos"] = float(q_pos)
                d_cur = float(local_drift[idx])
                snapped_t = (q_time_ms + d_cur) if abs(d_cur) >= 12.0 else q_time_ms
                n["time_ms"] = round(snapped_t, 2)
                n["end_time_ms"] = round(n["time_ms"] + dur_ms, 2)
            elif is_sp_locked:
                n["pos"] = float(q_pos)
            else:
                n["pos"] = round(float(raw_p), 6)
        else:
            n["pos"] = round(float(raw_p), 6)

        sk = str(subdiv)
        subdiv_counts[sk] = subdiv_counts.get(sk, 0) + 1
        role_counts[n["role"]] = role_counts.get(n["role"], 0) + 1
        if n["kind"] == "long":
            role_counts["long"] += 1

    total_measures = max(
        (
            max(
                int(n["measure"]) + 1,
                int(math.ceil(float(n["measure"]) + float(n["pos"]) + float(n.get("duration", 0.0)) - 1e-4)),
            )
            for n in parsed_notes
        ),
        default=1,
    )

    detected_bpm_changes = _finalize_ramp_groups(float(eff_bpm), detected_bpm_changes)

    other_diag = _diagnose_other_notes(
        video_path=video_path,
        parsed_notes=parsed_notes,
        base_bpm=float(eff_bpm),
        offset_ms=float(eff_offset),
        bpm_changes=detected_bpm_changes,
    )

    return {
        "mode": mode,
        "base_bpm": float(eff_bpm),
        "offset_ms": float(eff_offset),
        "bpm_changes": detected_bpm_changes,
        "direction": "top_to_bottom",
        "layout_style": "video_kymograph",
        "total_measures": int(total_measures),
        "columns": [],
        "notes": parsed_notes,
        "stats": {
            "total_notes": len(parsed_notes),
            "subdivisions": subdiv_counts,
            "roles": role_counts,
        },
        "meta": {
            "source": "video_kymograph",
            "video_width": w_vid,
            "video_height": h_vid,
            "video_fps": round(fps, 3),
            "duration_sec": info["duration_sec"] if info["duration_sec"] > 0 else round(T / fps, 3),
            "gameplay_start_sec": round(trim_t0 / fps, 2),
            "gameplay_end_sec": round(trim_t1 / fps, 2),
            "auto_trim_start_sec": round(auto_t0 / fps, 2),
            "auto_trim_end_sec": round(auto_t1 / fps, 2),
            "roi": {"x0": x0, "y0": y0, "x1": x1, "y_judge": y_judge_px},
            "scroll_px_per_sec": round((v_tape if use_scroll_tape else v_global) * fps * (ch / float(ch_ds)), 1),
            "scroll_tape_locked": bool(use_scroll_tape),
            "duplicate_frames_skipped": int(is_dup.sum()),
            "barline_hybrid_active": bool(barline_hybrid_active),
            "barline_count": int(barline_count),
            "barline_ops": list(barline_ops),
            "other_diagnostics": other_diag,
        },
    }


def _diagnose_other_notes(
    video_path: Path,
    parsed_notes: List[Dict[str, Any]],
    base_bpm: float,
    offset_ms: float,
    bpm_changes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Non-destructive diagnostic classifier for `subdivision == 192` ("기타 (1/64 외)") notes.
    Combines structural signals (SOFLAN ramp/jump proximity, exact 192-tick grid fit, cross-measure
    repetition, <=35ms flam/1-zure spacing) with optional 2ms percussive audio onset cross-checking
    to label each 192-tick note as `real` (실제 비정박 의심), `physics` (변속·경계 오차 의심),
    or `uncertain` (확인 필요). Never alters note timings or subdivisions.
    """
    notes_192 = [n for n in parsed_notes if int(n.get("subdivision", 0)) == 192]
    if not notes_192:
        return {"total": 0, "real": 0, "physics": 0, "uncertain": 0, "audio_checked": False}

    segs: List[Dict[str, float]] = [{"start_m": 0.0, "bpm": float(base_bpm), "start_ms": float(offset_ms)}]
    t_acc = float(offset_ms)
    m_acc = 0.0
    cur_b = float(base_bpm)
    for bc in bpm_changes:
        bm = float(bc["measure"])
        t_acc += (bm - m_acc) * (240000.0 / max(1.0, cur_b))
        m_acc = bm
        cur_b = float(bc["bpm"])
        segs.append({"start_m": m_acc, "bpm": cur_b, "start_ms": t_acc})
    for si, s in enumerate(segs):
        s["end_m"] = segs[si + 1]["start_m"] if (si + 1 < len(segs)) else 1e9
        s["len_m"] = s["end_m"] - s["start_m"]

    # Cross-measure 192-tick repetition map (real swing / 1-zure phrases repeat across measures)
    tick_meas: Dict[int, set] = {}
    for n in notes_192:
        tk = int(round(float(n.get("raw_pos", n.get("pos", 0.0))) * 192.0)) % 192
        tick_meas.setdefault(tk, set()).add(int(n.get("measure", 0)))

    ch_ts: List[float] = []
    for n in parsed_notes:
        nt = float(n["time_ms"])
        if not ch_ts or abs(nt - ch_ts[-1]) > 5.0:
            ch_ts.append(nt)
    ch_ts_arr = np.array(ch_ts, dtype=np.float64)

    # Lightweight 2ms percussive audio onset envelope (~0.15s via ffmpeg mono 22kHz)
    flux: Optional[np.ndarray] = None
    hop_ms = (44 * 1000.0) / 22050.0
    try:
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "22050", "-f", "f32le", "pipe:1",
        ]
        raw_aud = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=20)
        y = np.frombuffer(raw_aud, dtype=np.float32)
        if y.size >= 1024:
            hp = np.diff(y, prepend=y[0])
            n_fr = hp.size // 44
            frames = hp[: n_fr * 44].reshape(n_fr, 44)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
            le = np.log1p(rms * 50.0)
            fl = np.maximum(0.0, np.diff(le, prepend=le[0]))
            p95 = float(np.percentile(fl, 95)) + 1e-6
            flux = fl / p95
    except Exception:
        flux = None

    def _audio_vote(t_raw_ms: float, t_grid_ms: float) -> Optional[str]:
        if flux is None or flux.size < 16:
            return None
        nf = flux.size
        rad = max(1, int(round(3.5 / hop_ms)))
        c_r = int(round(t_raw_ms / hop_ms))
        c_g = int(round(t_grid_ms / hop_ms))
        p_r = float(np.max(flux[max(0, c_r - rad):min(nf, c_r + rad + 1)])) if 0 <= c_r < nf else 0.0
        p_g = float(np.max(flux[max(0, c_g - rad):min(nf, c_g + rad + 1)])) if 0 <= c_g < nf else 0.0
        if max(p_r, p_g) >= 0.35 and abs(p_r - p_g) >= 0.12:
            return "raw" if p_r > p_g else "grid"
        return None

    cnt_real = 0
    cnt_phys = 0
    cnt_unc = 0
    for n in notes_192:
        raw_p = float(n.get("raw_pos", n.get("pos", 0.0)))
        m_abs = float(n["measure"]) + raw_p
        seg_i = 0
        for si, s in enumerate(segs):
            if m_abs >= s["start_m"] - 1e-6:
                seg_i = si
            else:
                break
        seg = segs[seg_i]
        mpm = 240000.0 / max(1.0, seg["bpm"])
        t_raw = seg["start_ms"] + (m_abs - seg["start_m"]) * mpm

        in_ramp = (len(segs) > 1) and (seg["len_m"] <= 1.05)
        dist_prev = (m_abs - seg["start_m"]) if seg_i > 0 else 999.0
        dist_next = (seg["end_m"] - m_abs) if (seg_i + 1 < len(segs)) else 999.0
        near_jump = (len(segs) > 1) and (min(dist_prev, dist_next) <= 0.30)

        best_err_ms = 1e9
        best_div = 16
        for d in (4, 8, 12, 16, 24, 32):
            q = round(raw_p * d) / float(d)
            e_ms = (raw_p - q) * mpm
            if abs(e_ms) < abs(best_err_ms):
                best_err_ms = e_ms
                best_div = d
        t_grid = t_raw - best_err_ms

        t192 = raw_p * 192.0
        tk192 = int(round(t192)) % 192
        e192_ms = abs(t192 - round(t192)) * (mpm / 192.0)
        rep_cnt = len(tick_meas.get(tk192, set()))

        idx_c = int(np.searchsorted(ch_ts_arr, float(n["time_ms"])))
        gap = 999.0
        for j in (idx_c - 1, idx_c, idx_c + 1):
            if 0 <= j < ch_ts_arr.size:
                dg = abs(float(ch_ts_arr[j]) - float(n["time_ms"]))
                if 5.0 < dg < gap:
                    gap = dg

        aud = _audio_vote(t_raw, t_grid)

        if in_ramp or near_jump:
            reason = "physics"
            base_lbl = "변속 램프 구간" if in_ramp else "급변속 경계"
            aud_lbl = " · 오디오 정박 일치" if aud == "grid" else ""
            detail = f"{base_lbl} (1/{best_div}에서 {best_err_ms:+.1f}ms{aud_lbl})"
            cnt_phys += 1
        elif gap <= 35.0:
            reason = "real"
            detail = f"1즈레/플램 근접 (간격 {gap:.0f}ms)"
            cnt_real += 1
        elif rep_cnt >= 2 and (len(segs) == 1 or aud != "grid"):
            reason = "real"
            detail = f"정속 192틱 반복 ({tk192}/192 · {rep_cnt}마디)"
            cnt_real += 1
        elif aud == "grid" and abs(best_err_ms) <= 11.5 and gap > 35.0 and (len(segs) > 1 or e192_ms > 1.5):
            reason = "physics"
            detail = f"캡처 지터 의심 (1/{best_div} {best_err_ms:+.1f}ms · 오디오 정박)"
            cnt_phys += 1
        elif (e192_ms <= 1.5 and abs(best_err_ms) >= 9.0) or aud == "raw":
            reason = "real"
            detail = f"정속 비정박 ({tk192}/192" + (" · 오디오 비정박" if aud == "raw" else "") + ")"
            cnt_real += 1
        else:
            reason = "uncertain"
            detail = f"경계 확인 필요 (1/{best_div}에서 {best_err_ms:+.1f}ms)"
            cnt_unc += 1

        n["other_reason"] = reason
        n["other_detail"] = detail

    return {
        "total": len(notes_192),
        "real": cnt_real,
        "physics": cnt_phys,
        "uncertain": cnt_unc,
        "audio_checked": bool(flux is not None),
    }


def render_extracted_plane_chart_png(
    parsed: Dict[str, Any],
    out_png: Path,
    measures_per_col: int = 4,
    color_mode: str = "djmax",
) -> List[Dict[str, Any]]:
    """
    Render any parsed chart (from video extraction or editing) into a crisp multi-column
    flat plane-chart PNG (bottom-to-top, 4 measures per column) and return exact `columns`
    overlay metadata (`box`, `measure_lines`, `bars`) for live playhead tracking & click-to-seek!
    """
    mode = str(parsed.get("mode", "4B")).upper()
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}.get(mode, 4)
    notes = [n for n in (parsed.get("notes") or []) if isinstance(n, dict)]
    bpm_changes = [bc for bc in (parsed.get("bpm_changes") or []) if isinstance(bc, dict)]
    try:
        raw_bb = float(parsed.get("base_bpm") or 160.0)
        base_bpm = max(1.0, min(1200.0, raw_bb if math.isfinite(raw_bb) else 160.0))
    except (ValueError, TypeError):
        base_bpm = 160.0
    try:
        raw_tm = int(parsed.get("total_measures") or 1)
    except (ValueError, TypeError):
        raw_tm = 1
    total_measures = max(1, min(600, raw_tm))
    mpc = max(1, int(measures_per_col))
    n_cols = int(math.ceil(total_measures / float(mpc)))

    meas_px = 240
    lane_w = 30 if main_count <= 4 else (26 if main_count == 5 else 22)
    col_w = lane_w * main_count
    gutter_left = 46
    gutter_right = 30
    col_stride = col_w + gutter_left + gutter_right
    pad_top = 42
    pad_bot = 36
    pad_x = 24

    img_w = pad_x * 2 + n_cols * col_stride
    img_h = pad_top + mpc * meas_px + pad_bot
    canvas = np.full((img_h, img_w, 3), (18, 19, 22), dtype=np.uint8)

    # BGR palette matching app.js SUBDIV_COLORS & audio_video.py SUBDIV_COLORS_BGR identically
    subdiv_bgr = {
        4: (82, 82, 226),
        8: (228, 144, 72),
        12: (224, 108, 158),
        16: (56, 196, 232),
        24: (172, 104, 222),
        32: (54, 136, 232),
        48: (184, 201, 54),
        64: (68, 224, 146),
        192: (176, 162, 154),
    }
    subdiv_simple_bgr = {
        4: (82, 82, 226),
        8: (228, 144, 72),
        12: (224, 108, 158),
        16: (56, 196, 232),
        24: (224, 108, 158),
        32: (176, 162, 154),
        48: (224, 108, 158),
        64: (176, 162, 154),
        192: (176, 162, 154),
    }

    def _note_bgr(n: Dict[str, Any]) -> Tuple[int, int, int]:
        role = n.get("role", "main")
        if role == "side":
            return (161, 161, 70)
        if role == "trigger":
            return (68, 73, 210)
        try:
            sub_k = int(n.get("subdivision") or 16)
        except (ValueError, TypeError):
            sub_k = 16
        if color_mode == "subdivision":
            return subdiv_bgr.get(sub_k, (176, 162, 154))
        if color_mode == "subdivision_simple":
            return subdiv_simple_bgr.get(sub_k, (176, 162, 154))
        ln = str(n.get("lane", "1"))
        if mode == "4B":
            return (199, 146, 37) if ln in ("2", "3") else (75, 178, 219)
        if mode == "5B":
            if ln == "3":
                return (100, 205, 235)
            return (199, 146, 37) if ln in ("2", "4") else (75, 178, 219)
        return (199, 146, 37) if ln in ("2", "5") else (75, 178, 219)

    col_overlays: List[Dict[str, Any]] = []
    col_geoms: List[Tuple[int, int, int, int, int, int]] = []  # (x0, y_top, x1, y_bot, start_m, n_bars)

    y_bot = img_h - pad_bot
    for ci in range(n_cols):
        start_m = ci * mpc
        n_bars = min(mpc, total_measures - start_m)
        x0 = pad_x + ci * col_stride + gutter_left
        x1 = x0 + col_w
        y_top = y_bot - n_bars * meas_px
        col_geoms.append((x0, y_top, x1, y_bot, start_m, n_bars))

        # Pure-black track interior
        cv2.rectangle(canvas, (x0, y_top), (x1, y_bot), (0, 0, 0), -1)

        # Horizontal 1/16, 1/4, and measure boundary lines
        m_lines: List[float] = []
        bars_meta: List[Dict[str, float]] = []
        for bi in range(n_bars):
            yb = y_bot - bi * meas_px
            yt = yb - meas_px
            bars_meta.append({
                "yt": float(yt),
                "yb": float(yb),
                "start_u": float(start_m + bi),
                "len_u": 1.0,
            })
            for sub in range(1, 16):
                sy = int(round(yb - (sub / 16.0) * meas_px))
                col_line = (62, 66, 74) if (sub % 4 == 0) else (28, 30, 35)
                cv2.line(canvas, (x0, sy), (x1, sy), col_line, 1)

        for bi in range(n_bars + 1):
            my = y_bot - bi * meas_px
            m_lines.append(float(my))
            cv2.line(canvas, (x0 - 20, my), (x1, my), (145, 150, 162), 1)
            if bi < n_bars:
                m_num = start_m + bi + 1
                cv2.putText(
                    canvas, f"{m_num:03d}", (x0 - 38, my - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 200, 210), 1, cv2.LINE_AA
                )

        m_lines.sort()
        # Vertical lane dividers
        for li in range(main_count + 1):
            lx = x0 + li * lane_w
            c_div = (105, 110, 120) if li in (0, main_count) else (40, 44, 50)
            cv2.line(canvas, (lx, y_top), (lx, y_bot), c_div, 1)

        col_overlays.append({
            "col_index": ci,
            "box": [int(x0), int(y_top), int(x1), int(y_bot)],
            "lane_bounds": [float(x0 + li * lane_w) for li in range(main_count + 1)],
            "lanes": [{"name": str(li + 1), "role": "main"} for li in range(main_count)],
            "measure_lines": m_lines,
            "bars": bars_meta,
            "start_measure": int(start_m),
            "measure_count": int(n_bars),
        })

    # Helper to draw a note segment across one or more columns (handles multi-column LNs!)
    def _draw_note_span(m_start: float, m_end: float, role: str, lane_str: str, bgr: Tuple[int, int, int], is_long: bool):
        if not (math.isfinite(m_start) and math.isfinite(m_end)):
            return
        if m_start < -1e-4 or m_start >= float(total_measures) - 1e-4:
            return
        m_end = max(m_start, min(float(total_measures), m_end))
        c_start = max(0, min(n_cols - 1, int(math.floor(m_start / mpc))))
        c_end = max(c_start, min(n_cols - 1, int(math.floor(max(m_start, m_end - 1e-6) / mpc))))
        for ci in range(c_start, c_end + 1):
            x0, y_top, x1, y_bot_c, sm, nb = col_geoms[ci]
            s_clamped = max(float(sm), m_start)
            e_clamped = min(float(sm + nb), m_end)
            yb_n = int(round(y_bot_c - (s_clamped - sm) * meas_px))
            yt_n = int(round(y_bot_c - (e_clamped - sm) * meas_px))
            if role in ("side", "trigger"):
                mid_x = x0 + col_w // 2
                nx0, nx1 = (x0 + 1, mid_x - 1) if lane_str in ("SL", "TL") else (mid_x + 1, x1 - 1)
            else:
                try:
                    li = int(lane_str) - 1
                except ValueError:
                    continue
                if li < 0 or li >= main_count:
                    continue
                nx0 = x0 + li * lane_w + 1
                nx1 = x0 + (li + 1) * lane_w - 1

            if is_long:
                body_c = tuple(int(c * 0.68) for c in bgr)
                top_y = max(y_top, min(yb_n - 4, yt_n))
                bot_y = min(y_bot_c, yb_n)
                if bot_y > top_y:
                    cv2.rectangle(canvas, (nx0, top_y), (nx1, bot_y), body_c, -1)
                    if ci == c_start:
                        cv2.rectangle(canvas, (nx0, max(top_y, bot_y - 5)), (nx1, bot_y), bgr, -1)
            else:
                if ci == c_start:
                    cv2.rectangle(canvas, (nx0, max(y_top, yb_n - 5)), (nx1, min(y_bot_c, yb_n)), bgr, -1)

    # Layer 1: Side tracks underneath
    def _note_span_vals(n: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        try:
            ms = float(n.get("measure") or 0) + float(n.get("pos") or 0.0)
            dur = max(0.0, float(n.get("duration") or 0.0))
            if not (math.isfinite(ms) and math.isfinite(dur)):
                return None
            return ms, ms + dur
        except (ValueError, TypeError):
            return None

    for n in notes:
        if n.get("role") == "side":
            sp = _note_span_vals(n)
            if sp is not None:
                _draw_note_span(sp[0], sp[1], "side", str(n.get("lane", "SL")), _note_bgr(n), n.get("kind") == "long")
    # Layer 2: 8B Triggers
    for n in notes:
        if n.get("role") == "trigger":
            sp = _note_span_vals(n)
            if sp is not None:
                _draw_note_span(sp[0], sp[1], "trigger", str(n.get("lane", "TL")), _note_bgr(n), n.get("kind") == "long")
    # Layer 3: Main notes on top
    for n in notes:
        if n.get("role", "main") == "main":
            sp = _note_span_vals(n)
            if sp is not None:
                _draw_note_span(sp[0], sp[1], "main", str(n.get("lane", "1")), _note_bgr(n), n.get("kind") == "long")

    # Green BPM & SOFLAN markers (hide internal phase-sync bridges & grouped ramp micro-steps)
    def _fmt_bpm_short(v: float) -> str:
        return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"

    # 1) Draw translucent ramp bands for gradual acceleration / deceleration ranges
    for bc in bpm_changes:
        if bc.get("is_bridge") or bc.get("is_ramp_step"):
            continue
        r_start = bc.get("ramp_start_measure")
        if r_start is None:
            continue
        try:
            r_s = float(r_start)
            r_e = float(bc.get("measure") if bc.get("measure") is not None else r_s)
            from_b = float(bc.get("ramp_from_bpm") if bc.get("ramp_from_bpm") is not None else base_bpm)
            to_b = float(bc.get("bpm") if bc.get("bpm") is not None else base_bpm)
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(r_s) and math.isfinite(r_e) and math.isfinite(from_b) and math.isfinite(to_b)):
            continue
        if r_e <= r_s + 1e-4:
            continue
        if r_e <= 0.0 or r_s >= float(total_measures):
            continue
        r_s = max(0.0, r_s)
        r_e = min(float(total_measures), r_e)
        is_accel = to_b >= from_b
        band_bgr = np.array([150, 205, 40] if is_accel else [245, 165, 65], dtype=np.float32)
        line_bgr = (155, 215, 45) if is_accel else (245, 175, 75)

        c_start = max(0, min(n_cols - 1, int(math.floor(r_s / mpc))))
        c_end = max(c_start, min(n_cols - 1, int(math.floor(max(r_s, r_e - 1e-6) / mpc))))
        for ci in range(c_start, c_end + 1):
            x0, y_top_c, x1, y_bot_c, sm, nb = col_geoms[ci]
            s_cl = max(float(sm), r_s)
            e_cl = min(float(sm + nb), r_e)
            yb_r = max(y_top_c, min(y_bot_c, int(round(y_bot_c - (s_cl - sm) * meas_px))))
            yt_r = max(y_top_c, min(y_bot_c, int(round(y_bot_c - (e_cl - sm) * meas_px))))
            if yb_r > yt_r:
                roi_band = canvas[yt_r:yb_r, x0:x1].astype(np.float32)
                canvas[yt_r:yb_r, x0:x1] = np.clip(roi_band * 0.85 + band_bgr * 0.15, 0, 255).astype(np.uint8)
            if ci == c_start:
                for dx in range(x0 - 3, x1 + 3, 6):
                    cv2.line(canvas, (dx, yb_r), (min(x1 + 3, dx + 3), yb_r), line_bgr, 1)
            if ci == c_end:
                cv2.line(canvas, (x0 - 4, yt_r), (x1 + 4, yt_r), line_bgr, 1)
                lbl_r = f"{_fmt_bpm_short(from_b)}>{_fmt_bpm_short(to_b)}"
                cv2.putText(canvas, lbl_r, (x1 + 4, yt_r - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.30, line_bgr, 1, cv2.LINE_AA)

    # 2) Base BPM + discrete step SOFLAN markers
    bpm_marks = [{"measure": 0.0, "bpm": base_bpm}] + [
        bc for bc in bpm_changes
        if not bc.get("is_bridge") and not bc.get("is_ramp_step") and bc.get("ramp_start_measure") is None
    ]
    for bm in bpm_marks:
        try:
            m_val = float(bm.get("measure") if bm.get("measure") is not None else 0.0)
            b_val = float(bm.get("bpm") if bm.get("bpm") is not None else base_bpm)
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(m_val) and math.isfinite(b_val)):
            continue
        if m_val < -1e-4 or m_val > float(total_measures) + 1e-4:
            continue
        ci = max(0, min(n_cols - 1, int(math.floor(m_val / mpc))))
        x0, y_top_c, x1, y_bot_c, sm, _nb = col_geoms[ci]
        by = max(y_top_c, min(y_bot_c, int(round(y_bot_c - (m_val - sm) * meas_px))))
        cv2.line(canvas, (x0 - 4, by), (x1 + 4, by), (0, 230, 0), 1)
        b_txt = _fmt_bpm_short(b_val)
        cv2.putText(canvas, b_txt, (x1 + 5, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 235, 0), 1, cv2.LINE_AA)

    # Header tag
    cv2.putText(
        canvas,
        f"{mode} PLANE CHART  |  {base_bpm:.1f} BPM  |  {len(notes)} NOTES  |  {total_measures} MEASURES",
        (pad_x, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (185, 192, 204),
        1,
        cv2.LINE_AA,
    )

    ok_enc, enc_buf = cv2.imencode(".png", canvas)
    if not ok_enc:
        raise RuntimeError("평면 채보 PNG 인코딩 실패")
    enc_buf.tofile(str(out_png))
    return col_overlays
