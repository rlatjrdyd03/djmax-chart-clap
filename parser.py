"""
Plane Chart Image Parser for DJMAX RESPECT V (4B / 5B / 6B / 8B).

Supports multi-column plane chart images (such as EZ2PATTERN exports, full-page
screenshots, DPC viewer captures, and BMS-style 2D chart strips) in both:
  - 'overlay' layout (main button lanes with wide overlaid Side / 8B Trigger bars)
  - 'separated' layout (dedicated outer columns for Side / 8B Trigger lanes)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _smooth_1d(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(arr) < k:
        return arr.astype(np.float64)
    kernel = np.ones(k, dtype=np.float64) / float(k)
    return np.convolve(arr.astype(np.float64), kernel, mode="same")


def _find_1d_runs(mask: np.ndarray, min_len: int = 1, merge_gap: int = 0) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if merge_gap > 0 and len(runs) > 1:
        merged = [runs[0]]
        for s, e in runs[1:]:
            ps, pe = merged[-1]
            if s - pe <= merge_gap:
                merged[-1] = (ps, e)
            else:
                merged.append((s, e))
        runs = merged
    return [(s, e) for s, e in runs if (e - s) >= min_len]


def _estimate_period_autocorr(signal: np.ndarray, min_p: int, max_p: int) -> Optional[float]:
    sig = signal.astype(np.float64) - np.median(signal)
    sig = np.maximum(sig, 0.0)
    if np.max(sig) <= 1e-6 or len(sig) <= min_p + 4:
        return None
    max_p = min(max_p, len(sig) - 2)
    if max_p <= min_p:
        return None

    best_lag = None
    best_score = -1.0
    norm = float(np.dot(sig, sig)) + 1e-9
    scores = np.zeros(max_p + 1, dtype=np.float64)
    for lag in range(min_p, max_p + 1):
        c = float(np.dot(sig[:-lag], sig[lag:])) / norm
        scores[lag] = c
        if c > best_score:
            best_score = c
            best_lag = lag

    if best_lag is None or best_score < 0.06:
        return None

    if min_p < best_lag < max_p:
        y0, y1, y2 = scores[best_lag - 1], scores[best_lag], scores[best_lag + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 1.0:
                return float(best_lag) + delta
    return float(best_lag)


def detect_chart_columns(
    img_bgr: np.ndarray,
    forced_col_count: Optional[int] = None,
) -> Tuple[List[Tuple[int, int, int, int]], Dict[str, Any]]:
    """
    Detect vertical chart columns [(x0, x1, y0, y1), ...] in reading order:
      - Top-to-bottom across wrapped horizontal row bands (for long songs wrapped into 2-5 rows)
      - Left-to-right within each row band
    Works seamlessly on both dark-background and white-background (ez2pattern.kr) screenshots.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))

    # Step 1: Split image vertically into 1 or more Row Bands of chart columns.
    # Inside any row of chart columns, dark vertical track interiors + multiple vertical column/lane borders exist,
    # whereas inter-row gaps (and top/bottom page headers) lack dark track columns with periodic horizontal grid lines.
    min_track_w = max(28, min(90, w // 35))
    if w < 280:
        min_track_w = max(20, w // 5)

    # Determine whether the outer page/gutter background is LIGHT (e.g. ez2pattern.kr white #fff)
    # or DARK (e.g. #121316 dark canvas).
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_page = float(np.median(border_pixels))
    is_light_bg = bg_page > 128.0

    horiz_seg_all = cv2.morphologyEx(
        (dy > 11.0).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((1, max(18, min_track_w // 2)), np.uint8),
    )

    if is_light_bg:
        # On white/light pages, dark chart track boxes (gray < bg_page - 80) stand out sharply
        # against white gutters & white inter-row gaps!
        dark_interior = (gray < (bg_page - 80.0)).astype(np.uint8)
        dark_wide = cv2.morphologyEx(dark_interior, cv2.MORPH_OPEN, np.ones((1, max(18, min_track_w // 2)), np.uint8))
        dark_frac = np.mean(dark_wide > 0, axis=1)
        v_borders_count = np.sum(dx > 35.0, axis=1)
        # Exclude full-width dark/orange navbars (dark_frac > 0.94)
        row_is_track = (dark_frac > 0.06) & (dark_frac < 0.94) & (v_borders_count >= 2)
        row_bands = _find_1d_runs(row_is_track, min_len=max(45, min(140, h // 8)), merge_gap=6)
    else:
        dark_wide = np.zeros_like(gray, dtype=np.uint8)
        # On dark pages, exclude full-width top/bottom header bars, then split if empty horizontal gaps (>=16px) exist
        bg_global = float(np.median(gray))
        header_like = (np.mean(np.abs(gray - bg_global) > 6.0, axis=1) > 0.85) | (np.mean(dy > 10.0, axis=1) > 0.82)
        yt = 0
        for r in range(int(h * 0.22)):
            if header_like[r]:
                yt = r + 1
        yb = h
        for r in range(h - 1, int(h * 0.85), -1):
            if header_like[r]:
                yb = r
        # Check if multiple stacked row bands exist inside [yt, yb] separated by >=16px completely blank dark gaps
        active_row = (np.mean(np.abs(gray[yt:yb, :] - bg_global) > 5.0, axis=1) > 0.03) | (np.mean(dx[yt:yb, :] > 12.0, axis=1) > 0.01)
        sub_bands = _find_1d_runs(active_row, min_len=max(45, (yb - yt) // 10), merge_gap=14)
        row_bands = [(yt + a, yt + b) for a, b in sub_bands] if sub_bands else [(yt, yb)]

    if not row_bands:
        row_bands = [(0, h)]

    all_refined_cols: List[Tuple[int, int, int, int]] = []

    for rb_top, rb_bot in row_bands:
        y_band_top = max(0, rb_top - 4)
        y_band_bot = min(h, rb_bot + 4)
        sub_gray = gray[y_band_top:y_band_bot, :]
        sub_dark = dark_wide[y_band_top:y_band_bot, :]
        bh = sub_gray.shape[0]
        bg_band = bg_page if is_light_bg else float(np.median(sub_gray))

        horiz_seg = horiz_seg_all[y_band_top:y_band_bot, :]

        win_h = min(bh, max(48, bh // 5))
        stride = max(16, win_h // 3)
        slice_scores = []
        for ys in range(0, max(1, bh - win_h + 1), stride):
            ye = min(bh, ys + win_h)
            s_h = np.mean(horiz_seg[ys:ye, :] > 0, axis=0)
            s_d = np.mean(sub_dark[ys:ye, :] > 0, axis=0) if is_light_bg else 0.0
            s_c = np.mean(np.abs(sub_gray[ys:ye, :] - bg_band) > 5.0, axis=0)
            slice_scores.append(s_h * 3.0 + s_d * 2.0 + s_c * 0.35)
        if bh > win_h:
            ys, ye = bh - win_h, bh
            slice_scores.append(
                np.mean(horiz_seg[ys:ye, :] > 0, axis=0) * 3.0
                + (np.mean(sub_dark[ys:ye, :] > 0, axis=0) * 2.0 if is_light_bg else 0.0)
                + np.mean(np.abs(sub_gray[ys:ye, :] - bg_band) > 5.0, axis=0) * 0.35
            )

        col_profile = np.max(np.vstack(slice_scores), axis=0) if slice_scores else np.mean(horiz_seg > 0, axis=0)
        col_smooth = _smooth_1d(col_profile, 3)

        best_runs: List[Tuple[int, int]] = []
        best_quality = -1e9
        max_s = float(np.max(col_smooth)) + 1e-6
        min_s = float(np.percentile(col_smooth, 8))

        for alpha in np.linspace(0.14, 0.58, 18):
            thr = min_s + alpha * (max_s - min_s)
            runs = _find_1d_runs(col_smooth > thr, min_len=min_track_w, merge_gap=2)
            if not runs:
                continue
            widths = np.array([e - s for s, e in runs], dtype=np.float64)
            med_w = float(np.median(widths))
            valid = [(s, e) for s, e in runs if 0.65 * med_w <= (e - s) <= 1.45 * med_w]
            if not valid:
                continue
            w_arr = np.array([e - s for s, e in valid], dtype=np.float64)
            cv_w = float(np.std(w_arr) / (np.mean(w_arr) + 1e-6))
            if forced_col_count is not None and len(row_bands) == 1 and len(valid) == forced_col_count:
                q = 200.0 - cv_w * 60.0
            else:
                q = len(valid) * 4.0 - cv_w * 55.0
                if len(valid) >= 2:
                    gaps = np.array([valid[i + 1][0] - valid[i][1] for i in range(len(valid) - 1)], dtype=np.float64)
                    if np.any(gaps < 4):
                        q -= 30.0
                    cv_g = float(np.std(gaps) / (np.mean(gaps) + 1e-6)) if np.mean(gaps) > 1 else 0.0
                    q -= cv_g * 15.0
            if q > best_quality:
                best_quality = q
                best_runs = valid

        if not best_runs:
            if len(row_bands) == 1:
                best_runs = [(int(w * 0.05), int(w * 0.95))]
            else:
                continue

        band_cols: List[Tuple[int, int, int, int]] = []
        for s, e in best_runs:
            col_h_act = np.mean(horiz_seg[:, max(0, s):min(w, e)] > 0, axis=1) > 0.15
            if is_light_bg:
                col_h_act = col_h_act | (np.mean(sub_dark[:, max(0, s):min(w, e)] > 0, axis=1) > 0.45)
            act_ys = np.where(col_h_act)[0]
            cy0 = y_band_top + (max(0, int(act_ys[0]) - 5) if len(act_ys) >= 2 else 0)
            cy1 = y_band_top + (min(bh, int(act_ys[-1]) + 6) if len(act_ys) >= 2 else bh)

            local_dx = dx[cy0:cy1, :]
            v_str = np.mean(local_dx, axis=0)
            med_v = float(np.median(v_str)) + 1e-6

            ls0, ls1 = max(0, s - 8), min(w - 1, s + 9)
            rs0, rs1 = max(0, e - 8), min(w - 1, e + 9)

            bx0 = ls0 + int(np.argmax(v_str[ls0:ls1])) if (ls1 > ls0 and float(np.max(v_str[ls0:ls1])) > med_v * 1.4) else s
            bx1 = rs0 + int(np.argmax(v_str[rs0:rs1])) if (rs1 > rs0 and float(np.max(v_str[rs0:rs1])) > med_v * 1.4) else e
            band_cols.append((int(bx0), int(bx1), int(cy0), int(cy1)))

        if len(band_cols) >= 2:
            target_w = int(round(float(np.median([c[1] - c[0] for c in band_cols]))))
            norm_band = []
            for x0, x1, cy0, cy1 in band_cols:
                if abs((x1 - x0) - target_w) <= 6:
                    x0 = max(0, x1 - target_w)
                norm_band.append((x0, x1, cy0, cy1))
            band_cols = norm_band

        all_refined_cols.extend(band_cols)

    if len(all_refined_cols) >= 2:
        target_w_all = int(round(float(np.median([c[1] - c[0] for c in all_refined_cols]))))
        all_refined_cols = [
            (max(0, x1 - target_w_all) if abs((x1 - x0) - target_w_all) <= 6 else x0, x1, cy0, cy1)
            for x0, x1, cy0, cy1 in all_refined_cols
        ]

    meta = {
        "image_width": w,
        "image_height": h,
        "row_bands": [[int(a), int(b)] for a, b in row_bands],
        "column_count": len(all_refined_cols),
    }
    return all_refined_cols, meta


def detect_column_measures(
    img_bgr: np.ndarray,
    columns: List[Tuple[int, int, int, int]],
    measures_per_column: Optional[int] = None,
) -> Tuple[List[List[float]], float]:
    """
    Detect measure boundary Y-coordinates [y_0, y_1, ..., y_M] (top-to-bottom pixel Y)
    for each column, accurately supporting partial final columns.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    col_line_profiles: List[np.ndarray] = []
    for x0, x1, y0, y1 in columns:
        ix0 = min(x1 - 2, x0 + 2)
        ix1 = max(ix0 + 2, x1 - 2)
        g_strip = gray[y0:y1, ix0:ix1]
        s_strip = hsv[y0:y1, ix0:ix1, 1]
        bh = g_strip.shape[0]
        if bh < 16:
            col_line_profiles.append(np.zeros(max(1, bh), dtype=np.float64))
            continue

        above = np.vstack([g_strip[:1, :], g_strip[:-1, :]])
        below = np.vstack([g_strip[1:, :], g_strip[-1:, :]])
        above2 = np.vstack([g_strip[:2, :], g_strip[:-2, :]])
        below2 = np.vstack([g_strip[2:, :], g_strip[-2:, :]])

        ridge = np.maximum(g_strip - 0.5 * (above + below), (g_strip - 0.5 * (above2 + below2)) * 0.85)
        ridge = np.maximum(ridge, 0.0)
        neutral_weight = np.clip(1.0 - (s_strip - 45.0) / 140.0, 0.2, 1.0)
        prof = np.percentile(ridge * neutral_weight, 65, axis=1).astype(np.float64)
        col_line_profiles.append(prof)

    max_len = max((len(p) for p in col_line_profiles), default=0)
    if max_len < 20:
        return [[float(y0), float(y1)] for _, _, y0, y1 in columns], float(max(20, max_len))

    # Build consensus measure-line signal across full-height columns (relative to each column's own top y0,
    # aligning phases via cross-correlation so multi-row screenshots with different y0 bands combine cleanly!)
    full_profs = [p for p in col_line_profiles if len(p) >= max_len * 0.80]
    if not full_profs:
        full_profs = [col_line_profiles[0]]
    ref_p = full_profs[0]
    aligned_profs = [ref_p]
    for p in full_profs[1:]:
        ml = min(len(ref_p), len(p))
        best_sh = 0
        best_c = -1e9
        for sh in range(-8, 9):
            if sh >= 0:
                c = float(np.dot(ref_p[sh:ml], p[:ml - sh]))
            else:
                c = float(np.dot(ref_p[:ml + sh], p[-sh:ml]))
            if c > best_c:
                best_c = c
                best_sh = sh
        shifted = np.zeros_like(ref_p)
        if best_sh >= 0:
            cp = min(len(ref_p) - best_sh, len(p))
            shifted[best_sh:best_sh + cp] = p[:cp]
        else:
            cp = min(len(ref_p), len(p) + best_sh)
            shifted[:cp] = p[-best_sh:-best_sh + cp]
        aligned_profs.append(shifted)
    avg_prof = np.median(np.vstack(aligned_profs), axis=0)

    if measures_per_column is not None and measures_per_column >= 1:
        active_idx = np.where(avg_prof > max(3.0, np.percentile(avg_prof, 85) * 0.35))[0]
        span = float(active_idx[-1] - active_idx[0]) if len(active_idx) >= 2 else float(len(avg_prof))
        est_measure_h = span / float(measures_per_column)
    else:
        raw_p = _estimate_period_autocorr(avg_prof, min_p=24, max_p=max(40, int(len(avg_prof) * 0.65)))
        if raw_p is None:
            est_measure_h = float(len(avg_prof)) / 4.0
        else:
            est_measure_h = raw_p
            if raw_p * 4.0 <= len(avg_prof) * 1.06:
                best_phase = int(np.argmax([
                    np.mean([avg_prof[int(round(ph + k * raw_p))]
                             for k in range(int((len(avg_prof) - ph - 1) // raw_p) + 1)])
                    for ph in range(max(1, int(round(raw_p))))
                ]))
                vals = [
                    avg_prof[max(0, min(len(avg_prof) - 1, int(round(best_phase + k * raw_p))))]
                    for k in range(int((len(avg_prof) - best_phase - 1) // raw_p) + 1)
                ]
                if len(vals) >= 4:
                    mod4 = [np.mean(vals[o::4]) for o in range(4)]
                    top_m = max(mod4)
                    rest_m = (sum(mod4) - top_m) / 3.0 + 1e-6
                    if top_m > rest_m * 1.25:
                        est_measure_h = raw_p * 4.0
            if est_measure_h == raw_p and raw_p * 2.0 <= len(avg_prof) * 1.06 and raw_p < 110:
                best_phase = int(np.argmax([
                    np.mean([avg_prof[int(round(ph + k * raw_p))]
                             for k in range(int((len(avg_prof) - ph - 1) // raw_p) + 1)])
                    for ph in range(max(1, int(round(raw_p))))
                ]))
                vals = [
                    avg_prof[max(0, min(len(avg_prof) - 1, int(round(best_phase + k * raw_p))))]
                    for k in range(int((len(avg_prof) - best_phase - 1) // raw_p) + 1)
                ]
                if len(vals) >= 4:
                    mod2 = [np.mean(vals[o::2]) for o in range(2)]
                    if max(mod2) > (min(mod2) + 1e-6) * 1.25:
                        est_measure_h = raw_p * 2.0

    est_measure_h = max(32.0, est_measure_h)

    all_col_measures: List[List[float]] = []
    for idx, (x0, x1, y0, y1) in enumerate(columns):
        prof = col_line_profiles[idx]
        plen = len(prof)
        peak_rows = np.where(prof > max(4.0, float(np.max(prof)) * 0.25))[0]
        if len(peak_rows) < 2:
            all_col_measures.append([])
            continue

        act_top = int(peak_rows[0])
        act_bot = int(peak_rows[-1])
        act_span = float(act_bot - act_top)
        if act_span < est_measure_h * 0.45:
            all_col_measures.append([])
            continue

        n_meas = max(1, int(round(act_span / est_measure_h)))
        if measures_per_column is not None and idx < len(columns) - 1:
            n_meas = measures_per_column

        search_r = min(int(est_measure_h * 0.35), 32)
        best_grid: List[float] = []
        best_g_score = -1e9

        h_candidates = [est_measure_h]
        if n_meas >= 2:
            h_candidates = list(np.linspace(est_measure_h * 0.985, est_measure_h * 1.015, 9))

        # Only use ref_lines from an earlier column in the SAME vertical row band!
        ref_lines = None
        for prev_i in range(idx):
            if abs(columns[prev_i][3] - y1) <= 16 and len(all_col_measures[prev_i]) >= 3:
                ref_lines = all_col_measures[prev_i]
                break

        for mh in h_candidates:
            t_min = max(0, act_top - search_r)
            t_max = min(plen - 1, act_top + search_r)
            for t0 in range(t_min, t_max + 1):
                t_end = t0 + n_meas * mh
                if t_end > plen + 5:
                    continue
                pts = [t0 + k * mh for k in range(n_meas + 1)]
                sc = 0.0
                for p in pts:
                    pi = int(round(p))
                    w0, w1 = max(0, pi - 2), min(plen, pi + 3)
                    if w1 > w0:
                        sc += float(np.max(prof[w0:w1]))
                    if ref_lines is not None:
                        gy = y0 + p
                        min_d = min(abs(gy - ry) for ry in ref_lines)
                        if min_d <= 1.5:
                            sc += 45.0
                if sc > best_g_score:
                    best_g_score = sc
                    best_grid = pts

        if not best_grid:
            mh = act_span / float(n_meas)
            best_grid = [act_top + k * mh for k in range(n_meas + 1)]

        snapped_grid: List[float] = []
        peak_thr = max(4.0, float(np.percentile(prof, 80)))
        for p in best_grid:
            gy = y0 + p
            if ref_lines is not None:
                nearest_ref = min(ref_lines, key=lambda ry: abs(gy - ry))
                if abs(gy - nearest_ref) <= 2.5:
                    snapped_grid.append(float(nearest_ref))
                    continue
            pi = int(round(p))
            w0, w1 = max(0, pi - 2), min(plen, pi + 3)
            if w1 > w0 and float(np.max(prof[w0:w1])) >= peak_thr:
                snapped_grid.append(float(y0 + w0 + int(np.argmax(prof[w0:w1]))))
            else:
                snapped_grid.append(float(y0 + p))

        all_col_measures.append(snapped_grid)

    return all_col_measures, est_measure_h


def detect_column_lanes(
    img_bgr: np.ndarray,
    col_box: Tuple[int, int, int, int],
    mode: str = "4B",
    layout_style: str = "auto",
) -> Tuple[List[float], List[Tuple[str, str]]]:
    """
    Determine internal lane X boundaries [lx_0, lx_1, ..., lx_K] and lane metadata
    [(lane_name, role), ...] inside a chart column.
    """
    x0, x1, y0, y1 = col_box
    cw = float(x1 - x0)
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}.get(mode.upper(), 4)

    gray = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Detect vertical lane dividers specifically on rows WITHOUT bright notes (empty background rows),
    # so note vertical edges don't bias divider line detection!
    row_bright = np.percentile(gray, 85, axis=1)
    quiet_rows = row_bright < float(np.percentile(row_bright, 60)) + 15.0
    g_sub = gray[quiet_rows, :] if np.sum(quiet_rows) >= 16 else gray
    # Use horizontal 1px ridge filter so divider x lands on the EXACT divider center pixel (never +1px into right lane!)
    left_n = np.hstack([g_sub[:, :1], g_sub[:, :-1]])
    right_n = np.hstack([g_sub[:, 1:], g_sub[:, -1:]])
    ridge_x = np.abs(g_sub - 0.5 * (left_n + right_n))
    v_prof = np.mean(ridge_x, axis=0)

    def _test_equal_division(k: int) -> float:
        if k <= 1:
            return 0.0
        step = cw / float(k)
        hits = []
        for i in range(1, k):
            xi = int(round(i * step))
            w0, w1 = max(2, xi - 2), min(int(cw) - 2, xi + 3)
            if w1 > w0:
                hits.append(float(np.max(v_prof[w0:w1])))
        if not hits:
            return 0.0
        # Require EVERY divider to exist (minimum + mean), preventing false harmonic multiples (e.g. 8 vs 4)
        return 0.55 * float(np.mean(hits)) + 0.45 * float(np.min(hits))

    if layout_style == "overlay":
        chosen_k = main_count
    elif layout_style == "separated":
        if mode.upper() == "8B":
            chosen_k = 10 if _test_equal_division(10) > _test_equal_division(8) * 1.05 else 8
        else:
            chosen_k = main_count + 2
    else:
        candidates = [6, 8, 10] if mode.upper() == "8B" else [main_count, main_count + 2]
        scores = {k: _test_equal_division(k) for k in candidates}
        chosen_k = max(scores, key=lambda k: scores[k])

    if chosen_k == main_count:
        lanes_meta = [(str(i + 1), "main") for i in range(main_count)]
    elif mode.upper() == "8B" and chosen_k == 8:
        lanes_meta = [("TL", "trigger")] + [(str(i + 1), "main") for i in range(6)] + [("TR", "trigger")]
    elif mode.upper() == "8B" and chosen_k == 10:
        lanes_meta = (
            [("SL", "side"), ("TL", "trigger")]
            + [(str(i + 1), "main") for i in range(6)]
            + [("TR", "trigger"), ("SR", "side")]
        )
    else:
        lanes_meta = [("SL", "side")] + [(str(i + 1), "main") for i in range(main_count)] + [("SR", "side")]

    step = cw / float(chosen_k)
    bounds = [float(x0)]
    med_v = float(np.median(v_prof))
    for i in range(1, chosen_k):
        pred = i * step
        pi = int(round(pred))
        w0, w1 = max(2, pi - 2), min(int(cw) - 2, pi + 3)
        if w1 > w0 and float(np.max(v_prof[w0:w1])) > med_v * 1.3:
            bounds.append(float(x0 + w0 + int(np.argmax(v_prof[w0:w1]))))
        else:
            bounds.append(float(x0 + pred))
    bounds.append(float(x1))

    return bounds, lanes_meta


def _classify_bgr_pixel_or_mean(bgr: np.ndarray, mode: str, default_role: str = "main") -> str:
    """
    Classify BGR color using hue/channel ratios (invariant to dimmed long-note body brightness!).
    Distinguishes:
      - Red / Crimson -> 8B Trigger ('trigger')
      - Cyan / Teal / Emerald / Orange -> Side Track ('side')
      - White / Silver, Royal/Sky Blue, Gold/Yellow -> Main Button ('main')
    """
    if default_role != "main":
        return default_role
    b, g, r = float(bgr[0]), float(bgr[1]), float(bgr[2])
    cmax = max(r, g, b)
    cmin = min(r, g, b)
    if cmax < 45.0:
        return "main"
    sat = (cmax - cmin) / (cmax + 1e-6)
    if sat < 0.30:
        return "main"  # White / gray

    # Red / Crimson (R dominant over both G and B)
    if r > g * 1.65 and r > b * 1.55:
        return "trigger" if mode.upper() == "8B" else "side"

    # Cyan / Teal (both B and G high and balanced, R very low; distinct from DJMAX royal/sky blue where G/B ~= 0.61)
    if b > r * 2.3 and g > r * 2.3 and g > b * 0.82:
        return "side"

    # Pure Green / Emerald
    if g > b * 1.35 and g > r * 1.35:
        return "side"

    # Orange (R > 1.45*G and B low; distinct from Gold/Yellow where G >= 0.78*R)
    if r > g * 1.45 and g > b * 1.5 and r > b * 2.4:
        return "side"

    return "main"


def quantize_measure_pos(
    raw_pos: float,
    measure_px: float,
    allowed_divs: List[int],
    min_offgrid_px: float = 1.15,
    min_offgrid_m: float = 0.0,
) -> Tuple[int, float, int]:
    complexity_cost_px = {
        1: 0.0,
        2: 0.05,
        4: 0.10,
        8: 0.22,
        12: 0.52,
        16: 0.36,
        24: 0.80,
        32: 0.74,
        48: 1.30,
        64: 1.25,
    }

    best_score = 1e9
    best_num = 0
    best_den = 16
    best_err_px = 1e9
    best_err_m = 1.0

    for d in sorted(allowed_divs):
        k = int(round(raw_pos * d))
        q = float(k) / float(d)
        err_m = abs(raw_pos - q)
        err_px = err_m * measure_px
        cost = err_px + complexity_cost_px.get(d, 1.5)
        if cost < best_score - 1e-6:
            best_score = cost
            best_num = k
            best_den = d
            best_err_px = err_px
            best_err_m = err_m

    # If the note does not cleanly fit any standard 1/4..1/64 grid (e.g. 5/7-tuplets, 1/96+,
    # intentional zures, or off-grid beats), classify as 192 ("Other / Non-64th") and keep raw_pos!
    max_div = max(allowed_divs) if allowed_divs else 64
    offgrid_m_thr = max(0.28 / float(max(64, max_div)), float(min_offgrid_m))
    if best_err_m > offgrid_m_thr and best_err_px >= min_offgrid_px:
        carry = 0
        q_pos = float(raw_pos)
        if q_pos >= 1.0 - 1e-7:
            carry = 1
            q_pos = 0.0
        elif q_pos < 0.0:
            carry = -1
            q_pos = max(0.0, 1.0 + q_pos)
        return carry, round(q_pos, 6), 192

    g = math.gcd(abs(best_num), best_den)
    red_den = best_den // g if g > 0 else best_den
    if red_den in (1, 2):
        disp_den = 4
    elif red_den in (3, 6):
        disp_den = 12
    else:
        disp_den = red_den

    carry = 0
    q_pos = float(best_num) / float(best_den)
    if q_pos >= 1.0 - 1e-7:
        carry = 1
        q_pos = 0.0
    elif q_pos < 0.0:
        carry = -1
        q_pos = max(0.0, 1.0 + q_pos)

    return carry, round(q_pos, 6), disp_den


def compute_timing_map(
    notes: List[Dict[str, Any]],
    base_bpm: float,
    offset_ms: float = 0.0,
    bpm_changes: Optional[List[Dict[str, Any]]] = None,
    beats_per_measure: float = 4.0,
) -> List[Dict[str, Any]]:
    bpm = max(1.0, float(base_bpm))
    # Use identical Schumaker ramp timing as WebAudio preview & MP4 export for standard 4/4 charts
    if abs(float(beats_per_measure) - 4.0) < 1e-6 and bpm_changes and any(
        ch.get("ramp_id") is not None for ch in bpm_changes
    ):
        from audio_video import _build_timing_segments, _measure_pos_to_ms
        t_segs = _build_timing_segments(bpm, float(offset_ms), bpm_changes)
        for n in notes:
            m_start = float(n["measure"]) + float(n["pos"])
            dur = max(0.0, float(n.get("duration", 0.0)))
            n["time_ms"] = round(_measure_pos_to_ms(m_start, t_segs), 3)
            n["end_time_ms"] = round(_measure_pos_to_ms(m_start + dur, t_segs), 3) if dur > 0 else n["time_ms"]
        notes.sort(key=lambda x: (x["time_ms"], str(x.get("lane", ""))))
        for idx, n in enumerate(notes):
            n["id"] = idx
        return notes

    segments: List[Tuple[float, float]] = [(0.0, bpm)]
    if bpm_changes:
        clean_chs: List[Tuple[float, float]] = []
        for ch in bpm_changes:
            if not isinstance(ch, dict):
                continue
            try:
                m_v = float(ch.get("measure"))
                b_v = float(ch.get("bpm"))
            except (ValueError, TypeError):
                continue
            if not (math.isfinite(m_v) and math.isfinite(b_v)):
                continue
            clean_chs.append((max(0.0, m_v), max(1.0, min(1200.0, b_v))))
        clean_chs.sort(key=lambda t: t[0])
        for m, b in clean_chs:
            if m <= segments[-1][0] + 1e-6:
                segments[-1] = (segments[-1][0], b)
            else:
                segments.append((m, b))

    seg_starts_ms: List[Tuple[float, float, float]] = []
    cur_ms = float(offset_ms)
    for i, (m_start, seg_bpm) in enumerate(segments):
        if i > 0:
            prev_m, prev_ms, prev_bpm = seg_starts_ms[-1]
            cur_ms = prev_ms + (m_start - prev_m) * (60000.0 / prev_bpm) * beats_per_measure
        seg_starts_ms.append((m_start, cur_ms, seg_bpm))

    def measure_to_ms(m_pos: float) -> float:
        chosen = seg_starts_ms[0]
        for seg in seg_starts_ms:
            if m_pos >= seg[0] - 1e-9:
                chosen = seg
            else:
                break
        m0, ms0, sbpm = chosen
        return ms0 + (m_pos - m0) * (60000.0 / sbpm) * beats_per_measure

    for n in notes:
        m_start = float(n["measure"]) + float(n["pos"])
        dur = max(0.0, float(n.get("duration", 0.0)))
        n["time_ms"] = round(measure_to_ms(m_start), 3)
        n["end_time_ms"] = round(measure_to_ms(m_start + dur), 3) if dur > 0 else n["time_ms"]

    notes.sort(key=lambda x: (x["time_ms"], str(x.get("lane", ""))))
    for idx, n in enumerate(notes):
        n["id"] = idx
    return notes


_BPM_TMPL_CACHE: Dict[Tuple[int, int], List[Dict[str, np.ndarray]]] = {}


def _build_bpm_templates(h_ink: int, target_h: int = 24) -> List[Dict[str, np.ndarray]]:
    """Build scale-matched digit templates ('0'-'9', '.') from system sans-serif fonts."""
    key = (int(h_ink), int(target_h))
    if key in _BPM_TMPL_CACHE:
        return _BPM_TMPL_CACHE[key]

    candidate_fonts = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    all_sets: List[Dict[str, np.ndarray]] = []
    for fp in candidate_fonts:
        if not os.path.exists(fp):
            continue
        try:
            font = ImageFont.truetype(fp, 48)
        except Exception:
            continue
        raw: Dict[str, Tuple[np.ndarray, int, int, int, int]] = {}
        y_mins: List[int] = []
        y_maxs: List[int] = []
        for ch in "0123456789.":
            im = Image.new("L", (80, 80), 0)
            ImageDraw.Draw(im).text((10, 10), ch, fill=255, font=font)
            arr = np.array(im)
            ys, xs = np.where(arr > 20)
            if len(ys) == 0:
                continue
            raw[ch] = (arr, int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
            if ch != ".":
                y_mins.append(int(ys.min()))
                y_maxs.append(int(ys.max()))
        if not y_mins:
            continue
        gy0, gy1 = min(y_mins), max(y_maxs)
        gh = max(1, gy1 - gy0 + 1)
        tset: Dict[str, np.ndarray] = {}
        for ch, (arr, _y0, _y1, x0, x1) in raw.items():
            sub = arr[gy0 : gy1 + 1, x0 : x1 + 1]
            if h_ink < 14:
                nw_small = max(2, int(round(sub.shape[1] * h_ink / gh)))
                small = cv2.resize(sub, (nw_small, h_ink), interpolation=cv2.INTER_AREA)
                if small.max() > 0:
                    small = np.clip(small.astype(np.float32) * (255.0 / float(small.max())), 0.0, 255.0)
                nw = max(2, int(round(nw_small * target_h / max(1, h_ink))))
                res = cv2.resize(small, (nw, target_h), interpolation=cv2.INTER_CUBIC) / 255.0
            else:
                nw = max(2, int(round(sub.shape[1] * target_h / gh)))
                res = cv2.resize(sub, (nw, target_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            tset[ch] = np.clip(res, 0.0, 1.0)
        if len(tset) >= 10:
            all_sets.append(tset)

    _BPM_TMPL_CACHE[key] = all_sets
    return all_sets


def _ocr_green_bpm_strip(gi_strip: np.ndarray, scale: float) -> Optional[float]:
    """Decode a green BPM number (e.g. '146', '230', '142.5') via exact L2-gain 1D DP."""
    if gi_strip.size == 0:
        return None
    row_max = gi_strip.max(axis=1)
    ys = np.where(row_max > 30)[0]
    if len(ys) < 3:
        return None
    y0, y1 = int(ys[0]), int(ys[-1])
    h_ink = y1 - y0 + 1
    if h_ink < 4:
        return None

    sub = gi_strip[y0 : y1 + 1, :]
    col_max = sub.max(axis=0)
    xs = np.where(col_max > 30)[0]
    if len(xs) < 2:
        return None

    # Stop at any wide horizontal gap so adjacent columns cannot bleed in
    x0 = int(xs[0])
    x1 = x0
    max_gap = max(6, int(round(7.5 * scale)))
    for k in range(1, len(xs)):
        if int(xs[k]) - int(xs[k - 1]) > max_gap:
            break
        x1 = int(xs[k])

    crop = sub[:, x0 : x1 + 1].astype(np.float32)
    cmax = float(crop.max())
    if cmax <= 1e-3:
        return None
    crop = crop / cmax

    target_h = 24
    target_w = max(4, int(round(crop.shape[1] * target_h / max(1, crop.shape[0]))))
    norm = np.clip(cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    pad = 2
    img = np.pad(norm, ((0, 0), (pad, pad)), mode="constant")
    tw = img.shape[1]

    tsets = _build_bpm_templates(h_ink, target_h)
    if not tsets:
        return None

    best_score = -1e9
    best_str = ""
    for tset in tsets:
        dp = np.full(tw + 1, -1e9, dtype=np.float64)
        back: List[Optional[Tuple[int, str]]] = [None] * (tw + 1)
        dp[0] = 0.0
        for x in range(tw):
            if dp[x] < -1e8:
                continue
            if dp[x] > dp[x + 1]:
                dp[x + 1] = dp[x]
                back[x + 1] = (x, "")
            for ch, tmpl in tset.items():
                cw = tmpl.shape[1]
                if x + cw > tw:
                    continue
                patch = img[:, x : x + cw]
                if float(patch.max()) < 0.35:
                    continue
                if ch == "." and float(patch[: int(target_h * 0.65), :].max()) > 0.25:
                    continue
                gain = float(2.0 * np.sum(patch * tmpl) - np.sum(tmpl * tmpl))
                pen = 3.5 if ch != "." else 0.9
                cand = dp[x] + gain - pen
                if cand > dp[x + cw]:
                    dp[x + cw] = cand
                    back[x + cw] = (x, ch)

        chars: List[str] = []
        cur = tw
        while cur > 0 and back[cur] is not None:
            px, ch = back[cur]  # type: ignore[misc]
            if ch:
                chars.append(ch)
            cur = px
        s = "".join(reversed(chars))
        if dp[tw] > best_score:
            best_score = float(dp[tw])
            best_str = s

    if not best_str or best_str.count(".") > 1 or best_str.startswith(".") or best_str.endswith("."):
        return None
    try:
        val = float(best_str)
    except ValueError:
        return None
    if not (20.0 <= val <= 999.0):
        return None
    return round(val, 2)


def _extract_ez2pattern_green_bpms(
    img_bgr: np.ndarray,
    col_bar_maps: List[Dict[str, Any]],
    scale: float,
) -> Tuple[Optional[float], List[Dict[str, float]]]:
    """
    Detect EZ2PATTERN pure-green (#00FF00) BPM horizontal lines and decode the
    green BPM digits printed immediately to the right of each line.
    """
    if not col_bar_maps:
        return None, []

    h, w = img_bgr.shape[:2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    g_ch = img_bgr[:, :, 1].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    line_mask = ((g_ch > 160) & (g_ch - r_ch > 55) & (g_ch - b_ch > 65) & (r_ch < 165) & (b_ch < 120)).astype(np.uint8)
    if int(np.count_nonzero(line_mask)) < int(round(60 * scale)):
        return None, []

    n_lbl, _lbl, stats, _ = cv2.connectedComponentsWithStats(line_mask)
    min_lw = max(65, int(round(95 * scale)))
    max_lh = max(3, int(round(4 * scale)))
    green_lines: List[Tuple[int, int, int, int]] = []
    for i in range(1, n_lbl):
        lx, ly, lw, lh, _area = [int(v) for v in stats[i]]
        if lw >= min_lw and lh <= max_lh:
            green_lines.append((lx, ly, lw, lh))

    if not green_lines:
        return None, []

    events: List[Tuple[float, float]] = []
    for lx, ly, lw, lh in green_lines:
        l_mid_x = lx + 0.5 * lw
        # Match to owning column
        owner = None
        for cm in col_bar_maps:
            if (cm["x0"] - 22.0 * scale) <= l_mid_x <= (cm["x1"] + 22.0 * scale):
                if (cm["y_top"] - 10.0 * scale) <= ly <= (cm["y_bot"] + 10.0 * scale):
                    owner = cm
                    break
        if owner is None:
            continue

        # Map line y to exact measure unit using the column's bar table
        bars_chrono = owner["bars_chrono"]
        yv = float(ly)
        raw_m: Optional[float] = None
        for bar in bars_chrono:
            if bar["yt"] - 3.0 * scale <= yv <= bar["yb"] + 3.0 * scale:
                frac = max(0.0, min(1.0, (bar["yb"] - yv) / max(1.0, bar["bar_px"])))
                raw_m = bar["start_u"] + frac * bar["len_u"]
                break
        if raw_m is None:
            if yv < bars_chrono[-1]["yt"]:
                raw_m = bars_chrono[-1]["start_u"] + bars_chrono[-1]["len_u"]
            else:
                raw_m = bars_chrono[0]["start_u"]

        # Snap measure position cleanly to 1/64 or 1/48 if very close
        m_int = int(math.floor(raw_m + 1e-7))
        rem = max(0.0, raw_m - m_int)
        snapped_m = raw_m
        for d in (8, 16, 32, 64, 12, 24, 48):
            q = round(rem * d) / float(d)
            if abs(rem - q) <= 0.005:
                snapped_m = float(m_int) + q
                break
        snapped_m = round(max(0.0, snapped_m), 6)

        # Crop green digits immediately to the right of the green line
        tx1 = min(w, int(lx + lw))
        tx2 = min(w, int(lx + lw + round(65 * scale)))
        ty1 = max(0, int(ly - round(13 * scale)))
        ty2 = min(h, int(ly + round(2 * scale)))
        if tx2 <= tx1 + 2 or ty2 <= ty1 + 2:
            continue
        crop = img_bgr[ty1:ty2, tx1:tx2]
        gi = np.clip(
            crop[:, :, 1].astype(np.int16) - np.maximum(crop[:, :, 0], crop[:, :, 2]).astype(np.int16),
            0,
            255,
        ).astype(np.uint8)
        bpm_val = _ocr_green_bpm_strip(gi, scale)
        if bpm_val is not None:
            events.append((snapped_m, bpm_val))

    if not events:
        return None, []

    events.sort(key=lambda t: t[0])
    detected_base: Optional[float] = None
    changes: List[Dict[str, float]] = []
    last_bpm: Optional[float] = None
    for m_pos, bval in events:
        if m_pos <= 0.02 and detected_base is None:
            detected_base = bval
            last_bpm = bval
            continue
        if last_bpm is None or abs(bval - last_bpm) > 1e-3:
            if changes and abs(changes[-1]["measure"] - m_pos) <= 0.01:
                changes[-1]["bpm"] = bval
            else:
                changes.append({"measure": m_pos, "bpm": bval})
            last_bpm = bval

    return detected_base, changes


def _try_parse_ez2pattern_output(
    img_bgr: np.ndarray,
    mode: str,
    base_bpm: float,
    offset_ms: float,
    bpm_changes: Optional[List[Dict[str, float]]],
    max_subdivision: int,
) -> Optional[Dict[str, Any]]:
    """
    High-precision fast-path CV parser specifically calibrated for real EZ2PATTERN `.output` PNGs
    (from Chrome/Edge `Capture node screenshot` on `.output` or `Win+Shift+S` crops of ez2pattern.kr).

    Identifies EZ2PATTERN tracks via:
      - Pure-black track interiors (~120px wide columns at 100% browser zoom)
      - Left-gutter 25px horizontal measure-boundary ticks (gives 0px measure error even on 2/4 bars)
      - Exact disjoint RGB color masks for Gold main notes, Sky-Blue main notes, Red 8B Triggers, and Teal Sides
    """
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 100:
        return None

    b_ch = img_bgr[:, :, 0].astype(np.int16)
    g_ch = img_bgr[:, :, 1].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Disjoint RGB masks for EZ2PATTERN note palette (wide enough for dimmed LN bodies & lossy JPEG!)
    mask_gold = (r_ch > 120) & (g_ch > 95) & (r_ch > b_ch * 1.55) & (g_ch > b_ch * 1.30)
    mask_blue = (b_ch > 110) & (g_ch > 78) & (b_ch > r_ch * 1.50) & (b_ch - r_ch > 38) & (g_ch < b_ch * 0.87)
    mask_red = (r_ch > 130) & (r_ch > g_ch * 1.65) & (r_ch > b_ch * 1.65)
    mask_teal = (b_ch > 95) & (g_ch > 95) & (r_ch < 115) & (g_ch > b_ch * 0.86) & (b_ch > r_ch * 1.45)
    mask_main = mask_gold | mask_blue
    mask_any_note = mask_main | mask_red | mask_teal

    # Pure-black track interior pixels (EZ2PATTERN track cells are RGB(0,0,0), surrounded by dark-gray 1/16 lines ~30..50)
    is_black_track = (r_ch <= 6) & (g_ch <= 6) & (b_ch <= 6)
    # Scale-adaptive sliding vertical window so both 100% DPI (1021px tall) and HiDPI/200%+ (2280px+ tall) work!
    approx_scale = max(0.75, min(3.5, float(h) / 1021.0))
    win_h = min(h, max(120, int(round(180 * approx_scale))))
    track_px = (is_black_track | mask_any_note).astype(np.float32)
    stride_y = max(30, win_h // 3)
    win_scores = [np.mean(track_px[ys:ys + win_h, :], axis=0) for ys in range(0, max(1, h - win_h + 1), stride_y)]
    if h > win_h:
        win_scores.append(np.mean(track_px[h - win_h:h, :], axis=0))
    col_prof = np.max(np.vstack(win_scores), axis=0)

    # Track columns have sustained >=0.50 black+note density across ~120*scale px width;
    # in the first ~1920*scale px, a dark BGA wallpaper in the gutter can merge adjacent columns.
    # Detect clean isolated columns first, recover exact (col_w, stride, phase), and reconstruct across [0..w)!
    min_run_w = max(55, int(round(70 * approx_scale)))
    max_col_w = int(round(175 * max(approx_scale, 1.0) * 1.45))
    min_col_w = max(65, int(round(80 * min(approx_scale, 1.2))))
    raw_runs = _find_1d_runs(col_prof > 0.50, min_len=min_run_w, merge_gap=max(3, int(round(3 * approx_scale))))
    if not raw_runs:
        return None
    clean_cols = [(s, e) for s, e in raw_runs if min_col_w <= (e - s) <= max_col_w]
    if not clean_cols:
        return None

    med_w = float(np.median([e - s for s, e in clean_cols]))
    scale = med_w / 120.5  # Exact empirical DPI/zoom scale (1.0 at 100%, ~1.25 at 125%, ~2.0 at 200%, etc.)
    cols_x = [(s, e) for s, e in clean_cols if 0.82 * med_w <= (e - s) <= 1.18 * med_w]
    if not cols_x:
        return None

    # Recover exact column stride S (~196*scale px) from consecutive clean columns
    if len(cols_x) >= 2:
        diffs = [cols_x[i + 1][0] - cols_x[i][0] for i in range(len(cols_x) - 1)]
        valid_strides = [d for d in diffs if 1.25 * med_w <= d <= 2.45 * med_w]
        if valid_strides:
            stride_x = float(np.median(valid_strides))
            ref_x0 = float(cols_x[len(cols_x) // 2][0])
            k_min = int(math.floor(-ref_x0 / stride_x))
            k_max = int(math.ceil((w - ref_x0) / stride_x))
            reconstructed: List[Tuple[int, int]] = []
            iw_int = int(round(med_w))
            min_left_margin = max(10, int(round(12 * scale)))
            for k in range(k_min, k_max + 1):
                px0 = int(round(ref_x0 + k * stride_x))
                px1 = px0 + iw_int
                if px0 >= min_left_margin and px1 <= w:
                    reconstructed.append((px0, px1))
            if len(reconstructed) >= len(cols_x):
                cols_x = reconstructed

    # Verify EZ2PATTERN signature: left-gutter horizontal measure ticks exist just to the left of columns!
    tick_hits_total = 0
    col_records: List[Dict[str, Any]] = []
    gut_far = max(16, int(round(20 * scale)))
    gut_near = max(3, int(round(3 * scale)))
    max_tick_thick = max(4, int(round(4 * scale)))
    min_tick_dist = max(20.0, 22.0 * scale)

    for cx0, cx1 in cols_x:
        # Determine THIS column's actual black-track vertical span [col_tr_top, col_tr_bot]
        # so any fixed navbar edge above a shorter column (e.g. y=112px) is NEVER mistaken for a measure line!
        col_fill = np.mean(track_px[:, cx0:cx1], axis=1)
        tr_runs = _find_1d_runs(col_fill > 0.42, min_len=max(20, int(round(22 * scale))), merge_gap=max(6, int(round(8 * scale))))
        if not tr_runs:
            continue
        # Bottom-most sustained dark track block in this column
        col_tr_top, col_tr_bot = tr_runs[-1]
        pad_tr = max(6, int(round(8 * scale)))

        gx0 = max(0, cx0 - gut_far)
        gx1 = max(gx0 + 4, cx0 - gut_near)
        if gx1 - gx0 < 4:
            continue
        gutter = gray[:, gx0:gx1]
        step_r = max(1, int(round(scale)))
        above = np.vstack([gutter[:step_r, :], gutter[:-step_r, :]])
        below = np.vstack([gutter[step_r:, :], gutter[-step_r:, :]])
        ridge = np.maximum(0.0, gutter - 0.5 * (above + below))
        tick_sig = np.percentile(ridge, 35, axis=1)
        tick_thr = max(12.0, float(np.percentile(tick_sig, 96)) * 0.40)
        tick_runs = _find_1d_runs(tick_sig > tick_thr, min_len=1, merge_gap=max(1, int(round(scale))))
        m_lines: List[float] = []
        for ts, te in tick_runs:
            if (te - ts) <= max_tick_thick:
                pk = ts + int(np.argmax(tick_sig[ts:te]))
                if (col_tr_top - pad_tr) <= pk <= (col_tr_bot + pad_tr):
                    if not m_lines or (pk - m_lines[-1]) >= min_tick_dist:
                        m_lines.append(float(pk))
        if len(m_lines) >= 2:
            tick_hits_total += len(m_lines)
            col_records.append({"x0": cx0, "x1": cx1, "m_lines": m_lines})

    if not col_records or tick_hits_total < len(col_records) * 2:
        return None

    # Estimate standard 4/4 measure pixel height (median of all measure intervals across columns; 240.0px at 100% zoom)
    all_intervals_pre = [
        rec["m_lines"][i + 1] - rec["m_lines"][i]
        for rec in col_records
        for i in range(len(rec["m_lines"]) - 1)
    ]
    pre_unit_px = float(np.median(all_intervals_pre)) if all_intervals_pre else 240.0

    # All EZ2PATTERN `.output` columns sit flush on one exact horizontal bottom baseline;
    # snap ONLY genuinely clipped/noisy bottom ticks whose last interval disagrees with `pre_unit_px`
    # (never alter a clean exact-height bar, e.g. 2px flexbox offset on 5-measure HiDPI columns!).
    if len(col_records) >= 3:
        global_bot_y = float(np.median([rec["m_lines"][-1] for rec in col_records]))
        snap_bot_tol = max(12.0, 12.0 * scale)
        for rec in col_records:
            last_iv = rec["m_lines"][-1] - rec["m_lines"][-2]
            if abs(last_iv - pre_unit_px) <= max(1.5, 1.0 * scale):
                continue
            if abs(rec["m_lines"][-1] - global_bot_y) <= snap_bot_tol:
                rec["m_lines"][-1] = global_bot_y

    all_intervals = [
        rec["m_lines"][i + 1] - rec["m_lines"][i]
        for rec in col_records
        for i in range(len(rec["m_lines"]) - 1)
    ]
    unit_measure_px = float(np.median(all_intervals)) if all_intervals else 240.0
    if unit_measure_px < 60.0:
        return None

    mode = mode.upper()
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}.get(mode, 4)
    allowed_divs = [d for d in [4, 8, 12, 16, 24, 32, 48, 64] if d <= max_subdivision]
    for td in (12, 24, 48):
        if td <= max_subdivision and td not in allowed_divs:
            allowed_divs.append(td)

    parsed_notes: List[Dict[str, Any]] = []
    column_overlays: List[Dict[str, Any]] = []
    col_bar_maps: List[Dict[str, Any]] = []
    active_ln_carry: Dict[str, int] = {}  # lane -> index in parsed_notes if LN reaches top of previous column
    cum_measure_units = 0.0

    for c_idx, rec in enumerate(col_records):
        x0, x1 = rec["x0"], rec["x1"]
        m_lines = rec["m_lines"]  # sorted top-to-bottom pixel Y
        y_col_top = int(round(m_lines[0]))
        y_col_bot = int(round(m_lines[-1]))
        cw = float(x1 - x0)
        lane_w = cw / float(main_count)
        lane_bounds = [x0 + i * lane_w for i in range(main_count + 1)]

        # Precompute bar intervals in chronological order (bottom-to-top!)
        n_bars = len(m_lines) - 1
        bars_chrono = []
        col_start_m = cum_measure_units
        for k in range(n_bars - 1, -1, -1):
            yt, yb = m_lines[k], m_lines[k + 1]
            bar_px = yb - yt
            bar_units = bar_px / unit_measure_px
            # Snap clean bar lengths (supports 1/8=0.125, 1/4=0.25, 3/8, 1/2, 3/4, 1.0, etc.!)
            bar_units_q = round(bar_units * 8.0) / 8.0
            if abs(bar_units - bar_units_q) < 0.04 and bar_units_q >= 0.125:
                bar_units = bar_units_q
            bars_chrono.append({
                "yt": yt, "yb": yb, "bar_px": bar_px,
                "start_u": cum_measure_units, "len_u": bar_units,
            })
            cum_measure_units += bar_units

        def y_to_abs_measure(yv: float) -> float:
            for bar in bars_chrono:
                if bar["yt"] - 3.0 <= yv <= bar["yb"] + 3.0:
                    frac = max(0.0, min(1.0, (bar["yb"] - yv) / max(1.0, bar["bar_px"])))
                    return bar["start_u"] + frac * bar["len_u"]
            # Clamp to column ends
            if yv < bars_chrono[-1]["yt"]:
                return bars_chrono[-1]["start_u"] + bars_chrono[-1]["len_u"]
            return bars_chrono[0]["start_u"]

        next_carry: Dict[str, int] = {}

        def _snap_ez2_pos(raw_p: float) -> Tuple[int, float, int]:
            px_val = raw_p * unit_measure_px
            tol_edge = 1.05 * scale
            tol_grid = 0.62 * scale
            tol_micro = 0.65 * scale
            if px_val <= tol_edge:
                return 0, 0.0, 4
            if abs(unit_measure_px - px_val) <= tol_edge:
                return 1, 0.0, 4
            for d in allowed_divs:
                k = int(round(raw_p * d))
                q = float(k) / float(d)
                if abs(raw_p - q) * unit_measure_px <= tol_grid:
                    g = math.gcd(abs(k), d)
                    rd = d // g if g > 0 else d
                    disp_d = 4 if rd in (1, 2) else (12 if rd in (3, 6) else rd)
                    if q >= 1.0 - 1e-7:
                        return 1, 0.0, disp_d
                    return 0, round(max(0.0, q), 6), disp_d
            for micro_d in (96, 192):
                k = int(round(raw_p * micro_d))
                q = float(k) / float(micro_d)
                if abs(raw_p - q) * unit_measure_px <= tol_micro:
                    if q >= 1.0 - 1e-7:
                        return 1, 0.0, 4
                    return 0, round(max(0.0, q), 6), 192
            if raw_p >= 1.0 - 1e-7:
                return 1, 0.0, 4
            return 0, round(max(0.0, raw_p), 6), 192

        ln_min_px = max(7.5, 8.0 * scale)
        carry_tol = max(2.5, 2.5 * scale)
        min_blob_px = max(2, int(round(2 * scale)))

        def _extract_runs_for_lane(active_1d: np.ndarray, lane_name: str, role: str, ix_center: float, iw: float):
            runs = _find_1d_runs(active_1d, min_len=min_blob_px, merge_gap=0)
            runs.sort(key=lambda r: -r[1])
            for rs, re in runs:
                y_top = float(y_col_top + rs)
                y_bot = float(y_col_top + re - 1.0)
                bh = float(re - rs)
                is_long = bh >= ln_min_px

                if y_bot >= (y_col_bot - carry_tol) and lane_name in active_ln_carry:
                    prev_idx = active_ln_carry[lane_name]
                    end_u = y_to_abs_measure(y_top)
                    prev_n = parsed_notes[prev_idx]
                    prev_start_u = float(prev_n["measure"]) + float(prev_n["pos"])
                    prev_n["kind"] = "long"
                    prev_n["duration"] = round(max(prev_n["duration"], end_u - prev_start_u), 6)
                    if y_top <= (y_col_top + carry_tol):
                        next_carry[lane_name] = prev_idx
                    continue

                start_u = y_to_abs_measure(y_bot)
                m_idx = int(math.floor(start_u + 1e-7))
                raw_p = max(0.0, start_u - m_idx)
                carry, q_pos, subdiv = _snap_ez2_pos(raw_p)
                m_idx = max(0, m_idx + carry)

                dur_u = 0.0
                if is_long:
                    end_u = y_to_abs_measure(y_top)
                    em = int(math.floor(end_u + 1e-7))
                    ep_c, eq_p, _ = _snap_ez2_pos(max(0.0, end_u - em))
                    end_u_q = (em + ep_c) + eq_p
                    dur_u = round(max(1.0 / 64.0, end_u_q - (m_idx + q_pos)), 6)

                n_idx = len(parsed_notes)
                parsed_notes.append({
                    "id": n_idx,
                    "measure": int(m_idx),
                    "pos": float(q_pos),
                    "raw_pos": round(float(raw_p), 5),
                    "subdivision": int(subdiv),
                    "lane": lane_name,
                    "role": role,
                    "kind": "long" if is_long else "tap",
                    "duration": float(dur_u),
                    "time_ms": 0.0,
                    "end_time_ms": 0.0,
                    "img_x": round(ix_center, 1),
                    "img_y": round(y_bot - 2.0 * scale, 1),
                    "img_w": round(iw, 1),
                    "img_h": round(bh, 1),
                })
                if is_long and y_top <= (y_col_top + carry_tol):
                    next_carry[lane_name] = n_idx

        # 1. Extract main button lanes (Gold & Blue notes — completely disjoint from Red Trigger & Teal Side!)
        for li in range(main_count):
            lx0 = int(round(lane_bounds[li])) + 2
            lx1 = max(lx0 + 1, int(round(lane_bounds[li + 1])) - 2)
            lane_mask = mask_main[y_col_top:y_col_bot, lx0:lx1]
            active_1d = np.mean(lane_mask, axis=1) > 0.55
            _extract_runs_for_lane(active_1d, str(li + 1), "main", 0.5 * (lx0 + lx1), float(lx1 - lx0))

        # 2. Extract Side Tracks (Teal) on Left Half (SL) & Right Half (SR)
        mid_x = int(round(x0 + cw * 0.5))
        for side_lane, sx0, sx1 in [("SL", x0 + 2, mid_x - 2), ("SR", mid_x + 2, x1 - 2)]:
            if sx1 <= sx0:
                continue
            s_mask = mask_teal[y_col_top:y_col_bot, sx0:sx1]
            # Even if main notes sit on top of a side LN, >= 22% of the half-width remains teal!
            active_s = np.mean(s_mask, axis=1) > 0.22
            _extract_runs_for_lane(active_s, side_lane, "side", 0.5 * (sx0 + sx1), float(sx1 - sx0))

        # 3. Extract 8B Red Triggers (TL / TR) on Left Half & Right Half
        if mode == "8B":
            occ_r = max(5, int(round(5 * scale)))
            for trig_lane, tx0, tx1 in [("TL", x0 + 2, mid_x - 2), ("TR", mid_x + 2, x1 - 2)]:
                if tx1 <= tx0:
                    continue
                t_mask = mask_red[y_col_top:y_col_bot, tx0:tx1]
                m_cov = np.mean(mask_main[y_col_top:y_col_bot, tx0:tx1], axis=1) > 0.72
                active_t = np.mean(t_mask, axis=1) > 0.20
                n_rows = len(active_t)
                for r_i in range(n_rows):
                    if not active_t[r_i] and m_cov[r_i]:
                        if np.any(active_t[max(0, r_i - occ_r):r_i]) and np.any(active_t[r_i + 1:min(n_rows, r_i + occ_r + 1)]):
                            active_t[r_i] = True
                _extract_runs_for_lane(active_t, trig_lane, "trigger", 0.5 * (tx0 + tx1), float(tx1 - tx0))

        active_ln_carry = next_carry

        col_bar_maps.append({
            "x0": float(x0),
            "x1": float(x1),
            "y_top": float(y_col_top),
            "y_bot": float(y_col_bot),
            "bars_chrono": bars_chrono,
        })

        column_overlays.append({
            "col_index": c_idx,
            "box": [int(x0), int(y_col_top), int(x1), int(y_col_bot)],
            "lane_bounds": [round(b, 2) for b in lane_bounds],
            "lanes": [{"name": str(i + 1), "role": "main"} for i in range(main_count)],
            "measure_lines": [round(ml, 2) for ml in m_lines],
            "bars": [
                {
                    "yt": round(b["yt"], 1),
                    "yb": round(b["yb"], 1),
                    "start_u": round(b["start_u"], 5),
                    "len_u": round(b["len_u"], 5),
                }
                for b in bars_chrono
            ],
            "start_measure": int(round(col_start_m)),
            "measure_count": n_bars,
        })

    if not parsed_notes:
        return None

    # Automatically recognize green BPM / SOFLAN markers from EZ2PATTERN `.output` PNG
    det_base_bpm, det_bpm_changes = _extract_ez2pattern_green_bpms(img_bgr, col_bar_maps, scale)
    eff_base_bpm = float(det_base_bpm) if det_base_bpm is not None else float(base_bpm)
    eff_bpm_changes = det_bpm_changes if det_bpm_changes else (bpm_changes or [])

    compute_timing_map(parsed_notes, base_bpm=eff_base_bpm, offset_ms=offset_ms, bpm_changes=eff_bpm_changes)
    total_measures = max(int(math.ceil(cum_measure_units)), max((n["measure"] + 1 for n in parsed_notes), default=1))

    subdiv_counts: Dict[str, int] = {}
    role_counts = {"main": 0, "side": 0, "trigger": 0, "long": 0}
    other_192_cnt = 0
    for n in parsed_notes:
        sk = str(n["subdivision"])
        subdiv_counts[sk] = subdiv_counts.get(sk, 0) + 1
        role_counts[n["role"]] = role_counts.get(n["role"], 0) + 1
        if n["kind"] == "long":
            role_counts["long"] += 1
        if int(n["subdivision"]) == 192:
            n["other_reason"] = "real"
            n["other_detail"] = "평면 채보 1/64 외 비정박 (96/192틱)"
            other_192_cnt += 1

    return {
        "mode": mode,
        "base_bpm": float(eff_base_bpm),
        "offset_ms": float(offset_ms),
        "bpm_changes": eff_bpm_changes,
        "direction": "bottom_to_top",
        "layout_style": "ez2pattern_png",
        "total_measures": int(total_measures),
        "measure_height_px": round(unit_measure_px, 2),
        "columns": column_overlays,
        "notes": parsed_notes,
        "stats": {
            "total_notes": len(parsed_notes),
            "subdivisions": subdiv_counts,
            "roles": role_counts,
        },
        "meta": {
            "image_width": w,
            "image_height": h,
            "column_count": len(column_overlays),
            "source": "ez2pattern_png_cv",
            "auto_bpm_detected": det_base_bpm is not None,
            "auto_bpm_changes_count": len(det_bpm_changes),
            "other_diagnostics": {
                "total": other_192_cnt,
                "real": other_192_cnt,
                "physics": 0,
                "uncertain": 0,
                "audio_checked": False,
            },
        },
    }


def parse_plane_chart_image(
    img_bgr: np.ndarray,
    mode: str = "4B",
    base_bpm: float = 160.0,
    offset_ms: float = 0.0,
    bpm_changes: Optional[List[Dict[str, float]]] = None,
    layout_style: str = "auto",
    direction: str = "bottom_to_top",
    forced_col_count: Optional[int] = None,
    measures_per_column: Optional[int] = None,
    max_subdivision: int = 64,
    sensitivity: float = 1.0,
) -> Dict[str, Any]:
    """
    Full CV pipeline: Plane Chart Image (BGR) -> Structured DJMAX Chart JSON + Overlay Geometry.
    """
    mode = mode.upper()
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim < 2 or img_bgr.shape[0] < 16 or img_bgr.shape[1] < 16:
        h_s = int(img_bgr.shape[0]) if (img_bgr is not None and img_bgr.ndim >= 2) else 0
        w_s = int(img_bgr.shape[1]) if (img_bgr is not None and img_bgr.ndim >= 2) else 0
        return {
            "mode": mode,
            "base_bpm": float(base_bpm),
            "offset_ms": float(offset_ms),
            "bpm_changes": bpm_changes or [],
            "direction": direction,
            "layout_style": layout_style,
            "total_measures": 1,
            "measure_height_px": 100.0,
            "columns": [],
            "notes": [],
            "stats": {"total_notes": 0, "subdivisions": {}, "roles": {"main": 0, "side": 0, "trigger": 0, "long": 0}},
            "meta": {"image_width": w_s, "image_height": h_s, "column_count": 0},
        }
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    elif img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        return {
            "mode": mode,
            "base_bpm": float(base_bpm),
            "offset_ms": float(offset_ms),
            "bpm_changes": bpm_changes or [],
            "direction": direction,
            "layout_style": layout_style,
            "total_measures": 1,
            "measure_height_px": 100.0,
            "columns": [],
            "notes": [],
            "stats": {"total_notes": 0, "subdivisions": {}, "roles": {"main": 0, "side": 0, "trigger": 0, "long": 0}},
            "meta": {"image_width": int(img_bgr.shape[1]), "image_height": int(img_bgr.shape[0]), "column_count": 0},
        }
    if layout_style == "auto" and direction == "bottom_to_top" and forced_col_count is None and measures_per_column is None:
        ez_fast = _try_parse_ez2pattern_output(
            img_bgr=img_bgr,
            mode=mode,
            base_bpm=base_bpm,
            offset_ms=offset_ms,
            bpm_changes=bpm_changes,
            max_subdivision=max_subdivision,
        )
        if ez_fast is not None:
            return ez_fast
    columns, col_meta = detect_chart_columns(img_bgr, forced_col_count=forced_col_count)
    col_measures, est_measure_h = detect_column_measures(
        img_bgr, columns, measures_per_column=measures_per_column
    )

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    allowed_divs = [d for d in [4, 8, 12, 16, 24, 32, 48, 64] if d <= max_subdivision]
    for td in (12, 24):
        if td <= max_subdivision and td not in allowed_divs:
            allowed_divs.append(td)

    raw_blobs: List[Dict[str, Any]] = []
    column_overlays: List[Dict[str, Any]] = []
    global_measure_offset = 0
    min_note_px = 3 if est_measure_h >= 75 else 2

    for c_idx, col_box in enumerate(columns):
        m_lines = col_measures[c_idx]
        if len(m_lines) < 2:
            continue
        x0, x1, y0, y1 = col_box
        lane_bounds, lanes_meta = detect_column_lanes(
            img_bgr, col_box, mode=mode, layout_style=layout_style
        )
        n_lanes = len(lanes_meta)

        col_top_m = int(max(0, math.floor(min(m_lines))))
        col_bot_m = int(min(img_bgr.shape[0], math.ceil(max(m_lines)) + 1))
        if col_bot_m - col_top_m < 12:
            continue

        col_gray = gray[col_top_m:col_bot_m, x0:x1]
        bg_med = float(np.median(col_gray))
        row_p25 = np.percentile(col_gray, 25, axis=1)
        thin_grid_only = row_p25 - cv2.morphologyEx(
            row_p25.reshape(-1, 1).astype(np.float32),
            cv2.MORPH_OPEN,
            np.ones((3, 1), np.uint8),
        ).ravel()
        row_baseline = bg_med + np.clip(thin_grid_only, 0.0, 185.0)

        # Track per-lane pixel rows covered by overlaid wide Side / 8B Trigger bars,
        # storing the overlaid bar's BGR per row so main notes sitting ON TOP of a Side/Trigger LN
        # are still detected cleanly via color difference!
        overlay_ref_bgr: List[Optional[np.ndarray]] = [None for _ in range(n_lanes)]

        if all(role == "main" for _, role in lanes_meta) and n_lanes >= 4:
            half = n_lanes // 2
            side_spans = [("L", 0, half), ("R", n_lanes - half, n_lanes)]
            for side_tag, l_start, l_end in side_spans:
                sx0 = int(round(lane_bounds[l_start])) + 2
                sx1 = int(round(lane_bounds[l_end])) - 2
                if sx1 - sx0 < 8:
                    continue
                strip_bgr = img_bgr[col_top_m:col_bot_m, sx0:sx1].astype(np.float32)
                strip_hsv = hsv[col_top_m:col_bot_m, sx0:sx1]

                # Divider X positions inside this half-gear span: ONLY wide overlaid Side/Trigger bars
                # paint saturated color directly across internal lane dividers!
                divider_xs = [
                    int(round(lane_bounds[k])) - sx0
                    for k in range(l_start + 1, l_end)
                    if 1 <= int(round(lane_bounds[k])) - sx0 < (sx1 - sx0 - 1)
                ]
                if divider_xs:
                    div_sat = np.max(strip_hsv[:, divider_xs, 1], axis=1)
                    div_val = np.max(strip_hsv[:, divider_xs, 2], axis=1)
                    best_div_idx = int(np.argmax(np.mean(strip_hsv[:, divider_xs, 1], axis=0)))
                    div_bgr = strip_bgr[:, divider_xs[best_div_idx], :]
                    wide_active = (div_sat > 75.0) & (div_val > 70.0)
                    wide_runs_raw = _find_1d_runs(wide_active, min_len=min_note_px, merge_gap=0)
                    # Split any wide run where hue switches mid-run (e.g. Cyan Side LN immediately into Red 8B Trigger LN!)
                    wide_runs: List[Tuple[int, int]] = []
                    for wrs, wre in wide_runs_raw:
                        cur_s = wrs
                        prev_role = _classify_bgr_pixel_or_mean(div_bgr[wrs], mode=mode, default_role="main")
                        for r_i in range(wrs + 1, wre):
                            r_role = _classify_bgr_pixel_or_mean(div_bgr[r_i], mode=mode, default_role="main")
                            if r_role in ("side", "trigger") and prev_role in ("side", "trigger") and r_role != prev_role:
                                if r_i - cur_s >= min_note_px:
                                    wide_runs.append((cur_s, r_i))
                                cur_s = r_i
                                prev_role = r_role
                            elif r_role in ("side", "trigger"):
                                prev_role = r_role
                        if wre - cur_s >= min_note_px:
                            wide_runs.append((cur_s, wre))

                    for rs, re in wide_runs:
                        # Classify using the divider pixels themselves (uncontaminated by main notes!)
                        med_div_bgr = np.median(div_bgr[rs:re], axis=0)
                        c_role = _classify_bgr_pixel_or_mean(med_div_bgr, mode=mode, default_role="main")
                        if c_role in ("trigger", "side"):
                            lane_code = ("TL" if side_tag == "L" else "TR") if c_role == "trigger" else (
                                "SL" if side_tag == "L" else "SR"
                            )
                            raw_blobs.append({
                                "col_idx": c_idx,
                                "measure_lines": m_lines,
                                "global_m_offset": global_measure_offset,
                                "y_top": float(col_top_m + rs),
                                "y_bot": float(col_top_m + re),
                                "x_left": float(sx0),
                                "x_right": float(sx1),
                                "lane": lane_code,
                                "role": c_role,
                                "peak_prom": 160.0,
                            })
                            for lk in range(l_start, l_end):
                                if overlay_ref_bgr[lk] is None:
                                    overlay_ref_bgr[lk] = np.full((col_bot_m - col_top_m, 3), np.nan, dtype=np.float32)
                                overlay_ref_bgr[lk][rs:re, :] = div_bgr[rs:re, :]

        # Scan individual lanes
        base_thr = 26.0 / max(0.4, float(sensitivity))
        for l_idx in range(n_lanes):
            lane_name, default_role = lanes_meta[l_idx]
            lx0 = int(round(lane_bounds[l_idx]))
            lx1 = int(round(lane_bounds[l_idx + 1]))
            lw = lx1 - lx0
            pad_x = 2 if lw >= 10 else (1 if lw >= 5 else 0)
            ix0 = lx0 + pad_x
            ix1 = max(ix0 + 1, lx1 - pad_x)

            l_gray = gray[col_top_m:col_bot_m, ix0:ix1]
            l_hsv = hsv[col_top_m:col_bot_m, ix0:ix1]
            l_bgr = img_bgr[col_top_m:col_bot_m, ix0:ix1].astype(np.float32)

            lum_diff = np.mean(np.abs(l_gray - row_baseline[:, None]), axis=1)
            bright_excess = np.mean(np.maximum(0.0, l_gray - row_baseline[:, None]), axis=1)
            sat_energy = np.mean(np.where(l_hsv[:, :, 2] > 70.0, l_hsv[:, :, 1] * 0.72, 0.0), axis=1)
            fill_frac = np.mean(
                (np.abs(l_gray - bg_med) > base_thr * 0.85) | ((l_hsv[:, :, 1] > 60) & (l_hsv[:, :, 2] > 70)),
                axis=1,
            )
            note_score = np.maximum(bright_excess, lum_diff * 0.75) + sat_energy * 0.55
            active = (note_score > base_thr) & (fill_frac > 0.52)

            # On rows covered by a wide overlaid Side/Trigger bar, only fire if this lane has a main note
            # whose BGR color diverges distinctly from the overlaid bar's divider BGR!
            ref_ov = overlay_ref_bgr[l_idx]
            if ref_ov is not None:
                has_ov = ~np.isnan(ref_ov[:, 0])
                if np.any(has_ov):
                    lane_mean_bgr = np.mean(l_bgr, axis=1)
                    color_dist = np.linalg.norm(
                        np.where(has_ov[:, None], lane_mean_bgr - np.nan_to_num(ref_ov), 0.0),
                        axis=1,
                    )
                    active = np.where(has_ov, color_dist > 55.0, active)

            runs = _find_1d_runs(active, min_len=min_note_px, merge_gap=0)
            for rs, re in runs:
                seg_bgr = l_bgr[rs:re, :]
                # Sample brightest cap rows for color classification so dimmed LN bodies don't dilute hue
                row_v = np.mean(seg_bgr, axis=(1, 2))
                top_mask = row_v >= float(np.percentile(row_v, 70))
                cap_bgr = np.mean(seg_bgr[top_mask], axis=(0, 1)) if np.any(top_mask) else np.mean(seg_bgr, axis=(0, 1))

                role = _classify_bgr_pixel_or_mean(cap_bgr, mode=mode, default_role=default_role)
                assigned_lane = lane_name
                if default_role == "main" and role != "main":
                    is_left = l_idx < (n_lanes / 2.0)
                    assigned_lane = ("TL" if is_left else "TR") if role == "trigger" else ("SL" if is_left else "SR")

                # Split touching fast vertical jacks if sharp dark notches exist inside [rs, re]
                sub_heads = [(rs, re)]
                if (re - rs) >= min_note_px * 2 + 2:
                    row_lum = np.mean(l_gray[rs:re, :], axis=1)
                    pmax = float(np.max(row_lum))
                    dip_mask = row_lum < (bg_med + (pmax - bg_med) * 0.36)
                    if np.any(dip_mask):
                        sub_runs = _find_1d_runs(~dip_mask, min_len=min_note_px, merge_gap=0)
                        if len(sub_runs) >= 2:
                            sub_heads = [(rs + s0, rs + s1) for s0, s1 in sub_runs]

                for hs, he in sub_heads:
                    raw_blobs.append({
                        "col_idx": c_idx,
                        "measure_lines": m_lines,
                        "global_m_offset": global_measure_offset,
                        "y_top": float(col_top_m + hs),
                        "y_bot": float(col_top_m + he),
                        "x_left": float(lx0),
                        "x_right": float(lx1),
                        "lane": assigned_lane,
                        "role": role,
                        "peak_prom": float(np.max(note_score[hs:he])),
                    })

        n_col_measures = len(m_lines) - 1
        column_overlays.append({
            "col_index": c_idx,
            "box": [int(x0), int(y0), int(x1), int(y1)],
            "lane_bounds": [round(b, 2) for b in lane_bounds],
            "lanes": [{"name": nm, "role": rl} for nm, rl in lanes_meta],
            "measure_lines": [round(ml, 2) for ml in m_lines],
            "start_measure": global_measure_offset,
            "measure_count": n_col_measures,
        })
        global_measure_offset += n_col_measures

    if not raw_blobs:
        return {
            "mode": mode,
            "base_bpm": float(base_bpm),
            "offset_ms": float(offset_ms),
            "bpm_changes": bpm_changes or [],
            "direction": direction,
            "layout_style": layout_style,
            "total_measures": max(1, int(global_measure_offset)),
            "measure_height_px": round(est_measure_h, 2),
            "columns": column_overlays,
            "notes": [],
            "stats": {"total_notes": 0, "subdivisions": {}, "roles": {"main": 0, "side": 0, "trigger": 0, "long": 0}},
            "meta": col_meta,
        }

    heights = np.array([b["y_bot"] - b["y_top"] for b in raw_blobs], dtype=np.float64)
    p70 = float(np.percentile(heights, 70))
    tap_heights = heights[heights <= max(p70, np.min(heights) + 2.0)]
    med_tap_h = float(np.median(tap_heights)) if len(tap_heights) > 0 else 5.0
    ln_height_thresh = max(med_tap_h * 1.95, med_tap_h + 4.5)

    # Calibrate beat anchor (bottom edge alpha=1.0 vs center alpha=0.5 vs top edge alpha=0.0)
    # using ONLY tap notes touching measure lines (pos ~= 0.0), so dense 16th/24th/32nd mid-measure
    # streams never bias the calibration!
    def _anchor_grid_error(alpha: float) -> float:
        errs = []
        near_tol = med_tap_h + 2.5
        for b in raw_blobs:
            bh = b["y_bot"] - b["y_top"]
            if bh > ln_height_thresh:
                continue
            ya = b["y_top"] + alpha * bh
            for ml in b["measure_lines"]:
                if (b["y_top"] - 2.0) <= ml <= (b["y_bot"] + 2.0) or abs(ya - ml) <= near_tol:
                    errs.append(abs(ya - ml))
                    break
        return float(np.median(errs)) if len(errs) >= 2 else (0.0 if alpha == 0.85 else 1.0)

    best_alpha = min([0.85, 1.0, 0.5, 0.0], key=_anchor_grid_error)

    parsed_notes: List[Dict[str, Any]] = []
    dedup_keys = set()

    for b in raw_blobs:
        bh = b["y_bot"] - b["y_top"]
        is_long = bh > ln_height_thresh
        mls = b["measure_lines"]
        n_m = len(mls) - 1
        g_off = b["global_m_offset"]

        if direction == "bottom_to_top":
            if is_long:
                y_start = b["y_bot"] - (1.0 - best_alpha) * med_tap_h
                y_end = b["y_top"] + best_alpha * med_tap_h
            else:
                y_start = b["y_top"] + best_alpha * bh
                y_end = y_start

            def _y_to_col_measure(yv: float) -> Tuple[int, float, float]:
                best_k = n_m - 1
                for k in range(n_m):
                    if mls[k] <= yv <= mls[k + 1]:
                        best_k = k
                        break
                else:
                    best_k = 0 if yv < mls[0] else n_m - 1
                yt, yb = mls[best_k], mls[best_k + 1]
                mh = max(10.0, yb - yt)
                return (n_m - 1) - best_k, (yb - yv) / mh, mh
        else:
            if is_long:
                y_start = b["y_top"] + best_alpha * med_tap_h
                y_end = b["y_bot"] - (1.0 - best_alpha) * med_tap_h
            else:
                y_start = b["y_top"] + best_alpha * bh
                y_end = y_start

            def _y_to_col_measure(yv: float) -> Tuple[int, float, float]:
                best_k = 0
                for k in range(n_m):
                    if mls[k] <= yv <= mls[k + 1]:
                        best_k = k
                        break
                else:
                    best_k = 0 if yv < mls[0] else n_m - 1
                yt, yb = mls[best_k], mls[best_k + 1]
                mh = max(10.0, yb - yt)
                return best_k, (yv - yt) / mh, mh

        loc_m, raw_p, mh = _y_to_col_measure(y_start)
        while raw_p >= 1.0:
            loc_m += 1
            raw_p -= 1.0
        while raw_p < -0.5 / 64.0 and loc_m > 0:
            loc_m -= 1
            raw_p += 1.0
        raw_p = max(0.0, min(1.0, raw_p))

        carry, q_pos, subdiv = quantize_measure_pos(raw_p, mh, allowed_divs)
        abs_measure = max(0, g_off + loc_m + carry)

        dur_measures = 0.0
        if is_long:
            end_loc_m, end_raw_p, end_mh = _y_to_col_measure(y_end)
            e_carry, eq_pos, _ = quantize_measure_pos(max(0.0, min(1.0, end_raw_p)), end_mh, allowed_divs)
            abs_end_m = g_off + end_loc_m + e_carry + eq_pos
            dur_measures = round(max(1.0 / 32.0, abs_end_m - (abs_measure + q_pos)), 6)

        dkey = (abs_measure, round(q_pos, 4), b["lane"])
        if dkey in dedup_keys:
            continue
        dedup_keys.add(dkey)

        parsed_notes.append({
            "id": 0,
            "measure": int(abs_measure),
            "pos": float(q_pos),
            "raw_pos": round(float(raw_p), 5),
            "subdivision": int(subdiv),
            "lane": b["lane"],
            "role": b["role"],
            "kind": "long" if is_long else "tap",
            "duration": float(dur_measures),
            "time_ms": 0.0,
            "end_time_ms": 0.0,
            "img_x": round(0.5 * (b["x_left"] + b["x_right"]), 1),
            "img_y": round(float(y_start), 1),
            "img_w": round(float(b["x_right"] - b["x_left"]), 1),
            "img_h": round(float(bh), 1),
        })

    compute_timing_map(parsed_notes, base_bpm=base_bpm, offset_ms=offset_ms, bpm_changes=bpm_changes)
    total_measures = max(global_measure_offset, max((n["measure"] + 1 for n in parsed_notes), default=0))

    subdiv_counts: Dict[str, int] = {}
    role_counts = {"main": 0, "side": 0, "trigger": 0, "long": 0}
    other_192_cnt = 0
    for n in parsed_notes:
        sk = str(n["subdivision"])
        subdiv_counts[sk] = subdiv_counts.get(sk, 0) + 1
        role_counts[n["role"]] = role_counts.get(n["role"], 0) + 1
        if n["kind"] == "long":
            role_counts["long"] += 1
        if int(n["subdivision"]) == 192:
            n["other_reason"] = "real"
            n["other_detail"] = "평면 채보 1/64 외 비정박"
            other_192_cnt += 1

    col_meta = dict(col_meta)
    col_meta["other_diagnostics"] = {
        "total": other_192_cnt,
        "real": other_192_cnt,
        "physics": 0,
        "uncertain": 0,
        "audio_checked": False,
    }

    return {
        "mode": mode,
        "base_bpm": float(base_bpm),
        "offset_ms": float(offset_ms),
        "bpm_changes": bpm_changes or [],
        "direction": direction,
        "layout_style": layout_style,
        "total_measures": int(total_measures),
        "measure_height_px": round(est_measure_h, 2),
        "tap_thickness_px": round(med_tap_h, 2),
        "anchor_alpha": best_alpha,
        "columns": column_overlays,
        "notes": parsed_notes,
        "stats": {
            "total_notes": len(parsed_notes),
            "subdivisions": subdiv_counts,
            "roles": role_counts,
        },
        "meta": col_meta,
    }
