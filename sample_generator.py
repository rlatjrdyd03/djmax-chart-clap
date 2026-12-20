"""
Generates realistic EZ2PATTERN / BMS-style multi-column plane chart PNG images,
demo backing audio (.wav), and demo gameplay video (.mp4) for 4B / 5B / 6B / 8B
testing and instant in-app tryout.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import math
import cv2
import numpy as np


def build_demo_chart_spec(mode: str = "4B") -> Dict[str, Any]:
    """
    Create a musically authentic 8-measure DJMAX SC-style demo chart for 4B / 5B / 6B / 8B
    featuring quarter beats, 8th chords, 16th streams, 24th triplets (3연음), 32nd bursts,
    long notes, side tracks, and (for 8B) red L/R trigger notes.
    """
    mode = mode.upper()
    bpm = {"4B": 170.0, "5B": 176.0, "6B": 180.0, "8B": 165.0}.get(mode, 170.0)
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}[mode]
    notes: List[Dict[str, Any]] = []

    def add(m: int, num: int, den: int, lane: str, dur_num: int = 0, dur_den: int = 16):
        role = "main"
        if lane in ("SL", "SR"):
            role = "side"
        elif lane in ("TL", "TR"):
            role = "trigger"
        notes.append({
            "measure": m,
            "pos": round(float(num) / float(den), 6),
            "lane": lane,
            "role": role,
            "kind": "long" if dur_num > 0 else "tap",
            "duration": round(float(dur_num) / float(dur_den), 6) if dur_num > 0 else 0.0,
        })

    # Measure 0: Intro 4-beat anchor + 8th pickups + Side track long note
    add(0, 0, 4, "1")
    add(0, 0, 4, str(main_count))
    add(0, 1, 4, "2")
    add(0, 2, 4, "SL", dur_num=6, dur_den=16)
    add(0, 2, 4, str(main_count - 1))
    add(0, 6, 8, "2")
    add(0, 7, 8, "3")

    # Measure 1: Clean 16th staircase stream (16비트 계단)
    stair = [str((i % main_count) + 1) for i in range(16)]
    for i, ln in enumerate(stair):
        add(1, i, 16, ln)
    if mode == "8B":
        add(1, 0, 4, "TL", dur_num=4, dur_den=16)
        add(1, 2, 4, "TR", dur_num=4, dur_den=16)

    # Measure 2: Syncopated 16th off-beats (16비트 엇박) + Long Note anchors
    add(2, 0, 16, "1", dur_num=6, dur_den=16)
    add(2, 3, 16, str(main_count))
    add(2, 6, 16, str(main_count - 1))
    add(2, 8, 16, str(main_count), dur_num=6, dur_den=16)
    add(2, 11, 16, "2")
    add(2, 14, 16, "3")
    add(2, 15, 16, "1")

    # Measure 3: 12th & 24th Triplet Switch (박자 분석 핵심 구간: 12비트·24비트 3연음/6연음!)
    for i in range(6):
        add(3, i, 12, str((i % main_count) + 1))
    # Beat 3 & 4: fast 24th 6-tuplet run
    for i in range(12, 24):
        add(3, i, 24, str(((23 - i) % main_count) + 1))
    if mode == "8B":
        add(3, 0, 12, "TL")
        add(3, 6, 12, "TR")
    else:
        add(3, 0, 12, "SR")

    # Measure 4: Chord + Side/Trigger weave
    add(4, 0, 8, "1")
    add(4, 0, 8, "3")
    add(4, 2, 8, "2")
    add(4, 2, 8, "4")
    add(4, 4, 8, "SR", dur_num=4, dur_den=16)
    add(4, 4, 8, "1")
    add(4, 6, 8, "2")
    add(4, 7, 8, str(main_count))
    if mode == "8B":
        add(4, 2, 8, "TL")
        add(4, 6, 8, "TR", dur_num=2, dur_den=8)

    # Measure 5: 16th trill -> 32nd burst at the end of measure (32비트 기습 연타)
    for i in range(12):
        add(5, i, 16, "2" if i % 2 == 0 else str(main_count - 1))
    for j in range(24, 32):
        add(5, j, 32, str((j % main_count) + 1))

    # Measure 6: Final climax chords + dual long note finish (partial 3rd column = 7 measures total!)
    add(6, 0, 8, "1")
    add(6, 0, 8, str(main_count))
    add(6, 2, 8, "2")
    add(6, 3, 8, "3")
    add(6, 4, 8, "1", dur_num=8, dur_den=16)
    add(6, 4, 8, str(main_count), dur_num=8, dur_den=16)
    if mode == "8B":
        add(6, 4, 8, "TL", dur_num=8, dur_den=16)
    else:
        add(6, 0, 8, "SL")

    return {
        "title": f"DEMO PATTERN [{mode} SC]",
        "mode": mode,
        "bpm": bpm,
        "total_measures": 7,  # Deliberately 7 measures (4 + 3) to verify partial last column handling!
        "notes": notes,
    }


def render_plane_chart_png(
    spec: Dict[str, Any],
    layout_style: str = "separated",
    measures_per_col: int = 3,
    measure_h: int = 192,
) -> np.ndarray:
    """
    Render an authentic EZ2PATTERN-style multi-column plane chart image (BGR uint8)
    with header banner, measure numbers, beat grid lines, lane dividers, and partial final column.
    """
    mode = spec["mode"].upper()
    total_m = int(spec["total_measures"])
    n_cols = math.ceil(total_m / float(measures_per_col))
    main_count = {"4B": 4, "5B": 5, "6B": 6, "8B": 6}[mode]

    if layout_style == "separated":
        if mode == "8B":
            lanes = ["SL", "TL", "1", "2", "3", "4", "5", "6", "TR", "SR"]
            lane_w = 15
        else:
            lanes = ["SL"] + [str(i + 1) for i in range(main_count)] + ["SR"]
            lane_w = 18
    else:
        lanes = [str(i + 1) for i in range(main_count)]
        lane_w = 22

    col_w = len(lanes) * lane_w
    gutter_w = 46
    margin_x = 36
    header_h = 54
    footer_h = 28
    col_full_h = measures_per_col * measure_h

    img_w = margin_x * 2 + n_cols * col_w + (n_cols - 1) * gutter_w
    img_h = header_h + col_full_h + footer_h
    img = np.full((img_h, img_w, 3), (18, 19, 22), dtype=np.uint8)

    # Top metadata header (like EZ2PATTERN header strip, tests that parser ignores headers!)
    cv2.rectangle(img, (0, 0), (img_w, 38), (27, 29, 34), -1)
    cv2.line(img, (0, 38), (img_w, 38), (48, 52, 60), 1)
    header_txt = f"{spec.get('title', mode)}  |  BPM {spec['bpm']:.0f}  |  MEASURES {total_m}"
    cv2.putText(img, header_txt, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 214, 222), 1, cv2.LINE_AA)

    # DJMAX lane color palette (BGR)
    def lane_color(ln: str) -> Tuple[int, int, int]:
        if ln in ("TL", "TR"):
            return (55, 52, 235)     # Red 8B Trigger
        if ln in ("SL", "SR"):
            return (230, 205, 45)    # Cyan Side Track
        idx = int(ln)
        if mode == "4B":
            return (238, 240, 245) if idx in (1, 4) else (238, 145, 55)
        if mode == "5B":
            if idx == 3:
                return (55, 208, 242)  # Gold center key
            return (238, 240, 245) if idx in (1, 5) else (238, 145, 55)
        # 6B / 8B main 6 keys: W B W W B W (or W B Y Y B W)
        if idx in (2, 5):
            return (238, 145, 55)      # Blue key
        if idx in (3, 4):
            return (70, 212, 242)      # Gold inner keys
        return (238, 240, 245)         # White outer keys

    # Draw columns, grid lines, and measure numbers
    col_origins: List[Tuple[int, int, int]] = []  # (x0, y_bot, m_count_in_col)
    for c in range(n_cols):
        m_start = c * measures_per_col
        m_count = min(measures_per_col, total_m - m_start)
        cx0 = margin_x + c * (col_w + gutter_w)
        cx1 = cx0 + col_w
        # Align columns to bottom baseline (standard plane chart layout)
        cy_bot = header_h + col_full_h
        cy_top = cy_bot - m_count * measure_h
        col_origins.append((cx0, cy_bot, m_count))

        # Track interior background
        cv2.rectangle(img, (cx0, cy_top), (cx1, cy_bot), (11, 12, 14), -1)

        # Internal vertical lane lines
        for li in range(1, len(lanes)):
            lx = cx0 + li * lane_w
            cv2.line(img, (lx, cy_top), (lx, cy_bot), (36, 39, 45), 1)

        # Beat lines & bright measure lines
        for lm in range(m_count):
            my_bot = cy_bot - lm * measure_h
            my_top = my_bot - measure_h
            # 1/4 beat lines
            for b in range(1, 4):
                by = int(round(my_bot - (b / 4.0) * measure_h))
                cv2.line(img, (cx0, by), (cx1, by), (54, 58, 66), 1)
            # Measure bottom boundary & measure number label on left gutter
            cv2.line(img, (cx0, my_bot), (cx1, my_bot), (175, 180, 190), 1)
            m_num = m_start + lm + 1
            cv2.putText(
                img,
                f"{m_num:02d}",
                (cx0 - 26, my_bot - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (130, 136, 148),
                1,
                cv2.LINE_AA,
            )
        # Topmost closing measure line of column
        cv2.line(img, (cx0, cy_top), (cx1, cy_top), (175, 180, 190), 1)
        # Outer column vertical borders
        cv2.line(img, (cx0, cy_top), (cx0, cy_bot), (115, 120, 132), 1)
        cv2.line(img, (cx1, cy_top), (cx1, cy_bot), (115, 120, 132), 1)

    # Helper to map (measure, pos) -> (col_idx, y_px)
    def mp_to_y(m_idx: int, pos: float) -> Tuple[int, int]:
        c = min(n_cols - 1, m_idx // measures_per_col)
        local_m = m_idx - c * measures_per_col
        _, cy_bot, _ = col_origins[c]
        y = int(round(cy_bot - (local_m + pos) * measure_h))
        return c, y

    note_h = 5
    # Draw wide overlaid notes first (if overlay layout), then main lane notes on top
    sorted_notes = sorted(spec["notes"], key=lambda n: 0 if n["role"] != "main" else 1)

    for n in sorted_notes:
        ln = n["lane"]
        c_idx, y_head = mp_to_y(int(n["measure"]), float(n["pos"]))
        cx0, _, _ = col_origins[c_idx]
        col_bgr = lane_color(ln)

        if ln in lanes:
            li = lanes.index(ln)
            nx0 = cx0 + li * lane_w + 1
            nx1 = cx0 + (li + 1) * lane_w - 1
        else:
            # Overlay style: wide bar spanning left half or right half of main lanes
            half = main_count // 2
            if ln in ("SL", "TL"):
                nx0 = cx0 + 1
                nx1 = cx0 + half * lane_w - 1
            else:
                nx0 = cx0 + (main_count - half) * lane_w + 1
                nx1 = cx0 + main_count * lane_w - 1

        if n["kind"] == "long" and n["duration"] > 0:
            end_total = float(n["measure"]) + float(n["pos"]) + float(n["duration"])
            end_m = int(math.floor(end_total - 1e-7))
            end_p = end_total - end_m
            end_c, y_tail = mp_to_y(end_m, end_p)
            body_bgr = tuple(int(v * 0.62) for v in col_bgr)
            if end_c == c_idx:
                cv2.rectangle(img, (nx0 + 1, y_tail), (nx1 - 1, y_head), body_bgr, -1)
                cv2.rectangle(img, (nx0, y_tail), (nx1, y_tail + note_h), col_bgr, -1)
            cv2.rectangle(img, (nx0, y_head - note_h), (nx1, y_head), col_bgr, -1)
        else:
            cv2.rectangle(img, (nx0, y_head - note_h), (nx1, y_head), col_bgr, -1)

    return img
