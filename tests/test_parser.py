import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sample_generator import build_demo_chart_spec, render_plane_chart_png
from parser import parse_plane_chart_image


def run_tests():
    for mode in ["4B", "5B", "6B", "8B"]:
        for style in ["separated", "overlay"]:
            spec = build_demo_chart_spec(mode)
            img = render_plane_chart_png(spec, layout_style=style)
            res = parse_plane_chart_image(img, mode=mode, base_bpm=spec["bpm"])
            gt = {(n["measure"], round(n["pos"], 3), n["lane"]) for n in spec["notes"]}
            dt = {(n["measure"], round(n["pos"], 3), n["lane"]) for n in res["notes"]}
            gt_times = {(n["measure"], round(n["pos"], 3)) for n in spec["notes"]}
            dt_times = {(n["measure"], round(n["pos"], 3)) for n in res["notes"]}
            print(
                f"{mode} {style:9s} | cols={len(res['columns'])} meas={res['total_measures']} "
                f"| exact_lane={len(gt & dt)}/{len(gt)} (extra={len(dt - gt)}) "
                f"| beat_hits={len(gt_times & dt_times)}/{len(gt_times)} (extra={len(dt_times - gt_times)})"
            )
            if dt != gt:
                print("  missing:", sorted(gt - dt)[:6])
                print("  extra  :", sorted(dt - gt)[:6])


if __name__ == "__main__":
    run_tests()
