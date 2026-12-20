"""
End-to-end verification of:
  1. 4B / 5B / 6B / 8B plane chart CV parser accuracy (PNG & lossy JPEG compression)
  2. FastAPI ASGI Endpoints (/, /api/clap-sample/*, /api/load-sample, /api/upload/*, /api/parse)
  3. All 4 export pipelines ('overlay' MP4, 'generated' MP4, 'side_by_side' MP4, 'wav_only' WAV)
     including verification of decoded video frames and non-silent mixed audio tracks.
"""

import asyncio
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parser import parse_plane_chart_image
from sample_generator import build_demo_chart_spec, render_plane_chart_png
from audio_video import extract_media_audio_pcm
import server as srv


def verify_parser_all_modes():
    print("=== [1/3] Plane Chart CV Parser Verification (PNG + Lossy JPEG) ===")
    for mode in ["4B", "5B", "6B", "8B"]:
        for style in ["separated", "overlay"]:
            spec = build_demo_chart_spec(mode)
            img = render_plane_chart_png(spec, layout_style=style)
            res = parse_plane_chart_image(img, mode=mode, base_bpm=spec["bpm"])
            gt = {(n["measure"], round(n["pos"], 3), n["lane"]) for n in spec["notes"]}
            dt = {(n["measure"], round(n["pos"], 3), n["lane"]) for n in res["notes"]}
            assert gt == dt, f"Mismatch on {mode} {style}: missing={gt - dt}, extra={dt - gt}"

            _, jpg_buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            jpg_img = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
            res_jpg = parse_plane_chart_image(jpg_img, mode=mode, base_bpm=spec["bpm"])
            gt_beats = {(n["measure"], round(n["pos"], 3)) for n in spec["notes"]}
            dt_beats = {(n["measure"], round(n["pos"], 3)) for n in res_jpg["notes"]}
            recall = len(gt_beats & dt_beats) / len(gt_beats)
            print(f"  OK {mode} {style:9s} | PNG exact={len(dt)}/{len(gt)} (100%) | JPG beat_recall={recall*100:.1f}%")
            assert recall >= 0.98


async def _asgi_call(app, method: str, path: str, query_string: str = "", body_bytes: bytes = b"") -> tuple[int, bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": [(b"host", b"127.0.0.1:8765")],
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await asyncio.Event().wait()

    status_code = 500
    chunks = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(chunks)


async def verify_server_and_exports_async():
    print("=== [2/3] ASGI Workstation Endpoints & Sample Generation ===")
    st, html_bytes = await _asgi_call(srv.app, "GET", "/")
    assert st == 200 and "채보 박자·클랩 분석기" in html_bytes.decode("utf-8")

    for preset in ["woodblock", "clap", "rimshot", "click"]:
        st, wav_bytes = await _asgi_call(srv.app, "GET", f"/api/clap-sample/{preset}")
        assert st == 200 and wav_bytes[:4] == b"RIFF" and len(wav_bytes) > 1000
    print("  OK Static UI & 48kHz WebAudio clap endpoints verified")

    # Test binary streaming upload endpoint (/api/upload/chart_image) + /api/parse
    spec4 = build_demo_chart_spec("4B")
    _, png_buf = cv2.imencode(".png", render_plane_chart_png(spec4, layout_style="overlay"))
    st, up_raw = await _asgi_call(
        srv.app, "POST", "/api/upload/chart_image", query_string="filename=test4b.png", body_bytes=png_buf.tobytes()
    )
    assert st == 200 and json.loads(up_raw)["ok"] is True
    st, pr_raw = await _asgi_call(
        srv.app, "POST", "/api/parse", body_bytes=json.dumps({"mode": "4B", "base_bpm": 170.0}).encode("utf-8")
    )
    assert st == 200 and len(json.loads(pr_raw)["parsed"]["notes"]) == 84
    print("  OK /api/upload/chart_image + /api/parse streaming pipeline verified (84/84 notes)")

    # Load 8B sample (tests PNG rendering, CV parsing, AND demo gameplay MP4 generation!)
    st, sample_raw = await _asgi_call(
        srv.app, "POST", "/api/load-sample", body_bytes=json.dumps({"mode": "8B", "layout_style": "separated"}).encode("utf-8")
    )
    assert st == 200
    sample_res = json.loads(sample_raw)
    parsed = sample_res["parsed"]
    assert parsed["mode"] == "8B" and len(parsed["notes"]) == 89
    print(f"  OK /api/load-sample (8B) -> {len(parsed['notes'])} notes + demo gameplay video ready")

    print("=== [3/3] End-to-End Video & Audio Export Verification ===")
    for exp_type in ["overlay", "generated", "side_by_side", "wav_only"]:
        st, exp_raw = await _asgi_call(
            srv.app,
            "POST",
            "/api/export",
            body_bytes=json.dumps({
                "export_type": exp_type,
                "mode": "8B",
                "base_bpm": parsed["base_bpm"],
                "offset_ms": parsed["offset_ms"],
                "bpm_changes": [],
                "notes": parsed["notes"],
                "preset": "woodblock",
                "distinct_side_trigger": True,
                "metronome_guide": True,
                "music_gain": 0.85,
                "clap_gain": 1.20,
                "scroll_speed": 2.4,
                "color_mode": "subdivision",
            }).encode("utf-8"),
        )
        assert st == 200, f"Export {exp_type} HTTP {st}: {exp_raw.decode('utf-8', errors='replace')}"
        out = json.loads(exp_raw)
        saved = Path(out["saved_path"])
        assert saved.exists() and saved.stat().st_size > 10_000

        pcm, dur = extract_media_audio_pcm(saved)
        peak = float(np.max(np.abs(pcm)))
        assert dur > 8.0 and peak > 0.25, f"Export {exp_type} audio invalid: dur={dur}, peak={peak}"

        if exp_type != "wav_only":
            cap = cv2.VideoCapture(str(saved))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok_f, frm = cap.read()
            cap.release()
            assert ok_f and frm is not None and fc > 200
            print(f"  OK Export [{exp_type:12s}] -> {w}x{h}, {fc} frames, audio={dur:.2f}s (peak={peak:.2f}), {out['elapsed_sec']}s")
        else:
            print(f"  OK Export [{exp_type:12s}] -> audio={dur:.2f}s (peak={peak:.2f}), {out['elapsed_sec']}s")


if __name__ == "__main__":
    verify_parser_all_modes()
    asyncio.run(verify_server_and_exports_async())
    print("\nALL VERIFICATIONS PASSED.")
