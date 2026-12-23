"""
Local Workstation Server for DJMAX Plane-Chart Clap & Rhythm Analyzer.
Uses FastAPI + raw streaming uploads (no python-multipart dependency required).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import io
import json
import os
import re
import shutil
import time
import urllib.parse
import uuid

import cv2
import numpy as np
from scipy.io import wavfile
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

from parser import compute_timing_map, parse_plane_chart_image
from video_parser import auto_detect_gear_roi, extract_chart_from_video, render_extracted_plane_chart_png
from audio_video import (
    SAMPLE_RATE,
    build_percussion_sample,
    export_generated_or_sbs_video,
    export_overlay_video,
    extract_media_audio_pcm,
    generate_demo_gameplay_mp4,
    load_custom_wav_sample,
    synthesize_clap_track,
    write_mixed_wav,
)
from sample_generator import build_demo_chart_spec, render_plane_chart_png


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WORK_DIR = BASE_DIR / "workspace"
EXPORT_DIR = BASE_DIR / "exports"
LIBRARY_DIR = BASE_DIR / "library"

for d in (STATIC_DIR, WORK_DIR, EXPORT_DIR, LIBRARY_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Plane Chart Clap & Rhythm Analyzer")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": f"서버 내부 오류: {exc}"})


STATE: Dict[str, Any] = {
    "chart_image_path": None,
    "source_media_path": None,
    "custom_clap_path": None,
}

_WORKSPACE_CLEANUP_PREFIXES = ("source_media_", "generated_plane_", "plane_preview_")


def _cleanup_workspace(keep_newest: int = 4) -> int:
    """Safely prune stale temporary workspace files while preserving active STATE paths and newest N files."""
    active_paths = set()
    for val in STATE.values():
        if val:
            try:
                active_paths.add(Path(val).resolve())
            except OSError:
                pass

    candidates: List[Path] = []
    for p in WORK_DIR.iterdir():
        if not p.is_file() or p.name == ".gitkeep":
            continue
        if any(p.name.startswith(pref) for pref in _WORKSPACE_CLEANUP_PREFIXES):
            candidates.append(p)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    deleted = 0
    for idx, p in enumerate(candidates):
        if idx < keep_newest:
            continue
        try:
            if p.resolve() in active_paths:
                continue
            p.unlink(missing_ok=True)
            deleted += 1
        except OSError:
            continue
    return deleted


@app.on_event("startup")
async def _on_startup_cleanup() -> None:
    _cleanup_workspace(keep_newest=4)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/clap-sample/{preset}")
async def get_clap_sample(preset: str) -> Response:
    """Return 48kHz 16-bit WAV of a percussion sample so WebAudio preview matches MP4 export identically."""
    if preset == "custom" and STATE["custom_clap_path"] and Path(STATE["custom_clap_path"]).exists():
        arr = load_custom_wav_sample(Path(STATE["custom_clap_path"]), sr=SAMPLE_RATE)
    else:
        arr = build_percussion_sample(preset, sr=SAMPLE_RATE)
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, SAMPLE_RATE, pcm16)
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.post("/api/upload/{kind}")
async def upload_binary(
    kind: str,
    request: Request,
    filename: str = Query("upload.bin"),
) -> JSONResponse:
    """Stream arbitrary-size image/video/audio uploads directly to disk without multipart overhead."""
    if kind not in ("chart_image", "source_media", "custom_clap"):
        raise HTTPException(status_code=400, detail="Unsupported upload kind")

    safe_ext = Path(urllib.parse.unquote(filename)).suffix.lower() or ".bin"
    ts = int(time.time() * 1000)
    dest = WORK_DIR / f"{kind}_{ts}{safe_ext}"

    with open(dest, "wb") as f:
        async for chunk in request.stream():
            if chunk:
                f.write(chunk)

    info: Dict[str, Any] = {
        "ok": True,
        "kind": kind,
        "filename": filename,
        "url": f"/workspace/{dest.name}",
    }

    if kind == "chart_image":
        try:
            buf = np.fromfile(str(dest), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"이미지 파일을 읽을 수 없습니다: {exc}") from exc
        if img is None:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="이미지 파일을 디코딩할 수 없습니다.")
        STATE["chart_image_path"] = str(dest)
        info["width"] = int(img.shape[1])
        info["height"] = int(img.shape[0])
    elif kind == "source_media":
        is_vid = safe_ext in (".mp4", ".webm", ".mkv", ".mov", ".avi", ".flv", ".ts", ".m4v")
        info["is_video"] = is_vid
        try:
            if is_vid:
                probe = await asyncio.to_thread(auto_detect_gear_roi, dest, "4B")
                info.update(probe)
            else:
                _, dur = await asyncio.to_thread(extract_media_audio_pcm, dest)
                info["duration_sec"] = round(dur, 3)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"영상/오디오 파일을 열거나 분석할 수 없습니다: {exc}",
            ) from exc
        STATE["source_media_path"] = str(dest)
    elif kind == "custom_clap":
        try:
            await asyncio.to_thread(load_custom_wav_sample, dest, SAMPLE_RATE)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"클랩 WAV 파일을 읽을 수 없습니다: {exc}") from exc
        STATE["custom_clap_path"] = str(dest)

    _cleanup_workspace(keep_newest=4)
    return JSONResponse(info)


@app.delete("/api/source_media")
async def api_clear_source_media() -> JSONResponse:
    """Clear active source media path so closed videos never leak audio into subsequent exports."""
    STATE["source_media_path"] = None
    return JSONResponse({"ok": True})


@app.post("/api/video/probe")
async def api_video_probe(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"잘못된 요청 형식입니다: {exc}") from exc
    vid_path_str = STATE.get("source_media_path")
    if not vid_path_str or not Path(vid_path_str).exists():
        raise HTTPException(status_code=400, detail="먼저 플레이 영상을 불러와 주세요.")
    mode = str(body.get("mode", "4B")).upper()
    if mode not in ("4B", "5B", "6B", "8B"):
        raise HTTPException(status_code=400, detail=f"지원하지 않는 키 모드입니다: {mode}")
    try:
        probe = await asyncio.to_thread(auto_detect_gear_roi, Path(vid_path_str), mode)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"영상 기어 탐지 실패: {exc}") from exc
    return JSONResponse({"ok": True, **probe})


def _download_youtube_to_workspace(raw_url: str, fallback_mode: str = "4B") -> Dict[str, Any]:
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("유튜브 링크를 입력해 주세요.")
    parsed_u = urllib.parse.urlparse(url)
    host = (parsed_u.hostname or "").lower()
    allowed_hosts = ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com")
    if parsed_u.scheme not in ("http", "https") or host not in allowed_hosts:
        raise ValueError("유효한 유튜브(youtube.com / youtu.be) 링크만 지원합니다.")

    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError("yt-dlp 패키지가 설치되어 있지 않습니다. 터미널에서 `pip install yt-dlp`를 실행해 주세요.") from exc

    import imageio_ffmpeg

    ts = int(time.time() * 1000)
    out_stem = f"source_media_{ts}"
    out_tmpl = str(WORK_DIR / f"{out_stem}.%(ext)s")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # Auto-enable any installed JS runtime (node/deno/bun) so yt-dlp solves YouTube n-challenges cleanly
    js_runtimes: Dict[str, Any] = {}
    for rt in ("node", "deno", "bun"):
        if shutil.which(rt):
            js_runtimes[rt] = {}

    base_opts: Dict[str, Any] = {
        # Prefer H.264 (avc1) up to 1080p for instant HTML5 seeking & 3x faster OpenCV decoding,
        # merged with M4A audio so playback & [영상+클랩 MP4] export work seamlessly.
        "format": (
            "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
            "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080]+bestaudio/"
            "best[ext=mp4][height<=1080]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
        "ffmpeg_location": ffmpeg_exe,
        "retries": 3,
    }
    if js_runtimes:
        base_opts["js_runtimes"] = js_runtimes

    # Fallback strategies if YouTube returns HTTP 403 (e.g. PCs without Node/Deno or SABR throttling)
    strategies: List[Dict[str, Any]] = [
        {},
        {"extractor_args": {"youtube": {"player_client": ["android_vr", "web"]}}},
        {"extractor_args": {"youtube": {"player_client": ["tv", "web"]}}},
    ]

    ydl_info = None
    last_err: Optional[Exception] = None
    for extra in strategies:
        for stale in WORK_DIR.glob(f"{out_stem}.*"):
            stale.unlink(missing_ok=True)
        opts = {**base_opts, **extra}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl_info = ydl.extract_info(url, download=True)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            continue

    if last_err is not None or not isinstance(ydl_info, dict):
        err_txt = re.sub(r"\x1b\[[0-9;]*m", "", str(last_err or "유튜브 영상 정보를 가져오지 못했습니다."))
        raise RuntimeError(err_txt)

    dest = WORK_DIR / f"{out_stem}.mp4"
    if not dest.exists():
        cands = [
            p for p in WORK_DIR.glob(f"{out_stem}.*")
            if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") and not p.name.endswith(".part")
        ]
        if not cands:
            raise RuntimeError("다운로드된 영상 파일을 찾지 못했습니다.")
        dest = max(cands, key=lambda p: p.stat().st_size)

    raw_title = str(ydl_info.get("title") or "youtube_video").strip()
    m_mode = re.search(r"(?:^|[\s\[\(\-_])([4568])\s*[bBkK](?:$|[\s\]\)\-_])", raw_title)
    detected_mode = f"{m_mode.group(1)}B" if m_mode else None
    use_mode = detected_mode or fallback_mode

    # Clean common channel/game prefixes from title for tidy export filenames
    clean_title = re.sub(r"^\s*\[[^\]]*DJMAX[^\]]*\]\s*", "", raw_title, flags=re.IGNORECASE)
    clean_title = re.sub(r"^\s*DJMAX\s*[|:\-]\s*", "", clean_title, flags=re.IGNORECASE)
    clean_title = "".join(c for c in clean_title if c not in '\\/:*?"<>|').strip()
    clean_title = " ".join(clean_title.split())[:80] or "youtube_video"

    probe = auto_detect_gear_roi(dest, use_mode)
    return {
        "dest": dest,
        "title": clean_title,
        "raw_title": raw_title,
        "detected_mode": detected_mode or probe.get("detected_mode"),
        "probe": probe,
    }


@app.post("/api/import-youtube")
async def api_import_youtube(request: Request) -> JSONResponse:
    """Download a YouTube gameplay video via yt-dlp into workspace and auto-detect gear ROI."""
    body = await request.json()
    raw_url = str(body.get("url") or "").strip()
    mode = str(body.get("mode") or "4B").upper()
    if mode not in ("4B", "5B", "6B", "8B"):
        mode = "4B"

    try:
        res = await asyncio.to_thread(_download_youtube_to_workspace, raw_url, mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(exc).strip()) or "유튜브 영상을 불러오지 못했습니다."
        raise HTTPException(status_code=500, detail=f"유튜브 다운로드 실패: {msg}") from exc

    dest: Path = res["dest"]
    STATE["source_media_path"] = str(dest)
    _cleanup_workspace(keep_newest=4)
    return JSONResponse({
        **res["probe"],
        "ok": True,
        "kind": "source_media",
        "is_video": True,
        "filename": f"{res['title']}{dest.suffix}",
        "title": res["title"],
        "raw_title": res["raw_title"],
        "detected_mode": res["detected_mode"],
        "url": f"/workspace/{dest.name}",
    })


@app.post("/api/video/extract")
async def api_video_extract(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"잘못된 요청 형식입니다: {exc}") from exc
    vid_path_str = STATE.get("source_media_path")
    if not vid_path_str or not Path(vid_path_str).exists():
        raise HTTPException(status_code=400, detail="먼저 플레이 영상을 불러와 주세요.")

    try:
        mode = str(body.get("mode", "4B")).upper()
        if mode not in ("4B", "5B", "6B", "8B"):
            raise ValueError(f"지원하지 않는 키 모드입니다: {mode}")
        roi = body.get("roi")
        if roi is not None and not isinstance(roi, dict):
            raise ValueError("ROI 형식이 올바르지 않습니다.")
        raw_bpm = body.get("base_bpm")
        user_bpm = float(raw_bpm) if raw_bpm not in (None, "", 0, "auto") else None
        detect_side = bool(body.get("detect_side", True))
        detect_trigger = bool(body.get("detect_trigger", True))
        quantize_to_bpm = bool(body.get("quantize_to_bpm", True))
        max_subdiv = int(body.get("max_subdivision", 64))

        raw_start = body.get("start_sec")
        raw_end = body.get("end_sec")
        start_sec = float(raw_start) if raw_start not in (None, "", "auto") else None
        end_sec = float(raw_end) if raw_end not in (None, "", "auto") else None
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"추출 파라미터 오류: {exc}") from exc

    try:
        parsed = await asyncio.to_thread(
            extract_chart_from_video,
            Path(vid_path_str),
            mode=mode,
            roi=roi,
            base_bpm=user_bpm,
            detect_side=detect_side,
            detect_trigger=detect_trigger,
            max_subdivision=max_subdiv,
            quantize_to_bpm=quantize_to_bpm,
            start_sec=start_sec,
            end_sec=end_sec,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"채보 추출 입력 오류: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"영상 채보 추출 실패: {exc}") from exc

    # Immediately render a crisp flat plane-chart PNG of the extracted chart so the user
    # can inspect it right inside the `평면 채보` tab with live playhead tracking & download!
    plane_png_url = None
    if parsed.get("notes"):
        plane_name = f"generated_plane_{mode}_{int(time.time() * 1000)}.png"
        plane_path = WORK_DIR / plane_name
        try:
            cols_meta = await asyncio.to_thread(
                render_extracted_plane_chart_png,
                parsed,
                plane_path,
                4,
                str(body.get("color_mode", "djmax")),
            )
            parsed["columns"] = cols_meta
            STATE["chart_image_path"] = str(plane_path)
            plane_png_url = f"/workspace/{plane_name}"
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"평면 채보 이미지 생성 실패: {exc}") from exc

    return JSONResponse({"ok": True, "parsed": parsed, "plane_chart_url": plane_png_url})


@app.post("/api/render-plane-preview")
async def api_render_plane_preview(request: Request) -> JSONResponse:
    """Fast live re-render of the flat plane-chart preview in either 'djmax' or 'subdivision' colors."""
    body = await request.json()
    notes = body.get("notes") or []
    if not notes:
        raise HTTPException(status_code=400, detail="채보 노트가 없습니다.")
    mode = str(body.get("mode", "4B")).upper()
    color_mode = str(body.get("color_mode", "djmax"))
    if color_mode not in ("djmax", "subdivision", "subdivision_simple"):
        color_mode = "djmax"
    parsed_like = {
        "mode": mode,
        "base_bpm": float(body.get("base_bpm", 160.0)),
        "bpm_changes": body.get("bpm_changes") or [],
        "total_measures": int(body.get("total_measures") or max((int(n.get("measure", 0)) + 1 for n in notes), default=1)),
        "notes": notes,
    }
    plane_name = f"plane_preview_{mode}_{color_mode}_{int(time.time() * 1000)}.png"
    plane_path = WORK_DIR / plane_name
    cols_meta = await asyncio.to_thread(render_extracted_plane_chart_png, parsed_like, plane_path, 4, color_mode)
    STATE["chart_image_path"] = str(plane_path)
    return JSONResponse({
        "ok": True,
        "plane_chart_url": f"/workspace/{plane_name}",
        "columns": cols_meta,
    })


@app.post("/api/export-plane-png")
async def api_export_plane_png(request: Request) -> JSONResponse:
    """Render the current chart (edited or extracted) to a downloadable flat plane-chart PNG."""
    body = await request.json()
    notes = body.get("notes") or []
    if not notes:
        raise HTTPException(status_code=400, detail="채보 노트가 없습니다.")
    mode = str(body.get("mode", "4B")).upper()
    color_mode = str(body.get("color_mode", "djmax"))
    raw_title = str(body.get("song_title", "")).strip()
    safe_title = "".join(c for c in raw_title if c not in '\\/:*?"<>|').strip()
    safe_title = " ".join(safe_title.split())[:80]
    has_mode_tag = bool(safe_title and (f"_{mode}" in safe_title.upper() or f" {mode}" in safe_title.upper()))
    title_base = safe_title if has_mode_tag else (f"{safe_title}_{mode}" if safe_title else "")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fname = f"{title_base}_chart.png" if title_base else f"plane_chart_{mode}_{stamp}.png"
    out_file = EXPORT_DIR / fname

    parsed_like = {
        "mode": mode,
        "base_bpm": float(body.get("base_bpm", 160.0)),
        "bpm_changes": body.get("bpm_changes") or [],
        "total_measures": int(body.get("total_measures") or max((int(n.get("measure", 0)) + 1 for n in notes), default=1)),
        "notes": notes,
    }
    cols_meta = await asyncio.to_thread(render_extracted_plane_chart_png, parsed_like, out_file, 4, color_mode)
    size_mb = round(out_file.stat().st_size / (1024.0 * 1024.0), 2)
    return JSONResponse({
        "ok": True,
        "filename": out_file.name,
        "download_url": f"/exports/{urllib.parse.quote(out_file.name)}",
        "saved_path": str(out_file),
        "size_mb": size_mb,
        "columns": cols_meta,
    })


@app.post("/api/parse")
async def api_parse_chart(request: Request) -> JSONResponse:
    body = await request.json()
    img_path_str = STATE.get("chart_image_path")
    if not img_path_str or not Path(img_path_str).exists():
        raise HTTPException(status_code=400, detail="먼저 평면 채보 이미지를 불러와 주세요.")

    buf = np.fromfile(img_path_str, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="채보 이미지를 읽을 수 없습니다.")

    forced_cols = body.get("forced_col_count")
    forced_cols = int(forced_cols) if forced_cols not in (None, "", 0, "auto") else None
    mpc = body.get("measures_per_column")
    mpc = int(mpc) if mpc not in (None, "", 0, "auto") else None

    parsed = parse_plane_chart_image(
        img_bgr=img,
        mode=str(body.get("mode", "4B")),
        base_bpm=float(body.get("base_bpm", 160.0)),
        offset_ms=float(body.get("offset_ms", 0.0)),
        bpm_changes=body.get("bpm_changes") or [],
        layout_style=str(body.get("layout_style", "auto")),
        direction=str(body.get("direction", "bottom_to_top")),
        forced_col_count=forced_cols,
        measures_per_column=mpc,
        max_subdivision=int(body.get("max_subdivision", 64)),
        sensitivity=float(body.get("sensitivity", 1.0)),
    )
    return JSONResponse({"ok": True, "parsed": parsed})


@app.post("/api/load-sample")
async def api_load_sample(request: Request) -> JSONResponse:
    """Generate & load a realistic 4B / 5B / 6B / 8B plane chart PNG + matching gameplay MP4."""
    body = await request.json()
    mode = str(body.get("mode", "4B")).upper()
    if mode not in ("4B", "5B", "6B", "8B"):
        mode = "4B"
    layout_style = str(body.get("layout_style", "separated"))
    if layout_style not in ("separated", "overlay"):
        layout_style = "separated"

    spec = build_demo_chart_spec(mode)
    offset_ms = 600.0

    png_path = WORK_DIR / f"sample_{mode}_{layout_style}.png"
    img = render_plane_chart_png(spec, layout_style=layout_style)
    ok_enc, enc_buf = cv2.imencode(".png", img)
    if not ok_enc:
        raise HTTPException(status_code=500, detail="샘플 PNG 생성 실패")
    enc_buf.tofile(str(png_path))

    parsed = parse_plane_chart_image(
        img_bgr=img,
        mode=mode,
        base_bpm=spec["bpm"],
        offset_ms=offset_ms,
        layout_style="auto",
        direction="bottom_to_top",
        max_subdivision=48,
    )

    mp4_path = WORK_DIR / f"sample_gameplay_{mode}.mp4"
    if not mp4_path.exists():
        gt_notes = [dict(n) for n in spec["notes"]]
        compute_timing_map(gt_notes, base_bpm=spec["bpm"], offset_ms=offset_ms)
        generate_demo_gameplay_mp4(mp4_path, gt_notes, mode=mode, base_bpm=spec["bpm"], offset_ms=offset_ms)

    STATE["chart_image_path"] = str(png_path)
    STATE["source_media_path"] = str(mp4_path)

    return JSONResponse({
        "ok": True,
        "title": spec["title"],
        "chart_image_url": f"/workspace/{png_path.name}?t={int(time.time())}",
        "source_media_url": f"/workspace/{mp4_path.name}",
        "is_video": True,
        "parsed": parsed,
    })


@app.post("/api/export")
async def api_export_video(request: Request) -> JSONResponse:
    """
    Export final video or WAV:
      export_type: 'overlay' | 'generated' | 'side_by_side' | 'wav_only'
    """
    t0 = time.perf_counter()
    body = await request.json()
    export_type = str(body.get("export_type", "generated"))
    mode = str(body.get("mode", "4B")).upper()
    base_bpm = float(body.get("base_bpm", 160.0))
    offset_ms = float(body.get("offset_ms", 0.0))
    bpm_changes = body.get("bpm_changes") or []
    notes = body.get("notes") or []

    if not notes:
        raise HTTPException(status_code=400, detail="출력할 노트 데이터가 없습니다.")

    preserve_time_ms = bool(body.get("preserve_time_ms", False))
    if not preserve_time_ms:
        compute_timing_map(notes, base_bpm=base_bpm, offset_ms=offset_ms, bpm_changes=bpm_changes)

    preset = str(body.get("preset", "woodblock"))
    distinct_side = bool(body.get("distinct_side_trigger", True))
    metronome = bool(body.get("metronome_guide", False))
    music_gain = float(body.get("music_gain", 0.85))
    clap_gain = float(body.get("clap_gain", 1.15))
    scroll_speed = float(body.get("scroll_speed", 2.4))
    scroll_mode = str(body.get("scroll_mode", "cmod"))
    color_mode = str(body.get("color_mode", "subdivision"))
    show_soflan = bool(body.get("show_soflan", True))
    clap_offset_ms = max(-300.0, min(300.0, float(body.get("clap_offset_ms", 0.0))))

    custom_sample = None
    if preset == "custom" and STATE.get("custom_clap_path") and Path(STATE["custom_clap_path"]).exists():
        custom_sample = await asyncio.to_thread(load_custom_wav_sample, Path(STATE["custom_clap_path"]), SAMPLE_RATE)

    include_source_audio = bool(body.get("include_source_audio", True))
    src_media = Path(STATE["source_media_path"]) if STATE.get("source_media_path") else None
    if src_media is not None and not src_media.exists():
        src_media = None

    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw_title = str(body.get("song_title", "")).strip()
    safe_title = "".join(c for c in raw_title if c not in '\\/:*?"<>|').strip()
    safe_title = " ".join(safe_title.split())[:80]
    has_mode_tag = bool(safe_title and (f"_{mode}" in safe_title.upper() or f" {mode}" in safe_title.upper()))
    title_base = safe_title if has_mode_tag else (f"{safe_title}_{mode}" if safe_title else "")

    try:
        if export_type == "overlay":
            if src_media is None:
                raise HTTPException(status_code=400, detail="기존 영상 합성 모드를 쓰려면 먼저 플레이 영상을 불러와 주세요.")
            fname = f"{title_base}_overlay.mp4" if title_base else f"chart_overlay_{mode}_{stamp}.mp4"
            out_file = EXPORT_DIR / fname
            await asyncio.to_thread(
                export_overlay_video,
                source_video=src_media,
                out_mp4=out_file,
                notes=notes,
                base_bpm=base_bpm,
                offset_ms=offset_ms,
                preset=preset,
                distinct_side_trigger=distinct_side,
                metronome_guide=metronome,
                music_gain=music_gain,
                clap_gain=clap_gain,
                custom_sample=custom_sample,
                clap_offset_ms=clap_offset_ms,
            )
        elif export_type == "side_by_side":
            if src_media is None:
                raise HTTPException(status_code=400, detail="2분할 비교 영상을 만들려면 먼저 플레이 영상을 불러와 주세요.")
            fname = f"{title_base}_compare.mp4" if title_base else f"chart_compare_{mode}_{stamp}.mp4"
            out_file = EXPORT_DIR / fname
            await asyncio.to_thread(
                export_generated_or_sbs_video,
                out_mp4=out_file,
                notes=notes,
                mode=mode,
                base_bpm=base_bpm,
                offset_ms=offset_ms,
                source_media=src_media,
                side_by_side=True,
                scroll_speed=scroll_speed,
                scroll_mode=scroll_mode,
                color_mode=color_mode,
                preset=preset,
                distinct_side_trigger=distinct_side,
                metronome_guide=metronome,
                music_gain=music_gain,
                clap_gain=clap_gain,
                custom_sample=custom_sample,
                bpm_changes=bpm_changes,
                show_soflan=show_soflan,
                clap_offset_ms=clap_offset_ms,
            )
        elif export_type == "wav_only":
            fname = f"{title_base}.wav" if title_base else f"clap_{mode}_{stamp}.wav"
            out_file = EXPORT_DIR / fname
            base_audio = None
            eff_src = src_media if include_source_audio else None
            if eff_src is not None:
                base_audio, dur_sec = await asyncio.to_thread(extract_media_audio_pcm, eff_src)
            else:
                dur_sec = max((float(n.get("end_time_ms", n["time_ms"])) for n in notes), default=4000.0) / 1000.0 + 1.5
            clap_audio = await asyncio.to_thread(
                synthesize_clap_track,
                notes=notes,
                duration_sec=dur_sec,
                preset=preset,
                distinct_side_trigger=distinct_side,
                metronome_guide=metronome,
                base_bpm=base_bpm,
                offset_ms=offset_ms,
                custom_sample=custom_sample,
                clap_offset_ms=clap_offset_ms,
            )
            await asyncio.to_thread(
                write_mixed_wav,
                out_file,
                base_audio,
                clap_audio,
                music_gain=music_gain if music_gain > 0 else 0.0,
                clap_gain=clap_gain,
            )
        else:
            fname = f"{title_base}.mp4" if title_base else f"chart_{mode}_{stamp}.mp4"
            out_file = EXPORT_DIR / fname
            eff_src = src_media if include_source_audio else None
            await asyncio.to_thread(
                export_generated_or_sbs_video,
                out_mp4=out_file,
                notes=notes,
                mode=mode,
                base_bpm=base_bpm,
                offset_ms=offset_ms,
                source_media=eff_src,
                side_by_side=False,
                scroll_speed=scroll_speed,
                scroll_mode=scroll_mode,
                color_mode=color_mode,
                preset=preset,
                distinct_side_trigger=distinct_side,
                metronome_guide=metronome,
                music_gain=music_gain,
                clap_gain=clap_gain,
                custom_sample=custom_sample,
                bpm_changes=bpm_changes,
                show_soflan=show_soflan,
                clap_offset_ms=clap_offset_ms,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"내보내기 실패: {exc}") from exc

    elapsed = round(time.perf_counter() - t0, 2)
    size_mb = round(out_file.stat().st_size / (1024.0 * 1024.0), 2)
    return JSONResponse({
        "ok": True,
        "filename": out_file.name,
        "download_url": f"/exports/{urllib.parse.quote(out_file.name)}",
        "saved_path": str(out_file),
        "elapsed_sec": elapsed,
        "size_mb": size_mb,
    })


_LIB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _safe_lib_id(item_id: str) -> str:
    if not _LIB_ID_RE.match(item_id):
        raise HTTPException(status_code=400, detail="잘못된 보관함 항목 ID입니다.")
    return item_id


def _library_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    vid_file = data.get("video_file")
    has_video = bool(vid_file and (LIBRARY_DIR / vid_file).exists())
    plane_file = data.get("plane_png")
    has_plane = bool(plane_file and (LIBRARY_DIR / plane_file).exists())
    bpm_changes = data.get("bpm_changes") or []
    return {
        "id": data["id"],
        "title": data.get("title") or "제목 없음",
        "mode": data.get("mode", "4B"),
        "base_bpm": float(data.get("base_bpm", 160.0)),
        "total_measures": int(data.get("total_measures", 1)),
        "note_count": int(data.get("note_count", len(data.get("notes") or []))),
        "long_count": int(data.get("long_count", 0)),
        "soflan_count": len(bpm_changes),
        "has_video": has_video,
        "has_plane": has_plane,
        "plane_color_mode": data.get("plane_color_mode", "djmax"),
        "clap_offset_ms": float(data.get("clap_offset_ms", 0.0)),
        "saved_at": data.get("saved_at", ""),
        "saved_ts": float(data.get("saved_ts", 0.0)),
    }


@app.get("/api/library")
async def api_library_list() -> JSONResponse:
    items: List[Dict[str, Any]] = []
    for p in LIBRARY_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("id"):
                items.append(_library_summary(data))
        except Exception:
            continue
    items.sort(key=lambda x: -float(x.get("saved_ts", 0.0)))
    return JSONResponse({"ok": True, "items": items})


@app.post("/api/library/save")
async def api_library_save(request: Request) -> JSONResponse:
    body = await request.json()
    notes = body.get("notes") or []
    if not notes:
        raise HTTPException(status_code=400, detail="저장할 채보 노트가 없습니다.")

    mode = str(body.get("mode", "4B")).upper()
    if mode not in ("4B", "5B", "6B", "8B"):
        mode = "4B"
    raw_title = str(body.get("title", "")).strip()
    title = raw_title[:100] if raw_title else f"채보_{mode}_{time.strftime('%m%d_%H%M')}"
    existing_id = str(body.get("id") or "").strip()
    item_id = _safe_lib_id(existing_id) if existing_id else f"lib_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"

    base_bpm = float(body.get("base_bpm", 160.0))
    offset_ms = float(body.get("offset_ms", 0.0))
    bpm_changes = body.get("bpm_changes") or []
    total_measures = int(body.get("total_measures") or max((int(n.get("measure", 0)) + 1 for n in notes), default=1))
    plane_color_mode = str(body.get("plane_color_mode", "djmax"))
    if plane_color_mode not in ("djmax", "subdivision", "subdivision_simple"):
        plane_color_mode = "djmax"
    clap_offset_ms = max(-300.0, min(300.0, float(body.get("clap_offset_ms", 0.0))))
    is_video_chart = bool(body.get("is_video_chart", False))
    include_video = bool(body.get("include_video", True))
    meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}

    # Preserve existing linked video if overwriting an existing library item without a new workspace video
    prev_video_file = None
    json_path = LIBRARY_DIR / f"{item_id}.json"
    if json_path.exists():
        try:
            prev_data = json.loads(json_path.read_text(encoding="utf-8"))
            prev_video_file = prev_data.get("video_file")
        except Exception:
            pass

    video_file: Optional[str] = None
    src_media_str = STATE.get("source_media_path")
    if include_video and src_media_str and Path(src_media_str).exists():
        src_p = Path(src_media_str)
        ext = src_p.suffix.lower() or ".mp4"
        dest_vid = LIBRARY_DIR / f"{item_id}{ext}"
        try:
            if src_p.resolve() != dest_vid.resolve():
                if dest_vid.exists():
                    dest_vid.unlink()
                try:
                    # Instant zero-extra-space NTFS hardlink on same drive!
                    os.link(str(src_p), str(dest_vid))
                except OSError:
                    shutil.copy2(str(src_p), str(dest_vid))
            video_file = dest_vid.name
            if prev_video_file and prev_video_file != video_file:
                old_vid = LIBRARY_DIR / prev_video_file
                if old_vid.exists():
                    try:
                        old_vid.unlink(missing_ok=True)
                    except OSError:
                        pass
        except Exception:
            video_file = prev_video_file if (prev_video_file and (LIBRARY_DIR / prev_video_file).exists()) else None
    elif prev_video_file and (LIBRARY_DIR / prev_video_file).exists():
        video_file = prev_video_file

    # Render crisp flat plane-chart PNG directly into LIBRARY_DIR for instant reopen
    plane_png_name = f"{item_id}_plane.png"
    plane_png_path = LIBRARY_DIR / plane_png_name
    parsed_for_render = {
        "mode": mode,
        "base_bpm": base_bpm,
        "bpm_changes": bpm_changes,
        "total_measures": total_measures,
        "notes": notes,
    }
    cols_meta = await asyncio.to_thread(render_extracted_plane_chart_png, parsed_for_render, plane_png_path, 4, plane_color_mode)

    long_count = sum(1 for n in notes if n.get("kind") == "long")
    now_ts = time.time()
    payload: Dict[str, Any] = {
        "id": item_id,
        "title": title,
        "mode": mode,
        "base_bpm": base_bpm,
        "offset_ms": offset_ms,
        "bpm_changes": bpm_changes,
        "total_measures": total_measures,
        "is_video_chart": is_video_chart,
        "plane_color_mode": plane_color_mode,
        "clap_offset_ms": clap_offset_ms,
        "video_file": video_file,
        "plane_png": plane_png_name,
        "columns": cols_meta,
        "note_count": len(notes),
        "long_count": long_count,
        "meta": meta,
        "notes": notes,
        "saved_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(now_ts)),
        "saved_ts": now_ts,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return JSONResponse({"ok": True, "item": _library_summary(payload)})


@app.get("/api/library/{item_id}")
async def api_library_load(item_id: str) -> JSONResponse:
    safe_id = _safe_lib_id(item_id)
    json_path = LIBRARY_DIR / f"{safe_id}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="보관함에서 해당 채보를 찾을 수 없습니다.")
    data = json.loads(json_path.read_text(encoding="utf-8"))

    plane_png_name = data.get("plane_png")
    plane_chart_url = None
    if plane_png_name and (LIBRARY_DIR / plane_png_name).exists():
        STATE["chart_image_path"] = str(LIBRARY_DIR / plane_png_name)
        plane_chart_url = f"/library/{urllib.parse.quote(plane_png_name)}"

    vid_file = data.get("video_file")
    source_media_url = None
    if vid_file and (LIBRARY_DIR / vid_file).exists():
        STATE["source_media_path"] = str(LIBRARY_DIR / vid_file)
        source_media_url = f"/library/{urllib.parse.quote(vid_file)}"
    else:
        STATE["source_media_path"] = None

    notes = data.get("notes") or []
    subdiv_counts: Dict[str, int] = {}
    role_counts = {"main": 0, "side": 0, "trigger": 0, "long": 0}
    for n in notes:
        sk = str(n.get("subdivision", 16))
        subdiv_counts[sk] = subdiv_counts.get(sk, 0) + 1
        r = str(n.get("role", "main"))
        if r in role_counts:
            role_counts[r] += 1
        if n.get("kind") == "long":
            role_counts["long"] += 1

    parsed = {
        "mode": data.get("mode", "4B"),
        "base_bpm": float(data.get("base_bpm", 160.0)),
        "offset_ms": float(data.get("offset_ms", 0.0)),
        "bpm_changes": data.get("bpm_changes") or [],
        "direction": "top_to_bottom" if data.get("is_video_chart") else "bottom_to_top",
        "layout_style": "video_kymograph" if data.get("is_video_chart") else "dom_exact",
        "total_measures": int(data.get("total_measures", 1)),
        "columns": data.get("columns") or [],
        "notes": notes,
        "stats": {"total_notes": len(notes), "subdivisions": subdiv_counts, "roles": role_counts},
        "meta": data.get("meta") or {},
    }
    return JSONResponse({
        "ok": True,
        "item": _library_summary(data),
        "parsed": parsed,
        "plane_chart_url": plane_chart_url,
        "source_media_url": source_media_url,
    })


@app.patch("/api/library/{item_id}")
async def api_library_rename(item_id: str, request: Request) -> JSONResponse:
    safe_id = _safe_lib_id(item_id)
    json_path = LIBRARY_DIR / f"{safe_id}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="보관함 항목을 찾을 수 없습니다.")
    body = await request.json()
    new_title = str(body.get("title", "")).strip()[:100]
    if not new_title:
        raise HTTPException(status_code=400, detail="새 이름을 입력해 주세요.")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["title"] = new_title
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return JSONResponse({"ok": True, "item": _library_summary(data)})


@app.delete("/api/library/{item_id}")
async def api_library_delete(item_id: str) -> JSONResponse:
    safe_id = _safe_lib_id(item_id)
    json_path = LIBRARY_DIR / f"{safe_id}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="보관함 항목을 찾을 수 없습니다.")
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    for key in ("plane_png", "video_file"):
        fname = data.get(key)
        if fname:
            p = LIBRARY_DIR / fname
            if p.exists():
                p.unlink(missing_ok=True)
    json_path.unlink(missing_ok=True)
    return JSONResponse({"ok": True, "deleted_id": safe_id})


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/workspace", StaticFiles(directory=str(WORK_DIR)), name="workspace")
app.mount("/exports", StaticFiles(directory=str(EXPORT_DIR)), name="exports")
app.mount("/library", StaticFiles(directory=str(LIBRARY_DIR)), name="library")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
