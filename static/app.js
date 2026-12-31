/* DJMAX Plane-Chart Clap & Rhythm Workstation Client (Streamlined Edition)
   - Sample-accurate 48kHz WebAudio lookahead scheduler
   - Contextual panels: Video Sync appears ONLY when media is loaded; Manual CV appears ONLY on manual image paste
   - Boots into most recent library chart (or clean empty gear) without clutter */

(() => {
  "use strict";

  const SUBDIV_COLORS = {
    4: "#e25252",
    8: "#4890e4",
    12: "#9e6ce0",
    16: "#e8c438",
    24: "#de68ac",
    32: "#e88836",
    48: "#36c9b8",
    64: "#92e044",
    192: "#9aa2b0",
  };

  const SUBDIV_SIMPLE_COLORS = {
    4: "#e25252",
    8: "#4890e4",
    12: "#9e6ce0",
    16: "#e8c438",
    24: "#9e6ce0",
    32: "#9aa2b0",
    48: "#9e6ce0",
    64: "#9aa2b0",
    192: "#9aa2b0",
  };

  function getSubdivColor(subdiv, mode) {
    const pal = mode === "subdivision_simple" ? SUBDIV_SIMPLE_COLORS : SUBDIV_COLORS;
    return pal[subdiv] || "#9aa2b0";
  }

  const LANE_LAYOUTS = {
    "4B": [
      { id: "SL", role: "side", w: 34 },
      { id: "1", role: "main", w: 56 },
      { id: "2", role: "main", w: 56 },
      { id: "3", role: "main", w: 56 },
      { id: "4", role: "main", w: 56 },
      { id: "SR", role: "side", w: 34 },
    ],
    "5B": [
      { id: "SL", role: "side", w: 32 },
      { id: "1", role: "main", w: 48 },
      { id: "2", role: "main", w: 48 },
      { id: "3", role: "main", w: 50 },
      { id: "4", role: "main", w: 48 },
      { id: "5", role: "main", w: 48 },
      { id: "SR", role: "side", w: 32 },
    ],
    "6B": [
      { id: "SL", role: "side", w: 30 },
      { id: "1", role: "main", w: 44 },
      { id: "2", role: "main", w: 44 },
      { id: "3", role: "main", w: 44 },
      { id: "4", role: "main", w: 44 },
      { id: "5", role: "main", w: 44 },
      { id: "6", role: "main", w: 44 },
      { id: "SR", role: "side", w: 30 },
    ],
    "8B": [
      { id: "SL", role: "side", w: 26 },
      { id: "TL", role: "trigger", w: 32 },
      { id: "1", role: "main", w: 40 },
      { id: "2", role: "main", w: 40 },
      { id: "3", role: "main", w: 40 },
      { id: "4", role: "main", w: 40 },
      { id: "5", role: "main", w: 40 },
      { id: "6", role: "main", w: 40 },
      { id: "TR", role: "trigger", w: 32 },
      { id: "SR", role: "side", w: 26 },
    ],
  };

  function djmaxKeyColor(mode, lane) {
    if (lane === "TL" || lane === "TR") return "#e83a3e";
    if (lane === "SL" || lane === "SR") return "#34c6e2";
    const idx = parseInt(lane, 10);
    if (mode === "4B") return (idx === 1 || idx === 4) ? "#eceef4" : "#3a92eb";
    if (mode === "5B") {
      if (idx === 3) return "#f0ce3e";
      return (idx === 1 || idx === 5) ? "#eceef4" : "#3a92eb";
    }
    if (idx === 2 || idx === 5) return "#3a92eb";
    return "#eceef4";
  }

  function gcd(a, b) {
    a = Math.abs(a);
    b = Math.abs(b);
    while (b) {
      const t = b;
      b = a % b;
      a = t;
    }
    return a || 1;
  }

  function inferSubdivision(pos, tol = 0.0005) {
    const cands = tol > 0.004 ? [4, 8, 12, 16, 24, 32] : [4, 8, 12, 16, 24, 32, 48, 64];
    for (const d of cands) {
      const k = Math.round(pos * d);
      if (Math.abs(pos - k / d) < tol) {
        const g = gcd(k, d);
        const rd = d / g;
        if (rd <= 2) return 4;
        if (rd === 3 || rd === 6) return 12;
        return rd;
      }
    }
    return tol > 0.004 ? 32 : 64;
  }

  const state = {
    mode: "4B",
    difficulty: "SC",
    selectedSongTitle: "",
    selectedSongMeta: null,
    hasCatalogBpm: false,
    isManualCvChart: false,
    suggestItems: [],
    suggestIndex: -1,

    baseBpm: 170.0,
    offsetMs: 0.0,
    audioLatencyMs: 0.0,
    activeLibraryId: null,
    libraryItems: [],
    libFilterMode: "ALL",
    libSearchText: "",
    bpmChanges: [],
    expandedRamps: new Set(),
    notes: [],
    columnsOverlay: [],
    totalMeasures: 8,

    hasSourceMedia: false,
    isVideoChart: false,
    isExporting: false,
    extractReqId: 0,
    videoMeta: null,
    videoRoi: null,
    showVideoRoi: true,
    isPlaying: false,
    playbackRate: 1.0,
    playStartCtxTime: 0,
    playStartSongMs: 0,
    currentSongMs: 0,
    durationMs: 16000,

    loopEnabled: false,
    loopStartMeasure: 1,
    loopEndMeasure: 4,

    scrollSpeed: 2.4,
    scrollMode: "cmod",
    colorMode: "subdivision",
    showSoflan: true,
    editMode: false,
    editSnap: 16,
    activeTab: "chart",

    chartImg: null,
    imgZoom: 1.0,
    imgPanX: 0,
    imgPanY: 0,
    showOverlay: true,

    audioCtx: null,
    clapBuffers: {},
    activePreset: "woodblock",
    distinctSide: true,
    metronome: false,
    musicGain: 0.85,
    clapGain: 1.15,
    nextNoteIdx: 0,
    nextMetroIdx: 0,
    schedulerTimer: null,
    chartGeom: null,
  };

  const el = {
    modeBtns: document.querySelectorAll("#modeSelector .seg-btn"),
    inputExportTitle: document.getElementById("inputExportTitle"),
    btnOpenGuide: document.getElementById("btnOpenGuide"),
    guideModal: document.getElementById("guideModal"),
    btnCloseGuide: document.getElementById("btnCloseGuide"),

    btnOpenLibrary: document.getElementById("btnOpenLibrary"),
    lblLibCount: document.getElementById("lblLibCount"),
    btnSaveToLibrary: document.getElementById("btnSaveToLibrary"),
    libraryModal: document.getElementById("libraryModal"),
    btnCloseLibrary: document.getElementById("btnCloseLibrary"),
    btnLibSaveNow: document.getElementById("btnLibSaveNow"),
    inputLibSearch: document.getElementById("inputLibSearch"),
    libModeFilterBtns: document.querySelectorAll("#libModeFilter .seg-btn"),
    libListWrap: document.getElementById("libListWrap"),

    inputGameplayVideo: document.getElementById("inputGameplayVideo"),
    inputChartImage: document.getElementById("inputChartImage"),

    btnExpOverlay: document.getElementById("btnExpOverlay"),
    btnExpPlanePng: document.getElementById("btnExpPlanePng"),
    btnSaveJson: document.getElementById("btnSaveJson"),
    exportBtns: document.querySelectorAll("[data-export]"),

    selClapPreset: document.getElementById("selClapPreset"),
    rowCustomWav: document.getElementById("rowCustomWav"),
    inputCustomWav: document.getElementById("inputCustomWav"),
    lblCustomWav: document.getElementById("lblCustomWav"),
    btnTestClap: document.getElementById("btnTestClap"),
    chkDistinctSide: document.getElementById("chkDistinctSide"),
    chkMetronome: document.getElementById("chkMetronome"),
    rngClapVol: document.getElementById("rngClapVol"),
    lblClapVol: document.getElementById("lblClapVol"),
    rowVideoVol: document.getElementById("rowVideoVol"),
    rngVideoVol: document.getElementById("rngVideoVol"),
    lblVideoVol: document.getElementById("lblVideoVol"),
    rngClapSync: document.getElementById("rngClapSync"),
    lblClapSync: document.getElementById("lblClapSync"),
    btnSyncMinus: document.getElementById("btnSyncMinus"),
    btnSyncPlus: document.getElementById("btnSyncPlus"),

    numBpm: document.getElementById("numBpm"),
    btnToggleSoflan: document.getElementById("btnToggleSoflan"),
    soflanWrap: document.getElementById("soflanWrap"),
    btnAddBpmChange: document.getElementById("btnAddBpmChange"),
    btnAddBpmRamp: document.getElementById("btnAddBpmRamp"),
    bpmChangeList: document.getElementById("bpmChangeList"),

    secManualCv: document.getElementById("secManualCv"),
    btnToggleManualCv: document.getElementById("btnToggleManualCv"),
    manualCvBody: document.getElementById("manualCvBody"),
    selLayoutStyle: document.getElementById("selLayoutStyle"),
    selDirection: document.getElementById("selDirection"),
    selMaxSubdiv: document.getElementById("selMaxSubdiv"),
    numColCount: document.getElementById("numColCount"),
    numMeasPerCol: document.getElementById("numMeasPerCol"),
    btnReparse: document.getElementById("btnReparse"),

    lblTotalNotes: document.getElementById("lblTotalNotes"),
    subdivStatsGrid: document.getElementById("subdivStatsGrid"),

    tabBtnVideo: document.getElementById("tabBtnVideo"),
    tabBtnImage: document.getElementById("tabBtnImage"),
    tabBtns: document.querySelectorAll(".view-tabs .tab-btn"),
    selColorMode: document.getElementById("selColorMode"),
    numScrollSpeed: document.getElementById("numScrollSpeed"),
    selScrollMode: document.getElementById("selScrollMode"),
    chkShowSoflan: document.getElementById("chkShowSoflan"),
    chkEditMode: document.getElementById("chkEditMode"),
    ctrlEditSnap: document.getElementById("ctrlEditSnap"),
    selEditSnap: document.getElementById("selEditSnap"),

    exportNotice: document.getElementById("exportNotice"),
    exportNoticeText: document.getElementById("exportNoticeText"),
    exportDownloadLink: document.getElementById("exportDownloadLink"),
    btnCloseNotice: document.getElementById("btnCloseNotice"),

    stagePanes: document.getElementById("stagePanes"),
    paneVideo: document.getElementById("paneVideo"),
    paneChart: document.getElementById("paneChart"),
    paneImage: document.getElementById("paneImage"),
    lblVideoInfo: document.getElementById("lblVideoInfo"),
    btnVidMarkStart: document.getElementById("btnVidMarkStart"),
    numVidStartSec: document.getElementById("numVidStartSec"),
    numVidEndSec: document.getElementById("numVidEndSec"),
    btnVidMarkEnd: document.getElementById("btnVidMarkEnd"),
    chkVidQuantize: document.getElementById("chkVidQuantize"),
    chkVidDetectSide: document.getElementById("chkVidDetectSide"),
    chkVidShowRoi: document.getElementById("chkVidShowRoi"),
    btnAutoDetectRoi: document.getElementById("btnAutoDetectRoi"),
    btnExtractFromVideo: document.getElementById("btnExtractFromVideo"),
    videoPlayer: document.getElementById("videoPlayer"),
    videoOverlayCanvas: document.getElementById("videoOverlayCanvas"),

    chartCanvas: document.getElementById("chartCanvas"),
    imageCanvas: document.getElementById("imageCanvas"),
    lblImageInfo: document.getElementById("lblImageInfo"),
    chkShowOverlay: document.getElementById("chkShowOverlay"),
    btnImgJumpPlayhead: document.getElementById("btnImgJumpPlayhead"),
    btnImgFit: document.getElementById("btnImgFit"),
    btnImg100: document.getElementById("btnImg100"),

    timelineCanvas: document.getElementById("timelineCanvas"),
    btnStop: document.getElementById("btnStop"),
    btnPrevMeas: document.getElementById("btnPrevMeas"),
    btnPlayPause: document.getElementById("btnPlayPause"),
    btnNextMeas: document.getElementById("btnNextMeas"),
    roTime: document.getElementById("roTime"),
    roMeasure: document.getElementById("roMeasure"),
    roBpm: document.getElementById("roBpm"),

    btnSetLoopA: document.getElementById("btnSetLoopA"),
    btnSetLoopB: document.getElementById("btnSetLoopB"),
    numLoopA: document.getElementById("numLoopA"),
    numLoopB: document.getElementById("numLoopB"),
    btnToggleLoop: document.getElementById("btnToggleLoop"),
    speedBtns: document.querySelectorAll("#speedSelector .seg-btn"),
    statusLeft: document.getElementById("statusLeft"),
  };

  function setStatus(msg) {
    el.statusLeft.textContent = msg;
  }

  async function readJsonSafe(res, fallbackMsg = "서버 응답을 처리할 수 없습니다.") {
    const raw = await res.text();
    try {
      return raw ? JSON.parse(raw) : {};
    } catch (_) {
      return { detail: raw.trim().slice(0, 240) || `${fallbackMsg} (HTTP ${res.status})` };
    }
  }

  function setExportButtonsDisabled(disabled) {
    el.exportBtns.forEach((btn) => { btn.disabled = disabled; });
    if (el.btnExpPlanePng) el.btnExpPlanePng.disabled = disabled;
  }

  function syncContextualPanels() {
    el.secManualCv.hidden = !state.isManualCvChart;
    el.tabBtnVideo.hidden = !state.hasSourceMedia;
    el.btnExpOverlay.hidden = !state.hasSourceMedia;
    el.rowVideoVol.hidden = !state.hasSourceMedia;
  }

  function switchTab(tab) {
    if (tab === "video" && !state.hasSourceMedia) tab = "chart";
    if (tab !== "image" && tab !== "video") tab = "chart";
    state.activeTab = tab;
    el.tabBtns.forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    el.stagePanes.dataset.activeTab = tab;
    el.paneVideo.hidden = tab !== "video";
    el.paneChart.hidden = tab !== "chart";
    el.paneImage.hidden = tab !== "image";
    if (tab === "image") setTimeout(fitImageViewport, 20);
  }

  function buildTimingSegments() {
    const base = Math.max(1, Number(state.baseBpm) || 160);
    const raw = [{
      measure: 0,
      bpm: base,
      isBridge: false,
      isRampStep: false,
      rampId: null,
      rampStartMeasure: null,
      rampFromBpm: null,
    }];
    const sorted = [...state.bpmChanges].sort((a, b) => a.measure - b.measure);
    for (const ch of sorted) {
      const m = Math.max(0, Number(ch.measure) || 0);
      const b = Math.max(1, Number(ch.bpm) || base);
      const entry = {
        measure: m,
        bpm: b,
        isBridge: Boolean(ch.is_bridge),
        isRampStep: Boolean(ch.is_ramp_step),
        rampId: ch.ramp_id ?? null,
        rampStartMeasure: ch.ramp_start_measure ?? null,
        rampFromBpm: ch.ramp_from_bpm ?? null,
      };
      if (m <= raw[raw.length - 1].measure + 1e-9) raw[raw.length - 1] = { ...raw[raw.length - 1], ...entry, measure: raw[raw.length - 1].measure };
      else raw.push(entry);
    }
    let curMs = state.hasSourceMedia ? (Number(state.offsetMs) || 0) : 600;
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      if (i > 0) {
        const prev = out[i - 1];
        curMs = prev.startMs + (raw[i].measure - prev.measure) * (60000 / prev.bpm) * 4;
      }
      const dispBpm = (i > 0 && raw[i].isBridge) ? out[i - 1].displayBpm : raw[i].bpm;
      out.push({ ...raw[i], startMs: curMs, displayBpm: dispBpm, pchip: null });
    }

    // Attach Fritsch-Carlson monotone cubic Hermite (PCHIP) tangents across each gradual ramp
    // so XMOD scrolling and live BPM readout glide smoothly (C1) without discrete staircase jerks!
    for (let i = 0; i < out.length; ) {
      const rid = out[i].rampId;
      if (rid != null && out[i].isRampStep) {
        let j = i;
        while (j + 1 < out.length && out[j + 1].rampId === rid) j++;
        let jPc = i;
        while (jPc < j && out[jPc].isRampStep && !out[jPc].isBridge) jPc++;
        if (jPc - i >= 2 && out[j].rampStartMeasure != null) {
          const K = jPc - i;
          const hs = [];
          const secs = [];
          let ok = true;
          for (let k = 0; k < K; k++) {
            const hk = out[i + k + 1].startMs - out[i + k].startMs;
            const dmk = out[i + k + 1].measure - out[i + k].measure;
            if (hk <= 1e-3 || dmk <= 1e-9) { ok = false; break; }
            hs.push(hk);
            secs.push(dmk / hk);
          }
          if (ok) {
            const fromB = Number(out[j].rampFromBpm ?? out[Math.max(0, i - 1)].displayBpm);
            const toB = (jPc === j) ? Number(out[j].bpm) : Number(out[jPc - 1].bpm);
            const vs = new Array(K + 1);
            vs[0] = Math.max(0.65 * secs[0], Math.min(1.5 * secs[0], fromB / 240000));
            vs[K] = Math.max(0.65 * secs[K - 1], Math.min(1.5 * secs[K - 1], toB / 240000));
            for (let k = 1; k < K; k++) {
              vs[k] = 2.0 / (1.0 / secs[k - 1] + 1.0 / secs[k]);
            }
            for (let k = 0; k < K; k++) {
              out[i + k].pchip = {
                h: hs[k],
                m0: out[i + k].measure,
                m1: out[i + k + 1].measure,
                v0: vs[k],
                v1: vs[k + 1],
              };
            }
          }
        }
        i = j + 1;
      } else {
        i++;
      }
    }
    return out;
  }

  function measurePosToMs(mFloat, segs = null) {
    const s = segs || buildTimingSegments();
    let chosen = s[0];
    for (const item of s) {
      if (mFloat >= item.measure - 1e-9) chosen = item;
      else break;
    }
    if (chosen.pchip) {
      const { h, m0, m1, v0, v1 } = chosen.pchip;
      if (mFloat <= m0 + 1e-12) return chosen.startMs;
      if (mFloat >= m1 - 1e-12) return chosen.startMs + h;
      let u = Math.max(0, Math.min(1, (mFloat - m0) / Math.max(1e-9, m1 - m0)));
      let lo = 0, hi = 1;
      for (let it = 0; it < 8; it++) {
        const u2 = u * u, u3 = u2 * u;
        const val = (2 * u3 - 3 * u2 + 1) * m0 + (u3 - 2 * u2 + u) * h * v0 + (-2 * u3 + 3 * u2) * m1 + (u3 - u2) * h * v1;
        const err = val - mFloat;
        if (Math.abs(err) < 1e-9) break;
        if (err < 0) lo = u; else hi = u;
        const deriv = (6 * u2 - 6 * u) * m0 + (3 * u2 - 4 * u + 1) * h * v0 + (-6 * u2 + 6 * u) * m1 + (3 * u2 - 2 * u) * h * v1;
        if (deriv > 1e-9) {
          const un = u - err / deriv;
          u = (un > lo && un < hi) ? un : 0.5 * (lo + hi);
        } else {
          u = 0.5 * (lo + hi);
        }
      }
      return chosen.startMs + u * h;
    }
    return chosen.startMs + (mFloat - chosen.measure) * (60000 / chosen.bpm) * 4;
  }

  function msToMeasurePos(ms, segs = null) {
    const s = segs || buildTimingSegments();
    let chosen = s[0];
    for (const item of s) {
      if (ms >= item.startMs - 1e-6) chosen = item;
      else break;
    }
    if (chosen.pchip) {
      const { h, m0, m1, v0, v1 } = chosen.pchip;
      const u = Math.max(0, Math.min(1, (ms - chosen.startMs) / h));
      const u2 = u * u, u3 = u2 * u;
      const mFloat = (2 * u3 - 3 * u2 + 1) * m0 + (u3 - 2 * u2 + u) * h * v0 + (-2 * u3 + 3 * u2) * m1 + (u3 - u2) * h * v1;
      const dmDt = ((6 * u2 - 6 * u) * m0 + (3 * u2 - 4 * u + 1) * h * v0 + (-6 * u2 + 6 * u) * m1 + (3 * u2 - 2 * u) * h * v1) / h;
      const smoothBpm = Math.max(1, dmDt * 240000);
      return { measureFloat: mFloat, bpm: smoothBpm, displayBpm: smoothBpm };
    }
    const msPerMeas = (60000 / chosen.bpm) * 4;
    return {
      measureFloat: chosen.measure + (ms - chosen.startMs) / msPerMeas,
      bpm: chosen.bpm,
      displayBpm: chosen.displayBpm,
    };
  }

  function recomputeAllNoteTimings(remapVideoGrid = false) {
    const segs = buildTimingSegments();
    if (!state.isVideoChart) {
      for (const n of state.notes) {
        const mStart = n.measure + n.pos;
        n.time_ms = measurePosToMs(mStart, segs);
        n.end_time_ms = n.duration > 0 ? measurePosToMs(mStart + n.duration, segs) : n.time_ms;
        if (!n.subdivision) n.subdivision = inferSubdivision(n.pos);
      }
    } else if (remapVideoGrid) {
      // Preserve exact sub-millisecond video timestamps; remap measure/pos/subdivision using full SOFLAN segments!
      for (const n of state.notes) {
        const mAbs = Math.max(0, msToMeasurePos(n.time_ms, segs).measureFloat);
        n.measure = Math.floor(mAbs + 1e-7);
        n.pos = Math.max(0, mAbs - n.measure);
        if (n.kind === "long" && n.end_time_ms > n.time_ms) {
          const mEnd = Math.max(mAbs, msToMeasurePos(n.end_time_ms, segs).measureFloat);
          n.duration = Math.max(0, mEnd - mAbs);
        } else {
          n.duration = 0;
        }
        n.subdivision = inferSubdivision(n.pos, 0.014);
      }
    }
    state.notes.sort((a, b) => a.time_ms - b.time_ms || String(a.lane).localeCompare(String(b.lane)));
    state.notes.forEach((n, idx) => { n.id = idx; });
    if (state.isVideoChart && remapVideoGrid && state.notes.length > 0) {
      let maxM = 1;
      for (const n of state.notes) {
        const endM = Math.ceil((n.measure || 0) + (n.pos || 0) + (n.duration || 0) - 1e-4);
        if (endM > maxM) maxM = endM;
      }
      state.totalMeasures = Math.max(1, maxM);
    }

    const maxNoteMs = state.notes.reduce((acc, n) => Math.max(acc, n.end_time_ms || n.time_ms), 4000);
    const measEndMs = measurePosToMs(Math.max(1, state.totalMeasures), segs);
    const vidMs = (state.hasSourceMedia && Number.isFinite(el.videoPlayer.duration))
      ? el.videoPlayer.duration * 1000
      : 0;
    state.durationMs = Math.max(3000, maxNoteMs + 1500, measEndMs + 800, vidMs);
    updateStatsPanel();
    resetSchedulerCursor(getCurrentSongMs());
  }

  function updateStatsPanel() {
    el.lblTotalNotes.textContent = `${state.notes.length.toLocaleString()} notes`;
    const visSoflanCount = state.bpmChanges.filter((b) => !b.is_bridge && !b.is_ramp_step).length;
    el.btnToggleSoflan.textContent = visSoflanCount > 0
      ? `변속 ${visSoflanCount}구간`
      : "변속 추가";

    const counts = { 4: 0, 8: 0, 12: 0, 16: 0, 24: 0, 32: 0, 48: 0, 64: 0, 192: 0 };
    const otherDiag = { real: 0, physics: 0, uncertain: 0 };
    let sideCnt = 0;
    let trigCnt = 0;
    let longCnt = 0;
    for (const n of state.notes) {
      const d = n.subdivision || 16;
      if (Object.prototype.hasOwnProperty.call(counts, d)) {
        counts[d]++;
      } else {
        counts[192]++;
      }
      if (![4, 8, 12, 16, 24, 32, 48, 64].includes(d)) {
        const rsn = n.other_reason || "uncertain";
        if (Object.prototype.hasOwnProperty.call(otherDiag, rsn)) otherDiag[rsn]++;
        else otherDiag.uncertain++;
      }
      if (n.role === "side") sideCnt++;
      if (n.role === "trigger") trigCnt++;
      if (n.kind === "long") longCnt++;
    }

    const rows = [
      { key: "sub:4", label: "1/4 정박", c: getSubdivColor(4, state.colorMode), v: counts[4] },
      { key: "sub:8", label: "1/8 엇박", c: getSubdivColor(8, state.colorMode), v: counts[8] },
      { key: "sub:12", label: "1/12 3연음", c: getSubdivColor(12, state.colorMode), v: counts[12] },
      { key: "sub:16", label: "1/16 16비트", c: getSubdivColor(16, state.colorMode), v: counts[16] },
      { key: "sub:24", label: "1/24 6연음", c: getSubdivColor(24, state.colorMode), v: counts[24] },
      { key: "sub:32", label: "1/32 32비트", c: getSubdivColor(32, state.colorMode), v: counts[32] },
      { key: "sub:48", label: "1/48 12연음", c: getSubdivColor(48, state.colorMode), v: counts[48] },
      { key: "sub:64", label: "1/64 64비트", c: getSubdivColor(64, state.colorMode), v: counts[64] },
      { key: "sub:192", label: "기타 (1/64 외)", c: getSubdivColor(192, state.colorMode), v: counts[192] },
      { key: "kind:long", label: "롱노트", style: "background:transparent;border:1.5px solid #9aa2b0;box-sizing:border-box", v: longCnt },
      { key: "role:special", label: state.mode === "8B" ? "사이드/트리거" : "사이드 트랙", c: state.mode === "8B" ? "#e83a3e" : "#34c6e2", v: sideCnt + trigCnt },
    ];

    let diagHtml = "";
    if (counts[192] > 0) {
      const pills = [];
      if (otherDiag.real > 0) {
        pills.push(`<button type="button" class="diag-pill diag-real" data-stat-key="other:real" data-stat-label="실제 비정박 의심" title="클릭: 실제 1즈레/스윙/192틱 의심 노트로 이동 (Shift+클릭: 이전)">실제 비정박 <b>${otherDiag.real}</b></button>`);
      }
      if (otherDiag.physics > 0) {
        pills.push(`<button type="button" class="diag-pill diag-physics" data-stat-key="other:physics" data-stat-label="변속·캡처 오차 의심" title="클릭: 변속 램프·경계·캡처 지터 의심 노트로 이동 (Shift+클릭: 이전)">변속·오차 의심 <b>${otherDiag.physics}</b></button>`);
      }
      if (otherDiag.uncertain > 0) {
        pills.push(`<button type="button" class="diag-pill diag-unc" data-stat-key="other:uncertain" data-stat-label="기타 확인 필요" title="클릭: 경계 확인이 필요한 기타 노트로 이동 (Shift+클릭: 이전)">확인 필요 <b>${otherDiag.uncertain}</b></button>`);
      }
      if (pills.length > 0) {
        diagHtml = `<div class="other-diag-row"><span class="other-diag-label">기타 추정</span><div class="other-diag-pills">${pills.join("")}</div></div>`;
      }
    }

    el.subdivStatsGrid.innerHTML = rows.map((r) => `
      <button type="button" class="stat-cell${r.v > 0 ? " stat-clickable" : ""}" data-stat-key="${r.key}" data-stat-label="${r.label}" ${r.v > 0 ? 'title="클릭: 다음 해당 노트로 이동 (Shift+클릭: 이전)"' : "disabled"}>
        <span class="stat-tag"><span class="swatch" style="${r.style || `background:${r.c}`}"></span>${r.label}</span>
        <span class="mono">${r.v}</span>
      </button>
    `).join("") + diagHtml;
  }

  function jumpToStatCategory(statKey, label, reverse = false) {
    if (!state.notes.length || !statKey) return;
    const matchFn = (n) => {
      if (statKey === "kind:long") return n.kind === "long";
      if (statKey === "role:special") return n.role === "side" || n.role === "trigger";
      if (statKey.startsWith("other:")) {
        const d = n.subdivision || 16;
        if ([4, 8, 12, 16, 24, 32, 48, 64].includes(d)) return false;
        const rsn = n.other_reason || "uncertain";
        return rsn === statKey.slice(6);
      }
      if (statKey.startsWith("sub:")) {
        const target = Number(statKey.slice(4));
        const d = n.subdivision || 16;
        if (target === 192) return ![4, 8, 12, 16, 24, 32, 48, 64].includes(d);
        return d === target;
      }
      return false;
    };
    const targets = [];
    for (const n of state.notes) {
      if (!matchFn(n)) continue;
      if (!targets.length || Math.abs(n.time_ms - targets[targets.length - 1].time_ms) >= 6) {
        targets.push(n);
      }
    }
    if (!targets.length) return;
    const curMs = getCurrentSongMs();
    let idx = 0;
    if (reverse) {
      idx = targets.length - 1;
      for (let i = targets.length - 1; i >= 0; i--) {
        if (targets[i].time_ms < curMs - 15) {
          idx = i;
          break;
        }
      }
    } else {
      idx = 0;
      for (let i = 0; i < targets.length; i++) {
        if (targets[i].time_ms > curMs + 15) {
          idx = i;
          break;
        }
      }
    }
    const chosen = targets[idx];
    seekToMs(chosen.time_ms, false);
    if (state.activeTab === "image") {
      centerImageOnPlayhead();
    }
    const mNum = (chosen.measure || 0) + 1;
    const detailStr = chosen.other_detail ? ` · ${chosen.other_detail}` : "";
    setStatus(`[${label}] ${idx + 1}/${targets.length} — M${String(mNum).padStart(3, "0")} (${(chosen.time_ms / 1000).toFixed(2)}s)${detailStr} · 클릭: 다음 / Shift+클릭: 이전`);
  }

  // WebAudio Engine
  async function ensureAudioContext() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new Ctx({ latencyHint: "interactive", sampleRate: 48000 });
    }
    if (state.audioCtx.state === "suspended") await state.audioCtx.resume();
    await preloadClapBuffers();
  }

  async function loadClapBuffer(preset, force = false) {
    if (!force && state.clapBuffers[preset]) return state.clapBuffers[preset];
    if (!state.audioCtx) return null;
    const res = await fetch(`/api/clap-sample/${preset}?t=${Date.now()}`);
    const arr = await res.arrayBuffer();
    const audioBuf = await state.audioCtx.decodeAudioData(arr);
    state.clapBuffers[preset] = audioBuf;
    return audioBuf;
  }

  async function preloadClapBuffers() {
    await Promise.all(["woodblock", "clap", "rimshot", "click"].map((p) => loadClapBuffer(p)));
  }

  function fireClapSample(whenCtxSec, role, lane, isChord = false, isMetronome = false, isDownbeat = false) {
    if (!state.audioCtx) return;
    let buf = state.clapBuffers[state.activePreset] || state.clapBuffers.woodblock;
    let gainVal = state.clapGain * (isChord ? 1.12 : 1.0);
    let panVal = 0;

    if (isMetronome) {
      buf = state.clapBuffers.click;
      gainVal = state.clapGain * (isDownbeat ? 0.45 : 0.28);
    } else if (state.distinctSide && (role === "side" || role === "trigger")) {
      const alt = state.activePreset === "rimshot" ? "clap" : "rimshot";
      buf = state.clapBuffers[alt] || buf;
      if (lane === "SL" || lane === "TL") panVal = -0.28;
      if (lane === "SR" || lane === "TR") panVal = 0.28;
    }
    if (!buf || gainVal <= 0.001) return;

    const src = state.audioCtx.createBufferSource();
    src.buffer = buf;
    if (isMetronome && !isDownbeat) src.playbackRate.value = 0.76;

    const gainNode = state.audioCtx.createGain();
    gainNode.gain.value = Math.min(2.5, gainVal);

    if (panVal !== 0 && state.audioCtx.createStereoPanner) {
      const panner = state.audioCtx.createStereoPanner();
      panner.pan.value = panVal;
      src.connect(panner);
      panner.connect(gainNode);
    } else {
      src.connect(gainNode);
    }
    gainNode.connect(state.audioCtx.destination);
    src.start(Math.max(state.audioCtx.currentTime, whenCtxSec));
  }

  function getCurrentSongMs() {
    if (!state.isPlaying) return state.currentSongMs;
    if (state.hasSourceMedia && !el.videoPlayer.paused) {
      return el.videoPlayer.currentTime * 1000;
    }
    const elapsedWallSec = state.audioCtx.currentTime - state.playStartCtxTime;
    return state.playStartSongMs + elapsedWallSec * 1000 * state.playbackRate;
  }

  function resetSchedulerCursor(songMs) {
    const lat = state.audioLatencyMs || 0;
    let i = 0;
    while (i < state.notes.length && (state.notes[i].time_ms + lat) < songMs - 2.0) i++;
    state.nextNoteIdx = i;
    const segs = buildTimingSegments();
    const curBeatFloat = msToMeasurePos(songMs - lat - 2.0, segs).measureFloat * 4.0;
    state.nextMetroIdx = Math.max(0, Math.ceil(curBeatFloat));
  }

  function applyClapSyncMs(val, persist = true) {
    const clamped = Math.max(-150, Math.min(150, Math.round(Number(val) || 0)));
    state.audioLatencyMs = clamped;
    if (el.rngClapSync) el.rngClapSync.value = String(clamped);
    if (el.lblClapSync) {
      el.lblClapSync.textContent = clamped > 0 ? `+${clamped}ms` : `${clamped}ms`;
      el.lblClapSync.classList.toggle("nonzero", clamped !== 0);
    }
    if (persist) {
      try { localStorage.setItem("djmax_clap_sync_ms", String(clamped)); } catch (_) {}
    }
    if (state.isPlaying) resetSchedulerCursor(getCurrentSongMs());
  }

  function schedulerTick() {
    if (!state.isPlaying || !state.audioCtx) return;
    const nowCtx = state.audioCtx.currentTime;
    const curSongMs = getCurrentSongMs();
    state.currentSongMs = curSongMs;

    if (state.loopEnabled) {
      const segs = buildTimingSegments();
      const loopStartMs = Math.max(0, measurePosToMs(Math.max(0, state.loopStartMeasure - 1), segs));
      const loopEndMs = measurePosToMs(Math.max(state.loopStartMeasure, state.loopEndMeasure), segs);
      if (curSongMs >= loopEndMs) {
        seekToMs(loopStartMs, true);
        return;
      }
    } else if (curSongMs >= state.durationMs) {
      pausePlayback();
      seekToFirstNotePreview();
      return;
    }

    const lookaheadWallSec = 0.095;
    const lat = state.audioLatencyMs || 0;
    const horizonSongMs = curSongMs + lookaheadWallSec * 1000 * state.playbackRate - lat;

    while (state.nextNoteIdx < state.notes.length) {
      const first = state.notes[state.nextNoteIdx];
      if (first.time_ms > horizonSongMs) break;

      const tHit = first.time_ms;
      const chordGroup = [first];
      state.nextNoteIdx++;
      while (
        state.nextNoteIdx < state.notes.length &&
        Math.abs(state.notes[state.nextNoteIdx].time_ms - tHit) <= 1.8
      ) {
        chordGroup.push(state.notes[state.nextNoteIdx]);
        state.nextNoteIdx++;
      }

      const deltaSongMs = (tHit + lat) - curSongMs;
      const fireCtxTime = nowCtx + (deltaSongMs / 1000) / state.playbackRate;
      if (fireCtxTime >= nowCtx - 0.025) {
        const hasMain = chordGroup.some((g) => g.role === "main");
        const special = chordGroup.find((g) => g.role === "side" || g.role === "trigger");
        if (state.distinctSide && special) {
          fireClapSample(fireCtxTime, special.role, special.lane, chordGroup.length > 1);
          if (hasMain) fireClapSample(fireCtxTime, "main", "1", false);
        } else {
          fireClapSample(fireCtxTime, first.role, first.lane, chordGroup.length > 1);
        }
      }
    }

    if (state.metronome) {
      const segsMetro = buildTimingSegments();
      let guard = 0;
      while (guard++ < 64) {
        const btMs = measurePosToMs(state.nextMetroIdx * 0.25, segsMetro);
        if (btMs > horizonSongMs) break;
        const deltaSongMs = (btMs + lat) - curSongMs;
        const fireCtxTime = nowCtx + (deltaSongMs / 1000) / state.playbackRate;
        if (btMs >= 0 && fireCtxTime >= nowCtx - 0.02) {
          fireClapSample(fireCtxTime, "main", "1", false, true, state.nextMetroIdx % 4 === 0);
        }
        state.nextMetroIdx++;
      }
    }
  }

  async function startPlayback() {
    await ensureAudioContext();
    if (state.currentSongMs >= state.durationMs - 50) state.currentSongMs = 0;
    if (state.loopEnabled) {
      const loopStartMs = Math.max(0, measurePosToMs(Math.max(0, state.loopStartMeasure - 1)));
      const loopEndMs = measurePosToMs(Math.max(state.loopStartMeasure, state.loopEndMeasure));
      if (state.currentSongMs < loopStartMs - 10 || state.currentSongMs >= loopEndMs - 10) {
        state.currentSongMs = loopStartMs;
      }
    }

    state.playStartSongMs = state.currentSongMs;
    state.playStartCtxTime = state.audioCtx.currentTime;
    resetSchedulerCursor(state.currentSongMs);

    if (state.hasSourceMedia) {
      el.videoPlayer.playbackRate = state.playbackRate;
      el.videoPlayer.preservesPitch = true;
      el.videoPlayer.volume = Math.min(1.0, state.musicGain);
      el.videoPlayer.currentTime = Math.max(0, state.currentSongMs / 1000);
      try { await el.videoPlayer.play(); } catch (_) {}
    }

    state.isPlaying = true;
    el.btnPlayPause.textContent = "일시정지";
    el.btnPlayPause.classList.add("playing");

    if (state.schedulerTimer) clearInterval(state.schedulerTimer);
    state.schedulerTimer = setInterval(schedulerTick, 22);
    schedulerTick();
  }

  function pausePlayback() {
    if (state.isPlaying) state.currentSongMs = getCurrentSongMs();
    state.isPlaying = false;
    if (state.schedulerTimer) {
      clearInterval(state.schedulerTimer);
      state.schedulerTimer = null;
    }
    if (state.hasSourceMedia && !el.videoPlayer.paused) el.videoPlayer.pause();
    el.btnPlayPause.textContent = "재생";
    el.btnPlayPause.classList.remove("playing");
  }

  function seekToMs(targetMs, keepPlaying = state.isPlaying) {
    const clamped = Math.max(0, Math.min(state.durationMs, targetMs));
    state.currentSongMs = clamped;
    state.playStartSongMs = clamped;
    if (state.audioCtx) state.playStartCtxTime = state.audioCtx.currentTime;
    if (state.hasSourceMedia) el.videoPlayer.currentTime = clamped / 1000;
    resetSchedulerCursor(clamped);
    if (!keepPlaying && state.isPlaying) pausePlayback();
  }

  function seekToFirstNotePreview() {
    if (!state.hasSourceMedia && state.notes.length > 0) {
      const firstMs = state.notes[0].time_ms || 0;
      seekToMs(firstMs > 1800 ? Math.max(0, firstMs - 1100) : 0, false);
    } else {
      seekToMs(0, false);
    }
  }

  // Canvas Rendering: Falling-Note Gear
  function renderChartCanvas(tMs) {
    const cvs = el.chartCanvas;
    const dpr = window.devicePixelRatio || 1;
    const rect = cvs.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (cvs.width !== cw || cvs.height !== ch) {
      cvs.width = cw;
      cvs.height = ch;
    }

    const ctx = cvs.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    ctx.fillStyle = "#111215";
    ctx.fillRect(0, 0, W, H);

    const lanes = LANE_LAYOUTS[state.mode] || LANE_LAYOUTS["4B"];
    const baseGearW = lanes.reduce((s, l) => s + l.w, 0);
    const scaleX = Math.min(1.35, Math.max(0.75, (W - 180) / baseGearW));
    const gearW = Math.round(baseGearW * scaleX);
    const gx0 = Math.max(54, Math.round((W - gearW) / 2 - 44));
    const judgeY = Math.round(H * 0.85);
    const pxPerMs = 0.34 * state.scrollSpeed;

    const laneBounds = [];
    let curX = gx0;
    for (const ln of lanes) {
      const lw = Math.round(ln.w * scaleX);
      laneBounds.push({ id: ln.id, role: ln.role, x0: curX, x1: curX + lw });
      curX += lw;
    }
    state.chartGeom = { gx0, gx1: curX, judgeY, pxPerMs, laneBounds, W, H };

    ctx.fillStyle = "#0b0c0e";
    ctx.fillRect(gx0, 0, curX - gx0, H);

    for (const lb of laneBounds) {
      if (lb.role === "trigger") {
        ctx.fillStyle = "#150e10";
        ctx.fillRect(lb.x0, 0, lb.x1 - lb.x0, judgeY);
      } else if (lb.role === "side") {
        ctx.fillStyle = "#0d1315";
        ctx.fillRect(lb.x0, 0, lb.x1 - lb.x0, judgeY);
      }
      ctx.strokeStyle = "#22252b";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lb.x0 + 0.5, 0);
      ctx.lineTo(lb.x0 + 0.5, H);
      ctx.stroke();

      ctx.fillStyle = lb.role === "trigger" ? "#c95a5d" : (lb.role === "side" ? "#55a8ba" : "#8b919e");
      ctx.font = "600 11px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText(lb.id, (lb.x0 + lb.x1) / 2, judgeY + 20);
    }

    ctx.strokeStyle = "#565c68";
    ctx.beginPath();
    ctx.moveTo(gx0 + 0.5, 0);
    ctx.lineTo(gx0 + 0.5, H);
    ctx.moveTo(curX + 0.5, 0);
    ctx.lineTo(curX + 0.5, H);
    ctx.stroke();

    const segs = buildTimingSegments();
    const isXmod = state.scrollMode === "xmod";
    const curPosInfo = msToMeasurePos(tMs, segs);
    const baseMeasMs = (60000 / Math.max(1, state.baseBpm)) * 4;
    const pxPerMeasure = baseMeasMs * pxPerMs;
    const posToY = (mFloat, msVal) => isXmod
      ? (judgeY - (mFloat - curPosInfo.measureFloat) * pxPerMeasure)
      : (judgeY - (msVal - tMs) * pxPerMs);

    const visibleAheadMs = judgeY / pxPerMs;
    const visibleBehindMs = (H - judgeY) / pxPerMs;
    const mMin = isXmod
      ? Math.max(0, Math.floor(curPosInfo.measureFloat - (H - judgeY) / pxPerMeasure))
      : Math.max(0, Math.floor(msToMeasurePos(tMs - visibleBehindMs, segs).measureFloat));
    const mMax = isXmod
      ? Math.min(state.totalMeasures + 4, Math.ceil(curPosInfo.measureFloat + judgeY / pxPerMeasure))
      : Math.min(state.totalMeasures + 4, Math.ceil(msToMeasurePos(tMs + visibleAheadMs, segs).measureFloat));

    ctx.textAlign = "right";
    ctx.font = "11px Consolas, monospace";
    const gridSteps = state.editMode ? Math.max(16, state.editSnap || 16) : 16;

    for (let m = mMin; m <= mMax; m++) {
      for (let s = 0; s < gridSteps; s++) {
        const mf = m + s / gridSteps;
        const st = isXmod ? 0 : measurePosToMs(mf, segs);
        const sy = posToY(mf, st);
        if (sy < -4 || sy > H) continue;

        if (s === 0) {
          ctx.strokeStyle = "#8d94a3";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(gx0, Math.round(sy) + 0.5);
          ctx.lineTo(curX, Math.round(sy) + 0.5);
          ctx.stroke();
          ctx.fillStyle = "#969dab";
          ctx.fillText(`M${String(m + 1).padStart(3, "0")}`, gx0 - 8, sy + 3);
        } else if ((s * 4) % gridSteps === 0) {
          ctx.strokeStyle = "#3a3e47";
          ctx.beginPath();
          ctx.moveTo(gx0, Math.round(sy) + 0.5);
          ctx.lineTo(curX, Math.round(sy) + 0.5);
          ctx.stroke();
        } else if ((s * 8) % gridSteps === 0) {
          ctx.strokeStyle = "#23262c";
          ctx.beginPath();
          ctx.moveTo(gx0, Math.round(sy) + 0.5);
          ctx.lineTo(curX, Math.round(sy) + 0.5);
          ctx.stroke();
        }
      }
    }

    if (state.loopEnabled) {
      const mA = state.loopStartMeasure - 1;
      const mB = state.loopEndMeasure;
      const yA = posToY(mA, measurePosToMs(mA, segs));
      const yB = posToY(mB, measurePosToMs(mB, segs));
      ctx.fillStyle = "rgba(212, 148, 42, 0.05)";
      const topY = Math.max(0, Math.min(yA, yB));
      const botY = Math.min(H, Math.max(yA, yB));
      if (botY > topY) ctx.fillRect(gx0, topY, curX - gx0, botY - topY);
    }

    // Draw SOFLAN (BPM change) horizontal lines, gradual ramp bands & BPM badges on the chart gear
    if (state.showSoflan && state.bpmChanges && state.bpmChanges.length > 0) {
      const hasRightHud = (W - (curX + 18)) >= 104;
      const hudClearY = hasRightHud
        ? (state.colorMode === "subdivision" ? 298 : (state.colorMode === "subdivision_simple" ? 222 : 84))
        : 0;
      const fmtBpm = (v) => (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : Number(v).toFixed(1));
      ctx.font = "600 10px Consolas, monospace";

      for (const bc of state.bpmChanges) {
        if (bc.is_bridge || bc.is_ramp_step) continue;
        const bMs = isXmod ? 0 : measurePosToMs(bc.measure, segs);
        const by = posToY(bc.measure, bMs);
        const isRamp = bc.ramp_start_measure != null && Number(bc.ramp_start_measure) < Number(bc.measure) - 1e-4;

        if (isRamp) {
          const rStart = Number(bc.ramp_start_measure);
          const fromBpm = Number(bc.ramp_from_bpm ?? state.baseBpm);
          const toBpm = Number(bc.bpm);
          const rStartMs = isXmod ? 0 : measurePosToMs(rStart, segs);
          const yStart = posToY(rStart, rStartMs);
          const topY = Math.min(by, yStart);
          const botY = Math.max(by, yStart);
          if (botY < -14 || topY > H + 14) continue;

          const isAccel = toBpm >= fromBpm;
          const strokeCol = isAccel ? "#22c997" : "#4da6ff";
          const txtCol = isAccel ? "#66f2c7" : "#8ac8ff";
          const badgeBg = isAccel ? "#0c1d18" : "#0d1824";
          const ct = Math.max(0, topY);
          const cb = Math.min(H, botY);

          if (cb > ct) {
            const grad = ctx.createLinearGradient(0, yStart, 0, by);
            grad.addColorStop(0, isAccel ? "rgba(34, 201, 151, 0.05)" : "rgba(77, 166, 255, 0.05)");
            grad.addColorStop(1, isAccel ? "rgba(34, 201, 151, 0.17)" : "rgba(77, 166, 255, 0.17)");
            ctx.fillStyle = grad;
            ctx.fillRect(gx0, ct, curX - gx0, cb - ct);
            ctx.fillStyle = strokeCol;
            ctx.fillRect(gx0, ct, 3, cb - ct);
          }

          // Dashed start boundary line
          if (yStart >= -12 && yStart <= H + 12) {
            const rys = Math.round(yStart) + 0.5;
            ctx.save();
            ctx.strokeStyle = strokeCol;
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(gx0 - 3, rys);
            ctx.lineTo(curX + 3, rys);
            ctx.stroke();
            ctx.restore();
          }

          // Solid arrival boundary line
          if (by >= -12 && by <= H + 12) {
            const ry = Math.round(by) + 0.5;
            ctx.strokeStyle = strokeCol;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(gx0 - 4, ry);
            ctx.lineTo(curX + 4, ry);
            ctx.stroke();
          }

          const dirLabel = isAccel ? "가속" : "감속";
          const bpmTxt = `BPM ${fmtBpm(fromBpm)}→${fmtBpm(toBpm)} ${dirLabel}`;
          const tw = ctx.measureText(bpmTxt).width + 10;
          const badgeY = (by >= 14 && by <= H - 14) ? by : Math.max(14, Math.min(H - 14, ct + 12));
          const canPlaceRight = (curX + 8 + tw <= W - 4) && !(hasRightHud && badgeY <= hudClearY);
          const bx = canPlaceRight ? (curX + 6) : Math.max(gx0 + 6, curX - tw - 4);
          ctx.fillStyle = badgeBg;
          ctx.fillRect(bx, badgeY - 9, tw, 16);
          ctx.strokeStyle = strokeCol;
          ctx.lineWidth = 1;
          ctx.strokeRect(bx + 0.5, badgeY - 8.5, tw - 1, 15);
          ctx.fillStyle = txtCol;
          ctx.textAlign = "left";
          ctx.fillText(bpmTxt, bx + 5, badgeY + 2.5);
          continue;
        }

        if (by < -12 || by > H + 12) continue;
        const ry = Math.round(by) + 0.5;
        ctx.strokeStyle = "#2ec26b";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(gx0 - 4, ry);
        ctx.lineTo(curX + 4, ry);
        ctx.stroke();

        const bpmTxt = `BPM ${fmtBpm(bc.bpm)}`;
        const tw = ctx.measureText(bpmTxt).width + 10;
        const canPlaceRight = (curX + 8 + tw <= W - 4) && !(hasRightHud && by <= hudClearY);
        const bx = canPlaceRight ? (curX + 6) : Math.max(gx0 + 4, curX - tw - 4);
        ctx.fillStyle = "#0e1712";
        ctx.fillRect(bx, by - 9, tw, 16);
        ctx.strokeStyle = "#2ec26b";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 0.5, by - 8.5, tw - 1, 15);
        ctx.fillStyle = "#5ee696";
        ctx.textAlign = "left";
        ctx.fillText(bpmTxt, bx + 5, by + 2.5);
      }
      ctx.lineWidth = 1;
    }

    ctx.strokeStyle = "#d4942a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(gx0 - 5, judgeY);
    ctx.lineTo(curX + 5, judgeY);
    ctx.stroke();

    const laneMap = {};
    for (const lb of laneBounds) laneMap[lb.id] = lb;
    const noteH = 8;
    const activeSubs = [];

    for (const n of state.notes) {
      const nt = n.time_ms;
      const et = n.end_time_ms || nt;
      const nmStart = (n.measure || 0) + (n.pos || 0);
      const nmEnd = nmStart + (n.duration || 0);
      if (isXmod) {
        if (nmEnd < mMin - 0.5 || nmStart > mMax + 0.5) continue;
      } else {
        if (et < tMs - visibleBehindMs - 40 || nt > tMs + visibleAheadMs + 40) continue;
      }
      const lb = laneMap[n.lane];
      if (!lb) continue;

      const yHead = posToY(nmStart, nt);
      const col = (state.colorMode === "subdivision" || state.colorMode === "subdivision_simple")
        ? getSubdivColor(n.subdivision, state.colorMode)
        : djmaxKeyColor(state.mode, n.lane);

      if (n.kind === "long" && et > nt + 1) {
        const yTail = posToY(nmEnd, et);
        const drawHead = state.isPlaying ? Math.min(judgeY, yHead) : yHead;
        if (drawHead > yTail) {
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.42;
          ctx.fillRect(lb.x0 + 3, yTail, lb.x1 - lb.x0 - 6, drawHead - yTail);
          ctx.globalAlpha = 1.0;
          ctx.fillRect(lb.x0 + 2, yTail, lb.x1 - lb.x0 - 4, 3);
        }
      }

      if (!state.isPlaying || nt >= tMs - 30) {
        ctx.fillStyle = col;
        ctx.fillRect(lb.x0 + 2, yHead - noteH, lb.x1 - lb.x0 - 4, noteH);
      }

      if (tMs - nt >= -6 && tMs - nt <= 60) {
        activeSubs.push(n.subdivision || 4);
        const a = 1 - Math.max(0, tMs - nt) / 60;
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.45 + 0.5 * a;
        ctx.fillRect(lb.x0 + 1, judgeY - 4, lb.x1 - lb.x0 - 2, 8);
        ctx.globalAlpha = 1.0;
      }
    }

    const hudX = curX + 18;
    if (W - hudX >= 104) {
      const isSoflanActive = Math.abs(curPosInfo.bpm - state.baseBpm) > 0.05;
      ctx.textAlign = "left";
      ctx.font = "600 11px Consolas, monospace";
      ctx.fillStyle = "#cfd4de";
      const titleTag = `${state.mode} GEAR`;
      ctx.fillText(titleTag, hudX, 24);

      const curBpmStr = Number.isInteger(curPosInfo.bpm)
        ? `${curPosInfo.bpm} BPM`
        : `${curPosInfo.bpm.toFixed(1)} BPM`;
      ctx.fillStyle = isSoflanActive ? "#5ee696" : "#8f96a4";
      ctx.fillText(curBpmStr, hudX, 40);

      if (activeSubs.length > 0) {
        const finest = Math.max(...activeSubs);
        const sc = getSubdivColor(finest, state.colorMode);
        ctx.fillStyle = "#1c1f25";
        ctx.fillRect(hudX, 48, 92, 22);
        ctx.fillStyle = sc;
        ctx.fillRect(hudX, 48, 3, 22);
        ctx.fillText(finest >= 192 ? "기타 BEAT" : `1/${finest} BEAT`, hudX + 9, 63);
      }

      if (state.colorMode === "subdivision" || state.colorMode === "subdivision_simple") {
        ctx.font = "11px Pretendard, Malgun Gothic, sans-serif";
        ctx.fillStyle = "#7a808c";
        ctx.fillText("박자 색상 기준", hudX, 94);
        const items = state.colorMode === "subdivision_simple"
          ? [
              [4, "1/4 정박"],
              [8, "1/8 엇박"],
              [16, "1/16"],
              [12, "3연음 (12/24/48)"],
              [192, "고속·즈레 (32+)"],
            ]
          : [
              [4, "1/4 정박"],
              [8, "1/8 엇박"],
              [12, "1/12 3연음"],
              [16, "1/16"],
              [24, "1/24 6연음"],
              [32, "1/32"],
              [48, "1/48 12연음"],
              [64, "1/64"],
              [192, "기타 (그 외)"],
            ];
        items.forEach(([d, txt], i) => {
          const ry = 110 + i * 19;
          ctx.fillStyle = getSubdivColor(d, state.colorMode);
          ctx.fillRect(hudX, ry - 8, 10, 8);
          ctx.fillStyle = "#adb3bf";
          ctx.fillText(txt, hudX + 16, ry);
        });
      }
    }

    ctx.restore();
  }

  function measureFloatToImagePos(mFloat) {
    const cols = state.columnsOverlay || [];
    if (!cols.length) return null;
    for (let ci = 0; ci < cols.length; ci++) {
      const col = cols[ci];
      const [x0, y0, x1, y1] = col.box;
      if (col.bars && col.bars.length > 0) {
        const firstU = col.bars[0].start_u;
        const lastBar = col.bars[col.bars.length - 1];
        const endU = lastBar.start_u + lastBar.len_u;
        if (mFloat >= firstU - 1e-4 && mFloat <= endU + 1e-4) {
          for (const b of col.bars) {
            if (mFloat >= b.start_u - 1e-4 && mFloat <= b.start_u + b.len_u + 1e-4) {
              const frac = Math.max(0, Math.min(1, (mFloat - b.start_u) / Math.max(1e-5, b.len_u)));
              return { col, x0, x1, y0, y1, y: b.yb - frac * (b.yb - b.yt) };
            }
          }
          return { col, x0, x1, y0, y1, y: lastBar.yt };
        }
      } else {
        const sm = col.start_measure || 0;
        const mc = Math.max(1, col.measure_count || 1);
        if (mFloat >= sm - 1e-4 && mFloat <= sm + mc + 1e-4) {
          const frac = Math.max(0, Math.min(1, (mFloat - sm) / mc));
          return { col, x0, x1, y0, y1, y: y1 - frac * (y1 - y0) };
        }
      }
    }
    return null;
  }

  function imagePosToMeasureFloat(ix, iy) {
    const cols = state.columnsOverlay || [];
    for (const col of cols) {
      const [x0, y0, x1, y1] = col.box;
      if (ix < x0 - 12 || ix > x1 + 12 || iy < y0 - 12 || iy > y1 + 12) continue;
      if (col.bars && col.bars.length > 0) {
        for (const b of col.bars) {
          if (iy >= b.yt - 4 && iy <= b.yb + 4) {
            const frac = Math.max(0, Math.min(1, (b.yb - iy) / Math.max(1, b.yb - b.yt)));
            return b.start_u + frac * b.len_u;
          }
        }
        const firstB = col.bars[0];
        const lastB = col.bars[col.bars.length - 1];
        return iy < lastB.yt ? (lastB.start_u + lastB.len_u) : firstB.start_u;
      } else {
        const sm = col.start_measure || 0;
        const mc = Math.max(1, col.measure_count || 1);
        const frac = Math.max(0, Math.min(1, (y1 - iy) / Math.max(1, y1 - y0)));
        return sm + frac * mc;
      }
    }
    return null;
  }

  function centerImageOnPlayhead() {
    if (!state.chartImg) return;
    const rect = el.imageCanvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const segs = buildTimingSegments();
    const mp = msToMeasurePos(getCurrentSongMs(), segs);
    const pos = measureFloatToImagePos(mp.measureFloat);
    if (!pos) return;
    const cx = 0.5 * (pos.x0 + pos.x1);
    const cy = pos.y;
    const targetZoom = Math.max(state.imgZoom, Math.min(1.0, (rect.height * 0.72) / Math.max(200, pos.y1 - pos.y0)));
    state.imgZoom = targetZoom;
    state.imgPanX = rect.width * 0.5 - cx * targetZoom;
    state.imgPanY = rect.height * 0.55 - cy * targetZoom;
  }

  function renderImageOverlayCanvas(tMs = null) {
    if (state.activeTab !== "image") return;
    const cvs = el.imageCanvas;
    const dpr = window.devicePixelRatio || 1;
    const rect = cvs.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (cvs.width !== cw || cvs.height !== ch) {
      cvs.width = cw;
      cvs.height = ch;
    }

    const ctx = cvs.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#0c0d0f";
    ctx.fillRect(0, 0, rect.width, rect.height);

    if (!state.chartImg) {
      ctx.fillStyle = "#666c77";
      ctx.font = "12px Pretendard, Malgun Gothic, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("불러온 평면 채보 이미지가 없습니다.", rect.width / 2, rect.height / 2);
      ctx.restore();
      return;
    }

    ctx.translate(state.imgPanX, state.imgPanY);
    ctx.scale(state.imgZoom, state.imgZoom);
    ctx.imageSmoothingEnabled = state.imgZoom < 1.5;
    ctx.drawImage(state.chartImg, 0, 0);

    const inv = 1 / state.imgZoom;

    if (state.showOverlay) {
      for (const col of state.columnsOverlay) {
        const [x0, y0, x1, y1] = col.box;
        ctx.strokeStyle = "rgba(212, 148, 42, 0.65)";
        ctx.lineWidth = 1.2 * inv;
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

        const mls = col.measure_lines || [];
        ctx.strokeStyle = "rgba(90, 230, 135, 0.7)";
        for (let i = 0; i < mls.length; i++) {
          const my = mls[i];
          ctx.beginPath();
          ctx.moveTo(x0, my);
          ctx.lineTo(x1, my);
          ctx.stroke();
        }
      }

      for (const n of state.notes) {
        if (n.img_x == null || n.img_y == null) continue;
        ctx.strokeStyle = getSubdivColor(n.subdivision, state.colorMode);
        ctx.lineWidth = 1.4 * inv;
        const r = Math.max(2.5 * inv, 2.2);
        ctx.beginPath();
        ctx.arc(n.img_x, n.img_y, r, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Always draw live playhead indicator on the plane chart image
    const curMs = tMs != null ? tMs : getCurrentSongMs();
    const segs = buildTimingSegments();
    const mp = msToMeasurePos(curMs, segs);
    const playPos = measureFloatToImagePos(mp.measureFloat);
    if (playPos) {
      const { x0, x1, y0, y1, y } = playPos;
      // Active column subtle highlight
      ctx.fillStyle = "rgba(240, 178, 74, 0.08)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = "rgba(240, 178, 74, 0.75)";
      ctx.lineWidth = 2 * inv;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

      // Bright amber horizontal playhead bar
      const padX = 14 * inv;
      ctx.strokeStyle = "#f0b24a";
      ctx.lineWidth = 3 * inv;
      ctx.beginPath();
      ctx.moveTo(x0 - padX, y);
      ctx.lineTo(x1 + padX, y);
      ctx.stroke();

      // Left pointer triangle
      const tri = 6 * inv;
      ctx.fillStyle = "#f0b24a";
      ctx.beginPath();
      ctx.moveTo(x0 - padX, y - tri);
      ctx.lineTo(x0 - padX + tri * 1.4, y);
      ctx.lineTo(x0 - padX, y + tri);
      ctx.closePath();
      ctx.fill();

      // Screen-space readable measure badge
      ctx.save();
      ctx.translate(x1 + padX + 4 * inv, y);
      ctx.scale(inv, inv);
      const mLabel = `M${String(Math.max(1, Math.floor(mp.measureFloat) + 1)).padStart(3, "0")}`;
      ctx.font = "700 11px Consolas, monospace";
      const bw = ctx.measureText(mLabel).width + 10;
      ctx.fillStyle = "#1b1408";
      ctx.fillRect(0, -9, bw, 18);
      ctx.strokeStyle = "#f0b24a";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(0.5, -8.5, bw - 1, 17);
      ctx.fillStyle = "#ffd07a";
      ctx.textAlign = "left";
      ctx.fillText(mLabel, 5, 4);
      ctx.restore();
    }

    ctx.restore();
  }

  function renderTimelineCanvas(tMs) {
    const cvs = el.timelineCanvas;
    const dpr = window.devicePixelRatio || 1;
    const rect = cvs.getBoundingClientRect();
    if (rect.width < 10) return;

    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (cvs.width !== cw || cvs.height !== ch) {
      cvs.width = cw;
      cvs.height = ch;
    }

    const ctx = cvs.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    ctx.fillStyle = "#111316";
    ctx.fillRect(0, 0, W, H);

    const dur = Math.max(1000, state.durationMs);
    const totalM = Math.max(1, state.totalMeasures);
    const segs = buildTimingSegments();

    const mCounts = new Array(totalM + 2).fill(0);
    for (const n of state.notes) {
      if (n.measure >= 0 && n.measure < mCounts.length) mCounts[n.measure]++;
    }
    const maxCnt = Math.max(4, ...mCounts);

    for (let m = 0; m < totalM; m++) {
      const ms0 = measurePosToMs(m, segs);
      const ms1 = measurePosToMs(m + 1, segs);
      const x0 = (ms0 / dur) * W;
      const x1 = (ms1 / dur) * W;
      const barH = Math.round((mCounts[m] / maxCnt) * (H - 10));
      if (barH > 0) {
        ctx.fillStyle = "#2b3340";
        ctx.fillRect(x0 + 0.5, H - barH - 2, Math.max(1, x1 - x0 - 1), barH);
      }
      if (m % 4 === 0) {
        ctx.strokeStyle = "#262a32";
        ctx.beginPath();
        ctx.moveTo(Math.round(x0) + 0.5, 0);
        ctx.lineTo(Math.round(x0) + 0.5, H);
        ctx.stroke();
      }
    }

    if (state.bpmChanges && state.bpmChanges.length > 0) {
      for (const bc of state.bpmChanges) {
        if (bc.is_bridge || bc.is_ramp_step) continue;
        const bx = (measurePosToMs(bc.measure, segs) / dur) * W;
        if (bc.ramp_start_measure != null && Number(bc.ramp_start_measure) < Number(bc.measure) - 1e-4) {
          const bx0 = (measurePosToMs(Number(bc.ramp_start_measure), segs) / dur) * W;
          if (bx < 0 || bx0 > W) continue;
          const isAccel = Number(bc.bpm) >= Number(bc.ramp_from_bpm ?? state.baseBpm);
          const rx0 = Math.max(0, bx0);
          const rx1 = Math.min(W, bx);
          ctx.fillStyle = isAccel ? "rgba(34, 201, 151, 0.22)" : "rgba(77, 166, 255, 0.22)";
          ctx.fillRect(rx0, 0, Math.max(2, rx1 - rx0), H);
          ctx.fillStyle = isAccel ? "#22c997" : "#4da6ff";
          ctx.fillRect(rx0, 0, Math.max(2, rx1 - rx0), 3);
          continue;
        }
        if (bx < 0 || bx > W) continue;
        ctx.strokeStyle = "#2ec26b";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(bx) + 0.5, 0);
        ctx.lineTo(Math.round(bx) + 0.5, H);
        ctx.stroke();
        ctx.fillStyle = "#2ec26b";
        ctx.fillRect(Math.round(bx) - 2, 0, 5, 3);
      }
    }

    if (state.loopEnabled) {
      const lx0 = (Math.max(0, measurePosToMs(state.loopStartMeasure - 1, segs)) / dur) * W;
      const lx1 = (measurePosToMs(state.loopEndMeasure, segs) / dur) * W;
      ctx.fillStyle = "rgba(212, 148, 42, 0.18)";
      ctx.fillRect(lx0, 0, Math.max(2, lx1 - lx0), H);
      ctx.strokeStyle = "#d4942a";
      ctx.strokeRect(lx0 + 0.5, 0.5, Math.max(2, lx1 - lx0), H - 1);
    }

    const px = Math.max(0, Math.min(W, (tMs / dur) * W));
    ctx.strokeStyle = "#f0b24a";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();
    ctx.restore();
  }

  function updateTransportReadout(tMs) {
    const totalSec = Math.max(0, tMs / 1000);
    const mins = Math.floor(totalSec / 60);
    const secs = (totalSec % 60).toFixed(3).padStart(6, "0");
    el.roTime.textContent = `${String(mins).padStart(2, "0")}:${secs}`;

    const mp = msToMeasurePos(tMs);
    const mIdx = Math.max(1, Math.floor(mp.measureFloat) + 1);
    const beatIdx = Math.min(4, Math.max(1, Math.floor(((mp.measureFloat % 1) + 1) % 1 * 4) + 1));
    el.roMeasure.textContent = `M${String(mIdx).padStart(3, "0")} : ${beatIdx}/4`;
    el.roBpm.textContent = `${(mp.displayBpm ?? mp.bpm).toFixed(1)} BPM`;
  }

  function getVideoDisplayRect() {
    const cvs = el.videoOverlayCanvas;
    const rect = cvs.getBoundingClientRect();
    const vw = (state.videoMeta && state.videoMeta.width) || el.videoPlayer.videoWidth || 1920;
    const vh = (state.videoMeta && state.videoMeta.height) || el.videoPlayer.videoHeight || 1080;
    const scale = Math.min(rect.width / vw, rect.height / vh);
    const dw = vw * scale;
    const dh = vh * scale;
    const ox = (rect.width - dw) * 0.5;
    const oy = (rect.height - dh) * 0.5;
    return { rect, vw, vh, scale, ox, oy, dw, dh };
  }

  function renderVideoOverlayCanvas(tMs) {
    if (state.activeTab !== "video" || !state.hasSourceMedia) return;
    const cvs = el.videoOverlayCanvas;
    const dpr = window.devicePixelRatio || 1;
    const { rect, vw, vh, scale, ox, oy } = getVideoDisplayRect();
    if (rect.width < 10 || rect.height < 10) return;

    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (cvs.width !== cw || cvs.height !== ch) {
      cvs.width = cw;
      cvs.height = ch;
    }
    const ctx = cvs.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!state.videoRoi || !state.showVideoRoi) {
      ctx.restore();
      return;
    }

    const r = state.videoRoi;
    const sx0 = ox + r.x0 * scale;
    const sx1 = ox + r.x1 * scale;
    const sy0 = oy + r.y0 * scale;
    const syJ = oy + r.y_judge * scale;
    const sw = sx1 - sx0;
    const sh = syJ - sy0;

    // Subtle dim outside ROI? Keep clean crisp border only so gameplay stays 100% clear
    ctx.strokeStyle = "#f0b24a";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(sx0 + 0.5, sy0 + 0.5, sw, sh);

    // Main lane dividers (4B:4, 5B:5, 6B/8B:6)
    const mainCnt = state.mode === "4B" ? 4 : (state.mode === "5B" ? 5 : 6);
    const lw = sw / mainCnt;
    ctx.font = "600 11px Consolas, monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < mainCnt; i++) {
      const lx = sx0 + i * lw;
      if (i > 0) {
        ctx.strokeStyle = "rgba(240, 178, 74, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(lx) + 0.5, sy0);
        ctx.lineTo(Math.round(lx) + 0.5, syJ);
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(18, 19, 22, 0.78)";
      ctx.fillRect(lx + lw * 0.5 - 10, sy0 + 4, 20, 15);
      ctx.fillStyle = "#ffd07a";
      ctx.fillText(String(i + 1), lx + lw * 0.5, sy0 + 15);
    }

    // Bright judgment line bar + label
    ctx.strokeStyle = "#3ae37d";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(sx0 - 12, syJ);
    ctx.lineTo(sx1 + 12, syJ);
    ctx.stroke();

    ctx.fillStyle = "#0e1712";
    ctx.fillRect(sx1 + 14, syJ - 9, 46, 18);
    ctx.strokeStyle = "#3ae37d";
    ctx.lineWidth = 1;
    ctx.strokeRect(sx1 + 14.5, syJ - 8.5, 45, 17);
    ctx.fillStyle = "#62f09b";
    ctx.textAlign = "left";
    ctx.fillText("판정선", sx1 + 19, syJ + 4);

    // Live extracted-note hit flashes right on the video's judgment line!
    if (state.notes && state.notes.length > 0) {
      for (const n of state.notes) {
        const dt = tMs - n.time_ms;
        if (dt < -12 || dt > 65) continue;
        const a = Math.max(0, 1 - Math.abs(dt) / 65);
        const col = getSubdivColor(n.subdivision, state.colorMode);
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.35 + 0.55 * a;
        if (n.role === "side" || n.role === "trigger") {
          const hx = n.lane === "SL" || n.lane === "TL" ? sx0 : sx0 + sw * 0.5;
          ctx.fillRect(hx + 2, syJ - 6, sw * 0.5 - 4, 12);
        } else {
          const li = Number(n.lane) - 1;
          if (li >= 0 && li < mainCnt) {
            ctx.fillRect(sx0 + li * lw + 2, syJ - 5, lw - 4, 10);
          }
        }
        ctx.globalAlpha = 1.0;
      }
    }

    ctx.restore();
  }

  function animationLoop() {
    const tMs = getCurrentSongMs();
    if (state.isPlaying) state.currentSongMs = tMs;
    renderVideoOverlayCanvas(tMs);
    renderChartCanvas(tMs);
    renderImageOverlayCanvas(tMs);
    renderTimelineCanvas(tMs);
    updateTransportReadout(tMs);
    requestAnimationFrame(animationLoop);
  }

  async function applyParsedChart(parsed) {
    state.mode = parsed.mode || state.mode;
    el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));

    state.isVideoChart = parsed.layout_style === "video_kymograph";
    state.isManualCvChart = parsed.layout_style !== "dom_exact" && parsed.layout_style !== "json_loaded" && !state.isVideoChart;
    state.baseBpm = Number(parsed.base_bpm) || state.baseBpm;
    if (parsed.offset_ms != null) {
      state.offsetMs = Number(parsed.offset_ms) || 0;
    }
    state.bpmChanges = parsed.bpm_changes || [];
    state.expandedRamps.clear();
    state.totalMeasures = Math.max(1, Number(parsed.total_measures) || 8);
    state.columnsOverlay = parsed.columns || [];
    state.notes = parsed.notes || [];

    el.numBpm.value = state.baseBpm;
    renderSoflanList();
    syncContextualPanels();
    recomputeAllNoteTimings();
  }

  async function reparseCurrentImage() {
    if (!state.chartImg) return;
    setStatus("수동 이미지 분석 중...");
    try {
      const payload = {
        mode: state.mode,
        base_bpm: Number(el.numBpm.value) || 160,
        offset_ms: 600,
        bpm_changes: state.bpmChanges,
        layout_style: el.selLayoutStyle.value,
        direction: el.selDirection.value,
        max_subdivision: Number(el.selMaxSubdiv.value) || 48,
        forced_col_count: el.numColCount.value ? Number(el.numColCount.value) : null,
        measures_per_column: el.numMeasPerCol.value ? Number(el.numMeasPerCol.value) : null,
        sensitivity: 1.0,
      };
      const res = await fetch("/api/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "분석 실패");
      await applyParsedChart(data.parsed);
      const m = data.parsed.meta || {};
      const bpmNote = m.auto_bpm_detected
        ? ` · BPM ${data.parsed.base_bpm}${m.auto_bpm_changes_count > 0 ? ` (변속 ${m.auto_bpm_changes_count}구간 자동 인식)` : " 자동 인식"}`
        : (m.auto_bpm_changes_count > 0 ? ` · 변속 ${m.auto_bpm_changes_count}구간 자동 인식` : "");
      setStatus(`이미지 분석 완료 — ${data.parsed.total_measures}마디, 노트 ${data.parsed.notes.length}개 검출${bpmNote}`);
    } catch (err) {
      setStatus(`오류: ${err.message}`);
    }
  }

  function loadChartImageElement(url, keepView = false) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const hadSameSize = keepView && state.chartImg
          && state.chartImg.naturalWidth === img.naturalWidth
          && state.chartImg.naturalHeight === img.naturalHeight;
        state.chartImg = img;
        if (!hadSameSize) fitImageViewport();
        el.lblImageInfo.textContent = `원본 평면 채보 (${img.naturalWidth} × ${img.naturalHeight} px)`;
        resolve(img);
      };
      img.onerror = reject;
      img.src = url;
    });
  }

  function fitImageViewport() {
    if (!state.chartImg) return;
    const rect = el.imageCanvas.getBoundingClientRect();
    const vw = rect.width || 800;
    const vh = rect.height || 560;
    const z = Math.min((vw - 24) / state.chartImg.naturalWidth, (vh - 24) / state.chartImg.naturalHeight);
    state.imgZoom = Math.max(0.08, Math.min(3.0, z));
    state.imgPanX = (vw - state.chartImg.naturalWidth * state.imgZoom) / 2;
    state.imgPanY = (vh - state.chartImg.naturalHeight * state.imgZoom) / 2;
  }

  function syncFirstNoteToCurrentTime() {
    if (!state.notes.length || !state.hasSourceMedia) return;
    const curMs = el.videoPlayer.currentTime * 1000;
    const first = state.notes[0];
    const prevOffset = state.offsetMs;
    state.offsetMs = 0;
    const relFirstMs = measurePosToMs(first.measure + first.pos);
    state.offsetMs = Math.round(curMs - relFirstMs);
    recomputeAllNoteTimings(true);
    setStatus(`첫 노트 싱크 완료 — 오프셋 ${prevOffset}ms → ${state.offsetMs}ms`);
  }

  function nextRampId() {
    let maxId = 0;
    for (const b of state.bpmChanges) {
      if (b.ramp_id && Number(b.ramp_id) > maxId) maxId = Number(b.ramp_id);
    }
    return maxId + 1;
  }

  function rebuildLinearRamp(rampId, startM, endM, fromBpm, toBpm) {
    const sM = Math.max(0, Number(startM) || 0);
    const eM = Math.max(sM + 0.25, Number(endM) || (sM + 1));
    const fB = Math.max(10, Math.min(999, Number(fromBpm) || state.baseBpm));
    const tB = Math.max(10, Math.min(999, Number(toBpm) || state.baseBpm));
    state.bpmChanges = state.bpmChanges.filter((b) => b.ramp_id !== rampId);
    const span = eM - sM;
    const nSteps = Math.max(2, Math.min(32, Math.round(span / (span <= 3.0 ? 0.25 : 0.5))));
    const stepM = span / nSteps;
    for (let k = 0; k < nSteps; k++) {
      const u = (k + 0.5) / nSteps;
      const bStep = Number((fB + (tB - fB) * u).toFixed(2));
      const mStep = Number((sM + k * stepM).toFixed(4));
      state.bpmChanges.push({
        measure: mStep,
        bpm: bStep,
        is_ramp_step: true,
        ramp_id: rampId,
      });
    }
    state.bpmChanges.push({
      measure: Number(eM.toFixed(4)),
      bpm: Number(tB.toFixed(2)),
      ramp_id: rampId,
      ramp_start_measure: Number(sM.toFixed(4)),
      ramp_from_bpm: Number(fB.toFixed(2)),
    });
    state.bpmChanges.sort((a, b) => a.measure - b.measure);
  }

  function renderSoflanList() {
    el.bpmChangeList.innerHTML = state.bpmChanges.map((item, idx) => {
      if (item.is_bridge || item.is_ramp_step) return "";
      const isRamp = item.ramp_start_measure != null && Number(item.ramp_start_measure) < Number(item.measure) - 1e-4;
      if (isRamp) {
        const rid = item.ramp_id ?? (idx + 1);
        const fromBpm = Number(item.ramp_from_bpm ?? state.baseBpm);
        const toBpm = Number(item.bpm);
        const isAccel = toBpm >= fromBpm;
        const dirCls = isAccel ? "accel" : "decel";
        const dirTxt = isAccel ? "가속 ▲" : "감속 ▼";
        const expanded = state.expandedRamps.has(rid);
        const subSteps = state.bpmChanges.filter((b) => b.ramp_id === rid && b.is_ramp_step);
        const detailHtml = expanded ? `
          <div class="soflan-ramp-details">
            ${subSteps.map((s) => `M${Number((s.measure + 1).toFixed(2))}: ${s.bpm}`).join(" · ")}
            → <b>M${Number((item.measure + 1).toFixed(2))}: ${item.bpm}</b>
          </div>` : "";
        return `
          <div class="soflan-item soflan-ramp ${dirCls}">
            <div class="soflan-ramp-row">
              <div class="grp">
                <span class="soflan-ramp-badge ${dirCls}">${dirTxt}</span>
                <span>M</span>
                <input type="number" class="mono-input w-46" data-ramp-s="${rid}" value="${Number((Number(item.ramp_start_measure) + 1).toFixed(2))}" min="1" step="0.25" title="점진 변속 시작 마디" />
                <span>~</span>
                <input type="number" class="mono-input w-46" data-ramp-e="${rid}" value="${Number((item.measure + 1).toFixed(2))}" min="1" step="0.25" title="점진 변속 종료 마디" />
              </div>
              <div class="grp">
                <button type="button" class="btn-xs" data-ramp-go="${rid}" title="구간 시작 위치로 이동">이동</button>
                <button type="button" class="btn-xs" data-ramp-del="${rid}" title="점진 구간 삭제">삭제</button>
              </div>
            </div>
            <div class="soflan-ramp-row">
              <div class="grp">
                <span>BPM</span>
                <input type="number" class="mono-input w-50" data-ramp-fb="${rid}" value="${fromBpm}" min="10" max="999" step="0.5" title="시작 BPM" />
                <span>→</span>
                <input type="number" class="mono-input w-50" data-ramp-tb="${rid}" value="${toBpm}" min="10" max="999" step="0.5" title="도착 BPM" />
              </div>
              <div class="grp">
                <button type="button" class="btn-xs" data-ramp-detail="${rid}" title="내부 실측 세부 스텝 보기">${expanded ? "접기" : `세부(${subSteps.length})`}</button>
                <button type="button" class="btn-xs" data-ramp-unwrap="${rid}" title="구간 묶음을 해제해 개별 단일 변속으로 분리">풀기</button>
              </div>
            </div>
            ${detailHtml}
          </div>`;
      }
      return `
      <div class="soflan-item">
        <span>M</span>
        <input type="number" class="mono-input w-50" data-soflan-m="${idx}" value="${Number((item.measure + 1).toFixed(3))}" min="1" step="0.25" />
        <span>→</span>
        <input type="number" class="mono-input w-54" data-soflan-b="${idx}" value="${item.bpm}" min="10" max="999" step="0.5" />
        <button type="button" class="btn-xs" data-soflan-go="${idx}" title="해당 변속 위치로 이동">이동</button>
        <button type="button" class="btn-xs" data-soflan-del="${idx}">삭제</button>
      </div>`;
    }).join("");

    // Single-step SOFLAN handlers
    el.bpmChangeList.querySelectorAll("[data-soflan-go]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = state.bpmChanges[Number(btn.dataset.soflanGo)];
        if (!item) return;
        const targetM = Math.max(0, item.measure - 0.5);
        seekToMs(measurePosToMs(targetM), false);
      });
    });

    el.bpmChangeList.querySelectorAll("[data-soflan-m]").forEach((inp) => {
      inp.addEventListener("change", () => {
        state.bpmChanges[Number(inp.dataset.soflanM)].measure = Math.max(0, (Number(inp.value) || 1) - 1);
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });
    el.bpmChangeList.querySelectorAll("[data-soflan-b]").forEach((inp) => {
      inp.addEventListener("change", () => {
        state.bpmChanges[Number(inp.dataset.soflanB)].bpm = Math.max(10, Number(inp.value) || 160);
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });
    el.bpmChangeList.querySelectorAll("[data-soflan-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const delIdx = Number(btn.dataset.soflanDel);
        const delItem = state.bpmChanges[delIdx];
        state.bpmChanges.splice(delIdx, 1);
        // Clean up any immediately preceding internal phase bridge attached to the deleted SOFLAN
        if (delItem && delIdx > 0) {
          const prev = state.bpmChanges[delIdx - 1];
          if (prev && prev.is_bridge && Math.abs((delItem.measure || 0) - (prev.measure || 0)) <= 2.05) {
            state.bpmChanges.splice(delIdx - 1, 1);
          }
        }
        // If no user-visible SOFLAN changes remain, clear any orphaned hidden bridges too
        if (!state.bpmChanges.some((b) => !b.is_bridge && !b.is_ramp_step)) {
          state.bpmChanges = [];
        }
        renderSoflanList();
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });

    // Gradual ramp-range handlers
    const findRampArrival = (rid) =>
      state.bpmChanges.find((b) => b.ramp_id === rid && !b.is_ramp_step && !b.is_bridge);

    el.bpmChangeList.querySelectorAll("[data-ramp-go]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const arr = findRampArrival(Number(btn.dataset.rampGo));
        if (!arr) return;
        const targetM = Math.max(0, Number(arr.ramp_start_measure ?? arr.measure) - 0.5);
        seekToMs(measurePosToMs(targetM), false);
      });
    });

    el.bpmChangeList.querySelectorAll("[data-ramp-detail]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rid = Number(btn.dataset.rampDetail);
        if (state.expandedRamps.has(rid)) state.expandedRamps.delete(rid);
        else state.expandedRamps.add(rid);
        renderSoflanList();
      });
    });

    el.bpmChangeList.querySelectorAll("[data-ramp-unwrap]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rid = Number(btn.dataset.rampUnwrap);
        state.expandedRamps.delete(rid);
        for (const b of state.bpmChanges) {
          if (b.ramp_id === rid) {
            delete b.is_ramp_step;
            delete b.ramp_id;
            delete b.ramp_start_measure;
            delete b.ramp_from_bpm;
          }
        }
        renderSoflanList();
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });

    el.bpmChangeList.querySelectorAll("[data-ramp-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rid = Number(btn.dataset.rampDel);
        state.expandedRamps.delete(rid);
        state.bpmChanges = state.bpmChanges.filter((b) => b.ramp_id !== rid);
        if (!state.bpmChanges.some((b) => !b.is_bridge && !b.is_ramp_step)) {
          state.bpmChanges = [];
        }
        renderSoflanList();
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });

    const wireRampEdit = (selector) => {
      el.bpmChangeList.querySelectorAll(selector).forEach((inp) => {
        inp.addEventListener("change", () => {
          const rid = Number(inp.dataset.rampS ?? inp.dataset.rampE ?? inp.dataset.rampFb ?? inp.dataset.rampTb);
          const sInp = el.bpmChangeList.querySelector(`[data-ramp-s="${rid}"]`);
          const eInp = el.bpmChangeList.querySelector(`[data-ramp-e="${rid}"]`);
          const fbInp = el.bpmChangeList.querySelector(`[data-ramp-fb="${rid}"]`);
          const tbInp = el.bpmChangeList.querySelector(`[data-ramp-tb="${rid}"]`);
          if (!sInp || !eInp || !fbInp || !tbInp) return;
          const sM = Math.max(0, (Number(sInp.value) || 1) - 1);
          const eM = Math.max(sM + 0.25, (Number(eInp.value) || (sM + 2)) - 1);
          const fB = Math.max(10, Number(fbInp.value) || state.baseBpm);
          const tB = Math.max(10, Number(tbInp.value) || state.baseBpm);
          rebuildLinearRamp(rid, sM, eM, fB, tB);
          renderSoflanList();
          recomputeAllNoteTimings(true);
          schedulePlanePreviewRefresh();
        });
      });
    };
    wireRampEdit("[data-ramp-s]");
    wireRampEdit("[data-ramp-e]");
    wireRampEdit("[data-ramp-fb]");
    wireRampEdit("[data-ramp-tb]");
  }

  async function runExport(exportType) {
    if (state.isExporting) return;
    if (!state.notes.length) {
      setStatus("출력할 채보 노트가 없습니다.");
      return;
    }
    const labelMap = {
      overlay: "기존 영상 + 클랩 MP4",
      generated: "자체 분석 채보 MP4",
      side_by_side: "2분할 비교 MP4",
      wav_only: "클랩 WAV 오디오",
    };

    state.isExporting = true;
    setExportButtonsDisabled(true);
    el.exportNotice.hidden = false;
    el.exportDownloadLink.hidden = true;
    el.exportNoticeText.textContent = `${labelMap[exportType]} 생성 중...`;
    setStatus(`${labelMap[exportType]} 렌더링 중...`);

    try {
      const effOffset = state.hasSourceMedia ? state.offsetMs : 600;
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          export_type: exportType,
          mode: state.mode,
          song_title: (el.inputExportTitle.value || "").trim(),
          base_bpm: state.baseBpm,
          offset_ms: effOffset,
          preserve_time_ms: state.isVideoChart,
          include_source_audio: state.hasSourceMedia,
          bpm_changes: state.bpmChanges,
          notes: state.notes,
          preset: state.activePreset,
          distinct_side_trigger: state.distinctSide,
          metronome_guide: state.metronome,
          music_gain: state.musicGain,
          clap_gain: state.clapGain,
          scroll_speed: state.scrollSpeed,
          scroll_mode: state.scrollMode,
          color_mode: state.colorMode,
          show_soflan: state.showSoflan,
          clap_offset_ms: state.audioLatencyMs || 0,
        }),
      });
      const data = await readJsonSafe(res, "출력 실패");
      if (!res.ok) throw new Error(data.detail || "출력 실패");

      el.exportNoticeText.textContent = `완료: ${data.filename} (${data.size_mb} MB · ${data.elapsed_sec}초)`;
      el.exportDownloadLink.href = data.download_url;
      el.exportDownloadLink.download = data.filename;
      el.exportDownloadLink.hidden = false;
      setStatus(`파일 저장됨: ${data.saved_path}`);
    } catch (err) {
      el.exportNoticeText.textContent = `출력 오류: ${err.message}`;
      setStatus(`출력 오류: ${err.message}`);
    } finally {
      state.isExporting = false;
      setExportButtonsDisabled(false);
    }
  }

  function extractMetaFromFilename(filename) {
    let stem = String(filename || "").replace(/\.[^.]+$/, "").trim();
    if (!stem || /^(clipboard_|pasted_chart|download|image|screenshot)/i.test(stem)) {
      return { title: "", mode: null, diff: null };
    }
    try { stem = decodeURIComponent(stem); } catch (_) {}
    // Strip URL-like host/path prefix from Chrome node screenshots (e.g. host_..._chart_Song_4B_SC)
    const chartIdx = stem.toLowerCase().indexOf("_chart_");
    if (chartIdx >= 0) {
      stem = stem.slice(chartIdx + 7);
    } else {
      stem = stem.replace(/^[a-z0-9.-]+\.[a-z]{2,}_/i, "");
    }
    // Extract mode (4B/5B/6B/8B) and difficulty (NM/HD/MX/SC)
    let mode = null;
    let diff = null;
    const mdMatch = stem.match(/(?:^|[\s_-])(4B|5B|6B|8B)(?:[\s_-]+(NM|HD|MX|SC))?(?:$|[\s_-])/i);
    if (mdMatch) {
      mode = mdMatch[1].toUpperCase();
      if (mdMatch[2]) diff = mdMatch[2].toUpperCase();
    }
    const cleanTitle = stem
      .replace(/[\s_-]*(4B|5B|6B|8B)(?:[\s_-]+(NM|HD|MX|SC))?[\s_-]*$/i, "")
      .replace(/\s+/g, " ")
      .trim();
    const parts = [cleanTitle, mode, diff].filter(Boolean);
    return { title: parts.join("_"), mode, diff };
  }

  async function uploadAndParseChartBlob(blob, filename = "pasted_chart.png") {
    pausePlayback();
    state.isManualCvChart = true;
    const meta = extractMetaFromFilename(filename);
    if (meta.mode) {
      state.mode = meta.mode;
      el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
    }
    if (meta.title) {
      el.inputExportTitle.value = meta.title;
    }
    syncContextualPanels();
    setStatus(`수동 채보 이미지 업로드 중: ${filename}`);
    try {
      const res = await fetch(`/api/upload/chart_image?filename=${encodeURIComponent(filename)}`, {
        method: "POST",
        body: blob,
      });
      const info = await readJsonSafe(res, "이미지 업로드 실패");
      if (!res.ok) {
        setStatus(`이미지 로드 오류: ${info.detail || "알 수 없는 오류"}`);
        return;
      }
      await loadChartImageElement(`${info.url}?t=${Date.now()}`);
      state.bpmChanges = [];
      await reparseCurrentImage();
      seekToFirstNotePreview();
    } catch (err) {
      setStatus(`이미지 로드 오류: ${err.message || "네트워크 또는 파일 처리 오류"}`);
    }
  }

  async function applyLoadedGameplayVideo(info, displayName, autoExtract = true) {
    state.hasSourceMedia = true;
    state.videoMeta = info;
    state.videoRoi = info.roi || {
      x0: Math.round((info.width || 1920) * 0.35),
      y0: Math.round((info.height || 1080) * 0.08),
      x1: Math.round((info.width || 1920) * 0.65),
      y_judge: Math.round((info.height || 1080) * 0.72),
    };
    el.videoPlayer.src = info.url;
    el.videoPlayer.volume = state.musicGain;
    el.numVidStartSec.value = "";
    el.numVidEndSec.value = "";
    el.lblVideoInfo.textContent = `${displayName} (${info.width}×${info.height} · ${info.fps}fps · ${info.duration_sec}s)`;
    syncContextualPanels();
    switchTab("video");

    await new Promise((r) => {
      el.videoPlayer.onloadedmetadata = r;
      el.videoPlayer.onerror = r;
    });
    // Jump to ~18% into video so falling notes are immediately visible for ROI check!
    const previewSec = Math.min(20, (el.videoPlayer.duration || 10) * 0.18);
    seekToMs(previewSec * 1000, false);
    const detTxt = info.auto_detected
      ? `기어·판정선·${state.mode} 자동 탐지 완료`
      : "기본 기어 박스 배치됨 (드래그로 맞춰주세요)";
    setStatus(autoExtract
      ? `${detTxt} — 채보·클랩 자동 추출을 시작합니다...`
      : `${detTxt} — 영역 확인 후 [채보·클랩 추출] 버튼을 누르세요.`);
  }

  async function uploadGameplayVideoFile(file) {
    pausePlayback();
    state.extractReqId++;
    setStatus(`플레이 영상 로드 및 기어·키모드 자동 탐지 중: ${file.name} (용량에 따라 수 초 소요)...`);
    const meta = extractMetaFromFilename(file.name);
    if (meta.mode) {
      state.mode = meta.mode;
      el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
    }
    if (meta.title) el.inputExportTitle.value = meta.title;

    try {
      const res = await fetch(`/api/upload/source_media?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        body: file,
      });
      const info = await readJsonSafe(res, "영상 파일을 읽거나 분석할 수 없습니다.");
      if (!res.ok) {
        setStatus(`영상 로드 오류 (${file.name}): ${info.detail || "손상되었거나 지원하지 않는 영상 파일입니다."}`);
        return;
      }
      if (info.detected_mode) {
        state.mode = info.detected_mode;
        el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
      }
      await applyLoadedGameplayVideo(info, file.name);
      await extractChartFromLoadedVideo();
    } catch (err) {
      setStatus(`영상 로드 오류 (${file.name}): ${err.message || "네트워크 오류 또는 손상된 파일입니다."}`);
    }
  }

  async function autoDetectVideoRoi() {
    if (!state.hasSourceMedia) return;
    setStatus("영상에서 기어 영역과 판정선을 다시 찾는 중...");
    try {
      const res = await fetch("/api/video/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: state.mode }),
      });
      const data = await readJsonSafe(res, "탐지 실패");
      if (!res.ok) throw new Error(data.detail || "탐지 실패");
      state.videoRoi = data.roi;
      if (data.detected_mode) {
        state.mode = data.detected_mode;
        el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
      }
      setStatus(data.auto_detected ? `기어·판정선·${state.mode} 자동 탐지 완료.` : "자동 탐지 실패 — 테두리를 드래그해 맞춰주세요.");
    } catch (err) {
      setStatus(`탐지 오류: ${err.message}`);
    }
  }

  async function extractChartFromLoadedVideo() {
    if (!state.hasSourceMedia || !state.videoRoi) {
      setStatus("먼저 플레이 영상을 불러와 주세요.");
      return;
    }
    pausePlayback();
    const reqId = ++state.extractReqId;
    el.btnExtractFromVideo.disabled = true;
    const t0 = performance.now();
    const timer = setInterval(() => {
      if (reqId === state.extractReqId) {
        el.btnExtractFromVideo.textContent = `추출 중... ${((performance.now() - t0) / 1000).toFixed(1)}s`;
      }
    }, 200);
    setStatus("플레이 영상에서 시공간 궤적 추적으로 노트·클랩음 추출 중...");

    try {
      const sVal = el.numVidStartSec.value.trim();
      const eVal = el.numVidEndSec.value.trim();
      const res = await fetch("/api/video/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: state.mode,
          roi: state.videoRoi,
          detect_side: el.chkVidDetectSide.checked,
          detect_trigger: state.mode === "8B",
          quantize_to_bpm: el.chkVidQuantize.checked,
          max_subdivision: 64,
          color_mode: state.colorMode,
          start_sec: sVal !== "" ? Number(sVal) : null,
          end_sec: eVal !== "" ? Number(eVal) : null,
        }),
      });
      if (reqId !== state.extractReqId) return;
      const data = await readJsonSafe(res, "추출 실패");
      if (reqId !== state.extractReqId) return;
      if (!res.ok) throw new Error(data.detail || "추출 실패");

      if (data.plane_chart_url) {
        await loadChartImageElement(`${data.plane_chart_url}?t=${Date.now()}`);
        if (reqId !== state.extractReqId) return;
      }
      await applyParsedChart(data.parsed);
      const m = data.parsed.meta || {};
      const vw = m.video_width || (state.videoMeta && (state.videoMeta.video_width || state.videoMeta.width)) || 1920;
      const vh = m.video_height || (state.videoMeta && (state.videoMeta.video_height || state.videoMeta.height)) || 1080;
      const vfps = m.video_fps || (state.videoMeta && (state.videoMeta.video_fps || state.videoMeta.fps)) || 60;
      state.videoMeta = {
        ...(state.videoMeta || {}),
        ...m,
        width: vw,
        height: vh,
        fps: vfps,
        video_width: vw,
        video_height: vh,
        video_fps: vfps,
        roi: state.videoRoi ? { ...state.videoRoi } : (m.roi || (state.videoMeta && state.videoMeta.roi) || null),
      };
      if (m.gameplay_start_sec != null && sVal === "") el.numVidStartSec.value = m.gameplay_start_sec;
      if (m.gameplay_end_sec != null && eVal === "") el.numVidEndSec.value = m.gameplay_end_sec;
      const startPlayMs = (m.gameplay_start_sec || 0) * 1000;
      seekToMs(startPlayMs, false);
      const took = ((performance.now() - t0) / 1000).toFixed(1);
      const r = (data.parsed.stats && data.parsed.stats.roles) || {};
      const trimInfo = (m.gameplay_end_sec != null)
        ? ` · 구간 ${m.gameplay_start_sec}s~${m.gameplay_end_sec}s`
        : "";
      if (!data.parsed.notes || data.parsed.notes.length === 0) {
        setStatus(
          `경고: 추출된 노트가 0개입니다 (${took}초) — 기어 영역(ROI)·판정선 위치, 구간 설정 또는 영상 프레임을 확인해 주세요.`
        );
      } else {
        setStatus(
          `추출 & 평면 채보 생성 완료 (${took}초) — 노트 ${data.parsed.notes.length.toLocaleString()}개 (롱 ${r.long || 0} · 사이드 ${r.side || 0}) · BPM ${data.parsed.base_bpm}${trimInfo}`
        );
      }
    } catch (err) {
      if (reqId === state.extractReqId) {
        setStatus(`추출 오류: ${err.message}`);
      }
    } finally {
      clearInterval(timer);
      if (reqId === state.extractReqId) {
        el.btnExtractFromVideo.disabled = false;
        el.btnExtractFromVideo.textContent = "채보·클랩 추출";
      }
    }
  }

  let planeRefreshTimer = null;
  function schedulePlanePreviewRefresh() {
    if (state.isManualCvChart || !state.notes.length) return;
    clearTimeout(planeRefreshTimer);
    planeRefreshTimer = setTimeout(() => {
      refreshPlaneChartPreview();
    }, 180);
  }

  async function refreshPlaneChartPreview() {
    if (!state.notes.length) return;
    const prevText = el.lblImageInfo.textContent;
    el.lblImageInfo.textContent = "평면 채보 색상 다시 그리는 중...";
    try {
      const res = await fetch("/api/render-plane-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: state.mode,
          base_bpm: state.baseBpm,
          bpm_changes: state.bpmChanges,
          total_measures: state.totalMeasures,
          notes: state.notes,
          color_mode: state.colorMode,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "평면 채보 렌더 실패");
      if (data.columns) state.columnsOverlay = data.columns;
      await loadChartImageElement(`${data.plane_chart_url}?t=${Date.now()}`, true);
      const label = state.colorMode === "djmax"
        ? "디맥 건반 색상"
        : (state.colorMode === "subdivision_simple" ? "박자 단순화 (5색)" : "박자 단위 색상");
      setStatus(`채보 색상을 [${label}]으로 변경했습니다.`);
    } catch (err) {
      el.lblImageInfo.textContent = prevText;
      setStatus(`평면 채보 색상 변경 오류: ${err.message}`);
    }
  }

  async function exportPlaneChartPng() {
    if (state.isExporting) return;
    if (!state.notes.length) {
      setStatus("평면 채보로 내보낼 노트가 없습니다.");
      return;
    }
    state.isExporting = true;
    setExportButtonsDisabled(true);
    el.exportNotice.hidden = false;
    el.exportDownloadLink.hidden = true;
    el.exportNoticeText.textContent = "평면 채보 PNG 생성 중...";
    try {
      const res = await fetch("/api/export-plane-png", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: state.mode,
          song_title: (el.inputExportTitle.value || "").trim(),
          base_bpm: state.baseBpm,
          bpm_changes: state.bpmChanges,
          total_measures: state.totalMeasures,
          notes: state.notes,
          color_mode: state.colorMode,
        }),
      });
      const data = await readJsonSafe(res, "PNG 생성 실패");
      if (!res.ok) throw new Error(data.detail || "PNG 생성 실패");
      if (data.columns) state.columnsOverlay = data.columns;
      await loadChartImageElement(`${data.download_url}?t=${Date.now()}`);
      el.exportNoticeText.textContent = `완료: ${data.filename} (${data.size_mb} MB)`;
      el.exportDownloadLink.href = data.download_url;
      el.exportDownloadLink.download = data.filename;
      el.exportDownloadLink.hidden = false;
      setStatus(`평면 채보 PNG 생성됨: ${data.filename}`);
    } catch (err) {
      el.exportNoticeText.textContent = `PNG 오류: ${err.message}`;
      setStatus(`PNG 오류: ${err.message}`);
    } finally {
      state.isExporting = false;
      setExportButtonsDisabled(false);
    }
  }

  function saveChartJsonFile() {
    if (!state.notes.length) {
      setStatus("저장할 채보 데이터가 없습니다.");
      return;
    }
    const rawTitle = (el.inputExportTitle.value || "").trim();
    const baseName = rawTitle || `chart_${state.mode}`;
    const fname = baseName.toUpperCase().includes(state.mode) ? `${baseName}.json` : `${baseName}_${state.mode}.json`;
    const payload = {
      format: "djmax_chart_clap_v1",
      title: rawTitle,
      mode: state.mode,
      base_bpm: state.baseBpm,
      offset_ms: state.offsetMs,
      bpm_changes: state.bpmChanges,
      total_measures: state.totalMeasures,
      is_video_chart: state.isVideoChart,
      notes: state.notes,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    setStatus(`채보 JSON 저장됨: ${fname} (${state.notes.length.toLocaleString()} notes)`);
  }

  async function loadChartJsonFile(file) {
    pausePlayback();
    try {
      const txt = await file.text();
      const data = JSON.parse(txt);
      if (!Array.isArray(data.notes) || !data.notes.length) throw new Error("유효한 채보 JSON이 아닙니다.");
      if (data.title) el.inputExportTitle.value = data.title;
      else {
        const meta = extractMetaFromFilename(file.name);
        if (meta.title) el.inputExportTitle.value = meta.title;
      }
      await applyParsedChart({
        mode: data.mode || state.mode,
        base_bpm: data.base_bpm || 160,
        offset_ms: data.offset_ms != null ? data.offset_ms : 600,
        bpm_changes: data.bpm_changes || [],
        total_measures: data.total_measures || 8,
        layout_style: data.is_video_chart ? "video_kymograph" : "json_loaded",
        columns: [],
        notes: data.notes,
      });
      // Also render flat plane chart PNG preview for the loaded JSON without polluting exports/
      await refreshPlaneChartPreview();
      switchTab("chart");
      seekToFirstNotePreview();
      setStatus(`채보 JSON 불러옴: ${file.name} (${data.notes.length.toLocaleString()} notes · ${data.base_bpm} BPM)`);
    } catch (err) {
      setStatus(`JSON 로드 오류: ${err.message}`);
    }
  }

  async function fetchLibraryList() {
    try {
      const res = await fetch("/api/library");
      if (!res.ok) return;
      const data = await res.json();
      state.libraryItems = Array.isArray(data.items) ? data.items : [];
      if (el.lblLibCount) {
        el.lblLibCount.textContent = String(state.libraryItems.length);
        el.lblLibCount.hidden = state.libraryItems.length === 0;
      }
      renderLibraryList();
    } catch (_) {}
  }

  function renderLibraryList() {
    if (!el.libListWrap) return;
    const q = (state.libSearchText || "").trim().toLowerCase();
    const modeF = state.libFilterMode || "ALL";
    const filtered = state.libraryItems.filter((it) => {
      if (modeF !== "ALL" && it.mode !== modeF) return false;
      if (q && !(it.title || "").toLowerCase().includes(q)) return false;
      return true;
    });
    if (!filtered.length) {
      el.libListWrap.innerHTML = state.libraryItems.length === 0
        ? '<div class="lib-empty">저장된 채보가 아직 없습니다. 채보를 추출한 뒤 상단 [보관함 저장]을 눌러 보관해 보세요.</div>'
        : '<div class="lib-empty">검색 조건에 맞는 보관함 채보가 없습니다.</div>';
      return;
    }
    el.libListWrap.innerHTML = "";
    for (const it of filtered) {
      const row = document.createElement("div");
      row.className = "lib-row" + (state.activeLibraryId === it.id ? " active-item" : "");

      const main = document.createElement("div");
      main.className = "lib-row-main";

      const titleLine = document.createElement("div");
      titleLine.className = "lib-row-title-line";
      const pill = document.createElement("span");
      pill.className = "lib-mode-pill";
      pill.textContent = it.mode;
      const ttl = document.createElement("span");
      ttl.className = "lib-title";
      ttl.textContent = it.title;
      ttl.title = it.title;
      titleLine.appendChild(pill);
      titleLine.appendChild(ttl);
      if (it.has_video) {
        const vt = document.createElement("span");
        vt.className = "lib-tag";
        vt.textContent = "영상";
        titleLine.appendChild(vt);
      }
      if (it.soflan_count > 0) {
        const st = document.createElement("span");
        st.className = "lib-tag soflan";
        st.textContent = `변속 ${it.soflan_count}`;
        titleLine.appendChild(st);
      }

      const meta = document.createElement("div");
      meta.className = "lib-meta";
      const bpmTxt = Number(it.base_bpm || 0).toFixed(2).replace(/\.00$/, "").replace(/(\.\d)0$/, "$1");
      meta.textContent = `${bpmTxt} BPM · ${Number(it.note_count || 0).toLocaleString()}노트 (롱 ${it.long_count || 0}) · ${it.total_measures || 0}마디 · ${it.saved_at || ""}`;

      main.appendChild(titleLine);
      main.appendChild(meta);

      const acts = document.createElement("div");
      acts.className = "lib-row-actions";
      const btnOpen = document.createElement("button");
      btnOpen.type = "button";
      btnOpen.className = "btn-xs btn-accent";
      btnOpen.textContent = "열기";
      btnOpen.addEventListener("click", () => loadLibraryItem(it.id));

      const btnRen = document.createElement("button");
      btnRen.type = "button";
      btnRen.className = "btn-xs";
      btnRen.textContent = "이름";
      btnRen.addEventListener("click", () => renameLibraryItem(it));

      const btnDel = document.createElement("button");
      btnDel.type = "button";
      btnDel.className = "btn-xs btn-danger";
      btnDel.textContent = "삭제";
      btnDel.addEventListener("click", () => deleteLibraryItem(it));

      acts.appendChild(btnOpen);
      acts.appendChild(btnRen);
      acts.appendChild(btnDel);

      row.appendChild(main);
      row.appendChild(acts);
      el.libListWrap.appendChild(row);
    }
  }

  async function saveCurrentToLibrary() {
    if (!state.notes.length) {
      setStatus("보관함에 저장할 채보가 없습니다. 먼저 영상이나 이미지를 불러와 주세요.");
      return;
    }
    let title = (el.inputExportTitle.value || "").trim();
    if (!title) {
      const defTitle = `채보_${state.mode}_${Math.round(state.baseBpm)}BPM`;
      const entered = window.prompt("보관함에 저장할 곡 제목을 입력해 주세요:", defTitle);
      if (entered === null) return;
      title = entered.trim() || defTitle;
      el.inputExportTitle.value = title;
    }
    const origText = el.btnSaveToLibrary ? el.btnSaveToLibrary.textContent : "";
    if (el.btnSaveToLibrary) {
      el.btnSaveToLibrary.disabled = true;
      el.btnSaveToLibrary.textContent = "저장 중...";
    }
    try {
      const baseMeta = state.videoMeta || {};
      const sTrim = el.numVidStartSec ? el.numVidStartSec.value.trim() : "";
      const eTrim = el.numVidEndSec ? el.numVidEndSec.value.trim() : "";
      const saveMeta = state.hasSourceMedia ? {
        ...baseMeta,
        width: baseMeta.video_width || baseMeta.width || el.videoPlayer.videoWidth || 1920,
        height: baseMeta.video_height || baseMeta.height || el.videoPlayer.videoHeight || 1080,
        fps: baseMeta.video_fps || baseMeta.fps || 60,
        video_width: baseMeta.video_width || baseMeta.width || el.videoPlayer.videoWidth || 1920,
        video_height: baseMeta.video_height || baseMeta.height || el.videoPlayer.videoHeight || 1080,
        video_fps: baseMeta.video_fps || baseMeta.fps || 60,
        roi: state.videoRoi ? { ...state.videoRoi } : (baseMeta.roi || null),
        ...(sTrim !== "" && Number.isFinite(Number(sTrim)) ? { gameplay_start_sec: Number(sTrim) } : {}),
        ...(eTrim !== "" && Number.isFinite(Number(eTrim)) ? { gameplay_end_sec: Number(eTrim) } : {}),
      } : baseMeta;
      const res = await fetch("/api/library/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          mode: state.mode,
          base_bpm: state.baseBpm,
          offset_ms: state.offsetMs,
          bpm_changes: state.bpmChanges,
          total_measures: state.totalMeasures,
          is_video_chart: state.isVideoChart,
          plane_color_mode: state.colorMode,
          clap_offset_ms: state.audioLatencyMs || 0,
          include_video: state.hasSourceMedia,
          meta: saveMeta,
          notes: state.notes,
        }),
      });
      const data = await readJsonSafe(res, "보관함 저장 실패");
      if (!res.ok) throw new Error(data.detail || "보관함 저장 실패");
      state.activeLibraryId = data.item.id;
      await fetchLibraryList();
      const vidNote = data.item.has_video ? " (영상 포함)" : "";
      setStatus(`보관함에 저장됨: [${data.item.mode}] ${data.item.title}${vidNote}`);
    } catch (err) {
      setStatus(`보관함 저장 오류: ${err.message}`);
    } finally {
      if (el.btnSaveToLibrary) {
        el.btnSaveToLibrary.disabled = false;
        el.btnSaveToLibrary.textContent = origText || "보관함 저장";
      }
    }
  }

  async function loadLibraryItem(itemId) {
    pausePlayback();
    state.extractReqId++;
    setStatus("보관함에서 채보 불러오는 중...");
    try {
      const res = await fetch(`/api/library/${encodeURIComponent(itemId)}`);
      const data = await readJsonSafe(res, "불러오기 실패");
      if (!res.ok) throw new Error(data.detail || "불러오기 실패");

      state.activeLibraryId = data.item.id;
      el.inputExportTitle.value = data.item.title || "";
      if (data.item.plane_color_mode && el.selColorMode) {
        state.colorMode = data.item.plane_color_mode;
        el.selColorMode.value = data.item.plane_color_mode;
      }
      if (data.item.clap_offset_ms != null && Number.isFinite(Number(data.item.clap_offset_ms))) {
        applyClapSyncMs(Number(data.item.clap_offset_ms), false);
      }

      if (data.source_media_url) {
        el.videoPlayer.src = `${data.source_media_url}?t=${Date.now()}`;
        el.videoPlayer.load();
        state.hasSourceMedia = true;
        const m = (data.parsed && data.parsed.meta) || {};
        const vw = m.video_width || m.width || 1920;
        const vh = m.video_height || m.height || 1080;
        const vfps = m.video_fps || m.fps || 60;
        state.videoMeta = {
          ...m,
          width: vw,
          height: vh,
          fps: vfps,
          video_width: vw,
          video_height: vh,
          video_fps: vfps,
          duration_sec: m.duration_sec || 0,
        };
        state.videoRoi = m.roi ? { ...m.roi } : null;
        el.numVidStartSec.value = m.gameplay_start_sec != null ? m.gameplay_start_sec : "";
        el.numVidEndSec.value = m.gameplay_end_sec != null ? m.gameplay_end_sec : "";
        el.lblVideoInfo.textContent = `보관함 영상: ${data.item.title} (${vw}×${vh} · ${vfps}fps)`;
      } else {
        el.videoPlayer.removeAttribute("src");
        el.videoPlayer.load();
        state.hasSourceMedia = false;
        state.videoMeta = null;
        state.videoRoi = null;
      }

      if (data.plane_chart_url) {
        await loadChartImageElement(`${data.plane_chart_url}?t=${Date.now()}`);
      }
      await applyParsedChart(data.parsed);
      const m = (data.parsed && data.parsed.meta) || {};
      const startMs = data.source_media_url && m.gameplay_start_sec != null
        ? m.gameplay_start_sec * 1000
        : (state.notes.length ? Math.max(0, state.notes[0].time_ms - 1000) : 0);
      seekToMs(startMs, false);
      if (el.libraryModal) el.libraryModal.hidden = true;
      switchTab("chart");
      renderLibraryList();
      setStatus(`보관함에서 불러옴: [${data.item.mode}] ${data.item.title} (${state.notes.length.toLocaleString()}노트 · ${state.baseBpm} BPM)`);
    } catch (err) {
      setStatus(`보관함 불러오기 오류: ${err.message}`);
    }
  }

  async function renameLibraryItem(item) {
    const entered = window.prompt("새 곡 제목을 입력해 주세요:", item.title);
    if (entered === null || !entered.trim() || entered.trim() === item.title) return;
    try {
      const res = await fetch(`/api/library/${encodeURIComponent(item.id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: entered.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "이름 변경 실패");
      if (state.activeLibraryId === item.id) el.inputExportTitle.value = data.item.title;
      await fetchLibraryList();
      setStatus(`보관함 이름 변경됨: ${data.item.title}`);
    } catch (err) {
      setStatus(`이름 변경 오류: ${err.message}`);
    }
  }

  async function deleteLibraryItem(item) {
    if (!window.confirm(`[${item.mode}] "${item.title}" 항목을 보관함에서 삭제할까요?`)) return;
    try {
      const res = await fetch(`/api/library/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      if (!res.ok) throw new Error("삭제 실패");
      if (state.activeLibraryId === item.id) state.activeLibraryId = null;
      await fetchLibraryList();
      setStatus(`보관함에서 삭제됨: ${item.title}`);
    } catch (err) {
      setStatus(`삭제 오류: ${err.message}`);
    }
  }

  async function loadInitialChart() {
    try {
      const savedSync = localStorage.getItem("djmax_clap_sync_ms");
      if (savedSync !== null) applyClapSyncMs(Number(savedSync), false);
    } catch (_) {}
    syncContextualPanels();
    recomputeAllNoteTimings();
    fetchLibraryList();
  }

  function bindEvents() {
    el.modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode;
        el.modeBtns.forEach((b) => b.classList.toggle("active", b === btn));
        if (state.chartImg && state.isManualCvChart) reparseCurrentImage();
      });
    });

    el.btnOpenGuide.addEventListener("click", () => { el.guideModal.hidden = false; });
    el.btnCloseGuide.addEventListener("click", () => { el.guideModal.hidden = true; });
    el.guideModal.addEventListener("mousedown", (e) => {
      if (e.target === el.guideModal) el.guideModal.hidden = true;
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!el.guideModal.hidden) el.guideModal.hidden = true;
        if (el.libraryModal && !el.libraryModal.hidden) el.libraryModal.hidden = true;
      }
    });

    if (el.btnOpenLibrary && el.libraryModal) {
      el.btnOpenLibrary.addEventListener("click", async () => {
        el.libraryModal.hidden = false;
        await fetchLibraryList();
      });
      el.btnCloseLibrary.addEventListener("click", () => { el.libraryModal.hidden = true; });
      el.libraryModal.addEventListener("mousedown", (e) => {
        if (e.target === el.libraryModal) el.libraryModal.hidden = true;
      });
      el.btnLibSaveNow.addEventListener("click", saveCurrentToLibrary);
      el.inputLibSearch.addEventListener("input", () => {
        state.libSearchText = el.inputLibSearch.value;
        renderLibraryList();
      });
      el.libModeFilterBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          state.libFilterMode = btn.dataset.libMode || "ALL";
          el.libModeFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
          renderLibraryList();
        });
      });
    }
    if (el.btnSaveToLibrary) {
      el.btnSaveToLibrary.addEventListener("click", saveCurrentToLibrary);
    }

    if (el.rngClapSync) {
      el.rngClapSync.addEventListener("input", () => applyClapSyncMs(el.rngClapSync.value, true));
      el.btnSyncMinus.addEventListener("click", () => applyClapSyncMs((state.audioLatencyMs || 0) - 5, true));
      el.btnSyncPlus.addEventListener("click", () => applyClapSyncMs((state.audioLatencyMs || 0) + 5, true));
      el.lblClapSync.addEventListener("click", () => applyClapSyncMs(0, true));
    }

    el.inputGameplayVideo.addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (file) await uploadGameplayVideoFile(file);
      e.target.value = "";
    });
    el.inputChartImage.addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (file) {
        if (/\.json$/i.test(file.name)) await loadChartJsonFile(file);
        else await uploadAndParseChartBlob(file, file.name);
      }
      e.target.value = "";
    });

    window.addEventListener("paste", async (e) => {
      const items = (e.clipboardData && e.clipboardData.items) ? Array.from(e.clipboardData.items) : [];
      const imgItem = items.find((it) => it.type && it.type.startsWith("image/"));
      if (!imgItem) return;
      e.preventDefault();
      const blob = imgItem.getAsFile();
      if (blob) await uploadAndParseChartBlob(blob, `clipboard_${Date.now()}.png`);
    });

    window.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("drag-over"); });
    window.addEventListener("dragleave", (e) => { if (e.relatedTarget === null) document.body.classList.remove("drag-over"); });
    window.addEventListener("drop", async (e) => {
      e.preventDefault();
      document.body.classList.remove("drag-over");
      const files = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
      for (const f of files) {
        if (/\.json$/i.test(f.name)) {
          await loadChartJsonFile(f);
        } else if (f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp)$/i.test(f.name)) {
          await uploadAndParseChartBlob(f, f.name);
        } else if (f.type.startsWith("video/") || /\.(mp4|webm|mkv|mov|avi|flv|ts|m4v)$/i.test(f.name)) {
          await uploadGameplayVideoFile(f);
        }
      }
    });

    el.exportBtns.forEach((btn) => btn.addEventListener("click", () => runExport(btn.dataset.export)));
    el.btnExpPlanePng.addEventListener("click", exportPlaneChartPng);
    el.btnSaveJson.addEventListener("click", saveChartJsonFile);
    el.btnCloseNotice.addEventListener("click", () => { el.exportNotice.hidden = true; });

    // Clap controls
    el.selClapPreset.addEventListener("change", async () => {
      state.activePreset = el.selClapPreset.value;
      el.rowCustomWav.hidden = state.activePreset !== "custom";
      await ensureAudioContext();
      await loadClapBuffer(state.activePreset, true);
    });
    el.inputCustomWav.addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const res = await fetch(`/api/upload/custom_clap?filename=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
      if (res.ok) {
        el.lblCustomWav.textContent = file.name;
        await ensureAudioContext();
        await loadClapBuffer("custom", true);
        fireClapSample(state.audioCtx.currentTime, "main", "1");
      }
      e.target.value = "";
    });
    el.btnTestClap.addEventListener("click", async () => {
      await ensureAudioContext();
      await loadClapBuffer(state.activePreset);
      fireClapSample(state.audioCtx.currentTime, "main", "1");
      if (state.distinctSide) fireClapSample(state.audioCtx.currentTime + 0.18, "trigger", "TL");
    });
    el.chkDistinctSide.addEventListener("change", () => { state.distinctSide = el.chkDistinctSide.checked; });
    el.chkMetronome.addEventListener("change", () => {
      state.metronome = el.chkMetronome.checked;
      resetSchedulerCursor(getCurrentSongMs());
    });
    el.rngClapVol.addEventListener("input", () => {
      state.clapGain = Number(el.rngClapVol.value) / 100;
      el.lblClapVol.textContent = `${el.rngClapVol.value}%`;
    });
    el.rngVideoVol.addEventListener("input", () => {
      state.musicGain = Number(el.rngVideoVol.value) / 100;
      el.lblVideoVol.textContent = `${el.rngVideoVol.value}%`;
      if (state.hasSourceMedia) el.videoPlayer.volume = Math.min(1.0, state.musicGain);
    });
    el.btnVidMarkStart.addEventListener("click", () => {
      el.numVidStartSec.value = (getCurrentSongMs() / 1000).toFixed(1);
    });
    el.btnVidMarkEnd.addEventListener("click", () => {
      el.numVidEndSec.value = (getCurrentSongMs() / 1000).toFixed(1);
    });
    el.chkVidShowRoi.addEventListener("change", () => { state.showVideoRoi = el.chkVidShowRoi.checked; });
    el.btnAutoDetectRoi.addEventListener("click", autoDetectVideoRoi);
    el.btnExtractFromVideo.addEventListener("click", extractChartFromLoadedVideo);

    // Interactive Video Gear ROI Drag Handles (left/right/top/judgment-line/move)
    let roiDragMode = null;
    let roiStartMouse = null;
    let roiStartBox = null;
    el.videoOverlayCanvas.addEventListener("mousedown", (e) => {
      if (!state.videoRoi || !state.showVideoRoi || e.button !== 0) return;
      const { rect, scale, ox, oy } = getVideoDisplayRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const r = state.videoRoi;
      const sx0 = ox + r.x0 * scale, sx1 = ox + r.x1 * scale;
      const sy0 = oy + r.y0 * scale, syJ = oy + r.y_judge * scale;
      const hit = 10;
      if (Math.abs(my - syJ) <= hit && mx >= sx0 - 16 && mx <= sx1 + 16) roiDragMode = "y_judge";
      else if (Math.abs(mx - sx0) <= hit && my >= sy0 - 10 && my <= syJ + 10) roiDragMode = "x0";
      else if (Math.abs(mx - sx1) <= hit && my >= sy0 - 10 && my <= syJ + 10) roiDragMode = "x1";
      else if (Math.abs(my - sy0) <= hit && mx >= sx0 - 10 && mx <= sx1 + 10) roiDragMode = "y0";
      else if (mx > sx0 && mx < sx1 && my > sy0 && my < syJ) roiDragMode = "move";
      else roiDragMode = null;

      if (roiDragMode) {
        roiStartMouse = { mx, my };
        roiStartBox = { ...r };
      }
    });
    window.addEventListener("mousemove", (e) => {
      if (!roiDragMode || !state.videoRoi || !roiStartBox) return;
      const { rect, vw, vh, scale } = getVideoDisplayRect();
      const dx = (e.clientX - rect.left - roiStartMouse.mx) / scale;
      const dy = (e.clientY - rect.top - roiStartMouse.my) / scale;
      const b = roiStartBox;
      const r = state.videoRoi;
      if (roiDragMode === "x0") r.x0 = Math.max(0, Math.min(b.x1 - 60, Math.round(b.x0 + dx)));
      else if (roiDragMode === "x1") r.x1 = Math.min(vw - 1, Math.max(b.x0 + 60, Math.round(b.x1 + dx)));
      else if (roiDragMode === "y0") r.y0 = Math.max(0, Math.min(b.y_judge - 80, Math.round(b.y0 + dy)));
      else if (roiDragMode === "y_judge") r.y_judge = Math.min(vh - 2, Math.max(b.y0 + 80, Math.round(b.y_judge + dy)));
      else if (roiDragMode === "move") {
        const bw = b.x1 - b.x0, bh = b.y_judge - b.y0;
        const nx0 = Math.max(0, Math.min(vw - 1 - bw, Math.round(b.x0 + dx)));
        const ny0 = Math.max(0, Math.min(vh - 2 - bh, Math.round(b.y0 + dy)));
        r.x0 = nx0; r.x1 = nx0 + bw; r.y0 = ny0; r.y_judge = ny0 + bh;
      }
    });
    window.addEventListener("mouseup", () => { roiDragMode = null; });

    // Tempo & SOFLAN
    el.numBpm.addEventListener("change", () => {
      state.baseBpm = Math.max(10, Number(el.numBpm.value) || 160);
      recomputeAllNoteTimings(true);
      schedulePlanePreviewRefresh();
    });
    el.btnToggleSoflan.addEventListener("click", () => {
      el.soflanWrap.hidden = !el.soflanWrap.hidden;
    });
    el.btnAddBpmChange.addEventListener("click", () => {
      el.soflanWrap.hidden = false;
      const curM = Math.max(1, Math.floor(msToMeasurePos(state.currentSongMs).measureFloat));
      state.bpmChanges.push({ measure: curM, bpm: state.baseBpm });
      renderSoflanList();
      recomputeAllNoteTimings(true);
      schedulePlanePreviewRefresh();
    });
    if (el.btnAddBpmRamp) {
      el.btnAddBpmRamp.addEventListener("click", () => {
        el.soflanWrap.hidden = false;
        const pos = msToMeasurePos(state.currentSongMs);
        const curM = Math.max(1, Math.floor(pos.measureFloat));
        const curB = Number(pos.bpm || state.baseBpm);
        const rid = nextRampId();
        rebuildLinearRamp(rid, curM, curM + 2, curB, Math.min(999, Math.round(curB + 20)));
        renderSoflanList();
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    }

    // Manual CV
    el.btnToggleManualCv.addEventListener("click", () => {
      el.manualCvBody.hidden = !el.manualCvBody.hidden;
    });
    el.btnReparse.addEventListener("click", reparseCurrentImage);

    // Tabs & Gear Controls
    el.tabBtns.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    el.selColorMode.addEventListener("change", () => {
      state.colorMode = el.selColorMode.value;
      updateStatsPanel();
      if (!state.isManualCvChart && state.notes.length) {
        refreshPlaneChartPreview();
      }
    });
    el.numScrollSpeed.addEventListener("change", () => {
      state.scrollSpeed = Math.max(0.4, Math.min(10, Number(el.numScrollSpeed.value) || 2.4));
    });
    el.selScrollMode.addEventListener("change", () => { state.scrollMode = el.selScrollMode.value; });
    el.chkShowSoflan.addEventListener("change", () => { state.showSoflan = el.chkShowSoflan.checked; });
    el.chkEditMode.addEventListener("change", () => {
      state.editMode = el.chkEditMode.checked;
      el.ctrlEditSnap.hidden = !state.editMode;
    });
    el.selEditSnap.addEventListener("change", () => { state.editSnap = Number(el.selEditSnap.value) || 16; });

    // Gear Wheel Seek & Optional Note Editing (guarded by chkEditMode so stray clicks never corrupt charts!)
    el.chartCanvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const stepMs = (60000 / Math.max(1, state.baseBpm)) * (e.shiftKey ? 1.0 : 0.25);
      seekToMs(getCurrentSongMs() + (e.deltaY < 0 ? stepMs : -stepMs), state.isPlaying);
    }, { passive: false });

    el.chartCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
    el.chartCanvas.addEventListener("mousedown", (e) => {
      if (!state.editMode || !state.chartGeom || state.isPlaying) return;
      const rect = el.chartCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const g = state.chartGeom;

      const laneObj = g.laneBounds.find((lb) => mx >= lb.x0 && mx <= lb.x1);
      if (!laneObj) return;

      const clickedMs = state.currentSongMs + (g.judgeY - my) / g.pxPerMs;
      if (clickedMs < 0) return;

      const mf = msToMeasurePos(clickedMs).measureFloat;
      if (mf < -0.02) return;

      const snap = state.editSnap || 16;
      const snappedTotal = Math.max(0, Math.round(mf * snap) / snap);
      const mIdx = Math.floor(snappedTotal + 1e-7);
      const pos = Number((snappedTotal - mIdx).toFixed(6));

      const existIdx = state.notes.findIndex(
        (n) => n.lane === laneObj.id && n.measure === mIdx && Math.abs(n.pos - pos) < 0.004
      );

      if (e.button === 2 || existIdx >= 0) {
        if (existIdx >= 0) {
          state.notes.splice(existIdx, 1);
          recomputeAllNoteTimings();
          setStatus(`노트 삭제됨 — M${mIdx + 1} (${laneObj.id})`);
        }
        return;
      }

      state.notes.push({
        id: 0,
        measure: mIdx,
        pos,
        raw_pos: pos,
        subdivision: inferSubdivision(pos),
        lane: laneObj.id,
        role: laneObj.role,
        kind: "tap",
        duration: 0,
        time_ms: 0,
        end_time_ms: 0,
      });
      state.totalMeasures = Math.max(state.totalMeasures, mIdx + 1);
      recomputeAllNoteTimings();
      setStatus(`노트 추가됨 — M${mIdx + 1} ${Math.round(pos * snap)}/${snap} (${laneObj.id})`);
    });

    // Image Pan/Zoom + Click-to-Seek on plane chart
    let draggingImg = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragLastX = 0;
    let dragLastY = 0;
    let dragMoved = false;
    el.imageCanvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      draggingImg = true;
      dragMoved = false;
      dragStartX = dragLastX = e.clientX;
      dragStartY = dragLastY = e.clientY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!draggingImg) return;
      const dx = e.clientX - dragLastX;
      const dy = e.clientY - dragLastY;
      if (Math.hypot(e.clientX - dragStartX, e.clientY - dragStartY) > 4) dragMoved = true;
      state.imgPanX += dx;
      state.imgPanY += dy;
      dragLastX = e.clientX;
      dragLastY = e.clientY;
    });
    window.addEventListener("mouseup", (e) => {
      if (!draggingImg) return;
      draggingImg = false;
      if (!dragMoved && e.target === el.imageCanvas) {
        const rect = el.imageCanvas.getBoundingClientRect();
        const ix = (e.clientX - rect.left - state.imgPanX) / state.imgZoom;
        const iy = (e.clientY - rect.top - state.imgPanY) / state.imgZoom;
        const mFloat = imagePosToMeasureFloat(ix, iy);
        if (mFloat != null) {
          const targetMs = measurePosToMs(mFloat);
          seekToMs(targetMs, state.isPlaying);
          setStatus(`평면 채보 이동 — M${String(Math.floor(mFloat) + 1).padStart(3, "0")}`);
        }
      }
    });
    el.imageCanvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = el.imageCanvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const nextZ = Math.max(0.05, Math.min(8.0, state.imgZoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      state.imgPanX = cx - ((cx - state.imgPanX) / state.imgZoom) * nextZ;
      state.imgPanY = cy - ((cy - state.imgPanY) / state.imgZoom) * nextZ;
      state.imgZoom = nextZ;
    }, { passive: false });
    el.chkShowOverlay.addEventListener("change", () => { state.showOverlay = el.chkShowOverlay.checked; });
    el.subdivStatsGrid.addEventListener("click", (e) => {
      const btn = e.target.closest(".stat-cell.stat-clickable, .diag-pill");
      if (!btn) return;
      jumpToStatCategory(btn.dataset.statKey, btn.dataset.statLabel || "", e.shiftKey);
    });

    el.btnImgJumpPlayhead.addEventListener("click", centerImageOnPlayhead);
    el.btnImgFit.addEventListener("click", fitImageViewport);
    el.btnImg100.addEventListener("click", () => { state.imgZoom = 1.0; state.imgPanX = 20; state.imgPanY = 20; });

    // Timeline Scrub
    let scrubbing = false;
    const scrubAt = (clientX) => {
      const rect = el.timelineCanvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      seekToMs(ratio * state.durationMs, state.isPlaying);
    };
    el.timelineCanvas.addEventListener("mousedown", (e) => { scrubbing = true; scrubAt(e.clientX); });
    window.addEventListener("mousemove", (e) => { if (scrubbing) scrubAt(e.clientX); });
    window.addEventListener("mouseup", () => { scrubbing = false; });

    // Transport
    el.btnPlayPause.addEventListener("click", () => (state.isPlaying ? pausePlayback() : startPlayback()));
    el.btnStop.addEventListener("click", () => { pausePlayback(); seekToFirstNotePreview(); });
    el.btnPrevMeas.addEventListener("click", () => {
      const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat);
      seekToMs(Math.max(0, measurePosToMs(Math.max(0, curM - 1))), state.isPlaying);
    });
    el.btnNextMeas.addEventListener("click", () => {
      const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat);
      seekToMs(measurePosToMs(curM + 1), state.isPlaying);
    });

    // Loop & Speed
    el.numLoopA.addEventListener("change", () => { state.loopStartMeasure = Math.max(1, Number(el.numLoopA.value) || 1); });
    el.numLoopB.addEventListener("change", () => { state.loopEndMeasure = Math.max(state.loopStartMeasure, Number(el.numLoopB.value) || 2); });
    el.btnSetLoopA.addEventListener("click", () => {
      const m = Math.max(1, Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat) + 1);
      state.loopStartMeasure = m;
      el.numLoopA.value = m;
      if (state.loopEndMeasure < m) { state.loopEndMeasure = m; el.numLoopB.value = m; }
    });
    el.btnSetLoopB.addEventListener("click", () => {
      const m = Math.max(state.loopStartMeasure, Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat) + 1);
      state.loopEndMeasure = m;
      el.numLoopB.value = m;
    });
    el.btnToggleLoop.addEventListener("click", () => {
      state.loopEnabled = !state.loopEnabled;
      el.btnToggleLoop.textContent = state.loopEnabled ? "반복 ON" : "반복 OFF";
      el.btnToggleLoop.classList.toggle("btn-accent", state.loopEnabled);
    });

    el.speedBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const curMs = getCurrentSongMs();
        state.playbackRate = Number(btn.dataset.rate) || 1.0;
        el.speedBtns.forEach((b) => b.classList.toggle("active", b === btn));
        state.playStartSongMs = curMs;
        if (state.audioCtx) state.playStartCtxTime = state.audioCtx.currentTime;
        if (state.hasSourceMedia) {
          el.videoPlayer.playbackRate = state.playbackRate;
          el.videoPlayer.preservesPitch = true;
        }
        resetSchedulerCursor(curMs);
      });
    });

    // Keyboard Shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (state.isPlaying) pausePlayback();
        else startPlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        const step = e.shiftKey ? 4 : 1;
        const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat);
        seekToMs(Math.max(0, measurePosToMs(Math.max(0, curM - step))), state.isPlaying);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        const step = e.shiftKey ? 4 : 1;
        const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat);
        seekToMs(measurePosToMs(curM + step), state.isPlaying);
      } else if (e.code === "KeyI") {
        el.btnSetLoopA.click();
      } else if (e.code === "KeyO") {
        el.btnSetLoopB.click();
      } else if (e.code === "KeyL") {
        el.btnToggleLoop.click();
      }
    });
  }

  bindEvents();
  requestAnimationFrame(animationLoop);
  loadInitialChart();
})();
