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
    const cands = [
      [4, 0.0002],
      [8, 0.0005],
      [12, 0.0011],
      [16, 0.0008],
      [24, 0.0018],
      [32, 0.0016],
      [48, 0.0029],
      [64, 0.0028],
    ];
    let bestScore = Infinity;
    let bestRd = 192;
    for (const [d, pen] of cands) {
      const k = Math.round(pos * d);
      const err = Math.abs(pos - k / d);
      const maxE = Math.min(tol, 0.28 / d);
      if (err <= maxE) {
        const g = gcd(k, d);
        const rd = d / g;
        const disp = rd <= 2 ? 4 : ((rd === 3 || rd === 6) ? 12 : rd);
        const score = err + (tol <= 0.001 ? 0 : pen);
        if (score < bestScore - 1e-9) {
          bestScore = score;
          bestRd = disp;
        }
      }
    }
    return bestRd;
  }

  const state = {
    mode: "4B",
    difficulty: "SC",
    isManualCvChart: false,

    baseBpm: 170.0,
    offsetMs: 600.0,
    audioLatencyMs: 0.0,
    activeLibraryId: null,
    libraryItems: [],
    libFilterMode: "ALL",
    libSearchText: "",
    bpmChanges: [],
    timingSegsCache: null,
    expandedRamps: new Set(),
    bpmGraphHoverRatio: null,
    bpmGraphAutoZoom: true,
    bpmGraphScrubbing: false,
    bpmGraphView: { startMs: 0, endMs: 16000, zoomed: false, zoomDir: 0, lastTs: 0, dragStartMs: 0, dragEndMs: 16000 },
    bpmContourCache: null,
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
    planeDirection: "bottom_to_top",
    imgZoom: 1.0,
    imgPanX: 0,
    imgPanY: 0,
    showOverlay: true,

    audioCtx: null,
    clapBuffers: {},
    activeClapNodes: new Set(),
    activePreset: "woodblock",
    distinctSide: true,
    metronome: false,
    musicGain: 0.70,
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
    bpmGraphWrap: document.getElementById("bpmGraphWrap"),
    bpmGraphCanvas: document.getElementById("bpmGraphCanvas"),
    lblBpmGraphRange: document.getElementById("lblBpmGraphRange"),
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

  async function clearActiveSourceMedia() {
    state.extractReqId++;
    state.hasSourceMedia = false;
    state.videoMeta = null;
    state.videoRoi = null;
    state.activeLibraryId = null;
    if (el.videoPlayer) {
      el.videoPlayer.pause();
      el.videoPlayer.removeAttribute("src");
      el.videoPlayer.load();
    }
    if (el.numVidStartSec) el.numVidStartSec.value = "";
    if (el.numVidEndSec) el.numVidEndSec.value = "";
    syncContextualPanels();
    if (state.activeTab === "video") switchTab("chart");
    try {
      await fetch("/api/source_media", { method: "DELETE" });
    } catch (_) {}
  }

  function buildTimingSegments() {
    const base = Math.max(1, Number(state.baseBpm) || 160);
    const curOff = Number.isFinite(Number(state.offsetMs)) ? Number(state.offsetMs) : 600;
    const sig = `${base}|${curOff}|`
      + (state.bpmChanges || []).map((b) => `${b.measure}:${b.bpm}:${b.is_bridge ? 1 : 0}:${b.is_ramp_step ? 1 : 0}:${b.ramp_id ?? ""}:${b.ramp_start_measure ?? ""}:${b.ramp_from_bpm ?? ""}`).join(",");
    if (state.timingSegsCache && state.timingSegsCache.sig === sig) {
      return state.timingSegsCache.segs;
    }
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
    let curMs = curOff;
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      if (i > 0) {
        const prev = out[i - 1];
        curMs = prev.startMs + (raw[i].measure - prev.measure) * (60000 / prev.bpm) * 4;
      }
      const dispBpm = (i > 0 && raw[i].isBridge) ? out[i - 1].displayBpm : raw[i].bpm;
      out.push({ ...raw[i], startMs: curMs, displayBpm: dispBpm, sch: null, pchip: null, dispGlide: null, rampDir: 0 });
    }

    // Attach strictly monotonic Schumaker 2-piece linear slowness (`s = 240000 / BPM`) splines
    // across each gradual ramp group: guarantees ZERO mid-ramp BPM reversal/bounce AND O(1)
    // exact closed-form quadratic/sqrt inverse (< 1e-11 ms) while preserving exact knot times!
    for (let i = 0; i < out.length; ) {
      const rid = out[i].rampId;
      if (rid != null && out[i].isRampStep) {
        let j = i;
        while (j + 1 < out.length && out[j + 1].rampId === rid) j++;
        let jPc = i;
        while (jPc < j && out[jPc].isRampStep && !out[jPc].isBridge) jPc++;
        if (jPc - i >= 1 && out[j].rampStartMeasure != null) {
          const fromB = Number(out[j].rampFromBpm ?? out[Math.max(0, i - 1)].displayBpm);
          const toB = Number(out[j].bpm);
          const isAccel = toB >= fromB;
          const rDir = isAccel ? 1 : -1;
          // Build initial spans (merging tied contiguous steps within 0.15 BPM), then apply
          // duration-conserving PAVA pooling in slowness space so any jittery/non-monotonic
          // ramp steps (including legacy saved charts) merge into strictly monotonic spans with
          // 0.00ms total duration error and ZERO PCHIP needle spikes!
          const spans = [];
          for (let k = i; k < jPc; ) {
            let kEnd = k + 1;
            while (kEnd < jPc && Math.abs(out[kEnd].bpm - out[k].bpm) <= 0.15) kEnd++;
            const m0 = out[k].measure;
            const m1 = out[kEnd].measure;
            const t0 = out[k].startMs;
            const t1 = out[kEnd].startMs;
            const dm = m1 - m0;
            const h = t1 - t0;
            if (dm > 1e-9 && h > 1e-3) {
              spans.push({ k0: k, k1: kEnd, m0, m1, t0, t1, dm, h, sa: h / dm });
              while (spans.length >= 2) {
                const sp1 = spans[spans.length - 2];
                const sp2 = spans[spans.length - 1];
                const viol = isAccel ? (sp1.sa <= sp2.sa + 1e-4) : (sp1.sa >= sp2.sa - 1e-4);
                if (!viol) break;
                spans.pop();
                sp1.k1 = sp2.k1;
                sp1.m1 = sp2.m1;
                sp1.t1 = sp2.t1;
                sp1.dm = sp1.m1 - sp1.m0;
                sp1.h = sp1.t1 - sp1.t0;
                sp1.sa = sp1.h / sp1.dm;
              }
            }
            k = kEnd;
          }
          const sFrom = 240000 / Math.max(1, fromB);
          const sTo = 240000 / Math.max(1, toB);
          // Merge any boundary span that overshoots sTo / sFrom back into its neighbor (0.00 BPM overshoot!)
          while (spans.length >= 2 && (isAccel ? (spans[spans.length - 1].sa <= sTo + 1e-4) : (spans[spans.length - 1].sa >= sTo - 1e-4))) {
            const sp2 = spans.pop();
            const sp1 = spans[spans.length - 1];
            sp1.k1 = sp2.k1; sp1.m1 = sp2.m1; sp1.t1 = sp2.t1;
            sp1.dm = sp1.m1 - sp1.m0; sp1.h = sp1.t1 - sp1.t0; sp1.sa = sp1.h / sp1.dm;
          }
          while (spans.length >= 2 && (isAccel ? (spans[0].sa >= sFrom - 1e-4) : (spans[0].sa <= sFrom + 1e-4))) {
            const sp1 = spans.shift();
            const sp2 = spans[0];
            sp2.k0 = sp1.k0; sp2.m0 = sp1.m0; sp2.t0 = sp1.t0;
            sp2.dm = sp2.m1 - sp2.m0; sp2.h = sp2.t1 - sp2.t0; sp2.sa = sp2.h / sp2.dm;
          }
          const M = spans.length;
          if (M >= 1) {
            const sKnot = new Array(M + 1);
            sKnot[0] = isAccel ? Math.max(sFrom, spans[0].sa) : Math.min(sFrom, spans[0].sa);
            sKnot[M] = isAccel ? Math.min(sTo, spans[M - 1].sa) : Math.max(sTo, spans[M - 1].sa);
            for (let idx = 1; idx < M; idx++) {
              const dmL = spans[idx - 1].dm;
              const dmR = spans[idx].dm;
              sKnot[idx] = (dmR * spans[idx - 1].sa + dmL * spans[idx].sa) / Math.max(1e-9, dmL + dmR);
            }
            if (M >= 2) {
              const dInL = Math.abs(sKnot[1] - spans[0].sa);
              if (dInL > 1e-6 && Math.abs(sKnot[0] - spans[0].sa) > 3.5 * dInL) {
                sKnot[0] = spans[0].sa + (isAccel ? 3.5 * dInL : -3.5 * dInL);
              }
              const dInR = Math.abs(spans[M - 1].sa - sKnot[M - 1]);
              if (dInR > 1e-6 && Math.abs(sKnot[M] - spans[M - 1].sa) > 3.5 * dInR) {
                sKnot[M] = spans[M - 1].sa + (isAccel ? -3.5 * dInR : 3.5 * dInR);
              }
            }
            for (let idx = 0; idx < M; idx++) {
              const sp = spans[idx];
              const s0 = sKnot[idx];
              const s1 = sKnot[idx + 1];
              const loS = Math.min(s0, s1);
              const hiS = Math.max(s0, s1);
              if (hiS - loS > 1e-6 && sp.sa > loS + 1e-4 * (hiS - loS) && sp.sa < hiS - 1e-4 * (hiS - loS)) {
                const xi = (s1 - sp.sa) / (s1 - s0);
                const h1 = sp.dm * xi * 0.5 * (s0 + sp.sa);
                const sch = { t0: sp.t0, h: sp.h, m0: sp.m0, dm: sp.dm, s0, sa: sp.sa, s1, xi, h1 };
                for (let kk = sp.k0; kk < sp.k1; kk++) {
                  out[kk].sch = sch;
                  out[kk].rampDir = rDir;
                  if (kk > sp.k0) {
                    const u = Math.max(0, Math.min(1, (out[kk].measure - sp.m0) / sp.dm));
                    const dt = (u <= xi)
                      ? sp.dm * u * (s0 + 0.5 * (sp.sa - s0) * (u / xi))
                      : h1 + sp.dm * (u - xi) * (sp.sa + 0.5 * (s1 - sp.sa) * ((u - xi) / (1 - xi)));
                    out[kk].startMs = sp.t0 + dt;
                  }
                }
              } else {
                const bSpan = Math.max(1, 240000 / sp.sa);
                for (let kk = sp.k0; kk < sp.k1; kk++) {
                  out[kk].bpm = bSpan;
                  out[kk].displayBpm = bSpan;
                  out[kk].rampDir = rDir;
                  if (kk > sp.k0) {
                    out[kk].startMs = sp.t0 + (out[kk].measure - sp.m0) * sp.sa;
                  }
                }
              }
            }
            if (jPc < j && out[jPc].isBridge) {
              const bEndSch = Math.max(1, 240000 / Math.max(1e-6, sKnot[M]));
              const tBr0 = out[jPc].startMs;
              const tBr1 = out[j].startMs;
              if (tBr1 > tBr0 + 1) {
                out[jPc].dispGlide = { t0: tBr0, h: tBr1 - tBr0, b0: bEndSch, b1: toB };
              }
              out[jPc].displayBpm = toB;
              out[jPc].rampDir = rDir;
            }
          }
        }
        i = j + 1;
      } else {
        i++;
      }
    }
    state.timingSegsCache = { sig, segs: out };
    return out;
  }

  function measurePosToMs(mFloat, segs = null) {
    const s = segs || buildTimingSegments();
    let chosen = s[0];
    for (const item of s) {
      if (mFloat >= item.measure - 1e-9) chosen = item;
      else break;
    }
    if (chosen.sch) {
      const { t0, m0, dm, s0, sa, s1, xi, h1 } = chosen.sch;
      const u = Math.max(0, Math.min(1, (mFloat - m0) / dm));
      if (u <= xi) {
        return t0 + dm * u * (s0 + 0.5 * (sa - s0) * (u / xi));
      }
      const v = u - xi;
      return t0 + h1 + dm * v * (sa + 0.5 * (s1 - sa) * (v / (1 - xi)));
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
    if (chosen.sch) {
      const { t0, h, m0, dm, s0, sa, s1, xi, h1 } = chosen.sch;
      const dt = Math.max(0, Math.min(h, ms - t0));
      let u, sCur;
      if (dt <= h1) {
        const c = dt / dm;
        const a = (sa - s0) / xi;
        sCur = Math.sqrt(Math.max(1e-12, s0 * s0 + 2 * a * c));
        u = (2 * c) / (s0 + sCur);
      } else {
        const c = (dt - h1) / dm;
        const a = (s1 - sa) / (1 - xi);
        sCur = Math.sqrt(Math.max(1e-12, sa * sa + 2 * a * c));
        u = xi + (2 * c) / (sa + sCur);
      }
      const smoothBpm = Math.max(1, 240000 / sCur);
      return { measureFloat: m0 + u * dm, bpm: smoothBpm, displayBpm: smoothBpm, rampDir: chosen.rampDir || 0 };
    }
    if (chosen.pchip) {
      const { h, m0, m1, v0, v1 } = chosen.pchip;
      const u = Math.max(0, Math.min(1, (ms - chosen.startMs) / h));
      const u2 = u * u, u3 = u2 * u;
      const mFloat = (2 * u3 - 3 * u2 + 1) * m0 + (u3 - 2 * u2 + u) * h * v0 + (-2 * u3 + 3 * u2) * m1 + (u3 - u2) * h * v1;
      const dmDt = ((6 * u2 - 6 * u) * m0 + (3 * u2 - 4 * u + 1) * h * v0 + (-6 * u2 + 6 * u) * m1 + (3 * u2 - 2 * u) * h * v1) / h;
      const smoothBpm = Math.max(1, dmDt * 240000);
      return { measureFloat: mFloat, bpm: smoothBpm, displayBpm: smoothBpm, rampDir: chosen.rampDir || 0 };
    }
    const msPerMeas = (60000 / chosen.bpm) * 4;
    let dispB = chosen.displayBpm;
    if (chosen.dispGlide) {
      const { t0, h, b0, b1 } = chosen.dispGlide;
      const ug = Math.max(0, Math.min(1, (ms - t0) / Math.max(1e-6, h)));
      dispB = b0 + (b1 - b0) * ug;
    }
    return {
      measureFloat: chosen.measure + (ms - chosen.startMs) / msPerMeas,
      bpm: chosen.bpm,
      displayBpm: dispB,
      rampDir: chosen.rampDir || 0,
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
        n.subdivision = inferSubdivision(n.pos, 0.006);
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
    if (el.bpmGraphWrap) {
      el.bpmGraphWrap.hidden = visSoflanCount === 0;
      if (visSoflanCount === 0) state.bpmGraphHoverRatio = null;
    }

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
    if (!res.ok) return null;
    const arr = await res.arrayBuffer();
    const audioBuf = await state.audioCtx.decodeAudioData(arr);
    state.clapBuffers[preset] = audioBuf;
    return audioBuf;
  }

  async function preloadClapBuffers() {
    await Promise.all(["woodblock", "clap", "rimshot", "click"].map((p) => loadClapBuffer(p)));
  }

  function stopScheduledClaps() {
    for (const src of state.activeClapNodes) {
      try { src.stop(); } catch (_) {}
      try { src.disconnect(); } catch (_) {}
    }
    state.activeClapNodes.clear();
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
    state.activeClapNodes.add(src);
    src.onended = () => {
      state.activeClapNodes.delete(src);
      try { src.disconnect(); } catch (_) {}
      try { gainNode.disconnect(); } catch (_) {}
    };
    src.start(Math.max(state.audioCtx.currentTime, whenCtxSec));
  }

  function getCurrentSongMs() {
    if (!state.isPlaying) return state.currentSongMs;
    if (state.hasSourceMedia && !el.videoPlayer.paused) {
      if (el.videoPlayer.seeking) return state.currentSongMs;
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
    if (state.hasSourceMedia && !el.videoPlayer.paused && el.videoPlayer.seeking) return;
    const nowCtx = state.audioCtx.currentTime;
    const curSongMs = getCurrentSongMs();
    state.currentSongMs = curSongMs;

    let loopEndMs = null;
    if (state.loopEnabled) {
      const segs = buildTimingSegments();
      const loopStartMs = Math.max(0, measurePosToMs(Math.max(0, state.loopStartMeasure - 1), segs));
      loopEndMs = measurePosToMs(Math.max(state.loopStartMeasure, state.loopEndMeasure), segs);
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
    let horizonSongMs = curSongMs + lookaheadWallSec * 1000 * state.playbackRate - lat;
    if (loopEndMs != null) {
      horizonSongMs = Math.min(horizonSongMs, loopEndMs - lat - 0.5);
    }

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
          const hasLeft = chordGroup.some((g) => g.lane === "SL" || g.lane === "TL");
          const hasRight = chordGroup.some((g) => g.lane === "SR" || g.lane === "TR");
          const panLane = (hasLeft && hasRight) ? "BOTH" : special.lane;
          fireClapSample(fireCtxTime, special.role, panLane, chordGroup.length > 1);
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
    stopScheduledClaps();
    if (state.schedulerTimer) {
      clearInterval(state.schedulerTimer);
      state.schedulerTimer = null;
    }
    if (state.hasSourceMedia && !el.videoPlayer.paused) el.videoPlayer.pause();
    el.btnPlayPause.textContent = "재생";
    el.btnPlayPause.classList.remove("playing");
  }

  function seekToMs(targetMs, keepPlaying = state.isPlaying) {
    stopScheduledClaps();
    const clamped = Math.max(0, Math.min(state.durationMs, targetMs));
    state.currentSongMs = clamped;
    state.playStartSongMs = clamped;
    if (state.audioCtx) state.playStartCtxTime = state.audioCtx.currentTime;
    if (state.hasSourceMedia && el.videoPlayer.readyState >= 1) {
      el.videoPlayer.currentTime = clamped / 1000;
    }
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
    state.chartGeom = {
      gx0,
      gx1: curX,
      judgeY,
      pxPerMs,
      pxPerMeasure,
      isXmod,
      curMeasureFloat: curPosInfo.measureFloat,
      laneBounds,
      W,
      H,
    };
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
      const dispBpm = curPosInfo.displayBpm ?? curPosInfo.bpm;
      const isSoflanActive = Math.abs(dispBpm - state.baseBpm) > 0.05;
      ctx.textAlign = "left";
      ctx.font = "600 11px Consolas, monospace";
      ctx.fillStyle = "#cfd4de";
      const titleTag = `${state.mode} GEAR`;
      ctx.fillText(titleTag, hudX, 24);

      const curBpmStr = Math.abs(dispBpm - Math.round(dispBpm)) < 0.05
        ? `${Math.round(dispBpm)} BPM`
        : `${dispBpm.toFixed(1)} BPM`;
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
          const y = state.planeDirection === "top_to_bottom"
            ? (y0 + frac * (y1 - y0))
            : (y1 - frac * (y1 - y0));
          return { col, x0, x1, y0, y1, y };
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
        const frac = state.planeDirection === "top_to_bottom"
          ? Math.max(0, Math.min(1, (iy - y0) / Math.max(1, y1 - y0)))
          : Math.max(0, Math.min(1, (y1 - iy) / Math.max(1, y1 - y0)));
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
    if (state.bpmChanges && state.bpmChanges.some((b) => !b.is_bridge && !b.is_ramp_step)) {
      const contour = getCachedBpmContour(segs, dur);
      if (contour.pts.length >= 2) {
        const span = contour.maxBpm - contour.minBpm;
        const pad = span < 1 ? 10 : Math.max(3, span * 0.14);
        const yMin = Math.max(1, contour.minBpm - pad);
        const yMax = contour.maxBpm + pad;
        ctx.strokeStyle = "rgba(124, 232, 168, 0.72)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        for (let idx = 0; idx < contour.pts.length; idx++) {
          const p = contour.pts[idx];
          const cx = (p.t / dur) * W;
          const cy = 5 + (1 - (p.bpm - yMin) / (yMax - yMin)) * (H - 10);
          if (idx === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        }
        ctx.stroke();
      }
    }
    ctx.strokeStyle = "#f0b24a";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();
    ctx.restore();
  }

  function fmtCompactBpm(v) {
    return Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1);
  }

  function getCachedBpmContour(segs, dur) {
    const sig = `${state.baseBpm}|${state.offsetMs}|${state.hasSourceMedia ? 1 : 0}|${Math.round(dur)}|`
      + (state.bpmChanges || []).map((b) => `${b.measure}:${b.bpm}:${b.is_bridge ? 1 : 0}:${b.is_ramp_step ? 1 : 0}:${b.ramp_id ?? ""}:${b.ramp_start_measure ?? ""}:${b.ramp_from_bpm ?? ""}`).join(",");
    if (state.bpmContourCache && state.bpmContourCache.sig === sig) {
      return state.bpmContourCache;
    }
    const tsSet = [0, dur];
    const N = 180;
    for (let k = 1; k < N; k++) tsSet.push((k / N) * dur);
    for (const seg of segs) {
      if (seg.isBridge) continue;
      const t = seg.startMs;
      if (t > 1 && t < dur - 1) {
        tsSet.push(Math.max(0, t - 0.5));
        tsSet.push(Math.min(dur, t + 0.5));
      }
    }
    tsSet.sort((a, b) => a - b);
    const pts = [];
    let minBpm = Infinity;
    let maxBpm = -Infinity;
    for (let i = 0; i < tsSet.length; i++) {
      const t = tsSet[i];
      if (pts.length > 0 && Math.abs(t - pts[pts.length - 1].t) < 0.25) continue;
      const mp = msToMeasurePos(t, segs);
      const b = mp.displayBpm ?? mp.bpm;
      if (b < minBpm) minBpm = b;
      if (b > maxBpm) maxBpm = b;
      pts.push({ t, bpm: b, rampDir: mp.rampDir || 0 });
    }
    if (!Number.isFinite(minBpm)) {
      minBpm = state.baseBpm;
      maxBpm = state.baseBpm;
    }

    // Precompute merged SOFLAN focus zones for smooth auto-zoom during tempo transitions
    const rawZones = [];
    for (const bc of (state.bpmChanges || [])) {
      if (bc.is_bridge || bc.is_ramp_step) continue;
      const tEnd = measurePosToMs(Number(bc.measure) || 0, segs);
      if (bc.ramp_start_measure != null && Number(bc.ramp_start_measure) < Number(bc.measure) - 1e-4) {
        const tStart = measurePosToMs(Number(bc.ramp_start_measure), segs);
        const dir = Number(bc.bpm) >= Number(bc.ramp_from_bpm ?? state.baseBpm) ? 1 : -1;
        rawZones.push({ startMs: Math.min(tStart, tEnd), endMs: Math.max(tStart, tEnd), dir });
      } else {
        const prevMp = msToMeasurePos(Math.max(0, tEnd - 5), segs);
        const prevB = prevMp.displayBpm ?? prevMp.bpm;
        const dir = Number(bc.bpm) > prevB + 0.05 ? 1 : (Number(bc.bpm) < prevB - 0.05 ? -1 : 0);
        rawZones.push({ startMs: tEnd, endMs: tEnd, dir });
      }
    }
    rawZones.sort((a, b) => a.startMs - b.startMs);
    const zones = [];
    for (const z of rawZones) {
      if (zones.length > 0 && (z.startMs - zones[zones.length - 1].endMs) <= 6500) {
        const last = zones[zones.length - 1];
        last.endMs = Math.max(last.endMs, z.endMs);
        if (last.dir !== z.dir) last.dir = 0;
      } else {
        zones.push({ ...z });
      }
    }
    for (const z of zones) {
      const cSpan = z.endMs - z.startMs;
      const pad = Math.max(2600, Math.min(5200, cSpan * 0.36));
      let ws = Math.max(0, z.startMs - pad);
      let we = Math.min(dur, z.endMs + pad);
      const minW = Math.min(dur, 9200);
      if (we - ws < minW) {
        const mid = 0.5 * (ws + we);
        ws = Math.max(0, mid - 0.5 * minW);
        we = Math.min(dur, ws + minW);
        ws = Math.max(0, we - minW);
      }
      z.winStart = ws;
      z.winEnd = we;
      z.triggerStart = Math.max(0, z.startMs - 2400);
      z.triggerEnd = Math.min(dur, z.endMs + 2200);
    }

    const cached = { sig, pts, minBpm, maxBpm, zones };
    state.bpmContourCache = cached;
    return cached;
  }

  function sampleBpmWindow(segs, vStart, vEnd, steps = 180) {
    const span = Math.max(10, vEnd - vStart);
    const tsSet = [vStart, vEnd];
    for (let k = 1; k < steps; k++) tsSet.push(vStart + (k / steps) * span);
    for (const seg of segs) {
      if (seg.isBridge) continue;
      const t = seg.startMs;
      if (t > vStart + 0.5 && t < vEnd - 0.5) {
        tsSet.push(Math.max(vStart, t - 0.5));
        tsSet.push(Math.min(vEnd, t + 0.5));
      }
    }
    tsSet.sort((a, b) => a - b);
    const pts = [];
    for (let i = 0; i < tsSet.length; i++) {
      const t = tsSet[i];
      if (pts.length > 0 && Math.abs(t - pts[pts.length - 1].t) < 0.25) continue;
      const mp = msToMeasurePos(t, segs);
      pts.push({ t, bpm: mp.displayBpm ?? mp.bpm, rampDir: mp.rampDir || 0 });
    }
    return pts;
  }

  const BPM_GRAPH_PAD_L = 34;
  const BPM_GRAPH_PAD_R = 6;
  const BPM_GRAPH_PAD_T = 8;
  const BPM_GRAPH_PAD_B = 14;

  function renderBpmGraphCanvas(tMs) {
    if (!el.bpmGraphCanvas || !el.bpmGraphWrap || el.bpmGraphWrap.hidden) return;
    const cvs = el.bpmGraphCanvas;
    const dpr = window.devicePixelRatio || 1;
    const dur = Math.max(1000, state.durationMs);
    const segs = buildTimingSegments();
    const contour = getCachedBpmContour(segs, dur);

    // Smoothly animate X-axis focus window & height expansion when entering/leaving SOFLAN zones
    const view = state.bpmGraphView;
    const nowTs = performance.now();
    const dtSec = view.lastTs > 0 ? Math.max(0.001, Math.min(0.1, (nowTs - view.lastTs) / 1000)) : 0.016;
    view.lastTs = nowTs;
    if (view.endMs <= view.startMs + 10 || view.endMs > dur + 500) {
      view.startMs = 0;
      view.endMs = dur;
    }

    let targetStart = 0;
    let targetEnd = dur;
    let wantZoom = false;
    let wantDir = 0;
    if (state.bpmGraphScrubbing) {
      targetStart = view.dragStartMs;
      targetEnd = view.dragEndMs;
      wantZoom = (targetEnd - targetStart) < dur * 0.85;
      wantDir = view.zoomDir;
    } else if (state.bpmGraphAutoZoom && contour.zones && contour.zones.length > 0) {
      const hitZone = contour.zones.find((z) => tMs >= z.triggerStart && tMs <= z.triggerEnd);
      if (hitZone && (hitZone.winEnd - hitZone.winStart) < dur * 0.78) {
        const zSpan = hitZone.winEnd - hitZone.winStart;
        if (zSpan > 22000) {
          // Rolling 16s focus window for very long continuous multi-SOFLAN sections
          let rs = Math.max(hitZone.winStart, tMs - 6500);
          let re = Math.min(hitZone.winEnd, rs + 16500);
          rs = Math.max(hitZone.winStart, re - 16500);
          targetStart = rs;
          targetEnd = re;
        } else {
          targetStart = hitZone.winStart;
          targetEnd = hitZone.winEnd;
        }
        wantZoom = true;
        wantDir = hitZone.dir;
      }
    }

    if (state.bpmGraphScrubbing) {
      view.startMs = targetStart;
      view.endMs = targetEnd;
    } else {
      const alpha = 1 - Math.exp(-dtSec * 8.5);
      view.startMs = Math.abs(targetStart - view.startMs) < 4 ? targetStart : (view.startMs + (targetStart - view.startMs) * alpha);
      view.endMs = Math.abs(targetEnd - view.endMs) < 4 ? targetEnd : (view.endMs + (targetEnd - view.endMs) * alpha);
    }
    view.zoomed = wantZoom;
    view.zoomDir = wantDir;

    cvs.classList.toggle("zoomed", wantZoom);
    cvs.classList.toggle("zoom-accel", wantZoom && wantDir > 0);
    cvs.classList.toggle("zoom-decel", wantZoom && wantDir < 0);

    const rect = cvs.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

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
    const padL = BPM_GRAPH_PAD_L;
    const padR = BPM_GRAPH_PAD_R;
    const padT = BPM_GRAPH_PAD_T;
    const padB = BPM_GRAPH_PAD_B;
    const plotW = Math.max(10, W - padL - padR);
    const plotH = Math.max(10, H - padT - padB);

    ctx.fillStyle = "#0e1013";
    ctx.fillRect(0, 0, W, H);

    const vStart = Math.max(0, Math.min(dur - 10, view.startMs));
    const vEnd = Math.max(vStart + 10, Math.min(dur, view.endMs));
    const vSpan = vEnd - vStart;
    const isWindowZoomed = vSpan < dur * 0.96;

    const pts = isWindowZoomed ? sampleBpmWindow(segs, vStart, vEnd, 180) : contour.pts;
    const rawMin = contour.minBpm;
    const rawMax = contour.maxBpm;
    const span = rawMax - rawMin;
    const yPad = span < 1 ? Math.max(10, rawMin * 0.1) : Math.max(4, span * 0.14);
    const yMin = Math.max(1, rawMin - yPad);
    const yMax = rawMax + yPad;

    const msToX = (ms) => padL + ((ms - vStart) / vSpan) * plotW;
    const bpmToY = (b) => padT + (1 - (b - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    // Plot box subtle inner border
    ctx.strokeStyle = "#1e2229";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

    // Clip plotted regions strictly inside plot box
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Ramp bands & discrete step markers behind curve
    if (state.bpmChanges && state.bpmChanges.length > 0) {
      for (const bc of state.bpmChanges) {
        if (bc.is_bridge || bc.is_ramp_step) continue;
        const bx = msToX(measurePosToMs(bc.measure, segs));
        if (bc.ramp_start_measure != null && Number(bc.ramp_start_measure) < Number(bc.measure) - 1e-4) {
          const bx0 = msToX(measurePosToMs(Number(bc.ramp_start_measure), segs));
          const isAccel = Number(bc.bpm) >= Number(bc.ramp_from_bpm ?? state.baseBpm);
          const rx0 = Math.max(padL, bx0);
          const rx1 = Math.min(padL + plotW, bx);
          if (rx1 > rx0) {
            ctx.fillStyle = isAccel ? "rgba(34, 201, 151, 0.14)" : "rgba(77, 166, 255, 0.14)";
            ctx.fillRect(rx0, padT, rx1 - rx0, plotH);
            ctx.fillStyle = isAccel ? "#22c997" : "#4da6ff";
            ctx.fillRect(rx0, padT, rx1 - rx0, 2);
          }
          continue;
        }
        if (bx >= padL && bx <= padL + plotW) {
          ctx.save();
          ctx.strokeStyle = "rgba(46, 194, 107, 0.34)";
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.moveTo(Math.round(bx) + 0.5, padT);
          ctx.lineTo(Math.round(bx) + 0.5, padT + plotH);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // Loop range highlight
    if (state.loopEnabled) {
      const lx0 = Math.max(padL, msToX(Math.max(0, measurePosToMs(state.loopStartMeasure - 1, segs))));
      const lx1 = Math.min(padL + plotW, msToX(measurePosToMs(state.loopEndMeasure, segs)));
      if (lx1 > lx0) {
        ctx.fillStyle = "rgba(212, 148, 42, 0.13)";
        ctx.fillRect(lx0, padT, lx1 - lx0, plotH);
      }
    }

    // Subtle vertical measure gridlines when zoomed in
    if (isWindowZoomed) {
      const mStart = Math.max(0, Math.floor(msToMeasurePos(vStart, segs).measureFloat));
      const mEnd = Math.ceil(msToMeasurePos(vEnd, segs).measureFloat);
      const mStep = (mEnd - mStart) > 18 ? 4 : ((mEnd - mStart) > 9 ? 2 : 1);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.045)";
      ctx.lineWidth = 1;
      for (let m = Math.ceil(mStart / mStep) * mStep; m <= mEnd; m += mStep) {
        const mx = Math.round(msToX(measurePosToMs(m, segs))) + 0.5;
        if (mx <= padL + 1 || mx >= padL + plotW - 1) continue;
        ctx.beginPath();
        ctx.moveTo(mx, padT);
        ctx.lineTo(mx, padT + plotH);
        ctx.stroke();
      }
    }

    // Subtle vertical gradient fill under BPM curve
    if (pts.length >= 2) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(msToX(pts[0].t), padT + plotH);
      for (const p of pts) ctx.lineTo(msToX(p.t), bpmToY(p.bpm));
      ctx.lineTo(msToX(pts[pts.length - 1].t), padT + plotH);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, "rgba(78, 228, 184, 0.20)");
      grad.addColorStop(1, "rgba(78, 228, 184, 0.01)");
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();

      // Color-coded BPM contour stroke (mint=accel, sky=decel, emerald=plateau)
      ctx.lineWidth = isWindowZoomed ? 2.1 : 1.75;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      let runDir = pts[0].rampDir;
      ctx.beginPath();
      ctx.moveTo(msToX(pts[0].t), bpmToY(pts[0].bpm));
      for (let i = 1; i < pts.length; i++) {
        const p = pts[i];
        const prev = pts[i - 1];
        const segDir = p.rampDir !== 0 ? p.rampDir : prev.rampDir;
        const x = msToX(p.t);
        const y = bpmToY(p.bpm);
        if (segDir !== runDir) {
          ctx.strokeStyle = runDir > 0 ? "#34dca8" : (runDir < 0 ? "#5eb2ff" : "#76d88a");
          ctx.stroke();
          runDir = segDir;
          ctx.beginPath();
          ctx.moveTo(msToX(prev.t), bpmToY(prev.bpm));
          ctx.lineTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.strokeStyle = runDir > 0 ? "#34dca8" : (runDir < 0 ? "#5eb2ff" : "#76d88a");
      ctx.stroke();
    }

    // Mini overview range bar at bottom inside plot when zoomed in (shows slice of full song)
    if (isWindowZoomed) {
      const ovY = padT + plotH - 2;
      const ovX0 = padL + (vStart / dur) * plotW;
      const ovW = Math.max(8, (vSpan / dur) * plotW);
      ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
      ctx.fillRect(padL, ovY, plotW, 2);
      ctx.fillStyle = wantDir > 0 ? "rgba(52, 220, 168, 0.65)" : (wantDir < 0 ? "rgba(94, 178, 255, 0.65)" : "rgba(240, 178, 74, 0.65)");
      ctx.fillRect(ovX0, ovY, ovW, 2);
    }

    ctx.restore(); // end plot clip

    // Horizontal reference gridlines & Y-axis BPM ticks
    const yTicks = [{ val: rawMax, isBase: false }];
    const baseB = Number(state.baseBpm) || rawMin;
    if (span >= 4) {
      if (baseB > rawMin + span * 0.18 && baseB < rawMax - span * 0.18) {
        yTicks.push({ val: baseB, isBase: true });
      } else {
        yTicks.push({ val: 0.5 * (rawMin + rawMax), isBase: false });
      }
      yTicks.push({ val: rawMin, isBase: false });
    }
    ctx.font = "9.5px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tk of yTicks) {
      const yy = Math.round(bpmToY(tk.val)) + 0.5;
      ctx.save();
      ctx.strokeStyle = tk.isBase ? "rgba(212, 148, 42, 0.32)" : "rgba(255, 255, 255, 0.07)";
      ctx.lineWidth = 1;
      if (tk.isBase) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + plotW, yy);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = tk.isBase ? "#d8a856" : "#7e8694";
      ctx.fillText(fmtCompactBpm(tk.val), padL - 4, yy);
    }

    // Bottom compact measure axis labels reflecting current visible window
    const startM = Math.max(1, Math.floor(msToMeasurePos(vStart, segs).measureFloat) + 1);
    const midM = Math.max(1, Math.round(msToMeasurePos(vStart + vSpan * 0.5, segs).measureFloat) + 1);
    const endM = Math.max(startM, Math.ceil(msToMeasurePos(vEnd, segs).measureFloat));
    ctx.font = "9px Consolas, monospace";
    ctx.fillStyle = isWindowZoomed ? "#9ba4b4" : "#69707d";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(`M${startM}`, padL, padT + plotH + 3);
    ctx.textAlign = "center";
    ctx.fillText(`M${midM}`, padL + plotW * 0.5, padT + plotH + 3);
    ctx.textAlign = "right";
    ctx.fillText(`M${endM}`, padL + plotW, padT + plotH + 3);

    // Current playback position playhead + dot (+ live BPM tag when zoomed!)
    const curMp = msToMeasurePos(tMs, segs);
    const curBpm = curMp.displayBpm ?? curMp.bpm;
    const curX = msToX(tMs);
    const curY = bpmToY(curBpm);
    if (curX >= padL - 1 && curX <= padL + plotW + 1) {
      ctx.strokeStyle = "#f0b24a";
      ctx.lineWidth = isWindowZoomed ? 1.5 : 1.25;
      ctx.beginPath();
      ctx.moveTo(curX, padT);
      ctx.lineTo(curX, padT + plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(curX, curY, isWindowZoomed ? 3.8 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "#f0b24a";
      ctx.fill();
      ctx.strokeStyle = "#0e1013";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      if (isWindowZoomed && state.bpmGraphHoverRatio == null) {
        const tag = curBpm.toFixed(1);
        ctx.font = "600 10px Consolas, monospace";
        const tw = ctx.measureText(tag).width + 8;
        const th = 14;
        const placeLeft = curX + 8 + tw > padL + plotW - 2;
        const bx = placeLeft ? Math.max(padL + 2, curX - 8 - tw) : (curX + 8);
        const by = Math.max(padT + 2, Math.min(padT + plotH - th - 4, curY - th * 0.5));
        ctx.fillStyle = "rgba(18, 21, 26, 0.88)";
        ctx.fillRect(bx, by, tw, th);
        ctx.strokeStyle = "rgba(240, 178, 74, 0.65)";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, th - 1);
        ctx.fillStyle = "#ffd98c";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, bx + 4, by + th * 0.5 + 0.5);
      }
    }

    // Hover crosshair + live M### · BPM readout
    if (state.bpmGraphHoverRatio != null) {
      const hMs = Math.max(0, Math.min(dur, vStart + state.bpmGraphHoverRatio * vSpan));
      const hMp = msToMeasurePos(hMs, segs);
      const hBpm = hMp.displayBpm ?? hMp.bpm;
      const hx = msToX(hMs);
      const hy = bpmToY(hBpm);
      ctx.save();
      ctx.strokeStyle = "rgba(255, 240, 196, 0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();
      ctx.restore();
      ctx.beginPath();
      ctx.arc(hx, hy, 3.0, 0, Math.PI * 2);
      ctx.fillStyle = "#fff1c7";
      ctx.fill();
      if (el.lblBpmGraphRange) {
        const hmIdx = Math.max(1, Math.floor(hMp.measureFloat) + 1);
        el.lblBpmGraphRange.textContent = `M${String(hmIdx).padStart(3, "0")} · ${hBpm.toFixed(1)} BPM`;
        el.lblBpmGraphRange.classList.add("hovering");
      }
    } else if (el.lblBpmGraphRange) {
      el.lblBpmGraphRange.textContent = `${fmtCompactBpm(rawMin)} ~ ${fmtCompactBpm(rawMax)} BPM`;
      el.lblBpmGraphRange.classList.remove("hovering");
    }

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
    renderBpmGraphCanvas(tMs);
    updateTransportReadout(tMs);
    requestAnimationFrame(animationLoop);
  }

  async function applyParsedChart(parsed) {
    state.mode = parsed.mode || state.mode;
    el.modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));

    state.isVideoChart = parsed.layout_style === "video_kymograph";
    state.isManualCvChart = parsed.layout_style !== "dom_exact" && parsed.layout_style !== "json_loaded" && !state.isVideoChart;
    state.planeDirection = (!state.isVideoChart && parsed.direction === "top_to_bottom") ? "top_to_bottom" : "bottom_to_top";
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
    state.bpmContourCache = null;
    state.bpmGraphHoverRatio = null;
    state.bpmGraphView.startMs = 0;
    state.bpmGraphView.endMs = state.durationMs;
    state.bpmGraphView.zoomed = false;
    // Clamp A-B loop bounds safely to the newly loaded chart's measure range
    if (state.loopStartMeasure > state.totalMeasures) {
      state.loopStartMeasure = 1;
      state.loopEndMeasure = Math.min(4, state.totalMeasures);
      if (state.loopEnabled) {
        state.loopEnabled = false;
        el.btnToggleLoop.textContent = "반복 OFF";
        el.btnToggleLoop.classList.remove("btn-accent");
      }
    } else if (state.loopEndMeasure > state.totalMeasures) {
      state.loopEndMeasure = state.totalMeasures;
    }
    el.numLoopA.value = state.loopStartMeasure;
    el.numLoopB.value = state.loopEndMeasure;
  }

  async function reparseCurrentImage() {
    if (!state.chartImg) return;
    setStatus("수동 이미지 분석 중...");
    try {
      const payload = {
        mode: state.mode,
        base_bpm: Number(el.numBpm.value) || 160,
        offset_ms: state.hasSourceMedia ? state.offsetMs : 600,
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
      const data = await readJsonSafe(res, "분석 실패");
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
        if (item.ramp_id == null) item.ramp_id = nextRampId();
        const rid = item.ramp_id;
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
        state.bpmChanges.sort((a, b) => a.measure - b.measure);
        renderSoflanList();
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });
    el.bpmChangeList.querySelectorAll("[data-soflan-b]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const clampedBpm = Math.max(10, Math.min(999, Number(inp.value) || 160));
        state.bpmChanges[Number(inp.dataset.soflanB)].bpm = clampedBpm;
        inp.value = String(clampedBpm);
        recomputeAllNoteTimings(true);
        schedulePlanePreviewRefresh();
      });
    });
    el.bpmChangeList.querySelectorAll("[data-soflan-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const delIdx = Number(btn.dataset.soflanDel);
        const delItem = state.bpmChanges[delIdx];
        state.bpmChanges.splice(delIdx, 1);
        // Clean up any immediately preceding internal phase bridge attached to the deleted SOFLAN (never touch another ramp's bridge!)
        if (delItem && delIdx > 0) {
          const prev = state.bpmChanges[delIdx - 1];
          if (prev && prev.is_bridge && !prev.ramp_id && Math.abs((delItem.measure || 0) - (prev.measure || 0)) <= 2.05) {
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
        const arr = findRampArrival(rid);
        const rStart = arr ? Number(arr.ramp_start_measure ?? arr.measure) : null;
        state.expandedRamps.delete(rid);
        state.bpmChanges = state.bpmChanges.filter((b) => {
          if (b.ramp_id === rid) return false;
          if (rStart != null && b.is_bridge && b.measure <= rStart + 0.05 && (rStart - b.measure) <= 2.05) return false;
          return true;
        });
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
      const effOffset = Number.isFinite(Number(state.offsetMs)) ? Number(state.offsetMs) : 600;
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
    await clearActiveSourceMedia();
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
      if (el.videoPlayer.readyState >= 1) {
        r();
        return;
      }
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(tmo);
        r();
      };
      const tmo = setTimeout(done, 3000);
      el.videoPlayer.onloadedmetadata = done;
      el.videoPlayer.onerror = done;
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
    state.activeLibraryId = null;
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
      } else {
        state.chartImg = null;
        if (el.lblImageInfo) el.lblImageInfo.textContent = "원본 평면 채보 (추출된 노트 없음)";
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
  let planePreviewReqId = 0;
  function schedulePlanePreviewRefresh() {
    if (state.isManualCvChart || !state.notes.length) return;
    clearTimeout(planeRefreshTimer);
    planeRefreshTimer = setTimeout(() => {
      refreshPlaneChartPreview();
    }, 180);
  }

  async function refreshPlaneChartPreview() {
    if (!state.notes.length) return;
    const reqId = ++planePreviewReqId;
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
      if (reqId !== planePreviewReqId) return;
      const data = await readJsonSafe(res, "평면 채보 렌더 실패");
      if (reqId !== planePreviewReqId) return;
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
    const cleaned = rawTitle.replace(/[\\/:*?"<>|\x00-\x1f]/g, "").replace(/\s+/g, " ").trim().replace(/^\.+|\.+$/g, "").slice(0, 80);
    const safeBase = /^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$/i.test(cleaned) ? `${cleaned}_chart` : cleaned;
    const baseName = safeBase || `chart_${state.mode}`;
    const fname = baseName.toUpperCase().includes(state.mode) ? `${baseName}.json` : `${baseName}_${state.mode}.json`;
    const payload = {
      format: "djmax_chart_clap_v1",
      title: rawTitle,
      mode: state.mode,
      base_bpm: state.baseBpm,
      offset_ms: state.offsetMs,
      clap_offset_ms: state.audioLatencyMs || 0,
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
      if (!data || typeof data !== "object" || !Array.isArray(data.notes) || !data.notes.length) {
        throw new Error("유효한 채보 JSON이 아닙니다.");
      }
      await clearActiveSourceMedia();
      if (data.title) el.inputExportTitle.value = String(data.title);
      else {
        const meta = extractMetaFromFilename(file.name);
        if (meta.title) el.inputExportTitle.value = meta.title;
      }
      const rawMode = String(data.mode || state.mode).toUpperCase();
      const safeMode = ["4B", "5B", "6B", "8B"].includes(rawMode) ? rawMode : state.mode;
      const rawBpm = Number(data.base_bpm);
      const safeBpm = (Number.isFinite(rawBpm) && rawBpm >= 10 && rawBpm <= 999) ? rawBpm : 160;
      const rawOff = Number(data.offset_ms);
      const safeOff = (data.offset_ms != null && Number.isFinite(rawOff)) ? rawOff : 600;
      const isVidCh = Boolean(data.is_video_chart);
      const saneNotes = [];
      let maxM = 1;
      for (const rawN of data.notes) {
        if (!rawN || typeof rawN !== "object") continue;
        const lane = String(rawN.lane ?? "1");
        const role = rawN.role || (lane === "SL" || lane === "SR" ? "side" : (lane === "TL" || lane === "TR" ? "trigger" : "main"));
        const measure = Math.max(0, Math.floor(Number(rawN.measure) || 0));
        const pos = Math.max(0, Math.min(0.999999, Number(rawN.pos) || 0));
        const duration = Math.max(0, Number(rawN.duration) || 0);
        const kind = rawN.kind === "long" || duration > 0 ? "long" : "tap";
        const tMs = Number(rawN.time_ms);
        const eMs = Number(rawN.end_time_ms);
        const hasValidT = Number.isFinite(tMs) && tMs >= 0;
        const endM = Math.ceil(measure + pos + duration - 1e-4);
        if (endM > maxM) maxM = endM;
        saneNotes.push({
          ...rawN,
          lane,
          role,
          measure,
          pos,
          duration,
          kind,
          subdivision: Number(rawN.subdivision) || inferSubdivision(pos),
          time_ms: hasValidT ? tMs : 0,
          end_time_ms: Number.isFinite(eMs) && eMs >= (hasValidT ? tMs : 0) ? eMs : (hasValidT ? tMs : 0),
        });
      }
      if (!saneNotes.length) throw new Error("유효한 노트가 없는 JSON입니다.");
      const allHaveTime = saneNotes.every((n) => Number.isFinite(Number(n.time_ms)) && n.time_ms > 0);
      const rawTotalM = Number(data.total_measures);
      const safeTotalM = Math.max(maxM, (Number.isFinite(rawTotalM) && rawTotalM >= 1) ? Math.round(rawTotalM) : maxM);
      if (data.clap_offset_ms != null && Number.isFinite(Number(data.clap_offset_ms))) {
        applyClapSyncMs(Number(data.clap_offset_ms), false);
      }
      await applyParsedChart({
        mode: safeMode,
        base_bpm: safeBpm,
        offset_ms: safeOff,
        bpm_changes: Array.isArray(data.bpm_changes) ? data.bpm_changes : [],
        total_measures: safeTotalM,
        layout_style: (isVidCh && allHaveTime) ? "video_kymograph" : "json_loaded",
        columns: [],
        notes: saneNotes,
      });
      // Also render flat plane chart PNG preview for the loaded JSON without polluting exports/
      await refreshPlaneChartPreview();
      switchTab("chart");
      seekToFirstNotePreview();
      setStatus(`채보 JSON 불러옴: ${file.name} (${saneNotes.length.toLocaleString()} notes · ${safeBpm} BPM)`);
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
      const existingItem = state.activeLibraryId
        ? state.libraryItems.find((it) => it.id === state.activeLibraryId)
        : null;
      const updateId = (existingItem && existingItem.title === title) ? state.activeLibraryId : undefined;
      const res = await fetch("/api/library/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...(updateId ? { id: updateId } : {}),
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
      const actionVerb = updateId ? "업데이트됨" : "저장됨";
      setStatus(`보관함에 ${actionVerb}: [${data.item.mode}] ${data.item.title}${vidNote}`);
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
        el.videoPlayer.volume = Math.min(1.0, state.musicGain);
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
      const data = await readJsonSafe(res, "이름 변경 실패");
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
      if (state.activeLibraryId === item.id) {
        state.activeLibraryId = null;
        if (item.has_video && state.hasSourceMedia) {
          pausePlayback();
          state.hasSourceMedia = false;
          state.videoMeta = null;
          state.videoRoi = null;
          el.videoPlayer.removeAttribute("src");
          el.videoPlayer.load();
          syncContextualPanels();
          if (state.activeTab === "video") switchTab("chart");
        }
      }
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
        updateStatsPanel();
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
      let handled = 0;
      for (const f of files) {
        if (/\.json$/i.test(f.name)) {
          handled++;
          await loadChartJsonFile(f);
        } else if (f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp)$/i.test(f.name)) {
          handled++;
          await uploadAndParseChartBlob(f, f.name);
        } else if (f.type.startsWith("video/") || /\.(mp4|webm|mkv|mov|avi|flv|ts|m4v)$/i.test(f.name)) {
          handled++;
          await uploadGameplayVideoFile(f);
        }
      }
      if (files.length > 0 && handled === 0) {
        setStatus("지원하지 않는 파일 형식입니다 (영상 .mp4/.mkv/.webm, 평면 채보 이미지, 채보 .json 지원).");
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
      try {
        const res = await fetch(`/api/upload/custom_clap?filename=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
        const data = await readJsonSafe(res, "WAV 업로드 실패");
        if (!res.ok) throw new Error(data.detail || "WAV 파일을 읽을 수 없습니다.");
        el.lblCustomWav.textContent = file.name;
        await ensureAudioContext();
        await loadClapBuffer("custom", true);
        fireClapSample(state.audioCtx.currentTime, "main", "1");
        setStatus(`커스텀 클랩 WAV 적용됨: ${file.name}`);
      } catch (err) {
        setStatus(`커스텀 WAV 오류: ${err.message}`);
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
    el.videoPlayer.addEventListener("loadedmetadata", () => {
      if (state.hasSourceMedia && Number.isFinite(el.videoPlayer.duration) && el.videoPlayer.duration > 0) {
        const vidMs = el.videoPlayer.duration * 1000;
        if (vidMs > state.durationMs + 50) {
          const wasFull = !state.bpmGraphView.zoomed;
          state.durationMs = vidMs;
          state.bpmContourCache = null;
          if (wasFull) {
            state.bpmGraphView.startMs = 0;
            state.bpmGraphView.endMs = state.durationMs;
          }
        }
        // Apply pending seek position once metadata is ready (prevents stuck 0.00s frame on library load)
        if (!state.isPlaying && state.currentSongMs > 0) {
          const tgtSec = Math.min(el.videoPlayer.duration, state.currentSongMs / 1000);
          if (Math.abs((el.videoPlayer.currentTime || 0) - tgtSec) > 0.05) {
            el.videoPlayer.currentTime = tgtSec;
          }
        }
      }
    });

    el.videoPlayer.addEventListener("ended", () => {
      if (state.isPlaying && state.audioCtx) {
        const endMs = (Number.isFinite(el.videoPlayer.duration) && el.videoPlayer.duration > 0)
          ? el.videoPlayer.duration * 1000
          : (el.videoPlayer.currentTime * 1000);
        state.currentSongMs = endMs;
        state.playStartSongMs = endMs;
        state.playStartCtxTime = state.audioCtx.currentTime;
      }
    });
    el.videoPlayer.addEventListener("seeked", () => {
      if (state.hasSourceMedia && state.isPlaying && state.audioCtx && !el.videoPlayer.paused) {
        const syncedMs = el.videoPlayer.currentTime * 1000;
        state.currentSongMs = syncedMs;
        state.playStartSongMs = syncedMs;
        state.playStartCtxTime = state.audioCtx.currentTime;
        resetSchedulerCursor(syncedMs);
      }
    });
    el.videoPlayer.addEventListener("error", () => {
      if (state.hasSourceMedia && el.videoPlayer.getAttribute("src")) {
        setStatus("브라우저가 이 영상 코덱의 미리보기 재생을 지원하지 않습니다 — 채보·클랩 재생과 MP4 내보내기는 정상 동작합니다.");
      }
    });

    // Interactive Video Gear ROI Drag Handles (left/right/top/judgment-line/move)
    let roiDragMode = null;
    let roiStartMouse = null;
    let roiStartBox = null;
    el.videoOverlayCanvas.addEventListener("mousedown", (e) => {
      if (!state.videoRoi || !state.showVideoRoi || e.button !== 0) return;
      const { rect, scale, ox, oy } = getVideoDisplayRect();
      if (!scale || !Number.isFinite(scale) || scale <= 0) return;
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
      if (!scale || !Number.isFinite(scale) || scale <= 0) return;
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
    window.addEventListener("blur", () => { roiDragMode = null; });

    // Tempo & SOFLAN
    el.numBpm.addEventListener("change", () => {
      const clampedBpm = Math.max(10, Math.min(999, Number(el.numBpm.value) || 160));
      state.baseBpm = clampedBpm;
      el.numBpm.value = String(clampedBpm);
      recomputeAllNoteTimings(true);
      schedulePlanePreviewRefresh();
    });
    el.btnToggleSoflan.addEventListener("click", () => {
      el.soflanWrap.hidden = !el.soflanWrap.hidden;
    });
    el.btnAddBpmChange.addEventListener("click", () => {
      const wasHidden = el.bpmGraphWrap ? el.bpmGraphWrap.hidden : false;
      el.soflanWrap.hidden = false;
      let curM = Math.max(1, Math.floor(msToMeasurePos(state.currentSongMs).measureFloat));
      while (state.bpmChanges.some((b) => Math.abs((b.measure || 0) - curM) < 1e-4)) {
        curM += 1;
      }
      state.bpmChanges.push({ measure: curM, bpm: state.baseBpm });
      state.bpmChanges.sort((a, b) => a.measure - b.measure);
      renderSoflanList();
      recomputeAllNoteTimings(true);
      if (wasHidden) {
        state.bpmGraphView.startMs = 0;
        state.bpmGraphView.endMs = state.durationMs;
        state.bpmGraphView.zoomed = false;
      }
      schedulePlanePreviewRefresh();
    });
    if (el.btnAddBpmRamp) {
      el.btnAddBpmRamp.addEventListener("click", () => {
        const wasHidden = el.bpmGraphWrap ? el.bpmGraphWrap.hidden : false;
        el.soflanWrap.hidden = false;
        const pos = msToMeasurePos(state.currentSongMs);
        let curM = Math.max(1, Math.floor(pos.measureFloat));
        while (state.bpmChanges.some((b) => (b.measure || 0) >= curM - 1e-4 && (b.measure || 0) <= curM + 2.0 + 1e-4)) {
          curM += 1;
        }
        const curB = Number(pos.displayBpm ?? pos.bpm ?? state.baseBpm);
        const targetB = curB >= 990 ? Math.max(10, Math.round(curB - 20)) : Math.min(999, Math.round(curB + 20));
        const rid = nextRampId();
        rebuildLinearRamp(rid, curM, curM + 2, curB, targetB);
        renderSoflanList();
        recomputeAllNoteTimings(true);
        if (wasHidden) {
          state.bpmGraphView.startMs = 0;
          state.bpmGraphView.endMs = state.durationMs;
          state.bpmGraphView.zoomed = false;
        }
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
      const clampedSpd = Math.max(0.4, Math.min(10, Number(el.numScrollSpeed.value) || 2.4));
      state.scrollSpeed = clampedSpd;
      el.numScrollSpeed.value = String(clampedSpd);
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

      let mf;
      if (g.isXmod && g.pxPerMeasure > 0) {
        mf = g.curMeasureFloat + (g.judgeY - my) / g.pxPerMeasure;
      } else {
        const clickedMs = state.currentSongMs + (g.judgeY - my) / g.pxPerMs;
        if (clickedMs < 0) return;
        mf = msToMeasurePos(clickedMs).measureFloat;
      }
      if (mf < -0.02) return;

      const snap = state.editSnap || 16;
      const snappedTotal = Math.max(0, Math.round(mf * snap) / snap);
      const mIdx = Math.floor(snappedTotal + 1e-7);
      const pos = Number((snappedTotal - mIdx).toFixed(6));

      const delTolM = Math.max(0.008, 0.35 / snap);
      let existIdx = -1;
      let bestDistM = delTolM;
      for (let i = 0; i < state.notes.length; i++) {
        const n = state.notes[i];
        if (n.lane !== laneObj.id) continue;
        const dm = Math.abs(((n.measure || 0) + (n.pos || 0)) - snappedTotal);
        if (dm < bestDistM) {
          bestDistM = dm;
          existIdx = i;
        }
      }

      if (e.button === 2 || existIdx >= 0) {
        if (existIdx >= 0) {
          state.notes.splice(existIdx, 1);
          recomputeAllNoteTimings();
          schedulePlanePreviewRefresh();
          setStatus(`노트 삭제됨 — M${mIdx + 1} (${laneObj.id})`);
        }
        return;
      }

      const hitMs = Math.max(0, Number(measurePosToMs(mIdx + pos).toFixed(2)));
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
        time_ms: hitMs,
        end_time_ms: hitMs,
      });
      state.totalMeasures = Math.max(state.totalMeasures, mIdx + 1);
      recomputeAllNoteTimings();
      schedulePlanePreviewRefresh();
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
    window.addEventListener("blur", () => {
      scrubbing = false;
      draggingImg = false;
      if (state.bpmGraphScrubbing) {
        state.bpmGraphScrubbing = false;
        state.bpmGraphHoverRatio = null;
      }
    });

    // Interactive BPM Flow Graph Scrub & Hover Readout
    if (el.bpmGraphCanvas) {
      const bpmGraphRatioAt = (clientX) => {
        const rect = el.bpmGraphCanvas.getBoundingClientRect();
        const plotW = Math.max(1, rect.width - BPM_GRAPH_PAD_L - BPM_GRAPH_PAD_R);
        return Math.max(0, Math.min(1, (clientX - rect.left - BPM_GRAPH_PAD_L) / plotW));
      };
      const bpmGraphMsAt = (r) => {
        const dur = Math.max(1000, state.durationMs);
        const vStart = state.bpmGraphScrubbing ? state.bpmGraphView.dragStartMs : state.bpmGraphView.startMs;
        const vEnd = state.bpmGraphScrubbing ? state.bpmGraphView.dragEndMs : state.bpmGraphView.endMs;
        const span = Math.max(10, vEnd - vStart);
        return Math.max(0, Math.min(dur, vStart + r * span));
      };
      el.bpmGraphCanvas.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        const dur = Math.max(1000, state.durationMs);
        state.bpmGraphScrubbing = true;
        state.bpmGraphView.dragStartMs = Math.max(0, Math.min(dur - 10, state.bpmGraphView.startMs));
        state.bpmGraphView.dragEndMs = Math.max(state.bpmGraphView.dragStartMs + 10, Math.min(dur, state.bpmGraphView.endMs));
        const r = bpmGraphRatioAt(e.clientX);
        state.bpmGraphHoverRatio = r;
        seekToMs(bpmGraphMsAt(r), state.isPlaying);
      });
      el.bpmGraphCanvas.addEventListener("mousemove", (e) => {
        state.bpmGraphHoverRatio = bpmGraphRatioAt(e.clientX);
      });
      el.bpmGraphCanvas.addEventListener("mouseleave", () => {
        if (!state.bpmGraphScrubbing) state.bpmGraphHoverRatio = null;
      });
      window.addEventListener("mousemove", (e) => {
        if (!state.bpmGraphScrubbing) return;
        const r = bpmGraphRatioAt(e.clientX);
        state.bpmGraphHoverRatio = r;
        seekToMs(bpmGraphMsAt(r), state.isPlaying);
      });
      window.addEventListener("mouseup", () => {
        if (state.bpmGraphScrubbing) {
          state.bpmGraphScrubbing = false;
          if (!el.bpmGraphCanvas.matches(":hover")) state.bpmGraphHoverRatio = null;
        }
      });
    }

    // Transport
    el.btnPlayPause.addEventListener("click", () => (state.isPlaying ? pausePlayback() : startPlayback()));
    el.btnStop.addEventListener("click", () => { pausePlayback(); seekToFirstNotePreview(); });
    el.btnPrevMeas.addEventListener("click", () => {
      const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat + 1e-3);
      seekToMs(Math.max(0, measurePosToMs(Math.max(0, curM - 1))), state.isPlaying);
    });
    el.btnNextMeas.addEventListener("click", () => {
      const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat + 1e-3);
      seekToMs(measurePosToMs(curM + 1), state.isPlaying);
    });

    // Loop & Speed
    el.numLoopA.addEventListener("change", () => {
      const maxM = Math.max(1, state.totalMeasures || 1);
      const a = Math.max(1, Math.min(maxM, Math.round(Number(el.numLoopA.value) || 1)));
      state.loopStartMeasure = a;
      el.numLoopA.value = String(a);
      if (state.loopEndMeasure < a) {
        state.loopEndMeasure = a;
        el.numLoopB.value = String(a);
      }
    });
    el.numLoopB.addEventListener("change", () => {
      const maxM = Math.max(1, state.totalMeasures || 1);
      const b = Math.max(state.loopStartMeasure, Math.min(maxM, Math.round(Number(el.numLoopB.value) || state.loopStartMeasure)));
      state.loopEndMeasure = b;
      el.numLoopB.value = String(b);
    });
    el.btnSetLoopA.addEventListener("click", () => {
      const maxM = Math.max(1, state.totalMeasures || 1);
      const m = Math.max(1, Math.min(maxM, Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat) + 1));
      state.loopStartMeasure = m;
      el.numLoopA.value = m;
      if (state.loopEndMeasure < m) { state.loopEndMeasure = m; el.numLoopB.value = m; }
    });
    el.btnSetLoopB.addEventListener("click", () => {
      const maxM = Math.max(1, state.totalMeasures || 1);
      const m = Math.max(state.loopStartMeasure, Math.min(maxM, Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat) + 1));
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
        stopScheduledClaps();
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
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA" || e.target.isContentEditable)) return;
      if ((el.guideModal && !el.guideModal.hidden) || (el.libraryModal && !el.libraryModal.hidden)) return;
      if (e.code === "Space") {
        e.preventDefault();
        if (state.isPlaying) pausePlayback();
        else startPlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        const step = e.shiftKey ? 4 : 1;
        const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat + 1e-3);
        seekToMs(Math.max(0, measurePosToMs(Math.max(0, curM - step))), state.isPlaying);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        const step = e.shiftKey ? 4 : 1;
        const curM = Math.floor(msToMeasurePos(getCurrentSongMs()).measureFloat + 1e-3);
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
