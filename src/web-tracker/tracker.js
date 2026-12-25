// XivFaceCap Browser Webcam Tracker — Google GNM GLR-Small (729 landmarks + uncertainty sigmas)
// Runs locally via @litertjs/core@2.6.0 (WebGPU with WASM/XNNPACK CPU fallback).

const LITERT_ESM_URL = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/+esm";
const LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const DEFAULT_GLR_MODEL_URL =
  "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite";
const MODEL_CACHE_NAME = "xivfacecap-glr-v4";
const EXPECTED_MODEL_BYTES = 33359088;

const MEDIAPIPE_ESM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
const MEDIAPIPE_WASM_DIR = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MEDIAPIPE_CACHE_NAME = "xivfacecap-mediapipe-v1";
const POSE_MODEL_URLS = Object.freeze({
  lite: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
});
const POSE_MODEL_BYTES = Object.freeze({
  lite: 5777746,
  full: 9398216,
});
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
const HAND_MODEL_BYTES = 7819105;

const POSE_LANDMARK_COUNT = 33;
const HAND_LANDMARK_COUNT = 21;
const POSE_HOLD_MS = 180;
const HAND_HOLD_MS = 180;

const ROI_SIZE = 448;
const ROI_EXPANSION = 0.2;
const LANDMARK_COUNT = 729;
const MAX_SIGMA_ACQUIRE = 0.075;
const MAX_SIGMA_LOST = 0.065;
const LOST_FRAMES_BEFORE_REACQUIRE = 3;
const FALLBACK_WS_URL = "ws://127.0.0.1:39540/ws";
const MAX_BUFFERED_BYTES = 16384;
const BINARY_HEADER_BYTES = 24;
const BINARY_LM_BYTES = LANDMARK_COUNT * 2 * 4;
const BINARY_SIG_BYTES = LANDMARK_COUNT * 4;
const BINARY_FRAME_BYTES = BINARY_HEADER_BYTES + BINARY_LM_BYTES + BINARY_SIG_BYTES;
const BINARY_V2_HEADER_BYTES = 28;
const BINARY_V2_FACE_BYTES = BINARY_LM_BYTES + BINARY_SIG_BYTES;
const BINARY_V2_POSE_BYTES = POSE_LANDMARK_COUNT * 4 * 4;
const BINARY_V2_HAND_BYTES = HAND_LANDMARK_COUNT * 3 * 4;
const BINARY_V2_MAX_BYTES = BINARY_V2_HEADER_BYTES + BINARY_V2_FACE_BYTES + BINARY_V2_POSE_BYTES + (BINARY_V2_HAND_BYTES * 2);
const FLAG_HAS_FACE = 0x01;
const FLAG_HAS_POSE = 0x02;
const FLAG_HAS_LEFT_HAND = 0x04;
const FLAG_HAS_RIGHT_HAND = 0x08;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

// Upper-body pose skeleton edges (landmarks 11..24) for preview overlay.
const POSE_OVERLAY_EDGES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];

// MediaPipe 21-landmark hand skeleton edges for preview overlay.
const HAND_OVERLAY_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

// Key GNM GLR-Small landmark indices matching CanonicalFaceData.cs.
const LM = Object.freeze({
  eyeLeftUpper: 170,
  eyeLeftLower: 179,
  eyeLeftOuter: 175,
  eyeLeftInner: 186,
  eyeRightUpper: 541,
  eyeRightLower: 550,
  eyeRightOuter: 546,
  eyeRightInner: 557,
  cornerLeft: 135,
  cornerRight: 510,
  noseBase: 148,
  chin: 96,
});

// Tongue vertices excluded from ROI bounding-box computation so sticking out the tongue never shakes the crop.
const IS_TONGUE = new Uint8Array(LANDMARK_COUNT);
for (const idx of [357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 722, 723, 724, 725, 726, 727, 728]) {
  IS_TONGUE[idx] = 1;
}

// Key anatomical contour edges (eyes, brows, lips, nose) for the optional mirrored preview overlay.
const PREVIEW_EDGES = [[3, 0], [0, 1], [7, 4], [4, 3], [5, 7], [1, 8], [10, 9], [11, 10], [12, 11], [13, 12], [14, 13], [4, 19], [19, 20], [34, 35], [36, 34], [37, 36], [38, 37], [50, 39], [39, 40], [202, 38], [42, 41], [43, 42], [44, 43], [46, 45], [40, 46], [48, 49], [19, 49], [35, 50], [3, 51], [51, 52], [0, 68], [68, 69], [69, 70], [70, 71], [71, 72], [72, 117], [128, 129], [129, 130], [130, 131], [131, 132], [132, 133], [133, 134], [135, 136], [137, 138], [138, 139], [139, 140], [140, 141], [141, 142], [136, 142], [8, 146], [146, 147], [147, 148], [117, 148], [1, 149], [149, 150], [150, 151], [72, 151], [156, 157], [157, 158], [158, 159], [159, 160], [160, 161], [161, 162], [162, 163], [163, 164], [203, 165], [165, 166], [166, 167], [167, 168], [168, 169], [156, 169], [170, 171], [171, 172], [172, 173], [173, 174], [174, 175], [175, 176], [201, 177], [177, 178], [178, 179], [179, 180], [180, 181], [181, 182], [183, 170], [184, 183], [185, 184], [185, 186], [187, 188], [188, 189], [189, 190], [191, 192], [192, 193], [194, 195], [190, 191], [196, 197], [197, 198], [198, 199], [199, 200], [187, 200], [176, 201], [182, 186], [193, 194], [195, 196], [41, 202], [164, 203], [213, 214], [214, 215], [215, 216], [227, 226], [228, 227], [229, 228], [230, 229], [231, 230], [232, 231], [233, 234], [234, 235], [235, 236], [236, 237], [237, 238], [238, 239], [291, 292], [292, 293], [293, 294], [294, 295], [295, 296], [296, 297], [297, 298], [291, 298], [312, 311], [313, 312], [314, 313], [315, 314], [317, 316], [318, 317], [319, 318], [320, 319], [396, 395], [397, 396], [398, 397], [399, 398], [400, 399], [4, 405], [405, 406], [419, 420], [421, 419], [422, 421], [423, 422], [435, 424], [424, 425], [573, 423], [427, 426], [428, 427], [429, 428], [431, 430], [425, 431], [433, 434], [405, 434], [420, 435], [3, 436], [436, 437], [0, 452], [452, 453], [453, 454], [454, 455], [455, 456], [456, 495], [128, 504], [504, 505], [505, 506], [506, 507], [507, 508], [508, 509], [510, 511], [137, 512], [512, 513], [513, 514], [514, 515], [515, 516], [511, 516], [495, 148], [1, 520], [520, 521], [521, 522], [456, 522], [527, 528], [528, 529], [529, 530], [530, 531], [531, 532], [532, 533], [533, 534], [534, 535], [574, 536], [536, 537], [537, 538], [538, 539], [539, 540], [527, 540], [541, 542], [542, 543], [543, 544], [544, 545], [545, 546], [546, 547], [572, 548], [548, 549], [549, 550], [550, 551], [551, 552], [552, 553], [554, 541], [555, 554], [556, 555], [556, 557], [558, 559], [559, 560], [560, 561], [562, 563], [563, 564], [565, 566], [561, 562], [567, 568], [568, 569], [569, 570], [570, 571], [558, 571], [547, 572], [553, 557], [564, 565], [566, 567], [426, 573], [535, 574], [584, 585], [585, 586], [586, 587], [597, 226], [598, 597], [599, 598], [600, 599], [601, 600], [602, 601], [233, 603], [603, 604], [604, 605], [605, 606], [606, 607], [607, 608], [647, 648], [648, 649], [649, 650], [650, 651], [651, 652], [652, 653], [653, 654], [647, 654], [665, 311], [666, 665], [667, 666], [668, 667], [670, 669], [671, 670], [672, 671], [320, 672]];

const ui = {
  wsPill: document.getElementById("wsPill"),
  wsStatus: document.getElementById("wsStatus"),
  enginePill: document.getElementById("enginePill"),
  engineStatus: document.getElementById("engineStatus"),
  camPill: document.getElementById("camPill"),
  camStatus: document.getElementById("camStatus"),
  fpsPill: document.getElementById("fpsPill"),
  fpsReadout: document.getElementById("fpsReadout"),
  facePill: document.getElementById("facePill"),
  faceStatus: document.getElementById("faceStatus"),
  bodyPill: document.getElementById("bodyPill"),
  bodyStatus: document.getElementById("bodyStatus"),
  handsPill: document.getElementById("handsPill"),
  handsStatus: document.getElementById("handsStatus"),
  banner: document.getElementById("banner"),
  bannerText: document.getElementById("bannerText"),
  progressCard: document.getElementById("modelProgressCard"),
  progressLabel: document.getElementById("modelProgressLabel"),
  progressBytes: document.getElementById("modelProgressBytes"),
  progressFill: document.getElementById("modelProgressFill"),
  cameraSelect: document.getElementById("cameraSelect"),
  refreshCamerasBtn: document.getElementById("refreshCamerasBtn"),
  precisionSelect: document.getElementById("precisionSelect"),
  bodyToggle: document.getElementById("bodyToggle"),
  handsToggle: document.getElementById("handsToggle"),
  mpCadenceSelect: document.getElementById("mpCadenceSelect"),
  poseModelSelect: document.getElementById("poseModelSelect"),
  previewToggle: document.getElementById("previewToggle"),
  overlayToggleRow: document.getElementById("overlayToggleRow"),
  overlayToggle: document.getElementById("overlayToggle"),
  previewBox: document.getElementById("previewBox"),
  overlayCanvas: document.getElementById("overlayCanvas"),
  wsUrlInput: document.getElementById("wsUrlInput"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  popOutBtn: document.getElementById("popOutBtn"),
  clearCacheBtn: document.getElementById("clearCacheBtn"),
  video: document.getElementById("cameraVideo"),
  roiReadout: document.getElementById("roiReadout"),
  packetStats: document.getElementById("packetStats"),
  bars: {
    confidence: document.getElementById("bar-confidence"),
    jawOpen: document.getElementById("bar-jawOpen"),
    blinkL: document.getElementById("bar-blinkL"),
    blinkR: document.getElementById("bar-blinkR"),
    smile: document.getElementById("bar-smile"),
  },
  vals: {
    confidence: document.getElementById("val-confidence"),
    jawOpen: document.getElementById("val-jawOpen"),
    blinkL: document.getElementById("val-blinkL"),
    blinkR: document.getElementById("val-blinkR"),
    smile: document.getElementById("val-smile"),
  },
};

const roiCanvas = document.createElement("canvas");
roiCanvas.width = ROI_SIZE;
roiCanvas.height = ROI_SIZE;
const roiCtx = roiCanvas.getContext("2d", { willReadFrequently: true });
const rgbBuffer = new Uint8Array(ROI_SIZE * ROI_SIZE * 3);
const workCoords = new Float32Array(LANDMARK_COUNT * 2);
const workSigmas = new Float32Array(LANDMARK_COUNT);
const medianScratch = new Float32Array(LANDMARK_COUNT);
const binaryPacketBuf = new ArrayBuffer(BINARY_FRAME_BYTES);
const binaryPacketView = new DataView(binaryPacketBuf);
const binaryLmView = new Float32Array(binaryPacketBuf, BINARY_HEADER_BYTES, LANDMARK_COUNT * 2);
const binarySigView = new Float32Array(binaryPacketBuf, BINARY_HEADER_BYTES + BINARY_LM_BYTES, LANDMARK_COUNT);
const binaryV2Buf = new ArrayBuffer(BINARY_V2_MAX_BYTES);
const binaryV2View = new DataView(binaryV2Buf);
const overlayCtx = ui.overlayCanvas ? ui.overlayCanvas.getContext("2d") : null;

const state = {
  isTracking: false,
  activeRunToken: 0,
  inferenceInFlight: false,
  litert: null,
  model: null,
  accelerator: "wasm",
  precision: "fp16",
  gpuZeroCopy: false,
  gpu: null,
  isFullyAccelerated: false,
  webGpuFallbackReason: "",
  patchedForWebGpu: false,
  lastAcquireSigma: null,
  mpModule: null,
  mpVision: null,
  mpInitPromise: null,
  poseLandmarker: null,
  poseModelVariant: null,
  poseDelegate: "none",
  handLandmarker: null,
  handDelegate: "none",
  mpLastTimestampMs: 0,
  mpFrameParity: 0,
  mpError: "",
  lastPoseWorld: null,
  lastPoseImage: null,
  lastPoseTimeMs: -Infinity,
  lastLeftHandWorld: null,
  lastLeftHandImage: null,
  lastRightHandWorld: null,
  lastRightHandImage: null,
  lastHandsTimeMs: -Infinity,
  avgMpInferMs: 0,
  mediaStream: null,
  ws: null,
  wsUrl: "",
  reconnectAttempt: 0,
  reconnectTimerId: null,
  rafId: null,
  vfcId: null,
  bgWorker: null,
  bgWorkerUrl: null,
  lastVideoCurrentTime: -1,
  currentRoi: null,
  consecutiveLostFrames: 0,
  neutralEyeGapL: 0,
  neutralEyeGapR: 0,
  neutralJawRatio: 0,
  neutralCornerYRatio: 0,
  fpsFrameCount: 0,
  fpsWindowStartMs: 0,
  avgInferMs: 0,
  framesSent: 0,
  framesSkipped: 0,
  lastPayloadBytes: 0,
  lastReadoutUpdateMs: 0,
};

function resolveModelUrl() {
  const params = new URLSearchParams(window.location.search);
  const override = params.get("modelUrl");
  if (override) {
    try {
      const parsed = new URL(override, window.location.href);
      if (parsed.origin === window.location.origin) {
        return parsed.toString();
      }
    } catch {
      // Ignore invalid override and use default Hugging Face URL.
    }
  }
  return DEFAULT_GLR_MODEL_URL;
}

function setPill(pillEl, textEl, label, level = "idle") {
  pillEl.dataset.state = level;
  textEl.textContent = label;
}

function showBanner(message, level = "info") {
  ui.bannerText.textContent = message;
  ui.banner.dataset.level = level;
  ui.banner.hidden = false;
}

function clearBanner() {
  ui.banner.hidden = true;
  ui.bannerText.textContent = "";
}

function setProgress(visible, label, loadedBytes, totalBytes) {
  ui.progressCard.hidden = !visible;
  if (!visible) {
    return;
  }
  ui.progressLabel.textContent = label;
  const total = totalBytes > 0 ? totalBytes : EXPECTED_MODEL_BYTES;
  const pct = Math.max(0, Math.min(100, (loadedBytes / total) * 100));
  ui.progressFill.style.width = `${pct.toFixed(1)}%`;
  ui.progressBytes.textContent = `${(loadedBytes / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
}

function deriveDefaultWsUrl() {
  if (window.location.protocol === "file:") {
    return FALLBACK_WS_URL;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws`;
}

function validateWsUrl(rawUrl) {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    throw new Error("Please enter a WebSocket URL.");
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid WebSocket URL: ${trimmed}`);
  }
  if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
    throw new Error("WebSocket URL must start with ws:// or wss://.");
  }
  if (!LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error("For privacy, WebSocket URL must point to 127.0.0.1, localhost, or [::1].");
  }
  return parsed.toString();
}

function round1(value) {
  if (!Number.isFinite(value)) {
    return 0;
  }
  const r = Math.round(value * 10) / 10;
  return r === 0 ? 0 : r;
}

function round4(value) {
  if (!Number.isFinite(value) || value < 0) {
    return 0;
  }
  const r = Math.round(value * 10000) / 10000;
  return r === 0 ? 0 : r;
}

function applyPreviewVisibility(showPreview) {
  const video = ui.video;
  ui.overlayToggleRow.hidden = !showPreview;
  if (showPreview) {
    video.classList.remove("video-hidden");
    video.classList.add("video-preview");
    if (video.parentElement !== ui.previewBox) {
      ui.previewBox.insertBefore(video, ui.overlayCanvas);
    }
    ui.previewBox.dataset.preview = "on";
  } else {
    video.classList.remove("video-preview");
    video.classList.add("video-hidden");
    if (video.parentElement !== document.body) {
      document.body.appendChild(video);
    }
    ui.previewBox.dataset.preview = "off";
    if (overlayCtx) {
      overlayCtx.clearRect(0, 0, ui.overlayCanvas.width, ui.overlayCanvas.height);
    }
  }
}

async function enumerateCameras(preferredDeviceId) {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== "function") {
    return;
  }
  let devices;
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    return;
  }
  const videoInputs = devices.filter((d) => d.kind === "videoinput");
  const currentValue = preferredDeviceId !== undefined ? preferredDeviceId : ui.cameraSelect.value;
  ui.cameraSelect.replaceChildren();
  if (videoInputs.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No cameras found";
    ui.cameraSelect.appendChild(opt);
    return;
  }
  videoInputs.forEach((device, index) => {
    const opt = document.createElement("option");
    opt.value = device.deviceId;
    opt.textContent = device.label || `Camera ${index + 1}`;
    ui.cameraSelect.appendChild(opt);
  });
  if (currentValue && videoInputs.some((d) => d.deviceId === currentValue)) {
    ui.cameraSelect.value = currentValue;
  }
}

async function loadCachedBytes(cacheName, url, downloadLabel, cachedLabel, expectedBytes) {
  const hasCache = typeof caches !== "undefined";
  if (hasCache) {
    try {
      const cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        setProgress(true, cachedLabel, expectedBytes, expectedBytes);
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 100000) {
          return new Uint8Array(buf);
        }
      }
    } catch (err) {
      console.warn("Cache read skipped:", err);
    }
  }

  setProgress(true, downloadLabel, 0, expectedBytes);
  const response = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Failed to download model from ${url} (HTTP ${response.status}).`);
  }

  const totalBytes = Number(response.headers.get("content-length")) || expectedBytes;
  if (!response.body || typeof response.body.getReader !== "function") {
    const bytes = new Uint8Array(await response.arrayBuffer());
    setProgress(true, "Model downloaded.", bytes.byteLength, bytes.byteLength);
    return bytes;
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    chunks.push(value);
    loaded += value.byteLength;
    setProgress(true, downloadLabel, loaded, totalBytes);
  }

  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    combined.set(chunks[i], offset);
    offset += chunks[i].byteLength;
  }

  if (hasCache && combined.byteLength > 100000) {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(
        url,
        new Response(combined.slice(), {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(combined.byteLength),
          },
        })
      );
    } catch (err) {
      console.warn("Cache write skipped:", err);
    }
  }

  return combined;
}

async function loadModelBytesWithCache(modelUrl) {
  return loadCachedBytes(
    MODEL_CACHE_NAME,
    modelUrl,
    "Downloading Google GNM GLR-Small (one-time cache)…",
    "Loading cached GLR-Small model…",
    EXPECTED_MODEL_BYTES
  );
}

function nextMpTimestampMs(nowPerf) {
  const rounded = Number.isFinite(nowPerf) ? Math.round(nowPerf) : state.mpLastTimestampMs + 1;
  const ts = rounded > state.mpLastTimestampMs ? rounded : state.mpLastTimestampMs + 1;
  state.mpLastTimestampMs = ts;
  return ts;
}

function clearMediaPipeDetections() {
  state.lastPoseWorld = null;
  state.lastPoseImage = null;
  state.lastPoseTimeMs = -Infinity;
  state.lastLeftHandWorld = null;
  state.lastLeftHandImage = null;
  state.lastRightHandWorld = null;
  state.lastRightHandImage = null;
  state.lastHandsTimeMs = -Infinity;
}

function closeMediaPipeTasks() {
  if (state.poseLandmarker) {
    try { state.poseLandmarker.close(); } catch { /* ignore */ }
    state.poseLandmarker = null;
    state.poseModelVariant = null;
    state.poseDelegate = "none";
  }
  if (state.handLandmarker) {
    try { state.handLandmarker.close(); } catch { /* ignore */ }
    state.handLandmarker = null;
    state.handDelegate = "none";
  }
  clearMediaPipeDetections();
  updateMediaPipePills(performance.now());
}

async function createMediaPipeLandmarker(factory, vision, bytes, extraOptions, runningMode) {
  const createWithDelegate = async (delegate) =>
    factory.createFromOptions(vision, {
      baseOptions: {
        modelAssetBuffer: bytes.slice(),
        delegate,
      },
      runningMode,
      ...extraOptions,
    });

  try {
    const instance = await createWithDelegate("GPU");
    return { instance, delegate: "GPU" };
  } catch (gpuErr) {
    console.warn(`MediaPipe GPU delegate unavailable; falling back to CPU:`, gpuErr);
    const instance = await createWithDelegate("CPU");
    return { instance, delegate: "CPU" };
  }
}

async function ensureMediaPipeTasks(options = {}) {
  const wantBody = options.wantBody !== undefined ? Boolean(options.wantBody) : Boolean(ui.bodyToggle?.checked);
  const wantHands = options.wantHands !== undefined ? Boolean(options.wantHands) : Boolean(ui.handsToggle?.checked);
  const poseVariant = options.poseVariant || (ui.poseModelSelect?.value === "full" ? "full" : "lite");
  const runningMode = options.runningMode || "VIDEO";

  if (!wantBody && !wantHands) {
    return;
  }

  if (state.mpInitPromise) {
    await state.mpInitPromise;
  }

  const run = async () => {
    try {
      state.mpError = "";
      if (!state.mpModule) {
        state.mpModule = await import(MEDIAPIPE_ESM_URL);
      }
      if (!state.mpVision) {
        state.mpVision = await state.mpModule.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR);
      }

      if (wantBody && (!state.poseLandmarker || state.poseModelVariant !== poseVariant || state.poseRunningMode !== runningMode)) {
        if (state.poseLandmarker) {
          try { state.poseLandmarker.close(); } catch { /* ignore */ }
          state.poseLandmarker = null;
        }
        setPill(ui.bodyPill, ui.bodyStatus, "Loading…", "info");
        const poseUrl = POSE_MODEL_URLS[poseVariant];
        const poseBytes = await loadCachedBytes(
          MEDIAPIPE_CACHE_NAME,
          poseUrl,
          `Downloading MediaPipe Pose (${poseVariant})…`,
          `Loading cached MediaPipe Pose (${poseVariant})…`,
          POSE_MODEL_BYTES[poseVariant]
        );
        const { instance, delegate } = await createMediaPipeLandmarker(
          state.mpModule.PoseLandmarker,
          state.mpVision,
          poseBytes,
          {
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          },
          runningMode
        );
        state.poseLandmarker = instance;
        state.poseModelVariant = poseVariant;
        state.poseRunningMode = runningMode;
        state.poseDelegate = delegate;
        setPill(ui.bodyPill, ui.bodyStatus, `Ready (${delegate})`, "info");
      }

      if (wantHands && (!state.handLandmarker || state.handRunningMode !== runningMode)) {
        if (state.handLandmarker) {
          try { state.handLandmarker.close(); } catch { /* ignore */ }
          state.handLandmarker = null;
        }
        setPill(ui.handsPill, ui.handsStatus, "Loading…", "info");
        const handBytes = await loadCachedBytes(
          MEDIAPIPE_CACHE_NAME,
          HAND_MODEL_URL,
          "Downloading MediaPipe Hands…",
          "Loading cached MediaPipe Hands…",
          HAND_MODEL_BYTES
        );
        const { instance, delegate } = await createMediaPipeLandmarker(
          state.mpModule.HandLandmarker,
          state.mpVision,
          handBytes,
          {
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          },
          runningMode
        );
        state.handLandmarker = instance;
        state.handRunningMode = runningMode;
        state.handDelegate = delegate;
        setPill(ui.handsPill, ui.handsStatus, `Ready (${delegate})`, "info");
      }
    } catch (err) {
      state.mpError = err?.message || String(err);
      console.warn("MediaPipe initialization error:", err);
      if (wantBody && !state.poseLandmarker) {
        setPill(ui.bodyPill, ui.bodyStatus, "Error", "error");
      }
      if (wantHands && !state.handLandmarker) {
        setPill(ui.handsPill, ui.handsStatus, "Error", "error");
      }
    } finally {
      setProgress(false, "", 0, 0);
    }
  };

  state.mpInitPromise = run();
  try {
    await state.mpInitPromise;
  } finally {
    state.mpInitPromise = null;
  }
}

function extractHandsBySide(handResult, poseImageLandmarks) {
  let left = null;
  let right = null;
  const worldList = handResult?.worldLandmarks;
  const imageList = handResult?.landmarks;
  const handednessList = handResult?.handedness || handResult?.handednesses;

  if (!Array.isArray(worldList) || worldList.length === 0) {
    return { leftWorld: null, leftImage: null, rightWorld: null, rightImage: null };
  }

  const candidates = [];
  for (let i = 0; i < worldList.length; i++) {
    const world = worldList[i];
    if (!Array.isArray(world) || world.length < HAND_LANDMARK_COUNT) {
      continue;
    }
    const image = Array.isArray(imageList) ? imageList[i] || null : null;
    const cls = Array.isArray(handednessList?.[i]) ? handednessList[i][0] : null;
    const label = cls?.categoryName || cls?.displayName || "";
    const score = Number.isFinite(cls?.score) ? cls.score : 0;
    candidates.push({ world, image, label, score });
  }

  candidates.sort((a, b) => b.score - a.score);

  for (const c of candidates) {
    const isLeft = c.label.toLowerCase() === "left";
    const isRight = c.label.toLowerCase() === "right";
    if (isLeft && !left) {
      left = c;
    } else if (isRight && !right) {
      right = c;
    } else if (poseImageLandmarks && poseImageLandmarks.length > 16 && c.image && c.image.length > 0) {
      // Disambiguate colliding handedness labels using proximity to pose wrist 15 (left) vs 16 (right).
      const w = c.image[0];
      const dL = Math.hypot(w.x - poseImageLandmarks[15].x, w.y - poseImageLandmarks[15].y);
      const dR = Math.hypot(w.x - poseImageLandmarks[16].x, w.y - poseImageLandmarks[16].y);
      if (dL <= dR && !left) {
        left = c;
      } else if (!right) {
        right = c;
      } else if (!left) {
        left = c;
      }
    }
  }

  return {
    leftWorld: left?.world || null,
    leftImage: left?.image || null,
    rightWorld: right?.world || null,
    rightImage: right?.image || null,
  };
}

function updateMediaPipePills(nowPerf) {
  const wantBody = Boolean(ui.bodyToggle?.checked);
  const wantHands = Boolean(ui.handsToggle?.checked);

  if (!wantBody) {
    setPill(ui.bodyPill, ui.bodyStatus, "Off", "idle");
  } else if (!state.poseLandmarker) {
    setPill(ui.bodyPill, ui.bodyStatus, state.mpError ? "Error" : "Idle", state.mpError ? "error" : "idle");
  } else if (nowPerf - state.lastPoseTimeMs <= POSE_HOLD_MS && state.lastPoseWorld) {
    setPill(ui.bodyPill, ui.bodyStatus, `Tracked (${state.poseDelegate})`, "ok");
  } else {
    setPill(ui.bodyPill, ui.bodyStatus, "Searching", "warn");
  }

  if (!wantHands) {
    setPill(ui.handsPill, ui.handsStatus, "Off", "idle");
  } else if (!state.handLandmarker) {
    setPill(ui.handsPill, ui.handsStatus, state.mpError ? "Error" : "Idle", state.mpError ? "error" : "idle");
  } else {
    const hasL = nowPerf - state.lastHandsTimeMs <= HAND_HOLD_MS && Boolean(state.lastLeftHandWorld);
    const hasR = nowPerf - state.lastHandsTimeMs <= HAND_HOLD_MS && Boolean(state.lastRightHandWorld);
    const count = (hasL ? 1 : 0) + (hasR ? 1 : 0);
    if (count > 0) {
      setPill(ui.handsPill, ui.handsStatus, `${count} hand${count === 1 ? "" : "s"} (${state.handDelegate})`, "ok");
    } else {
      setPill(ui.handsPill, ui.handsStatus, "Searching", "warn");
    }
  }
}

function stepMediaPipeVideo(source, nowPerf) {
  const wantBody = Boolean(ui.bodyToggle?.checked) && Boolean(state.poseLandmarker);
  const wantHands = Boolean(ui.handsToggle?.checked) && Boolean(state.handLandmarker);
  if (!wantBody && !wantHands) {
    return {
      poseWorld: null,
      poseImage: null,
      leftHandWorld: null,
      leftHandImage: null,
      rightHandWorld: null,
      rightHandImage: null,
    };
  }

  const cadence = ui.mpCadenceSelect?.value === "every" ? "every" : "interleaved";
  const runPose = wantBody && (cadence === "every" || !wantHands || (state.mpFrameParity & 1) === 0);
  const runHands = wantHands && (cadence === "every" || !wantBody || (state.mpFrameParity & 1) === 1);
  state.mpFrameParity += 1;

  const mpStart = performance.now();
  let ranAny = false;
  if (runPose) {
    ranAny = true;
    try {
      const ts = nextMpTimestampMs(nowPerf);
      const pRes = state.poseLandmarker.detectForVideo(source, ts);
      const world = pRes?.worldLandmarks?.[0];
      const img = pRes?.landmarks?.[0];
      if (Array.isArray(world) && world.length >= POSE_LANDMARK_COUNT) {
        state.lastPoseWorld = world;
        state.lastPoseImage = Array.isArray(img) && img.length >= POSE_LANDMARK_COUNT ? img : null;
        state.lastPoseTimeMs = nowPerf;
      }
    } catch (err) {
      console.warn("PoseLandmarker frame error:", err);
    }
  }

  if (runHands) {
    ranAny = true;
    try {
      const ts = nextMpTimestampMs(nowPerf);
      const hRes = state.handLandmarker.detectForVideo(source, ts);
      const hands = extractHandsBySide(hRes, state.lastPoseImage);
      if (hands.leftWorld || hands.rightWorld) {
        state.lastLeftHandWorld = hands.leftWorld;
        state.lastLeftHandImage = hands.leftImage;
        state.lastRightHandWorld = hands.rightWorld;
        state.lastRightHandImage = hands.rightImage;
        state.lastHandsTimeMs = nowPerf;
      }
    } catch (err) {
      console.warn("HandLandmarker frame error:", err);
    }
  }

  if (ranAny) {
    const mpMs = performance.now() - mpStart;
    state.avgMpInferMs = state.avgMpInferMs <= 0 ? mpMs : state.avgMpInferMs * 0.8 + mpMs * 0.2;
  }

  const poseFresh = wantBody && state.lastPoseWorld && (nowPerf - state.lastPoseTimeMs <= POSE_HOLD_MS);
  const handsFresh = wantHands && (nowPerf - state.lastHandsTimeMs <= HAND_HOLD_MS);
  return {
    poseWorld: poseFresh ? state.lastPoseWorld : null,
    poseImage: poseFresh ? state.lastPoseImage : null,
    leftHandWorld: handsFresh ? state.lastLeftHandWorld : null,
    leftHandImage: handsFresh ? state.lastLeftHandImage : null,
    rightHandWorld: handsFresh ? state.lastRightHandWorld : null,
    rightHandImage: handsFresh ? state.lastRightHandImage : null,
  };
}

// Rewrites GLR-Small ops 65-71 (28x28 -> 10x10 separable downsample) in-memory so both BATCH_MATMUL ops
// are rank-3 with matching batch=1. Works around LiteRT.js 2.6.0 WebGPU bugs (LiteRT#12978: 2-D constant
// RHS ignores adj_x, and batch=1 RHS is not broadcast against batch=10 LHS at op 69) with zero weight copy.
function patchGlrSmallForWebGpu(rawBytes) {
  try {
    if (
      !(rawBytes instanceof Uint8Array) ||
      rawBytes.byteLength < 64 ||
      rawBytes[4] !== 0x54 || // 'T'
      rawBytes[5] !== 0x46 || // 'F'
      rawBytes[6] !== 0x4c || // 'L'
      rawBytes[7] !== 0x33    // '3'
    ) {
      return { bytes: rawBytes, patched: false };
    }

    const view = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
    const u32 = (v, o) => v.getUint32(o, true);
    const i32 = (v, o) => v.getInt32(o, true);
    const u16 = (v, o) => v.getUint16(o, true);
    const u8 = (v, o) => v.getUint8(o);
    const field = (v, tbl, idx) => {
      const vtable = tbl - i32(v, tbl);
      if (vtable < 0 || vtable + 2 > v.byteLength) return 0;
      const vlen = u16(v, vtable);
      const offPos = 4 + idx * 2;
      if (offPos + 2 > vlen) return 0;
      const fo = u16(v, vtable + offPos);
      return fo ? tbl + fo : 0;
    };
    const vec = (v, tbl, idx) => {
      const f = field(v, tbl, idx);
      if (!f) return [0, 0];
      const base = f + u32(v, f);
      return [base + 4, u32(v, base)];
    };
    const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

    const root = u32(view, 0);
    const [ocBase, ocCount] = vec(view, root, 1);
    const opcodes = new Array(ocCount);
    for (let i = 0; i < ocCount; i++) {
      const oc = ocBase + i * 4;
      const ocTbl = oc + u32(view, oc);
      const f3 = field(view, ocTbl, 3);
      const f0 = field(view, ocTbl, 0);
      opcodes[i] = f3 ? i32(view, f3) : f0 ? u8(view, f0) : 0;
    }

    const [sgBase, sgCount] = vec(view, root, 2);
    if (sgCount < 1) return { bytes: rawBytes, patched: false };
    const sg = sgBase + u32(view, sgBase);
    const [tBase] = vec(view, sg, 0);
    const [opBase, opCount] = vec(view, sg, 3);
    const [bufBase] = vec(view, root, 4);
    if (opCount <= 71) return { bytes: rawBytes, patched: false };

    const getOp = (oi) => {
      const o = opBase + oi * 4;
      const ot = o + u32(view, o);
      const f0 = field(view, ot, 0);
      const code = opcodes[f0 ? u32(view, f0) : 0];
      const [inB, inN] = vec(view, ot, 1);
      const [outB, outN] = vec(view, ot, 2);
      const ins = new Array(inN);
      const outs = new Array(outN);
      for (let j = 0; j < inN; j++) ins[j] = i32(view, inB + j * 4);
      for (let j = 0; j < outN; j++) outs[j] = i32(view, outB + j * 4);
      let adjX = false;
      let adjY = false;
      if (code === 126) {
        const f4 = field(view, ot, 4);
        if (f4) {
          const bo = f4 + u32(view, f4);
          const fx = field(view, bo, 0);
          const fy = field(view, bo, 1);
          adjX = fx ? Boolean(u8(view, fx)) : false;
          adjY = fy ? Boolean(u8(view, fy)) : false;
        }
      }
      return { code, ins, outs, adjX, adjY };
    };
    const getTensorInfo = (tid) => {
      const t = tBase + tid * 4;
      const tt = t + u32(view, t);
      const [sB, sN] = vec(view, tt, 0);
      const shape = new Array(sN);
      for (let j = 0; j < sN; j++) shape[j] = i32(view, sB + j * 4);
      const fb = field(view, tt, 2);
      const bid = fb ? u32(view, fb) : 0;
      return { shape, bid };
    };
    const getBufI32 = (bid) => {
      const b = bufBase + bid * 4;
      const bt = b + u32(view, b);
      const [dB, dN] = vec(view, bt, 0);
      if (dN === 0 || (dN & 3) !== 0) return [];
      const out = new Array(dN >> 2);
      for (let j = 0; j < out.length; j++) out[j] = i32(view, dB + j * 4);
      return out;
    };

    const expectedCodes = [22, 126, 39, 22, 126, 22, 39];
    const ops = expectedCodes.map((_, i) => getOp(65 + i));
    if (!ops.every((op, i) => op.code === expectedCodes[i] && op.ins.length >= 2 && op.outs.length >= 1)) {
      return { bytes: rawBytes, patched: false };
    }
    if (!ops[1].adjX || ops[1].adjY || !ops[4].adjX || ops[4].adjY) {
      return { bytes: rawBytes, patched: false };
    }

    const [x0, shape65] = ops[0].ins;
    const t384 = ops[0].outs[0];
    const rhs = ops[1].ins[1];
    const t893 = ops[1].outs[0];
    const perm67 = ops[2].ins[1];
    const t385 = ops[2].outs[0];
    const shape68 = ops[3].ins[1];
    const t386 = ops[3].outs[0];
    const t387 = ops[4].outs[0];
    const shape70 = ops[5].ins[1];
    const t388 = ops[5].outs[0];
    const perm71 = ops[6].ins[1];
    const t389 = ops[6].outs[0];

    if (
      ops[1].ins[0] !== t384 ||
      ops[2].ins[0] !== t893 ||
      ops[3].ins[0] !== t385 ||
      ops[4].ins[0] !== t386 ||
      ops[4].ins[1] !== rhs ||
      ops[5].ins[0] !== t387 ||
      ops[6].ins[0] !== t388
    ) {
      return { bytes: rawBytes, patched: false };
    }

    const tiShape65 = getTensorInfo(shape65);
    const tiPerm67 = getTensorInfo(perm67);
    const tiShape68 = getTensorInfo(shape68);
    const tiShape70 = getTensorInfo(shape70);
    const tiPerm71 = getTensorInfo(perm71);

    if (
      !eqArr(getTensorInfo(x0).shape, [1, 28, 28, 256]) ||
      !eqArr(getTensorInfo(t384).shape, [28, 7168]) ||
      !eqArr(getTensorInfo(rhs).shape, [28, 10]) ||
      !eqArr(getTensorInfo(t893).shape, [7168, 10]) ||
      !eqArr(getTensorInfo(t385).shape, [10, 7168]) ||
      !eqArr(getTensorInfo(t386).shape, [10, 28, 256]) ||
      !eqArr(getTensorInfo(t387).shape, [10, 256, 10]) ||
      !eqArr(getTensorInfo(t388).shape, [10, 1, 256, 10]) ||
      !eqArr(getTensorInfo(t389).shape, [1, 10, 10, 256]) ||
      !eqArr(getBufI32(tiShape65.bid), [28, 7168]) ||
      !eqArr(getBufI32(tiPerm67.bid), [1, 0]) ||
      !eqArr(getBufI32(tiShape68.bid), [10, 28, 256]) ||
      !eqArr(getBufI32(tiShape70.bid), [10, 1, 256, 10]) ||
      !eqArr(getBufI32(tiPerm71.bid), [1, 0, 3, 2])
    ) {
      return { bytes: rawBytes, patched: false };
    }

    const mutatedTensors = new Set([
      shape65, t384, rhs, t893, perm67, t385,
      shape68, t386, t387, shape70, t388, perm71,
    ]);
    for (let oi = 0; oi < opCount; oi++) {
      if (oi >= 65 && oi <= 71) continue;
      const o = opBase + oi * 4;
      const ot = o + u32(view, o);
      for (const fIdx of [1, 2]) {
        const [vB, vN] = vec(view, ot, fIdx);
        for (let j = 0; j < vN; j++) {
          if (mutatedTensors.has(i32(view, vB + j * 4))) {
            return { bytes: rawBytes, patched: false };
          }
        }
      }
    }

    const outBuf = new Uint8Array(rawBytes.byteLength + 384);
    outBuf.set(rawBytes, 0);
    const outView = new DataView(outBuf.buffer, outBuf.byteOffset, outBuf.byteLength);
    let writePos = rawBytes.byteLength;
    const align4 = () => {
      while ((writePos & 3) !== 0) outBuf[writePos++] = 0;
    };
    const appendI32Vec = (vals) => {
      align4();
      const pos = writePos;
      outView.setUint32(writePos, vals.length, true);
      writePos += 4;
      for (let i = 0; i < vals.length; i++) {
        outView.setInt32(writePos, vals[i], true);
        writePos += 4;
      }
      return pos;
    };
    const appendU8I32Vec = (vals) => {
      align4();
      const pos = writePos;
      outView.setUint32(writePos, vals.length * 4, true);
      writePos += 4;
      for (let i = 0; i < vals.length; i++) {
        outView.setInt32(writePos, vals[i], true);
        writePos += 4;
      }
      return pos;
    };

    const patchTensorShape = (tid, newShape) => {
      const t = tBase + tid * 4;
      const tt = t + u32(outView, t);
      const f0 = field(outView, tt, 0);
      if (!f0) throw new Error(`Tensor ${tid} missing shape field.`);
      const p = appendI32Vec(newShape);
      outView.setUint32(f0, p - f0, true);
      const f7 = field(outView, tt, 7);
      if (f7) {
        const p7 = appendI32Vec(newShape);
        outView.setUint32(f7, p7 - f7, true);
      }
    };
    const patchBufferI32 = (bid, vals) => {
      const b = bufBase + bid * 4;
      const bt = b + u32(outView, b);
      const f0 = field(outView, bt, 0);
      if (!f0) throw new Error(`Buffer ${bid} missing data field.`);
      const p = appendU8I32Vec(vals);
      outView.setUint32(f0, p - f0, true);
    };

    // Op 65: RESHAPE [1,28,28,256] -> [1,28,7168]
    patchTensorShape(shape65, [3]);
    patchBufferI32(tiShape65.bid, [1, 28, 7168]);
    patchTensorShape(t384, [1, 28, 7168]);
    // Op 66: BATCH_MATMUL([1,28,7168], [1,28,10], adj_x=true) -> [1,7168,10]
    patchTensorShape(rhs, [1, 28, 10]);
    patchTensorShape(t893, [1, 7168, 10]);
    // Op 67: TRANSPOSE([1,7168,10], [0,1,2]) -> [1,7168,10]
    patchTensorShape(perm67, [3]);
    patchBufferI32(tiPerm67.bid, [0, 1, 2]);
    patchTensorShape(t385, [1, 7168, 10]);
    // Op 68: RESHAPE([1,7168,10], [1,28,2560]) -> [1,28,2560]
    patchBufferI32(tiShape68.bid, [1, 28, 2560]);
    patchTensorShape(t386, [1, 28, 2560]);
    // Op 69: BATCH_MATMUL([1,28,2560], [1,28,10], adj_x=true) -> [1,2560,10]
    patchTensorShape(t387, [1, 2560, 10]);
    // Op 70: RESHAPE([1,2560,10], [1,256,10,10]) -> [1,256,10,10]
    patchBufferI32(tiShape70.bid, [1, 256, 10, 10]);
    patchTensorShape(t388, [1, 256, 10, 10]);
    // Op 71: TRANSPOSE([1,256,10,10], [0,2,3,1]) -> [1,10,10,256]
    patchBufferI32(tiPerm71.bid, [0, 2, 3, 1]);

    return { bytes: outBuf.subarray(0, writePos), patched: true };
  } catch (err) {
    console.warn("GLR-Small WebGPU FlatBuffer patch skipped:", err);
    return { bytes: rawBytes, patched: false };
  }
}

const GPU_ROI_WGSL_COMMON = `
struct Params {
  roiX: f32,
  roiY: f32,
  roiSize: f32,
  srcW: f32,
  srcH: f32,
  _p0: f32,
  _p1: f32,
  _p2: f32,
};
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> outBuf: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
`;

const GPU_ROI_WGSL_PACK = `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= 50176u) { return; }
  let p = g * 4u;
  let c0 = samplePx(p);
  let c1 = samplePx(p + 1u);
  let c2 = samplePx(p + 2u);
  let c3 = samplePx(p + 3u);
  let w = g * 3u;
  outBuf[w] = c0.x | (c0.y << 8u) | (c0.z << 16u) | (c1.x << 24u);
  outBuf[w + 1u] = c1.y | (c1.z << 8u) | (c2.x << 16u) | (c2.y << 24u);
  outBuf[w + 2u] = c2.z | (c3.x << 8u) | (c3.y << 16u) | (c3.z << 24u);
}
`;

const GPU_ROI_EXTERNAL_WGSL = `${GPU_ROI_WGSL_COMMON}
@group(0) @binding(1) var srcTex: texture_external;
fn samplePx(pxIdx: u32) -> vec3<u32> {
  let x = f32(pxIdx % 448u) + 0.5;
  let y = f32(pxIdx / 448u) + 0.5;
  let u = (params.roiX + (x / 448.0) * params.roiSize) / params.srcW;
  let v = (params.roiY + (y / 448.0) * params.roiSize) / params.srcH;
  let inBounds = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
  let uv = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
  let c = textureSampleBaseClampToEdge(srcTex, samp, uv);
  let rgb = select(vec3<f32>(0.0), c.rgb, inBounds);
  return vec3<u32>(clamp(round(rgb * 255.0), vec3<f32>(0.0), vec3<f32>(255.0)));
}
${GPU_ROI_WGSL_PACK}`;

const GPU_ROI_TEXTURE2D_WGSL = `${GPU_ROI_WGSL_COMMON}
@group(0) @binding(1) var srcTex: texture_2d<f32>;
fn samplePx(pxIdx: u32) -> vec3<u32> {
  let x = f32(pxIdx % 448u) + 0.5;
  let y = f32(pxIdx / 448u) + 0.5;
  let u = (params.roiX + (x / 448.0) * params.roiSize) / params.srcW;
  let v = (params.roiY + (y / 448.0) * params.roiSize) / params.srcH;
  let inBounds = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
  let uv = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
  let c = textureSampleLevel(srcTex, samp, uv, 0.0);
  let rgb = select(vec3<f32>(0.0), c.rgb, inBounds);
  return vec3<u32>(clamp(round(rgb * 255.0), vec3<f32>(0.0), vec3<f32>(255.0)));
}
${GPU_ROI_WGSL_PACK}`;

function teardownGpuPreprocess() {
  const gpu = state.gpu;
  state.gpu = null;
  state.gpuZeroCopy = false;
  if (!gpu) {
    return;
  }
  try {
    if (gpu.inputTensor && !gpu.inputTensor.deleted) gpu.inputTensor.delete();
  } catch { /* ignore */ }
  try { gpu.inputBuffer?.destroy(); } catch { /* ignore */ }
  try { gpu.paramBuffer?.destroy(); } catch { /* ignore */ }
  try { gpu.readbackBuffer?.destroy(); } catch { /* ignore */ }
  try { gpu.srcTex2d?.destroy(); } catch { /* ignore */ }
}

function initGpuPreprocess(gpuDevice, Tensor, model) {
  teardownGpuPreprocess();
  try {
    const inputDetails = model.getInputDetails?.();
    const inputBuf = gpuDevice.createBuffer({
      size: ROI_SIZE * ROI_SIZE * 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const inputTensor = new Tensor(inputBuf, [1, ROI_SIZE, ROI_SIZE, 3], "uint8");
    const supported = inputDetails?.[0]?.supportedBufferTypes;
    if (supported && typeof supported.has === "function" && !supported.has(inputTensor.getBufferType())) {
      inputTensor.delete();
      inputBuf.destroy();
      return false;
    }

    const paramBuffer = gpuDevice.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const readbackBuffer = gpuDevice.createBuffer({
      size: BINARY_LM_BYTES + BINARY_SIG_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const sampler = gpuDevice.createSampler({ magFilter: "linear", minFilter: "linear" });
    const extMod = gpuDevice.createShaderModule({ code: GPU_ROI_EXTERNAL_WGSL });
    const texMod = gpuDevice.createShaderModule({ code: GPU_ROI_TEXTURE2D_WGSL });
    const externalPipeline = gpuDevice.createComputePipeline({
      layout: "auto",
      compute: { module: extMod, entryPoint: "main" },
    });
    const texture2dPipeline = gpuDevice.createComputePipeline({
      layout: "auto",
      compute: { module: texMod, entryPoint: "main" },
    });

    state.gpu = {
      device: gpuDevice,
      inputBuffer: inputBuf,
      inputTensor,
      paramBuffer,
      paramF32: new Float32Array(8),
      readbackBuffer,
      sampler,
      externalPipeline,
      texture2dPipeline,
      srcTex2d: null,
      srcTex2dW: 0,
      srcTex2dH: 0,
      srcTex2dBindGroup: null,
      externalVideoSupported: typeof gpuDevice.importExternalTexture === "function",
    };
    state.gpuZeroCopy = true;
    return true;
  } catch (err) {
    console.warn("WebGPU zero-copy ROI preprocessing unavailable; falling back to CPU canvas:", err);
    teardownGpuPreprocess();
    return false;
  }
}

function getSourceDimensions(source) {
  if (typeof HTMLVideoElement !== "undefined" && source instanceof HTMLVideoElement) {
    return [source.videoWidth, source.videoHeight];
  }
  if (typeof HTMLImageElement !== "undefined" && source instanceof HTMLImageElement) {
    return [source.naturalWidth || source.width, source.naturalHeight || source.height];
  }
  return [source.width || 0, source.height || 0];
}

function preprocessRoiOnGpu(source, roi) {
  const gpu = state.gpu;
  if (!gpu) {
    return false;
  }
  const [srcW, srcH] = getSourceDimensions(source);
  if (srcW <= 0 || srcH <= 0) {
    return false;
  }

  const dev = gpu.device;
  const p = gpu.paramF32;
  p[0] = roi.x;
  p[1] = roi.y;
  p[2] = roi.size;
  p[3] = srcW;
  p[4] = srcH;
  p[5] = 0;
  p[6] = 0;
  p[7] = 0;
  dev.queue.writeBuffer(gpu.paramBuffer, 0, p);

  const isVideo = typeof HTMLVideoElement !== "undefined" && source instanceof HTMLVideoElement;
  let pipeline = null;
  let bindGroup = null;

  if (isVideo && gpu.externalVideoSupported) {
    try {
      const extTex = dev.importExternalTexture({ source });
      pipeline = gpu.externalPipeline;
      bindGroup = dev.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: gpu.sampler },
          { binding: 1, resource: extTex },
          { binding: 2, resource: { buffer: gpu.inputBuffer } },
          { binding: 3, resource: { buffer: gpu.paramBuffer } },
        ],
      });
    } catch (err) {
      console.warn("importExternalTexture unavailable; switching to copyExternalImageToTexture:", err);
      gpu.externalVideoSupported = false;
    }
  }

  if (!bindGroup) {
    if (!gpu.srcTex2d || gpu.srcTex2dW !== srcW || gpu.srcTex2dH !== srcH) {
      try { gpu.srcTex2d?.destroy(); } catch { /* ignore */ }
      gpu.srcTex2d = dev.createTexture({
        size: [srcW, srcH],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      gpu.srcTex2dW = srcW;
      gpu.srcTex2dH = srcH;
      gpu.srcTex2dBindGroup = dev.createBindGroup({
        layout: gpu.texture2dPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: gpu.sampler },
          { binding: 1, resource: gpu.srcTex2d.createView() },
          { binding: 2, resource: { buffer: gpu.inputBuffer } },
          { binding: 3, resource: { buffer: gpu.paramBuffer } },
        ],
      });
    }
    dev.queue.copyExternalImageToTexture({ source }, { texture: gpu.srcTex2d }, [srcW, srcH]);
    pipeline = gpu.texture2dPipeline;
    bindGroup = gpu.srcTex2dBindGroup;
  }

  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(196);
  pass.end();
  dev.queue.submit([enc.finish()]);
  return true;
}

async function initGlrModel() {
  const requestedPrecision = ui.precisionSelect?.value === "fp32" ? "fp32" : "fp16";
  if (state.model && state.precision === requestedPrecision) {
    return state.model;
  }
  if (state.model) {
    teardownGpuPreprocess();
    if (!state.model.deleted) {
      state.model.delete();
    }
    state.model = null;
  }

  setPill(ui.enginePill, ui.engineStatus, "Loading…", "info");
  const litert = state.litert || (await import(LITERT_ESM_URL));
  state.litert = litert;

  if (!litert.getGlobalLiteRtPromise()) {
    const hasJspi = await litert.supportsFeature("jspi").catch(() => false);
    await litert.loadLiteRt(LITERT_WASM_DIR, { jspi: hasJspi });
  } else {
    await litert.getGlobalLiteRtPromise();
  }

  const modelUrl = resolveModelUrl();
  const modelBytes = await loadModelBytesWithCache(modelUrl);
  const { bytes: compiledBytes, patched } = patchGlrSmallForWebGpu(modelBytes);
  setProgress(true, "Compiling GLR-Small runtime…", modelBytes.byteLength, modelBytes.byteLength);

  // Note: isWebGPUSupported() in @litertjs/core@2.6.0 is synchronous (returns boolean).
  const webGpuSupported = Boolean(litert.isWebGPUSupported());
  let compiled = null;
  let accel = "wasm";
  let activePrecision = requestedPrecision;
  let webGpuFallbackReason = "";
  let gpuDevice = null;

  if (!webGpuSupported) {
    webGpuFallbackReason = "navigator.gpu is unavailable in this browser";
  } else {
    try {
      // getWebGpuDevice() in @litertjs/core@2.6.0 is synchronous (returns GPUDevice | null).
      gpuDevice = litert.getWebGpuDevice();
      if (!gpuDevice) {
        webGpuFallbackReason = "no WebGPU adapter was granted (check Hardware Acceleration in browser settings)";
      } else {
        try {
          compiled = await litert.loadAndCompile(compiledBytes, {
            accelerator: "webgpu",
            gpuOptions: { precision: requestedPrecision },
          });
        } catch (fpErr) {
          if (requestedPrecision === "fp16") {
            console.warn("WebGPU FP16 compilation failed; retrying with FP32:", fpErr);
            activePrecision = "fp32";
            compiled = await litert.loadAndCompile(compiledBytes, {
              accelerator: "webgpu",
              gpuOptions: { precision: "fp32" },
            });
          } else {
            throw fpErr;
          }
        }
        accel = compiled.options?.accelerator === "webgpu" ? "webgpu" : "wasm";
        if (accel !== "webgpu") {
          webGpuFallbackReason = "browser lacks WebAssembly JSPI for partial WebGPU delegation";
        }
      }
    } catch (err) {
      webGpuFallbackReason = err?.message || String(err);
      console.warn("WebGPU compilation failed; falling back to WASM XNNPACK CPU:", err);
    }
  }

  if (!compiled) {
    compiled = await litert.loadAndCompile(compiledBytes, { accelerator: "wasm" });
    accel = "wasm";
  }

  const isFullyAccelerated = accel === "webgpu" && Boolean(compiled.isFullyAccelerated);
  if (accel === "webgpu" && gpuDevice) {
    initGpuPreprocess(gpuDevice, litert.Tensor, compiled);
  } else {
    teardownGpuPreprocess();
  }

  state.model = compiled;
  state.accelerator = accel;
  state.precision = activePrecision;
  state.isFullyAccelerated = isFullyAccelerated;
  state.webGpuFallbackReason = webGpuFallbackReason;
  state.patchedForWebGpu = patched;
  setProgress(false, "", 0, 0);
  const precisionTag = activePrecision === "fp16" ? "FP16" : "FP32";
  setPill(
    ui.enginePill,
    ui.engineStatus,
    accel === "webgpu"
      ? (isFullyAccelerated ? `WebGPU ${precisionTag}` : `WebGPU ${precisionTag} (Hybrid)`)
      : "WASM CPU",
    accel === "webgpu" ? "ok" : "warn"
  );
  return compiled;
}

function makeFullFrameRoi(srcWidth, srcHeight) {
  const size = Math.max(srcWidth, srcHeight);
  const x = (srcWidth - size) * 0.5;
  const y = (srcHeight - size) * 0.5;
  return { x, y, size };
}

function computeBoundingBox(coords) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    if (IS_TONGUE[i]) {
      continue;
    }
    const x = coords[i * 2];
    const y = coords[i * 2 + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      continue;
    }
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (!Number.isFinite(minX) || maxX - minX < 8 || maxY - minY < 8) {
    return null;
  }
  return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY };
}

function roiFromBox(box, expansion = ROI_EXPANSION) {
  const side = Math.max(box.w, box.h) * (1 + expansion);
  const cx = (box.minX + box.maxX) * 0.5;
  const cy = (box.minY + box.maxY) * 0.5;
  return {
    x: cx - side * 0.5,
    y: cy - side * 0.5,
    size: Math.max(side, 24),
  };
}

function boxIou(a, b) {
  const ix0 = Math.max(a.minX, b.minX);
  const iy0 = Math.max(a.minY, b.minY);
  const ix1 = Math.min(a.maxX, b.maxX);
  const iy1 = Math.min(a.maxY, b.maxY);
  const iw = Math.max(0, ix1 - ix0);
  const ih = Math.max(0, iy1 - iy0);
  const inter = iw * ih;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function medianOf(arr) {
  let validCount = 0;
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      medianScratch[i] = v;
      validCount += 1;
    } else {
      medianScratch[i] = Infinity;
    }
  }
  if (validCount === 0) {
    return Infinity;
  }
  medianScratch.sort();
  return medianScratch[validCount >> 1];
}

function extractRoiRgb(source, roi) {
  roiCtx.fillStyle = "#000000";
  roiCtx.fillRect(0, 0, ROI_SIZE, ROI_SIZE);
  roiCtx.drawImage(source, roi.x, roi.y, roi.size, roi.size, 0, 0, ROI_SIZE, ROI_SIZE);
  const rgba = roiCtx.getImageData(0, 0, ROI_SIZE, ROI_SIZE).data;
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgbBuffer[j] = rgba[i];
    rgbBuffer[j + 1] = rgba[i + 1];
    rgbBuffer[j + 2] = rgba[i + 2];
  }
  return rgbBuffer;
}

function unpackOutputs(lmRaw, varRaw, roi) {
  const scale = roi.size / ROI_SIZE;
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    workCoords[i * 2] = roi.x + lmRaw[i * 2] * scale;
    workCoords[i * 2 + 1] = roi.y + lmRaw[i * 2 + 1] * scale;
    const variance = varRaw[i];
    workSigmas[i] = Number.isFinite(variance) && variance > 0 ? Math.sqrt(variance) / ROI_SIZE : 0.25;
  }
  return {
    coords: workCoords,
    sigmas: workSigmas,
    medianSigma: medianOf(workSigmas),
    box: computeBoundingBox(workCoords),
  };
}

async function runGlrOnRoi(source, roi) {
  const { Tensor } = state.litert;
  let usedGpuInput = false;
  let inputTensor = null;

  if (state.accelerator === "webgpu" && state.gpu) {
    usedGpuInput = preprocessRoiOnGpu(source, roi);
    if (usedGpuInput) {
      inputTensor = state.gpu.inputTensor;
    }
  }
  if (!inputTensor) {
    const rgb = extractRoiRgb(source, roi);
    inputTensor = new Tensor(rgb, [1, ROI_SIZE, ROI_SIZE, 3]);
  }

  let outputs = null;
  try {
    outputs = await state.model.run({ image: inputTensor });
    const lmTensor = outputs.landmarks_pixel;
    const varTensor = outputs.landmarks_variances;
    if (!lmTensor || !varTensor) {
      throw new Error("GLR-Small output missing landmarks_pixel or landmarks_variances.");
    }

    if (
      state.accelerator === "webgpu" &&
      state.gpu?.readbackBuffer &&
      lmTensor.accelerator === "webgpu" &&
      varTensor.accelerator === "webgpu"
    ) {
      const rb = state.gpu.readbackBuffer;
      try {
        const lmGpuBuf = lmTensor.toGpuBuffer();
        const varGpuBuf = varTensor.toGpuBuffer();
        const dev = state.gpu.device;
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(lmGpuBuf, 0, rb, 0, BINARY_LM_BYTES);
        enc.copyBufferToBuffer(varGpuBuf, 0, rb, BINARY_LM_BYTES, BINARY_SIG_BYTES);
        dev.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        try {
          const mapped = rb.getMappedRange();
          const lmRaw = new Float32Array(mapped, 0, LANDMARK_COUNT * 2);
          const varRaw = new Float32Array(mapped, BINARY_LM_BYTES, LANDMARK_COUNT);
          return unpackOutputs(lmRaw, varRaw, roi);
        } finally {
          rb.unmap();
        }
      } catch (rbErr) {
        console.warn("Single-fence GPU readback skipped; falling back to tensor.data():", rbErr);
      }
    }

    const [lmRaw, varRaw] = await Promise.all([lmTensor.data(), varTensor.data()]);
    return unpackOutputs(lmRaw, varRaw, roi);
  } finally {
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        if (tensor && !tensor.deleted) {
          tensor.delete();
        }
      }
    }
    if (!usedGpuInput && inputTensor && !inputTensor.deleted) {
      inputTensor.delete();
    }
  }
}

async function acquireFaceOnSource(source, width, height) {
  let roi = makeFullFrameRoi(width, height);
  let prevBox = null;
  let lastResult = null;

  for (let step = 0; step < 3; step++) {
    const res = await runGlrOnRoi(source, roi);
    if (!res.box || res.box.w < 24 || res.box.h < 24 || !Number.isFinite(res.medianSigma)) {
      state.lastAcquireSigma = res && Number.isFinite(res.medianSigma) ? res.medianSigma : null;
      return null;
    }
    lastResult = res;
    const nextRoi = roiFromBox(res.box, ROI_EXPANSION);
    if (prevBox && boxIou(prevBox, res.box) >= 0.9) {
      break;
    }
    prevBox = res.box;
    roi = nextRoi;
  }

  if (!lastResult || lastResult.medianSigma > MAX_SIGMA_ACQUIRE) {
    state.lastAcquireSigma = lastResult ? lastResult.medianSigma : null;
    return null;
  }

  state.lastAcquireSigma = null;
  return {
    result: lastResult,
    roi: roiFromBox(lastResult.box, ROI_EXPANSION),
  };
}

function buildBinaryPacket(coords, sigmas, imgW, imgH, nowEpochMs) {
  binaryPacketView.setUint8(0, 0x58); // 'X'
  binaryPacketView.setUint8(1, 0x46); // 'F'
  binaryPacketView.setUint8(2, 0x43); // 'C'
  binaryPacketView.setUint8(3, 0x31); // '1'
  binaryPacketView.setUint16(4, 1, true);
  binaryPacketView.setUint16(6, LANDMARK_COUNT, true);
  binaryPacketView.setBigInt64(8, BigInt(Math.trunc(nowEpochMs)), true);
  binaryPacketView.setFloat32(16, Number.isFinite(imgW) && imgW >= 0 ? imgW : 0, true);
  binaryPacketView.setFloat32(20, Number.isFinite(imgH) && imgH >= 0 ? imgH : 0, true);
  binaryLmView.set(coords);
  binarySigView.set(sigmas);
  return binaryPacketBuf;
}

function writeHandSection(view, offset, handWorld) {
  for (let i = 0; i < HAND_LANDMARK_COUNT; i++) {
    const p = handWorld[i];
    const base = offset + i * 12;
    view.setFloat32(base, Number.isFinite(p?.x) ? p.x : 0, true);
    view.setFloat32(base + 4, Number.isFinite(p?.y) ? p.y : 0, true);
    view.setFloat32(base + 8, Number.isFinite(p?.z) ? p.z : 0, true);
  }
  return offset + BINARY_V2_HAND_BYTES;
}

function buildBinaryV2Packet(coords, sigmas, poseWorld, leftHandWorld, rightHandWorld, imgW, imgH, nowEpochMs) {
  let flags = 0;
  const hasFace = Boolean(coords && sigmas && coords.length >= LANDMARK_COUNT * 2 && sigmas.length >= LANDMARK_COUNT);
  const hasPose = Boolean(poseWorld && poseWorld.length >= POSE_LANDMARK_COUNT);
  const hasLeftHand = Boolean(leftHandWorld && leftHandWorld.length >= HAND_LANDMARK_COUNT);
  const hasRightHand = Boolean(rightHandWorld && rightHandWorld.length >= HAND_LANDMARK_COUNT);

  if (hasFace) flags |= FLAG_HAS_FACE;
  if (hasPose) flags |= FLAG_HAS_POSE;
  if (hasLeftHand) flags |= FLAG_HAS_LEFT_HAND;
  if (hasRightHand) flags |= FLAG_HAS_RIGHT_HAND;
  if (flags === 0) {
    return null;
  }

  binaryV2View.setUint8(0, 0x58); // 'X'
  binaryV2View.setUint8(1, 0x46); // 'F'
  binaryV2View.setUint8(2, 0x43); // 'C'
  binaryV2View.setUint8(3, 0x32); // '2'
  binaryV2View.setUint16(4, 2, true);
  binaryV2View.setUint16(6, flags, true);
  binaryV2View.setBigInt64(8, BigInt(Math.trunc(nowEpochMs)), true);
  binaryV2View.setFloat32(16, Number.isFinite(imgW) && imgW >= 0 ? imgW : 0, true);
  binaryV2View.setFloat32(20, Number.isFinite(imgH) && imgH >= 0 ? imgH : 0, true);
  binaryV2View.setUint16(24, hasFace ? LANDMARK_COUNT : 0, true);
  binaryV2View.setUint16(26, 0, true);

  let offset = BINARY_V2_HEADER_BYTES;
  if (hasFace) {
    const lmOut = new Float32Array(binaryV2Buf, offset, LANDMARK_COUNT * 2);
    const sigOut = new Float32Array(binaryV2Buf, offset + BINARY_LM_BYTES, LANDMARK_COUNT);
    lmOut.set(coords instanceof Float32Array ? coords.subarray(0, LANDMARK_COUNT * 2) : coords);
    sigOut.set(sigmas instanceof Float32Array ? sigmas.subarray(0, LANDMARK_COUNT) : sigmas);
    offset += BINARY_V2_FACE_BYTES;
  }

  if (hasPose) {
    for (let i = 0; i < POSE_LANDMARK_COUNT; i++) {
      const p = poseWorld[i];
      const base = offset + i * 16;
      binaryV2View.setFloat32(base, Number.isFinite(p?.x) ? p.x : 0, true);
      binaryV2View.setFloat32(base + 4, Number.isFinite(p?.y) ? p.y : 0, true);
      binaryV2View.setFloat32(base + 8, Number.isFinite(p?.z) ? p.z : 0, true);
      const vis = Number.isFinite(p?.visibility) ? Math.max(0, Math.min(1, p.visibility)) : 0;
      binaryV2View.setFloat32(base + 12, vis, true);
    }
    offset += BINARY_V2_POSE_BYTES;
  }

  if (hasLeftHand) {
    offset = writeHandSection(binaryV2View, offset, leftHandWorld);
  }
  if (hasRightHand) {
    offset = writeHandSection(binaryV2View, offset, rightHandWorld);
  }

  return new Uint8Array(binaryV2Buf, 0, offset);
}

function buildProtocolPacket(coords, sigmas, imgW, imgH, nowEpochMs) {
  const lm = new Array(LANDMARK_COUNT * 2);
  const sig = new Array(LANDMARK_COUNT);
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    lm[i * 2] = round1(coords[i * 2]);
    lm[i * 2 + 1] = round1(coords[i * 2 + 1]);
    sig[i] = round4(sigmas[i]);
  }
  return JSON.stringify({
    v: 1,
    ts: Math.trunc(nowEpochMs),
    img: [Math.round(imgW), Math.round(imgH)],
    lm,
    sig,
  });
}

function dist2D(coords, a, b) {
  return Math.hypot(coords[a * 2] - coords[b * 2], coords[a * 2 + 1] - coords[b * 2 + 1]);
}

function computePreviewSignals(coords, medianSigma) {
  const confidence = Math.max(0, Math.min(1, 1 - (medianSigma - 0.005) / 0.06));
  const eyeWidthL = Math.max(dist2D(coords, LM.eyeLeftOuter, LM.eyeLeftInner), 1e-3);
  const eyeWidthR = Math.max(dist2D(coords, LM.eyeRightOuter, LM.eyeRightInner), 1e-3);
  const eyeGapL = dist2D(coords, LM.eyeLeftUpper, LM.eyeLeftLower) / eyeWidthL;
  const eyeGapR = dist2D(coords, LM.eyeRightUpper, LM.eyeRightLower) / eyeWidthR;
  const interEye = Math.max(dist2D(coords, LM.eyeLeftInner, LM.eyeRightInner), 1e-3);
  const jawRatio = dist2D(coords, LM.noseBase, LM.chin) / interEye;
  const cornerYRatio =
    (coords[LM.noseBase * 2 + 1] - 0.5 * (coords[LM.cornerLeft * 2 + 1] + coords[LM.cornerRight * 2 + 1])) /
    interEye;

  if (state.neutralEyeGapL === 0) {
    state.neutralEyeGapL = eyeGapL;
    state.neutralEyeGapR = eyeGapR;
    state.neutralJawRatio = jawRatio;
    state.neutralCornerYRatio = cornerYRatio;
  } else {
    // Gently adapt upper baselines to the user's neutral posture.
    if (eyeGapL > state.neutralEyeGapL) state.neutralEyeGapL = state.neutralEyeGapL * 0.9 + eyeGapL * 0.1;
    if (eyeGapR > state.neutralEyeGapR) state.neutralEyeGapR = state.neutralEyeGapR * 0.9 + eyeGapR * 0.1;
    if (jawRatio < state.neutralJawRatio) state.neutralJawRatio = state.neutralJawRatio * 0.9 + jawRatio * 0.1;
    if (cornerYRatio < state.neutralCornerYRatio) {
      state.neutralCornerYRatio = state.neutralCornerYRatio * 0.95 + cornerYRatio * 0.05;
    }
  }

  const blinkL = Math.max(0, Math.min(1, 1 - eyeGapL / Math.max(state.neutralEyeGapL, 0.1)));
  const blinkR = Math.max(0, Math.min(1, 1 - eyeGapR / Math.max(state.neutralEyeGapR, 0.1)));
  const jawOpen = Math.max(0, Math.min(1, (jawRatio - state.neutralJawRatio) / 0.85));
  const smile = Math.max(0, Math.min(1, (cornerYRatio - state.neutralCornerYRatio) / 0.4));
  return { confidence, jawOpen, blinkL, blinkR, smile };
}

function drawNormalizedEdges(ctx, landmarks, edges, imgW, imgH, strokeStyle, lineWidth) {
  if (!landmarks || landmarks.length === 0) {
    return;
  }
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (let i = 0; i < edges.length; i++) {
    const [a, b] = edges[i];
    const pa = landmarks[a];
    const pb = landmarks[b];
    if (!pa || !pb) continue;
    ctx.moveTo(pa.x * imgW, pa.y * imgH);
    ctx.lineTo(pb.x * imgW, pb.y * imgH);
  }
  ctx.stroke();
}

function drawOverlay(coords, box, imgW, imgH, mp) {
  if (!overlayCtx || !ui.previewToggle.checked || !ui.overlayToggle.checked) {
    return;
  }
  const canvas = ui.overlayCanvas;
  if (canvas.width !== imgW || canvas.height !== imgH) {
    canvas.width = imgW;
    canvas.height = imgH;
  }
  overlayCtx.clearRect(0, 0, canvas.width, canvas.height);

  if (mp?.poseImage) {
    drawNormalizedEdges(overlayCtx, mp.poseImage, POSE_OVERLAY_EDGES, imgW, imgH, "rgba(88, 210, 255, 0.8)", 2.25);
  }
  if (mp?.leftHandImage) {
    drawNormalizedEdges(overlayCtx, mp.leftHandImage, HAND_OVERLAY_EDGES, imgW, imgH, "rgba(245, 176, 65, 0.9)", 2.0);
  }
  if (mp?.rightHandImage) {
    drawNormalizedEdges(overlayCtx, mp.rightHandImage, HAND_OVERLAY_EDGES, imgW, imgH, "rgba(195, 130, 255, 0.9)", 2.0);
  }

  if (box) {
    overlayCtx.strokeStyle = "rgba(88, 166, 255, 0.45)";
    overlayCtx.lineWidth = 1.5;
    overlayCtx.strokeRect(box.minX, box.minY, box.w, box.h);
  }

  if (coords) {
    overlayCtx.strokeStyle = "rgba(63, 185, 80, 0.72)";
    overlayCtx.lineWidth = 1.25;
    overlayCtx.beginPath();
    for (let i = 0; i < PREVIEW_EDGES.length; i++) {
      const [a, b] = PREVIEW_EDGES[i];
      overlayCtx.moveTo(coords[a * 2], coords[a * 2 + 1]);
      overlayCtx.lineTo(coords[b * 2], coords[b * 2 + 1]);
    }
    overlayCtx.stroke();
  }
}

function updateReadout(locked, result, nowMs) {
  if (nowMs - state.lastReadoutUpdateMs < 50) {
    return;
  }
  state.lastReadoutUpdateMs = nowMs;

  if (!locked || !result) {
    setPill(ui.facePill, ui.faceStatus, "Searching", "warn");
    ui.bars.confidence.style.width = "0%";
    ui.vals.confidence.textContent = "0%";
    ui.roiReadout.textContent = Number.isFinite(state.lastAcquireSigma)
      ? `roi: searching for face… (σ=${state.lastAcquireSigma.toFixed(3)})`
      : "roi: searching for face…";
  } else {
    const sig = computePreviewSignals(result.coords, result.medianSigma);
    const confPct = Math.round(sig.confidence * 100);
    setPill(ui.facePill, ui.faceStatus, `Locked · ${confPct}%`, confPct >= 60 ? "ok" : "warn");

    ui.bars.confidence.style.width = `${confPct}%`;
    ui.vals.confidence.textContent = `${confPct}%`;
    ui.bars.jawOpen.style.width = `${(sig.jawOpen * 100).toFixed(1)}%`;
    ui.vals.jawOpen.textContent = sig.jawOpen.toFixed(2);
    ui.bars.blinkL.style.width = `${(sig.blinkL * 100).toFixed(1)}%`;
    ui.vals.blinkL.textContent = sig.blinkL.toFixed(2);
    ui.bars.blinkR.style.width = `${(sig.blinkR * 100).toFixed(1)}%`;
    ui.vals.blinkR.textContent = sig.blinkR.toFixed(2);
    ui.bars.smile.style.width = `${(sig.smile * 100).toFixed(1)}%`;
    ui.vals.smile.textContent = sig.smile.toFixed(2);

    const roi = state.currentRoi;
    if (roi) {
      ui.roiReadout.textContent = `roi: ${Math.round(roi.size)}px @ (${Math.round(roi.x)}, ${Math.round(roi.y)}) · σ=${result.medianSigma.toFixed(4)}`;
    }
  }

  updateMediaPipePills(nowMs);
  ui.packetStats.textContent =
    `sent: ${state.framesSent} · skipped: ${state.framesSkipped} · payload: ${state.lastPayloadBytes} B · infer: face ${state.avgInferMs.toFixed(1)} ms · mp ${state.avgMpInferMs.toFixed(1)} ms`;
}

function updateFps(nowMs) {
  if (state.fpsWindowStartMs === 0) {
    state.fpsWindowStartMs = nowMs;
    state.fpsFrameCount = 0;
  }
  state.fpsFrameCount += 1;
  const elapsed = nowMs - state.fpsWindowStartMs;
  if (elapsed >= 500) {
    const fps = (state.fpsFrameCount * 1000) / elapsed;
    setPill(ui.fpsPill, ui.fpsReadout, fps.toFixed(1), fps >= 15 ? "ok" : "warn");
    state.fpsFrameCount = 0;
    state.fpsWindowStartMs = nowMs;
  }
}

function resetReadout() {
  setPill(ui.facePill, ui.faceStatus, "Idle", "idle");
  setPill(ui.fpsPill, ui.fpsReadout, "0.0", "idle");
  setPill(ui.bodyPill, ui.bodyStatus, ui.bodyToggle?.checked ? "Idle" : "Off", "idle");
  setPill(ui.handsPill, ui.handsStatus, ui.handsToggle?.checked ? "Idle" : "Off", "idle");
  for (const key of Object.keys(ui.bars)) {
    ui.bars[key].style.width = "0%";
  }
  ui.vals.confidence.textContent = "0%";
  ui.vals.jawOpen.textContent = "0.00";
  ui.vals.blinkL.textContent = "0.00";
  ui.vals.blinkR.textContent = "0.00";
  ui.vals.smile.textContent = "0.00";
  ui.roiReadout.textContent = "roi: searching…";
  ui.packetStats.textContent =
    `sent: ${state.framesSent} · skipped: ${state.framesSkipped} · payload: ${state.lastPayloadBytes} B · infer: face 0.0 ms · mp 0.0 ms`;
  if (overlayCtx) {
    overlayCtx.clearRect(0, 0, ui.overlayCanvas.width, ui.overlayCanvas.height);
  }
}

function clearReconnectTimer() {
  if (state.reconnectTimerId !== null) {
    window.clearTimeout(state.reconnectTimerId);
    state.reconnectTimerId = null;
  }
}

function closeWebSocket() {
  clearReconnectTimer();
  const ws = state.ws;
  state.ws = null;
  if (ws) {
    ws.onopen = null;
    ws.onmessage = null;
    ws.onerror = null;
    ws.onclose = null;
    try {
      ws.close(1000, "Stopped");
    } catch {
      // Ignore close error.
    }
  }
  setPill(ui.wsPill, ui.wsStatus, "Disconnected", "idle");
}

function scheduleReconnect(runToken) {
  if (!state.isTracking || runToken !== state.activeRunToken) {
    return;
  }
  clearReconnectTimer();
  const delayMs = RECONNECT_DELAYS_MS[Math.min(state.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
  state.reconnectAttempt += 1;
  setPill(ui.wsPill, ui.wsStatus, "Reconnecting…", "warn");
  state.reconnectTimerId = window.setTimeout(() => {
    state.reconnectTimerId = null;
    connectWebSocket(runToken);
  }, delayMs);
}

function connectWebSocket(runToken) {
  if (!state.isTracking || runToken !== state.activeRunToken) {
    return;
  }
  closeWebSocket();
  setPill(ui.wsPill, ui.wsStatus, "Connecting…", "info");
  let ws;
  try {
    ws = new WebSocket(state.wsUrl);
  } catch (err) {
    showBanner(`WebSocket error: ${err.message}`, "error");
    scheduleReconnect(runToken);
    return;
  }
  state.ws = ws;
  ws.onopen = () => {
    if (runToken !== state.activeRunToken || state.ws !== ws) {
      ws.close();
      return;
    }
    state.reconnectAttempt = 0;
    setPill(ui.wsPill, ui.wsStatus, "Connected", "ok");
  };
  ws.onclose = () => {
    if (state.ws !== ws) {
      return;
    }
    state.ws = null;
    if (state.isTracking && runToken === state.activeRunToken) {
      scheduleReconnect(runToken);
    } else {
      setPill(ui.wsPill, ui.wsStatus, "Disconnected", "idle");
    }
  };
  ws.onerror = () => {
    // Handled by onclose.
  };
}

function sendPacket(payload) {
  const ws = state.ws;
  if (!payload || !ws || ws.readyState !== WebSocket.OPEN) {
    return;
  }
  if (ws.bufferedAmount > MAX_BUFFERED_BYTES) {
    state.framesSkipped += 1;
    return;
  }
  try {
    ws.send(payload);
    state.framesSent += 1;
    state.lastPayloadBytes =
      payload instanceof ArrayBuffer
        ? payload.byteLength
        : (typeof payload.byteLength === "number" ? payload.byteLength : payload.length);
  } catch {
    state.framesSkipped += 1;
  }
}

function buildOutgoingPacket(coords, sigmas, mp, imgW, imgH, nowEpochMs) {
  const useV2 = Boolean(
    ui.bodyToggle?.checked ||
    ui.handsToggle?.checked ||
    mp?.poseWorld ||
    mp?.leftHandWorld ||
    mp?.rightHandWorld
  );
  if (useV2) {
    return buildBinaryV2Packet(
      coords,
      sigmas,
      mp?.poseWorld || null,
      mp?.leftHandWorld || null,
      mp?.rightHandWorld || null,
      imgW,
      imgH,
      nowEpochMs
    );
  }
  return coords && sigmas ? buildBinaryPacket(coords, sigmas, imgW, imgH, nowEpochMs) : null;
}

async function processFrame(runToken, mediaTime) {
  if (!state.isTracking || runToken !== state.activeRunToken || state.inferenceInFlight) {
    return;
  }
  const video = ui.video;
  if (video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return;
  }
  const frameKey = Number.isFinite(mediaTime) ? mediaTime : video.currentTime;
  if (frameKey === state.lastVideoCurrentTime) {
    return;
  }
  state.lastVideoCurrentTime = frameKey;
  state.inferenceInFlight = true;

  const w = video.videoWidth;
  const h = video.videoHeight;
  const nowPerf = performance.now();

  try {
    const mp = stepMediaPipeVideo(video, nowPerf);
    if (!state.currentRoi) {
      const acquired = await acquireFaceOnSource(video, w, h);
      if (!state.isTracking || runToken !== state.activeRunToken) {
        return;
      }
      if (!acquired) {
        const bodyOnlyPacket = buildOutgoingPacket(null, null, mp, w, h, Date.now());
        if (bodyOnlyPacket) {
          sendPacket(bodyOnlyPacket);
        }
        drawOverlay(null, null, w, h, mp);
        updateFps(nowPerf);
        updateReadout(false, null, nowPerf);
        return;
      }
      state.currentRoi = acquired.roi;
      state.consecutiveLostFrames = 0;
      const packet = buildOutgoingPacket(acquired.result.coords, acquired.result.sigmas, mp, w, h, Date.now());
      sendPacket(packet);
      drawOverlay(acquired.result.coords, acquired.result.box, w, h, mp);
      updateFps(nowPerf);
      updateReadout(true, acquired.result, nowPerf);
      return;
    }

    const inferStart = performance.now();
    const res = await runGlrOnRoi(video, state.currentRoi);
    const inferMs = performance.now() - inferStart;
    state.avgInferMs = state.avgInferMs <= 0 ? inferMs : state.avgInferMs * 0.8 + inferMs * 0.2;

    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }

    if (!res.box || res.box.w < 24 || res.box.h < 24 || res.medianSigma > MAX_SIGMA_LOST) {
      state.consecutiveLostFrames += 1;
      if (state.consecutiveLostFrames >= LOST_FRAMES_BEFORE_REACQUIRE) {
        state.currentRoi = null;
        state.consecutiveLostFrames = 0;
      }
      const bodyOnlyPacket = buildOutgoingPacket(null, null, mp, w, h, Date.now());
      if (bodyOnlyPacket) {
        sendPacket(bodyOnlyPacket);
      }
      drawOverlay(null, null, w, h, mp);
      updateReadout(false, null, nowPerf);
      return;
    }

    state.consecutiveLostFrames = 0;
    const nextRoi = roiFromBox(res.box, ROI_EXPANSION);
    // Smooth ROI gently to eliminate crop jitter while staying responsive to head translation.
    const alpha = 0.45;
    state.currentRoi = {
      x: state.currentRoi.x * (1 - alpha) + nextRoi.x * alpha,
      y: state.currentRoi.y * (1 - alpha) + nextRoi.y * alpha,
      size: state.currentRoi.size * (1 - alpha) + nextRoi.size * alpha,
    };

    const packet = buildOutgoingPacket(res.coords, res.sigmas, mp, w, h, Date.now());
    sendPacket(packet);
    drawOverlay(res.coords, res.box, w, h, mp);
    updateFps(nowPerf);
    updateReadout(true, res, nowPerf);
  } catch (err) {
    console.error("GLR-Small frame error:", err);
    if (nowPerf - (state.lastErrorBannerMs ?? -Infinity) >= 2000) {
      state.lastErrorBannerMs = nowPerf;
      showBanner(`GLR-Small frame error: ${err?.message || err}`, "error");
    }
  } finally {
    state.inferenceInFlight = false;
  }
}

function startBackgroundTicker(runToken) {
  stopBackgroundTicker();
  try {
    const workerCode = "let t=setInterval(()=>postMessage(0),16);onmessage=()=>clearInterval(t);";
    const blob = new Blob([workerCode], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    const worker = new Worker(url);
    worker.onmessage = () => {
      if (document.hidden) {
        void processFrame(runToken);
      }
    };
    state.bgWorker = worker;
    state.bgWorkerUrl = url;
  } catch {
    // Optional fallback; foreground loop continues normally.
  }
}

function stopBackgroundTicker() {
  if (state.bgWorker) {
    try {
      state.bgWorker.postMessage(1);
      state.bgWorker.terminate();
    } catch {
      // Ignore worker teardown error.
    }
    state.bgWorker = null;
  }
  if (state.bgWorkerUrl) {
    URL.revokeObjectURL(state.bgWorkerUrl);
    state.bgWorkerUrl = null;
  }
}

function scheduleNextFrame(runToken) {
  const video = ui.video;
  if (typeof video.requestVideoFrameCallback === "function") {
    state.vfcId = video.requestVideoFrameCallback((_now, metadata) => {
      state.vfcId = null;
      if (!state.isTracking || runToken !== state.activeRunToken) {
        return;
      }
      void processFrame(runToken, metadata?.mediaTime);
      scheduleNextFrame(runToken);
    });
    return;
  }
  state.rafId = window.requestAnimationFrame(() => {
    state.rafId = null;
    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }
    void processFrame(runToken);
    scheduleNextFrame(runToken);
  });
}

async function startCamera(deviceId) {
  setPill(ui.camPill, ui.camStatus, "Requesting…", "info");
  const constraints = {
    audio: false,
    video: {
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 60 },
    },
  };
  if (deviceId) {
    constraints.video.deviceId = { exact: deviceId };
  }
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  ui.video.srcObject = stream;
  await ui.video.play();
  state.mediaStream = stream;
  const trackSettings = stream.getVideoTracks()[0]?.getSettings?.() || {};
  await enumerateCameras(deviceId || trackSettings.deviceId);
  const w = trackSettings.width || ui.video.videoWidth || 0;
  const h = trackSettings.height || ui.video.videoHeight || 0;
  const hz = Number.isFinite(trackSettings.frameRate) && trackSettings.frameRate > 0
    ? `${Math.round(trackSettings.frameRate)}Hz`
    : "active";
  setPill(ui.camPill, ui.camStatus, w > 0 && h > 0 ? `${w}×${h} · ${hz}` : "Active", "ok");
}

function stopCamera() {
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((track) => track.stop());
    state.mediaStream = null;
  }
  ui.video.srcObject = null;
  setPill(ui.camPill, ui.camStatus, "Idle", "idle");
}

async function startTracking() {
  if (state.isTracking) {
    return;
  }
  clearBanner();

  let wsUrl;
  try {
    wsUrl = validateWsUrl(ui.wsUrlInput.value);
  } catch (err) {
    showBanner(err.message, "error");
    return;
  }

  const runToken = ++state.activeRunToken;
  state.isTracking = true;
  state.wsUrl = wsUrl;
  state.currentRoi = null;
  state.consecutiveLostFrames = 0;
  state.lastVideoCurrentTime = -1;
  state.fpsFrameCount = 0;
  state.fpsWindowStartMs = 0;
  state.avgInferMs = 0;
  state.avgMpInferMs = 0;
  state.mpFrameParity = 0;
  clearMediaPipeDetections();
  state.framesSent = 0;
  state.framesSkipped = 0;
  state.lastPayloadBytes = 0;
  state.neutralEyeGapL = 0;
  state.neutralEyeGapR = 0;
  state.neutralJawRatio = 0;
  state.neutralCornerYRatio = 0;

  ui.startBtn.disabled = true;
  ui.stopBtn.disabled = false;
  ui.cameraSelect.disabled = true;
  if (ui.precisionSelect) ui.precisionSelect.disabled = true;

  try {
    connectWebSocket(runToken);
    await Promise.all([
      initGlrModel(),
      startCamera(ui.cameraSelect.value),
    ]);
    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }
    if (ui.bodyToggle?.checked || ui.handsToggle?.checked) {
      void ensureMediaPipeTasks({ runningMode: "VIDEO" });
    }
    const pTag = state.precision === "fp16" ? "FP16" : "FP32";
    const zeroCopyTag = state.gpuZeroCopy ? " · zero-copy GPU crop" : "";
    const mpTag = (ui.bodyToggle?.checked || ui.handsToggle?.checked) ? " + MediaPipe Body/Hands" : "";
    showBanner(
      state.accelerator === "webgpu"
        ? state.isFullyAccelerated
          ? `Tracking live with Google GNM GLR-Small on WebGPU ${pTag}${zeroCopyTag}${mpTag}.`
          : `Tracking live with Google GNM GLR-Small on WebGPU ${pTag} (hybrid GPU + WASM)${zeroCopyTag}${mpTag}.`
        : `Tracking live with Google GNM GLR-Small on WASM CPU (${state.webGpuFallbackReason || "WebGPU unavailable"})${mpTag}.`,
      state.accelerator === "webgpu" ? "ok" : "warn"
    );
    scheduleNextFrame(runToken);
    startBackgroundTicker(runToken);
  } catch (err) {
    console.error("Failed to start GLR-Small tracker:", err);
    stopTracking();
    showBanner(`Could not start tracker: ${err.message || err}`, "error");
    setPill(ui.enginePill, ui.engineStatus, "Error", "error");
  }
}

function stopTracking() {
  state.isTracking = false;
  state.activeRunToken += 1;
  if (state.vfcId !== null && typeof ui.video.cancelVideoFrameCallback === "function") {
    ui.video.cancelVideoFrameCallback(state.vfcId);
    state.vfcId = null;
  }
  if (state.rafId !== null) {
    window.cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  stopBackgroundTicker();
  closeWebSocket();
  stopCamera();
  clearMediaPipeDetections();
  setProgress(false, "", 0, 0);
  ui.startBtn.disabled = false;
  ui.stopBtn.disabled = true;
  ui.cameraSelect.disabled = false;
  if (ui.precisionSelect) ui.precisionSelect.disabled = false;
  resetReadout();
}

async function clearCachedModel() {
  try {
    if (typeof caches !== "undefined") {
      await Promise.all([
        caches.delete(MODEL_CACHE_NAME),
        caches.delete(MEDIAPIPE_CACHE_NAME),
      ]);
    }
    teardownGpuPreprocess();
    if (state.model && !state.model.deleted) {
      state.model.delete();
    }
    state.model = null;
    state.isFullyAccelerated = false;
    state.webGpuFallbackReason = "";
    closeMediaPipeTasks();
    setPill(ui.enginePill, ui.engineStatus, "Not loaded", "idle");
    showBanner("Cleared cached GLR-Small and MediaPipe models. They will re-download next time you click Start Tracking.", "info");
  } catch (err) {
    showBanner(`Could not clear cache: ${err.message || err}`, "error");
  }
}

function initUi() {
  ui.wsUrlInput.value = deriveDefaultWsUrl();
  ui.previewToggle.checked = false;
  applyPreviewVisibility(false);

  ui.previewToggle.addEventListener("change", () => {
    applyPreviewVisibility(ui.previewToggle.checked);
  });
  ui.overlayToggle.addEventListener("change", () => {
    if (!ui.overlayToggle.checked && overlayCtx) {
      overlayCtx.clearRect(0, 0, ui.overlayCanvas.width, ui.overlayCanvas.height);
    }
  });
  if (ui.bodyToggle) {
    ui.bodyToggle.addEventListener("change", () => {
      if (!ui.bodyToggle.checked) {
        if (state.poseLandmarker) {
          try { state.poseLandmarker.close(); } catch { /* ignore */ }
          state.poseLandmarker = null;
          state.poseModelVariant = null;
          state.poseDelegate = "none";
        }
        state.lastPoseWorld = null;
        state.lastPoseImage = null;
        state.lastPoseTimeMs = -Infinity;
      } else if (state.isTracking) {
        void ensureMediaPipeTasks({ wantBody: true, wantHands: false, runningMode: "VIDEO" });
      }
      updateMediaPipePills(performance.now());
    });
  }
  if (ui.handsToggle) {
    ui.handsToggle.addEventListener("change", () => {
      if (!ui.handsToggle.checked) {
        if (state.handLandmarker) {
          try { state.handLandmarker.close(); } catch { /* ignore */ }
          state.handLandmarker = null;
          state.handDelegate = "none";
        }
        state.lastLeftHandWorld = null;
        state.lastLeftHandImage = null;
        state.lastRightHandWorld = null;
        state.lastRightHandImage = null;
        state.lastHandsTimeMs = -Infinity;
      } else if (state.isTracking) {
        void ensureMediaPipeTasks({ wantBody: false, wantHands: true, runningMode: "VIDEO" });
      }
      updateMediaPipePills(performance.now());
    });
  }
  if (ui.poseModelSelect) {
    ui.poseModelSelect.addEventListener("change", () => {
      if (state.poseLandmarker) {
        try { state.poseLandmarker.close(); } catch { /* ignore */ }
        state.poseLandmarker = null;
        state.poseModelVariant = null;
        state.poseDelegate = "none";
      }
      state.lastPoseWorld = null;
      state.lastPoseImage = null;
      state.lastPoseTimeMs = -Infinity;
      if (state.isTracking && ui.bodyToggle?.checked) {
        void ensureMediaPipeTasks({ wantBody: true, wantHands: false, runningMode: "VIDEO" });
      }
      updateMediaPipePills(performance.now());
    });
  }
  if (ui.precisionSelect) {
    ui.precisionSelect.addEventListener("change", () => {
      if (!state.isTracking && state.model) {
        teardownGpuPreprocess();
        if (!state.model.deleted) {
          state.model.delete();
        }
        state.model = null;
        state.isFullyAccelerated = false;
        setPill(ui.enginePill, ui.engineStatus, "Not loaded", "idle");
      }
    });
  }
  ui.refreshCamerasBtn.addEventListener("click", () => void enumerateCameras());
  ui.startBtn.addEventListener("click", () => void startTracking());
  ui.stopBtn.addEventListener("click", () => stopTracking());
  ui.clearCacheBtn.addEventListener("click", () => void clearCachedModel());
  ui.popOutBtn.addEventListener("click", () => {
    window.open(window.location.href, "xivfacecap-tracker", "popup=yes,width=980,height=720");
  });

  window.addEventListener("beforeunload", () => stopTracking());
  void enumerateCameras();
  updateMediaPipePills(performance.now());

  // Expose minimal self-test hook for automated headless verification without leaking camera streams.
  window.__xivFaceCapTest = {
    initModel: initGlrModel,
    initMediaPipe: (opts) => ensureMediaPipeTasks(opts),
    acquireOnImage: (img) => acquireFaceOnSource(img, img.naturalWidth, img.naturalHeight),
    detectMediaPipeOnImage: (img) => {
      const pRes = state.poseLandmarker ? state.poseLandmarker.detect(img) : null;
      const hRes = state.handLandmarker ? state.handLandmarker.detect(img) : null;
      const poseWorld = pRes?.worldLandmarks?.[0] || null;
      const poseImage = pRes?.landmarks?.[0] || null;
      const hands = hRes ? extractHandsBySide(hRes, poseImage) : { leftWorld: null, rightWorld: null };
      return {
        poseWorld,
        poseImage,
        leftHandWorld: hands.leftWorld,
        rightHandWorld: hands.rightWorld,
      };
    },
    buildPacket: buildProtocolPacket,
    buildBinaryPacket: (coords, sigmas, imgW, imgH, ts) => buildBinaryPacket(coords, sigmas, imgW, imgH, ts).slice(0),
    buildBinaryV2Packet: (coords, sigmas, poseWorld, leftHandWorld, rightHandWorld, imgW, imgH, ts) => {
      const pkt = buildBinaryV2Packet(coords, sigmas, poseWorld, leftHandWorld, rightHandWorld, imgW, imgH, ts);
      return pkt ? pkt.slice(0) : null;
    },
    getState: () => ({
      accelerator: state.accelerator,
      precision: state.precision,
      gpuZeroCopy: state.gpuZeroCopy,
      binaryProtocol: true,
      avgInferMs: state.avgInferMs,
      avgMpInferMs: state.avgMpInferMs,
      isFullyAccelerated: state.isFullyAccelerated,
      webGpuFallbackReason: state.webGpuFallbackReason,
      patchedForWebGpu: state.patchedForWebGpu,
      previewDefaultOn: ui.previewToggle.checked,
      landmarkCount: LANDMARK_COUNT,
      bodyEnabled: Boolean(ui.bodyToggle?.checked),
      handsEnabled: Boolean(ui.handsToggle?.checked),
      poseLoaded: Boolean(state.poseLandmarker),
      handLoaded: Boolean(state.handLandmarker),
      poseDelegate: state.poseDelegate,
      handDelegate: state.handDelegate,
      mpError: state.mpError,
    }),
  };
}

initUi();
