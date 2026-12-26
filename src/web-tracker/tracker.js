// XivFaceCap Browser Webcam Tracker — Native 60 FPS Google MediaPipe (Face + Pose + Hands)
// Worker 1 owns MediaStreamTrackProcessor.readable + FaceLandmarker (GPU) + WebSocket (XFC3),
// completely off the main thread so backgrounded/occluded tabs never throttle.
// Worker 2 runs Pose + Hands on CPU (XNNPACK) via direct MessageChannel so it never contends with FFXIV/Face GPU.

const MEDIAPIPE_ESM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
const MEDIAPIPE_WASM_DIR = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MEDIAPIPE_CACHE_NAME = "xivfacecap-mediapipe-v1";
const LEGACY_GLR_CACHE_NAME = "xivfacecap-glr-v4";

const FACE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";
const FACE_MODEL_BYTES = 3758596;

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

// Canonical 52 Apple ARKit camelCase blendshape names matching BlendShapeNames in XivFaceCap.Core.
const CANONICAL_BLENDSHAPES = Object.freeze([
  "browDownLeft",
  "browDownRight",
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "cheekPuff",
  "cheekSquintLeft",
  "cheekSquintRight",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeLookDownLeft",
  "eyeLookDownRight",
  "eyeLookInLeft",
  "eyeLookInRight",
  "eyeLookOutLeft",
  "eyeLookOutRight",
  "eyeLookUpLeft",
  "eyeLookUpRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "eyeWideLeft",
  "eyeWideRight",
  "jawForward",
  "jawLeft",
  "jawOpen",
  "jawRight",
  "mouthClose",
  "mouthDimpleLeft",
  "mouthDimpleRight",
  "mouthFrownLeft",
  "mouthFrownRight",
  "mouthFunnel",
  "mouthLeft",
  "mouthLowerDownLeft",
  "mouthLowerDownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthPucker",
  "mouthRight",
  "mouthRollLower",
  "mouthRollUpper",
  "mouthShrugLower",
  "mouthShrugUpper",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthUpperUpLeft",
  "mouthUpperUpRight",
  "noseSneerLeft",
  "noseSneerRight",
  "tongueOut",
]);

const POSE_LANDMARK_COUNT = 33;
const HAND_LANDMARK_COUNT = 21;
const POSE_HOLD_MS = 250;
const HAND_HOLD_MS = 250;
const BODY_MIN_INTERVAL_MS = 33; // Cap Worker 2 to ~30 Hz so CPU stays cool alongside FFXIV.

const FALLBACK_WS_URL = "ws://127.0.0.1:39540/ws";
const MAX_BUFFERED_BYTES = 16384;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

const FACE_OVERLAY_LOOPS = [
  [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
  [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
  [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33],
  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362],
  [70, 63, 105, 66, 107],
  [300, 293, 334, 296, 336],
  [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
];

const POSE_OVERLAY_EDGES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];

const HAND_OVERLAY_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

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
  resolutionSelect: document.getElementById("resolutionSelect"),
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
    jawOpen: document.getElementById("bar-jawOpen"),
    pucker: document.getElementById("bar-pucker"),
    blinkL: document.getElementById("bar-blinkL"),
    blinkR: document.getElementById("bar-blinkR"),
    smile: document.getElementById("bar-smile"),
  },
  vals: {
    jawOpen: document.getElementById("val-jawOpen"),
    pucker: document.getElementById("val-pucker"),
    blinkL: document.getElementById("val-blinkL"),
    blinkR: document.getElementById("val-blinkR"),
    smile: document.getElementById("val-smile"),
  },
};

const overlayCtx = ui.overlayCanvas ? ui.overlayCanvas.getContext("2d") : null;

const state = {
  isTracking: false,
  activeRunToken: 0,
  pumpMode: "idle", // "worker-mstp" | "fallback" | "idle"
  mediaStream: null,
  rafId: null,
  vfcId: null,
  fallbackTicker: null,
  fallbackTickerUrl: null,
  lastVideoCurrentTime: -1,
  audioCtx: null,
  audioSource: null,

  faceModelBytes: null,
  poseModelBytes: { lite: null, full: null },
  handModelBytes: null,

  faceWorker: null,
  faceWorkerUrl: null,
  bodyWorker: null,
  bodyWorkerUrl: null,

  faceReady: false,
  bodyReady: false,
  faceDelegate: "none",
  poseDelegate: "none",
  handDelegate: "none",
  poseModelVariant: null,

  // Telemetry mirrors updated by Worker 1 at ~15 Hz (never on hot path).
  wsState: "idle",
  faceFps: 0,
  bodyFps: 0,
  faceInferMs: 0,
  bodyInferMs: 0,
  framesSent: 0,
  framesDropped: 0,
  lastPayloadBytes: 0,
  hasFace: false,
  hasPose: false,
  hasLeftHand: false,
  hasRightHand: false,
  lastImgW: 640,
  lastImgH: 480,
};

// ---------------------------------------------------------------------------
// Inline ES Module Worker Source
// Worker 1 ("face"): owns MediaStreamTrackProcessor.readable + FaceLandmarker (GPU)
//                    + WebSocket (XFC3) + direct MessagePort to Worker 2.
// Worker 2 ("body"): owns PoseLandmarker + HandLandmarker on CPU (XNNPACK) so it
//                    NEVER contends with FFXIV or Worker 1 on the GPU.
// ---------------------------------------------------------------------------
const WORKER_SOURCE = `
const MEDIAPIPE_ESM_URL = ${JSON.stringify(MEDIAPIPE_ESM_URL)};
const MEDIAPIPE_WASM_DIR = ${JSON.stringify(MEDIAPIPE_WASM_DIR)};
const CANONICAL_BLENDSHAPES = ${JSON.stringify(CANONICAL_BLENDSHAPES)};
const BS_INDEX = Object.fromEntries(CANONICAL_BLENDSHAPES.map((n, i) => [n, i]));
const POSE_COUNT = ${POSE_LANDMARK_COUNT};
const HAND_COUNT = ${HAND_LANDMARK_COUNT};
const POSE_HOLD_MS = ${POSE_HOLD_MS};
const HAND_HOLD_MS = ${HAND_HOLD_MS};
const BODY_MIN_INTERVAL_MS = ${BODY_MIN_INTERVAL_MS};
const MAX_BUFFERED_BYTES = ${MAX_BUFFERED_BYTES};
const RECONNECT_DELAYS_MS = ${JSON.stringify(RECONNECT_DELAYS_MS)};

const XFC3_HEADER_BYTES = 24;
const XFC3_FACE_BYTES = (CANONICAL_BLENDSHAPES.length + 4) * 4;
const XFC3_POSE_BYTES = POSE_COUNT * 4 * 4;
const XFC3_HAND_BYTES = HAND_COUNT * 3 * 4;
const XFC3_MAX_BYTES = XFC3_HEADER_BYTES + XFC3_FACE_BYTES + XFC3_POSE_BYTES + (XFC3_HAND_BYTES * 2);
const FLAG_HAS_FACE = 0x01;
const FLAG_HAS_POSE = 0x02;
const FLAG_HAS_LEFT_HAND = 0x04;
const FLAG_HAS_RIGHT_HAND = 0x08;

let role = "face";
let mp = null;
let vision = null;
let wasmFactory = null;

// Face worker state
let faceLandmarker = null;
let faceDelegate = "none";
let peerPort = null;
let streamReader = null;
let ws = null;
let wsUrl = "";
let wsReconnectAttempt = 0;
let wsReconnectTimer = null;
let stopped = false;

let wantBody = true;
let wantHands = true;
let bodyCadence = "interleaved";
let needOverlay = false;
let bodyBusy = false;
let lastBodyDispatchMs = 0;

let lastPoseWorld = null;
let lastPoseImage = null;
let lastPoseTimeMs = -Infinity;
let lastLeftHandWorld = null;
let lastLeftHandImage = null;
let lastRightHandWorld = null;
let lastRightHandImage = null;
let lastHandsTimeMs = -Infinity;

let faceFpsCount = 0;
let faceFpsWindowStart = 0;
let faceFps = 0;
let faceInferMs = 0;
let bodyFpsCount = 0;
let bodyFpsWindowStart = 0;
let bodyFps = 0;
let bodyInferMs = 0;
let framesSent = 0;
let framesDropped = 0;
let lastPayloadBytes = 0;
let lastUiPostMs = 0;
let lastTs = 0;

const xfc3Buf = new ArrayBuffer(XFC3_MAX_BYTES);
const xfc3View = new DataView(xfc3Buf);
const workWeights = new Float32Array(CANONICAL_BLENDSHAPES.length);
const workHeadQuat = new Float32Array(4);

// Body worker state
let poseLandmarker = null;
let handLandmarker = null;
let poseDelegate = "none";
let handDelegate = "none";
let bodyParity = 0;
let lastPoseImageForHands = null;

function nextTimestampMs(rawMs) {
  const rounded = Number.isFinite(rawMs) && rawMs > 0 ? Math.round(rawMs) : lastTs + 1;
  const ts = rounded > lastTs ? rounded : lastTs + 1;
  lastTs = ts;
  return ts;
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

function matrix4x4ColMajorToQuat(data, out) {
  out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 1;
  if (!data || data.length < 16) return;

  const m0 = data[0], m1 = data[1], m2 = data[2];
  const m4 = data[4], m5 = data[5], m6 = data[6];
  const m8 = data[8], m9 = data[9], m10 = data[10];
  if (
    !Number.isFinite(m0) || !Number.isFinite(m1) || !Number.isFinite(m2) ||
    !Number.isFinite(m4) || !Number.isFinite(m5) || !Number.isFinite(m6) ||
    !Number.isFinite(m8) || !Number.isFinite(m9) || !Number.isFinite(m10)
  ) return;

  const xLen = Math.hypot(m0, m1, m2);
  if (xLen < 1e-6) return;
  const ux0 = m0 / xLen, ux1 = m1 / xLen, ux2 = m2 / xLen;

  const dotXY = m4 * ux0 + m5 * ux1 + m6 * ux2;
  const oy0 = m4 - dotXY * ux0, oy1 = m5 - dotXY * ux1, oy2 = m6 - dotXY * ux2;
  const yLen = Math.hypot(oy0, oy1, oy2);
  if (yLen < 1e-6) return;
  const uy0 = oy0 / yLen, uy1 = oy1 / yLen, uy2 = oy2 / yLen;

  const zLen = Math.hypot(m8, m9, m10);
  if (zLen < 1e-6) return;
  const uz0 = ux1 * uy2 - ux2 * uy1;
  const uz1 = ux2 * uy0 - ux0 * uy2;
  const uz2 = ux0 * uy1 - ux1 * uy0;
  if (uz0 * m8 + uz1 * m9 + uz2 * m10 <= 1e-6 * zLen) return;

  const r00 = ux0, r10 = ux1, r20 = ux2;
  const r01 = uy0, r11 = uy1, r21 = uy2;
  const r02 = uz0, r12 = uz1, r22 = uz2;

  const trace = r00 + r11 + r22;
  let x, y, z, w;
  if (trace > 0) {
    const s = 2 * Math.sqrt(trace + 1);
    w = 0.25 * s;
    x = (r21 - r12) / s;
    y = (r02 - r20) / s;
    z = (r10 - r01) / s;
  } else if (r00 >= r11 && r00 >= r22) {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r00 - r11 - r22));
    if (s < 1e-8) return;
    w = (r21 - r12) / s;
    x = 0.25 * s;
    y = (r01 + r10) / s;
    z = (r02 + r20) / s;
  } else if (r11 >= r22) {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r11 - r00 - r22));
    if (s < 1e-8) return;
    w = (r02 - r20) / s;
    x = (r01 + r10) / s;
    y = 0.25 * s;
    z = (r12 + r21) / s;
  } else {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r22 - r00 - r11));
    if (s < 1e-8) return;
    w = (r10 - r01) / s;
    x = (r02 + r20) / s;
    y = (r12 + r21) / s;
    z = 0.25 * s;
  }

  const norm = Math.hypot(x, y, z, w);
  if (!Number.isFinite(norm) || norm < 1e-6) return;
  x /= norm; y /= norm; z /= norm; w /= norm;
  if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

async function ensureRuntime() {
  if (!mp) mp = await import(MEDIAPIPE_ESM_URL);
  if (!vision) vision = await mp.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR, true);
  if (!wasmFactory) {
    const mod = await import(vision.wasmLoaderPath);
    wasmFactory = mod.default;
  }
}

async function createTask(factory, bytes, extraOptions, preferredDelegate) {
  const tryDelegate = async (delegate) => {
    self.ModuleFactory = wasmFactory;
    return factory.createFromOptions(vision, {
      baseOptions: {
        modelAssetBuffer: new Uint8Array(bytes).slice(),
        delegate,
      },
      runningMode: "VIDEO",
      ...extraOptions,
    });
  };
  if (preferredDelegate === "CPU") {
    const instance = await tryDelegate("CPU");
    return { instance, delegate: "CPU" };
  }
  try {
    const instance = await tryDelegate("GPU");
    return { instance, delegate: "GPU" };
  } catch (gpuErr) {
    console.warn("MediaPipe GPU delegate unavailable; falling back to CPU:", gpuErr);
    const instance = await tryDelegate("CPU");
    return { instance, delegate: "CPU" };
  }
}

function packPoseWorld(world) {
  const arr = new Float32Array(POSE_COUNT * 4);
  for (let i = 0; i < POSE_COUNT; i++) {
    const p = world[i];
    const o = i * 4;
    arr[o] = p && Number.isFinite(p.x) ? p.x : 0;
    arr[o + 1] = p && Number.isFinite(p.y) ? p.y : 0;
    arr[o + 2] = p && Number.isFinite(p.z) ? p.z : 0;
    arr[o + 3] = clamp01(p && Number.isFinite(p.visibility) ? p.visibility : 1);
  }
  return arr;
}

function packHandWorld(world) {
  const arr = new Float32Array(HAND_COUNT * 3);
  for (let i = 0; i < HAND_COUNT; i++) {
    const p = world[i];
    const o = i * 3;
    arr[o] = p && Number.isFinite(p.x) ? p.x : 0;
    arr[o + 1] = p && Number.isFinite(p.y) ? p.y : 0;
    arr[o + 2] = p && Number.isFinite(p.z) ? p.z : 0;
  }
  return arr;
}

function packImage2D(list, count) {
  const arr = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    const p = list[i];
    arr[i * 2] = p ? p.x : 0;
    arr[i * 2 + 1] = p ? p.y : 0;
  }
  return arr;
}

function extractHandsBySide(handResult, poseImg) {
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
    if (!Array.isArray(world) || world.length < HAND_COUNT) continue;
    const image = Array.isArray(imageList) ? imageList[i] || null : null;
    const cls = Array.isArray(handednessList?.[i]) ? handednessList[i][0] : null;
    const label = (cls?.categoryName || cls?.displayName || "").toLowerCase();
    const score = Number.isFinite(cls?.score) ? cls.score : 0;
    candidates.push({ world, image, label, score });
  }
  candidates.sort((a, b) => b.score - a.score);

  for (const c of candidates) {
    if (c.label === "left" && !left) {
      left = c;
    } else if (c.label === "right" && !right) {
      right = c;
    } else if (poseImg && poseImg.length > 16 && c.image && c.image.length > 0) {
      const w = c.image[0];
      const dL = Math.hypot(w.x - poseImg[15].x, w.y - poseImg[15].y);
      const dR = Math.hypot(w.x - poseImg[16].x, w.y - poseImg[16].y);
      if (dL <= dR && !left) left = c;
      else if (!right) right = c;
      else if (!left) left = c;
    }
  }

  return {
    leftWorld: left ? packHandWorld(left.world) : null,
    leftImage: left?.image ? packImage2D(left.image, HAND_COUNT) : null,
    rightWorld: right ? packHandWorld(right.world) : null,
    rightImage: right?.image ? packImage2D(right.image, HAND_COUNT) : null,
  };
}

function getFrameSize(frame) {
  return [
    frame.displayWidth || frame.codedWidth || frame.width || 640,
    frame.displayHeight || frame.codedHeight || frame.height || 480,
  ];
}

// --- Worker 1 WebSocket & XFC3 Packet Sending (100% off main thread!) ---
function closeWs() {
  if (wsReconnectTimer !== null) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  if (ws) {
    const old = ws;
    ws = null;
    old.onopen = null;
    old.onerror = null;
    old.onclose = null;
    try {
      if (old.readyState === WebSocket.OPEN || old.readyState === WebSocket.CONNECTING) {
        old.close(1000, "Stopped");
      }
    } catch { /* ignore */ }
  }
}

function connectWs() {
  closeWs();
  if (stopped || !wsUrl) return;
  self.postMessage({ type: "wsState", state: "connecting", label: "Connecting…" });
  let sock;
  try {
    sock = new WebSocket(wsUrl);
  } catch (err) {
    self.postMessage({ type: "wsState", state: "error", label: "Error", message: err?.message || String(err) });
    scheduleWsReconnect();
    return;
  }
  sock.binaryType = "arraybuffer";
  ws = sock;
  sock.onopen = () => {
    wsReconnectAttempt = 0;
    self.postMessage({ type: "wsState", state: "ok", label: "Connected" });
  };
  sock.onerror = () => {
    self.postMessage({ type: "wsState", state: "error", label: "Error" });
  };
  sock.onclose = () => {
    if (ws === sock) ws = null;
    if (!stopped) {
      scheduleWsReconnect();
    } else {
      self.postMessage({ type: "wsState", state: "idle", label: "Disconnected" });
    }
  };
}

function scheduleWsReconnect() {
  if (stopped) return;
  if (wsReconnectTimer !== null) clearTimeout(wsReconnectTimer);
  const delay = RECONNECT_DELAYS_MS[Math.min(wsReconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
  wsReconnectAttempt += 1;
  self.postMessage({ type: "wsState", state: "warn", label: "Retrying (" + (delay / 1000).toFixed(1) + "s)" });
  wsReconnectTimer = setTimeout(() => {
    wsReconnectTimer = null;
    connectWs();
  }, delay);
}

function writeF32(offset, arr) {
  for (let i = 0; i < arr.length; i++) {
    xfc3View.setFloat32(offset + (i * 4), arr[i], true);
  }
  return offset + (arr.length * 4);
}

function sendXfc3(hasFace, poseWorld, leftHandWorld, rightHandWorld, imgW, imgH, nowEpochMs) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (ws.bufferedAmount > MAX_BUFFERED_BYTES) {
    framesDropped += 1;
    return;
  }
  let flags = 0;
  if (hasFace) flags |= FLAG_HAS_FACE;
  if (poseWorld) flags |= FLAG_HAS_POSE;
  if (leftHandWorld) flags |= FLAG_HAS_LEFT_HAND;
  if (rightHandWorld) flags |= FLAG_HAS_RIGHT_HAND;
  if (flags === 0) return;

  xfc3View.setUint8(0, 0x58);
  xfc3View.setUint8(1, 0x46);
  xfc3View.setUint8(2, 0x43);
  xfc3View.setUint8(3, 0x33);
  xfc3View.setUint16(4, 3, true);
  xfc3View.setUint16(6, flags, true);
  xfc3View.setBigInt64(8, BigInt(Math.round(nowEpochMs)), true);
  xfc3View.setFloat32(16, imgW, true);
  xfc3View.setFloat32(20, imgH, true);

  let offset = XFC3_HEADER_BYTES;
  if ((flags & FLAG_HAS_FACE) !== 0) {
    offset = writeF32(offset, workWeights);
    offset = writeF32(offset, workHeadQuat);
  }
  if ((flags & FLAG_HAS_POSE) !== 0) offset = writeF32(offset, poseWorld);
  if ((flags & FLAG_HAS_LEFT_HAND) !== 0) offset = writeF32(offset, leftHandWorld);
  if ((flags & FLAG_HAS_RIGHT_HAND) !== 0) offset = writeF32(offset, rightHandWorld);

  try {
    ws.send(new Uint8Array(xfc3Buf, 0, offset));
    framesSent += 1;
    lastPayloadBytes = offset;
  } catch {
    framesDropped += 1;
  }
}

function processFaceFrame(frame) {
  const [imgW, imgH] = getFrameSize(frame);
  const rawTs = typeof frame.timestamp === "number" ? frame.timestamp / 1000 : performance.now();
  const nowPerf = performance.now();

  // Clone to Worker 2 (CPU) over direct MessagePort when idle & rate limit satisfied (never blocks Face GPU).
  if (peerPort && !bodyBusy && (wantBody || wantHands) && (nowPerf - lastBodyDispatchMs >= BODY_MIN_INTERVAL_MS)) {
    if (typeof frame.clone === "function") {
      try {
        const cloned = frame.clone();
        bodyBusy = true;
        lastBodyDispatchMs = nowPerf;
        peerPort.postMessage(
          { type: "bodyFrame", frame: cloned, wantBody, wantHands, cadence: bodyCadence, needOverlay, rawTs },
          [cloned]
        );
      } catch {
        bodyBusy = false;
      }
    }
  }

  const t0 = performance.now();
  let hasFace = false;
  let faceImage = null;
  try {
    if (faceLandmarker) {
      const ts = nextTimestampMs(rawTs);
      const res = faceLandmarker.detectForVideo(frame, ts);
      const cats = res?.faceBlendshapes?.[0]?.categories;
      const mat = res?.facialTransformationMatrixes?.[0]?.data;
      const lm = res?.faceLandmarks?.[0];
      if (cats && cats.length > 0) {
        hasFace = true;
        workWeights.fill(0);
        for (let i = 0; i < cats.length; i++) {
          const c = cats[i];
          const idx = BS_INDEX[c.categoryName];
          if (idx !== undefined) workWeights[idx] = clamp01(c.score);
        }
        matrix4x4ColMajorToQuat(mat, workHeadQuat);
        if (needOverlay && Array.isArray(lm) && lm.length >= 468) {
          faceImage = packImage2D(lm, lm.length);
        }
      }
    }
  } finally {
    if (frame && typeof frame.close === "function") frame.close();
  }

  const dtMs = performance.now() - t0;
  faceInferMs = faceInferMs <= 0 ? dtMs : (faceInferMs * 0.85) + (dtMs * 0.15);

  const afterPerf = performance.now();
  if (faceFpsWindowStart <= 0) {
    faceFpsWindowStart = afterPerf;
    faceFpsCount = 1;
  } else {
    faceFpsCount += 1;
    const elapsed = afterPerf - faceFpsWindowStart;
    if (elapsed >= 500) {
      faceFps = (faceFpsCount * 1000) / elapsed;
      faceFpsWindowStart = afterPerf;
      faceFpsCount = 0;
    }
  }

  const poseFresh = wantBody && lastPoseWorld && (afterPerf - lastPoseTimeMs <= POSE_HOLD_MS);
  const handsFresh = wantHands && (afterPerf - lastHandsTimeMs <= HAND_HOLD_MS);
  const poseW = poseFresh ? lastPoseWorld : null;
  const leftW = handsFresh ? lastLeftHandWorld : null;
  const rightW = handsFresh ? lastRightHandWorld : null;

  sendXfc3(hasFace, poseW, leftW, rightW, imgW, imgH, Date.now());

  // Throttled UI telemetry (~15 Hz when hidden/no overlay, ~30 Hz when overlay active).
  const uiInterval = needOverlay ? 33 : 66;
  if (afterPerf - lastUiPostMs >= uiInterval) {
    lastUiPostMs = afterPerf;
    const transfers = [];
    let poseImgOut = null;
    let leftImgOut = null;
    let rightImgOut = null;
    if (faceImage) transfers.push(faceImage.buffer);
    if (needOverlay) {
      if (poseFresh && lastPoseImage) { poseImgOut = lastPoseImage.slice(); transfers.push(poseImgOut.buffer); }
      if (handsFresh && lastLeftHandImage) { leftImgOut = lastLeftHandImage.slice(); transfers.push(leftImgOut.buffer); }
      if (handsFresh && lastRightHandImage) { rightImgOut = lastRightHandImage.slice(); transfers.push(rightImgOut.buffer); }
    }
    self.postMessage(
      {
        type: "telemetry",
        hasFace,
        hasPose: Boolean(poseW),
        hasLeftHand: Boolean(leftW),
        hasRightHand: Boolean(rightW),
        jawOpen: hasFace ? workWeights[BS_INDEX.jawOpen] : 0,
        pucker: hasFace ? workWeights[BS_INDEX.mouthPucker] : 0,
        blinkL: hasFace ? workWeights[BS_INDEX.eyeBlinkLeft] : 0,
        blinkR: hasFace ? workWeights[BS_INDEX.eyeBlinkRight] : 0,
        smile: hasFace ? 0.5 * (workWeights[BS_INDEX.mouthSmileLeft] + workWeights[BS_INDEX.mouthSmileRight]) : 0,
        headQuat: hasFace ? [workHeadQuat[0], workHeadQuat[1], workHeadQuat[2], workHeadQuat[3]] : [0, 0, 0, 1],
        faceFps,
        bodyFps,
        faceInferMs,
        bodyInferMs,
        framesSent,
        framesDropped,
        lastPayloadBytes,
        imgW,
        imgH,
        faceImage,
        poseImage: poseImgOut,
        leftHandImage: leftImgOut,
        rightHandImage: rightImgOut,
      },
      transfers
    );
  }
}

async function pumpReadable(readable) {
  if (streamReader) {
    try { await streamReader.cancel(); } catch { /* ignore */ }
    streamReader = null;
  }
  const reader = readable.getReader();
  streamReader = reader;
  try {
    while (!stopped && streamReader === reader) {
      const { value: frame, done } = await reader.read();
      if (done || !frame) break;
      if (stopped || streamReader !== reader) {
        frame.close();
        break;
      }
      processFaceFrame(frame);
    }
  } catch (err) {
    if (!stopped) console.warn("Worker stream pump ended:", err);
  } finally {
    try { reader.releaseLock(); } catch { /* ignore */ }
    if (streamReader === reader) streamReader = null;
  }
}

function attachPeerPort(port) {
  peerPort = port;
  if (role === "face") {
    peerPort.onmessage = (e) => {
      const m = e.data;
      if (m.type !== "bodyResult") return;
      bodyBusy = false;
      const now = performance.now();
      bodyInferMs = bodyInferMs <= 0 ? m.inferMs : (bodyInferMs * 0.85) + (m.inferMs * 0.15);
      if (bodyFpsWindowStart <= 0) {
        bodyFpsWindowStart = now;
        bodyFpsCount = 1;
      } else {
        bodyFpsCount += 1;
        const elapsed = now - bodyFpsWindowStart;
        if (elapsed >= 500) {
          bodyFps = (bodyFpsCount * 1000) / elapsed;
          bodyFpsWindowStart = now;
          bodyFpsCount = 0;
        }
      }
      if (m.poseUpdated && m.poseWorld) {
        lastPoseWorld = m.poseWorld;
        lastPoseImage = m.poseImage || null;
        lastPoseTimeMs = now;
      }
      if (m.handsUpdated && (m.leftHandWorld || m.rightHandWorld)) {
        lastLeftHandWorld = m.leftHandWorld || null;
        lastLeftHandImage = m.leftHandImage || null;
        lastRightHandWorld = m.rightHandWorld || null;
        lastRightHandImage = m.rightHandImage || null;
        lastHandsTimeMs = now;
      }
    };
  } else {
    peerPort.onmessage = (e) => {
      const m = e.data;
      if (m.type === "bodyFrame") {
        handleBodyFrame(m);
      }
    };
  }
}

function handleBodyFrame(msg) {
  const frame = msg.frame;
  const t0 = performance.now();
  let poseUpdated = false;
  let poseWorld = null;
  let poseImage = null;
  let handsUpdated = false;
  let leftHandWorld = null;
  let leftHandImage = null;
  let rightHandWorld = null;
  let rightHandImage = null;
  const transfers = [];
  try {
    const doBody = Boolean(msg.wantBody) && Boolean(poseLandmarker);
    const doHands = Boolean(msg.wantHands) && Boolean(handLandmarker);
    const runPose = doBody && (msg.cadence === "every" || !doHands || (bodyParity & 1) === 0);
    const runHands = doHands && (msg.cadence === "every" || !doBody || (bodyParity & 1) === 1);
    bodyParity += 1;

    if (runPose) {
      poseUpdated = true;
      const ts = nextTimestampMs(msg.rawTs);
      const pRes = poseLandmarker.detectForVideo(frame, ts);
      const w = pRes?.worldLandmarks?.[0];
      const img = pRes?.landmarks?.[0];
      if (Array.isArray(w) && w.length >= POSE_COUNT) {
        poseWorld = packPoseWorld(w);
        transfers.push(poseWorld.buffer);
        lastPoseImageForHands = Array.isArray(img) && img.length >= POSE_COUNT ? img : null;
        if (msg.needOverlay && lastPoseImageForHands) {
          poseImage = packImage2D(lastPoseImageForHands, POSE_COUNT);
          transfers.push(poseImage.buffer);
        }
      }
    }

    if (runHands) {
      handsUpdated = true;
      const ts = nextTimestampMs(msg.rawTs);
      const hRes = handLandmarker.detectForVideo(frame, ts);
      const hands = extractHandsBySide(hRes, lastPoseImageForHands);
      if (hands.leftWorld) {
        leftHandWorld = hands.leftWorld;
        transfers.push(leftHandWorld.buffer);
        if (msg.needOverlay && hands.leftImage) {
          leftHandImage = hands.leftImage;
          transfers.push(leftHandImage.buffer);
        }
      }
      if (hands.rightWorld) {
        rightHandWorld = hands.rightWorld;
        transfers.push(rightHandWorld.buffer);
        if (msg.needOverlay && hands.rightImage) {
          rightHandImage = hands.rightImage;
          transfers.push(rightHandImage.buffer);
        }
      }
    }
  } finally {
    if (frame && typeof frame.close === "function") frame.close();
  }

  const inferMs = performance.now() - t0;
  if (peerPort) {
    peerPort.postMessage(
      {
        type: "bodyResult",
        poseUpdated,
        poseWorld,
        poseImage,
        handsUpdated,
        leftHandWorld,
        leftHandImage,
        rightHandWorld,
        rightHandImage,
        inferMs,
      },
      transfers
    );
  }
}

async function configureBodyTasks(msg) {
  if (!msg.wantBody && poseLandmarker) {
    try { poseLandmarker.close(); } catch { /* ignore */ }
    poseLandmarker = null;
    poseDelegate = "none";
    lastPoseImageForHands = null;
  }
  if (!msg.wantHands && handLandmarker) {
    try { handLandmarker.close(); } catch { /* ignore */ }
    handLandmarker = null;
    handDelegate = "none";
  }

  // Always run Body & Hands on CPU (XNNPACK) so Worker 2 NEVER contends on the GPU with FFXIV or FaceLandmarker.
  if (msg.wantBody && msg.poseBytes && (!poseLandmarker || msg.reloadPose)) {
    if (poseLandmarker) {
      try { poseLandmarker.close(); } catch { /* ignore */ }
      poseLandmarker = null;
    }
    const created = await createTask(mp.PoseLandmarker, msg.poseBytes, {
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    }, "CPU");
    poseLandmarker = created.instance;
    poseDelegate = created.delegate;
  }

  if (msg.wantHands && msg.handBytes && !handLandmarker) {
    const created = await createTask(mp.HandLandmarker, msg.handBytes, {
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    }, "CPU");
    handLandmarker = created.instance;
    handDelegate = created.delegate;
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") {
      role = msg.role;
      stopped = false;
      if (msg.port) attachPeerPort(msg.port);
      await ensureRuntime();
      if (role === "face") {
        wantBody = Boolean(msg.wantBody);
        wantHands = Boolean(msg.wantHands);
        bodyCadence = msg.cadence === "every" ? "every" : "interleaved";
        needOverlay = Boolean(msg.needOverlay);
        wsUrl = msg.wsUrl || "";
        const created = await createTask(mp.FaceLandmarker, msg.faceBytes, {
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }, "GPU");
        faceLandmarker = created.instance;
        faceDelegate = created.delegate;
        connectWs();
        self.postMessage({ type: "ready", role: "face", faceDelegate });
      } else {
        await configureBodyTasks(msg);
        self.postMessage({ type: "ready", role: "body", poseDelegate, handDelegate });
      }
      return;
    }

    if (msg.type === "startStream" && role === "face") {
      pumpReadable(msg.readable);
      return;
    }

    if (msg.type === "fallbackFrame" && role === "face") {
      processFaceFrame(msg.frame);
      return;
    }

    if (msg.type === "options" && role === "face") {
      if (msg.wantBody !== undefined) {
        wantBody = Boolean(msg.wantBody);
        if (!wantBody) { lastPoseWorld = null; lastPoseImage = null; lastPoseTimeMs = -Infinity; }
      }
      if (msg.wantHands !== undefined) {
        wantHands = Boolean(msg.wantHands);
        if (!wantHands) {
          lastLeftHandWorld = null; lastLeftHandImage = null;
          lastRightHandWorld = null; lastRightHandImage = null;
          lastHandsTimeMs = -Infinity;
        }
      }
      if (msg.cadence !== undefined) bodyCadence = msg.cadence === "every" ? "every" : "interleaved";
      if (msg.needOverlay !== undefined) needOverlay = Boolean(msg.needOverlay);
      return;
    }

    if (msg.type === "configure" && role === "body") {
      await ensureRuntime();
      await configureBodyTasks(msg);
      self.postMessage({ type: "configured", poseDelegate, handDelegate });
      return;
    }

    if (msg.type === "close") {
      stopped = true;
      closeWs();
      if (streamReader) { try { streamReader.cancel(); } catch { /* ignore */ } streamReader = null; }
      if (faceLandmarker) { try { faceLandmarker.close(); } catch { /* ignore */ } faceLandmarker = null; }
      if (poseLandmarker) { try { poseLandmarker.close(); } catch { /* ignore */ } poseLandmarker = null; }
      if (handLandmarker) { try { handLandmarker.close(); } catch { /* ignore */ } handLandmarker = null; }
      self.close();
    }
  } catch (err) {
    self.postMessage({ type: "error", role, message: err?.message || String(err) });
  }
};
`;

// ---------------------------------------------------------------------------
// UI Helpers & Loopback Validation
// ---------------------------------------------------------------------------
function setPill(pillEl, textEl, label, level = "idle") {
  if (!pillEl || !textEl) return;
  pillEl.dataset.state = level;
  textEl.textContent = label;
}

function showBanner(message, level = "info") {
  if (!ui.banner || !ui.bannerText) return;
  ui.banner.dataset.level = level;
  ui.bannerText.textContent = message;
  ui.banner.hidden = false;
}

function clearBanner() {
  if (!ui.banner) return;
  ui.banner.hidden = true;
}

function setProgress(visible, label, loadedBytes, totalBytes) {
  if (!ui.progressCard) return;
  ui.progressCard.hidden = !visible;
  if (!visible) return;
  ui.progressLabel.textContent = label;
  const loadedMb = (loadedBytes / (1024 * 1024)).toFixed(1);
  const totalMb = totalBytes > 0 ? (totalBytes / (1024 * 1024)).toFixed(1) : "?";
  ui.progressBytes.textContent = `${loadedMb} / ${totalMb} MB`;
  const pct = totalBytes > 0 ? Math.min(100, (loadedBytes / totalBytes) * 100) : 0;
  ui.progressFill.style.width = `${pct.toFixed(1)}%`;
}

function deriveDefaultWsUrl() {
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws`;
  }
  return FALLBACK_WS_URL;
}

function validateWsUrl(rawUrl) {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) return { ok: false, error: "WebSocket URL cannot be empty." };
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, error: "Invalid WebSocket URL." };
  }
  if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
    return { ok: false, error: "URL must use ws:// or wss://." };
  }
  if (!LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())) {
    return { ok: false, error: "Only loopback hosts (127.0.0.1, localhost, ::1) are permitted." };
  }
  return { ok: true, url: parsed.toString() };
}

function applyPreviewVisibility(showPreview) {
  const enabled = Boolean(showPreview);
  if (ui.previewBox) ui.previewBox.dataset.preview = enabled ? "on" : "off";
  if (ui.overlayToggleRow) ui.overlayToggleRow.hidden = !enabled;
  if (ui.video) {
    if (enabled) {
      ui.video.classList.remove("video-hidden");
      ui.video.classList.add("video-preview");
      if (ui.previewBox && ui.video.parentElement !== ui.previewBox) {
        ui.previewBox.insertBefore(ui.video, ui.overlayCanvas || null);
      }
      if (state.mediaStream && ui.video.srcObject !== state.mediaStream) {
        ui.video.srcObject = state.mediaStream;
        ui.video.play().catch(() => { /* ignore */ });
      }
    } else {
      ui.video.classList.remove("video-preview");
      ui.video.classList.add("video-hidden");
      if (ui.video.parentElement !== document.body) {
        document.body.appendChild(ui.video);
      }
      if (state.pumpMode === "worker-mstp" && ui.video.srcObject) {
        ui.video.srcObject = null;
      }
      if (overlayCtx && ui.overlayCanvas) {
        overlayCtx.clearRect(0, 0, ui.overlayCanvas.width, ui.overlayCanvas.height);
      }
    }
  }
  syncFaceWorkerOptions();
}

function syncFaceWorkerOptions() {
  if (!state.faceWorker || !state.faceReady) return;
  state.faceWorker.postMessage({
    type: "options",
    wantBody: Boolean(ui.bodyToggle?.checked),
    wantHands: Boolean(ui.handsToggle?.checked),
    cadence: ui.mpCadenceSelect?.value === "every" ? "every" : "interleaved",
    needOverlay: Boolean(ui.previewToggle?.checked && ui.overlayToggle?.checked),
  });
}

async function enumerateCameras(preferredDeviceId) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const current = preferredDeviceId || ui.cameraSelect.value;
    ui.cameraSelect.innerHTML = "";

    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = cams.length > 0 ? "Default camera" : "No cameras detected";
    ui.cameraSelect.appendChild(defaultOpt);

    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      ui.cameraSelect.appendChild(opt);
    });

    if (current && cams.some((c) => c.deviceId === current)) {
      ui.cameraSelect.value = current;
    }
  } catch {
    // Ignore permission errors before first getUserMedia.
  }
}

// ---------------------------------------------------------------------------
// Cached Model Loading
// ---------------------------------------------------------------------------
async function loadCachedBytes(cacheName, url, downloadLabel, cachedLabel, expectedBytes) {
  let cache = null;
  if ("caches" in window) {
    try {
      cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 100_000) {
          setProgress(true, cachedLabel, buf.byteLength, buf.byteLength);
          return new Uint8Array(buf);
        }
      }
    } catch {
      cache = null;
    }
  }

  setProgress(true, downloadLabel, 0, expectedBytes);
  const resp = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!resp.ok) throw new Error(`Model download failed (HTTP ${resp.status}) from ${url}`);

  const contentLength = Number(resp.headers.get("content-length")) || expectedBytes;
  let bytes;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      setProgress(true, downloadLabel, loaded, contentLength);
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    setProgress(true, downloadLabel, bytes.byteLength, bytes.byteLength);
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(bytes.byteLength),
          },
        })
      );
    } catch { /* non-fatal */ }
  }
  return bytes;
}

async function ensureModelBytes({ wantBody, wantHands, poseVariant }) {
  try {
    if (!state.faceModelBytes) {
      state.faceModelBytes = await loadCachedBytes(
        MEDIAPIPE_CACHE_NAME,
        FACE_MODEL_URL,
        "Downloading MediaPipe Face model…",
        "Loading cached MediaPipe Face…",
        FACE_MODEL_BYTES
      );
    }
    if (wantBody && !state.poseModelBytes[poseVariant]) {
      state.poseModelBytes[poseVariant] = await loadCachedBytes(
        MEDIAPIPE_CACHE_NAME,
        POSE_MODEL_URLS[poseVariant],
        `Downloading MediaPipe Pose (${poseVariant})…`,
        `Loading cached MediaPipe Pose (${poseVariant})…`,
        POSE_MODEL_BYTES[poseVariant]
      );
    }
    if (wantHands && !state.handModelBytes) {
      state.handModelBytes = await loadCachedBytes(
        MEDIAPIPE_CACHE_NAME,
        HAND_MODEL_URL,
        "Downloading MediaPipe Hands model…",
        "Loading cached MediaPipe Hands…",
        HAND_MODEL_BYTES
      );
    }
  } finally {
    setProgress(false, "", 0, 0);
  }
}

// ---------------------------------------------------------------------------
// Silent Audio Keepalive
// ---------------------------------------------------------------------------
function startSilentKeepalive() {
  stopSilentKeepalive();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  try {
    const ctx = new AudioCtx();
    const gain = ctx.createGain();
    gain.gain.value = 0.00001;
    gain.connect(ctx.destination);
    let source;
    if (typeof ctx.createConstantSource === "function") {
      source = ctx.createConstantSource();
      source.offset.value = 0.00001;
    } else {
      source = ctx.createOscillator();
      source.frequency.value = 20;
    }
    source.connect(gain);
    source.start();
    if (ctx.state === "suspended") ctx.resume().catch(() => { /* ignore */ });
    state.audioCtx = ctx;
    state.audioSource = source;
  } catch (err) {
    console.warn("Silent keepalive audio unavailable:", err);
  }
}

function stopSilentKeepalive() {
  if (state.audioSource) {
    try { state.audioSource.stop(); } catch { /* ignore */ }
    try { state.audioSource.disconnect(); } catch { /* ignore */ }
    state.audioSource = null;
  }
  if (state.audioCtx) {
    try { state.audioCtx.close(); } catch { /* ignore */ }
    state.audioCtx = null;
  }
}

// ---------------------------------------------------------------------------
// Worker Lifecycle (Worker 1: Face+Stream+WS, Worker 2: Body+Hands CPU)
// ---------------------------------------------------------------------------
function spawnModuleWorker() {
  const blob = new Blob([WORKER_SOURCE], { type: "text/javascript" });
  const url = URL.createObjectURL(blob);
  return { worker: new Worker(url, { type: "module" }), url };
}

function terminateWorkers() {
  if (state.faceWorker) {
    try { state.faceWorker.postMessage({ type: "close" }); } catch { /* ignore */ }
    try { state.faceWorker.terminate(); } catch { /* ignore */ }
    state.faceWorker = null;
  }
  if (state.faceWorkerUrl) {
    URL.revokeObjectURL(state.faceWorkerUrl);
    state.faceWorkerUrl = null;
  }
  if (state.bodyWorker) {
    try { state.bodyWorker.postMessage({ type: "close" }); } catch { /* ignore */ }
    try { state.bodyWorker.terminate(); } catch { /* ignore */ }
    state.bodyWorker = null;
  }
  if (state.bodyWorkerUrl) {
    URL.revokeObjectURL(state.bodyWorkerUrl);
    state.bodyWorkerUrl = null;
  }
  state.faceReady = false;
  state.bodyReady = false;
  state.faceDelegate = "none";
  state.poseDelegate = "none";
  state.handDelegate = "none";
  state.poseModelVariant = null;
}

async function initWorkers(runToken, wsUrl) {
  const wantBody = Boolean(ui.bodyToggle?.checked);
  const wantHands = Boolean(ui.handsToggle?.checked);
  const poseVariant = ui.poseModelSelect?.value === "full" ? "full" : "lite";

  setPill(ui.enginePill, ui.engineStatus, "Loading MediaPipe…", "info");
  await ensureModelBytes({ wantBody, wantHands, poseVariant });
  if (runToken !== state.activeRunToken) return false;

  const channel = new MessageChannel();

  const fSpawn = spawnModuleWorker();
  state.faceWorker = fSpawn.worker;
  state.faceWorkerUrl = fSpawn.url;

  const bSpawn = spawnModuleWorker();
  state.bodyWorker = bSpawn.worker;
  state.bodyWorkerUrl = bSpawn.url;

  const faceReadyPromise = new Promise((resolve, reject) => {
    const w = state.faceWorker;
    const onMsg = (e) => {
      const m = e.data;
      if (m.type === "ready" && m.role === "face") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        state.faceReady = true;
        state.faceDelegate = m.faceDelegate || "GPU";
        resolve();
      } else if (m.type === "error") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        reject(new Error(m.message || "Face worker init failed"));
      }
    };
    const onErr = (err) => {
      w.removeEventListener("message", onMsg);
      w.removeEventListener("error", onErr);
      reject(new Error(err?.message || "Face worker crashed"));
    };
    w.addEventListener("message", onMsg);
    w.addEventListener("error", onErr);
    w.postMessage(
      {
        type: "init",
        role: "face",
        port: channel.port1,
        faceBytes: state.faceModelBytes.buffer.slice(0),
        wsUrl,
        wantBody,
        wantHands,
        cadence: ui.mpCadenceSelect?.value === "every" ? "every" : "interleaved",
        needOverlay: Boolean(ui.previewToggle?.checked && ui.overlayToggle?.checked),
      },
      [channel.port1]
    );
  });

  const bodyReadyPromise = new Promise((resolve, reject) => {
    const w = state.bodyWorker;
    const onMsg = (e) => {
      const m = e.data;
      if (m.type === "ready" && m.role === "body") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        state.bodyReady = true;
        state.poseDelegate = m.poseDelegate || "none";
        state.handDelegate = m.handDelegate || "none";
        state.poseModelVariant = wantBody ? poseVariant : null;
        resolve();
      } else if (m.type === "error") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        reject(new Error(m.message || "Body/Hands worker init failed"));
      }
    };
    const onErr = (err) => {
      w.removeEventListener("message", onMsg);
      w.removeEventListener("error", onErr);
      reject(new Error(err?.message || "Body/Hands worker crashed"));
    };
    w.addEventListener("message", onMsg);
    w.addEventListener("error", onErr);
    w.postMessage(
      {
        type: "init",
        role: "body",
        port: channel.port2,
        wantBody,
        wantHands,
        poseBytes: wantBody && state.poseModelBytes[poseVariant] ? state.poseModelBytes[poseVariant].buffer.slice(0) : null,
        handBytes: wantHands && state.handModelBytes ? state.handModelBytes.buffer.slice(0) : null,
        reloadPose: true,
      },
      [channel.port2]
    );
  });

  await Promise.all([faceReadyPromise, bodyReadyPromise]);
  if (runToken !== state.activeRunToken) return false;

  state.faceWorker.onmessage = (e) => handleFaceUiMessage(e.data, runToken);
  state.bodyWorker.onmessage = (e) => {
    if (runToken !== state.activeRunToken) return;
    if (e.data.type === "configured") {
      state.poseDelegate = e.data.poseDelegate || "none";
      state.handDelegate = e.data.handDelegate || "none";
      updateBodyHandPills();
    }
  };

  setPill(ui.enginePill, ui.engineStatus, `Face ${state.faceDelegate} · Body CPU`, "ok");
  updateBodyHandPills();
  return true;
}

async function reconfigureBodyWorker() {
  syncFaceWorkerOptions();
  if (!state.isTracking || !state.bodyWorker || !state.bodyReady) {
    updateBodyHandPills();
    return;
  }
  const wantBody = Boolean(ui.bodyToggle?.checked);
  const wantHands = Boolean(ui.handsToggle?.checked);
  const poseVariant = ui.poseModelSelect?.value === "full" ? "full" : "lite";
  const reloadPose = wantBody && state.poseModelVariant !== poseVariant;
  try {
    await ensureModelBytes({ wantBody, wantHands, poseVariant });
    if (!state.isTracking || !state.bodyWorker) return;
    state.bodyWorker.postMessage({
      type: "configure",
      wantBody,
      wantHands,
      reloadPose,
      poseBytes: wantBody && state.poseModelBytes[poseVariant] ? state.poseModelBytes[poseVariant].buffer.slice(0) : null,
      handBytes: wantHands && state.handModelBytes ? state.handModelBytes.buffer.slice(0) : null,
    });
    state.poseModelVariant = wantBody ? poseVariant : null;
  } catch (err) {
    showBanner(`Failed to load Body/Hands model: ${err?.message || err}`, "warn");
  }
  updateBodyHandPills();
}

// ---------------------------------------------------------------------------
// UI Telemetry & Overlay Rendering (throttled, never blocks Worker 1)
// ---------------------------------------------------------------------------
function setMeter(key, value) {
  const clamped = Math.max(0, Math.min(1, value || 0));
  if (ui.bars[key]) ui.bars[key].style.width = `${(clamped * 100).toFixed(1)}%`;
  if (ui.vals[key]) ui.vals[key].textContent = clamped.toFixed(2);
}

function updateBodyHandPills() {
  const wantBody = Boolean(ui.bodyToggle?.checked);
  const wantHands = Boolean(ui.handsToggle?.checked);

  if (!wantBody) {
    setPill(ui.bodyPill, ui.bodyStatus, "Off", "idle");
  } else if (!state.bodyReady) {
    setPill(ui.bodyPill, ui.bodyStatus, "Idle", "idle");
  } else if (state.hasPose) {
    setPill(ui.bodyPill, ui.bodyStatus, `Tracked (${state.poseDelegate})`, "ok");
  } else {
    setPill(ui.bodyPill, ui.bodyStatus, `Searching (${state.poseDelegate})`, "warn");
  }

  if (!wantHands) {
    setPill(ui.handsPill, ui.handsStatus, "Off", "idle");
  } else if (!state.bodyReady) {
    setPill(ui.handsPill, ui.handsStatus, "Idle", "idle");
  } else {
    const count = (state.hasLeftHand ? 1 : 0) + (state.hasRightHand ? 1 : 0);
    if (count > 0) {
      setPill(ui.handsPill, ui.handsStatus, `${count} hand${count === 1 ? "" : "s"} (${state.handDelegate})`, "ok");
    } else {
      setPill(ui.handsPill, ui.handsStatus, `Searching (${state.handDelegate})`, "warn");
    }
  }
}

function drawFlatEdges(ctx, flatCoords, edges, imgW, imgH, strokeStyle, lineWidth) {
  if (!flatCoords || flatCoords.length < 4) return;
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (let i = 0; i < edges.length; i++) {
    const a = edges[i][0] * 2;
    const b = edges[i][1] * 2;
    if (a + 1 >= flatCoords.length || b + 1 >= flatCoords.length) continue;
    ctx.moveTo(flatCoords[a] * imgW, flatCoords[a + 1] * imgH);
    ctx.lineTo(flatCoords[b] * imgW, flatCoords[b + 1] * imgH);
  }
  ctx.stroke();
}

function drawOverlay(imgW, imgH, faceImage, poseImage, leftHandImage, rightHandImage) {
  if (!overlayCtx || !ui.overlayCanvas) return;
  if (ui.overlayCanvas.width !== imgW || ui.overlayCanvas.height !== imgH) {
    ui.overlayCanvas.width = imgW;
    ui.overlayCanvas.height = imgH;
  }
  overlayCtx.clearRect(0, 0, imgW, imgH);

  if (poseImage) drawFlatEdges(overlayCtx, poseImage, POSE_OVERLAY_EDGES, imgW, imgH, "rgba(192, 132, 252, 0.85)", 2.2);
  if (leftHandImage) drawFlatEdges(overlayCtx, leftHandImage, HAND_OVERLAY_EDGES, imgW, imgH, "rgba(52, 211, 153, 0.9)", 1.8);
  if (rightHandImage) drawFlatEdges(overlayCtx, rightHandImage, HAND_OVERLAY_EDGES, imgW, imgH, "rgba(251, 191, 36, 0.9)", 1.8);

  if (faceImage && faceImage.length >= 936) {
    overlayCtx.strokeStyle = "rgba(96, 165, 250, 0.85)";
    overlayCtx.lineWidth = 1.4;
    overlayCtx.beginPath();
    for (let l = 0; l < FACE_OVERLAY_LOOPS.length; l++) {
      const loop = FACE_OVERLAY_LOOPS[l];
      for (let i = 0; i < loop.length; i++) {
        const idx = loop[i] * 2;
        const x = faceImage[idx] * imgW;
        const y = faceImage[idx + 1] * imgH;
        if (i === 0) overlayCtx.moveTo(x, y);
        else overlayCtx.lineTo(x, y);
      }
    }
    overlayCtx.stroke();
  }
}

function handleFaceUiMessage(msg, runToken) {
  if (runToken !== state.activeRunToken) return;
  if (msg.type === "wsState") {
    state.wsState = msg.state;
    setPill(ui.wsPill, ui.wsStatus, msg.label, msg.state === "connecting" ? "info" : msg.state);
    return;
  }
  if (msg.type === "error") {
    console.warn("Face worker error:", msg.message);
    return;
  }
  if (msg.type !== "telemetry") return;

  state.hasFace = msg.hasFace;
  state.hasPose = msg.hasPose;
  state.hasLeftHand = msg.hasLeftHand;
  state.hasRightHand = msg.hasRightHand;
  state.faceFps = msg.faceFps;
  state.bodyFps = msg.bodyFps;
  state.faceInferMs = msg.faceInferMs;
  state.bodyInferMs = msg.bodyInferMs;
  state.framesSent = msg.framesSent;
  state.framesDropped = msg.framesDropped;
  state.lastPayloadBytes = msg.lastPayloadBytes;
  state.lastImgW = msg.imgW;
  state.lastImgH = msg.imgH;

  const fpsLevel = msg.faceFps >= 45 ? "ok" : (msg.faceFps >= 20 ? "warn" : "error");
  setPill(ui.fpsPill, ui.fpsReadout, msg.faceFps.toFixed(1), fpsLevel);
  setPill(ui.facePill, ui.faceStatus, msg.hasFace ? "Tracked" : "Searching", msg.hasFace ? "ok" : "warn");
  updateBodyHandPills();

  setMeter("jawOpen", msg.jawOpen);
  setMeter("pucker", msg.pucker);
  setMeter("blinkL", msg.blinkL);
  setMeter("blinkR", msg.blinkR);
  setMeter("smile", msg.smile);

  const q = msg.headQuat || [0, 0, 0, 1];
  if (ui.roiReadout) {
    ui.roiReadout.textContent = msg.hasFace
      ? `head: [${q[0].toFixed(2)}, ${q[1].toFixed(2)}, ${q[2].toFixed(2)}, ${q[3].toFixed(2)}] · pump: ${state.pumpMode} · ${msg.imgW}×${msg.imgH}`
      : `head: searching… · pump: ${state.pumpMode}`;
  }
  if (ui.packetStats) {
    ui.packetStats.textContent =
      `sent: ${msg.framesSent} · body fps: ${msg.bodyFps.toFixed(1)} · payload: ${msg.lastPayloadBytes} B · infer: face ${msg.faceInferMs.toFixed(1)} ms · body ${msg.bodyInferMs.toFixed(1)} ms`;
  }

  if (ui.previewToggle?.checked && ui.overlayToggle?.checked) {
    drawOverlay(msg.imgW, msg.imgH, msg.faceImage, msg.poseImage, msg.leftHandImage, msg.rightHandImage);
  }
}

function resetReadout() {
  setPill(ui.fpsPill, ui.fpsReadout, "0.0", "idle");
  setPill(ui.facePill, ui.faceStatus, "Idle", "idle");
  setPill(ui.wsPill, ui.wsStatus, "Disconnected", "idle");
  setMeter("jawOpen", 0);
  setMeter("pucker", 0);
  setMeter("blinkL", 0);
  setMeter("blinkR", 0);
  setMeter("smile", 0);
  if (ui.roiReadout) ui.roiReadout.textContent = "head: [0.00, 0.00, 0.00, 1.00] · pump: idle";
  if (ui.packetStats) ui.packetStats.textContent = "sent: 0 · body fps: 0.0 · payload: 0 B · infer: face 0.0 ms · body 0.0 ms";
  updateBodyHandPills();
}

// ---------------------------------------------------------------------------
// Camera Pump (Direct Transferable Stream to Worker 1, or Fallback)
// ---------------------------------------------------------------------------
function startFallbackVideoPump(runToken) {
  state.pumpMode = "fallback";
  if (ui.video && state.mediaStream && ui.video.srcObject !== state.mediaStream) {
    ui.video.srcObject = state.mediaStream;
    ui.video.play().catch(() => { /* ignore */ });
  }

  const pumpTick = async () => {
    if (!state.isTracking || runToken !== state.activeRunToken) return;
    if (ui.video.readyState >= 2 && ui.video.videoWidth > 0 && state.faceWorker && state.faceReady) {
      const ct = ui.video.currentTime;
      if (ct !== state.lastVideoCurrentTime || document.hidden) {
        state.lastVideoCurrentTime = ct;
        try {
          const bmp = await createImageBitmap(ui.video);
          state.faceWorker.postMessage({ type: "fallbackFrame", frame: bmp }, [bmp]);
        } catch { /* ignore */ }
      }
    }
    if (state.isTracking && runToken === state.activeRunToken && !document.hidden) {
      if (typeof ui.video.requestVideoFrameCallback === "function") {
        state.vfcId = ui.video.requestVideoFrameCallback(() => pumpTick());
      } else {
        state.rafId = requestAnimationFrame(() => pumpTick());
      }
    }
  };

  try {
    const tickerBlob = new Blob(["setInterval(() => postMessage(0), 16);"], { type: "text/javascript" });
    state.fallbackTickerUrl = URL.createObjectURL(tickerBlob);
    state.fallbackTicker = new Worker(state.fallbackTickerUrl);
    state.fallbackTicker.onmessage = () => {
      if (state.isTracking && runToken === state.activeRunToken && document.hidden) pumpTick();
    };
  } catch { /* ignore */ }

  pumpTick();
}

function stopFallbackPump() {
  if (state.vfcId !== null && ui.video && typeof ui.video.cancelVideoFrameCallback === "function") {
    try { ui.video.cancelVideoFrameCallback(state.vfcId); } catch { /* ignore */ }
    state.vfcId = null;
  }
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.fallbackTicker) {
    try { state.fallbackTicker.terminate(); } catch { /* ignore */ }
    state.fallbackTicker = null;
  }
  if (state.fallbackTickerUrl) {
    URL.revokeObjectURL(state.fallbackTickerUrl);
    state.fallbackTickerUrl = null;
  }
}

async function openCameraTrack(deviceId) {
  stopCamera();
  setPill(ui.camPill, ui.camStatus, "Opening…", "info");

  const use720p = ui.resolutionSelect?.value === "720p";
  const videoConstraints = {
    width: { ideal: use720p ? 1280 : 640 },
    height: { ideal: use720p ? 720 : 480 },
    frameRate: { ideal: 60, min: 30 },
  };
  if (deviceId) videoConstraints.deviceId = { exact: deviceId };

  const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
  state.mediaStream = stream;

  const track = stream.getVideoTracks()[0];
  const settings = track && typeof track.getSettings === "function" ? track.getSettings() : {};
  const w = settings.width || (use720p ? 1280 : 640);
  const h = settings.height || (use720p ? 720 : 480);
  const fps = settings.frameRate ? `${Math.round(settings.frameRate)}fps` : "";
  state.lastImgW = w;
  state.lastImgH = h;

  if (ui.previewToggle?.checked && ui.video) {
    ui.video.srcObject = stream;
    await ui.video.play().catch(() => { /* ignore */ });
  }

  setPill(ui.camPill, ui.camStatus, `${w}×${h}${fps ? ` @ ${fps}` : ""}`, "ok");
  await enumerateCameras(track?.getSettings?.().deviceId || deviceId);
  return track;
}

function stopCamera() {
  stopFallbackPump();
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) {
      try { track.stop(); } catch { /* ignore */ }
    }
    state.mediaStream = null;
  }
  if (ui.video) ui.video.srcObject = null;
  state.pumpMode = "idle";
  setPill(ui.camPill, ui.camStatus, "Idle", "idle");
}

function attachTrackToWorker(track, runToken) {
  if (track && typeof MediaStreamTrackProcessor === "function" && state.faceWorker) {
    const processor = new MediaStreamTrackProcessor({ track });
    const readable = processor.readable;
    state.pumpMode = "worker-mstp";
    if (!ui.previewToggle?.checked && ui.video) ui.video.srcObject = null;
    state.faceWorker.postMessage({ type: "startStream", readable }, [readable]);
  } else {
    startFallbackVideoPump(runToken);
  }
}

async function startTracking() {
  if (state.isTracking) return;
  clearBanner();

  const wsCheck = validateWsUrl(ui.wsUrlInput.value);
  if (!wsCheck.ok) {
    showBanner(wsCheck.error, "error");
    return;
  }

  state.isTracking = true;
  state.activeRunToken += 1;
  const runToken = state.activeRunToken;
  state.framesSent = 0;
  state.framesDropped = 0;
  state.lastPayloadBytes = 0;
  state.faceFps = 0;
  state.bodyFps = 0;
  state.hasFace = false;
  state.hasPose = false;
  state.hasLeftHand = false;
  state.hasRightHand = false;

  ui.startBtn.disabled = true;
  ui.stopBtn.disabled = false;

  startSilentKeepalive();

  try {
    const [track, workersOk] = await Promise.all([
      openCameraTrack(ui.cameraSelect.value),
      initWorkers(runToken, wsCheck.url),
    ]);
    if (!workersOk || runToken !== state.activeRunToken || !state.isTracking) return;
    attachTrackToWorker(track, runToken);
  } catch (err) {
    if (runToken !== state.activeRunToken) return;
    showBanner(`Failed to start tracking: ${err?.message || err}`, "error");
    stopTracking();
  }
}

function stopTracking() {
  state.isTracking = false;
  state.activeRunToken += 1;
  stopSilentKeepalive();
  stopCamera();
  terminateWorkers();
  resetReadout();
  setPill(ui.enginePill, ui.engineStatus, "Stopped", "idle");
  ui.startBtn.disabled = false;
  ui.stopBtn.disabled = true;
}

async function clearCachedModel() {
  if (!("caches" in window)) {
    showBanner("Cache API is unavailable in this browser.", "warn");
    return;
  }
  try {
    await Promise.all([
      caches.delete(MEDIAPIPE_CACHE_NAME),
      caches.delete(LEGACY_GLR_CACHE_NAME),
    ]);
    state.faceModelBytes = null;
    state.poseModelBytes.lite = null;
    state.poseModelBytes.full = null;
    state.handModelBytes = null;
    showBanner("Cleared cached MediaPipe models. They will be re-downloaded on next Start.", "info");
  } catch (err) {
    showBanner(`Could not clear cache: ${err?.message || err}`, "warn");
  }
}

function initUi() {
  ui.wsUrlInput.value = deriveDefaultWsUrl();
  ui.previewToggle.checked = false; // Privacy invariant: preview MUST default to OFF.
  applyPreviewVisibility(false);
  resetReadout();
  enumerateCameras();

  ui.startBtn.addEventListener("click", () => startTracking());
  ui.stopBtn.addEventListener("click", () => stopTracking());
  ui.refreshCamerasBtn.addEventListener("click", () => enumerateCameras());
  ui.clearCacheBtn.addEventListener("click", () => clearCachedModel());

  ui.previewToggle.addEventListener("change", () => applyPreviewVisibility(ui.previewToggle.checked));
  ui.overlayToggle.addEventListener("change", () => syncFaceWorkerOptions());

  ui.bodyToggle.addEventListener("change", () => reconfigureBodyWorker());
  ui.handsToggle.addEventListener("change", () => reconfigureBodyWorker());
  ui.poseModelSelect.addEventListener("change", () => reconfigureBodyWorker());
  ui.mpCadenceSelect.addEventListener("change", () => syncFaceWorkerOptions());

  const restartCamera = async () => {
    if (!state.isTracking) return;
    const runToken = state.activeRunToken;
    try {
      const track = await openCameraTrack(ui.cameraSelect.value);
      if (runToken !== state.activeRunToken || !state.isTracking) return;
      attachTrackToWorker(track, runToken);
    } catch (err) {
      showBanner(`Camera switch failed: ${err?.message || err}`, "error");
    }
  };

  ui.cameraSelect.addEventListener("change", restartCamera);
  ui.resolutionSelect.addEventListener("change", restartCamera);

  ui.popOutBtn.addEventListener("click", () => {
    window.open(window.location.href, "xivfacecap_tracker", "width=820,height=780,noopener=no");
  });

  window.addEventListener("beforeunload", () => stopTracking());

  window.__xivFaceCap = {
    getSnapshot: () => ({
      isTracking: state.isTracking,
      pumpMode: state.pumpMode,
      previewOn: Boolean(ui.previewToggle?.checked),
      videoClass: ui.video ? ui.video.className : "",
      faceReady: state.faceReady,
      faceDelegate: state.faceDelegate,
      bodyReady: state.bodyReady,
      poseDelegate: state.poseDelegate,
      handDelegate: state.handDelegate,
      faceFps: state.faceFps,
      bodyFps: state.bodyFps,
      faceInferMs: state.faceInferMs,
      bodyInferMs: state.bodyInferMs,
      framesSent: state.framesSent,
      framesDropped: state.framesDropped,
      lastPayloadBytes: state.lastPayloadBytes,
      hasAudioKeepalive: Boolean(state.audioCtx && state.audioSource),
      hasFace: state.hasFace,
      hasPose: state.hasPose,
      hasLeftHand: state.hasLeftHand,
      hasRightHand: state.hasRightHand,
    }),
  };
}

initUi();
