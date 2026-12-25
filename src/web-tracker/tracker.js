// XivFaceCap Static Browser Webcam Tracker (Protocol v1)
// Loads pinned @mediapipe/tasks-vision FaceLandmarker WASM lazily on Start.

const MEDIAPIPE_BUNDLE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const FACE_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const FALLBACK_WS_URL = "ws://127.0.0.1:39540/ws";
const MAX_BUFFERED_BYTES = 32768;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
const IDENTITY_QUAT = Object.freeze([0, 0, 0, 1]);
const PREVIEW_SHAPES = Object.freeze([
  "jawOpen",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "mouthSmileLeft",
  "mouthSmileRight",
]);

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
const CANONICAL_BLENDSHAPE_SET = new Set(CANONICAL_BLENDSHAPES);
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

const ui = {
  wsPill: document.getElementById("wsPill"),
  wsStatus: document.getElementById("wsStatus"),
  camPill: document.getElementById("camPill"),
  camStatus: document.getElementById("camStatus"),
  mpPill: document.getElementById("mpPill"),
  mpStatus: document.getElementById("mpStatus"),
  fpsPill: document.getElementById("fpsPill"),
  fpsReadout: document.getElementById("fpsReadout"),
  facePill: document.getElementById("facePill"),
  faceStatus: document.getElementById("faceStatus"),
  banner: document.getElementById("banner"),
  bannerText: document.getElementById("bannerText"),
  cameraSelect: document.getElementById("cameraSelect"),
  refreshCamerasBtn: document.getElementById("refreshCamerasBtn"),
  previewToggle: document.getElementById("previewToggle"),
  previewBox: document.getElementById("previewBox"),
  wsUrlInput: document.getElementById("wsUrlInput"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  popOutBtn: document.getElementById("popOutBtn"),
  video: document.getElementById("cameraVideo"),
  headQuatReadout: document.getElementById("headQuatReadout"),
  packetStats: document.getElementById("packetStats"),
  bars: Object.fromEntries(PREVIEW_SHAPES.map((name) => [name, document.getElementById(`bar-${name}`)])),
  vals: Object.fromEntries(PREVIEW_SHAPES.map((name) => [name, document.getElementById(`val-${name}`)])),
};

const state = {
  isTracking: false,
  activeRunToken: 0,
  faceLandmarker: null,
  delegateLabel: "",
  mediaStream: null,
  ws: null,
  wsUrl: "",
  reconnectAttempt: 0,
  reconnectTimerId: null,
  rafId: null,
  bgWorker: null,
  bgWorkerUrl: null,
  lastVideoCurrentTime: -1,
  lastVideoTimestampMs: 0,
  fpsFrameCount: 0,
  fpsWindowStartMs: 0,
  framesSent: 0,
  framesSkipped: 0,
  lastReadoutUpdateMs: 0,
};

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
    throw new Error("For privacy, WebSocket URL must point to a loopback address (127.0.0.1, localhost, or [::1]).");
  }

  return parsed.toString();
}

function roundTo(value, decimals) {
  const factor = 10 ** decimals;
  const rounded = Math.round(value * factor) / factor;
  return rounded === 0 ? 0 : rounded;
}

function clamp01Finite(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return 0;
  }
  if (value <= 0) {
    return 0;
  }
  if (value >= 1) {
    return 1;
  }
  return roundTo(value, 4);
}

/**
 * Orthonormalizes the 3x3 rotation block of a column-major 4x4 transformation
 * matrix and converts it to a hemisphere-consistent unit quaternion [x, y, z, w]
 * using Shepperd's method.
 */
function matrix4x4ColumnMajorToQuaternion(data) {
  if (!data || data.length < 16) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }

  const m0 = data[0];
  const m1 = data[1];
  const m2 = data[2];
  const m4 = data[4];
  const m5 = data[5];
  const m6 = data[6];
  const m8 = data[8];
  const m9 = data[9];
  const m10 = data[10];

  if (
    !Number.isFinite(m0) || !Number.isFinite(m1) || !Number.isFinite(m2) ||
    !Number.isFinite(m4) || !Number.isFinite(m5) || !Number.isFinite(m6) ||
    !Number.isFinite(m8) || !Number.isFinite(m9) || !Number.isFinite(m10)
  ) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }

  // Normalize column 0 (X basis).
  const xLen = Math.hypot(m0, m1, m2);
  if (xLen < 1e-6) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }
  const ux0 = m0 / xLen;
  const ux1 = m1 / xLen;
  const ux2 = m2 / xLen;

  // Gram-Schmidt orthogonalize column 1 (Y basis) against ux.
  const dotXY = m4 * ux0 + m5 * ux1 + m6 * ux2;
  const oy0 = m4 - dotXY * ux0;
  const oy1 = m5 - dotXY * ux1;
  const oy2 = m6 - dotXY * ux2;
  const yLen = Math.hypot(oy0, oy1, oy2);
  if (yLen < 1e-6) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }
  const uy0 = oy0 / yLen;
  const uy1 = oy1 / yLen;
  const uy2 = oy2 / yLen;

  // Right-handed Z basis = ux x uy; reject degenerate or reflected inputs.
  const zLen = Math.hypot(m8, m9, m10);
  if (zLen < 1e-6) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }
  const uz0 = ux1 * uy2 - ux2 * uy1;
  const uz1 = ux2 * uy0 - ux0 * uy2;
  const uz2 = ux0 * uy1 - ux1 * uy0;
  const handedDot = uz0 * m8 + uz1 * m9 + uz2 * m10;
  if (handedDot <= 1e-6 * zLen) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }

  // Matrix elements R[row][col].
  const r00 = ux0;
  const r10 = ux1;
  const r20 = ux2;
  const r01 = uy0;
  const r11 = uy1;
  const r21 = uy2;
  const r02 = uz0;
  const r12 = uz1;
  const r22 = uz2;

  const trace = r00 + r11 + r22;
  let x;
  let y;
  let z;
  let w;

  if (trace > 0) {
    const s = 2 * Math.sqrt(trace + 1);
    w = 0.25 * s;
    x = (r21 - r12) / s;
    y = (r02 - r20) / s;
    z = (r10 - r01) / s;
  } else if (r00 >= r11 && r00 >= r22) {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r00 - r11 - r22));
    if (s < 1e-8) {
      return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
    }
    w = (r21 - r12) / s;
    x = 0.25 * s;
    y = (r01 + r10) / s;
    z = (r02 + r20) / s;
  } else if (r11 >= r22) {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r11 - r00 - r22));
    if (s < 1e-8) {
      return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
    }
    w = (r02 - r20) / s;
    x = (r01 + r10) / s;
    y = 0.25 * s;
    z = (r12 + r21) / s;
  } else {
    const s = 2 * Math.sqrt(Math.max(0, 1 + r22 - r00 - r11));
    if (s < 1e-8) {
      return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
    }
    w = (r10 - r01) / s;
    x = (r02 + r20) / s;
    y = (r12 + r21) / s;
    z = 0.25 * s;
  }

  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(w)) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }

  const norm = Math.hypot(x, y, z, w);
  if (norm < 1e-6) {
    return [IDENTITY_QUAT[0], IDENTITY_QUAT[1], IDENTITY_QUAT[2], IDENTITY_QUAT[3]];
  }

  x /= norm;
  y /= norm;
  z /= norm;
  w /= norm;

  // Enforce hemisphere consistency (w >= 0).
  if (w < 0) {
    x = -x;
    y = -y;
    z = -z;
    w = -w;
  }

  return [roundTo(x, 6), roundTo(y, 6), roundTo(z, 6), roundTo(w, 6)];
}

function extractBlendShapes(categories) {
  const bs = {};
  for (let i = 0; i < CANONICAL_BLENDSHAPES.length; i++) {
    bs[CANONICAL_BLENDSHAPES[i]] = 0;
  }

  if (!Array.isArray(categories)) {
    return bs;
  }

  for (let i = 0; i < categories.length; i++) {
    const entry = categories[i];
    if (!entry) {
      continue;
    }
    const name = entry.categoryName;
    if (name === "_neutral" || !CANONICAL_BLENDSHAPE_SET.has(name)) {
      continue;
    }
    bs[name] = clamp01Finite(entry.score);
  }

  return bs;
}

function applyPreviewVisibility(showPreview) {
  const video = ui.video;
  if (showPreview) {
    video.classList.remove("video-hidden");
    video.classList.add("video-preview");
    if (video.parentElement !== ui.previewBox) {
      ui.previewBox.appendChild(video);
    }
    ui.previewBox.dataset.preview = "on";
  } else {
    video.classList.remove("video-preview");
    video.classList.add("video-hidden");
    if (video.parentElement !== document.body) {
      document.body.appendChild(video);
    }
    ui.previewBox.dataset.preview = "off";
  }
}

function resetReadout() {
  setPill(ui.facePill, ui.faceStatus, "No", "idle");
  setPill(ui.fpsPill, ui.fpsReadout, "0.0", "idle");
  for (const name of PREVIEW_SHAPES) {
    ui.bars[name].style.width = "0%";
    ui.vals[name].textContent = "0.000";
  }
  ui.headQuatReadout.textContent = "head: [0.000, 0.000, 0.000, 1.000]";
  ui.packetStats.textContent = `sent: ${state.framesSent} · skipped: ${state.framesSkipped}`;
}

function updateLiveReadout(faceDetected, bs, headQuat, nowMs) {
  if (nowMs - state.lastReadoutUpdateMs < 50) {
    return;
  }
  state.lastReadoutUpdateMs = nowMs;

  setPill(ui.facePill, ui.faceStatus, faceDetected ? "Yes" : "No", faceDetected ? "ok" : "warn");

  for (const name of PREVIEW_SHAPES) {
    const value = faceDetected && bs ? bs[name] || 0 : 0;
    ui.bars[name].style.width = `${(value * 100).toFixed(1)}%`;
    ui.vals[name].textContent = value.toFixed(3);
  }

  const q = headQuat || IDENTITY_QUAT;
  ui.headQuatReadout.textContent =
    `head: [${q[0].toFixed(3)}, ${q[1].toFixed(3)}, ${q[2].toFixed(3)}, ${q[3].toFixed(3)}]`;
  ui.packetStats.textContent = `sent: ${state.framesSent} · skipped: ${state.framesSkipped}`;
}

function updateFps(nowMs) {
  if (state.fpsWindowStartMs === 0) {
    state.fpsWindowStartMs = nowMs;
    state.fpsFrameCount = 0;
  }

  state.fpsFrameCount += 1;
  const elapsedMs = nowMs - state.fpsWindowStartMs;
  if (elapsedMs >= 500) {
    const fps = (state.fpsFrameCount * 1000) / elapsedMs;
    setPill(ui.fpsPill, ui.fpsReadout, fps.toFixed(1), fps >= 15 ? "ok" : "warn");
    state.fpsFrameCount = 0;
    state.fpsWindowStartMs = nowMs;
  }
}

async function enumerateCameras(preferredDeviceId) {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== "function") {
    return;
  }

  let devices;
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch (err) {
    console.warn("Unable to enumerate media devices:", err);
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

  let matched = false;
  videoInputs.forEach((device, index) => {
    const opt = document.createElement("option");
    opt.value = device.deviceId;
    opt.textContent = device.label || `Camera ${index + 1}`;
    if (device.deviceId && device.deviceId === currentValue) {
      opt.selected = true;
      matched = true;
    }
    ui.cameraSelect.appendChild(opt);
  });

  if (!matched && ui.cameraSelect.options.length > 0) {
    ui.cameraSelect.selectedIndex = 0;
  }
}

async function ensureFaceLandmarker() {
  if (state.faceLandmarker) {
    setPill(ui.mpPill, ui.mpStatus, `Ready (${state.delegateLabel})`, "ok");
    return state.faceLandmarker;
  }

  setPill(ui.mpPill, ui.mpStatus, "Loading…", "info");

  let visionModule;
  try {
    visionModule = await import(MEDIAPIPE_BUNDLE_URL);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to load MediaPipe Vision module from CDN (${MEDIAPIPE_BUNDLE_URL}): ${msg}`);
  }

  const { FilesetResolver, FaceLandmarker } = visionModule;
  if (!FilesetResolver || !FaceLandmarker) {
    throw new Error("Loaded MediaPipe Vision module does not export FilesetResolver and FaceLandmarker.");
  }

  let filesetResolver;
  try {
    filesetResolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to initialize MediaPipe WASM assets from CDN: ${msg}`);
  }

  const baseOptions = {
    modelAssetPath: FACE_LANDMARKER_MODEL_URL,
  };

  let landmarker;
  let delegateUsed = "GPU";
  try {
    landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: { ...baseOptions, delegate: "GPU" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  } catch (gpuErr) {
    console.warn("MediaPipe GPU delegate initialization failed; falling back to CPU:", gpuErr);
    delegateUsed = "CPU";
    try {
      landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { ...baseOptions, delegate: "CPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    } catch (cpuErr) {
      const msg = cpuErr instanceof Error ? cpuErr.message : String(cpuErr);
      throw new Error(`Failed to initialize MediaPipe FaceLandmarker (GPU and CPU delegates failed): ${msg}`);
    }
  }

  state.faceLandmarker = landmarker;
  state.delegateLabel = delegateUsed;
  setPill(ui.mpPill, ui.mpStatus, `Ready (${delegateUsed})`, "ok");
  return landmarker;
}

function stopCameraStream() {
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) {
      track.stop();
    }
    state.mediaStream = null;
  }
  ui.video.pause();
  ui.video.srcObject = null;
  state.lastVideoCurrentTime = -1;
}

function formatCameraError(err) {
  const name = err && err.name ? err.name : "";
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Camera permission denied. Allow webcam access in your browser site settings and try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No webcam found. Connect a camera and click Refresh Cameras.";
    case "NotReadableError":
    case "TrackStartError":
      return "Camera is already in use by another application or could not be started.";
    case "OverconstrainedError":
      return "Selected camera is no longer available. Choose another camera or click Refresh Cameras.";
    default:
      return `Unable to open camera: ${err instanceof Error ? err.message : String(err)}`;
  }
}

async function openCamera(deviceId) {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    throw new Error("This browser does not support webcam capture (navigator.mediaDevices.getUserMedia).");
  }

  setPill(ui.camPill, ui.camStatus, "Requesting…", "info");

  const videoConstraints = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 30 },
  };
  if (deviceId) {
    videoConstraints.deviceId = { exact: deviceId };
  } else {
    videoConstraints.facingMode = "user";
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: videoConstraints,
      audio: false,
    });
  } catch (err) {
    throw new Error(formatCameraError(err));
  }

  return stream;
}

async function attachStreamToVideo(stream) {
  ui.video.srcObject = stream;
  await ui.video.play();

  if (ui.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    await new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        cleanup();
        reject(new Error("Timed out waiting for webcam video frames."));
      }, 5000);

      function onLoadedData() {
        cleanup();
        resolve();
      }

      function onError() {
        cleanup();
        reject(new Error("Webcam video stream encountered a playback error."));
      }

      function cleanup() {
        window.clearTimeout(timeoutId);
        ui.video.removeEventListener("loadeddata", onLoadedData);
        ui.video.removeEventListener("error", onError);
      }

      ui.video.addEventListener("loadeddata", onLoadedData);
      ui.video.addEventListener("error", onError);
    });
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
  const socket = state.ws;
  state.ws = null;
  if (!socket) {
    return;
  }
  socket.onopen = null;
  socket.onmessage = null;
  socket.onerror = null;
  socket.onclose = null;
  if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
    socket.close(1000, "Stopped");
  }
}

function scheduleReconnect() {
  if (!state.isTracking || state.reconnectTimerId !== null) {
    return;
  }
  const idx = Math.min(state.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1);
  const delayMs = RECONNECT_DELAYS_MS[idx];
  state.reconnectAttempt += 1;

  setPill(ui.wsPill, ui.wsStatus, `Reconnecting (${(delayMs / 1000).toFixed(1)}s)…`, "warn");
  state.reconnectTimerId = window.setTimeout(() => {
    state.reconnectTimerId = null;
    if (state.isTracking) {
      connectWebSocket();
    }
  }, delayMs);
}

function connectWebSocket() {
  if (!state.isTracking) {
    return;
  }

  closeWebSocket();
  setPill(ui.wsPill, ui.wsStatus, "Connecting…", "info");

  let socket;
  try {
    socket = new WebSocket(state.wsUrl);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    setPill(ui.wsPill, ui.wsStatus, "Error", "error");
    showBanner(`WebSocket connection failed: ${msg}`, "error");
    scheduleReconnect();
    return;
  }

  state.ws = socket;

  socket.onopen = () => {
    if (state.ws !== socket) {
      return;
    }
    state.reconnectAttempt = 0;
    setPill(ui.wsPill, ui.wsStatus, "Connected", "ok");
    if (!ui.banner.hidden && ui.banner.dataset.level === "warn") {
      clearBanner();
    }
  };

  socket.onmessage = (event) => {
    if (state.ws !== socket || typeof event.data !== "string") {
      return;
    }
    try {
      const msg = JSON.parse(event.data);
      if (msg && msg.v === 1 && msg.type === "status") {
        if (msg.connected === true) {
          setPill(ui.wsPill, ui.wsStatus, "Connected · Plugin Ready", "ok");
        } else if (msg.connected === false) {
          setPill(ui.wsPill, ui.wsStatus, "Connected · Waiting", "warn");
        }
      }
    } catch {
      // Ignore malformed server status payloads cleanly.
    }
  };

  socket.onerror = () => {
    if (state.ws !== socket) {
      return;
    }
    showBanner(
      `WebSocket disconnected from ${state.wsUrl}. Ensure XivFaceCap is running in Dalamud; retrying automatically.`,
      "warn"
    );
  };

  socket.onclose = (event) => {
    if (state.ws !== socket) {
      return;
    }
    state.ws = null;
    if (!state.isTracking) {
      setPill(ui.wsPill, ui.wsStatus, "Disconnected", "idle");
      return;
    }
    if (event.code !== 1000) {
      showBanner(
        `WebSocket closed (code ${event.code}). Retrying connection to ${state.wsUrl}…`,
        "warn"
      );
    }
    scheduleReconnect();
  };
}

function extractLandmarks2D(landmarks, width, height) {
  if (!Array.isArray(landmarks) || landmarks.length < 468 || width <= 0 || height <= 0) {
    return null;
  }

  const coords = new Array(468 * 2);
  for (let i = 0; i < 468; i++) {
    const pt = landmarks[i];
    if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) {
      return null;
    }
    coords[i * 2] = roundTo(pt.x * width, 1);
    coords[i * 2 + 1] = roundTo(pt.y * height, 1);
  }
  return coords;
}

function sendTrackingFrame(blendShapes, headQuat, landmarks2D, imageSize) {
  const socket = state.ws;
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }

  if (socket.bufferedAmount >= MAX_BUFFERED_BYTES) {
    state.framesSkipped += 1;
    return;
  }

  const payload = {
    v: 1,
    ts: Date.now(),
    bs: blendShapes,
    head: headQuat,
    eyeL: [0, 0, 0, 1],
    eyeR: [0, 0, 0, 1],
  };
  if (landmarks2D && imageSize) {
    payload.lm = landmarks2D;
    payload.img = imageSize;
  }

  try {
    socket.send(JSON.stringify(payload));
    state.framesSent += 1;
  } catch {
    state.framesSkipped += 1;
  }
}

function stopRafLoop() {
  if (state.rafId !== null) {
    window.cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function startBackgroundWorker() {
  if (state.bgWorker) {
    return;
  }
  try {
    const workerCode = "let t=setInterval(()=>postMessage(0),33);onmessage=()=>{clearInterval(t);};";
    const blob = new Blob([workerCode], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    const worker = new Worker(url);
    worker.onmessage = () => {
      if (!state.isTracking) {
        stopBackgroundWorker();
        return;
      }
      processVideoFrame(true);
    };
    state.bgWorker = worker;
    state.bgWorkerUrl = url;
  } catch (err) {
    console.warn("Unable to start background Web Worker timer:", err);
  }
}

function stopBackgroundWorker() {
  if (state.bgWorker) {
    try {
      state.bgWorker.postMessage(0);
      state.bgWorker.terminate();
    } catch {
      // Ignore worker shutdown errors.
    }
    state.bgWorker = null;
  }
  if (state.bgWorkerUrl) {
    try {
      URL.revokeObjectURL(state.bgWorkerUrl);
    } catch {
      // Ignore revoke errors.
    }
    state.bgWorkerUrl = null;
  }
}

function updateLoopMode() {
  if (!state.isTracking) {
    stopRafLoop();
    stopBackgroundWorker();
    return;
  }

  if (document.hidden) {
    stopRafLoop();
    startBackgroundWorker();
  } else {
    stopBackgroundWorker();
    if (state.rafId === null) {
      state.rafId = window.requestAnimationFrame(detectionLoop);
    }
  }
}

function processVideoFrame(allowDuplicateVideoTime) {
  if (!state.isTracking) {
    return;
  }

  const video = ui.video;
  const landmarker = state.faceLandmarker;

  if (
    !landmarker ||
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    video.videoWidth <= 0 ||
    video.videoHeight <= 0
  ) {
    return;
  }

  if (!allowDuplicateVideoTime && video.currentTime === state.lastVideoCurrentTime) {
    return;
  }
  state.lastVideoCurrentTime = video.currentTime;

  // Strictly monotonic integer millisecond timestamp for MediaPipe detectForVideo.
  const rawNow = Math.trunc(performance.now());
  const timestampMs = rawNow > state.lastVideoTimestampMs ? rawNow : state.lastVideoTimestampMs + 1;
  state.lastVideoTimestampMs = timestampMs;

  try {
    const result = landmarker.detectForVideo(video, timestampMs);
    updateFps(performance.now());

    const faceBlendShapes = result && result.faceBlendshapes && result.faceBlendshapes[0];
    const faceMatrix =
      result && result.facialTransformationMatrixes && result.facialTransformationMatrixes[0];
    const rawLandmarks = result && result.faceLandmarks && result.faceLandmarks[0];

    if (faceBlendShapes && Array.isArray(faceBlendShapes.categories) && faceBlendShapes.categories.length > 0) {
      const bs = extractBlendShapes(faceBlendShapes.categories);
      const headQuat = faceMatrix && faceMatrix.data
        ? matrix4x4ColumnMajorToQuaternion(faceMatrix.data)
        : [0, 0, 0, 1];
      const landmarks2D = extractLandmarks2D(rawLandmarks, video.videoWidth, video.videoHeight);
      const imageSize = landmarks2D ? [video.videoWidth, video.videoHeight] : null;

      sendTrackingFrame(bs, headQuat, landmarks2D, imageSize);
      updateLiveReadout(true, bs, headQuat, timestampMs);
    } else {
      updateLiveReadout(false, null, IDENTITY_QUAT, timestampMs);
    }
  } catch (err) {
    console.error("FaceLandmarker inference error:", err);
    showBanner(`Tracking inference error: ${err instanceof Error ? err.message : String(err)}`, "error");
  }
}

function detectionLoop() {
  state.rafId = null;
  if (!state.isTracking) {
    return;
  }

  if (document.hidden) {
    startBackgroundWorker();
    return;
  }

  processVideoFrame(false);
  if (state.isTracking && !document.hidden) {
    state.rafId = window.requestAnimationFrame(detectionLoop);
  }
}

function updateButtons() {
  ui.startBtn.disabled = state.isTracking;
  ui.stopBtn.disabled = !state.isTracking;
  ui.wsUrlInput.disabled = state.isTracking;
}

async function startTracking() {
  let wsUrl;
  try {
    wsUrl = validateWsUrl(ui.wsUrlInput.value);
  } catch (err) {
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  clearBanner();
  const token = ++state.activeRunToken;
  state.isTracking = true;
  state.wsUrl = wsUrl;
  state.reconnectAttempt = 0;
  state.framesSent = 0;
  state.framesSkipped = 0;
  state.fpsFrameCount = 0;
  state.fpsWindowStartMs = 0;
  state.lastVideoCurrentTime = -1;
  updateButtons();

  const selectedDeviceId = ui.cameraSelect.value;

  let stream;
  try {
    stream = await openCamera(selectedDeviceId);
  } catch (err) {
    if (token !== state.activeRunToken) {
      return;
    }
    state.isTracking = false;
    updateButtons();
    setPill(ui.camPill, ui.camStatus, "Error", "error");
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  if (token !== state.activeRunToken) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
    return;
  }

  state.mediaStream = stream;
  const activeTrack = stream.getVideoTracks()[0];
  const activeSettings = activeTrack && typeof activeTrack.getSettings === "function"
    ? activeTrack.getSettings()
    : null;

  try {
    await attachStreamToVideo(stream);
  } catch (err) {
    if (token !== state.activeRunToken) {
      return;
    }
    stopCameraStream();
    state.isTracking = false;
    updateButtons();
    setPill(ui.camPill, ui.camStatus, "Error", "error");
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  if (token !== state.activeRunToken) {
    stopCameraStream();
    return;
  }

  setPill(ui.camPill, ui.camStatus, "Active", "ok");
  await enumerateCameras(activeSettings && activeSettings.deviceId ? activeSettings.deviceId : selectedDeviceId);

  try {
    await ensureFaceLandmarker();
  } catch (err) {
    if (token !== state.activeRunToken) {
      return;
    }
    stopCameraStream();
    state.isTracking = false;
    updateButtons();
    setPill(ui.mpPill, ui.mpStatus, "Error", "error");
    setPill(ui.camPill, ui.camStatus, "Idle", "idle");
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  if (token !== state.activeRunToken) {
    return;
  }

  connectWebSocket();
  updateLoopMode();
}

function stopTracking() {
  state.activeRunToken += 1;
  state.isTracking = false;
  stopRafLoop();
  stopBackgroundWorker();
  closeWebSocket();
  stopCameraStream();
  setPill(ui.wsPill, ui.wsStatus, "Disconnected", "idle");
  setPill(ui.camPill, ui.camStatus, "Idle", "idle");
  if (state.faceLandmarker) {
    setPill(ui.mpPill, ui.mpStatus, `Ready (${state.delegateLabel})`, "ok");
  } else {
    setPill(ui.mpPill, ui.mpStatus, "Idle", "idle");
  }
  resetReadout();
  updateButtons();
}

async function handleCameraChange() {
  if (!state.isTracking) {
    return;
  }

  const token = ++state.activeRunToken;
  const newDeviceId = ui.cameraSelect.value;
  stopRafLoop();
  stopBackgroundWorker();
  stopCameraStream();

  let stream;
  try {
    stream = await openCamera(newDeviceId);
  } catch (err) {
    if (token !== state.activeRunToken) {
      return;
    }
    stopTracking();
    setPill(ui.camPill, ui.camStatus, "Error", "error");
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  if (token !== state.activeRunToken) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
    return;
  }

  state.mediaStream = stream;
  try {
    await attachStreamToVideo(stream);
  } catch (err) {
    if (token !== state.activeRunToken) {
      return;
    }
    stopTracking();
    setPill(ui.camPill, ui.camStatus, "Error", "error");
    showBanner(err instanceof Error ? err.message : String(err), "error");
    return;
  }

  if (token !== state.activeRunToken) {
    stopCameraStream();
    return;
  }

  setPill(ui.camPill, ui.camStatus, "Active", "ok");
  state.lastVideoCurrentTime = -1;
  updateLoopMode();
}

function init() {
  // Always start with preview OFF for streamer privacy.
  ui.previewToggle.checked = false;
  applyPreviewVisibility(false);

  ui.wsUrlInput.value = deriveDefaultWsUrl();
  if (window.location.protocol === "file:") {
    showBanner(
      `This page was opened via file://. Open it from the plugin server (e.g. http://127.0.0.1:39540/) so WebSocket origin validation succeeds. Defaulting URL to ${FALLBACK_WS_URL}.`,
      "warn"
    );
  }

  ui.previewToggle.addEventListener("change", () => {
    applyPreviewVisibility(ui.previewToggle.checked);
  });

  ui.refreshCamerasBtn.addEventListener("click", () => {
    enumerateCameras();
  });

  ui.cameraSelect.addEventListener("change", () => {
    handleCameraChange();
  });

  ui.startBtn.addEventListener("click", () => {
    startTracking();
  });

  ui.stopBtn.addEventListener("click", () => {
    clearBanner();
    stopTracking();
  });

  ui.popOutBtn.addEventListener("click", () => {
    const popup = window.open(
      window.location.href,
      "xivfacecap_web_tracker",
      "width=460,height=680,popup=yes"
    );
    if (popup) {
      if (state.isTracking) {
        clearBanner();
        stopTracking();
      }
      showBanner("Opened tracker in a dedicated window. Leave the pop-out unminimized behind FFXIV for full 60 FPS.", "info");
      popup.focus();
    } else {
      showBanner("Popup was blocked by your browser. Allow popups for 127.0.0.1 and try again.", "warn");
    }
  });

  document.addEventListener("visibilitychange", () => {
    updateLoopMode();
  });

  if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === "function") {
    navigator.mediaDevices.addEventListener("devicechange", () => {
      enumerateCameras();
    });
  }

  const cleanup = () => {
    stopTracking();
    if (state.faceLandmarker && typeof state.faceLandmarker.close === "function") {
      try {
        state.faceLandmarker.close();
      } catch {
        // Ignore teardown errors on unload.
      }
      state.faceLandmarker = null;
    }
  };

  window.addEventListener("beforeunload", cleanup);
  window.addEventListener("pagehide", cleanup);

  resetReadout();
  updateButtons();
  enumerateCameras();
}

init();
