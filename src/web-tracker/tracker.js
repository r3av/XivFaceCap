// XivFaceCap Browser Webcam Tracker — Google GNM GLR-Small (729 landmarks + uncertainty sigmas)
// Runs locally via @litertjs/core@2.6.0 (WebGPU with WASM/XNNPACK CPU fallback).

const LITERT_ESM_URL = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/+esm";
const LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const DEFAULT_GLR_MODEL_URL =
  "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite";
const MODEL_CACHE_NAME = "xivfacecap-glr-v4";
const EXPECTED_MODEL_BYTES = 33359088;

const ROI_SIZE = 448;
const ROI_EXPANSION = 0.2;
const LANDMARK_COUNT = 729;
const MAX_SIGMA_ACQUIRE = 0.075;
const MAX_SIGMA_LOST = 0.065;
const LOST_FRAMES_BEFORE_REACQUIRE = 3;
const FALLBACK_WS_URL = "ws://127.0.0.1:39540/ws";
const MAX_BUFFERED_BYTES = 32768;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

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
const TONGUE_INDICES = new Set([357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 722, 723, 724, 725, 726, 727, 728]);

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
  banner: document.getElementById("banner"),
  bannerText: document.getElementById("bannerText"),
  progressCard: document.getElementById("modelProgressCard"),
  progressLabel: document.getElementById("modelProgressLabel"),
  progressBytes: document.getElementById("modelProgressBytes"),
  progressFill: document.getElementById("modelProgressFill"),
  cameraSelect: document.getElementById("cameraSelect"),
  refreshCamerasBtn: document.getElementById("refreshCamerasBtn"),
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
const overlayCtx = ui.overlayCanvas ? ui.overlayCanvas.getContext("2d") : null;

const state = {
  isTracking: false,
  activeRunToken: 0,
  inferenceInFlight: false,
  litert: null,
  model: null,
  accelerator: "wasm",
  isFullyAccelerated: false,
  webGpuFallbackReason: "",
  mediaStream: null,
  ws: null,
  wsUrl: "",
  reconnectAttempt: 0,
  reconnectTimerId: null,
  rafId: null,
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

async function loadModelBytesWithCache(modelUrl) {
  const hasCache = typeof caches !== "undefined";
  if (hasCache) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(modelUrl);
      if (cached && cached.ok) {
        setProgress(true, "Loading cached GLR-Small model…", EXPECTED_MODEL_BYTES, EXPECTED_MODEL_BYTES);
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 1000000) {
          return new Uint8Array(buf);
        }
      }
    } catch (err) {
      console.warn("Cache read skipped:", err);
    }
  }

  setProgress(true, "Downloading Google GNM GLR-Small (one-time cache)…", 0, EXPECTED_MODEL_BYTES);
  const response = await fetch(modelUrl, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(`Failed to download GLR-Small model (HTTP ${response.status}).`);
  }

  const totalBytes = Number(response.headers.get("content-length")) || EXPECTED_MODEL_BYTES;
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
    setProgress(true, "Downloading Google GNM GLR-Small (one-time cache)…", loaded, totalBytes);
  }

  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    combined.set(chunks[i], offset);
    offset += chunks[i].byteLength;
  }

  if (hasCache && combined.byteLength > 1000000) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      await cache.put(
        modelUrl,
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

async function initGlrModel() {
  if (state.model) {
    return state.model;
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
  setProgress(true, "Compiling GLR-Small runtime…", modelBytes.byteLength, modelBytes.byteLength);

  // Note: isWebGPUSupported() in @litertjs/core@2.6.0 is synchronous (returns boolean).
  const webGpuSupported = Boolean(litert.isWebGPUSupported());
  let compiled = null;
  let accel = "wasm";
  let webGpuFallbackReason = "";

  if (!webGpuSupported) {
    webGpuFallbackReason = "navigator.gpu is unavailable in this browser";
  } else {
    try {
      // getWebGpuDevice() in @litertjs/core@2.6.0 is synchronous (returns GPUDevice | null).
      const gpuDevice = litert.getWebGpuDevice();
      if (!gpuDevice) {
        webGpuFallbackReason = "no WebGPU adapter was granted (check Hardware Acceleration in browser settings)";
      } else {
        compiled = await litert.loadAndCompile(modelBytes, { accelerator: "webgpu" });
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
    compiled = await litert.loadAndCompile(modelBytes, { accelerator: "wasm" });
    accel = "wasm";
  }

  const isFullyAccelerated = accel === "webgpu" && Boolean(compiled.isFullyAccelerated);
  state.model = compiled;
  state.accelerator = accel;
  state.isFullyAccelerated = isFullyAccelerated;
  state.webGpuFallbackReason = webGpuFallbackReason;
  setProgress(false, "", 0, 0);
  setPill(
    ui.enginePill,
    ui.engineStatus,
    accel === "webgpu" ? (isFullyAccelerated ? "WebGPU" : "WebGPU (Hybrid)") : "WASM CPU",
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
    if (TONGUE_INDICES.has(i)) {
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
  const copy = Array.from(arr).filter(Number.isFinite);
  if (copy.length === 0) {
    return Infinity;
  }
  copy.sort((a, b) => a - b);
  return copy[copy.length >> 1];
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

async function runGlrOnRoi(source, roi) {
  const rgb = extractRoiRgb(source, roi);
  const { Tensor } = state.litert;
  const inputTensor = new Tensor(rgb, [1, ROI_SIZE, ROI_SIZE, 3]);
  let outputs = null;

  try {
    outputs = await state.model.run({ image: inputTensor });

    const lmTensor = outputs.landmarks_pixel;
    const varTensor = outputs.landmarks_variances;
    if (!lmTensor || !varTensor) {
      throw new Error("GLR-Small output missing landmarks_pixel or landmarks_variances.");
    }

    const lmCpu = lmTensor.accelerator === "wasm" ? lmTensor : await lmTensor.moveTo("wasm");
    const varCpu = varTensor.accelerator === "wasm" ? varTensor : await varTensor.moveTo("wasm");
    try {
      const lmRaw = lmCpu.toTypedArray();
      const varRaw = varCpu.toTypedArray();

      const coords = new Float32Array(LANDMARK_COUNT * 2);
      const sigmas = new Float32Array(LANDMARK_COUNT);
      const scale = roi.size / ROI_SIZE;

      for (let i = 0; i < LANDMARK_COUNT; i++) {
        coords[i * 2] = roi.x + lmRaw[i * 2] * scale;
        coords[i * 2 + 1] = roi.y + lmRaw[i * 2 + 1] * scale;
        const variance = varRaw[i];
        const sigmaRoi = Number.isFinite(variance) && variance > 0 ? Math.sqrt(variance) / ROI_SIZE : 0.25;
        sigmas[i] = sigmaRoi;
      }

      return {
        coords,
        sigmas,
        medianSigma: medianOf(sigmas),
        box: computeBoundingBox(coords),
      };
    } finally {
      if (lmCpu !== lmTensor) lmCpu.delete();
      if (varCpu !== varTensor) varCpu.delete();
    }
  } finally {
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        if (tensor && !tensor.deleted) {
          tensor.delete();
        }
      }
    }
    if (!inputTensor.deleted) {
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
    return null;
  }

  return {
    result: lastResult,
    roi: roiFromBox(lastResult.box, ROI_EXPANSION),
  };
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

function drawOverlay(coords, box, imgW, imgH) {
  if (!overlayCtx || !ui.previewToggle.checked || !ui.overlayToggle.checked) {
    return;
  }
  const canvas = ui.overlayCanvas;
  if (canvas.width !== imgW || canvas.height !== imgH) {
    canvas.width = imgW;
    canvas.height = imgH;
  }
  overlayCtx.clearRect(0, 0, canvas.width, canvas.height);

  if (box) {
    overlayCtx.strokeStyle = "rgba(88, 166, 255, 0.45)";
    overlayCtx.lineWidth = 1.5;
    overlayCtx.strokeRect(box.minX, box.minY, box.w, box.h);
  }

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

function updateReadout(locked, result, nowMs) {
  if (nowMs - state.lastReadoutUpdateMs < 50) {
    return;
  }
  state.lastReadoutUpdateMs = nowMs;

  if (!locked || !result) {
    setPill(ui.facePill, ui.faceStatus, "Searching", "warn");
    ui.bars.confidence.style.width = "0%";
    ui.vals.confidence.textContent = "0%";
    ui.roiReadout.textContent = "roi: searching for face…";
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

  ui.packetStats.textContent = `sent: ${state.framesSent} · skipped: ${state.framesSkipped} · payload: ${state.lastPayloadBytes} B`;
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
  for (const key of Object.keys(ui.bars)) {
    ui.bars[key].style.width = "0%";
  }
  ui.vals.confidence.textContent = "0%";
  ui.vals.jawOpen.textContent = "0.00";
  ui.vals.blinkL.textContent = "0.00";
  ui.vals.blinkR.textContent = "0.00";
  ui.vals.smile.textContent = "0.00";
  ui.roiReadout.textContent = "roi: searching…";
  ui.packetStats.textContent = `sent: ${state.framesSent} · skipped: ${state.framesSkipped} · payload: ${state.lastPayloadBytes} B`;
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

function sendPacket(jsonPayload) {
  const ws = state.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    return;
  }
  if (ws.bufferedAmount > MAX_BUFFERED_BYTES) {
    state.framesSkipped += 1;
    return;
  }
  try {
    ws.send(jsonPayload);
    state.framesSent += 1;
    state.lastPayloadBytes = jsonPayload.length;
  } catch {
    state.framesSkipped += 1;
  }
}

async function processFrame(runToken) {
  if (!state.isTracking || runToken !== state.activeRunToken || state.inferenceInFlight) {
    return;
  }
  const video = ui.video;
  if (video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return;
  }
  if (video.currentTime === state.lastVideoCurrentTime) {
    return;
  }
  state.lastVideoCurrentTime = video.currentTime;
  state.inferenceInFlight = true;

  const w = video.videoWidth;
  const h = video.videoHeight;
  const nowPerf = performance.now();

  try {
    if (!state.currentRoi) {
      const acquired = await acquireFaceOnSource(video, w, h);
      if (!state.isTracking || runToken !== state.activeRunToken) {
        return;
      }
      if (!acquired) {
        updateReadout(false, null, nowPerf);
        return;
      }
      state.currentRoi = acquired.roi;
      state.consecutiveLostFrames = 0;
      const json = buildProtocolPacket(acquired.result.coords, acquired.result.sigmas, w, h, Date.now());
      sendPacket(json);
      drawOverlay(acquired.result.coords, acquired.result.box, w, h);
      updateFps(nowPerf);
      updateReadout(true, acquired.result, nowPerf);
      return;
    }

    const res = await runGlrOnRoi(video, state.currentRoi);
    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }

    if (!res.box || res.box.w < 24 || res.box.h < 24 || res.medianSigma > MAX_SIGMA_LOST) {
      state.consecutiveLostFrames += 1;
      if (state.consecutiveLostFrames >= LOST_FRAMES_BEFORE_REACQUIRE) {
        state.currentRoi = null;
        state.consecutiveLostFrames = 0;
      }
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

    const json = buildProtocolPacket(res.coords, res.sigmas, w, h, Date.now());
    sendPacket(json);
    drawOverlay(res.coords, res.box, w, h);
    updateFps(nowPerf);
    updateReadout(true, res, nowPerf);
  } catch (err) {
    console.error("GLR-Small frame error:", err);
  } finally {
    state.inferenceInFlight = false;
  }
}

function startBackgroundTicker(runToken) {
  stopBackgroundTicker();
  try {
    const workerCode = "let t=setInterval(()=>postMessage(0),33);onmessage=()=>clearInterval(t);";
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
    // Optional fallback; foreground rAF loop continues normally.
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

function scheduleRaf(runToken) {
  const tick = () => {
    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }
    void processFrame(runToken);
    state.rafId = window.requestAnimationFrame(tick);
  };
  state.rafId = window.requestAnimationFrame(tick);
}

async function startCamera(deviceId) {
  setPill(ui.camPill, ui.camStatus, "Requesting…", "info");
  const constraints = {
    audio: false,
    video: {
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 30, max: 60 },
    },
  };
  if (deviceId) {
    constraints.video.deviceId = { exact: deviceId };
  }
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  ui.video.srcObject = stream;
  await ui.video.play();
  state.mediaStream = stream;
  await enumerateCameras(deviceId || stream.getVideoTracks()[0]?.getSettings?.().deviceId);
  setPill(ui.camPill, ui.camStatus, "Active", "ok");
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

  try {
    connectWebSocket(runToken);
    await Promise.all([
      initGlrModel(),
      startCamera(ui.cameraSelect.value),
    ]);
    if (!state.isTracking || runToken !== state.activeRunToken) {
      return;
    }
    showBanner(
      state.accelerator === "webgpu"
        ? state.isFullyAccelerated
          ? "Tracking live with Google GNM GLR-Small on WebGPU."
          : "Tracking live with Google GNM GLR-Small on WebGPU (hybrid GPU + WASM)."
        : `Tracking live with Google GNM GLR-Small on WASM CPU (${state.webGpuFallbackReason || "WebGPU unavailable"}).`,
      state.accelerator === "webgpu" ? "ok" : "warn"
    );
    scheduleRaf(runToken);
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
  if (state.rafId !== null) {
    window.cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  stopBackgroundTicker();
  closeWebSocket();
  stopCamera();
  setProgress(false, "", 0, 0);
  ui.startBtn.disabled = false;
  ui.stopBtn.disabled = true;
  ui.cameraSelect.disabled = false;
  resetReadout();
}

async function clearCachedModel() {
  try {
    if (typeof caches !== "undefined") {
      await caches.delete(MODEL_CACHE_NAME);
    }
    if (state.model && !state.model.deleted) {
      state.model.delete();
    }
    state.model = null;
    state.isFullyAccelerated = false;
    state.webGpuFallbackReason = "";
    setPill(ui.enginePill, ui.engineStatus, "Not loaded", "idle");
    showBanner("Cleared cached GLR-Small model. It will re-download next time you click Start Tracking.", "info");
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
  ui.refreshCamerasBtn.addEventListener("click", () => void enumerateCameras());
  ui.startBtn.addEventListener("click", () => void startTracking());
  ui.stopBtn.addEventListener("click", () => stopTracking());
  ui.clearCacheBtn.addEventListener("click", () => void clearCachedModel());
  ui.popOutBtn.addEventListener("click", () => {
    window.open(window.location.href, "xivfacecap-tracker", "popup=yes,width=980,height=720");
  });

  window.addEventListener("beforeunload", () => stopTracking());
  void enumerateCameras();

  // Expose minimal self-test hook for automated headless verification without leaking camera streams.
  window.__xivFaceCapTest = {
    initModel: initGlrModel,
    acquireOnImage: (img) => acquireFaceOnSource(img, img.naturalWidth, img.naturalHeight),
    buildPacket: buildProtocolPacket,
    getState: () => ({
      accelerator: state.accelerator,
      isFullyAccelerated: state.isFullyAccelerated,
      webGpuFallbackReason: state.webGpuFallbackReason,
      previewDefaultOn: ui.previewToggle.checked,
      landmarkCount: LANDMARK_COUNT,
    }),
  };
}

initUi();
