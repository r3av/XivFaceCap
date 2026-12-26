#!/usr/bin/env python3
"""Reproducible exporter for MediaPipe Face Landmarker ONNX models (XivFaceCap models-v2).

Downloads Google's official Apache-2.0 `face_landmarker.task` bundle, extracts the three
embedded TFLite models, converts them to ONNX via `tf2onnx` (opset 15, native NHWC layout),
validates each ONNX graph and runs an ONNX Runtime CPU smoke test, and emits
`models-manifest.json` with exact byte sizes, SHA-256 hashes, and tensor metadata.

Requirements:
    pip install tf2onnx onnx onnxruntime tensorflow-cpu flatbuffers numpy pillow

Usage:
    python3 scripts/export-mediapipe-onnx.py --output-dir ./out/models-v2
    python3 scripts/export-mediapipe-onnx.py --output-dir ./out/models-v2 --verify-image /path/to/face.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
RELEASE_TAG = "models-v2"
RELEASE_BASE_URL = (
    f"https://github.com/r3av/XivFaceCap/releases/download/{RELEASE_TAG}"
)
DEFAULT_OPSET = 15

# Exact 146-landmark subset expected by MediaPipe's face_blendshapes.tflite
MP_BLENDSHAPE_SUBSET = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54,
    55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95,
    103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152,
    153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178,
    181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282,
    283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
    317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374,
    375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397,
    398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474,
    475, 476, 477,
]


@dataclass(frozen=True)
class ModelSpec:
    tflite_name: str
    onnx_name: str
    description: str


MODEL_SPECS = [
    ModelSpec(
        tflite_name="face_detector.tflite",
        onnx_name="face_detector.onnx",
        description="BlazeFace short-range 128x128 SSD face detector (896 anchors, NHWC float32 [-1, 1]).",
    ),
    ModelSpec(
        tflite_name="face_landmarks_detector.tflite",
        onnx_name="face_landmarks.onnx",
        description="MediaPipe 478-point 3D face + iris landmarker (256x256 NHWC float32 [0, 1]).",
    ),
    ModelSpec(
        tflite_name="face_blendshapes.tflite",
        onnx_name="face_blendshapes.onnx",
        description="MediaPipe 52-category blendshapes MLP from 146 2D face landmarks ([1, 146, 2] float32).",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_task(dest: Path) -> None:
    print(f"Downloading {TASK_URL} -> {dest}")
    req = urllib.request.Request(TASK_URL, headers={"User-Agent": "XivFaceCap-ModelExporter/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def extract_tflites(task_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(task_path, "r") as zf:
        members = set(zf.namelist())
        for spec in MODEL_SPECS:
            if spec.tflite_name not in members:
                raise RuntimeError(
                    f"Expected {spec.tflite_name} inside {task_path}, found: {sorted(members)}"
                )
            zf.extract(spec.tflite_name, extract_dir)


def convert_tflite_to_onnx(tflite_path: Path, onnx_path: Path, opset: int) -> None:
    import os

    cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--tflite",
        str(tflite_path),
        "--output",
        str(onnx_path),
        "--opset",
        str(opset),
    ]
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    print(f"Converting {tflite_path.name} -> {onnx_path.name} (opset {opset})")
    subprocess.run(cmd, check=True, env=env)


def inspect_onnx(onnx_path: Path) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _serialize_tensors(tensors: list[Any]) -> list[dict[str, Any]]:
        result = []
        for t in tensors:
            result.append(
                {
                    "name": t.name,
                    "shape": [d if isinstance(d, int) else str(d) for d in t.shape],
                    "dtype": t.type,
                }
            )
        return result

    return {
        "irVersion": int(model.ir_version),
        "opsets": [{"domain": o.domain, "version": int(o.version)} for o in model.opset_import],
        "inputs": _serialize_tensors(sess.get_inputs()),
        "outputs": _serialize_tensors(sess.get_outputs()),
    }


def _generate_blazeface_anchors() -> Any:
    import numpy as np

    anchors = []
    for stride, count in ((8, 2), (16, 6)):
        grid = 128 // stride
        for y in range(grid):
            for x in range(grid):
                cx = (x + 0.5) / grid
                cy = (y + 0.5) / grid
                for _ in range(count):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


def verify_end_to_end(
    output_dir: Path,
    image_path: Path,
    threads: int,
    runs: int,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1

    det_sess = ort.InferenceSession(
        str(output_dir / "face_detector.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    lm_sess = ort.InferenceSession(
        str(output_dir / "face_landmarks.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    bs_sess = ort.InferenceSession(
        str(output_dir / "face_blendshapes.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    # 1. BlazeFace short-range detector (letterboxed 128x128 RGB in [-1, 1])
    scale = 128.0 / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (128, 128), (0, 0, 0))
    pad_x, pad_y = (128 - nw) // 2, (128 - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    det_in = (np.asarray(canvas, dtype=np.float32) / 127.5 - 1.0)[None, ...]

    det_in_name = det_sess.get_inputs()[0].name
    regs, logits = det_sess.run(None, {det_in_name: det_in})
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0, :, 0], -80.0, 80.0)))
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    if best_prob < 0.5:
        raise RuntimeError(f"Face detector failed on {image_path}: max prob={best_prob:.4f}")

    anchors = _generate_blazeface_anchors()
    ax, ay = anchors[best_idx]
    dx, dy, bw, bh = regs[0, best_idx, 0:4] / 128.0
    cx = ((ax + dx) * 128.0 - pad_x) / scale
    cy = ((ay + dy) * 128.0 - pad_y) / scale
    bw_px = bw * 128.0 / scale
    bh_px = bh * 128.0 / scale
    roi_size = max(bw_px, bh_px) * 1.5

    # 2. Face landmarks (256x256 RGB in [0, 1])
    half = roi_size * 0.5
    crop = img.crop((cx - half, cy - half, cx + half, cy + half)).resize(
        (256, 256), Image.Resampling.BILINEAR
    )
    lm_in = (np.asarray(crop, dtype=np.float32) / 255.0)[None, ...]
    lm_in_name = lm_sess.get_inputs()[0].name
    lm_outs = lm_sess.run(None, {lm_in_name: lm_in})
    lms = lm_outs[0].reshape(478, 3)
    if not np.all(np.isfinite(lms)):
        raise RuntimeError("Non-finite landmark coordinates returned by face_landmarks.onnx")
    face_flag_logit = float(lm_outs[1].reshape(-1)[0])
    face_flag_prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, face_flag_logit))))
    if face_flag_prob < 0.5:
        raise RuntimeError(f"Face landmark confidence too low: prob={face_flag_prob:.4f}")

    # 3. Blendshapes (146 2D landmarks)
    bs_in = lms[MP_BLENDSHAPE_SUBSET, :2][None, ...].astype(np.float32)
    bs_in_name = bs_sess.get_inputs()[0].name
    bs = bs_sess.run(None, {bs_in_name: bs_in})[0]
    if bs.shape != (52,) or not np.all(np.isfinite(bs)):
        raise RuntimeError(f"Unexpected blendshapes output: shape={bs.shape}")

    def _bench(sess: Any, in_name: str, arr: Any) -> float:
        for _ in range(10):
            sess.run(None, {in_name: arr})
        t0 = time.perf_counter()
        for _ in range(runs):
            sess.run(None, {in_name: arr})
        return (time.perf_counter() - t0) * 1000.0 / runs

    det_ms = _bench(det_sess, det_in_name, det_in)
    lm_ms = _bench(lm_sess, lm_in_name, lm_in)
    bs_ms = _bench(bs_sess, bs_in_name, bs_in)

    summary = {
        "image": str(image_path.name),
        "imageSize": [w, h],
        "threads": threads,
        "runs": runs,
        "detectorConfidence": round(best_prob, 4),
        "landmarkPresenceConfidence": round(face_flag_prob, 4),
        "blendshapeRange": [round(float(bs.min()), 4), round(float(bs.max()), 4)],
        "latencyMs": {
            "face_detector.onnx": round(det_ms, 2),
            "face_landmarks.onnx": round(lm_ms, 2),
            "face_blendshapes.onnx": round(bs_ms, 2),
            "steadyStateTotal": round(lm_ms + bs_ms, 2),
        },
    }
    print("End-to-end ORT verification passed:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MediaPipe face_landmarker.task to ONNX.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models-v2"),
        help="Directory where converted .onnx files and models-manifest.json will be written.",
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        default=None,
        help="Optional path to an already-downloaded face_landmarker.task file.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"Target ONNX opset version (default: {DEFAULT_OPSET}).",
    )
    parser.add_argument(
        "--verify-image",
        type=Path,
        default=None,
        help="Optional portrait image path for end-to-end ORT verification and latency benchmark.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Intra-op CPU threads for ORT benchmark (default: 4).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=50,
        help="Timed iterations per model for ORT benchmark (default: 50).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xivfacecap_mp_") as tmp:
        tmp_dir = Path(tmp)
        task_path = args.task_file if args.task_file else tmp_dir / "face_landmarker.task"
        if not args.task_file:
            download_task(task_path)
        elif not task_path.is_file():
            raise FileNotFoundError(f"Task file not found: {task_path}")

        task_sha256 = sha256_file(task_path)
        task_bytes = task_path.stat().st_size

        extract_dir = tmp_dir / "extracted"
        extract_tflites(task_path, extract_dir)

        models_manifest: list[dict[str, Any]] = []
        for spec in MODEL_SPECS:
            tflite_path = extract_dir / spec.tflite_name
            onnx_path = args.output_dir / spec.onnx_name
            convert_tflite_to_onnx(tflite_path, onnx_path, args.opset)
            meta = inspect_onnx(onnx_path)
            models_manifest.append(
                {
                    "filename": spec.onnx_name,
                    "sourceTflite": spec.tflite_name,
                    "description": spec.description,
                    "bytes": onnx_path.stat().st_size,
                    "sha256": sha256_file(onnx_path),
                    "downloadUrl": f"{RELEASE_BASE_URL}/{spec.onnx_name}",
                    **meta,
                }
            )

        verification = None
        if args.verify_image is not None:
            verification = verify_end_to_end(
                args.output_dir, args.verify_image, args.threads, args.runs
            )

        manifest = {
            "schemaVersion": 1,
            "releaseTag": RELEASE_TAG,
            "license": "Apache-2.0",
            "source": {
                "url": TASK_URL,
                "filename": "face_landmarker.task",
                "bytes": task_bytes,
                "sha256": task_sha256,
            },
            "opset": args.opset,
            "models": models_manifest,
        }
        if verification is not None:
            manifest["verification"] = verification

        manifest_path = args.output_dir / "models-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
