#!/usr/bin/env python3
"""Reproducible exporter for MediaPipe Hand Landmarker ONNX models (XivFaceCap models-v2-hands).

Downloads Google's official Apache-2.0 `hand_landmarker.task` bundle (verifying its pinned
SHA-256 checksum), extracts `hand_detector.tflite` and `hand_landmarks_detector.tflite`,
verifies embedded `handedness.txt` label ordering, converts both to ONNX via `tf2onnx`
(opset 15, native NHWC layout), validates each ONNX graph and runs an ONNX Runtime CPU smoke
test, and emits `hand-models-manifest.json` with exact byte sizes, SHA-256 hashes, and tensor metadata.

Requirements:
    pip install tf2onnx onnx onnxruntime tensorflow-cpu flatbuffers numpy pillow

Usage:
    python3 scripts/export-mediapipe-hands-onnx.py --output-dir ./out/models-v2-hands
    python3 scripts/export-mediapipe-hands-onnx.py --output-dir ./out/models-v2-hands --verify-image /path/to/hand.jpg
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
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
EXPECTED_TASK_SHA256 = (
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
)
RELEASE_TAG = "models-v2-hands"
RELEASE_BASE_URL = (
    f"https://github.com/r3av/XivFaceCap/releases/download/{RELEASE_TAG}"
)
DEFAULT_OPSET = 15


@dataclass(frozen=True)
class ModelSpec:
    tflite_name: str
    onnx_name: str
    description: str


MODEL_SPECS = [
    ModelSpec(
        tflite_name="hand_detector.tflite",
        onnx_name="hand_detector.onnx",
        description="MediaPipe palm detector 192x192 SSD (2016 anchors, NHWC float32 [0, 1]).",
    ),
    ModelSpec(
        tflite_name="hand_landmarks_detector.tflite",
        onnx_name="hand_landmarks.onnx",
        description="MediaPipe 21-point 3D hand landmarker + world landmarks + handedness (224x224 NHWC float32 [0, 1]).",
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
    req = urllib.request.Request(
        TASK_URL, headers={"User-Agent": "XivFaceCap-HandModelExporter/2.1"}
    )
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


def read_embedded_handedness_labels(tflite_path: Path) -> list[str] | None:
    """Reads optional handedness.txt bundled inside the TFLite metadata zip trailer."""
    try:
        with zipfile.ZipFile(tflite_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("handedness.txt"):
                    raw = zf.read(name).decode("utf-8", errors="replace")
                    labels = [line.strip() for line in raw.splitlines() if line.strip()]
                    return labels
    except zipfile.BadZipFile:
        return None
    return None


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
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    def _serialize_tensors(tensors: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "shape": [d if isinstance(d, int) else str(d) for d in t.shape],
                "dtype": t.type,
            }
            for t in tensors
        ]

    return {
        "irVersion": int(model.ir_version),
        "opsets": [
            {"domain": o.domain, "version": int(o.version)} for o in model.opset_import
        ],
        "inputs": _serialize_tensors(sess.get_inputs()),
        "outputs": _serialize_tensors(sess.get_outputs()),
    }


def _generate_palm_anchors() -> Any:
    import numpy as np

    anchors = []
    for stride, count in ((8, 2), (16, 6)):
        grid = 192 // stride
        for y in range(grid):
            for x in range(grid):
                cx = (x + 0.5) / grid
                cy = (y + 0.5) / grid
                for _ in range(count):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


def smoke_test_ort(output_dir: Path, threads: int) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1

    det_sess = ort.InferenceSession(
        str(output_dir / "hand_detector.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    lm_sess = ort.InferenceSession(
        str(output_dir / "hand_landmarks.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    det_in_name = det_sess.get_inputs()[0].name
    lm_in_name = lm_sess.get_inputs()[0].name

    det_in = np.zeros((1, 192, 192, 3), dtype=np.float32)
    lm_in = np.zeros((1, 224, 224, 3), dtype=np.float32)

    det_outs = det_sess.run(None, {det_in_name: det_in})
    if len(det_outs) < 2 or not all(np.all(np.isfinite(o)) for o in det_outs):
        raise RuntimeError("hand_detector.onnx smoke test failed with invalid outputs")

    lm_outs = lm_sess.run(None, {lm_in_name: lm_in})
    if len(lm_outs) < 4 or not all(np.all(np.isfinite(o)) for o in lm_outs):
        raise RuntimeError("hand_landmarks.onnx smoke test failed with invalid outputs")

    return {
        "detOutputShapes": [list(o.shape) for o in det_outs],
        "landmarkOutputShapes": [list(o.shape) for o in lm_outs],
        "dummyOk": True,
    }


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
        str(output_dir / "hand_detector.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    lm_sess = ort.InferenceSession(
        str(output_dir / "hand_landmarks.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    scale = 192.0 / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (192, 192), (0, 0, 0))
    pad_x, pad_y = (192 - nw) // 2, (192 - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    det_in = (np.asarray(canvas, dtype=np.float32) / 255.0)[None, ...]

    det_in_name = det_sess.get_inputs()[0].name
    regs, logits = det_sess.run(None, {det_in_name: det_in})
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0, :, 0], -100.0, 100.0)))
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])

    anchors = _generate_palm_anchors()
    ax, ay = anchors[best_idx]
    dx, dy, bw, bh = regs[0, best_idx, 0:4] / 192.0
    cx = ((ax + dx) * 192.0 - pad_x) / scale
    cy = ((ay + dy) * 192.0 - pad_y) / scale
    side = max(bw * 192.0 / scale, bh * 192.0 / scale) * 2.6
    half = side * 0.5
    crop = img.crop((cx - half, cy - half, cx + half, cy + half)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    lm_in = (np.asarray(crop, dtype=np.float32) / 255.0)[None, ...]
    lm_in_name = lm_sess.get_inputs()[0].name
    lm_outs = lm_sess.run(None, {lm_in_name: lm_in})
    presence = float(lm_outs[1].reshape(-1)[0])
    handedness = float(lm_outs[2].reshape(-1)[0])

    def _bench(sess: Any, in_name: str, arr: Any) -> float:
        for _ in range(5):
            sess.run(None, {in_name: arr})
        t0 = time.perf_counter()
        for _ in range(runs):
            sess.run(None, {in_name: arr})
        return (time.perf_counter() - t0) * 1000.0 / runs

    det_ms = _bench(det_sess, det_in_name, det_in)
    lm_ms = _bench(lm_sess, lm_in_name, lm_in)

    summary = {
        "image": str(image_path.name),
        "imageSize": [w, h],
        "threads": threads,
        "runs": runs,
        "detectorConfidence": round(best_prob, 4),
        "landmarkPresence": round(presence, 4),
        "handednessScore": round(handedness, 4),
        "latencyMs": {
            "hand_detector.onnx": round(det_ms, 2),
            "hand_landmarks.onnx": round(lm_ms, 2),
        },
    }
    print("End-to-end ORT hand verification passed:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export MediaPipe hand_landmarker.task to ONNX."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models-v2-hands"),
        help="Directory where converted .onnx files and hand-models-manifest.json will be written.",
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        default=None,
        help="Optional path to an already-downloaded hand_landmarker.task file.",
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
        help="Optional hand image path for end-to-end ORT verification and latency benchmark.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Intra-op CPU threads for ORT benchmark (default: 2).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Timed iterations per model for ORT benchmark (default: 30).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xivfacecap_mp_hands_") as tmp:
        tmp_dir = Path(tmp)
        task_path = args.task_file if args.task_file else tmp_dir / "hand_landmarker.task"
        if not args.task_file:
            download_task(task_path)
        elif not task_path.is_file():
            raise FileNotFoundError(f"Task file not found: {task_path}")

        task_sha256 = sha256_file(task_path)
        task_bytes = task_path.stat().st_size
        if task_sha256.lower() != EXPECTED_TASK_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch for hand_landmarker.task: "
                f"expected {EXPECTED_TASK_SHA256}, got {task_sha256}"
            )

        extract_dir = tmp_dir / "extracted"
        extract_tflites(task_path, extract_dir)

        handedness_labels = read_embedded_handedness_labels(
            extract_dir / "hand_landmarks_detector.tflite"
        )
        print(f"Embedded handedness.txt labels: {handedness_labels}")
        if handedness_labels is not None and handedness_labels != ["Left", "Right"]:
            print(
                f"WARNING: Unexpected handedness.txt ordering: {handedness_labels}",
                file=sys.stderr,
            )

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

        smoke = smoke_test_ort(args.output_dir, args.threads)
        verification = None
        if args.verify_image is not None:
            verification = verify_end_to_end(
                args.output_dir, args.verify_image, args.threads, args.runs
            )

        manifest: dict[str, Any] = {
            "schemaVersion": 1,
            "releaseTag": RELEASE_TAG,
            "license": "Apache-2.0",
            "handednessLabels": handedness_labels,
            "source": {
                "url": TASK_URL,
                "filename": "hand_landmarker.task",
                "bytes": task_bytes,
                "sha256": task_sha256,
            },
            "opset": args.opset,
            "smokeTest": smoke,
            "models": models_manifest,
        }
        if verification is not None:
            manifest["verification"] = verification

        manifest_path = args.output_dir / "hand-models-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
