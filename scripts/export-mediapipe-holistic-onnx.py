#!/usr/bin/env python3
"""Reproducible exporter for MediaPipe Holistic Pose & Hand-ROI Refinement ONNX models (XivFaceCap models-v2-holistic).

Downloads Google's official Apache-2.0 `holistic_landmarker.task` bundle (verifying its pinned
SHA-256 checksum), extracts `pose_detector.tflite`, `pose_landmarks_detector.tflite`, and
`hand_roi_refinement.tflite` (preserving our existing 256x256 FaceMesh V2 and models-v2-hands
untouched), converts all three to ONNX via `tf2onnx` (opset 15, native NHWC layout), validates
each ONNX graph and runs an ONNX Runtime CPU smoke test verifying expected output tensor sizes,
and emits `holistic-models-manifest.json` with exact byte sizes, SHA-256 hashes, and tensor metadata.

Requirements:
    pip install tf2onnx onnx onnxruntime tensorflow-cpu flatbuffers numpy pillow

Usage:
    python3 scripts/export-mediapipe-holistic-onnx.py --output-dir ./out/models-v2-holistic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)
EXPECTED_TASK_SHA256 = (
    "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
)
EXPECTED_TASK_BYTES = 13_683_609
RELEASE_TAG = "models-v2-holistic"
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
        tflite_name="pose_detector.tflite",
        onnx_name="pose_detector.onnx",
        description="MediaPipe BlazePose detector 224x224 SSD (2254 anchors, NHWC float32 [-1, 1]).",
    ),
    ModelSpec(
        tflite_name="pose_landmarks_detector.tflite",
        onnx_name="pose_landmarks.onnx",
        description="MediaPipe 39-point (33 body + 6 aux) pose landmarker + world landmarks + heatmap (256x256 NHWC float32 [0, 1]).",
    ),
    ModelSpec(
        tflite_name="hand_roi_refinement.tflite",
        onnx_name="hand_roi_refinement.onnx",
        description="MediaPipe Holistic hand ROI refinement/recrop model (256x256 NHWC float32 [0, 1]).",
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
        TASK_URL, headers={"User-Agent": "XivFaceCap-HolisticModelExporter/2.2"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp, dest.open("wb") as out:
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


def _element_count(shape: tuple[int, ...] | list[int]) -> int:
    return math.prod(int(d) for d in shape)


def smoke_test_ort(output_dir: Path, threads: int) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1

    det_sess = ort.InferenceSession(
        str(output_dir / "pose_detector.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    lm_sess = ort.InferenceSession(
        str(output_dir / "pose_landmarks.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    recrop_sess = ort.InferenceSession(
        str(output_dir / "hand_roi_refinement.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    det_in_name = det_sess.get_inputs()[0].name
    lm_in_name = lm_sess.get_inputs()[0].name
    recrop_in_name = recrop_sess.get_inputs()[0].name

    det_in = np.zeros((1, 224, 224, 3), dtype=np.float32)
    lm_in = np.zeros((1, 256, 256, 3), dtype=np.float32)
    recrop_in = np.zeros((1, 256, 256, 3), dtype=np.float32)

    det_outs = det_sess.run(None, {det_in_name: det_in})
    if len(det_outs) != 2 or not all(np.all(np.isfinite(o)) for o in det_outs):
        raise RuntimeError(
            f"pose_detector.onnx smoke test failed: expected 2 finite outputs, got {len(det_outs)}"
        )
    det_sizes = sorted(_element_count(o.shape) for o in det_outs)
    if det_sizes != [2254, 2254 * 12]:
        raise RuntimeError(
            f"pose_detector.onnx unexpected output sizes: {[list(o.shape) for o in det_outs]}"
        )

    lm_outs = lm_sess.run(None, {lm_in_name: lm_in})
    if len(lm_outs) != 5 or not all(np.all(np.isfinite(o)) for o in lm_outs):
        raise RuntimeError(
            f"pose_landmarks.onnx smoke test failed: expected 5 finite outputs, got {len(lm_outs)}"
        )
    lm_sizes = sorted(_element_count(o.shape) for o in lm_outs)
    expected_lm_sizes = sorted([195, 1, 65536, 159744, 117])
    if lm_sizes != expected_lm_sizes:
        raise RuntimeError(
            f"pose_landmarks.onnx unexpected output sizes: {[list(o.shape) for o in lm_outs]}"
        )

    recrop_outs = recrop_sess.run(None, {recrop_in_name: recrop_in})
    if len(recrop_outs) < 1 or not all(np.all(np.isfinite(o)) for o in recrop_outs):
        raise RuntimeError(
            f"hand_roi_refinement.onnx smoke test failed: expected >=1 finite output, got {len(recrop_outs)}"
        )
    recrop_first_size = _element_count(recrop_outs[0].shape)
    if recrop_first_size < 4:
        raise RuntimeError(
            f"hand_roi_refinement.onnx unexpected first output size: {list(recrop_outs[0].shape)}"
        )

    return {
        "poseDetectorOutputShapes": [list(o.shape) for o in det_outs],
        "poseLandmarksOutputShapes": [list(o.shape) for o in lm_outs],
        "handRoiRefinementOutputShapes": [list(o.shape) for o in recrop_outs],
        "dummyOk": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export MediaPipe holistic_landmarker.task pose & recrop models to ONNX."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models-v2-holistic"),
        help="Directory where converted .onnx files and holistic-models-manifest.json will be written.",
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        default=None,
        help="Optional path to an already-downloaded holistic_landmarker.task file.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"Target ONNX opset version (default: {DEFAULT_OPSET}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Intra-op CPU threads for ORT smoke test (default: 2).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xivfacecap_mp_holistic_") as tmp:
        tmp_dir = Path(tmp)
        task_path = (
            args.task_file
            if args.task_file
            else tmp_dir / "holistic_landmarker.task"
        )
        if not args.task_file:
            download_task(task_path)
        elif not task_path.is_file():
            raise FileNotFoundError(f"Task file not found: {task_path}")

        task_sha256 = sha256_file(task_path)
        task_bytes = task_path.stat().st_size
        if task_bytes != EXPECTED_TASK_BYTES or task_sha256.lower() != EXPECTED_TASK_SHA256:
            raise RuntimeError(
                f"Checksum/size mismatch for holistic_landmarker.task: "
                f"expected ({EXPECTED_TASK_BYTES}, {EXPECTED_TASK_SHA256}), "
                f"got ({task_bytes}, {task_sha256})"
            )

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

        smoke = smoke_test_ort(args.output_dir, args.threads)

        manifest: dict[str, Any] = {
            "schemaVersion": 1,
            "releaseTag": RELEASE_TAG,
            "license": "Apache-2.0",
            "source": {
                "url": TASK_URL,
                "filename": "holistic_landmarker.task",
                "bytes": task_bytes,
                "sha256": task_sha256,
            },
            "opset": args.opset,
            "smokeTest": smoke,
            "models": models_manifest,
        }

        manifest_path = args.output_dir / "holistic-models-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
