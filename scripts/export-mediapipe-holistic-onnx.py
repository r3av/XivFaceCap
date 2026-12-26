#!/usr/bin/env python3
"""Reproducible exporter for MediaPipe Holistic Pose & Hand-ROI Refinement ONNX models (XivFaceCap models-v2-holistic).

Downloads Google's official Apache-2.0 `holistic_landmarker.task` bundle (verifying its pinned
SHA-256 checksum), extracts `pose_detector.tflite`, `pose_landmarks_detector.tflite`, and
`hand_roi_refinement.tflite` (preserving our existing 256x256 FaceMesh V2 and models-v2-hands
untouched), folds any TFLite sparse `DENSIFY` ops via TFLite's CPU reference interpreter,
converts all three to ONNX via `tf2onnx` (opset 15, native NHWC layout), verifies ONNX graph
integrity, checks TFLite-vs-ORT numerical parity, and emits `holistic-models-manifest.json`
with exact byte sizes, SHA-256 hashes, parity errors, and tensor metadata.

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
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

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
PARITY_UNIT_MAX_ABS_TOL = 2e-2
PARITY_LARGE_REL_MAX_TOL = 2e-2
PARITY_LARGE_MAX_ABS_TOL = 0.5
PARITY_LARGE_MEAN_ABS_TOL = 0.05
PARITY_SEG_REL_MAX_TOL = 5e-2
PARITY_SEG_MEAN_ABS_TOL = 0.25


@dataclass(frozen=True)
class ModelSpec:
    tflite_name: str
    onnx_name: str
    description: str
    parity_low: float
    parity_high: float


MODEL_SPECS = [
    ModelSpec(
        tflite_name="pose_detector.tflite",
        onnx_name="pose_detector.onnx",
        description="MediaPipe BlazePose detector 224x224 SSD (2254 anchors, NHWC float32 [-1, 1]).",
        parity_low=-1.0,
        parity_high=1.0,
    ),
    ModelSpec(
        tflite_name="pose_landmarks_detector.tflite",
        onnx_name="pose_landmarks.onnx",
        description="MediaPipe 39-point (33 body + 6 aux) pose landmarker + world landmarks + heatmap (256x256 NHWC float32 [0, 1]).",
        parity_low=0.0,
        parity_high=1.0,
    ),
    ModelSpec(
        tflite_name="hand_roi_refinement.tflite",
        onnx_name="hand_roi_refinement.onnx",
        description="MediaPipe Holistic hand ROI refinement/recrop model (256x256 NHWC float32 [0, 1]).",
        parity_low=0.0,
        parity_high=1.0,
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


def _find_densify_ops(tflite_path: Path) -> list[tuple[int, int]]:
    from tf2onnx import tflite_utils

    tflite_graphs, opcodes_map, _, _ = tflite_utils.read_tflite_model(str(tflite_path))
    main_graph = tflite_graphs[-1]
    densify_ops: list[tuple[int, int]] = []
    for i in range(main_graph.OperatorsLength()):
        op = main_graph.Operators(i)
        if opcodes_map.get(op.OpcodeIndex()) == "DENSIFY":
            densify_ops.append((op.Inputs(0), op.Outputs(0)))
    return densify_ops


def _evaluate_densify_outputs(
    tflite_path: Path, densify_ops: list[tuple[int, int]]
) -> dict[int, Any]:
    import numpy as np
    import tensorflow as tf

    resolver_type = getattr(
        tf.lite.experimental.OpResolverType,
        "BUILTIN_WITHOUT_DEFAULT_DELEGATES",
        tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=resolver_type,
        experimental_preserve_all_tensors=True,
    )
    interpreter.allocate_tensors()
    for inp in interpreter.get_input_details():
        interpreter.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=inp["dtype"]))
    interpreter.invoke()

    dense_by_out_idx: dict[int, Any] = {}
    for _, out_idx in densify_ops:
        dense_by_out_idx[out_idx] = interpreter.get_tensor(out_idx).copy()

    if not any(np.any(arr != 0) for arr in dense_by_out_idx.values()):
        raise RuntimeError(
            f"All {len(dense_by_out_idx)} DENSIFY outputs in {tflite_path.name} evaluated to zeros."
        )
    print(
        f"Evaluated {len(dense_by_out_idx)} DENSIFY ops in {tflite_path.name} via TFLite CPU interpreter."
    )
    return dense_by_out_idx


def convert_tflite_to_onnx(tflite_path: Path, onnx_path: Path, opset: int) -> None:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    import tensorflow as tf
    from tf2onnx import convert as tf2onnx_convert
    from tf2onnx import tflite_utils

    print(f"Converting {tflite_path.name} -> {onnx_path.name} (opset {opset})")
    densify_ops = _find_densify_ops(tflite_path)
    if not densify_ops:
        tf2onnx_convert.from_tflite(
            str(tflite_path), opset=opset, output_path=str(onnx_path)
        )
        return

    dense_by_out_idx = _evaluate_densify_outputs(tflite_path, densify_ops)
    orig_parse_tflite_graph = tflite_utils.parse_tflite_graph
    orig_make_ndarray = tflite_utils.tensor_util.MakeNdarray

    def _safe_make_ndarray(tensor_proto: Any) -> Any:
        try:
            return orig_make_ndarray(tensor_proto)
        except ValueError:
            shape = [int(d.size) for d in tensor_proto.tensor_shape.dim]
            dtype = tf.as_dtype(tensor_proto.dtype).as_numpy_dtype
            return np.zeros(shape, dtype=dtype)

    def _densifying_parse_tflite_graph(
        tflite_g: Any,
        opcodes_map: Any,
        model: Any,
        prefix: str = "",
        tensor_shapes_from_interpreter: Any = None,
    ) -> Any:
        tflite_utils.tensor_util.MakeNdarray = _safe_make_ndarray
        try:
            (
                onnx_nodes,
                op_cnt,
                attr_cnt,
                output_shapes,
                dtypes,
                inputs,
                outputs,
                graph_name,
            ) = orig_parse_tflite_graph(
                tflite_g,
                opcodes_map,
                model,
                prefix,
                tensor_shapes_from_interpreter,
            )
        finally:
            tflite_utils.tensor_util.MakeNdarray = orig_make_ndarray

        if prefix:
            return (
                onnx_nodes,
                op_cnt,
                attr_cnt,
                output_shapes,
                dtypes,
                inputs,
                outputs,
                graph_name,
            )

        dense_by_out_name: dict[str, Any] = {}
        for out_idx, arr in dense_by_out_idx.items():
            out_name = tflite_g.Tensors(out_idx).Name().decode()
            dense_by_out_name[out_name] = arr

        densify_input_names: set[str] = set()
        rewritten_nodes = []
        replaced = 0

        for node in onnx_nodes:
            if node.op_type == "TFL_DENSIFY":
                out_name = node.output[0]
                if out_name not in dense_by_out_name:
                    raise RuntimeError(
                        f"Missing precomputed dense buffer for TFL_DENSIFY output '{out_name}'."
                    )
                if node.input:
                    densify_input_names.add(node.input[0])
                dense_arr = dense_by_out_name[out_name]
                expected_dtype = helper.tensor_dtype_to_np_dtype(dtypes[out_name])
                if dense_arr.dtype != expected_dtype:
                    dense_arr = dense_arr.astype(expected_dtype)
                onnx_tensor = numpy_helper.from_array(dense_arr, name=out_name)
                rewritten_nodes.append(
                    helper.make_node(
                        "Const", [], outputs=[out_name], name=out_name, value=onnx_tensor
                    )
                )
                replaced += 1
            else:
                rewritten_nodes.append(node)

        consumed_inputs: set[str] = set()
        for node in rewritten_nodes:
            for inp_name in node.input:
                consumed_inputs.add(inp_name)

        final_nodes = [
            node
            for node in rewritten_nodes
            if not (
                node.op_type == "Const"
                and node.output
                and node.output[0] in densify_input_names
                and node.output[0] not in consumed_inputs
            )
        ]

        if "TFL_DENSIFY" in op_cnt:
            op_cnt["TFL_DENSIFY"] = 0
        print(
            f"Folded {replaced} TFL_DENSIFY node(s) into dense Const tensors for {tflite_path.name}."
        )
        return (
            final_nodes,
            op_cnt,
            attr_cnt,
            output_shapes,
            dtypes,
            inputs,
            outputs,
            graph_name,
        )

    tflite_utils.parse_tflite_graph = _densifying_parse_tflite_graph
    try:
        tf2onnx_convert.from_tflite(
            str(tflite_path), opset=opset, output_path=str(onnx_path)
        )
    finally:
        tflite_utils.parse_tflite_graph = orig_parse_tflite_graph
        tflite_utils.tensor_util.MakeNdarray = orig_make_ndarray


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


def verify_tflite_onnx_parity(
    tflite_path: Path, onnx_path: Path, low: float, high: float, threads: int
) -> tuple[float, list[dict[str, Any]]]:
    import numpy as np
    import onnxruntime as ort
    import tensorflow as tf

    resolver_type = getattr(
        tf.lite.experimental.OpResolverType,
        "BUILTIN_WITHOUT_DEFAULT_DELEGATES",
        tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=resolver_type,
    )
    interpreter.allocate_tensors()
    tfl_inputs = interpreter.get_input_details()
    tfl_outputs = interpreter.get_output_details()

    rng = np.random.default_rng(42)
    sample_shape = tuple(int(d) for d in tfl_inputs[0]["shape"])
    sample_in = rng.uniform(low, high, size=sample_shape).astype(tfl_inputs[0]["dtype"])

    interpreter.set_tensor(tfl_inputs[0]["index"], sample_in)
    interpreter.invoke()
    tfl_by_size: dict[int, Any] = {}
    tfl_list: list[Any] = []
    has_unique_sizes = True
    for out_detail in tfl_outputs:
        arr = interpreter.get_tensor(out_detail["index"]).astype(np.float32)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite TFLite parity output in {tflite_path.name}")
        tfl_list.append(arr)
        size = _element_count(arr.shape)
        if size in tfl_by_size:
            has_unique_sizes = False
        else:
            tfl_by_size[size] = arr

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    ort_in_name = sess.get_inputs()[0].name
    ort_out_names = [o.name for o in sess.get_outputs()]
    ort_outs = sess.run(None, {ort_in_name: sample_in})

    if len(ort_outs) != len(tfl_list):
        raise RuntimeError(
            f"Output count mismatch for {onnx_path.name}: tflite={len(tfl_list)}, onnx={len(ort_outs)}"
        )

    overall_max_abs_diff = 0.0
    per_output_stats: list[dict[str, Any]] = []
    failures: list[str] = []

    print(f"Parity check {onnx_path.name}:")
    for idx, (ort_name, ort_arr) in enumerate(zip(ort_out_names, ort_outs)):
        ort_f32 = np.asarray(ort_arr, dtype=np.float32)
        if not np.all(np.isfinite(ort_f32)):
            raise RuntimeError(
                f"Non-finite ORT parity output '{ort_name}' in {onnx_path.name}"
            )
        size = _element_count(ort_f32.shape)
        if has_unique_sizes:
            if size not in tfl_by_size:
                raise RuntimeError(
                    f"Unexpected ORT output size {size} (shape {list(ort_f32.shape)}) in {onnx_path.name}"
                )
            tfl_f32 = tfl_by_size[size]
        else:
            tfl_f32 = tfl_list[idx]
            if _element_count(tfl_f32.shape) != size:
                raise RuntimeError(
                    f"Positional output size mismatch at index {idx} in {onnx_path.name}: "
                    f"tflite={list(tfl_f32.shape)}, onnx={list(ort_f32.shape)}"
                )

        tfl_flat = tfl_f32.reshape(-1)
        ort_flat = ort_f32.reshape(-1)
        tfl_min = float(np.min(tfl_flat))
        tfl_max = float(np.max(tfl_flat))
        span = tfl_max - tfl_min
        abs_diff = np.abs(tfl_flat - ort_flat)
        max_abs_diff = float(np.max(abs_diff))
        mean_abs_diff = float(np.mean(abs_diff))
        rel_max_diff = max_abs_diff / max(span, 1.0)
        if max_abs_diff > overall_max_abs_diff:
            overall_max_abs_diff = max_abs_diff

        stat = {
            "name": ort_name,
            "shape": [int(d) for d in ort_f32.shape],
            "size": size,
            "tflMin": round(tfl_min, 6),
            "tflMax": round(tfl_max, 6),
            "maxAbsDiff": round(max_abs_diff, 8),
            "meanAbsDiff": round(mean_abs_diff, 8),
            "relMaxDiff": round(rel_max_diff, 8),
        }
        per_output_stats.append(stat)
        print(
            f"  [{ort_name}] shape={stat['shape']} size={size} "
            f"tfl=[{tfl_min:.6g}, {tfl_max:.6g}] "
            f"max_abs={max_abs_diff:.6g} mean_abs={mean_abs_diff:.6g} rel_max={rel_max_diff:.6g}"
        )

        if size in (1, 117, 2254) or span <= 2.0:
            if max_abs_diff >= PARITY_UNIT_MAX_ABS_TOL:
                failures.append(
                    f"{ort_name} (size={size}): max_abs={max_abs_diff:.6g} >= {PARITY_UNIT_MAX_ABS_TOL}"
                )
        elif onnx_path.name == "pose_landmarks.onnx" and size == 65536:
            if rel_max_diff >= PARITY_SEG_REL_MAX_TOL or mean_abs_diff >= PARITY_SEG_MEAN_ABS_TOL:
                failures.append(
                    f"{ort_name} (seg size={size}): rel_max={rel_max_diff:.6g} (lim {PARITY_SEG_REL_MAX_TOL}), "
                    f"mean_abs={mean_abs_diff:.6g} (lim {PARITY_SEG_MEAN_ABS_TOL})"
                )
        else:
            if (
                rel_max_diff >= PARITY_LARGE_REL_MAX_TOL
                or max_abs_diff >= PARITY_LARGE_MAX_ABS_TOL
                or mean_abs_diff >= PARITY_LARGE_MEAN_ABS_TOL
            ):
                failures.append(
                    f"{ort_name} (size={size}): rel_max={rel_max_diff:.6g} (lim {PARITY_LARGE_REL_MAX_TOL}), "
                    f"max_abs={max_abs_diff:.6g} (lim {PARITY_LARGE_MAX_ABS_TOL}), "
                    f"mean_abs={mean_abs_diff:.6g} (lim {PARITY_LARGE_MEAN_ABS_TOL})"
                )

    print(f"Parity summary {onnx_path.name}: overall_max_abs_diff={overall_max_abs_diff:.6g}")
    if failures:
        raise RuntimeError(
            f"TFLite-vs-ORT parity check failed for {onnx_path.name}: "
            + "; ".join(failures)
        )
    return overall_max_abs_diff, per_output_stats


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
    recrop_input = recrop_sess.get_inputs()[0]
    recrop_in_name = recrop_input.name
    recrop_in_shape = [int(d) if isinstance(d, int) else -1 for d in recrop_input.shape]
    if recrop_in_shape != [1, 256, 256, 3]:
        raise RuntimeError(
            f"hand_roi_refinement.onnx unexpected input shape: expected [1, 256, 256, 3], got {recrop_input.shape}"
        )

    det_in = np.zeros((1, 224, 224, 3), dtype=np.float32)
    lm_in = np.zeros((1, 256, 256, 3), dtype=np.float32)
    recrop_in = np.zeros(tuple(recrop_in_shape), dtype=np.float32)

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
            parity_max_abs_diff, parity_outputs = verify_tflite_onnx_parity(
                tflite_path,
                onnx_path,
                spec.parity_low,
                spec.parity_high,
                args.threads,
            )
            models_manifest.append(
                {
                    "filename": spec.onnx_name,
                    "sourceTflite": spec.tflite_name,
                    "description": spec.description,
                    "bytes": onnx_path.stat().st_size,
                    "sha256": sha256_file(onnx_path),
                    "downloadUrl": f"{RELEASE_BASE_URL}/{spec.onnx_name}",
                    "parityMaxAbsDiff": round(parity_max_abs_diff, 8),
                    "parityOutputs": parity_outputs,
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
