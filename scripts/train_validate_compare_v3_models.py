#!/usr/bin/env python3
"""Train and validate V3 thesis four-point pose and traditional detection models.

Inputs are the YOLO datasets prepared by scripts/prepare_v3_yolo_datasets.py.
Outputs:
- YOLO run directories under runs/v3_comparison_YYYYmmdd_HHMMSS/
- comparison_metrics.json
- MODEL_COMPARISON_REPORT.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


def run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def read_last_results_csv(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k.strip(): coerce_num(v) for k, v in rows[-1].items()}


def coerce_num(v: Any) -> Any:
    if isinstance(v, (int, float)):
        return v
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def flatten_metrics(obj: Any) -> dict[str, Any]:
    """Extract JSON-safe public scalar/list/dict metrics from Ultralytics result object."""
    out: dict[str, Any] = {}
    # Known useful methods/properties across detect/pose.
    for name in ["results_dict", "speed", "fitness", "names", "nt_per_class"]:
        try:
            val = getattr(obj, name)
            if callable(val):
                val = val()
            out[name] = json_safe(val)
        except Exception:
            pass
    for prefix in ["box", "pose"]:
        try:
            metric = getattr(obj, prefix)
        except Exception:
            continue
        for name in ["mp", "mr", "map50", "map", "map75", "maps", "p", "r", "ap50", "ap"]:
            try:
                val = getattr(metric, name)
                if callable(val):
                    val = val()
                out[f"{prefix}_{name}"] = json_safe(val)
            except Exception:
                pass
    return out


def json_safe(x: Any) -> Any:
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass
    try:
        cpu_fn = getattr(x, "cpu", None)
        if callable(cpu_fn):
            y = cpu_fn()
            numpy_fn = getattr(y, "numpy", None)
            if callable(numpy_fn):
                arr = numpy_fn()
                tolist_fn = getattr(arr, "tolist", None)
                return tolist_fn() if callable(tolist_fn) else str(arr)
    except Exception:
        pass
    return str(x)


def train_one(kind: str, model_name: str, data_yaml: Path, project_dir: Path, epochs: int, imgsz: int, batch: int, workers: int) -> dict[str, Any]:
    name = f"{kind}_{datetime.now().strftime('%H%M%S')}"
    start = time.time()
    model = YOLO(model_name)
    train_res = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        pretrained=True,
        patience=50,
        cache=False,
        plots=True,
        save=True,
        verbose=True,
    )
    elapsed = time.time() - start
    save_dir = Path(getattr(train_res, "save_dir", project_dir / name))
    weights_best = save_dir / "weights" / "best.pt"
    weights_last = save_dir / "weights" / "last.pt"
    val_model_path = weights_best if weights_best.exists() else weights_last
    val_start = time.time()
    val_model = YOLO(str(val_model_path))
    val_res = val_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        project=str(project_dir),
        name=f"{name}_validation",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    val_elapsed = time.time() - val_start
    return {
        "kind": kind,
        "model_name": model_name,
        "data_yaml": str(data_yaml),
        "run_dir": str(save_dir),
        "weights_best": str(weights_best) if weights_best.exists() else None,
        "weights_last": str(weights_last) if weights_last.exists() else None,
        "train_elapsed_sec": elapsed,
        "val_elapsed_sec": val_elapsed,
        "last_train_row": read_last_results_csv(save_dir / "results.csv"),
        "val_metrics": flatten_metrics(val_res),
    }


def metric_get(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        cur: Any = item
        ok = True
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(out_dir: Path, payload: dict[str, Any]) -> None:
    pose = payload["results"]["four_point_pose"]
    det = payload["results"]["traditional_detection"]
    def speed(item: dict[str, Any]) -> str:
        s = metric_get(item, "val_metrics.speed")
        if isinstance(s, dict):
            total = 0.0
            parts = []
            for k in ["preprocess", "inference", "loss", "postprocess"]:
                if k in s and isinstance(s[k], (int, float)):
                    total += float(s[k])
                    parts.append(f"{k}={s[k]:.2f}ms")
            return f"{total:.2f}ms/img ({', '.join(parts)})" if parts else str(s)
        return fmt(s)

    lines = []
    lines.append("# V3 Thesis Model Training and Validation Comparison\n")
    lines.append(f"Generated: `{payload['generated_at']}`\n")
    lines.append("## Environment\n")
    env = payload["environment"]
    for k, v in env.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("\n## Dataset Inputs\n")
    for k, v in payload["datasets"].items():
        lines.append(f"- {k}: `{v}`")
    lines.append("\n## Training Configuration\n")
    for k, v in payload["training_config"].items():
        lines.append(f"- {k}: `{v}`")
    lines.append("\n## Results Summary\n")
    lines.append("\n### Four-Point Geometry Localization Model\n")
    lines.append(f"- Run directory: `{pose['run_dir']}`")
    lines.append(f"- Best weights: `{pose['weights_best']}`")
    lines.append(f"- Precision (box): `{fmt(metric_get(pose, 'val_metrics.box_mp', 'val_metrics.results_dict.metrics/precision(B)'))}`")
    lines.append(f"- Recall (box): `{fmt(metric_get(pose, 'val_metrics.box_mr', 'val_metrics.results_dict.metrics/recall(B)'))}`")
    lines.append(f"- mAP50 (box): `{fmt(metric_get(pose, 'val_metrics.box_map50', 'val_metrics.results_dict.metrics/mAP50(B)'))}`")
    lines.append(f"- mAP50-95 (box): `{fmt(metric_get(pose, 'val_metrics.box_map', 'val_metrics.results_dict.metrics/mAP50-95(B)'))}`")
    lines.append(f"- Precision (pose/keypoints): `{fmt(metric_get(pose, 'val_metrics.pose_mp', 'val_metrics.results_dict.metrics/precision(P)'))}`")
    lines.append(f"- Recall (pose/keypoints): `{fmt(metric_get(pose, 'val_metrics.pose_mr', 'val_metrics.results_dict.metrics/recall(P)'))}`")
    lines.append(f"- mAP50 (pose/keypoints): `{fmt(metric_get(pose, 'val_metrics.pose_map50', 'val_metrics.results_dict.metrics/mAP50(P)'))}`")
    lines.append(f"- mAP50-95 (pose/keypoints): `{fmt(metric_get(pose, 'val_metrics.pose_map', 'val_metrics.results_dict.metrics/mAP50-95(P)'))}`")
    lines.append(f"- Validation speed: `{speed(pose)}`")
    lines.append(f"- Training elapsed: `{pose['train_elapsed_sec']:.1f}s`")
    lines.append("\n### Traditional Direct Port Detection Model\n")
    lines.append(f"- Run directory: `{det['run_dir']}`")
    lines.append(f"- Best weights: `{det['weights_best']}`")
    lines.append(f"- Precision: `{fmt(metric_get(det, 'val_metrics.box_mp', 'val_metrics.results_dict.metrics/precision(B)'))}`")
    lines.append(f"- Recall: `{fmt(metric_get(det, 'val_metrics.box_mr', 'val_metrics.results_dict.metrics/recall(B)'))}`")
    lines.append(f"- mAP50: `{fmt(metric_get(det, 'val_metrics.box_map50', 'val_metrics.results_dict.metrics/mAP50(B)'))}`")
    lines.append(f"- mAP50-95: `{fmt(metric_get(det, 'val_metrics.box_map', 'val_metrics.results_dict.metrics/mAP50-95(B)'))}`")
    lines.append(f"- Validation speed: `{speed(det)}`")
    lines.append(f"- Training elapsed: `{det['train_elapsed_sec']:.1f}s`")
    lines.append("\n## Interpretation Notes\n")
    lines.append("- These two models solve different subtasks: the four-point model localizes the NAP face geometry/keypoints, while the traditional model directly detects all 24 port ROIs.")
    lines.append("- Use keypoint/pose metrics for the geometry-aware model and box metrics for the direct detector. Box mAP values are included for the pose model's enclosing NAP-face box but are not equivalent to port-detection mAP.")
    lines.append("- For thesis comparison, emphasize downstream audit utility, speed, and ROI reliability, not only raw mAP, because the geometry-aware model feeds deterministic ROI generation while the traditional model predicts each port directly.")
    lines.append("\n## Raw Metrics JSON\n")
    lines.append(f"See: `{out_dir / 'comparison_metrics.json'}`")
    (out_dir / "MODEL_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pose-model", default="yolo11n-pose.pt")
    ap.add_argument("--detect-model", default="yolo11n.pt")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    prepared = root / "training/v3_yolo_prepared"
    pose_yaml = prepared / "four_point_pose/data.yaml"
    det_yaml = prepared / "traditional_detection/data.yaml"
    if not pose_yaml.exists() or not det_yaml.exists():
        raise FileNotFoundError("Prepared data.yaml files are missing. Run scripts/prepare_v3_yolo_datasets.py first.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_dir = root / "runs" / f"v3_comparison_{ts}"
    project_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "nvidia_smi": run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        },
        "datasets": {
            "four_point_pose_yaml": str(pose_yaml),
            "traditional_detection_yaml": str(det_yaml),
        },
        "training_config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": 0,
            "pose_model": args.pose_model,
            "detect_model": args.detect_model,
        },
        "results": {},
    }
    metrics_path = project_dir / "comparison_metrics.json"

    print("=== Training four-point pose model ===", flush=True)
    payload["results"]["four_point_pose"] = train_one("four_point_pose", args.pose_model, pose_yaml, project_dir, args.epochs, args.imgsz, args.batch, args.workers)
    metrics_path.write_text(json.dumps(payload, indent=2))
    write_report(project_dir, payload)

    print("=== Training traditional detection model ===", flush=True)
    payload["results"]["traditional_detection"] = train_one("traditional_detection", args.detect_model, det_yaml, project_dir, args.epochs, args.imgsz, args.batch, args.workers)
    metrics_path.write_text(json.dumps(payload, indent=2))
    write_report(project_dir, payload)

    print(json.dumps({"project_dir": str(project_dir), "metrics": str(metrics_path), "report": str(project_dir / "MODEL_COMPARISON_REPORT.md")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
