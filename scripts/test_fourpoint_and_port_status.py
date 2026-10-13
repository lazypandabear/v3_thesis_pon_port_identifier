#!/usr/bin/env python3
"""CLI test for the four-point pose detector and the port-status classifier.

Runs the same pipeline stages as run_full_audit.py — pose prediction on the
undistorted frame, optional sub-pixel corner refinement, geometry projection
of the 24 port ROIs, and batched status classification of the ROI crops — but
without the NIMS database, so a single image (or a folder) can be tested
quickly from the command line.

Outputs per image (in --output-dir):
  <stem>_fourpoint.jpg   undistorted frame + numbered TR/BR/BL/TL keypoints
  <stem>_status.jpg      per-port ROI polygons color-coded by predicted status
  <stem>_result.json     keypoints, quality metrics, per-port status + confidence

Usage:
  python scripts/test_fourpoint_and_port_status.py --image data/nap_image/from_this_nap.jpg
  python scripts/test_fourpoint_and_port_status.py --image-dir data/nap_image
  python scripts/test_fourpoint_and_port_status.py --image 3.jpg --skip-status   # pose only
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv
import numpy as np
from ultralytics import YOLO

import run_full_audit as rfa
from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side, undistort
from app.validate_pose_keypoints import geometry_metrics, refine_corners_subpix

KEYPOINT_ORDER = ["TR", "BR", "BL", "TL"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def draw_fourpoint(img_bgr: np.ndarray, pts: np.ndarray, meta: dict, quality: dict) -> np.ndarray:
    out = img_bgr.copy()
    poly = pts.astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(out, [poly], True, (60, 220, 60), 2, cv.LINE_AA)
    kconfs = meta.get("keypoint_confidences") or [None] * 4
    for name, (x, y), kc in zip(KEYPOINT_ORDER, pts, kconfs):
        p = (int(round(x)), int(round(y)))
        cv.circle(out, p, 7, (0, 0, 255), -1, cv.LINE_AA)
        txt = name if kc is None else f"{name} {kc:.2f}"
        cv.putText(out, txt, (p[0] + 10, p[1] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv.LINE_AA)
        cv.putText(out, txt, (p[0] + 10, p[1] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv.LINE_AA)
    header = (
        f"obj_conf={meta.get('pose_object_confidence')}  "
        f"score={quality.get('score_lower_is_better')}  "
        f"needs_review={quality.get('needs_review')}"
    )
    cv.putText(out, header, (20, 45), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv.LINE_AA)
    cv.putText(out, header, (20, 45), cv.FONT_HERSHEY_SIMPLEX, 1.0, (60, 220, 60), 2, cv.LINE_AA)
    return out


def process_image(image_path: Path, pose, cls, intr, out_dir: Path, refine: bool) -> dict:
    result: dict = {"image": str(image_path)}
    img = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if img is None:
        result["error"] = "cannot read image"
        print(f"[FAIL] {image_path.name}: cannot read image")
        return result

    # ---- Stage 1: four-point detection (same frame handling as run_full_audit) ----
    img_und = undistort(img, intr.K, intr.dist)
    side_points, pose_meta = rfa.predict_side_points(pose, img_und)
    result["pose"] = pose_meta
    if side_points is None:
        result["error"] = "pose model detected no keypoints"
        print(f"[FAIL] {image_path.name}: pose model detected no keypoints")
        return result

    predicted_quality = geometry_metrics(side_points, intr.K, intr.dist, rows=12)
    selected_points = side_points
    selected_source = "predicted"
    selected_quality = predicted_quality
    if refine:
        refined_points = refine_corners_subpix(img_und, side_points.copy())
        refined_quality = geometry_metrics(refined_points, intr.K, intr.dist, rows=12)
        if refined_quality["score_lower_is_better"] < predicted_quality["score_lower_is_better"] - 2.0:
            selected_points = refined_points
            selected_source = "refined"
            selected_quality = refined_quality
        result["refined_metrics"] = refined_quality

    result["fourpoint"] = {
        "keypoint_order": KEYPOINT_ORDER,
        "points": np.round(selected_points, 2).tolist(),
        "selected_source": selected_source,
        "predicted_metrics": predicted_quality,
        "selected_metrics": selected_quality,
    }
    print(
        f"[POSE] {image_path.name}: obj_conf={pose_meta.get('pose_object_confidence')}"
        f" min_kpt_conf={pose_meta.get('min_keypoint_confidence')}"
        f" source={selected_source}"
        f" score={selected_quality.get('score_lower_is_better')}"
        f" needs_review={selected_quality.get('needs_review')}"
    )
    for name, (x, y) in zip(KEYPOINT_ORDER, selected_points):
        print(f"       {name}: ({x:.1f}, {y:.1f})")

    stem = image_path.stem
    fp_img = draw_fourpoint(img_und, selected_points, pose_meta, selected_quality)
    fp_path = out_dir / f"{stem}_fourpoint.jpg"
    cv.imwrite(str(fp_path), fp_img)
    result["fourpoint_image"] = str(fp_path)

    if cls is None:
        return result

    # ---- Stage 2: project 24 ports, crop, classify status ----
    und, port_data_list, _pose_data = overlay_ports_from_side(
        img_bgr=img, K=intr.K, dist=intr.dist, cols=2, rows=12,
        draw_depth=False, side_points=selected_points,
    )
    clean_und = _pose_data.pop("_clean_und", None)
    h, w = und.shape[:2]

    ports, crops, crop_indices = [], [], []
    for p in port_data_list:
        x, y, bw, bh = rfa.clamp_bbox(p["bbox_2d"], w, h)
        crop = rfa._safe_rotated_or_bbox_crop(und, p.get("roi_poly_2d"), [x, y, bw, bh])
        port = {
            "label": p["label"],
            "bbox_2d": [x, y, bw, bh],
            "roi_poly_2d": p.get("roi_poly_2d"),
            "status": "no_crop",
            "conf": 0.0,
        }
        if crop.size != 0 and crop.shape[0] >= 5 and crop.shape[1] >= 5:
            crop_indices.append(len(ports))
            crops.append(crop)
        ports.append(port)

    for idx, (status, conf) in zip(crop_indices, rfa.classify_crops_batched(cls, crops)):
        ports[idx]["status"] = status
        ports[idx]["conf"] = round(conf, 4)

    counts: dict[str, int] = {}
    for port in ports:
        counts[port["status"]] = counts.get(port["status"], 0) + 1
    print(f"[STATUS] {image_path.name}: {counts}")
    for port in sorted(ports, key=lambda it: rfa.parse_np(it["label"])):
        print(f"       {port['label']:<8} {port['status']:<24} conf={port['conf']:.3f}")

    status_img = rfa.draw_port_overlay(clean_und if clean_und is not None else und, ports)
    status_path = out_dir / f"{stem}_status.jpg"
    cv.imwrite(str(status_path), status_img)

    result["status_image"] = str(status_path)
    result["status_counts"] = counts
    result["ports"] = [
        {k: v for k, v in port.items() if k != "roi_poly_2d"} for port in ports
    ]
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", action="append", default=None, help="Image path(s) to test (repeatable)")
    ap.add_argument("--image-dir", default=None, help="Test every image in this directory")
    ap.add_argument("--pose-model", default=None, help="Override four-point pose model .pt (default: v3 model from run_full_audit)")
    ap.add_argument("--cls-model", default=None, help="Override port-status classifier .pt (default: v3 model from run_full_audit)")
    ap.add_argument("--calib", default=None, help="Camera calibration .npz/.yaml (default: run_full_audit CALIB_PATH)")
    ap.add_argument("--skip-status", action="store_true", help="Only test four-point detection; skip status classification")
    ap.add_argument("--no-refine", action="store_true", help="Disable sub-pixel corner refinement (raw pose output only)")
    ap.add_argument("--output-dir", default=None, help="Default: outputs/fourpoint_status_test_<timestamp>")
    args = ap.parse_args()

    images: list[Path] = []
    if args.image:
        images += [Path(p) for p in args.image]
    if args.image_dir:
        images += sorted(p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        ap.error("provide --image and/or --image-dir")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / f"fourpoint_status_test_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_path = rfa._resolve_project_path(args.pose_model or rfa.POSE_MODEL)
    cls_path = None if args.skip_status else rfa._resolve_project_path(args.cls_model or rfa.CLS_MODEL)
    rfa._reject_old_bad_dataset_model(pose_path, "pose")
    rfa._reject_old_bad_dataset_model(cls_path, "classifier")

    print(f"[INFO] Pose model      : {pose_path}")
    print(f"[INFO] Status model    : {cls_path or 'skipped (--skip-status)'}")
    pose = YOLO(pose_path)
    cls = YOLO(cls_path) if cls_path else None
    intr = CameraIntrinsics.from_npz_or_yaml(args.calib or str(PROJECT_ROOT / rfa.CALIB_PATH))

    results = []
    for image_path in images:
        results.append(process_image(image_path, pose, cls, intr, out_dir, refine=not args.no_refine))
        json_path = out_dir / f"{image_path.stem}_result.json"
        json_path.write_text(json.dumps(results[-1], indent=2))

    ok = sum(1 for r in results if "error" not in r)
    print(f"[DONE] {ok}/{len(results)} images OK. Outputs: {out_dir}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
