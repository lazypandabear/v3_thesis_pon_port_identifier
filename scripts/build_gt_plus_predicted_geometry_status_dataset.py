#!/usr/bin/env python3
"""Build a port-status dataset of ground-truth crops PLUS predicted-geometry crops.

The existing classifier was trained only on crops cut from hand-labeled CVAT
audit ROI polygons (perfectly centered). At inference the crops come from the
pose model's predicted 4 points, so the classifier sees off-center / drifted
crops it never trained on. This script closes that domain gap:

  1. For every training source image, run the SAME geometry path as
     run_full_audit.py / the mobile API: undistort -> pose 4-point prediction
     -> sub-pixel corner refinement selection -> overlay_ports_from_side ->
     detector-anchored grid refinement -> rotated ROI crop.
  2. Label each predicted-geometry crop with the ground-truth status of that
     port position from the training manifest (image + port_id).
  3. Combine with the existing ground-truth crops (copied as-is) into a new
     Ultralytics classification dataset; val is copied from the 3-class
     validation dataset.

Usage:
  python scripts/build_gt_plus_predicted_geometry_status_dataset.py
  python scripts/build_gt_plus_predicted_geometry_status_dataset.py --output-dir datasets/my_mixed_set
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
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

VALID_CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]

DEFAULT_TRAIN_MANIFEST = "outputs/_extracted_train_corrected_status/manifest.csv"
DEFAULT_TRAIN_IMAGES = "outputs/_extracted_train_corrected_status/images_cvat"
DEFAULT_GT_DATASET = "datasets/port_status_dataset3_3_valV3_20260707"


def load_labels(manifest: Path) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    with manifest.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            image = Path(row["image"]).name
            port_id = row["port_id"].strip()
            status = row["status"].strip()
            if status in VALID_CLASSES:
                labels[(image, port_id)] = status
    return labels


def predicted_geometry_crops(
    img_bgr: np.ndarray, pose, port_detector, intr
) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """Replicate run_full_audit's crop path; returns [(port_label, crop_bgr)], stats."""
    stats: dict = {}
    img_und = undistort(img_bgr, intr.K, intr.dist)
    side_points, pose_meta = rfa.predict_side_points(pose, img_und)
    stats["pose_object_confidence"] = pose_meta.get("pose_object_confidence")
    if side_points is None:
        stats["error"] = "no_keypoints"
        return [], stats

    predicted_quality = geometry_metrics(side_points, intr.K, intr.dist, rows=12)
    refined_points = refine_corners_subpix(img_und, side_points.copy())
    refined_quality = geometry_metrics(refined_points, intr.K, intr.dist, rows=12)
    selected = side_points
    source = "predicted"
    quality = predicted_quality
    if refined_quality["score_lower_is_better"] < predicted_quality["score_lower_is_better"] - 2.0:
        selected, source, quality = refined_points, "refined", refined_quality
    stats["points_source"] = source
    stats["needs_review"] = quality.get("needs_review")

    und, port_data_list, pose_data = overlay_ports_from_side(
        img_bgr=img_bgr, K=intr.K, dist=intr.dist, cols=2, rows=12,
        draw_depth=False, side_points=selected,
    )
    clean_und = pose_data.pop("_clean_und", None)
    detections = rfa.detect_ports(port_detector, clean_und if clean_und is not None else und)
    refinement = rfa.refine_ports_with_detections(port_data_list, detections)
    stats["grid_refinement_applied"] = refinement["applied"]

    h, w = und.shape[:2]
    crops = []
    for p in port_data_list:
        bbox = rfa.clamp_bbox(p["bbox_2d"], w, h)
        crop = rfa._safe_rotated_or_bbox_crop(und, p.get("roi_poly_2d"), bbox)
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
        crops.append((p["label"], crop))
    return crops, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-manifest", default=DEFAULT_TRAIN_MANIFEST)
    ap.add_argument("--train-images-dir", default=DEFAULT_TRAIN_IMAGES)
    ap.add_argument("--gt-dataset", default=DEFAULT_GT_DATASET,
                    help="Existing dataset whose train/ (GT crops) and val/ are copied in")
    ap.add_argument("--pose-model", default=None)
    ap.add_argument("--port-detector-model", default=None)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--output-dir", default=None,
                    help="Default: datasets/port_status_dataset3_4_gt_plus_predgeom_<timestamp>")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "datasets" / f"port_status_dataset3_4_gt_plus_predgeom_{ts}"
    )
    manifest = PROJECT_ROOT / args.train_manifest
    images_dir = PROJECT_ROOT / args.train_images_dir
    gt_dataset = PROJECT_ROOT / args.gt_dataset

    pose_path = rfa._resolve_project_path(args.pose_model or rfa.POSE_MODEL)
    det_path = rfa._resolve_project_path(args.port_detector_model or rfa.PORT_DETECT_MODEL)
    rfa._reject_old_bad_dataset_model(pose_path, "pose")
    rfa._reject_old_bad_dataset_model(det_path, "port detector")
    print(f"[INFO] Pose model    : {pose_path}")
    print(f"[INFO] Port detector : {det_path}")
    pose = YOLO(pose_path)
    port_detector = YOLO(det_path)
    intr = CameraIntrinsics.from_npz_or_yaml(args.calib or str(PROJECT_ROOT / rfa.CALIB_PATH))

    labels = load_labels(manifest)
    source_images = sorted({img for img, _ in labels})
    print(f"[INFO] {len(labels)} labeled ports across {len(source_images)} source images")

    # 1) Copy GT train crops and the 3-class val split as-is.
    for split in ("train", "val"):
        for cls_dir in sorted((gt_dataset / split).iterdir()):
            dst = out_dir / split / cls_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in cls_dir.glob("*.jpg"):
                shutil.copy2(f, dst / f.name)
    gt_counts = Counter()
    for cls in VALID_CLASSES:
        gt_counts[cls] = len(list((out_dir / "train" / cls).glob("*.jpg")))
    print(f"[INFO] GT train crops copied: {dict(gt_counts)}")

    # 2) Generate predicted-geometry crops for every training source image.
    pred_counts: Counter = Counter()
    per_image_stats = {}
    failures = []
    for i, basename in enumerate(source_images, 1):
        img_path = images_dir / basename
        img = cv.imread(str(img_path), cv.IMREAD_COLOR)
        if img is None:
            failures.append({"image": basename, "error": "cannot_read"})
            continue
        crops, stats = predicted_geometry_crops(img, pose, port_detector, intr)
        per_image_stats[basename] = stats
        if not crops:
            failures.append({"image": basename, "error": stats.get("error", "no_crops")})
            print(f"[WARN] {i}/{len(source_images)} {basename}: {stats.get('error', 'no crops')}")
            continue
        stem = Path(basename).stem
        for port_label, crop in crops:
            status = labels.get((basename, port_label))
            if status is None:
                continue
            if args.image_size:
                crop = cv.resize(crop, (args.image_size, args.image_size), interpolation=cv.INTER_AREA)
            dst = out_dir / "train" / status / f"predgeom__{stem}__{port_label}__{status}.jpg"
            cv.imwrite(str(dst), crop)
            pred_counts[status] += 1
        if i % 20 == 0 or i == len(source_images):
            print(f"[INFO] {i}/{len(source_images)} images processed; predicted crops so far: {dict(pred_counts)}")

    # 3) Summary.
    train_counts = {cls: len(list((out_dir / "train" / cls).glob("*.jpg"))) for cls in VALID_CLASSES}
    val_counts = {cls: len(list((out_dir / "val" / cls).glob("*.jpg"))) for cls in VALID_CLASSES}
    n_review = sum(1 for s in per_image_stats.values() if s.get("needs_review"))
    n_refined = sum(1 for s in per_image_stats.values() if s.get("grid_refinement_applied"))
    summary = {
        "output_dir": str(out_dir),
        "gt_dataset_source": str(gt_dataset),
        "train_manifest": str(manifest),
        "train_images_dir": str(images_dir),
        "pose_model": pose_path,
        "port_detector_model": det_path,
        "image_size": args.image_size,
        "gt_train_counts": dict(gt_counts),
        "predicted_geometry_train_counts": dict(pred_counts),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "train_crops": sum(train_counts.values()),
        "val_crops": sum(val_counts.values()),
        "source_images": len(source_images),
        "pose_needs_review_images": n_review,
        "grid_refinement_applied_images": n_refined,
        "failures": failures,
        "per_image_stats": per_image_stats,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] train={train_counts} val={val_counts}")
    print(f"[DONE] pose needs_review on {n_review}/{len(source_images)} images; "
          f"grid refinement applied on {n_refined}/{len(source_images)}")
    if failures:
        print(f"[WARN] {len(failures)} image(s) produced no predicted crops: "
              f"{[f['image'] for f in failures]}")
    print(f"[DONE] Dataset: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
