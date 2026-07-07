#!/usr/bin/env python3
"""Visually compare the geometry-aware pipeline vs. the traditional detector
on a (by default, random) image from dataset/test.

Left panel : geometry-aware model — 4-point side-face pose -> projected
             per-port ROI grid (deterministic geometry, always 24 cells).
Right panel: traditional model — direct YOLO object detector run on the same
             undistorted image, drawing whatever boxes it finds.

Usage:
    python scripts/compare_geometry_vs_traditional.py
    python scripts/compare_geometry_vs_traditional.py --image dataset/test/20260705_215614.jpg
    python scripts/compare_geometry_vs_traditional.py --seed 42
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime

import cv2 as cv
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side  # noqa: E402
from run_full_audit import (  # noqa: E402
    DEFAULT_POSE_MODEL,
    DEFAULT_PORT_DETECT_MODEL,
    detect_ports,
    predict_side_points,
)

DEFAULT_TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")
DEFAULT_CALIB = os.path.join(PROJECT_ROOT, "calibration", "S26ultra20260421_calibration.npz")

FONT = cv.FONT_HERSHEY_SIMPLEX
DET_BOX_COLOR = (120, 210, 120)


def pick_random_image(test_dir: str, seed: int | None) -> str:
    images = sorted(
        f for f in os.listdir(test_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not images:
        raise FileNotFoundError(f"No images found in {test_dir}")
    rng = random.Random(seed)
    return os.path.join(test_dir, rng.choice(images))


def draw_traditional_detections(img_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cv.rectangle(out, (x1, y1), (x2, y2), DET_BOX_COLOR, 2, cv.LINE_AA)
        txt = f'{det["conf"]:.2f}'
        cv.putText(out, txt, (x1 + 2, max(18, y1 + 16)), FONT, 0.5, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(out, txt, (x1 + 2, max(18, y1 + 16)), FONT, 0.5, (255, 255, 255), 1, cv.LINE_AA)
    return out


def add_title_bar(img_bgr: np.ndarray, title: str, bar_h: int = 60) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    bar = np.full((bar_h, w, 3), 30, dtype=np.uint8)
    cv.putText(bar, title, (16, int(bar_h * 0.68)), FONT, 1.1, (255, 255, 255), 2, cv.LINE_AA)
    return np.vstack([bar, img_bgr])


def pad_to_h(img_bgr: np.ndarray, target_h: int) -> np.ndarray:
    if img_bgr.shape[0] == target_h:
        return img_bgr
    pad = np.zeros((target_h - img_bgr.shape[0], img_bgr.shape[1], 3), dtype=np.uint8)
    return np.vstack([img_bgr, pad])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=None, help="Path to a specific image; default = random pick from dataset/test")
    ap.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    ap.add_argument("--seed", type=int, default=None, help="Seed for random image selection (omit for a fresh random pick each run)")
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--pose-model", default=os.path.join(PROJECT_ROOT, DEFAULT_POSE_MODEL))
    ap.add_argument("--detect-model", default=os.path.join(PROJECT_ROOT, DEFAULT_PORT_DETECT_MODEL))
    ap.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs", "model_visual_comparison"))
    args = ap.parse_args()

    image_path = args.image or pick_random_image(args.test_dir, args.seed)
    print(f"[INFO] Test image: {image_path}")

    intr = CameraIntrinsics.from_npz_or_yaml(args.calib)
    print(f"[INFO] Calibration: {args.calib}")
    print(f"[INFO] Pose model (geometry-aware): {args.pose_model}")
    print(f"[INFO] Detect model (traditional): {args.detect_model}")

    img = cv.imread(image_path, cv.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    pose_model = YOLO(args.pose_model)
    detect_model = YOLO(args.detect_model)

    from app.nap_grid_axes import undistort
    img_for_pose = undistort(img, intr.K, intr.dist)
    side_points, pose_meta = predict_side_points(pose_model, img_for_pose)
    if side_points is None:
        raise RuntimeError("Pose model failed to detect the 4 side-face keypoints on this image.")

    geom_overlay, port_data_list, pose_data = overlay_ports_from_side(
        img_bgr=img,
        K=intr.K,
        dist=intr.dist,
        cols=2,
        rows=12,
        draw_depth=False,
        side_points=side_points,
    )
    clean_und = pose_data["_clean_und"]

    traditional_detections = detect_ports(detect_model, clean_und)
    traditional_overlay = draw_traditional_detections(clean_und, traditional_detections)

    geom_overlay = add_title_bar(geom_overlay, f"GEOMETRY-AWARE (pose->projected grid): {len(port_data_list)} ports")
    traditional_overlay = add_title_bar(traditional_overlay, f"TRADITIONAL (direct detector): {len(traditional_detections)} boxes")

    H = max(geom_overlay.shape[0], traditional_overlay.shape[0])
    combined = np.hstack([pad_to_h(geom_overlay, H), pad_to_h(traditional_overlay, H)])

    os.makedirs(args.out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"compare_{base_name}_{ts}.jpg")
    cv.imwrite(out_path, combined)

    print(f"[INFO] Geometry-aware: projected {len(port_data_list)} ports (always deterministic 24 = 2 cols x 12 rows)")
    print(f"[INFO] Traditional  : detected {len(traditional_detections)} boxes (conf>=0.25, matches run_full_audit.detect_ports)")
    if traditional_detections:
        confs = [d["conf"] for d in traditional_detections]
        print(f"[INFO] Traditional detection confidences: min={min(confs):.3f} max={max(confs):.3f} mean={sum(confs)/len(confs):.3f}")
    print(f"[OK] Saved comparison image: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
