#!/usr/bin/env python3
"""Validate and optionally refine NAP side-face 4-point localization.

This diagnostic is intentionally separate from the production audit path.  It checks
whether the YOLOv8-pose TR/BR/BL/TL side-face keypoints are geometrically plausible
for the fixed NAP side face, then tries a conservative sub-pixel refinement and
reports whether refinement improves the score.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

# Allow running either as `python app/validate_pose_keypoints.py` or as a module
# from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv
import numpy as np
from ultralytics import YOLO

from app.nap_grid_axes import (
    CameraIntrinsics,
    PORT_DEPTH_MM,
    PORT_HT_MM,
    V_GAP_MM,
    side_plane_corners_mm,
    undistort,
    _solve_pnp,
)

POSE_MODEL_DEFAULT = "runs/pose/nap_side_face_pose_gpu/weights/best.pt"
CALIB_DEFAULT = "calibration/S26ultra20260421_calibration.npz"


def _angle_deg(v: np.ndarray) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _quad_area(pts: np.ndarray) -> float:
    p = pts.astype(np.float64)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_convex_quad(pts: np.ndarray) -> bool:
    p = pts.astype(np.float64)
    signs = []
    for i in range(4):
        a = p[(i + 1) % 4] - p[i]
        b = p[(i + 2) % 4] - p[(i + 1) % 4]
        cross = float(a[0] * b[1] - a[1] * b[0])
        if abs(cross) > 1e-6:
            signs.append(cross > 0)
    return bool(signs) and all(s == signs[0] for s in signs)


def predict_side_points_with_conf(model: YOLO, img_bgr: np.ndarray, conf: float = 0.25) -> Tuple[np.ndarray | None, np.ndarray | None]:
    r = model.predict(img_bgr, imgsz=640, conf=conf, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return None, None
    kpts = r.keypoints.xy[0].cpu().numpy().astype(np.float64)
    kconf = None
    if getattr(r.keypoints, "conf", None) is not None:
        kconf = r.keypoints.conf[0].cpu().numpy().astype(np.float64)
    if kpts.shape[0] < 4:
        return None, None
    return kpts[:4], kconf[:4] if kconf is not None and len(kconf) >= 4 else None


def refine_corners_subpix(img_bgr: np.ndarray, pts: np.ndarray, win: int = 11) -> np.ndarray:
    """Conservative local sub-pixel refinement around predicted points."""
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    pts32 = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2).copy()
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    try:
        cv.cornerSubPix(gray, pts32, (win, win), (-1, -1), criteria)
        refined = pts32.reshape(4, 2).astype(np.float64)
    except cv.error:
        return np.asarray(pts, dtype=np.float64)

    # Do not allow refinement to jump far from the neural prediction.
    jumps = np.linalg.norm(refined - pts, axis=1)
    if float(np.max(jumps)) > max(8.0, win * 1.5):
        return np.asarray(pts, dtype=np.float64)
    return refined


def geometry_metrics(pts: np.ndarray, K: np.ndarray, dist: np.ndarray, rows: int = 12) -> Dict[str, object]:
    """Score TR,BR,BL,TL side-face localization quality."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    tr, br, bl, tl = pts

    top = tr - tl      # TL -> TR
    bottom = br - bl   # BL -> BR
    right = br - tr    # TR -> BR
    left = bl - tl     # TL -> BL

    top_len = _dist(tl, tr)
    bottom_len = _dist(bl, br)
    right_len = _dist(tr, br)
    left_len = _dist(tl, bl)
    width_avg = max(1e-6, 0.5 * (top_len + bottom_len))
    height_avg = max(1e-6, 0.5 * (left_len + right_len))

    expected_height_mm = rows * PORT_HT_MM + (rows - 1) * V_GAP_MM
    expected_aspect = PORT_DEPTH_MM / expected_height_mm
    measured_aspect = width_avg / height_avg
    aspect_rel_error = abs(measured_aspect - expected_aspect) / max(expected_aspect, 1e-6)

    top_ang = _angle_deg(top)
    bottom_ang = _angle_deg(bottom)
    left_ang = _angle_deg(left)
    right_ang = _angle_deg(right)

    # For opposite edges, compare direction after normalizing to the same orientation.
    top_bottom_parallel_error_deg = _angle_diff_deg(top_ang, bottom_ang)
    left_right_parallel_error_deg = _angle_diff_deg(left_ang, right_ang)

    reproj_mean = None
    reproj_max = None
    solvepnp_ok = True
    try:
        obj = side_plane_corners_mm(rows)
        rvec, tvec = _solve_pnp(obj, pts, K, dist)
        proj, _ = cv.projectPoints(obj, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(4, 2) - pts, axis=1)
        reproj_mean = float(np.mean(err))
        reproj_max = float(np.max(err))
    except Exception:
        solvepnp_ok = False

    # Heuristic quality gates.  These are diagnostic flags, not hard truth.
    flags = []
    if not _is_convex_quad(pts):
        flags.append("non_convex_or_wrong_order")
    if aspect_rel_error > 0.65:
        flags.append("side_face_aspect_far_from_expected")
    if top_bottom_parallel_error_deg > 18.0:
        flags.append("top_bottom_edges_not_parallel")
    if left_right_parallel_error_deg > 18.0:
        flags.append("left_right_edges_not_parallel")
    if width_avg < 5 or height_avg < 50:
        flags.append("quad_too_small")
    if not solvepnp_ok:
        flags.append("solvepnp_failed")
    if reproj_max is not None and reproj_max > 12.0:
        flags.append("high_pnp_reprojection_error")

    # Score: lower is better.  Parallel/aspect dominate because PnP with 4 points can overfit.
    score = (
        min(aspect_rel_error, 2.0) * 45.0
        + min(top_bottom_parallel_error_deg, 45.0) * 1.2
        + min(left_right_parallel_error_deg, 45.0) * 1.2
        + (0.0 if _is_convex_quad(pts) else 75.0)
        + (0.0 if solvepnp_ok else 100.0)
    )

    return {
        "score_lower_is_better": round(float(score), 3),
        "needs_review": bool(flags or score > 45.0),
        "flags": flags,
        "expected_side_aspect_width_over_height": round(float(expected_aspect), 5),
        "measured_side_aspect_width_over_height": round(float(measured_aspect), 5),
        "aspect_relative_error": round(float(aspect_rel_error), 3),
        "edge_lengths_px": {
            "top_TL_TR": round(top_len, 2),
            "bottom_BL_BR": round(bottom_len, 2),
            "left_TL_BL": round(left_len, 2),
            "right_TR_BR": round(right_len, 2),
        },
        "edge_angles_deg": {
            "top_TL_TR": round(top_ang, 2),
            "bottom_BL_BR": round(bottom_ang, 2),
            "left_TL_BL": round(left_ang, 2),
            "right_TR_BR": round(right_ang, 2),
        },
        "parallel_error_deg": {
            "top_vs_bottom": round(top_bottom_parallel_error_deg, 2),
            "left_vs_right": round(left_right_parallel_error_deg, 2),
        },
        "quad_area_px2": round(_quad_area(pts), 2),
        "is_convex_quad": _is_convex_quad(pts),
        "pnp_reprojection_error_px": {
            "mean": None if reproj_mean is None else round(reproj_mean, 3),
            "max": None if reproj_max is None else round(reproj_max, 3),
        },
    }


def draw_debug(img_bgr: np.ndarray, pred: np.ndarray, refined: np.ndarray | None, out_path: str, metrics: Dict[str, object]) -> None:
    out = img_bgr.copy()
    labels = ["TR", "BR", "BL", "TL"]

    def draw_quad(pts: np.ndarray, color, prefix: str, thick: int):
        q = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv.polylines(out, [q], True, color, thick, cv.LINE_AA)
        for i, p in enumerate(np.asarray(pts, dtype=np.int32)):
            cv.circle(out, tuple(p), 8, color, -1, cv.LINE_AA)
            cv.putText(out, f"{prefix}{labels[i]}", (int(p[0]) + 8, int(p[1]) - 8), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(out, f"{prefix}{labels[i]}", (int(p[0]) + 8, int(p[1]) - 8), cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv.LINE_AA)

    draw_quad(pred, (0, 200, 255), "P-", 2)
    if refined is not None:
        draw_quad(refined, (80, 255, 80), "R-", 2)

    status = "REVIEW" if metrics.get("needs_review") else "OK"
    txt = f"4-point check: {status} | score={metrics.get('score_lower_is_better')} | flags={','.join(metrics.get('flags', [])) or 'none'}"
    cv.rectangle(out, (20, 20), (min(out.shape[1] - 20, 1500), 70), (255, 255, 255), -1)
    cv.putText(out, txt, (30, 55), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv.LINE_AA)
    cv.imwrite(out_path, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate/refine YOLO side-face 4-point localization.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--calib", default=CALIB_DEFAULT)
    ap.add_argument("--pose_model", default=POSE_MODEL_DEFAULT)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--out_json", default="outputs/keypoint_validation.json")
    ap.add_argument("--out_image", default="outputs/keypoint_validation.jpg")
    ap.add_argument("--no_refine", action="store_true")
    args = ap.parse_args()

    intr = CameraIntrinsics.from_npz_or_yaml(args.calib)
    img = cv.imread(args.image, cv.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {args.image}")
    und = undistort(img, intr.K, intr.dist)

    model = YOLO(args.pose_model)
    pred, kconf = predict_side_points_with_conf(model, und)
    if pred is None:
        raise RuntimeError("Pose model failed: no four keypoints detected.")

    pred_metrics = geometry_metrics(pred, intr.K, intr.dist, rows=args.rows)
    refined = None
    refined_metrics = None
    selected = "predicted"

    if not args.no_refine:
        refined = refine_corners_subpix(und, pred)
        refined_metrics = geometry_metrics(refined, intr.K, intr.dist, rows=args.rows)
        if refined_metrics["score_lower_is_better"] < pred_metrics["score_lower_is_better"] - 2.0:
            selected = "refined"

    selected_pts = refined if selected == "refined" and refined is not None else pred
    selected_metrics = refined_metrics if selected == "refined" and refined_metrics is not None else pred_metrics

    data = {
        "image": Path(args.image).name,
        "keypoint_order": ["TR", "BR", "BL", "TL"],
        "predicted_points": np.round(pred, 2).tolist(),
        "predicted_confidence": None if kconf is None else np.round(kconf, 4).tolist(),
        "predicted_metrics": pred_metrics,
        "refined_points": None if refined is None else np.round(refined, 2).tolist(),
        "refined_metrics": refined_metrics,
        "selected_points_source": selected,
        "selected_points": np.round(selected_pts, 2).tolist(),
        "selected_metrics": selected_metrics,
        "recommendation": (
            "Use selected_points or manual review before crop generation."
            if selected_metrics.get("needs_review") else
            "4-point localization is geometrically plausible."
        ),
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_image).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(data, indent=2), encoding="utf-8")
    draw_debug(und, pred, refined, args.out_image, selected_metrics)

    print(f"[OK] JSON : {args.out_json}")
    print(f"[OK] Image: {args.out_image}")
    print(f"[INFO] selected={selected} needs_review={selected_metrics.get('needs_review')} score={selected_metrics.get('score_lower_is_better')} flags={selected_metrics.get('flags')}")


if __name__ == "__main__":
    main()
