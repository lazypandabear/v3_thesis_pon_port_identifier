#!/usr/bin/env python3
# run_full_audit.py
#
# End-to-end:
# 1) Detect side-face 4 keypoints (YOLOv8-pose)
# 2) Generate per-port ROIs via geometry projection (nap_grid_axes.overlay_ports_from_side)
# 3) Classify each port status (YOLO classify)
# 4) Compare vs NIMS (SQLite) using a simple schema
# 5) Generate audit image (overlay + side panel) + audit JSON
#
# Target command:
# python run_full_audit.py \
#   --image data/nap_image/from_this_nap.jpg \
#   --db test_nims.db \
#   --nap_code "ACC001 LP1 NP1" \
#   --out audit.jpg \
#   --json audit.json

import os
import json
import sqlite3
import cv2 as cv
import numpy as np
from ultralytics import YOLO

# ---------------- CONFIG ----------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default to the latest balanced 3-class port-status classifier, but keep the
# inference path configurable for A/B testing and rollback:
#   NAP_POSE_MODEL=/path/to/pose.pt NAP_CLS_MODEL=/path/to/classifier.pt python run_full_audit.py ...
# Mobile API inherits the same environment variables because it imports this module.
DEFAULT_POSE_MODEL = r"runs/pose/nap_side_face_pose_blur_filtered_v1/weights/best.pt"
LEGACY_CLS_MODEL = r"runs/classify/nap_port_status_cls_blur_filtered_v1/weights/best.pt"
BALANCED_CLS_MODEL = r"runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/weights/best.pt"
POSE_MODEL = os.getenv("NAP_POSE_MODEL", DEFAULT_POSE_MODEL)
CLS_MODEL = os.getenv("NAP_CLS_MODEL", BALANCED_CLS_MODEL)


def _resolve_project_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# NOTE: Ensure this path exists exactly in your working directory.
# If your file is named "ZTE_NUBIA_1X_calibration (1).npz", update this string or rename the file.
CALIB_PATH = r"calibration/ZTE_NUBIA_1X_calibration.npz"

# Must expose: CameraIntrinsics, overlay_ports_from_side
from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side, rotated_roi_crop, undistort
from app.validate_pose_keypoints import geometry_metrics, refine_corners_subpix

# Must match the training class order of your Ultralytics classification model.
CLASS_NAMES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]

# Overlay colors (BGR)
COLORS = {
    "occupied": (120, 120, 255),               # red-ish
    "vacant_with_dustcap": (255, 160, 200),    # purple-ish
    "vacant_without_dustcap": (220, 220, 220)  # gray
}

FONT = cv.FONT_HERSHEY_SIMPLEX
# ----------------------------------------


# =========================
# Utility: geometry/cropping
# =========================
def clamp_bbox(b, w, h):
    x, y, bw, bh = b
    x = int(max(0, min(x, w - 1)))
    y = int(max(0, min(y, h - 1)))
    bw = int(max(1, min(bw, w - x)))
    bh = int(max(1, min(bh, h - y)))
    return [x, y, bw, bh]


def pad_to_h(im, H):
    if im.shape[0] == H:
        return im
    pad = np.full((H - im.shape[0], im.shape[1], 3), 255, dtype=np.uint8)
    return np.vstack([im, pad])


# =========================
# Step 1: Pose keypoints
# =========================
def predict_side_points(pose_model, img_bgr):
    """
    Expects 4 keypoints in labeled order: TR, BR, BL, TL.
    Returns (np.float64 shape (4,2), confidence_metadata) or (None, metadata).
    """
    r = pose_model.predict(img_bgr, imgsz=640, conf=0.25, verbose=False)[0]
    meta = {
        "pose_object_confidence": None,
        "keypoint_confidences": None,
        "mean_keypoint_confidence": None,
        "min_keypoint_confidence": None,
    }
    if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
        try:
            meta["pose_object_confidence"] = round(float(r.boxes.conf[0].cpu().numpy()), 4)
        except Exception:
            pass
    if r.keypoints is None or len(r.keypoints) == 0:
        return None, meta

    # r.keypoints.xy: (num_instances, num_kpts, 2)
    kpts = r.keypoints.xy[0].cpu().numpy()  # (4,2)
    if getattr(r.keypoints, "conf", None) is not None:
        try:
            kconf = r.keypoints.conf[0].cpu().numpy().astype(float)[:4]
            meta["keypoint_confidences"] = [round(float(v), 4) for v in kconf.tolist()]
            meta["mean_keypoint_confidence"] = round(float(np.mean(kconf)), 4)
            meta["min_keypoint_confidence"] = round(float(np.min(kconf)), 4)
        except Exception:
            pass
    if kpts.shape[0] < 4:
        return None, meta
    return kpts.astype(np.float64), meta


# =========================
# Step 2: Classification
# =========================
def classify_crop(cls_model, crop_bgr):
    r = cls_model.predict(crop_bgr, imgsz=224, verbose=False)[0]
    probs = r.probs
    cls_id = int(probs.top1)
    conf = float(probs.top1conf)
    label = CLASS_NAMES[cls_id]
    return label, conf


def classify_crops_batched(cls_model, crops_bgr):
    """
    Classify all valid per-port ROI crops in a single Ultralytics call.

    The previous implementation called cls_model.predict() once per port, which
    means 24 separate model invocations for every NAP image. Passing the list of
    24 numpy crops lets Ultralytics batch preprocessing/inference while keeping
    the port order unchanged.
    """
    if not crops_bgr:
        return []

    results = cls_model.predict(crops_bgr, imgsz=224, verbose=False)
    out = []
    for r in results:
        probs = r.probs
        cls_id = int(probs.top1)
        conf = float(probs.top1conf)
        label = CLASS_NAMES[cls_id]
        out.append((label, conf))
    return out


# =========================
# Step 3: Overlay rendering
# =========================
def draw_port_overlay(img_bgr, ports):
    out = img_bgr.copy()
    h, w = out.shape[:2]

    for p in ports:
        x, y, bw, bh = clamp_bbox(p["bbox_2d"], w, h)
        status = p["status"]
        color = COLORS.get(status, (180, 180, 180))
        poly = p.get("roi_poly_2d")

        # translucent fill + border. Prefer the rotated ROI polygon; keep bbox as fallback.
        overlay = out.copy()
        if poly is not None:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv.fillPoly(overlay, [pts], color, lineType=cv.LINE_AA)
            out = cv.addWeighted(overlay, 0.25, out, 0.75, 0)
            cv.polylines(out, [pts], True, color, 2, cv.LINE_AA)
            label_anchor = tuple(np.asarray(poly[0], dtype=np.int32))
        else:
            cv.rectangle(overlay, (x, y), (x + bw, y + bh), color, -1)
            out = cv.addWeighted(overlay, 0.25, out, 0.75, 0)
            cv.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
            label_anchor = (x, y)

        # label text
        txt = f'{p["label"]} ({status})'
        tx = max(0, int(label_anchor[0]) + 4)
        yy = max(18, int(label_anchor[1]) + 16)
        cv.putText(out, txt, (tx, yy), FONT, 0.45, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(out, txt, (tx, yy), FONT, 0.45, (255, 255, 255), 1, cv.LINE_AA)

    return out


def parse_np(label: str):
    # "NP2_P5" -> (2, 5)
    a, b = label.replace("NP", "").split("_P")
    return int(a), int(b)


def build_target_panel_order(ports):
    """
    Forces your desired two-column order.
    Left:  NP2_P5..NP2_P8 then NP3_P1..NP3_P8
    Right: NP1_P1..NP1_P8 then NP2_P1..NP2_P4
    """
    by_label = {p["label"]: p for p in ports}

    left_labels = [
        "NP2_P5", "NP2_P6", "NP2_P7", "NP2_P8",
        "NP3_P1", "NP3_P2", "NP3_P3", "NP3_P4",
        "NP3_P5", "NP3_P6", "NP3_P7", "NP3_P8",
    ]
    right_labels = [
        "NP1_P1", "NP1_P2", "NP1_P3", "NP1_P4",
        "NP1_P5", "NP1_P6", "NP1_P7", "NP1_P8",
        "NP2_P1", "NP2_P2", "NP2_P3", "NP2_P4",
    ]

    left = [by_label[l] for l in left_labels if l in by_label]
    right = [by_label[l] for l in right_labels if l in by_label]

    used = set([p["label"] for p in left] + [p["label"] for p in right])
    remaining = [p for p in ports if p["label"] not in used]
    remaining.sort(key=lambda p: parse_np(p["label"]))

    # Append remaining alternating left/right
    i = 0
    for p in remaining:
        if i % 2 == 0:
            left.append(p)
        else:
            right.append(p)
        i += 1

    return left, right


def build_side_panel(ports, panel_w=460, pad=20):
    box_w = (panel_w - pad * 3) // 2
    box_h = 44
    gap_y = 10

    left_col, right_col = build_target_panel_order(ports)
    rows = max(len(left_col), len(right_col))

    panel_h = pad * 2 + 180 + rows * (box_h + gap_y)
    panel = np.full((panel_h, panel_w, 3), 255, dtype=np.uint8)

    y = pad

    # Title
    cv.putText(panel, "Legend", (pad, y + 25), FONT, 0.85, (0, 0, 0), 2, cv.LINE_AA)
    y += 45

    # Legend entries
    legend_items = [
        ("occupied", "NAP PORT OCCUPIED"),
        ("vacant_with_dustcap", "NAP PORT VACANT WITH DUST CAP"),
        ("vacant_without_dustcap", "NAP PORT VACANT WITHOUT DUST CAP"),
    ]
    for k, desc in legend_items:
        c = COLORS[k]
        cv.rectangle(panel, (pad, y), (pad + 32, y + 32), c, -1)
        cv.rectangle(panel, (pad, y), (pad + 32, y + 32), (180, 180, 180), 1)
        cv.putText(panel, desc, (pad + 45, y + 22), FONT, 0.5, (0, 0, 0), 1, cv.LINE_AA)
        y += 40

    y += 15
    cv.putText(panel, "PORT STATUS LIST", (pad, y + 22), FONT, 0.7, (0, 0, 0), 2, cv.LINE_AA)
    y += 40

    start_y = y

    def draw_box(col_idx, row_idx, item):
        x0 = pad + col_idx * (box_w + pad)
        y0 = start_y + row_idx * (box_h + gap_y)

        status = item["status"]
        c = COLORS.get(status, (220, 220, 220))

        cv.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), c, -1)
        cv.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), (160, 160, 160), 1)

        label_txt = item["label"].replace("_", "-")
        cv.putText(panel, label_txt, (x0 + 12, y0 + 28), FONT, 0.6, (0, 0, 0), 2, cv.LINE_AA)

        # Optional: add NIMS alignment marker
        cmp = item.get("compare", {})
        aligned = cmp.get("aligned_with_nims", None)
        if aligned is True:
            mark = "OK"
        elif aligned is False:
            mark = "X"
        else:
            mark = "?"
        cv.putText(panel, mark, (x0 + box_w - 28, y0 + 28), FONT, 0.7, (0, 0, 0), 2, cv.LINE_AA)

    for r in range(rows):
        if r < len(left_col):
            draw_box(0, r, left_col[r])
        if r < len(right_col):
            draw_box(1, r, right_col[r])

    return panel


# =========================
# NIMS: SQLite integration
# =========================
def nims_connect(db_path: str):
    return sqlite3.connect(db_path)


def nims_get_port_simple(con, nap_code: str, port_label: str):
    """Fetch NIMS row.

    Supports the current DB column `nap_container` plus older databases that
    still used `nap_code`. The function name/CLI argument remains `nap_code`
    for backward compatibility with existing audit commands.
    """
    cur = con.cursor()
    cols = [r[1] for r in cur.execute("PRAGMA table_info(nims_ports)").fetchall()]
    container = "ACC001 LP1 NP1-3" if (nap_code or "").strip() == "ACC001 LP1 NP1" else nap_code
    if "nap_container" in cols:
        cur.execute("""
            SELECT nap_container, splitter, port_label, port_number, splitter_output_suffix,
                   port_status, account_number, client_name, updated_at
            FROM nims_ports
            WHERE nap_container = ? AND port_label = ?;
        """, (container, port_label))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "nap_container": row[0],
            "nap_code": row[0],
            "splitter": row[1],
            "port_label": row[2],
            "port_number": row[3],
            "suffix": row[4],
            "port_status": row[5],
            "account_number": row[6],
            "client_name": row[7],
            "updated_at": row[8],
        }
    cur.execute("""
        SELECT nap_code, port_label, port_number, splitter_output_suffix,
               port_status, account_number, client_name, updated_at
        FROM nims_ports
        WHERE nap_code = ? AND port_label = ?;
    """, (nap_code, port_label))
    row = cur.fetchone()
    if not row:
        return None
    return {
        "nap_code": row[0],
        "port_label": row[1],
        "port_number": row[2],
        "suffix": row[3],
        "port_status": row[4],
        "account_number": row[5],
        "client_name": row[6],
        "updated_at": row[7],
    }



def map_ai_to_nims(ai_status: str) -> str:
    # AI status classes -> NIMS occupancy category for comparison.
    # NIMS semantics for this thesis prototype:
    #   ACTIVE   = occupied port
    #   AVAILABLE/RESERVED = physically vacant port
    if ai_status == "occupied":
        return "OCCUPIED"
    if ai_status in ("vacant_with_dustcap", "vacant_without_dustcap"):
        return "VACANT"
    return "UNKNOWN"


def map_nims_to_occupancy(nims_status: str | None) -> str:
    status = (nims_status or "").upper()
    if status == "ACTIVE":
        return "OCCUPIED"
    if status in ("AVAILABLE", "RESERVED"):
        return "VACANT"
    return "UNKNOWN"


def compare_ai_vs_nims(ai_status: str, nims_status: str):
    ai_occupancy = map_ai_to_nims(ai_status)
    nims_occupancy = map_nims_to_occupancy(nims_status)
    aligned = (ai_occupancy == nims_occupancy)
    return {
        "ai_as_nims": ai_occupancy,
        "nims_as_occupancy": nims_occupancy,
        "aligned_with_nims": aligned,
        "mismatch_type": None if aligned else f"AI={ai_occupancy} vs NIMS={nims_occupancy} ({nims_status})"
    }


# =========================
# MAIN
# =========================
def main(
    image_path,
    db_path,
    nap_code,
    out_path="audit_output.jpg",
    export_json="audit_output.json",
    calib_path=None,
    cls_model_path=None,
    pose_model_path=None,
):
    # Load models. Relative paths are resolved from the project root so the same
    # code works whether called by CLI, uvicorn/mobile API, or tests from another cwd.
    selected_pose_model = _resolve_project_path(pose_model_path or POSE_MODEL)
    selected_cls_model = _resolve_project_path(cls_model_path or CLS_MODEL)
    print(f"[INFO] Pose model: {selected_pose_model}")
    print(f"[INFO] Port classifier: {selected_cls_model}")
    pose = YOLO(selected_pose_model)
    cls = YOLO(selected_cls_model)

    # Camera intrinsics
    selected_calib_path = calib_path or CALIB_PATH
    intr = CameraIntrinsics.from_npz_or_yaml(selected_calib_path)

    # Read image
    img = cv.imread(image_path, cv.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    # 1) side_points from pose model
    # IMPORTANT: overlay_ports_from_side() works on the UNDISTORTED image.
    # Predict keypoints on the same undistorted coordinate frame; otherwise the
    # TL→TR / BL→BR angle and the ROI overlay can visibly drift/misalign.
    img_for_pose = undistort(img, intr.K, intr.dist)
    side_points, pose_detection_confidence = predict_side_points(pose, img_for_pose)
    if side_points is None:
        raise RuntimeError("Pose model failed: no keypoints detected.")

    # 1b) Validate the 4-point localization and conservatively refine it when
    # local corner/edge evidence improves the geometry score. This protects crop
    # generation because all 24 projected ROIs depend on these four points.
    predicted_side_points = side_points.copy()
    predicted_pose_quality = geometry_metrics(predicted_side_points, intr.K, intr.dist, rows=12)
    refined_side_points = refine_corners_subpix(img_for_pose, predicted_side_points)
    refined_pose_quality = geometry_metrics(refined_side_points, intr.K, intr.dist, rows=12)
    selected_side_points_source = "predicted"
    if refined_pose_quality["score_lower_is_better"] < predicted_pose_quality["score_lower_is_better"] - 2.0:
        side_points = refined_side_points
        selected_side_points_source = "refined"
    selected_pose_quality = refined_pose_quality if selected_side_points_source == "refined" else predicted_pose_quality

    print(
        "[INFO] 4-point localization:",
        f"selected={selected_side_points_source}",
        f"needs_review={selected_pose_quality.get('needs_review')}",
        f"score={selected_pose_quality.get('score_lower_is_better')}",
        f"flags={selected_pose_quality.get('flags')}",
    )

    # 2) Get bbox_2d per port from geometry pipeline
    und, port_data_list, pose_data = overlay_ports_from_side(
        img_bgr=img,
        K=intr.K,
        dist=intr.dist,
        cols=2,
        rows=12,
        draw_depth=False,
        side_points=side_points,
    )
    # Clean undistorted frame (no port overlays) — stored by overlay_ports_from_side
    clean_und = pose_data.pop("_clean_und", None)

    # 3) DB connect
    con = nims_connect(db_path)

    # 4) Crop all ROIs first, classify valid crops in one batch, then compare vs NIMS.
    #    This preserves the original per-port order while avoiding 24 separate
    #    classifier model calls per NAP image.
    h, w = und.shape[:2]
    prepared_ports = []
    valid_crops = []
    valid_indices = []
    for p in port_data_list:
        x, y, bw, bh = clamp_bbox(p["bbox_2d"], w, h)
        if "roi_poly_2d" in p:
            crop = rotated_roi_crop(und, p["roi_poly_2d"])
        else:
            crop = und[y:y + bh, x:x + bw].copy()

        prepared = {
            "source": p,
            "bbox_2d": [x, y, bw, bh],
            "status": "vacant_without_dustcap",
            "conf": 0.0,
        }
        if crop.size != 0 and crop.shape[0] >= 5 and crop.shape[1] >= 5:
            valid_indices.append(len(prepared_ports))
            valid_crops.append(crop)
        prepared_ports.append(prepared)

    for prepared_idx, (status, conf) in zip(valid_indices, classify_crops_batched(cls, valid_crops)):
        prepared_ports[prepared_idx]["status"] = status
        prepared_ports[prepared_idx]["conf"] = conf

    ports = []
    for prepared in prepared_ports:
        p = prepared["source"]
        status = prepared["status"]
        conf = prepared["conf"]
        nims_row = nims_get_port_simple(con, nap_code, p["label"])
        if nims_row is None:
            compare = {
                "ai_as_nims": map_ai_to_nims(status),
                "aligned_with_nims": False,
                "mismatch_type": "NIMS_MISSING"
            }
            nims_status = None
        else:
            nims_status = nims_row["port_status"]
            compare = compare_ai_vs_nims(status, nims_status)

        ports.append({
            "label": p["label"],
            "bbox_2d": prepared["bbox_2d"],
            "roi_poly_2d": p.get("roi_poly_2d"),
            "status": status,
            "conf": conf,
            "nims": nims_row,
            "compare": compare
        })

    con.close()

    # 5) Draw overlay image (left)
    overlay_img = draw_port_overlay(und, ports)

    # 6) Build side panel (right)
    ports_sorted = sorted(ports, key=lambda it: parse_np(it["label"]))
    panel = build_side_panel(ports_sorted, panel_w=460)

    # 7) Combine and save
    H = max(overlay_img.shape[0], panel.shape[0])
    combined = np.hstack([pad_to_h(overlay_img, H), pad_to_h(panel, H)])
    cv.imwrite(out_path, combined)

    base, ext = os.path.splitext(out_path)

    # 7b) Save truly clean undistorted image (no overlays at all)
    clean_out_path = f"{base}_clean{ext}"
    if clean_und is not None:
        cv.imwrite(clean_out_path, clean_und)
    else:
        clean_und = und  # fallback (shouldn't happen)
        cv.imwrite(clean_out_path, clean_und)

    # 7c) Save guidance image: clean background + arrow pointing to recommended port.
    #     Recommended = first port that AI sees as vacant AND NIMS says AVAILABLE.
    from app.nap_grid_axes import draw_guidance_arrow
    guidance_out_path = None
    recommended_label = None
    for p in sorted(ports, key=lambda x: parse_np(x.get("label", ""))):
        ai_vacant = p.get("status", "") in ("vacant_without_dustcap", "vacant_with_dustcap")
        nims_avail = (p.get("nims") or {}).get("port_status") == "AVAILABLE"
        if ai_vacant and nims_avail:
            recommended_label = p["label"]
            break
    if recommended_label:
        guidance_img = draw_guidance_arrow(clean_und, port_data_list, recommended_label)
        guidance_out_path = f"{base}_guidance{ext}"
        cv.imwrite(guidance_out_path, guidance_img)

    # 8) Export JSON
    data = {
        "image": os.path.basename(image_path),
        "clean_image_path": clean_out_path,
        "guidance_image_path": guidance_out_path,
        "recommended_port_label": recommended_label,
        "nap_code": nap_code,
        "calibration": {
            "path": selected_calib_path,
            "image_size": list(intr.image_size),
        },
        "models": {
            "pose_model": selected_pose_model,
            "port_classifier_model": selected_cls_model,
            "class_names": CLASS_NAMES,
        },
        "pose": pose_data,
        "pose_quality": {
            "keypoint_order": ["TR", "BR", "BL", "TL"],
            "detection_confidence": pose_detection_confidence,
            "predicted_points": np.round(predicted_side_points, 2).tolist(),
            "predicted_metrics": predicted_pose_quality,
            "refined_points": np.round(refined_side_points, 2).tolist(),
            "refined_metrics": refined_pose_quality,
            "selected_points_source": selected_side_points_source,
            "selected_points": np.round(side_points, 2).tolist(),
            "selected_metrics": selected_pose_quality,
        },
        "ports": ports
    }
    with open(export_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("[OK] Saved:", out_path)
    print("[OK] JSON :", export_json)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--nap_code", required=True)
    ap.add_argument("--out", default="audit_output.jpg")
    ap.add_argument("--json", default="audit_output.json")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--cls_model", default=None, help="Override port-status classifier .pt path")
    ap.add_argument("--pose_model", default=None, help="Override side-face pose model .pt path")
    args = ap.parse_args()

    main(
        image_path=args.image,
        db_path=args.db,
        nap_code=args.nap_code,
        out_path=args.out,
        export_json=args.json,
        calib_path=args.calib,
        cls_model_path=args.cls_model,
        pose_model_path=args.pose_model,
    )
