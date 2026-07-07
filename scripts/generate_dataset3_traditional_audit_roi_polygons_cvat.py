#!/usr/bin/env python3
"""Generate CVAT inspection package using the exact audit ROI polygons.

This package is for visual inspection of the classifier ROI used by run_full_audit.py:
- run_full_audit crops p["roi_poly_2d"] with rotated_roi_crop(), not the axis-aligned bbox only.
- Source images are clean undistorted images, because overlay_ports_from_side() returns ROI coords in that frame.
- Source 4-point nap_face CVAT polygons are converted from original-image pixels into the same undistorted frame before geometry generation.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# app.nap_grid_axes imports ultralytics for CLI/model prediction, but this generator
# only reuses deterministic geometry functions with provided side_points. Avoid
# requiring ultralytics in the lightweight generation environment.
if "ultralytics" not in sys.modules:
    dummy_ultra = types.ModuleType("ultralytics")
    dummy_ultra.YOLO = lambda *args, **kwargs: None
    sys.modules["ultralytics"] = dummy_ultra

from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side
from scripts.generate_dataset3_traditional_roi_boxes_cvat import (
    add_text,
    build_cvat_root,
    convert_cvat_face_to_audit_order,
    load_port_config,
    parse_points,
    prettify_xml,
    resolve_image_source,
    shift_box_inside,
    t_config_for_image,
    undistort_points_for_overlay,
)


def fallback_status_for_relative(relative_port_number: int) -> str:
    """Default validation status rule when no workbook/status source is supplied.

    Sir Master Chief's validation-set rule:
    - relative ports 1..12  -> occupied
    - relative ports 13..24 -> vacant_without_dustcap
    """
    return "occupied" if 1 <= relative_port_number <= 12 else "vacant_without_dustcap"


def load_status_by_image_from_zip(zip_path: Path) -> dict[str, dict[str, str]]:
    """Read per-image, per-port status from a CVAT zip with labeled `port` polygons.

    Unlike the xlsx workbook (status shared across all lighting variants of the same
    T-config), this keys status directly by image basename, for datasets like
    dataset/validation/traditional_validation_dataset.zip where every image is its own
    unique physical setup with no shared T-config.
    """
    status_by_image: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(zip_path) as z:
        xml_names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        if not xml_names:
            raise FileNotFoundError(f"No annotations XML found in {zip_path}")
        root = ET.fromstring(z.read(xml_names[0]))
    for im in root.findall("image"):
        basename = Path(im.get("name", "")).name
        port_status: dict[str, str] = {}
        for poly in im.findall("polygon[@label='port']"):
            attrs = {a.get("name"): (a.text or "") for a in poly.findall("attribute")}
            splitter = attrs.get("splitter")
            port_number = attrs.get("port_number")
            status = attrs.get("status")
            if splitter and port_number and status:
                port_status[f"NP{splitter}_P{port_number}"] = status
        status_by_image[basename] = port_status
    return status_by_image


def attrs_from_port_id(port_id: str) -> dict[str, str]:
    splitter = int(port_id.split("_")[0].replace("NP", ""))
    port_number = int(port_id.split("_")[1].replace("P", ""))
    relative_port_number = (splitter - 1) * 8 + port_number
    column = "1" if port_number <= 4 else "2"
    return {
        "column": str(column),
        "splitter": str(splitter),
        "splitter_number": str(splitter),
        "splitter_port": str(port_number),
        "port_number": str(port_number),
        "relative_port_number": str(relative_port_number),
        "port_id": port_id,
    }

from scripts.generate_dataset3_traditional_roi_boxes_2d_cvat import roi_boxes_from_face as stable_2d_roi_boxes_from_face


def polygon_points_text(poly) -> str:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return ";".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def draw_overlay(image_path: Path, rows, out_path: Path):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 26)
    except Exception:
        font = None
    for row in rows:
        poly = [(float(x), float(y)) for x, y in row["poly"]]
        draw.line(poly + [poly[0]], fill=(0, 255, 80), width=5)
        xtl, ytl, xbr, ybr = row["xtl"], row["ytl"], row["xbr"], row["ybr"]
        draw.rectangle([xtl, ytl, xbr, ybr], outline=(255, 80, 80), width=2)
        draw.text((xtl + 4, ytl + 4), row["relative_port_number"], fill=(255, 255, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)


def build_polygon_root(task_name: str, image_count: int, source_note: str) -> ET.Element:
    root = build_cvat_root(task_name, image_count, source_note)
    # Mark label as polygon in metadata for clarity. CVAT primarily follows the actual shape elements.
    type_el = root.find("./meta/task/labels/label/type")
    if type_el is not None:
        type_el.text = "polygon"
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fourpoint-zip", required=True)
    # Must be the RAW (distorted, camera-original) images the nap_face polygons were
    # annotated on. overlay_ports_from_side() undistorts internally exactly once; the
    # side_points are also undistorted exactly once before being passed in. Pointing
    # this at an already-undistorted directory (e.g. an older "images_cvat" export)
    # silently double-undistorts the image while the points only account for a single
    # pass, producing a positional mismatch that grows with distance from the image
    # center/anchor point.
    # Left blank by default: resolve_image_source() already finds the raw images bundled
    # inside --fourpoint-zip itself (under "images/<name>"), so a separately-maintained
    # raw image folder is no longer required. Only pass this if your raw images live
    # somewhere other than inside the fourpoint zip.
    ap.add_argument("--images-dir", default="")
    ap.add_argument("--xlsx", default=None)
    ap.add_argument("--status-source-zip", default=None, help="CVAT zip with labeled `port` polygons (status/splitter/port_number attributes) keyed per-image, e.g. dataset/validation/traditional_validation_dataset.zip. Alternative to --xlsx for datasets without shared T-configs.")
    ap.add_argument("--calibration", default="calibration/S26ultra20260421_calibration.npz")
    ap.add_argument("--output-dir", default="outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_20260704")
    ap.add_argument("--task-name", default="TRAIN SET FOR TRADITIONAL DETECTION - AUDIT ROI INSPECTION")
    ap.add_argument("--overlay-count", type=int, default=24)
    ap.add_argument("--expected-images", type=int, default=None)
    args = ap.parse_args()

    fourpoint_zip = Path(args.fourpoint_zip)
    if not fourpoint_zip.is_absolute():
        fourpoint_zip = PROJECT_ROOT / fourpoint_zip
    images_dir = PROJECT_ROOT / args.images_dir
    xlsx = PROJECT_ROOT / args.xlsx if args.xlsx else None
    status_source_zip = PROJECT_ROOT / args.status_source_zip if args.status_source_zip else None
    calib = PROJECT_ROOT / args.calibration
    out_dir = PROJECT_ROOT / args.output_dir
    out_images = out_dir / "images_cvat"
    out_overlays = out_dir / "qa_overlays"
    extracted_dir = out_dir / "_fourpoint_source"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_images.mkdir(parents=True, exist_ok=True)
    out_overlays.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(fourpoint_zip) as z:
        z.extractall(extracted_dir)
    ann_candidates = sorted(extracted_dir.rglob("annotations.xml"))
    if not ann_candidates:
        raise FileNotFoundError(f"No annotations.xml found after extracting {fourpoint_zip}")
    # Prefer the source four-point annotation XML containing nap_face polygons.
    src_ann = ann_candidates[0]
    for cand in ann_candidates:
        try:
            cand_root = ET.parse(cand).getroot()
            if cand_root.find(".//polygon[@label='nap_face']") is not None:
                src_ann = cand
                break
        except Exception:
            continue
    src_root = ET.parse(src_ann).getroot()
    src_images = src_root.findall("image")
    if args.expected_images is not None and len(src_images) != args.expected_images:
        raise RuntimeError(f"Expected {args.expected_images} source images, got {len(src_images)}")

    intr = CameraIntrinsics.from_npz_or_yaml(str(calib))
    if xlsx is not None:
        port_config = load_port_config(xlsx)
        ports_meta = port_config["ports"]
        status_by_cfg = port_config["status_by_cfg"]
    else:
        ports_meta = None
        status_by_cfg = {}
    status_by_image = load_status_by_image_from_zip(status_source_zip) if status_source_zip is not None else {}

    root_poly = build_polygon_root(args.task_name, len(src_images), "run_full_audit.py-compatible roi_poly_2d polygons")
    root_box = build_cvat_root("TRAIN SET FOR TRADITIONAL DETECTION - AUDIT ROI BOX WRAPPERS", len(src_images), "Axis-aligned wrappers around audit roi_poly_2d polygons")

    manifest_rows = []
    bad = []
    status_counts = Counter(); col_counts = Counter(); split_counts = Counter(); rel_counts = Counter(); source_counts = Counter()

    for idx, src_im in enumerate(src_images):
        src_name = src_im.get("name", "")
        basename = Path(src_name).name
        nap = src_im.find("polygon[@label='nap_face']")
        if nap is None:
            bad.append((basename, "missing nap_face")); continue
        face_pts = parse_points(nap.get("points", ""))
        img_src = resolve_image_source(src_name, images_dir, extracted_dir)
        if img_src is None:
            bad.append((basename, "missing image")); continue
        bgr = cv.imread(str(img_src))
        if bgr is None:
            bad.append((basename, "cv.imread failed")); continue

        # CVAT nap_face is on the original image. run_full_audit predicts corners on img_for_pose = undistort(img).
        # Therefore convert anchor points into that undistorted frame before calling overlay_ports_from_side().
        side_points_distorted = convert_cvat_face_to_audit_order(face_pts)
        side_points = undistort_points_for_overlay(side_points_distorted, bgr.shape, intr.K, intr.dist)

        try:
            audit_img_bgr, port_data, meta = overlay_ports_from_side(
                bgr, intr.K, intr.dist, cols=2, rows=12, draw_depth=False, side_points=side_points
            )
            clean_bgr = meta.get("_clean_und", audit_img_bgr)
            geometry_source = "run_full_audit_roi_poly_2d_from_undistorted_anchor"
        except Exception as e:
            clean_bgr = cv.undistort(bgr, intr.K, intr.dist)
            fallback_boxes = stable_2d_roi_boxes_from_face(face_pts, clean_bgr.shape[1], clean_bgr.shape[0])
            port_data = []
            for fb in fallback_boxes:
                port_data.append({
                    "bbox_2d": [fb["xtl"], fb["ytl"], fb["xbr"] - fb["xtl"], fb["ybr"] - fb["ytl"]],
                    "roi_poly_2d": fb.get("poly", []),
                })
            geometry_source = f"fallback_2d_after_exception_{type(e).__name__}"

        if len(port_data) != 24:
            bad.append((basename, f"port_data len {len(port_data)}")); continue

        out_img = out_images / basename
        cv.imwrite(str(out_img), clean_bgr)
        height, width = clean_bgr.shape[:2]
        im_poly = add_text(root_poly, "image", id=str(idx), name=basename, width=str(width), height=str(height))
        im_box = add_text(root_box, "image", id=str(idx), name=basename, width=str(width), height=str(height))
        cfg = t_config_for_image(Path(basename).stem)
        overlay_rows = []

        for j, port in enumerate(port_data):
            port_id = port.get("label")
            if not port_id:
                bad.append((basename, f"missing port_id at index={j}")); continue
            meta = attrs_from_port_id(port_id)
            if status_by_image:
                status = status_by_image.get(basename, {}).get(port_id, "unknown")
            elif status_by_cfg:
                status = status_by_cfg.get(cfg, {}).get(port_id, "unknown")
            else:
                status = fallback_status_for_relative(int(meta["relative_port_number"]))
            attrs = {"status": status, **meta}
            poly = port.get("roi_poly_2d") or []
            if len(poly) != 4:
                bad.append((basename, f"missing roi_poly port_id={port_id}")); continue
            pts = np.asarray(poly, dtype=np.float64).reshape(4, 2)
            # Keep polygon points within CVAT image bounds for import/inspection stability.
            pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
            xtl, ytl = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            xbr, ybr = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            xtl, ytl, xbr, ybr = shift_box_inside(xtl, ytl, xbr - xtl, ybr - ytl, width, height)

            pel = add_text(im_poly, "polygon", label="port", source="manual", occluded="0", points=polygon_points_text(pts), z_order="0")
            bel = add_text(im_box, "box", label="port", source="manual", occluded="0", xtl=f"{xtl:.2f}", ytl=f"{ytl:.2f}", xbr=f"{xbr:.2f}", ybr=f"{ybr:.2f}", z_order="0")
            for el in (pel, bel):
                for k in ["status", "column", "splitter", "splitter_number", "splitter_port", "port_number", "relative_port_number", "port_id"]:
                    add_text(el, "attribute", attrs[k], name=k)

            row = {
                "image": basename, "config": cfg, **attrs,
                "xtl": round(xtl, 2), "ytl": round(ytl, 2), "xbr": round(xbr, 2), "ybr": round(ybr, 2),
                "roi_poly_2d": json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in pts.tolist()]),
                "geometry_source": geometry_source,
                "source_nap_face_points_original": ";".join(f"{x:.2f},{y:.2f}" for x, y in face_pts),
                "source_side_points_undistorted_TR_BR_BL_TL": json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in side_points.tolist()]),
            }
            manifest_rows.append(row); overlay_rows.append({**row, "poly": pts.tolist()})
            status_counts[attrs["status"]] += 1; col_counts[attrs["column"]] += 1; split_counts[attrs["splitter"]] += 1; rel_counts[attrs["relative_port_number"]] += 1; source_counts[geometry_source] += 1

        if idx < args.overlay_count:
            draw_overlay(out_img, overlay_rows, out_overlays / f"{idx:03d}_{Path(basename).stem}_audit_roi_poly.jpg")

    if bad:
        raise RuntimeError(f"Bad records: {bad[:10]} total={len(bad)}")

    xml_poly_path = out_dir / "annotations_audit_roi_polygons.xml"
    xml_box_path = out_dir / "annotations_audit_roi_box_wrappers.xml"
    xml_poly_path.write_text(prettify_xml(root_poly), encoding="utf-8")
    xml_box_path.write_text(prettify_xml(root_box), encoding="utf-8")

    manifest_path = out_dir / "manifest.csv"
    fieldnames = [
        "image", "config", "status", "column", "splitter", "splitter_number", "splitter_port", "port_number", "relative_port_number", "port_id",
        "xtl", "ytl", "xbr", "ybr", "roi_poly_2d", "geometry_source", "source_nap_face_points_original", "source_side_points_undistorted_TR_BR_BL_TL",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader(); w.writerows(manifest_rows)

    readme = out_dir / "CVAT_IMPORT_README.md"
    readme.write_text(f"""# CVAT import: audit ROI inspection

This package was generated from `run_full_audit.py` logic.

Important correction:
- `run_full_audit.py` classifies/crops `roi_poly_2d` using `rotated_roi_crop()`.
- The polygon XML is therefore the best import for inspecting whether the true ROI captures the FIC/port correctly.
- The box XML is only an axis-aligned wrapper around the same polygon, useful if you need rectangle-style object detection later.

## Import for visual inspection
1. In CVAT, create a new task named: `{args.task_name}`
2. Add label: `port`.
3. Add attributes on `port`:
   - `status`: select: occupied, vacant_with_dustcap, vacant_without_dustcap, unknown
   - `column`: select: 1, 2
   - `splitter`: select: 1, 2, 3
   - `splitter_number`: select: 1, 2, 3
   - `splitter_port`: select: 1, 2, 3, 4, 5, 6, 7, 8
   - `port_number`: select: 1, 2, 3, 4, 5, 6, 7, 8
   - `relative_port_number`: select: 1 through 24
   - `port_id`: text
4. Upload all images from: `{out_images}`
5. Open the task, then use **Actions → Upload annotations**.
6. Format: **CVAT for images 1.1**
7. Upload: `{xml_poly_path}`

## Attribute mapping used
- `column`, `splitter`, `port_number`, `relative_port_number` are read directly from the
  `Sheet1` NAP port configuration workbook per `port_id` (not derived from a formula).
- Right column = `1`, left column = `2`.
- `splitter` / `splitter_number` = 1 to 3; splitter 1 is entirely column 1, splitter 3 is
  entirely column 2, splitter 2 straddles both (ports 1-4 column 1, ports 5-8 column 2).
- `port_number` / `splitter_port` = 1 to 8, resets every splitter.
- `relative_port_number` = 1 to 24, matching the physical row order the geometry pipeline
  (`labels_right_then_left_by_8` in `app/nap_grid_axes.py`) already emits per port.

## Optional rectangle import
If you want rectangle wrappers instead of the real rotated ROI polygons, import:
`{xml_box_path}`
""", encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(xml_poly_path, xml_poly_path.name)
        z.write(xml_box_path, xml_box_path.name)
        z.write(manifest_path, "manifest.csv")
        z.write(readme, "CVAT_IMPORT_README.md")
        for img in sorted(out_images.glob("*.jpg")):
            z.write(img, f"images_cvat/{img.name}")
        for ov in sorted(out_overlays.glob("*.jpg")):
            z.write(ov, f"qa_overlays/{ov.name}")

    print(json.dumps({
        "output_dir": str(out_dir),
        "zip": str(zip_path),
        "images": len(list(out_images.glob("*.jpg"))),
        "polygon_xml": str(xml_poly_path),
        "box_xml": str(xml_box_path),
        "xml_images": len(root_poly.findall("image")),
        "polygons": len(root_poly.findall('.//polygon[@label="port"]')),
        "boxes": len(root_box.findall('.//box[@label="port"]')),
        "manifest_rows": len(manifest_rows),
        "qa_overlays": len(list(out_overlays.glob("*.jpg"))),
        "status_counts": dict(status_counts),
        "column_counts": dict(col_counts),
        "splitter_counts": dict(split_counts),
        "relative_unique": len(rel_counts),
        "geometry_source_counts": dict(source_counts),
    }, indent=2))


if __name__ == "__main__":
    main()
