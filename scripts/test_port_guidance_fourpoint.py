#!/usr/bin/env python3
"""Test the port-guidance geometry using ground-truth four-point labels.

Drives the exact same geometry used by run_full_audit.py and the mobile app
(overlay_ports_from_side + draw_guidance_arrow), but anchored on hand-labeled
CVAT `nap_face` polygons instead of the pose model. This isolates the guidance
logic: if the projected grid / arrow is off by a port row here, the bug is in
the geometry pipeline; if it is correct here, the offset seen in the field
comes from the pose prediction or the app-side drawing.

Outputs per image (in --output-dir):
  <stem>_grid.jpg      full projected 24-port grid + labels (geometry overlay)
  <stem>_guide_<PORT>.jpg   clean image + guidance arrow to each --arrow-to port
  <stem>_centers.json  projected port centers + face polygons for measurement

Usage:
  python scripts/test_port_guidance_fourpoint.py                      # 3 random val images
  python scripts/test_port_guidance_fourpoint.py --image 20250921_153545.jpg
  python scripts/test_port_guidance_fourpoint.py --arrow-to NP1_P1 --arrow-to NP3_P8
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import types
import zipfile
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv
import numpy as np

# app.nap_grid_axes loads a YOLO model at import time; geometry-only use needs
# no model, so stub ultralytics exactly like the CVAT generators do.
if "ultralytics" not in sys.modules:
    dummy = types.ModuleType("ultralytics")
    dummy.YOLO = lambda *a, **k: None
    sys.modules["ultralytics"] = dummy

import app.nap_grid_axes as nga  # noqa: E402
from app.nap_grid_axes import (  # noqa: E402
    CameraIntrinsics,
    draw_guidance_arrow,
    overlay_ports_from_side,
)
from scripts.generate_dataset3_traditional_roi_boxes_cvat import (  # noqa: E402
    convert_cvat_face_to_audit_order,
    parse_points,
    undistort_points_for_overlay,
)

DEFAULT_FOURPOINT_ZIP = PROJECT_ROOT / "dataset/validation/four_point_annotation_validation_dataset_V3.zip"
DEFAULT_CALIB = PROJECT_ROOT / "calibration/S26ultra20260421_calibration.npz"


def load_annotations(zip_path: Path) -> tuple[zipfile.ZipFile, dict[str, list[tuple[float, float]]]]:
    zf = zipfile.ZipFile(zip_path)
    xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
    root = ET.fromstring(zf.read(xml_names[0]))
    faces: dict[str, list[tuple[float, float]]] = {}
    for im in root.findall("image"):
        name = Path(im.get("name", "")).name
        nap = im.find("polygon[@label='nap_face']")
        if nap is not None:
            faces[name] = parse_points(nap.get("points", ""))
    return zf, faces


def read_image_from_zip(zf: zipfile.ZipFile, basename: str) -> np.ndarray | None:
    for n in zf.namelist():
        if Path(n).name == basename and n.lower().endswith((".jpg", ".jpeg", ".png")):
            data = np.frombuffer(zf.read(n), dtype=np.uint8)
            return cv.imdecode(data, cv.IMREAD_COLOR)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fourpoint-zip", default=str(DEFAULT_FOURPOINT_ZIP))
    ap.add_argument("--calibration", default=str(DEFAULT_CALIB))
    ap.add_argument("--image", action="append", default=None, help="Image basename(s) from the zip; default = --sample random picks")
    ap.add_argument("--sample", type=int, default=3, help="Number of random images when --image not given")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arrow-to", action="append", default=None, help="Port label(s) for the guidance arrow (default: NP1_P1, NP2_P5, NP3_P8)")
    ap.add_argument("--sweep-bottom-margin", default=None, help="Comma-separated bottom margins in mm (e.g. 0,4,6,8) — renders one color-coded grid per margin instead of the normal outputs")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    arrow_targets = args.arrow_to or ["NP1_P1", "NP2_P5", "NP3_P8"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / f"guidance_fourpoint_test_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    intr = CameraIntrinsics.from_npz_or_yaml(str(Path(args.calibration)))
    zf, faces = load_annotations(Path(args.fourpoint_zip))
    print(f"[INFO] {len(faces)} labeled images in {args.fourpoint_zip}")

    if args.image:
        names = args.image
    else:
        rng = random.Random(args.seed)
        names = rng.sample(sorted(faces), min(args.sample, len(faces)))

    for basename in names:
        if basename not in faces:
            print(f"[SKIP] {basename}: no nap_face annotation")
            continue
        bgr = read_image_from_zip(zf, basename)
        if bgr is None:
            print(f"[SKIP] {basename}: image not found in zip")
            continue

        # Same corner handling as the dataset generators: geometric TR,BR,BL,TL
        # ordering, then one undistortion pass on the points.
        side_pts = convert_cvat_face_to_audit_order(faces[basename])
        side_pts_und = undistort_points_for_overlay(side_pts, bgr.shape, intr.K, intr.dist)

        if args.sweep_bottom_margin:
            margins = [float(v) for v in args.sweep_bottom_margin.split(",")]
            colors = [(60, 60, 255), (60, 200, 255), (60, 255, 60), (255, 160, 60), (255, 60, 255)]
            saved_margin = nga.SIDE_BOTTOM_MARGIN_MM
            base = None
            stem = Path(basename).stem
            for mi, margin in enumerate(margins):
                nga.SIDE_BOTTOM_MARGIN_MM = margin
                _, pdata, pmeta = overlay_ports_from_side(
                    bgr, intr.K, intr.dist, cols=2, rows=12, draw_depth=False,
                    side_points=side_pts_und,
                )
                if base is None:
                    base = pmeta.pop("_clean_und").copy()
                color = colors[mi % len(colors)]
                for p in pdata:
                    pts = np.asarray(p["port_face_pts_2d"], dtype=np.int32).reshape(-1, 1, 2)
                    cv.polylines(base, [pts], True, color, 2, cv.LINE_AA)
                cv.putText(base, f"bottom margin {margin:g} mm", (30, 60 + 42 * mi),
                           cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv.LINE_AA)
                cv.putText(base, f"bottom margin {margin:g} mm", (30, 60 + 42 * mi),
                           cv.FONT_HERSHEY_SIMPLEX, 1.2, color, 2, cv.LINE_AA)
            nga.SIDE_BOTTOM_MARGIN_MM = saved_margin
            cv.imwrite(str(out_dir / f"{stem}_margin_sweep.jpg"), base)
            print(f"[OK] {basename}: margin sweep {margins} written")
            continue

        grid_img, port_data, pose_data = overlay_ports_from_side(
            bgr, intr.K, intr.dist, cols=2, rows=12, draw_depth=False,
            side_points=side_pts_und,
        )
        clean_und = pose_data.pop("_clean_und")

        stem = Path(basename).stem
        cv.imwrite(str(out_dir / f"{stem}_grid.jpg"), grid_img)

        for target in arrow_targets:
            try:
                guide = draw_guidance_arrow(clean_und, port_data, target)
                cv.imwrite(str(out_dir / f"{stem}_guide_{target}.jpg"), guide)
            except ValueError as exc:
                print(f"[WARN] {basename}: {exc}")

        centers = {
            p["label"]: {
                "port_center_2d": p["port_center_2d"],
                "port_face_pts_2d": p["port_face_pts_2d"],
            }
            for p in port_data
        }
        (out_dir / f"{stem}_centers.json").write_text(json.dumps(centers, indent=1))
        print(f"[OK] {basename}: grid + {len(arrow_targets)} guidance images written")

    print(f"[DONE] Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
