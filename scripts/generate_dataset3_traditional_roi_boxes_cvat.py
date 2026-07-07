#!/usr/bin/env python3
"""Generate audit-style ROI box CVAT annotations from 4-point nap_face annotations.

This fixes the earlier polygon subdivision mistake. The 4-point nap_face is used
only as a side-face anchor. For every image, the project audit geometry projects
24 port/FIC ROI regions and exports CVAT <box> objects with requested attributes.

Important:
- Uses project .venv because cv2/numpy are required.
- Produces undistorted images to match the audit geometry coordinate system.
- Label is `port` with box shape.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side
from scripts.generate_dataset3_traditional_roi_boxes_2d_cvat import roi_boxes_from_face as stable_2d_roi_boxes_from_face

VALID_STATUS_VALUES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap", "unknown"]
NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def add_text(parent: ET.Element, tag: str, text: str | int | float | None = None, **attrs) -> ET.Element:
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def prettify_xml(root: ET.Element) -> str:
    return minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def parse_points(points: str) -> list[tuple[float, float]]:
    pts = []
    for pair in points.split(";"):
        x, y = pair.split(",")
        pts.append((float(x), float(y)))
    if len(pts) != 4:
        raise ValueError(f"Expected 4 points, got {len(pts)}: {points}")
    return pts


def load_xlsx_cells(xlsx: Path) -> dict[str, dict[str, str]]:
    with zipfile.ZipFile(xlsx) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", NS)))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        sheets: dict[str, str] = {}
        for s in wb.findall(".//a:sheet", NS):
            rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rid_to_target[rid]
            path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
            sheets[s.attrib["name"]] = path
        out: dict[str, dict[str, str]] = {}
        for name, path in sheets.items():
            root = ET.fromstring(z.read(path))
            cells = {}
            for c in root.findall(".//a:c", NS):
                ref = c.attrib.get("r", "")
                t = c.attrib.get("t")
                v = c.find("a:v", NS)
                is_el = c.find("a:is", NS)
                val = ""
                if t == "s" and v is not None:
                    val = shared[int(v.text or "0")]
                elif t == "inlineStr" and is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//a:t", NS))
                elif v is not None:
                    val = v.text or ""
                if val:
                    cells[ref] = val
            out[name] = cells
        return out


def load_status_map(xlsx: Path | None) -> dict[str, dict[str, str]]:
    """Load per-port status for every T-configuration from the NAP port configuration workbook.

    Supports two schemas:
    - Full matrix (`Sheet1`): one column per T1..T12, each genuinely distinct. This is the
      authoritative capture-time ground truth (photographer's raw configuration sheet).
    - Legacy 3-class matrix (`ThreeClass_8_8_8_Matrix`): only T1..T3, meant to be reused
      cyclically. Kept for backward compatibility with older workbooks/scripts.

    When no workbook is supplied, callers can fall back to a simple fixed mapping based on
    the relative port number.
    """
    if xlsx is None:
        return {}
    cells = load_xlsx_cells(xlsx)
    if "Sheet1" in cells:
        return _load_full_status_matrix(cells["Sheet1"])
    sheet = cells.get("ThreeClass_8_8_8_Matrix")
    if not sheet:
        raise RuntimeError("No recognized status sheet found (expected 'Sheet1' or 'ThreeClass_8_8_8_Matrix')")
    return _load_threeclass_status_matrix(sheet)


def _load_full_status_matrix(sheet: dict[str, str]) -> dict[str, dict[str, str]]:
    col_for_t: dict[str, str] = {}
    for ref, val in sheet.items():
        m = re.match(r"^([A-Z]+)1$", ref)
        if m and re.match(r"^T\d+$", val):
            col_for_t[val] = m.group(1)
    if not col_for_t:
        raise RuntimeError("No T1..T12 header columns found in row 1 of Sheet1")
    mapping: dict[str, dict[str, str]] = {t: {} for t in col_for_t}
    row = 2
    while True:
        port_id = sheet.get(f"A{row}", "").strip()
        if not port_id.startswith("NP"):
            break
        for t, col in col_for_t.items():
            status = sheet.get(f"{col}{row}", "unknown").strip()
            if status not in VALID_STATUS_VALUES:
                status = "unknown"
            mapping[t][port_id] = status
        row += 1
    for t, vals in mapping.items():
        if len(vals) != 24:
            raise RuntimeError(f"{t} has {len(vals)} statuses, expected 24")
    return mapping


def load_port_config(xlsx: Path) -> dict:
    """Load per-port physical layout (splitter/column/port_number/relative_port_number)
    and per-T-configuration status directly from the full `Sheet1` NAP port configuration
    workbook, keyed by port_id (e.g. "NP1_P5").

    Column/splitter/port_number/relative_port_number are read verbatim from the sheet,
    NOT derived from a formula: the physical NAP splits splitter 2 across both columns
    (splitter 1 is entirely column 1, splitter 3 is entirely column 2, splitter 2's ports
    1-4 are column 1 and ports 5-8 are column 2), so a per-splitter port_number<=4 rule
    only holds for splitter 2.
    """
    cells = load_xlsx_cells(xlsx)
    sheet = cells.get("Sheet1")
    if not sheet:
        raise RuntimeError("Sheet1 not found; full port-layout metadata requires the raw NAP_PORT_CONFIGURATION workbook")
    col_for_t: dict[str, str] = {}
    for ref, val in sheet.items():
        m = re.match(r"^([A-Z]+)1$", ref)
        if m and re.match(r"^T\d+$", val):
            col_for_t[val] = m.group(1)
    if not col_for_t:
        raise RuntimeError("No T1..T12 header columns found in row 1 of Sheet1")

    ports: dict[str, dict[str, int]] = {}
    status_by_cfg: dict[str, dict[str, str]] = {t: {} for t in col_for_t}
    row = 2
    while True:
        port_id = sheet.get(f"A{row}", "").strip()
        if not port_id.startswith("NP"):
            break
        ports[port_id] = {
            "splitter": int(float(sheet.get(f"B{row}", "0") or 0)),
            "column": int(float(sheet.get(f"C{row}", "0") or 0)),
            "port_number": int(float(sheet.get(f"D{row}", "0") or 0)),
            "relative_port_number": int(float(sheet.get(f"E{row}", "0") or 0)),
        }
        for t, col in col_for_t.items():
            status = sheet.get(f"{col}{row}", "unknown").strip()
            if status not in VALID_STATUS_VALUES:
                status = "unknown"
            status_by_cfg[t][port_id] = status
        row += 1
    if len(ports) != 24:
        raise RuntimeError(f"Expected 24 ports, got {len(ports)}")
    for t, vals in status_by_cfg.items():
        if len(vals) != 24:
            raise RuntimeError(f"{t} has {len(vals)} statuses, expected 24")
    return {"ports": ports, "status_by_cfg": status_by_cfg}


def _load_threeclass_status_matrix(sheet: dict[str, str]) -> dict[str, dict[str, str]]:
    mapping = {"T1": {}, "T2": {}, "T3": {}}
    for row in range(2, 26):
        port_id = sheet.get(f"A{row}", "").strip()
        if not port_id:
            continue
        for col, cfg in [("C", "T1"), ("D", "T2"), ("E", "T3")]:
            status = sheet.get(f"{col}{row}", "unknown").strip()
            if status not in VALID_STATUS_VALUES:
                status = "unknown"
            mapping[cfg][port_id] = status
    for cfg, vals in mapping.items():
        if len(vals) != 24:
            raise RuntimeError(f"{cfg} has {len(vals)} statuses, expected 24")
    return mapping


def t_config_for_image(stem: str) -> str:
    m = re.match(r"T(\d+)_", stem)
    if not m:
        return "T1"
    return f"T{int(m.group(1))}"


def attrs_for_relative(relative_port_number: int, status: str) -> dict[str, str]:
    splitter = ((relative_port_number - 1) // 8) + 1
    port_number = ((relative_port_number - 1) % 8) + 1
    column = 1 if port_number <= 4 else 2  # right=1, left=2 within each splitter
    port_id = f"NP{splitter}_P{port_number}"
    return {
        "status": status,
        "column": str(column),
        "splitter": str(splitter),
        "splitter_number": str(splitter),
        "splitter_port": str(port_number),
        "port_number": str(port_number),
        "relative_port_number": str(relative_port_number),
        "port_id": port_id,
    }


def build_cvat_root(task_name: str, image_count: int, source_note: str) -> ET.Element:
    root = ET.Element("annotations")
    add_text(root, "version", "1.1")
    meta = add_text(root, "meta")
    task = add_text(meta, "task")
    add_text(task, "id", "0")
    add_text(task, "name", task_name)
    add_text(task, "size", image_count)
    add_text(task, "mode", "annotation")
    add_text(task, "overlap", "0")
    add_text(task, "bugtracker")
    now = datetime.now().isoformat(timespec="seconds")
    add_text(task, "created", now)
    add_text(task, "updated", now)
    add_text(task, "subset", "Train")
    add_text(task, "start_frame", "0")
    add_text(task, "stop_frame", max(0, image_count - 1))
    add_text(task, "frame_filter")
    labels = add_text(task, "labels")
    port = add_text(labels, "label")
    add_text(port, "name", "port")
    add_text(port, "color", "#ff6b6b")
    add_text(port, "type", "rectangle")
    attrs_el = add_text(port, "attributes")
    attr_defs = [
        ("status", "select", "\n".join(VALID_STATUS_VALUES)),
        ("column", "select", "1\n2"),
        ("splitter", "select", "1\n2\n3"),
        ("splitter_number", "select", "1\n2\n3"),
        ("splitter_port", "select", "\n".join(str(i) for i in range(1, 9))),
        ("port_number", "select", "\n".join(str(i) for i in range(1, 9))),
        ("relative_port_number", "select", "\n".join(str(i) for i in range(1, 25))),
        ("port_id", "text", ""),
    ]
    for name, input_type, values in attr_defs:
        a = add_text(attrs_el, "attribute")
        add_text(a, "name", name)
        add_text(a, "mutable", "False")
        add_text(a, "input_type", input_type)
        add_text(a, "default_value", values.split("\n")[0] if values else "")
        add_text(a, "values", values)
    add_text(task, "segments")
    owner = add_text(task, "owner")
    add_text(owner, "username", "lazypandabear")
    add_text(owner, "email", "")
    add_text(task, "source", source_note)
    add_text(meta, "dumped", now)
    return root


def resolve_image_source(name: str, images_dir: Path, extracted_dir: Path) -> Path | None:
    basename = Path(name).name
    candidates = [
        images_dir / basename,
        extracted_dir / name,
        extracted_dir / basename,
        # --fourpoint-zip sources bundle their raw images under "images/<name>" (see
        # dataset/four_point_annotation_train_dataset.zip); check that layout too so a
        # separately-maintained --images-dir folder isn't required.
        extracted_dir / "images" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    hits = list(PROJECT_ROOT.glob(f"**/{basename}"))
    return hits[0] if hits else None


def convert_cvat_face_to_audit_order(face_pts):
    """Derive TR, BR, BL, TL corners geometrically from the 4 nap_face points.

    CVAT export winding is not reliable: 178/180 images in this dataset are
    TL,TR,BR,BL (clockwise from top-left), but polygons clipped at the image
    boundary (y=0) can start from a different corner, e.g. TR,BR,BL,TL. Trusting
    a fixed input index order previously mapped every corner to its horizontal
    mirror opposite for the 178 majority-case images, corrupting the PnP pose
    fed into overlay_ports_from_side() and causing a growing left/down drift in
    projected port ROIs the further a row was from the anchor. Classifying each
    point by actual pixel position (top/bottom by y, then left/right by x) is
    correct regardless of winding.
    """
    pts = np.asarray(face_pts, dtype=np.float64).reshape(4, 2)
    order_by_y = np.argsort(pts[:, 1])
    top_idx, bot_idx = order_by_y[:2], order_by_y[2:]
    tl_i, tr_i = sorted(top_idx, key=lambda i: pts[i, 0])
    bl_i, br_i = sorted(bot_idx, key=lambda i: pts[i, 0])
    tr, br, bl, tl = pts[tr_i], pts[br_i], pts[bl_i], pts[tl_i]
    return np.array([tr, br, bl, tl], dtype=np.float64)


def undistort_points_for_overlay(side_points_distorted: np.ndarray, image_shape, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Convert CVAT points drawn on the original image into overlay_ports_from_side's undistorted frame.

    app/nap_grid_axes.py immediately calls undistort(img_bgr, K, dist), then interprets
    caller-provided side_points directly in that undistorted image coordinate system.
    Therefore the four CVAT anchor points must be transformed with the same new camera
    matrix used inside overlay_ports_from_side before calling it.
    """
    h, w = image_shape[:2]
    newK, _ = cv.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
    return cv.undistortPoints(
        np.asarray(side_points_distorted, dtype=np.float32).reshape(-1, 1, 2),
        K,
        dist,
        P=newK,
    ).reshape(-1, 2).astype(np.float64)


def rel_for_audit_order(order_index: int) -> int:
    # overlay_ports_from_side emits 2 columns x 12 rows, visual right first then left.
    c = order_index // 12  # 0 right, 1 left
    r = order_index % 12   # top to bottom
    splitter = (r // 4) + 1
    row_in_splitter = r % 4
    port_number = (row_in_splitter + 1) if c == 0 else (row_in_splitter + 5)
    return (splitter - 1) * 8 + port_number


def sane_box(x: float, y: float, bw: float, bh: float, width: int, height: int) -> bool:
    vals = [x, y, bw, bh]
    if not all(np.isfinite(vals)):
        return False
    if x <= -2_000_000_000 or y <= -2_000_000_000:
        return False
    if bw <= 1 or bh <= 1:
        return False
    # Reject extreme PnP explosions; valid port/FIC ROIs should stay in a local port band.
    if bw > width * 0.45 or bh > height * 0.22:
        return False
    return True


def shift_box_inside(x: float, y: float, bw: float, bh: float, width: int, height: int) -> tuple[float, float, float, float]:
    """Preserve ROI size at frame edges by shifting, not collapsing by clipping."""
    bw = min(max(2.0, float(bw)), float(width - 1))
    bh = min(max(2.0, float(bh)), float(height - 1))
    xtl = float(x)
    ytl = float(y)
    if xtl < 0:
        xtl = 0.0
    if ytl < 0:
        ytl = 0.0
    if xtl + bw > width - 1:
        xtl = max(0.0, float(width - 1) - bw)
    if ytl + bh > height - 1:
        ytl = max(0.0, float(height - 1) - bh)
    return xtl, ytl, xtl + bw, ytl + bh


def draw_overlay(image_path: Path, rows, out_path: Path):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except Exception:
        font = None
    for row in rows:
        xtl, ytl, xbr, ybr = row["xtl"], row["ytl"], row["xbr"], row["ybr"]
        draw.rectangle([xtl, ytl, xbr, ybr], outline=(255, 80, 80), width=4)
        draw.text((xtl + 4, ytl + 4), row["relative_port_number"], fill=(255, 255, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)


def fallback_status_for_relative(relative_port_number: int) -> str:
    return "occupied" if 1 <= relative_port_number <= 12 else "vacant_with_dustcap"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fourpoint-zip", required=True)
    ap.add_argument("--images-dir", default="outputs/traditional_detection_train_dataset3_1_180_20260704/images_cvat")
    ap.add_argument("--xlsx", default=None)
    ap.add_argument("--calibration", default="calibration/S26ultra20260421_calibration.npz")
    ap.add_argument("--output-dir", default="outputs/traditional_detection_train_dataset3_1_180_roi_boxes_20260704")
    ap.add_argument("--task-name", default="TRAIN SET FOR TRADITIONAL DETECTION")
    ap.add_argument("--overlay-count", type=int, default=24)
    ap.add_argument("--expected-images", type=int, default=None, help="Optional expected count of source images; disable the check when omitted")
    args = ap.parse_args()

    fourpoint_zip = Path(args.fourpoint_zip)
    if not fourpoint_zip.is_absolute(): fourpoint_zip = PROJECT_ROOT / fourpoint_zip
    images_dir = PROJECT_ROOT / args.images_dir
    xlsx = PROJECT_ROOT / args.xlsx if args.xlsx else None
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
    ann_path = extracted_dir / "annotations.xml"
    src_root = ET.parse(ann_path).getroot()
    src_images = src_root.findall("image")
    if args.expected_images is not None and len(src_images) != args.expected_images:
        raise RuntimeError(f"Expected {args.expected_images} source images, got {len(src_images)}")

    intr = CameraIntrinsics.from_npz_or_yaml(str(calib))
    status_by_cfg = load_status_map(xlsx)
    root = build_cvat_root(args.task_name, len(src_images), f"Audit-style ROI boxes from {fourpoint_zip.name} nap_face four-point annotations")

    manifest_rows=[]; bad=[]; fallback_counts=Counter()
    status_counts=Counter(); col_counts=Counter(); split_counts=Counter(); rel_counts=Counter()
    box_w=[]; box_h=[]

    for idx, src_im in enumerate(src_images):
        src_name = src_im.get("name", "")
        basename = Path(src_name).name
        nap = src_im.find("polygon[@label='nap_face']")
        if nap is None:
            bad.append((basename,"missing nap_face")); continue
        face_pts = parse_points(nap.get("points", ""))
        img_src = resolve_image_source(src_name, images_dir, extracted_dir)
        if img_src is None:
            bad.append((basename,"missing image")); continue
        bgr = cv.imread(str(img_src))
        if bgr is None:
            bad.append((basename,"cv.imread failed")); continue

        # Convert source 4-point CVAT annotation to the order expected by the audit geometry code.
        # Keep these in the same original camera coordinate frame used by nap_grid_axes.py's PnP.
        side_points = convert_cvat_face_to_audit_order(face_pts)
        try:
            audit_img_bgr, port_data, _meta = overlay_ports_from_side(
                bgr, intr.K, intr.dist, cols=2, rows=12, draw_depth=False, side_points=side_points
            )
        except Exception as e:
            # Rare unstable PnP/projection case: preserve the task by using the stable 2D
            # anchor fallback for this image while retaining nap_grid_axes output elsewhere.
            clean_bgr = cv.undistort(bgr, intr.K, intr.dist)
            port_data = []
            for fb in stable_2d_roi_boxes_from_face(face_pts, clean_bgr.shape[1], clean_bgr.shape[0]):
                bw = fb["xbr"] - fb["xtl"]
                bh = fb["ybr"] - fb["ytl"]
                port_data.append({
                    "bbox_2d": [fb["xtl"], fb["ytl"], bw, bh],
                    "roi_poly_2d": fb.get("poly", []),
                    "_fallback": f"2d_anchor_after_overlay_exception: {type(e).__name__}",
                })
            _meta = {"_clean_und": clean_bgr}
            audit_img_bgr = clean_bgr
            fallback_counts["image_exception"] += 1
        if len(port_data) != 24:
            bad.append((basename, f"port_data len {len(port_data)}")); continue

        # CVAT images must be the clean undistorted frames because port_data coordinates
        # are in nap_grid_axes.py's undistorted coordinate system. Do not save the debug overlay.
        clean_bgr = _meta.get("_clean_und", audit_img_bgr)
        out_img = out_images / basename
        cv.imwrite(str(out_img), clean_bgr)
        height, width = clean_bgr.shape[:2]
        im = add_text(root, "image", id=str(idx), name=basename, width=str(width), height=str(height))
        cfg = t_config_for_image(Path(basename).stem)
        overlay_rows=[]
        for j, port in enumerate(port_data):
            rel = rel_for_audit_order(j)
            attrs = attrs_for_relative(rel, "unknown")
            if status_by_cfg:
                attrs["status"] = status_by_cfg.get(cfg, {}).get(attrs["port_id"], "unknown")
            else:
                attrs["status"] = fallback_status_for_relative(rel)
            x, y, bw, bh = [float(v) for v in port["bbox_2d"]]
            if not sane_box(x, y, bw, bh, width, height):
                fallback_counts["bad_port_box"] += 1
                fallback_boxes = stable_2d_roi_boxes_from_face(face_pts, width, height)
                fb = next(b for b in fallback_boxes if int(b["relative_port_number"]) == rel)
                x = float(fb["xtl"])
                y = float(fb["ytl"])
                bw = float(fb["xbr"] - fb["xtl"])
                bh = float(fb["ybr"] - fb["ytl"])
                port = {**port, "roi_poly_2d": fb.get("poly", []), "_fallback": "2d_anchor_for_bad_port_box"}
            xtl, ytl, xbr, ybr = shift_box_inside(x, y, bw, bh, width, height)
            if xbr <= xtl or ybr <= ytl:
                bad.append((basename, f"invalid bbox rel={rel}: {port.get('bbox_2d')}")); continue
            bel = add_text(im, "box", label="port", source="manual", occluded="0", xtl=f"{xtl:.2f}", ytl=f"{ytl:.2f}", xbr=f"{xbr:.2f}", ybr=f"{ybr:.2f}", z_order="0")
            for k in ["status","column","splitter","splitter_number","splitter_port","port_number","relative_port_number","port_id"]:
                add_text(bel, "attribute", attrs[k], name=k)
            row={"image":basename,"config":cfg,**attrs,"xtl":round(xtl,2),"ytl":round(ytl,2),"xbr":round(xbr,2),"ybr":round(ybr,2),"bbox_2d":json.dumps([round(xtl,2),round(ytl,2),round(xbr-xtl,2),round(ybr-ytl,2)]),"roi_poly_2d":json.dumps(port.get("roi_poly_2d", [])),"geometry_source":port.get("_fallback", "nap_grid_axes"),"source_nap_face_points":";".join(f"{x:.2f},{y:.2f}" for x,y in face_pts)}
            manifest_rows.append(row); overlay_rows.append(row)
            status_counts[attrs["status"]]+=1; col_counts[attrs["column"]]+=1; split_counts[attrs["splitter"]]+=1; rel_counts[attrs["relative_port_number"]]+=1
            box_w.append(xbr-xtl); box_h.append(ybr-ytl)
        if idx < args.overlay_count:
            draw_overlay(out_img, overlay_rows, out_overlays / f"{idx:03d}_{Path(basename).stem}_roi_boxes.jpg")

    if bad:
        raise RuntimeError(f"Bad records: {bad[:10]} total={len(bad)}")

    xml_path=out_dir/'annotations.xml'
    xml_path.write_text(prettify_xml(root), encoding='utf-8')
    manifest_path=out_dir/'manifest.csv'
    fieldnames=["image","config","status","column","splitter","splitter_number","splitter_port","port_number","relative_port_number","port_id","xtl","ytl","xbr","ybr","bbox_2d","roi_poly_2d","geometry_source","source_nap_face_points"]
    with manifest_path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fieldnames); w.writeheader(); w.writerows(manifest_rows)

    readme=out_dir/'CVAT_IMPORT_README.md'
    readme.write_text(f"""# CVAT import: TRAIN SET FOR TRADITIONAL DETECTION audit-style ROI boxes

This corrected package uses the attached four-point `nap_face` annotations only as side-face anchors. It then generates audit-style rectangular ROI boxes around the visible port/FIC region.

## Important
Upload the images from this package's `images_cvat` folder. They are undistorted with the same calibration used for the audit geometry, so the annotation coordinates match these images.

## Import steps
1. Create CVAT task: `TRAIN SET FOR TRADITIONAL DETECTION`
2. Label: `port`, type rectangle/box.
3. Add attributes: `status`, `column`, `splitter`, `splitter_number`, `splitter_port`, `port_number`, `relative_port_number`, `port_id`.
4. Upload all images from: `{out_images}`
5. Actions -> Upload annotations -> Format: `CVAT for images 1.1`
6. Upload: `{xml_path}`

## Mapping
- right column = `1`, left column = `2`
- within each splitter, port 1-4 = right column, port 5-8 = left column
- port_number = `1..8`, resets every splitter
- relative_port_number = `1..24`
""", encoding='utf-8')

    zip_path=out_dir.with_suffix('.zip')
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(xml_path, 'annotations.xml')
        z.write(manifest_path, 'manifest.csv')
        z.write(readme, 'CVAT_IMPORT_README.md')
        for img in sorted(out_images.glob('*.jpg')): z.write(img, f'images_cvat/{img.name}')
        for ov in sorted(out_overlays.glob('*.jpg')): z.write(ov, f'qa_overlays/{ov.name}')

    print(json.dumps({
        'output_dir':str(out_dir),'zip':str(zip_path),'images':len(list(out_images.glob('*.jpg'))),
        'xml_images':len(root.findall('image')),'boxes':len(root.findall('.//box[@label="port"]')),
        'manifest_rows':len(manifest_rows),'qa_overlays':len(list(out_overlays.glob('*.jpg'))),
        'status_counts':dict(status_counts),'column_counts':dict(col_counts),'splitter_counts':dict(split_counts),'relative_unique':len(rel_counts),
        'avg_box_w':round(sum(box_w)/len(box_w),2),'avg_box_h':round(sum(box_h)/len(box_h),2),
        'min_box_w':round(min(box_w),2),'max_box_w':round(max(box_w),2),'min_box_h':round(min(box_h),2),'max_box_h':round(max(box_h),2),
    }, indent=2))

if __name__ == '__main__':
    main()
