#!/usr/bin/env python3
"""Generate CVAT XML for Dataset 3.1 T-lighting-angle traditional detection.

Inputs:
- 180 T-named JPG images
- Excel mapping workbook with ThreeClass_8_8_8_Matrix
- Samsung S26 calibration npz
- YOLO pose model for 4-point side-face geometry when pose txt labels are absent

CVAT label: port
Attributes: status, column, splitter, port_number, relative_port_number
Rules requested by user:
- right column = 1, left column = 2
- port_number = 1..8 and resets every splitter
- relative_port_number = 1..24
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side  # noqa: E402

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
    rough = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def natural_t_key(p: Path):
    m = re.match(r"T(\d+)_", p.name)
    return (int(m.group(1)) if m else 999, p.name)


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
            name = s.attrib["name"]
            rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rid_to_target[rid]
            path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
            sheets[name] = path
        out: dict[str, dict[str, str]] = {}
        for name, path in sheets.items():
            root = ET.fromstring(z.read(path))
            cells: dict[str, str] = {}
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
                if val != "":
                    cells[ref] = val
            out[name] = cells
        return out


def load_threeclass_status_map(xlsx: Path) -> dict[str, dict[str, str]]:
    cells = load_xlsx_cells(xlsx)
    sheet = cells.get("ThreeClass_8_8_8_Matrix")
    if not sheet:
        raise RuntimeError("ThreeClass_8_8_8_Matrix not found in workbook")
    # Headers: A Port ID, C T1, D T2, E T3. Rows 2..25.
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
    for cfg in mapping:
        if len(mapping[cfg]) != 24:
            raise RuntimeError(f"{cfg} has {len(mapping[cfg])} port statuses, expected 24")
    return mapping


def t_config_for_image(stem: str) -> str:
    m = re.match(r"T(\d+)_", stem)
    if not m:
        return "T1"
    t_num = int(m.group(1))
    return f"T{((t_num - 1) % 3) + 1}"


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
    label = add_text(labels, "label")
    add_text(label, "name", "port")
    add_text(label, "color", "#2ca02c")
    attrs = add_text(label, "attributes")
    attr_defs = [
        ("status", "\n".join(VALID_STATUS_VALUES)),
        ("column", "1\n2"),
        ("splitter", "1\n2\n3"),
        ("port_number", "\n".join(str(i) for i in range(1, 9))),
        ("relative_port_number", "\n".join(str(i) for i in range(1, 25))),
    ]
    for name, values in attr_defs:
        a = add_text(attrs, "attribute")
        add_text(a, "name", name)
        add_text(a, "mutable", "False")
        add_text(a, "input_type", "select")
        add_text(a, "default_value", values.split("\n")[0])
        add_text(a, "values", values)
    add_text(task, "segments")
    owner = add_text(task, "owner")
    add_text(owner, "username", "lazypandabear")
    add_text(owner, "email", "")
    add_text(task, "source", source_note)
    add_text(meta, "dumped", now)
    return root


def select_side_face_detection(result, width: int, height: int) -> np.ndarray | None:
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return None
    xy = result.keypoints.xyn.cpu().numpy()  # n,4,2 normalized
    conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else np.ones(xy.shape[:2])
    boxes = result.boxes.xywhn.cpu().numpy()
    bconf = result.boxes.conf.cpu().numpy()
    best_i = None
    best_score = -1e9
    for i in range(len(boxes)):
        if xy.shape[1] != 4:
            continue
        w = float(boxes[i][2]); h = float(boxes[i][3])
        aspect_bonus = min(2.0, h / max(w, 1e-6))  # side face is typically vertical/slender
        kmean = float(np.nanmean(conf[i]))
        score = float(bconf[i]) * 2.0 + kmean + 0.10 * aspect_bonus
        if score > best_score:
            best_score = score
            best_i = i
    if best_i is None:
        return None
    pts = xy[best_i].astype(np.float64).copy()
    pts[:, 0] *= width
    pts[:, 1] *= height
    return pts  # expected TR, BR, BL, TL from training


def iter_side_face_candidates(result, width: int, height: int):
    """Yield 4-point candidates from a YOLO pose result, best-scored first."""
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return []
    xy = result.keypoints.xyn.cpu().numpy()
    if xy.ndim != 3 or xy.shape[1] != 4:
        return []
    conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else np.ones(xy.shape[:2])
    boxes = result.boxes.xywhn.cpu().numpy()
    bconf = result.boxes.conf.cpu().numpy()
    ranked = []
    for i in range(len(boxes)):
        w = float(boxes[i][2]); h = float(boxes[i][3])
        aspect_bonus = min(2.0, h / max(w, 1e-6))
        kmean = float(np.nanmean(conf[i]))
        score = float(bconf[i]) * 2.0 + kmean + 0.10 * aspect_bonus
        pts = xy[i].astype(np.float64).copy()
        pts[:, 0] *= width
        pts[:, 1] *= height
        ranked.append((score, pts))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def count_valid_cvat_boxes(ports, cvat_width: int, cvat_height: int) -> int:
    valid = 0
    for port in ports:
        x, y, bw, bh = [float(v) for v in port["bbox_2d"]]
        xtl = max(0.0, min(float(cvat_width - 1), x))
        ytl = max(0.0, min(float(cvat_height - 1), y))
        xbr = max(0.0, min(float(cvat_width - 1), x + bw))
        ybr = max(0.0, min(float(cvat_height - 1), y + bh))
        if xbr > xtl and ybr > ytl:
            valid += 1
    return valid


def attrs_for_relative(relative_port_number: int, status: str) -> dict[str, str]:
    splitter = ((relative_port_number - 1) // 8) + 1
    port_number = ((relative_port_number - 1) % 8) + 1
    column = 1 if relative_port_number <= 12 else 2  # right stack=1, left stack=2
    return {
        "status": status,
        "column": str(column),
        "splitter": str(splitter),
        "port_number": str(port_number),
        "relative_port_number": str(relative_port_number),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="outputs/traditional_detection_train_dataset3_1_180_20260704/images")
    ap.add_argument("--xlsx", default="outputs/dataset_planning/NAP_Port_Status_Dataset_Configuration_Matrix.xlsx")
    ap.add_argument("--calib", default="calibration/S26ultra20260421_calibration.npz")
    ap.add_argument("--pose-model", default="runs/pose/nap_side_face_pose_gpu/weights/best.pt")
    ap.add_argument("--fallback-pose-model", action="append", default=[
        "runs/pose/nap_side_face_pose/weights/best.pt",
        "runs/pose/nap_side_face_pose_blur_filtered_v1/weights/best.pt",
    ])
    ap.add_argument("--output-dir", default="outputs/traditional_detection_train_dataset3_1_180_20260704")
    ap.add_argument("--task-name", default="TRAIN SET FOR TRADITIONAL DETECTION")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--fallback-conf", action="append", type=float, default=[0.05, 0.01, 0.001])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--overlay-count", type=int, default=12)
    ap.add_argument("--undistort-side-points", action="store_true", default=True)
    ap.add_argument("--no-undistort-side-points", dest="undistort_side_points", action="store_false")
    args = ap.parse_args()

    images_dir = PROJECT_ROOT / args.images_dir
    xlsx = PROJECT_ROOT / args.xlsx
    calib = PROJECT_ROOT / args.calib
    model_path = PROJECT_ROOT / args.pose_model
    out_dir = PROJECT_ROOT / args.output_dir
    out_images = out_dir / "images_cvat"
    out_overlays = out_dir / "qa_overlays"
    out_labels = out_dir / "generated_pose_labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_overlays.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(images_dir.glob("*.jpg"), key=natural_t_key)
    if len(images) != 180:
        raise RuntimeError(f"Expected 180 JPG images, found {len(images)} in {images_dir}")
    status_by_cfg = load_threeclass_status_map(xlsx)
    intr = CameraIntrinsics.from_npz_or_yaml(str(calib))
    model_paths = []
    for p in [args.pose_model] + list(args.fallback_pose_model or []):
        full = PROJECT_ROOT / p
        if full.exists() and str(full) not in model_paths:
            model_paths.append(str(full))
    models = [(p, YOLO(p)) for p in model_paths]
    confs = []
    for c in [args.conf] + list(args.fallback_conf or []):
        if c not in confs:
            confs.append(float(c))

    root = build_cvat_root(args.task_name, len(images), f"Dataset3.1 generated from {args.images_dir}, {args.xlsx}, models={model_paths}, {args.calib}")
    manifest_rows: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    status_counts: Counter[str] = Counter()
    cfg_counts: Counter[str] = Counter()
    box_count = 0
    success = 0

    for idx_img, image_path in enumerate(images):
        rel_name = image_path.name
        img = cv.imread(str(image_path), cv.IMREAD_COLOR)
        if img is None:
            failures.append({"image": rel_name, "error": "cv.imread returned None"})
            continue
        height, width = img.shape[:2]
        best = None
        candidate_notes = []
        newK, _ = cv.getOptimalNewCameraMatrix(intr.K, intr.dist, (width, height), 0)
        for model_name, model in models:
            for conf in confs:
                result = model.predict(str(image_path), conf=conf, imgsz=args.imgsz, verbose=False)[0]
                candidates = iter_side_face_candidates(result, width, height)
                candidate_notes.append(f"{Path(model_name).parent.parent.name}@{conf}:{len(candidates)}")
                for cand_score, raw_points_try in candidates[:6]:
                    side_points_try = raw_points_try
                    if args.undistort_side_points:
                        side_points_try = cv.undistortPoints(
                            raw_points_try.reshape(-1,1,2).astype(np.float32),
                            intr.K, intr.dist, P=newK
                        ).reshape(-1,2).astype(np.float64)
                    try:
                        overlay_try, ports_try, pose_try = overlay_ports_from_side(
                            img_bgr=img, K=intr.K, dist=intr.dist, cols=2, rows=12,
                            draw_depth=False, side_points=side_points_try,
                        )
                    except Exception:
                        continue
                    clean_try = pose_try.get("_clean_und")
                    if clean_try is None:
                        clean_try = img
                    cvat_h_try, cvat_w_try = clean_try.shape[:2]
                    valid_count = count_valid_cvat_boxes(ports_try, cvat_w_try, cvat_h_try)
                    score = (valid_count, float(cand_score), -len(candidate_notes))
                    if best is None or score > best[0]:
                        best = (score, raw_points_try, overlay_try, ports_try, pose_try, clean_try, model_name, conf)
                    if valid_count == 24:
                        break
                if best is not None and best[0][0] == 24:
                    break
            if best is not None and best[0][0] == 24:
                break
        if best is None or best[0][0] < 24:
            failures.append({"image": rel_name, "error": "no geometry candidate produced 24 valid boxes", "candidates": ";".join(candidate_notes)})
            continue
        _, raw_points, overlay, ports, pose, clean, chosen_model, chosen_conf = best
        # Save normalized YOLO-style pose label for audit/reuse.
        norm = raw_points.copy()
        norm[:, 0] /= width; norm[:, 1] /= height
        xs = norm[:,0]; ys = norm[:,1]
        cx = (xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2; bw=xs.max()-xs.min(); bh=ys.max()-ys.min()
        vals = ["0", f"{cx:.8f}", f"{cy:.8f}", f"{bw:.8f}", f"{bh:.8f}"]
        for x,y in norm:
            vals += [f"{x:.8f}", f"{y:.8f}", "2"]
        (out_labels / f"{image_path.stem}.txt").write_text(" ".join(vals)+"\n", encoding="utf-8")
        cv.imwrite(str(out_images / rel_name), clean)
        cvat_height, cvat_width = clean.shape[:2]
        image_el = ET.SubElement(root, "image", {
            "id": str(success), "name": rel_name, "width": str(cvat_width), "height": str(cvat_height)
        })
        qa = overlay.copy()
        cfg = t_config_for_image(image_path.stem)
        cfg_counts[cfg] += 1
        # ports are ordered by app.nap_grid_axes: right stack top-bottom, then left stack top-bottom.
        for rel_port, port in enumerate(ports, start=1):
            splitter = ((rel_port - 1) // 8) + 1
            pnum = ((rel_port - 1) % 8) + 1
            port_id = f"NP{splitter}_P{pnum}"
            status = status_by_cfg[cfg].get(port_id, "unknown")
            attrs = attrs_for_relative(rel_port, status)
            x, y, bw, bh = [float(v) for v in port["bbox_2d"]]
            xtl = max(0.0, min(float(cvat_width - 1), x))
            ytl = max(0.0, min(float(cvat_height - 1), y))
            xbr = max(0.0, min(float(cvat_width - 1), x + bw))
            ybr = max(0.0, min(float(cvat_height - 1), y + bh))
            if xbr <= xtl or ybr <= ytl:
                failures.append({"image": rel_name, "error": f"invalid box for {port_id}: {port.get('bbox_2d')}"})
                continue
            box = ET.SubElement(image_el, "box", {
                "label": "port", "source": "auto", "occluded": "0",
                "xtl": f"{xtl:.2f}", "ytl": f"{ytl:.2f}", "xbr": f"{xbr:.2f}", "ybr": f"{ybr:.2f}", "z_order": "0",
            })
            for name in ["status", "column", "splitter", "port_number", "relative_port_number"]:
                add_text(box, "attribute", attrs[name], name=name)
            manifest_rows.append({
                "image": rel_name, "config": cfg, "port_id": port_id, **attrs,
                "xtl": f"{xtl:.2f}", "ytl": f"{ytl:.2f}", "xbr": f"{xbr:.2f}", "ybr": f"{ybr:.2f}",
                "bbox_2d": json.dumps(port.get("bbox_2d", [])),
                "roi_poly_2d": json.dumps(port.get("roi_poly_2d", [])),
                "pose_label": str(out_labels / f"{image_path.stem}.txt"),
            })
            status_counts[status] += 1
            box_count += 1
            cv.rectangle(qa, (int(round(xtl)), int(round(ytl))), (int(round(xbr)), int(round(ybr))), (0, 0, 255), 2)
            cv.putText(qa, f"R{rel_port} C{attrs['column']} S{attrs['splitter']} P{attrs['port_number']}",
                       (int(round(xtl)), max(20, int(round(ytl)) - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,255), 1, cv.LINE_AA)
        if success < args.overlay_count:
            cv.imwrite(str(out_overlays / f"{image_path.stem}_overlay.jpg"), qa)
        success += 1
        print(f"[{success:03d}/{len(images)}] {rel_name} cfg={cfg} ports={len(ports)}", flush=True)

    xml_path = out_dir / "annotations.xml"
    xml_path.write_text(prettify_xml(root), encoding="utf-8")
    manifest_path = out_dir / "manifest.csv"
    fields = ["image", "config", "port_id", "status", "column", "splitter", "port_number", "relative_port_number", "xtl", "ytl", "xbr", "ybr", "bbox_2d", "roi_poly_2d", "pose_label"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(manifest_rows)
    summary = {
        "task_name": args.task_name,
        "output_dir": str(out_dir),
        "source_images": str(images_dir),
        "cvat_images": str(out_images),
        "annotations_xml": str(xml_path),
        "manifest_csv": str(manifest_path),
        "qa_overlays": str(out_overlays),
        "generated_pose_labels": str(out_labels),
        "images_found": len(images),
        "images_success": success,
        "boxes": box_count,
        "expected_boxes": success * 24,
        "status_counts": dict(status_counts),
        "config_counts": dict(cfg_counts),
        "failures": failures,
        "attribute_rules": {
            "column": "right=1, left=2",
            "splitter": "1..3 from relative port groups of 8",
            "port_number": "1..8 reset every splitter",
            "relative_port_number": "1..24",
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    readme = out_dir / "README.md"
    readme.write_text(
        f"# {args.task_name}\n\n"
        "Fresh Dataset 3.1 traditional detection CVAT package.\n\n"
        f"- CVAT images: `{out_images}`\n"
        f"- CVAT XML: `{xml_path}`\n"
        f"- Manifest: `{manifest_path}`\n"
        f"- QA overlays: `{out_overlays}`\n\n"
        "CVAT import: create task, define label `port` with attributes or import the XML after uploading images.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
