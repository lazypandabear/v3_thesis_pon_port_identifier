#!/usr/bin/env python3
"""Generate CVAT XML annotations for the traditional PON port detection task.

This builds one rectangle per physical PON port from the existing 4-point side-face
pose labels. Each box is labeled `port` and has CVAT attributes:
status, column, splitter, port_number.

Default output is a self-contained CVAT task folder with copied images, XML,
CSV manifest, QA overlays, and summary JSON.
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
import xml.etree.ElementTree as ET
from xml.dom import minidom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
from app.nap_grid_axes import CameraIntrinsics, overlay_ports_from_side  # noqa: E402

VALID_STATUS_VALUES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap", "unknown"]


def numeric_key(path_or_id):
    s = path_or_id.stem if isinstance(path_or_id, Path) else str(path_or_id)
    return (0, int(s)) if s.isdigit() else (1, s)


def load_status_labels(labels_csv: Path) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            image_id = str(row.get("image_id", "")).strip()
            port_id = str(row.get("port_id", "")).strip()
            label = str(row.get("label", "")).strip() or "unknown"
            if image_id and port_id:
                labels[(image_id, port_id)] = label
    return labels


def load_side_points_from_yolo_pose(label_path: Path, width: int, height: int) -> np.ndarray:
    # YOLO pose format: cls cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
    parts = label_path.read_text(encoding="utf-8").strip().split()
    if len(parts) < 17:
        raise ValueError(f"Expected one YOLO pose row with 4 keypoints in {label_path}, got {len(parts)} values")
    kpt = parts[5:17]
    pts = []
    for i in range(0, 12, 3):
        x = float(kpt[i]) * width
        y = float(kpt[i + 1]) * height
        pts.append([x, y])
    return np.asarray(pts, dtype=np.float64)  # expected order TR, BR, BL, TL


def maybe_undistort_points(points: np.ndarray, K: np.ndarray, dist: np.ndarray, width: int, height: int, enabled: bool) -> np.ndarray:
    if not enabled:
        return points
    newK, _ = cv.getOptimalNewCameraMatrix(K, dist, (width, height), 0)
    return cv.undistortPoints(points.reshape(-1, 1, 2).astype(np.float32), K, dist, P=newK).reshape(-1, 2).astype(np.float64)


def port_attributes(port_label: str, status: str) -> dict[str, str]:
    # port_label format from nap_grid_axes: NP1_P1 ... NP3_P8
    splitter = port_label.split("_", 1)[0].replace("NP", "")
    port_number = port_label.split("_", 1)[1].replace("P", "")
    idx = (int(splitter) - 1) * 8 + int(port_number) - 1
    column = "1" if idx < 12 else "2"
    return {
        "status": status,
        "column": column,
        "splitter": splitter,
        "port_number": port_number,
    }


def add_text(parent: ET.Element, tag: str, text: str | int | float | None = None, **attrs) -> ET.Element:
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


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
    add_text(task, "created", datetime.now().isoformat(timespec="seconds"))
    add_text(task, "updated", datetime.now().isoformat(timespec="seconds"))
    add_text(task, "subset", "Train")
    add_text(task, "start_frame", "0")
    add_text(task, "stop_frame", max(0, image_count - 1))
    add_text(task, "frame_filter")
    labels = add_text(task, "labels")
    label = add_text(labels, "label")
    add_text(label, "name", "port")
    add_text(label, "color", "#2ca02c")
    attrs = add_text(label, "attributes")
    for name, values in [
        ("status", "\n".join(VALID_STATUS_VALUES)),
        ("column", "1\n2"),
        ("splitter", "1\n2\n3"),
        ("port_number", "1\n2\n3\n4\n5\n6\n7\n8"),
    ]:
        a = add_text(attrs, "attribute")
        add_text(a, "name", name)
        add_text(a, "mutable", "False")
        add_text(a, "input_type", "select")
        default_value = values.split("\n")[0]
        add_text(a, "default_value", default_value)
        add_text(a, "values", values)
    add_text(task, "segments")
    owner = add_text(task, "owner")
    add_text(owner, "username", "lazypandabear")
    add_text(owner, "email", "")
    add_text(task, "source", source_note)
    add_text(meta, "dumped", datetime.now().isoformat(timespec="seconds"))
    return root


def prettify_xml(root: ET.Element) -> str:
    rough = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="training/yolo_pose_dataset/images/train")
    ap.add_argument("--pose-labels-dir", default="training/yolo_pose_dataset/labels/train")
    ap.add_argument("--labels-csv", default="dataset/labels.csv")
    ap.add_argument("--calib", default="calibration/S26ultra20260421_calibration.npz")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--task-name", default="TRAIN SET FOR TRADITIONAL DETECTION")
    ap.add_argument("--max-images", type=int, default=180, help="Default follows the user's completed 180-image train set.")
    ap.add_argument("--undistort-side-points", action="store_true", default=True)
    ap.add_argument("--no-undistort-side-points", dest="undistort_side_points", action="store_false")
    ap.add_argument("--overlay-count", type=int, default=12)
    args = ap.parse_args()

    images_dir = PROJECT_ROOT / args.images_dir
    pose_dir = PROJECT_ROOT / args.pose_labels_dir
    labels_csv = PROJECT_ROOT / args.labels_csv
    calib = PROJECT_ROOT / args.calib
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / f"traditional_detection_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_images = out_dir / "images"
    out_overlays = out_dir / "qa_overlays"
    out_images.mkdir(exist_ok=True)
    out_overlays.mkdir(exist_ok=True)

    status_labels = load_status_labels(labels_csv)
    intr = CameraIntrinsics.from_npz_or_yaml(str(calib))

    all_images = sorted(images_dir.glob("*.jpg"), key=numeric_key)
    candidates = [p for p in all_images if (pose_dir / f"{p.stem}.txt").exists() and any(k[0] == p.stem for k in status_labels.keys())]
    if args.max_images:
        candidates = candidates[: args.max_images]
    if not candidates:
        raise RuntimeError("No candidate images found with both pose labels and port status labels.")

    root = build_cvat_root(args.task_name, len(candidates), f"Generated from {args.pose_labels_dir}, {args.labels_csv}, {args.calib}")
    manifest_rows: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    status_counts: Counter[str] = Counter()
    image_success = 0
    box_count = 0

    for image_index, image_path in enumerate(candidates):
        rel_name = image_path.name
        img = cv.imread(str(image_path), cv.IMREAD_COLOR)
        if img is None:
            failures.append({"image": rel_name, "error": "cv.imread returned None"})
            continue
        height, width = img.shape[:2]
        try:
            raw_points = load_side_points_from_yolo_pose(pose_dir / f"{image_path.stem}.txt", width, height)
            side_points = maybe_undistort_points(raw_points, intr.K, intr.dist, width, height, args.undistort_side_points)
            overlay, ports, pose = overlay_ports_from_side(
                img_bgr=img,
                K=intr.K,
                dist=intr.dist,
                cols=2,
                rows=12,
                draw_depth=False,
                side_points=side_points,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append({"image": rel_name, "error": str(exc)})
            continue

        # overlay_ports_from_side() computes geometry on the undistorted image.
        # Save that same undistorted frame into the CVAT task so annotations and
        # displayed pixels use the same coordinate system.
        clean_und = pose.get("_clean_und")
        if clean_und is None:
            clean_und = img
        cv.imwrite(str(out_images / rel_name), clean_und)
        cvat_height, cvat_width = clean_und.shape[:2]
        image_el = ET.SubElement(root, "image", {
            "id": str(image_success),
            "name": rel_name,
            "width": str(cvat_width),
            "height": str(cvat_height),
        })

        qa = overlay.copy()
        for port in ports:
            port_id = str(port["label"])
            status = status_labels.get((image_path.stem, port_id), "unknown")
            if status not in VALID_STATUS_VALUES:
                status = "unknown"
            attrs = port_attributes(port_id, status)
            x, y, bw, bh = [float(v) for v in port["bbox_2d"]]
            xtl = max(0.0, min(float(width - 1), x))
            ytl = max(0.0, min(float(height - 1), y))
            xbr = max(0.0, min(float(width - 1), x + bw))
            ybr = max(0.0, min(float(height - 1), y + bh))
            if xbr <= xtl or ybr <= ytl:
                failures.append({"image": rel_name, "error": f"invalid box for {port_id}: {port['bbox_2d']}"})
                continue
            box = ET.SubElement(image_el, "box", {
                "label": "port",
                "source": "auto",
                "occluded": "0",
                "xtl": f"{xtl:.2f}",
                "ytl": f"{ytl:.2f}",
                "xbr": f"{xbr:.2f}",
                "ybr": f"{ybr:.2f}",
                "z_order": "0",
            })
            for name in ["status", "column", "splitter", "port_number"]:
                add_text(box, "attribute", attrs[name], name=name)
            manifest_rows.append({
                "image": rel_name,
                "image_id": image_path.stem,
                "port_id": port_id,
                **attrs,
                "xtl": f"{xtl:.2f}", "ytl": f"{ytl:.2f}", "xbr": f"{xbr:.2f}", "ybr": f"{ybr:.2f}",
                "bbox_2d": json.dumps(port["bbox_2d"]),
                "roi_poly_2d": json.dumps(port.get("roi_poly_2d", [])),
            })
            status_counts[status] += 1
            box_count += 1
            cv.rectangle(qa, (int(round(xtl)), int(round(ytl))), (int(round(xbr)), int(round(ybr))), (0, 0, 255), 2)
            cv.putText(qa, f"{port_id}:{status[:3]}", (int(round(xtl)), max(20, int(round(ytl)) - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv.LINE_AA)
        if image_success < args.overlay_count:
            cv.imwrite(str(out_overlays / f"{image_path.stem}_overlay.jpg"), qa)
        image_success += 1
        print(f"[{image_success}/{len(candidates)}] {rel_name} ports={len(ports)}", flush=True)

    xml_path = out_dir / "annotations.xml"
    xml_path.write_text(prettify_xml(root), encoding="utf-8")

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        fields = ["image", "image_id", "port_id", "status", "column", "splitter", "port_number", "xtl", "ytl", "xbr", "ybr", "bbox_2d", "roi_poly_2d"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    readme = out_dir / "README.md"
    readme.write_text(
        f"# {args.task_name}\n\n"
        f"Generated CVAT traditional detection dataset.\n\n"
        f"- Images: `{out_images}`\n"
        f"- CVAT XML: `{xml_path}`\n"
        f"- Manifest: `{manifest_path}`\n"
        f"- QA overlays: `{out_overlays}`\n\n"
        "CVAT usage: create a new task with the images in `images/`, then import annotations from `annotations.xml`.\n",
        encoding="utf-8",
    )

    summary = {
        "task_name": args.task_name,
        "output_dir": str(out_dir),
        "images_selected": len(candidates),
        "images_success": image_success,
        "boxes": box_count,
        "expected_boxes": image_success * 24,
        "status_counts": dict(status_counts),
        "failures": failures,
        "inputs": {
            "images_dir": str(images_dir),
            "pose_labels_dir": str(pose_dir),
            "labels_csv": str(labels_csv),
            "calibration": str(calib),
            "undistort_side_points": args.undistort_side_points,
        },
        "paths": {
            "images": str(out_images),
            "annotations_xml": str(xml_path),
            "manifest_csv": str(manifest_path),
            "qa_overlays": str(out_overlays),
            "readme": str(readme),
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
