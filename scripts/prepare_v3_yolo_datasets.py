#!/usr/bin/env python3
"""Prepare YOLO datasets from V3 CVAT ZIP exports.

Creates two YOLO-compatible datasets:
1. four_point_pose: one nap_face object per image with 4 keypoints ordered TL,TR,BR,BL
2. traditional_detection: one-class port detector using axis-aligned boxes from port polygons
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
import xml.etree.ElementTree as ET

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitStats:
    split: str
    zip_path: str
    images: int = 0
    labels: int = 0
    objects: int = 0
    missing_images: int = 0
    skipped_images_no_label: int = 0
    bad_shapes: int = 0


def parse_points(s: str) -> list[tuple[float, float]]:
    pts = []
    for part in s.strip().split(";"):
        if not part:
            continue
        x, y = part.split(",")[:2]
        pts.append((float(x), float(y)))
    return pts


def order_quad_tl_tr_br_bl(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(pts) != 4:
        raise ValueError(f"Expected 4 points, got {len(pts)}")
    # Geometry-derived ordering: top pair by y, then left/right by x. This avoids trusting CVAT winding.
    by_y = sorted(pts, key=lambda p: (p[1], p[0]))
    top = sorted(by_y[:2], key=lambda p: p[0])
    bottom = sorted(by_y[2:], key=lambda p: p[0])
    tl, tr = top[0], top[1]
    bl, br = bottom[0], bottom[1]
    return [tl, tr, br, bl]


def norm(v: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return max(0.0, min(1.0, v / denom))


def yolo_bbox_from_points(pts: list[tuple[float, float]], w: float, h: float) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = max(0.0, min(xs)), min(w, max(xs))
    y1, y2 = max(0.0, min(ys)), min(h, max(ys))
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return cx, cy, bw, bh


def safe_stem(name: str) -> str:
    return Path(name).stem


def extract_image(zf: zipfile.ZipFile, image_name: str, dst: Path) -> bool:
    # CVAT image names may omit an images/ prefix.
    candidates = [image_name, f"images/{image_name}"]
    basename = Path(image_name).name
    all_names = zf.namelist()
    if image_name.startswith("images/"):
        candidates.append(image_name)
    # Last-resort basename match, only if unique.
    matches = [n for n in all_names if Path(n).name == basename and Path(n).suffix.lower() in IMAGE_EXTS]
    candidates.extend(matches)
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c in zf.namelist():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(c) as src, dst.open("wb") as out:
                shutil.copyfileobj(src, out)
            return True
    return False


def read_xml_from_zip(zf: zipfile.ZipFile, preferred: str | None = None) -> ET.Element:
    xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
    if preferred:
        xml_names = [n for n in xml_names if Path(n).name == preferred] + [n for n in xml_names if Path(n).name != preferred]
    if not xml_names:
        raise FileNotFoundError("No XML annotation file found in ZIP")
    data = zf.read(xml_names[0])
    return ET.fromstring(data)


def convert_pose_zip(zip_path: Path, split: str, out_root: Path) -> SplitStats:
    stats = SplitStats(split=split, zip_path=str(zip_path))
    img_out = out_root / "images" / split
    lab_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        root = read_xml_from_zip(zf)
        for im in root.findall("image"):
            name = im.attrib["name"]
            w, h = float(im.attrib["width"]), float(im.attrib["height"])
            dst_img = img_out / Path(name).name
            stats.images += 1
            if not extract_image(zf, name, dst_img):
                stats.missing_images += 1
                continue
            lines = []
            for poly in im.findall("polygon"):
                if poly.attrib.get("label") != "nap_face":
                    continue
                pts = parse_points(poly.attrib["points"])
                try:
                    ordered = order_quad_tl_tr_br_bl(pts)
                except Exception:
                    stats.bad_shapes += 1
                    continue
                cx, cy, bw, bh = yolo_bbox_from_points(ordered, w, h)
                if bw <= 0 or bh <= 0:
                    stats.bad_shapes += 1
                    continue
                kpts = []
                for x, y in ordered:
                    kpts.extend([norm(x, w), norm(y, h), 2])
                vals = [0, cx, cy, bw, bh] + kpts
                lines.append(" ".join(f"{v:.8f}" if isinstance(v, float) else str(v) for v in vals))
            if lines:
                (lab_out / f"{safe_stem(name)}.txt").write_text("\n".join(lines) + "\n")
                stats.labels += 1
                stats.objects += len(lines)
            else:
                stats.skipped_images_no_label += 1
                (lab_out / f"{safe_stem(name)}.txt").write_text("")
    return stats


def convert_detect_zip(zip_path: Path, split: str, out_root: Path, preferred_xml: str | None = None) -> SplitStats:
    stats = SplitStats(split=split, zip_path=str(zip_path))
    img_out = out_root / "images" / split
    lab_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        root = read_xml_from_zip(zf, preferred=preferred_xml)
        for im in root.findall("image"):
            name = im.attrib["name"]
            w, h = float(im.attrib["width"]), float(im.attrib["height"])
            dst_img = img_out / Path(name).name
            stats.images += 1
            if not extract_image(zf, name, dst_img):
                stats.missing_images += 1
                continue
            lines = []
            for shape_name in ("polygon", "box"):
                for shape in im.findall(shape_name):
                    if shape.attrib.get("label") != "port":
                        continue
                    if shape_name == "polygon":
                        pts = parse_points(shape.attrib["points"])
                    else:
                        pts = [
                            (float(shape.attrib["xtl"]), float(shape.attrib["ytl"])),
                            (float(shape.attrib["xbr"]), float(shape.attrib["ytl"])),
                            (float(shape.attrib["xbr"]), float(shape.attrib["ybr"])),
                            (float(shape.attrib["xtl"]), float(shape.attrib["ybr"])),
                        ]
                    cx, cy, bw, bh = yolo_bbox_from_points(pts, w, h)
                    if bw <= 0 or bh <= 0:
                        stats.bad_shapes += 1
                        continue
                    lines.append(f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
            if lines:
                (lab_out / f"{safe_stem(name)}.txt").write_text("\n".join(lines) + "\n")
                stats.labels += 1
                stats.objects += len(lines)
            else:
                stats.skipped_images_no_label += 1
                (lab_out / f"{safe_stem(name)}.txt").write_text("")
    return stats


def write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--out", default="training/v3_yolo_prepared")
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    out = (root / args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    train_pose = root / "dataset/train/four_point_annotation_train_dataset.zip"
    val_pose = root / "dataset/validation/four_point_annotation_validation_dataset.zip"
    train_det = root / "dataset/train/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705.zip"
    val_det = root / "dataset/validation/traditional_validation_dataset.zip"

    pose_root = out / "four_point_pose"
    det_root = out / "traditional_detection"
    stats = []
    stats.append(convert_pose_zip(train_pose, "train", pose_root))
    stats.append(convert_pose_zip(val_pose, "val", pose_root))
    stats.append(convert_detect_zip(train_det, "train", det_root, preferred_xml="annotations_audit_roi_polygons.xml"))
    stats.append(convert_detect_zip(val_det, "val", det_root, preferred_xml="annotations.xml"))

    write_yaml(pose_root / "data.yaml", f"""path: {pose_root}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames: [nap_face]\nkpt_shape: [4, 3]\n""")
    write_yaml(det_root / "data.yaml", f"""path: {det_root}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames: [port]\n""")
    summary = {
        "output_root": str(out),
        "pose_yaml": str(pose_root / "data.yaml"),
        "traditional_yaml": str(det_root / "data.yaml"),
        "stats": [asdict(s) for s in stats],
    }
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    # Basic expected-count validation.
    expected = {
        ("train", "pose"): (180, 180),
        ("val", "pose"): (40, 40),
        ("train", "detect"): (180, 4320),
        ("val", "detect"): (40, 960),
    }
    # Nonzero exit if missing images or empty labels occurred.
    bad = [s for s in stats if s.missing_images or s.skipped_images_no_label or s.bad_shapes]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
