#!/usr/bin/env python3
"""Generate polygon-based CVAT annotations for TRAIN SET FOR TRADITIONAL DETECTION.

This script consumes the user's CVAT 1.1 annotation ZIP containing one 4-point
`nap_face` polygon per image, then subdivides each face polygon into 24 port
polygons (2 columns x 12 rows). It avoids YOLO-predicted geometry and avoids
axis-aligned bounding boxes.

User mapping:
- right column = 1
- left column = 2
- port_number = 1..8 reset every splitter
- relative_port_number = 1..24
"""
from __future__ import annotations

import argparse
import csv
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


def parse_points(points: str) -> list[tuple[float, float]]:
    pts = []
    for pair in points.split(";"):
        x, y = pair.split(",")
        pts.append((float(x), float(y)))
    if len(pts) != 4:
        raise ValueError(f"Expected 4 nap_face points, got {len(pts)}: {points}")
    return pts


def format_points(pts: list[tuple[float, float]]) -> str:
    return ";".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def bilinear(tr, tl, bl, br, c: float, r: float) -> tuple[float, float]:
    """Interpolate inside face. c=0 right edge, c=1 left edge; r=0 top, r=1 bottom."""
    x = (1-c)*(1-r)*tr[0] + c*(1-r)*tl[0] + c*r*bl[0] + (1-c)*r*br[0]
    y = (1-c)*(1-r)*tr[1] + c*(1-r)*tl[1] + c*r*bl[1] + (1-c)*r*br[1]
    return (x, y)


def port_polygon_from_face(face_pts: list[tuple[float, float]], relative_port_number: int) -> list[tuple[float, float]]:
    # Attached CVAT nap_face points are drawn as TR, TL, BL, BR.
    # Physical layout: 3 splitters vertically; each splitter has 8 ports
    # arranged as 4 right-column ports (1-4) and 4 left-column ports (5-8).
    tr, tl, bl, br = face_pts
    splitter_idx = (relative_port_number - 1) // 8  # 0..2, top to bottom
    within = ((relative_port_number - 1) % 8) + 1  # 1..8 within splitter
    if within <= 4:
        col_idx = 0  # right column
        row_in_splitter = within - 1
    else:
        col_idx = 1  # left column
        row_in_splitter = within - 5
    row_idx = splitter_idx * 4 + row_in_splitter  # 0..11
    c0 = 0.0 if col_idx == 0 else 0.5
    c1 = 0.5 if col_idx == 0 else 1.0
    r0 = row_idx / 12.0
    r1 = (row_idx + 1) / 12.0
    # Return clockwise-ish polygon: top-right, top-left, bottom-left, bottom-right.
    return [
        bilinear(tr, tl, bl, br, c0, r0),
        bilinear(tr, tl, bl, br, c1, r0),
        bilinear(tr, tl, bl, br, c1, r1),
        bilinear(tr, tl, bl, br, c0, r1),
    ]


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


def attrs_for_relative(relative_port_number: int, status: str) -> dict[str, str]:
    splitter = ((relative_port_number - 1) // 8) + 1
    port_number = ((relative_port_number - 1) % 8) + 1
    column = 1 if port_number <= 4 else 2  # right column=1, left column=2 within every splitter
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
    # Keep nap_face label for audit; port label for actual training/inspection.
    nap = add_text(labels, "label")
    add_text(nap, "name", "nap_face")
    add_text(nap, "color", "#fafa37")
    add_text(nap, "type", "polygon")
    add_text(nap, "attributes")
    port = add_text(labels, "label")
    add_text(port, "name", "port")
    add_text(port, "color", "#2ca02c")
    add_text(port, "type", "polygon")
    attrs = add_text(port, "attributes")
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
        a = add_text(attrs, "attribute")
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
    candidates = [images_dir / basename, extracted_dir / name, extracted_dir / basename]
    for c in candidates:
        if c.exists():
            return c
    hits = list(PROJECT_ROOT.glob(f"**/{basename}"))
    return hits[0] if hits else None


def draw_overlay(image_path: Path, face_pts, port_polys, out_path: Path) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return
    draw = ImageDraw.Draw(img)
    face_xy = [(float(x), float(y)) for x, y in face_pts]
    draw.line(face_xy + [face_xy[0]], fill=(255, 255, 0), width=8)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except Exception:
        font = None
    for rel, poly in port_polys:
        xy = [(float(x), float(y)) for x, y in poly]
        draw.line(xy + [xy[0]], fill=(0, 255, 0), width=4)
        cx = sum(x for x, _ in xy) / 4
        cy = sum(y for _, y in xy) / 4
        draw.text((cx - 16, cy - 16), str(rel), fill=(255, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fourpoint-zip", required=True)
    ap.add_argument("--images-dir", default="outputs/traditional_detection_train_dataset3_1_180_20260704/images_cvat")
    ap.add_argument("--xlsx", default="outputs/dataset_planning/NAP_Port_Status_Dataset_Configuration_Matrix.xlsx")
    ap.add_argument("--output-dir", default="outputs/traditional_detection_train_dataset3_1_180_polygon_20260704")
    ap.add_argument("--task-name", default="TRAIN SET FOR TRADITIONAL DETECTION")
    ap.add_argument("--overlay-count", type=int, default=18)
    args = ap.parse_args()

    fourpoint_zip = Path(args.fourpoint_zip)
    if not fourpoint_zip.is_absolute():
        fourpoint_zip = PROJECT_ROOT / fourpoint_zip
    images_dir = PROJECT_ROOT / args.images_dir
    xlsx = PROJECT_ROOT / args.xlsx
    out_dir = PROJECT_ROOT / args.output_dir
    out_images = out_dir / "images_cvat"
    out_overlays = out_dir / "qa_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_images.mkdir(parents=True, exist_ok=True)
    out_overlays.mkdir(parents=True, exist_ok=True)

    extracted_dir = out_dir / "_fourpoint_source"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True)
    with zipfile.ZipFile(fourpoint_zip) as z:
        z.extractall(extracted_dir)
    ann_path = extracted_dir / "annotations.xml"
    if not ann_path.exists():
        raise RuntimeError(f"annotations.xml not found in {fourpoint_zip}")
    src_root = ET.parse(ann_path).getroot()
    src_images = src_root.findall("image")
    if len(src_images) != 180:
        raise RuntimeError(f"Expected 180 images in four-point CVAT XML, found {len(src_images)}")

    status_by_cfg = load_threeclass_status_map(xlsx)
    root = build_cvat_root(args.task_name, len(src_images), f"Port polygons subdivided from {fourpoint_zip.name} nap_face four-point polygons")

    manifest_rows = []
    status_counts = Counter(); col_counts = Counter(); split_counts = Counter(); rel_counts = Counter()
    bad = []
    copied = 0
    for idx, src_im in enumerate(src_images):
        src_name = src_im.get("name", "")
        basename = Path(src_name).name
        width = int(float(src_im.get("width", "0")))
        height = int(float(src_im.get("height", "0")))
        nap = src_im.find("polygon[@label='nap_face']")
        if nap is None:
            bad.append((basename, "missing nap_face")); continue
        face_pts = parse_points(nap.get("points", ""))
        img_src = resolve_image_source(src_name, images_dir, extracted_dir)
        if img_src is None:
            bad.append((basename, "missing image source")); continue
        dst = out_images / basename
        if not dst.exists() or dst.stat().st_size != img_src.stat().st_size:
            shutil.copy2(img_src, dst)
            copied += 1

        im = add_text(root, "image", id=str(idx), name=basename, width=str(width), height=str(height))
        add_text(im, "polygon", label="nap_face", source="manual", occluded="0", points=format_points(face_pts), z_order="0")
        cfg = t_config_for_image(Path(basename).stem)
        port_polys = []
        for rel in range(1, 25):
            placeholder_status = "unknown"
            attrs = attrs_for_relative(rel, placeholder_status)
            status = status_by_cfg[cfg].get(attrs["port_id"], "unknown")
            attrs["status"] = status
            poly = port_polygon_from_face(face_pts, rel)
            port_polys.append((rel, poly))
            pel = add_text(im, "polygon", label="port", source="manual", occluded="0", points=format_points(poly), z_order="1")
            for k in ["status", "column", "splitter", "splitter_number", "splitter_port", "port_number", "relative_port_number", "port_id"]:
                add_text(pel, "attribute", attrs[k], name=k)
            manifest_rows.append({
                "image": basename,
                "config": cfg,
                **attrs,
                "points": format_points(poly),
                "nap_face_points": format_points(face_pts),
            })
            status_counts[attrs["status"]] += 1
            col_counts[attrs["column"]] += 1
            split_counts[attrs["splitter"]] += 1
            rel_counts[attrs["relative_port_number"]] += 1
        if idx < args.overlay_count:
            draw_overlay(dst, face_pts, port_polys, out_overlays / f"{idx:03d}_{Path(basename).stem}_polygon_overlay.jpg")

    if bad:
        raise RuntimeError(f"Bad images: {bad[:10]} total={len(bad)}")

    xml_path = out_dir / "annotations.xml"
    xml_path.write_text(prettify_xml(root), encoding="utf-8")
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image", "config", "status", "column", "splitter", "splitter_number", "splitter_port", "port_number", "relative_port_number", "port_id", "points", "nap_face_points"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(manifest_rows)

    readme = out_dir / "CVAT_IMPORT_README.md"
    readme.write_text(f"""# CVAT import: TRAIN SET FOR TRADITIONAL DETECTION polygon version

This package uses polygon annotations generated from the attached 180-image four-point `nap_face` CVAT annotations.

## Import steps
1. In CVAT, create task: `TRAIN SET FOR TRADITIONAL DETECTION`
2. Upload images from: `{out_images}`
3. Add/use label `port` as polygon with attributes: `status`, `column`, `splitter`, `splitter_number`, `splitter_port`, `port_number`, `relative_port_number`, `port_id`.
4. Actions -> Upload annotations -> Format: `CVAT for images 1.1`
5. Upload: `{xml_path}`

## Mapping
- right column = `1`
- left column = `2`
- each splitter has 8 ports: port 1-4 on the right column, port 5-8 on the left column
- port_number = `1..8`, resets every splitter
- relative_port_number = `1..24`
- relative 1..8 = splitter 1, relative 9..16 = splitter 2, relative 17..24 = splitter 3
""", encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(xml_path, "annotations.xml")
        z.write(manifest_path, "manifest.csv")
        z.write(readme, "CVAT_IMPORT_README.md")
        for img in sorted(out_images.glob("*.jpg")):
            z.write(img, f"images_cvat/{img.name}")
        for ov in sorted(out_overlays.glob("*.jpg")):
            z.write(ov, f"qa_overlays/{ov.name}")

    summary = {
        "output_dir": str(out_dir),
        "zip": str(zip_path),
        "images": len(list(out_images.glob('*.jpg'))),
        "xml_images": len(root.findall('image')),
        "port_polygons": len(root.findall(".//polygon[@label='port']")),
        "nap_face_polygons": len(root.findall(".//polygon[@label='nap_face']")),
        "manifest_rows": len(manifest_rows),
        "qa_overlays": len(list(out_overlays.glob('*.jpg'))),
        "status_counts": dict(status_counts),
        "column_counts": dict(col_counts),
        "splitter_counts": dict(split_counts),
        "relative_unique": len(rel_counts),
    }
    print(summary)


if __name__ == "__main__":
    main()
