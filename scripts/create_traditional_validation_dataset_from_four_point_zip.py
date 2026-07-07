#!/usr/bin/env python3
"""Create a traditional validation CVAT dataset from four-point nap_face annotations.

Input: a CVAT for images ZIP containing:
- annotations.xml with one 4-point `nap_face` polygon per image
- images/<image files>

Output: a traditional validation dataset with copied images already present and
24 geometry-derived `port` polygons per image.

Fixed validation label rule requested by Sir Master Chief:
- relative ports 1..12  -> occupied
- relative ports 13..24 -> vacant_without_dustcap
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - optional QA overlay dependency
    Image = None
    ImageDraw = None
    ImageFont = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_STATUS_VALUES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]


def add_text(parent: ET.Element, tag: str, text: str | int | float | None = None, **attrs) -> ET.Element:
    elem = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        elem.text = str(text)
    return elem


def prettify_xml(root: ET.Element) -> str:
    rough = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def parse_points(points: str) -> list[tuple[float, float]]:
    parsed: list[tuple[float, float]] = []
    for pair in points.split(";"):
        x, y = pair.split(",")
        parsed.append((float(x), float(y)))
    if len(parsed) != 4:
        raise ValueError(f"Expected 4 points for nap_face polygon, got {len(parsed)}: {points}")
    return parsed


def format_points(points: list[tuple[float, float]]) -> str:
    return ";".join(f"{x:.2f},{y:.2f}" for x, y in points)


def bilinear(tr, tl, bl, br, c: float, r: float) -> tuple[float, float]:
    """Interpolate inside NAP face. c=0 right edge, c=1 left edge; r=0 top."""
    x = (1 - c) * (1 - r) * tr[0] + c * (1 - r) * tl[0] + c * r * bl[0] + (1 - c) * r * br[0]
    y = (1 - c) * (1 - r) * tr[1] + c * (1 - r) * tl[1] + c * r * bl[1] + (1 - c) * r * br[1]
    return (x, y)


def port_polygon_from_face(face_points: list[tuple[float, float]], relative_port: int) -> list[tuple[float, float]]:
    """Subdivide a 4-point NAP face into 2 columns x 12 rows.

    Expected CVAT nap_face order is: top-right, top-left, bottom-left,
    bottom-right. This matches the existing four-point annotation workflow.
    """
    tr, tl, bl, br = face_points
    splitter = ((relative_port - 1) // 8) + 1
    port_number = ((relative_port - 1) % 8) + 1
    row_in_splitter = (port_number - 1) if port_number <= 4 else (port_number - 5)
    row_index = (splitter - 1) * 4 + row_in_splitter

    # Right physical column = column 1 = first half of quadrilateral.
    if port_number <= 4:
        c0, c1 = 0.0, 0.5
    else:
        c0, c1 = 0.5, 1.0
    r0 = row_index / 12.0
    r1 = (row_index + 1) / 12.0

    return [
        bilinear(tr, tl, bl, br, c0, r0),
        bilinear(tr, tl, bl, br, c1, r0),
        bilinear(tr, tl, bl, br, c1, r1),
        bilinear(tr, tl, bl, br, c0, r1),
    ]


def attrs_for_port(relative_port: int) -> dict[str, str]:
    splitter = ((relative_port - 1) // 8) + 1
    port_number = ((relative_port - 1) % 8) + 1
    column = 1 if port_number <= 4 else 2
    status = "occupied" if relative_port <= 12 else "vacant_without_dustcap"
    return {
        "status": status,
        "column": str(column),
        "splitter": str(splitter),
        "splitter_number": str(splitter),
        "splitter_port": str(port_number),
        "port_number": str(port_number),
        "relative_port_number": str(relative_port),
        "port_id": f"NP{splitter}_P{port_number}",
    }


def build_cvat_root(task_name: str, image_count: int, include_nap_face_label: bool, source_note: str) -> ET.Element:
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
    add_text(task, "subset", "Validation")
    add_text(task, "start_frame", "0")
    add_text(task, "stop_frame", max(0, image_count - 1))
    add_text(task, "frame_filter")
    labels = add_text(task, "labels")

    if include_nap_face_label:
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
        attr = add_text(attrs, "attribute")
        add_text(attr, "name", name)
        add_text(attr, "mutable", "False")
        add_text(attr, "input_type", input_type)
        add_text(attr, "default_value", values.split("\n")[0] if values else "")
        add_text(attr, "values", values)

    add_text(task, "segments")
    owner = add_text(task, "owner")
    add_text(owner, "username", "lazypandabear")
    add_text(owner, "email", "")
    add_text(task, "source", source_note)
    add_text(meta, "dumped", now)
    return root


def image_members_from_zip(zip_path: Path) -> dict[str, str]:
    with zipfile.ZipFile(zip_path) as zf:
        out = {}
        for name in zf.namelist():
            p = Path(name)
            if not name.endswith("/") and p.suffix.lower() in IMAGE_EXTS:
                out[p.name] = name
        return out


def parse_source_annotations(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as zf:
        xml_names = [n for n in zf.namelist() if n.lower().endswith("annotations.xml")]
        if not xml_names:
            raise RuntimeError("No annotations.xml found in ZIP")
        root = ET.fromstring(zf.read(xml_names[0]))

    records: list[dict] = []
    for image in root.findall(".//image"):
        name = Path(image.get("name", "")).name
        width = image.get("width")
        height = image.get("height")
        nap_polys = [p for p in image.findall("polygon") if p.get("label") == "nap_face"]
        if len(nap_polys) != 1:
            raise RuntimeError(f"Expected one nap_face polygon for {name}, found {len(nap_polys)}")
        records.append(
            {
                "id": int(image.get("id", len(records))),
                "name": name,
                "width": width,
                "height": height,
                "face_points": parse_points(nap_polys[0].get("points", "")),
                "face_points_raw": nap_polys[0].get("points", ""),
            }
        )
    return sorted(records, key=lambda r: r["name"].lower())


def add_port_shapes(image_elem: ET.Element, face_points: list[tuple[float, float]], manifest_rows: list[dict[str, str]]) -> None:
    image_name = image_elem.get("name", "")
    for relative_port in range(1, 25):
        attrs = attrs_for_port(relative_port)
        poly = ET.SubElement(
            image_elem,
            "polygon",
            {
                "label": "port",
                "source": "manual",
                "occluded": "0",
                "points": format_points(port_polygon_from_face(face_points, relative_port)),
                "z_order": "0",
            },
        )
        for key, value in attrs.items():
            add_text(poly, "attribute", value, name=key)
        manifest_rows.append({"image_file": image_name, **attrs})


def generate_qa_overlays(dataset_dir: Path, records: list[dict], max_count: int) -> int:
    if max_count <= 0 or Image is None or ImageDraw is None:
        return 0
    assert Image is not None
    assert ImageDraw is not None
    qa_dir = dataset_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for rec in records[:max_count]:
        img_path = dataset_dir / "images" / rec["name"]
        if not img_path.exists():
            continue
        with Image.open(img_path).convert("RGB") as img:
            draw = ImageDraw.Draw(img)
            for rel in range(1, 25):
                pts = port_polygon_from_face(rec["face_points"], rel)
                color = "lime" if rel <= 12 else "red"
                draw.line(pts + [pts[0]], fill=color, width=5)
                cx = sum(p[0] for p in pts) / 4
                cy = sum(p[1] for p in pts) / 4
                draw.text((cx, cy), str(rel), fill="yellow")
            img.save(qa_dir / rec["name"], quality=92)
        count += 1
    return count


def create_import_zip(dataset_dir: Path) -> Path:
    zip_path = dataset_dir / f"{dataset_dir.name}_cvat_import.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(dataset_dir / "annotations.xml", "annotations.xml")
        for image in sorted((dataset_dir / "images").iterdir(), key=lambda p: p.name.lower()):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTS:
                zf.write(image, f"images/{image.name}")
    return zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate traditional validation CVAT port annotations from four-point ZIP.")
    parser.add_argument("--zip", required=True, type=Path, help="Four-point CVAT ZIP containing annotations.xml")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Output dataset directory")
    parser.add_argument("--task-name", default="traditional_validation_dataset_v2", help="CVAT task name in generated XML")
    parser.add_argument("--expected-images", type=int, default=None, help="Fail unless this many images are annotated")
    parser.add_argument("--qa-overlays", type=int, default=12, help="Number of QA overlay images to create")
    parser.add_argument("--create-zip", action="store_true", help="Create CVAT import ZIP with annotations.xml and images/")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    zip_path = args.zip.resolve()
    dataset_dir = args.dataset_dir.resolve()
    image_dir = dataset_dir / "images"

    if not zip_path.exists():
        print(f"ERROR: ZIP not found: {zip_path}", file=sys.stderr)
        return 1
    if not image_dir.exists():
        print(f"ERROR: image directory not found: {image_dir}. Run copy_cvat_zip_images.py first.", file=sys.stderr)
        return 1

    records = parse_source_annotations(zip_path)
    image_member_map = image_members_from_zip(zip_path)
    if args.expected_images is not None and len(records) != args.expected_images:
        print(f"ERROR: expected {args.expected_images} XML image records, found {len(records)}", file=sys.stderr)
        return 1

    missing_images = [r["name"] for r in records if not (image_dir / r["name"]).exists()]
    if missing_images:
        print(f"ERROR: {len(missing_images)} annotated images are missing from {image_dir}: {missing_images[:10]}", file=sys.stderr)
        return 1
    missing_zip_images = [r["name"] for r in records if r["name"] not in image_member_map]
    if missing_zip_images:
        print(f"ERROR: {len(missing_zip_images)} XML images are missing as image files in ZIP", file=sys.stderr)
        return 1

    port_only = build_cvat_root(args.task_name, len(records), include_nap_face_label=False, source_note=str(zip_path))
    audit = build_cvat_root(args.task_name + " audit", len(records), include_nap_face_label=True, source_note=str(zip_path))
    port_only_manifest: list[dict[str, str]] = []

    for idx, rec in enumerate(records):
        attrs = {"id": str(idx), "name": rec["name"]}
        if rec["width"]:
            attrs["width"] = str(rec["width"])
        if rec["height"]:
            attrs["height"] = str(rec["height"])

        img_port = ET.SubElement(port_only, "image", attrs)
        add_port_shapes(img_port, rec["face_points"], port_only_manifest)

        img_audit = ET.SubElement(audit, "image", attrs)
        ET.SubElement(
            img_audit,
            "polygon",
            {
                "label": "nap_face",
                "source": "manual",
                "occluded": "0",
                "points": rec["face_points_raw"],
                "z_order": "0",
            },
        )
        dummy_manifest: list[dict[str, str]] = []
        add_port_shapes(img_audit, rec["face_points"], dummy_manifest)

    (dataset_dir / "annotations.xml").write_text(prettify_xml(port_only), encoding="utf-8")
    (dataset_dir / "annotations_with_nap_face.xml").write_text(prettify_xml(audit), encoding="utf-8")

    manifest_path = dataset_dir / "port_annotation_manifest.csv"
    fieldnames = [
        "image_file",
        "relative_port_number",
        "status",
        "column",
        "splitter",
        "splitter_number",
        "splitter_port",
        "port_number",
        "port_id",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(port_only_manifest)

    status_counts = Counter(row["status"] for row in port_only_manifest)
    column_counts = Counter(row["column"] for row in port_only_manifest)
    rel_counts = Counter(row["relative_port_number"] for row in port_only_manifest)
    per_image = Counter(row["image_file"] for row in port_only_manifest)

    bad_rows = []
    for row in port_only_manifest:
        rel = int(row["relative_port_number"])
        expected = "occupied" if rel <= 12 else "vacant_without_dustcap"
        if row["status"] != expected:
            bad_rows.append(row)

    summary = {
        "dataset_name": dataset_dir.name,
        "source_zip": str(zip_path),
        "image_count": len(records),
        "port_polygon_count": len(port_only_manifest),
        "expected_port_polygon_count": len(records) * 24,
        "per_image_port_counts": dict(sorted(per_image.items())),
        "unique_port_counts_per_image": sorted(set(per_image.values())),
        "status_counts": dict(status_counts),
        "column_counts": dict(column_counts),
        "relative_port_counts": dict(sorted(rel_counts.items(), key=lambda kv: int(kv[0]))),
        "bad_status_rule_rows": len(bad_rows),
        "annotations_xml": str(dataset_dir / "annotations.xml"),
        "audit_xml": str(dataset_dir / "annotations_with_nap_face.xml"),
        "manifest_csv": str(manifest_path),
    }
    (dataset_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    overlays = generate_qa_overlays(dataset_dir, records, args.qa_overlays)
    import_zip = create_import_zip(dataset_dir) if args.create_zip else None

    # Hard validation before success.
    if len(port_only_manifest) != len(records) * 24:
        print("ERROR: generated polygon count does not equal images * 24", file=sys.stderr)
        return 1
    if set(per_image.values()) != {24}:
        print("ERROR: not every image has exactly 24 port polygons", file=sys.stderr)
        return 1
    if bad_rows:
        print("ERROR: generated statuses do not follow requested rule", file=sys.stderr)
        return 1

    print(f"Dataset dir: {dataset_dir}")
    print(f"Images: {len(records)}")
    print(f"Port polygons: {len(port_only_manifest)}")
    print(f"Status counts: {dict(status_counts)}")
    print(f"Column counts: {dict(column_counts)}")
    print(f"QA overlays: {overlays}")
    print(f"Annotations XML: {dataset_dir / 'annotations.xml'}")
    print(f"Audit XML: {dataset_dir / 'annotations_with_nap_face.xml'}")
    print(f"Manifest CSV: {manifest_path}")
    if import_zip:
        print(f"CVAT import ZIP: {import_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
