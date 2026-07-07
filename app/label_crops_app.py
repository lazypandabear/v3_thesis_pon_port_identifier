import os
import csv
import glob
import io
import json
import shutil
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image, ImageDraw

try:
    # streamlit-drawable-canvas 0.9.3 expects Streamlit's old image_to_url helper.
    # Streamlit 1.57 moved it to streamlit.elements.lib.image_utils and changed
    # the width argument to a LayoutConfig object, so add a small compatibility shim.
    import streamlit.elements.image as _st_legacy_image
    from streamlit.elements.lib import image_utils as _st_image_utils
    from streamlit.elements.lib.layout_utils import LayoutConfig as _StLayoutConfig

    if not hasattr(_st_legacy_image, "image_to_url"):
        def _canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
            return _st_image_utils.image_to_url(
                image,
                _StLayoutConfig(width=width),
                clamp,
                channels,
                output_format,
                image_id,
            )
        _st_legacy_image.image_to_url = _canvas_image_to_url

    from streamlit_drawable_canvas import st_canvas
except Exception:
    st_canvas = None

# -----------------------------
# Config
# -----------------------------
DEFAULT_LABELS = [
    "occupied",
    "vacant_with_dustcap",
    "vacant_without_dustcap",
    "unknown",
]

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".webp")


@dataclass
class Record:
    crop_path: str
    image_id: str
    port_id: str
    label: str


def parse_ids_from_filename(path: str) -> Tuple[str, str]:
    """
    Expected filename format:
      IMG001__NP2_P5.jpg
    Returns: (image_id, port_id)
    If it can't parse, it falls back to (basename, "unknown_port")
    """
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    if "__" in name:
        image_id, port_id = name.split("__", 1)
        return image_id, port_id
    return name, "unknown_port"


def scan_images(root: str) -> List[str]:
    # recursive scan
    paths = []
    for ext in SUPPORTED_EXT:
        paths.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    # stable ordering
    paths = sorted(set(paths))
    return paths


def load_existing_labels(csv_path: str) -> Dict[str, Record]:
    records: Dict[str, Record] = {}
    if not os.path.isfile(csv_path):
        return records

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            crop_path = row.get("crop_path", "").strip()
            if not crop_path:
                continue
            image_id = row.get("image_id", "").strip()
            port_id = row.get("port_id", "").strip()
            label = row.get("label", "").strip()
            records[crop_path] = Record(crop_path=crop_path, image_id=image_id, port_id=port_id, label=label)
    return records


def write_all_labels(csv_path: str, records: Dict[str, Record]) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_path", "image_id", "port_id", "label"])
        writer.writeheader()
        for k in sorted(records.keys()):
            r = records[k]
            writer.writerow({
                "crop_path": r.crop_path,
                "image_id": r.image_id,
                "port_id": r.port_id,
                "label": r.label,
            })


def safe_open_image(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def safe_export_name(crop_path: str, root_dir: str) -> str:
    """Return a stable, flattened filename that stays unique for CVAT import."""
    try:
        rel = os.path.relpath(crop_path, root_dir)
    except ValueError:
        rel = os.path.basename(crop_path)
    rel_path = Path(rel)
    stem = "__".join(rel_path.with_suffix("").parts)
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in stem)
    suffix = rel_path.suffix.lower() or ".jpg"
    return f"{safe_stem}{suffix}"


def build_cvat_annotations(
    image_rows: List[dict],
    labels: List[str],
    task_name: str,
) -> ET.ElementTree:
    """Build a CVAT-for-images XML using image-level tag labels."""
    annotations = ET.Element("annotations")
    ET.SubElement(annotations, "version").text = "1.1"

    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(image_rows))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")
    ET.SubElement(task, "updated").text = datetime.now().isoformat(timespec="seconds")
    ET.SubElement(task, "subset").text = "default"
    labels_el = ET.SubElement(task, "labels")
    for label_name in labels:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = label_name
        ET.SubElement(label_el, "color").text = "#ffcc33"
        ET.SubElement(label_el, "type").text = "any"
        ET.SubElement(label_el, "attributes")

    for idx, row in enumerate(image_rows):
        image_el = ET.SubElement(
            annotations,
            "image",
            {
                "id": str(idx),
                "name": row["image_name"],
                "width": str(row["width"]),
                "height": str(row["height"]),
            },
        )
        ET.SubElement(image_el, "tag", {"label": row["label"], "source": "manual"})
    return ET.ElementTree(annotations)


def export_cvat_ready_folder(
    records: Dict[str, Record],
    root_dir: str,
    labels: List[str],
    output_dir: str,
    task_name: str,
    create_zip: bool = True,
) -> dict:
    """Export labeled crop records into a CVAT-ready folder and optional ZIP."""
    out = Path(output_dir)
    images_out = out / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    image_rows: List[dict] = []
    manifest_rows: List[dict] = []
    used_names = set()

    for crop_path, record in sorted(records.items()):
        if not record.label or record.label not in labels or not os.path.isfile(crop_path):
            continue

        export_name = safe_export_name(crop_path, root_dir)
        if export_name in used_names:
            stem, suffix = os.path.splitext(export_name)
            n = 2
            while f"{stem}__{n}{suffix}" in used_names:
                n += 1
            export_name = f"{stem}__{n}{suffix}"
        used_names.add(export_name)

        dst = images_out / export_name
        shutil.copy2(crop_path, dst)
        with Image.open(dst) as img:
            width, height = img.size

        image_name = f"images/{export_name}"
        image_rows.append({
            "image_name": image_name,
            "width": width,
            "height": height,
            "label": record.label,
        })
        manifest_rows.append({
            "source_crop_path": crop_path,
            "cvat_image_name": image_name,
            "image_id": record.image_id,
            "port_id": record.port_id,
            "label": record.label,
            "width": width,
            "height": height,
        })

    annotations_xml = out / "annotations.xml"
    tree = build_cvat_annotations(image_rows, labels, task_name)
    ET.indent(tree, space="  ")
    tree.write(annotations_xml, encoding="utf-8", xml_declaration=True)

    manifest_csv = out / "manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source_crop_path", "cvat_image_name", "image_id", "port_id", "label", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    label_counts = {label: 0 for label in labels}
    for row in manifest_rows:
        label_counts[row["label"]] = label_counts.get(row["label"], 0) + 1

    summary = {
        "output_dir": str(out),
        "images_dir": str(images_out),
        "annotations_xml": str(annotations_xml),
        "manifest_csv": str(manifest_csv),
        "exported_images": len(image_rows),
        "label_counts": label_counts,
        "task_name": task_name,
        "format": "CVAT for images 1.1 with image-level tag labels",
    }

    if create_zip:
        zip_path = out / f"{out.name}.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(annotations_xml, "annotations.xml")
            zf.write(manifest_csv, "manifest.csv")
            for image_file in sorted(images_out.iterdir(), key=lambda p: p.name.lower()):
                if image_file.is_file():
                    zf.write(image_file, f"images/{image_file.name}")
        summary["zip"] = str(zip_path)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_cvat_label_from_image(image_el: ET.Element, valid_labels: List[str]) -> Optional[str]:
    """Return the first valid label from a CVAT <image> element.

    Supports image-level <tag label="..."> exports from this app and also
    polygon/box label exports if someone imports a CVAT XML made elsewhere.
    """
    for child_name in ("tag", "polygon", "box", "rectangle"):
        for child in image_el.findall(child_name):
            label = (child.get("label") or "").strip()
            if label in valid_labels:
                return label
    return None


def build_import_lookup(paths: List[str], root_dir: str) -> Dict[str, str]:
    """Build multiple CVAT-name-to-local-path keys for forgiving imports."""
    lookup: Dict[str, str] = {}
    for path in paths:
        rel = os.path.relpath(path, root_dir).replace("\\", "/")
        base = os.path.basename(path)
        export = safe_export_name(path, root_dir)
        keys = {
            rel,
            base,
            export,
            f"images/{base}",
            f"images/{export}",
            rel.lstrip("./"),
        }
        for key in keys:
            lookup.setdefault(key, path)
    return lookup


def load_cvat_annotations_from_tree(
    tree: ET.ElementTree,
    paths: List[str],
    root_dir: str,
    valid_labels: List[str],
) -> Tuple[Dict[str, Record], dict]:
    """Convert an existing CVAT annotations.xml into app Records."""
    lookup = build_import_lookup(paths, root_dir)
    imported: Dict[str, Record] = {}
    unmatched: List[str] = []
    skipped_invalid = 0

    root = tree.getroot()
    if root is None:
        return imported, {
            "imported": 0,
            "unmatched": 0,
            "skipped_without_valid_label": 0,
            "unmatched_examples": [],
        }

    for image_el in root.findall("image"):
        image_name = (image_el.get("name") or "").strip().replace("\\", "/")
        label = parse_cvat_label_from_image(image_el, valid_labels)
        if not label:
            skipped_invalid += 1
            continue

        candidates = [
            image_name,
            os.path.basename(image_name),
            image_name.removeprefix("images/"),
        ]
        local_path = next((lookup[c] for c in candidates if c in lookup), None)
        if local_path is None:
            unmatched.append(image_name)
            continue

        image_id, port_id = parse_ids_from_filename(local_path)
        imported[local_path] = Record(
            crop_path=local_path,
            image_id=image_id,
            port_id=port_id,
            label=label,
        )

    summary = {
        "imported": len(imported),
        "unmatched": len(unmatched),
        "skipped_without_valid_label": skipped_invalid,
        "unmatched_examples": unmatched[:10],
    }
    return imported, summary


def load_cvat_annotations_from_path(
    annotation_path: str,
    paths: List[str],
    root_dir: str,
    valid_labels: List[str],
) -> Tuple[Dict[str, Record], dict]:
    """Load CVAT annotations from annotations.xml or a CVAT ZIP."""
    src = Path(annotation_path)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as zf:
            xml_names = [name for name in zf.namelist() if name.endswith("annotations.xml")]
            if not xml_names:
                raise ValueError(f"No annotations.xml found inside ZIP: {annotation_path}")
            with zf.open(xml_names[0]) as f:
                tree = ET.parse(f)
    else:
        tree = ET.parse(src)
    return load_cvat_annotations_from_tree(tree, paths, root_dir, valid_labels)


def load_cvat_annotations_from_bytes(
    data: bytes,
    filename: str,
    paths: List[str],
    root_dir: str,
    valid_labels: List[str],
) -> Tuple[Dict[str, Record], dict]:
    """Load CVAT annotations from an uploaded XML or ZIP file."""
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml_names = [name for name in zf.namelist() if name.endswith("annotations.xml")]
            if not xml_names:
                raise ValueError("No annotations.xml found inside uploaded ZIP")
            with zf.open(xml_names[0]) as f:
                tree = ET.parse(f)
    else:
        tree = ET.ElementTree(ET.fromstring(data))
    return load_cvat_annotations_from_tree(tree, paths, root_dir, valid_labels)



def cvat_open_tree_from_path_or_upload(annotation_path: str, uploaded_file, extract_dir: str = "") -> Tuple[ET.ElementTree, dict]:
    """Open CVAT annotations from XML/ZIP path or uploaded XML/ZIP.

    If a ZIP is uploaded or supplied and extract_dir is set, image files inside it
    are extracted so the full-image labeler can display them like CVAT.
    """
    info = {"source": "", "extracted_images": 0, "extract_dir": extract_dir}

    def parse_zip(zf: zipfile.ZipFile) -> ET.ElementTree:
        xml_names = [name for name in zf.namelist() if name.endswith("annotations.xml")]
        if not xml_names:
            raise ValueError("No annotations.xml found inside CVAT ZIP")
        if extract_dir:
            out = Path(extract_dir)
            out.mkdir(parents=True, exist_ok=True)
            for name in zf.namelist():
                lower = name.lower()
                if lower.endswith(SUPPORTED_EXT) and not name.endswith("/"):
                    target = out / Path(name).name
                    if not target.exists():
                        with zf.open(name) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        info["extracted_images"] += 1
        with zf.open(xml_names[0]) as f:
            return ET.parse(f)

    if uploaded_file is not None:
        info["source"] = uploaded_file.name
        data = uploaded_file.getvalue()
        if uploaded_file.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                return parse_zip(zf), info
        return ET.ElementTree(ET.fromstring(data)), info

    path = Path(annotation_path)
    if not path.exists():
        raise FileNotFoundError(f"Annotation source not found: {annotation_path}")
    info["source"] = str(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            return parse_zip(zf), info
    return ET.parse(path), info


def cvat_image_lookup(image_dir: str) -> Dict[str, str]:
    paths = scan_images(image_dir) if os.path.isdir(image_dir) else []
    lookup: Dict[str, str] = {}
    for path in paths:
        rel = os.path.relpath(path, image_dir).replace("\\", "/")
        base = os.path.basename(path)
        lookup.setdefault(rel, path)
        lookup.setdefault(base, path)
        lookup.setdefault(f"images/{base}", path)
    return lookup


def cvat_get_attr(el: ET.Element, name: str, default: str = "") -> str:
    for attr in el.findall("attribute"):
        if (attr.get("name") or "") == name:
            return (attr.text or "").strip()
    return default


def cvat_set_attr(el: ET.Element, name: str, value: str) -> None:
    for attr in el.findall("attribute"):
        if (attr.get("name") or "") == name:
            attr.text = value
            return
    attr = ET.SubElement(el, "attribute", {"name": name})
    attr.text = value


def cvat_shape_points(shape: ET.Element) -> List[Tuple[float, float]]:
    if shape.tag == "polygon":
        pts = []
        for pair in (shape.get("points") or "").split(";"):
            if not pair.strip() or "," not in pair:
                continue
            x, y = pair.split(",", 1)
            pts.append((float(x), float(y)))
        return pts
    if shape.tag in ("box", "rectangle"):
        xtl = float(shape.get("xtl", "0"))
        ytl = float(shape.get("ytl", "0"))
        xbr = float(shape.get("xbr", "0"))
        ybr = float(shape.get("ybr", "0"))
        return [(xtl, ytl), (xbr, ytl), (xbr, ybr), (xtl, ybr)]
    return []


def cvat_shape_key(image_name: str, shape: ET.Element, index: int) -> str:
    port_id = cvat_get_attr(shape, "port_id") or cvat_get_attr(shape, "relative_port_number") or str(index + 1)
    return f"{image_name}::{shape.tag}::{shape.get('label','')}::{port_id}::{index}"


def cvat_shapes_for_image(image_el: ET.Element, shape_label: str) -> List[ET.Element]:
    shapes: List[ET.Element] = []
    for tag in ("polygon", "box", "rectangle"):
        for shape in image_el.findall(tag):
            if not shape_label or (shape.get("label") or "") == shape_label:
                shapes.append(shape)
    return shapes


def cvat_count_statuses(tree: ET.ElementTree, shape_label: str, status_attr: str, labels: List[str]) -> dict:
    counts = {label: 0 for label in labels}
    counts["__blank__"] = 0
    total = 0
    for image_el in tree.getroot().findall("image"):
        for shape in cvat_shapes_for_image(image_el, shape_label):
            total += 1
            status = cvat_get_attr(shape, status_attr)
            if status:
                counts[status] = counts.get(status, 0) + 1
            else:
                counts["__blank__"] += 1
    counts["__total__"] = total
    return counts


def cvat_shape_bbox(shape: ET.Element) -> Optional[Tuple[float, float, float, float]]:
    pts = cvat_shape_points(shape)
    if not pts:
        return None
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    return min(xs), min(ys), max(xs), max(ys)


def cvat_shape_centroid(shape: ET.Element) -> Optional[Tuple[float, float]]:
    pts = cvat_shape_points(shape)
    if not pts:
        return None
    return sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)


def cvat_point_in_polygon(x: float, y: float, pts: List[Tuple[float, float]]) -> bool:
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def cvat_point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    cx = ax + t * dx
    cy = ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def cvat_segments_intersect(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> bool:
    def orient(p, q, r):
        return (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])

    def on_segment(p, q, r):
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    eps = 1e-9
    return (abs(o1) < eps and on_segment(a, c, b)) or (abs(o2) < eps and on_segment(a, d, b)) or (abs(o3) < eps and on_segment(c, a, d)) or (abs(o4) < eps and on_segment(c, b, d))


def cvat_canvas_stroke_points(canvas_json: Optional[dict], x_scale: float, y_scale: float) -> List[Tuple[float, float]]:
    if not canvas_json:
        return []
    objects = canvas_json.get("objects") or []
    if not objects:
        return []
    obj = objects[-1]
    pts: List[Tuple[float, float]] = []
    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))

    if obj.get("type") == "path":
        for cmd in obj.get("path") or []:
            if not cmd:
                continue
            # Fabric path commands commonly end with the current x,y. For Q curves,
            # this is the final pair; for M/L it is the only pair.
            nums = [float(v) for v in cmd[1:] if isinstance(v, (int, float))]
            if len(nums) >= 2:
                x, y = nums[-2], nums[-1]
                # Different Fabric.js versions serialize path points either as
                # canvas coordinates or as path-local coordinates plus left/top.
                # Keep both candidates so the line-paint selector remains robust.
                pts.append((x * x_scale, y * y_scale))
                pts.append(((left + x) * x_scale, (top + y) * y_scale))
    elif obj.get("type") == "line":
        x1 = left + float(obj.get("x1", 0))
        y1 = top + float(obj.get("y1", 0))
        x2 = left + float(obj.get("x2", 0))
        y2 = top + float(obj.get("y2", 0))
        pts.extend([(x1 * x_scale, y1 * y_scale), (x2 * x_scale, y2 * y_scale)])

    return pts


def cvat_line_paint_select_shape(shape: ET.Element, stroke_pts: List[Tuple[float, float]], tolerance: float = 8.0) -> bool:
    shape_pts = cvat_shape_points(shape)
    if len(shape_pts) < 2 or len(stroke_pts) < 2:
        return False
    bbox = cvat_shape_bbox(shape)
    if bbox is None:
        return False
    sx1, sy1, sx2, sy2 = bbox
    expanded = (sx1 - tolerance, sy1 - tolerance, sx2 + tolerance, sy2 + tolerance)
    closed_shape = shape_pts + [shape_pts[0]]

    for p in stroke_pts:
        if expanded[0] <= p[0] <= expanded[2] and expanded[1] <= p[1] <= expanded[3]:
            if cvat_point_in_polygon(p[0], p[1], shape_pts):
                return True
            if any(cvat_point_to_segment_distance(p[0], p[1], a[0], a[1], b[0], b[1]) <= tolerance for a, b in zip(closed_shape, closed_shape[1:])):
                return True

    for a, b in zip(stroke_pts, stroke_pts[1:]):
        if max(a[0], b[0]) < expanded[0] or min(a[0], b[0]) > expanded[2] or max(a[1], b[1]) < expanded[1] or min(a[1], b[1]) > expanded[3]:
            continue
        for c, d in zip(closed_shape, closed_shape[1:]):
            if cvat_segments_intersect(a, b, c, d):
                return True
    return False


def cvat_draw_overlay(
    img: Image.Image,
    image_el: ET.Element,
    shape_label: str,
    status_attr: str,
    port_id_attr: str,
    fill_opacity: float = 0.0,
    show_text_labels: bool = False,
) -> Image.Image:
    overlay = img.convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    palette = {
        "occupied": (255, 80, 80, 230),
        "vacant_with_dustcap": (60, 180, 255, 230),
        "vacant_without_dustcap": (255, 190, 40, 230),
        "unknown": (180, 180, 180, 230),
        "": (180, 180, 180, 230),
    }
    fill_alpha = max(0, min(255, int(round(255 * fill_opacity))))
    for i, shape in enumerate(cvat_shapes_for_image(image_el, shape_label), start=1):
        pts = cvat_shape_points(shape)
        if not pts:
            continue
        status = cvat_get_attr(shape, status_attr)
        color = palette.get(status, (120, 255, 120, 230))
        line = pts + [pts[0]]
        if fill_alpha > 0:
            fill = (color[0], color[1], color[2], fill_alpha)
            try:
                draw.polygon(pts, fill=fill)
            except Exception:
                pass
        draw.line(line, fill=color, width=4)
        if show_text_labels:
            cx = sum(x for x, _ in pts) / len(pts)
            cy = sum(y for _, y in pts) / len(pts)
            port_id = cvat_get_attr(shape, port_id_attr) or cvat_get_attr(shape, "relative_port_number") or str(i)
            text = f"{port_id}: {status or 'blank'}"
            draw.rectangle((cx - 3, cy - 17, cx + max(80, len(text) * 7), cy + 3), fill=(0, 0, 0, 95))
            draw.text((cx, cy - 16), text, fill=(255, 255, 255, 235))
    return overlay.convert("RGB")


def cvat_latest_canvas_rect(canvas_json: Optional[dict], x_scale: float, y_scale: float) -> Optional[Tuple[float, float, float, float]]:
    if not canvas_json:
        return None
    objects = canvas_json.get("objects") or []
    if not objects:
        return None
    obj = objects[-1]
    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))
    width = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
    height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
    x1, x2 = sorted([left * x_scale, (left + width) * x_scale])
    y1, y2 = sorted([top * y_scale, (top + height) * y_scale])
    if abs(x2 - x1) < 2 or abs(y2 - y1) < 2:
        return None
    return x1, y1, x2, y2


def cvat_keys_in_range(rows: List[tuple], start_number: int, end_number: int) -> List[str]:
    lo, hi = sorted([int(start_number), int(end_number)])
    return [row[0] for row in rows if lo <= row[6] <= hi]


def cvat_write_tree(tree: ET.ElementTree, output_xml: str) -> None:
    out = Path(output_xml)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=True)


def render_cvat_image_annotation_labeler(
    image_dir: str,
    annotation_path: str,
    uploaded_annotation,
    output_xml: str,
    shape_label: str,
    status_attr: str,
    port_id_attr: str,
    extract_upload_dir: str,
    labels: List[str],
) -> None:
    st.title("NAP Port CVAT Annotation Batch Labeler")
    st.caption("Import full images + CVAT annotations.xml, see port polygons/boxes onscreen, then batch-label ports without starting from scratch.")

    if "cvat_tree" not in st.session_state:
        st.session_state.cvat_tree = None
        st.session_state.cvat_source_signature = ""
        st.session_state.cvat_image_idx = 0

    load_col, save_col = st.columns([1, 1])
    with load_col:
        if st.button("Load / reload CVAT annotations", type="primary", use_container_width=True):
            tree, info = cvat_open_tree_from_path_or_upload(annotation_path, uploaded_annotation, extract_upload_dir)
            st.session_state.cvat_tree = tree
            st.session_state.cvat_source_signature = info.get("source", "")
            st.session_state.cvat_image_idx = 0
            st.success(f"Loaded CVAT annotations from {info.get('source')}")
            if info.get("extracted_images"):
                st.info(f"Extracted {info['extracted_images']} images to {info.get('extract_dir')}")
    with save_col:
        if st.button("Save output annotations.xml", use_container_width=True):
            if st.session_state.cvat_tree is None:
                st.error("Load annotations first.")
            else:
                cvat_write_tree(st.session_state.cvat_tree, output_xml)
                st.success(f"Saved: {output_xml}")

    if st.session_state.cvat_tree is None:
        # Auto-load from existing output XML first, otherwise input path, so refreshes keep work visible.
        auto_source = output_xml if output_xml and Path(output_xml).exists() else annotation_path
        try:
            tree, _ = cvat_open_tree_from_path_or_upload(auto_source, uploaded_annotation, extract_upload_dir)
            st.session_state.cvat_tree = tree
            st.session_state.cvat_source_signature = auto_source
            st.info(f"Auto-loaded annotations from {auto_source}")
        except Exception as exc:
            st.warning(f"Load annotations to begin. Current load issue: {exc}")
            return

    tree = st.session_state.cvat_tree
    images = tree.getroot().findall("image")
    if not images:
        st.error("No <image> entries found in annotations.xml.")
        return

    counts = cvat_count_statuses(tree, shape_label, status_attr, labels)
    m1, m2, m3 = st.columns(3)
    m1.metric("Images in XML", len(images))
    m2.metric("Editable shapes", counts.get("__total__", 0))
    m3.metric("Blank status", counts.get("__blank__", 0))
    st.write("**Status counts:** " + ", ".join(f"{k}: {v}" for k, v in counts.items() if not k.startswith("__")))

    idx = max(0, min(st.session_state.cvat_image_idx, len(images) - 1))
    image_el = images[idx]
    image_name = (image_el.get("name") or "").replace("\\", "/")
    lookup = cvat_image_lookup(image_dir)
    image_path = lookup.get(image_name) or lookup.get(os.path.basename(image_name))

    nav_a, nav_b, nav_c, nav_d = st.columns([1, 1, 2, 1])
    with nav_a:
        if st.button("◀ Previous image", use_container_width=True):
            st.session_state.cvat_image_idx = max(0, idx - 1)
            st.rerun()
    with nav_b:
        if st.button("Next image ▶", use_container_width=True):
            st.session_state.cvat_image_idx = min(len(images) - 1, idx + 1)
            st.rerun()
    with nav_c:
        jump = st.number_input("Image index", min_value=0, max_value=len(images)-1, value=idx, step=1)
    with nav_d:
        if st.button("Jump", use_container_width=True):
            st.session_state.cvat_image_idx = int(jump)
            st.rerun()

    st.write(f"**Current image:** `{image_name}` ({idx + 1}/{len(images)})")
    shapes = cvat_shapes_for_image(image_el, shape_label)
    st.write(f"**{shape_label} polygons/boxes on this image:** {len(shapes)}")

    left, right = st.columns([3, 2])
    with left:
        if not image_path or not os.path.isfile(image_path):
            st.error(f"Image not found in folder `{image_dir}` for XML image name `{image_name}`.")
            st.info("If you uploaded a CVAT ZIP, set Full images folder to the extract folder shown above, usually `dataset/imported_cvat_images`.")
        else:
            img = safe_open_image(image_path)
            if img is None:
                st.error(f"Cannot open image: {image_path}")
            else:
                overlay_fill_opacity = st.slider(
                    "Existing label fill opacity",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1,
                    help="0% is outline-only. Increase only if you intentionally want light filled labels.",
                ) / 100.0
                show_text_labels = st.checkbox(
                    "Show port/status text on image",
                    value=False,
                    help="Keep this off for a clean view; the current labels are still listed on the right.",
                )
                enable_drag_select = st.checkbox(
                    "Enable line-paint selection",
                    value=True,
                    help="Paint a line across the ports you want; any port polygon/box the line intersects is selected.",
                )
                overlay_img = cvat_draw_overlay(
                    img,
                    image_el,
                    shape_label,
                    status_attr,
                    port_id_attr,
                    fill_opacity=overlay_fill_opacity,
                    show_text_labels=show_text_labels,
                )
                if enable_drag_select:
                    if st_canvas is None:
                        st.warning("Line-paint selection needs `streamlit-drawable-canvas`. Install it with: pip install streamlit-drawable-canvas")
                        st.image(overlay_img, use_container_width=True)
                    else:
                        display_width = min(1000, img.width)
                        display_height = int(round(img.height * (display_width / img.width)))
                        canvas_result = st_canvas(
                            fill_color="rgba(0, 0, 0, 0)",
                            stroke_width=10,
                            stroke_color="#00FF00",
                            background_image=overlay_img.resize((display_width, display_height)),
                            update_streamlit=True,
                            height=display_height,
                            width=display_width,
                            drawing_mode="freedraw",
                            key=f"cvat_line_paint_canvas_{idx}_{image_name}",
                        )
                        stroke_pts = cvat_canvas_stroke_points(
                            canvas_result.json_data if canvas_result else None,
                            x_scale=img.width / display_width,
                            y_scale=img.height / display_height,
                        )
                        if stroke_pts:
                            drag_keys = [
                                cvat_shape_key(image_name, shape, i)
                                for i, shape in enumerate(shapes)
                                if cvat_line_paint_select_shape(shape, stroke_pts, tolerance=10.0)
                            ]
                            st.caption(f"Line-paint currently intersects {len(drag_keys)} port(s).")
                            if st.button("Use line-paint selection", use_container_width=True):
                                st.session_state[f"cvat_selected_keys_{image_name}"] = drag_keys
                                st.success(f"Selected {len(drag_keys)} port(s) from line-paint selection.")
                        else:
                            st.caption("Paint one green line across the ports you want to update, then click 'Use line-paint selection'.")
                else:
                    st.image(overlay_img, use_container_width=True)

    with right:
        st.subheader("Batch label ports on current image")
        rows = []
        default_keys = []
        for i, shape in enumerate(shapes):
            status = cvat_get_attr(shape, status_attr)
            port_id = cvat_get_attr(shape, port_id_attr) or cvat_get_attr(shape, "relative_port_number") or str(i + 1)
            splitter = cvat_get_attr(shape, "splitter") or cvat_get_attr(shape, "splitter_number")
            column = cvat_get_attr(shape, "column")
            key = cvat_shape_key(image_name, shape, i)
            label_text = f"{i+1:02d} | {port_id} | {status or 'blank'} | splitter {splitter or '-'} | col {column or '-'}"
            rows.append((key, label_text, status, splitter, column, port_id, i + 1))
            if not status or status == "unknown":
                default_keys.append(key)

        filter_mode = st.selectbox(
            "Default selection",
            ["line-paint selected", "from-to port number", "blank/unknown", "all ports", "none", "by splitter", "by column"],
        )
        drag_selection_key = f"cvat_selected_keys_{image_name}"
        default_selection = st.session_state.get(drag_selection_key, [])
        if filter_mode == "from-to port number":
            range_cols = st.columns(2)
            with range_cols[0]:
                from_port = st.number_input("From port #", min_value=1, max_value=max(1, len(rows)), value=1, step=1)
            with range_cols[1]:
                to_port = st.number_input("To port #", min_value=1, max_value=max(1, len(rows)), value=min(8, max(1, len(rows))), step=1)
            default_selection = cvat_keys_in_range(rows, from_port, to_port)
        elif filter_mode == "blank/unknown":
            default_selection = default_keys
        elif filter_mode == "all ports":
            default_selection = [r[0] for r in rows]
        elif filter_mode == "none":
            default_selection = []
        elif filter_mode == "by splitter":
            splitter_value = st.text_input("Splitter value", value="1")
            default_selection = [r[0] for r in rows if r[3] == splitter_value]
        elif filter_mode == "by column":
            column_value = st.text_input("Column value", value="1")
            default_selection = [r[0] for r in rows if r[4] == column_value]

        key_to_label = {key: label_text for key, label_text, *_ in rows}
        selected = st.multiselect(
            "Ports to update",
            options=[r[0] for r in rows],
            default=[k for k in default_selection if k in key_to_label],
            format_func=lambda k: key_to_label.get(k, k),
        )
        new_status = st.selectbox("Assign status", labels, index=0 if labels else None)
        autosave_xml = st.checkbox("Save XML immediately after batch update", value=True)

        if st.button("Apply status to selected ports", type="primary", use_container_width=True):
            selected_set = set(selected)
            changed = 0
            for i, shape in enumerate(shapes):
                if cvat_shape_key(image_name, shape, i) in selected_set:
                    cvat_set_attr(shape, status_attr, new_status)
                    changed += 1
            if autosave_xml:
                cvat_write_tree(tree, output_xml)
            st.success(f"Updated {changed} port annotations to `{new_status}`." + (f" Saved: {output_xml}" if autosave_xml else ""))
            st.rerun()

        if st.button("Apply status to ALL ports on this image", use_container_width=True):
            for shape in shapes:
                cvat_set_attr(shape, status_attr, new_status)
            if autosave_xml:
                cvat_write_tree(tree, output_xml)
            st.success(f"Updated all {len(shapes)} ports on this image to `{new_status}`.")
            st.rerun()

        st.divider()
        st.subheader("Current image port list")
        for _, label_text, *_ in rows:
            st.caption(label_text)

def next_unlabeled_index(paths: List[str], records: Dict[str, Record], start: int) -> int:
    n = len(paths)
    for i in range(start, n):
        if paths[i] not in records:
            return i
    return min(start, n - 1) if n else 0


def prev_unlabeled_index(paths: List[str], records: Dict[str, Record], start: int) -> int:
    for i in range(start, -1, -1):
        if paths[i] not in records:
            return i
    return max(start, 0)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="NAP Port ROI Labeler", layout="wide")

st.title("NAP Port ROI Labeler (Option A: Label Cropped Patches)")

with st.sidebar:
    app_mode = st.selectbox(
        "Labeler mode",
        ["CVAT image annotation labeler", "Crop patch labeler"],
        help="Use CVAT image annotation mode to import full images plus annotations.xml and batch-label port polygons/boxes. Use crop mode for one-crop-at-a-time labeling.",
    )
    st.subheader("Crop dataset")
    root_dir = st.text_input("Crops folder", value="dataset/crops")
    labels_csv = st.text_input("Labels CSV output", value="dataset/labels.csv")
    labels = st.text_area("Label set (one per line)", value="\n".join(DEFAULT_LABELS)).strip().splitlines()
    labels = [x.strip() for x in labels if x.strip()]

    st.divider()
    st.subheader("Behavior")
    autosave = st.checkbox("Autosave after each label", value=True)
    skip_labeled = st.checkbox("Jump to next unlabeled", value=True)
    sort_to_folders = st.checkbox("Copy labeled images into class folders", value=False)
    class_out_dir = st.text_input("Class folders output (optional)", value="dataset/class_sorted")

    st.divider()
    st.subheader("CVAT-ready export")
    create_cvat_ready = st.checkbox("Create CVAT-ready folder", value=True)
    cvat_ready_dir = st.text_input("CVAT-ready folder", value="dataset/cvat_ready_port_status_labels")
    cvat_task_name = st.text_input("CVAT task name", value="NAP Port Status Crop Labels")
    cvat_create_zip = st.checkbox("Create CVAT import ZIP", value=True)
    cvat_auto_export = st.checkbox("Update CVAT-ready folder after each label", value=False)

    st.divider()
    st.subheader("Import existing annotations")
    import_annotation_path = st.text_input(
        "Existing CVAT XML/ZIP path",
        value="",
        help="Optional local path to annotations.xml or a CVAT ZIP. Imported labels are matched to crop filenames.",
    )
    uploaded_annotation = st.file_uploader(
        "Or upload existing annotations.xml / CVAT ZIP",
        type=["xml", "zip"],
    )
    import_overwrite = st.checkbox("Overwrite existing CSV labels during import", value=False)
    import_save_csv = st.checkbox("Save CSV after import", value=True)
    import_now = st.button("Import existing annotations", use_container_width=True)

    st.divider()
    st.subheader("CVAT image annotation labeler")
    cvat_image_dir = st.text_input(
        "Full images folder",
        value="dataset/validation/traditional_validation_dataset_v3/source_images",
        help="Folder containing the full images referenced by annotations.xml.",
    )
    cvat_annotation_path = st.text_input(
        "Input annotations.xml / CVAT ZIP",
        value="dataset/validation/traditional_validation_dataset_v3/annotations.xml",
        help="Existing CVAT annotations.xml or CVAT ZIP to continue from.",
    )
    cvat_annotation_upload = st.file_uploader(
        "Or upload CVAT annotations.xml / ZIP for full-image mode",
        type=["xml", "zip"],
        key="full_cvat_upload",
    )
    cvat_output_xml = st.text_input(
        "Output annotations.xml",
        value="dataset/validation/traditional_validation_dataset_v3/annotations_labeled_by_streamlit.xml",
    )
    cvat_shape_label = st.text_input("Shape label to edit", value="port")
    cvat_status_attr = st.text_input("Status attribute name", value="status")
    cvat_port_id_attr = st.text_input("Port ID display attribute", value="port_id")
    cvat_extract_upload_dir = st.text_input("Extract uploaded ZIP images to", value="dataset/imported_cvat_images")

    st.divider()
    st.subheader("Shortcuts")
    st.write("Use the buttons below. Keyboard shortcuts depend on browser; keep it button-driven for reliability.")


if app_mode == "CVAT image annotation labeler":
    render_cvat_image_annotation_labeler(
        image_dir=cvat_image_dir,
        annotation_path=cvat_annotation_path,
        uploaded_annotation=cvat_annotation_upload,
        output_xml=cvat_output_xml,
        shape_label=cvat_shape_label,
        status_attr=cvat_status_attr,
        port_id_attr=cvat_port_id_attr,
        extract_upload_dir=cvat_extract_upload_dir,
        labels=labels,
    )
    st.stop()

if not os.path.isdir(root_dir):
    st.error(f"Folder not found: {root_dir}")
    st.stop()

paths = scan_images(root_dir)
if not paths:
    st.warning("No images found. Check your crops folder.")
    st.stop()

existing = load_existing_labels(labels_csv)

if import_now:
    try:
        if uploaded_annotation is not None:
            imported_records, import_summary = load_cvat_annotations_from_bytes(
                uploaded_annotation.getvalue(),
                uploaded_annotation.name,
                paths,
                root_dir,
                labels,
            )
        elif import_annotation_path.strip():
            imported_records, import_summary = load_cvat_annotations_from_path(
                import_annotation_path.strip(),
                paths,
                root_dir,
                labels,
            )
        else:
            imported_records, import_summary = {}, {
                "imported": 0,
                "unmatched": 0,
                "skipped_without_valid_label": 0,
                "unmatched_examples": [],
            }
            st.warning("Provide an existing annotations.xml path, CVAT ZIP path, or uploaded file first.")

        applied = 0
        skipped_existing = 0
        for crop_path, record in imported_records.items():
            if crop_path in existing and not import_overwrite:
                skipped_existing += 1
                continue
            existing[crop_path] = record
            applied += 1

        if import_save_csv and applied:
            write_all_labels(labels_csv, existing)

        if imported_records:
            st.success(f"Imported {applied} labels from existing annotations.")
            if skipped_existing:
                st.info(f"Skipped {skipped_existing} already-labeled crops. Enable overwrite to replace them.")
            if import_summary.get("unmatched"):
                st.warning(
                    f"{import_summary['unmatched']} annotated images did not match local crop filenames. "
                    f"Examples: {import_summary.get('unmatched_examples', [])}"
                )
            if import_summary.get("skipped_without_valid_label"):
                st.info(f"Skipped {import_summary['skipped_without_valid_label']} XML images without a valid status label.")
    except Exception as exc:
        st.error(f"Failed to import annotations: {exc}")

# session state index
if "idx" not in st.session_state:
    st.session_state.idx = 0

# start from first unlabeled if requested
if st.session_state.idx == 0 and skip_labeled:
    st.session_state.idx = next_unlabeled_index(paths, existing, 0)

idx = st.session_state.idx
idx = max(0, min(idx, len(paths) - 1))
current_path = paths[idx]
image_id, port_id = parse_ids_from_filename(current_path)
current_label = existing.get(current_path).label if current_path in existing else None

# Top status bar
c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
with c1:
    st.metric("Total crops", len(paths))
with c2:
    st.metric("Labeled", len(existing))
with c3:
    st.metric("Unlabeled", len(paths) - len(existing))
with c4:
    st.metric("Progress", f"{(len(existing)/len(paths))*100:.1f}%")

st.divider()

left, right = st.columns([3, 2])

with left:
    img = safe_open_image(current_path)
    st.write(f"**File:** `{os.path.relpath(current_path)}`")
    st.write(f"**Image ID:** `{image_id}`   |   **Port ID:** `{port_id}`")
    if current_label:
        st.info(f"Current label: **{current_label}**")
    else:
        st.warning("Current label: **UNLABELED**")

    if img is None:
        st.error("Cannot open image.")
    else:
        st.image(img, use_container_width=True)

with right:
    st.subheader("Assign label")

    def assign(label_value: str):
        existing[current_path] = Record(
            crop_path=current_path,
            image_id=image_id,
            port_id=port_id,
            label=label_value,
        )
        if sort_to_folders:
            # copy into class folder (keeps original intact)
            import shutil
            out_dir = os.path.join(class_out_dir, label_value)
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy2(current_path, os.path.join(out_dir, os.path.basename(current_path)))
        if autosave:
            write_all_labels(labels_csv, existing)
        if create_cvat_ready and cvat_auto_export:
            export_cvat_ready_folder(
                existing,
                root_dir=root_dir,
                labels=labels,
                output_dir=cvat_ready_dir,
                task_name=cvat_task_name,
                create_zip=cvat_create_zip,
            )

        # move forward
        next_i = idx + 1
        if skip_labeled:
            next_i = next_unlabeled_index(paths, existing, next_i)
        st.session_state.idx = max(0, min(next_i, len(paths) - 1))

    # label buttons
    for lab in labels:
        st.button(lab, use_container_width=True, on_click=assign, args=(lab,))

    st.divider()
    st.subheader("Navigation")

    nav1, nav2, nav3 = st.columns(3)

    with nav1:
        if st.button("◀ Prev", use_container_width=True):
            prev_i = idx - 1
            if skip_labeled:
                prev_i = prev_unlabeled_index(paths, existing, prev_i)
            st.session_state.idx = max(0, prev_i)

    with nav2:
        if st.button("Next ▶", use_container_width=True):
            next_i = idx + 1
            if skip_labeled:
                next_i = next_unlabeled_index(paths, existing, next_i)
            st.session_state.idx = min(len(paths) - 1, next_i)

    with nav3:
        if st.button("Save CSV now", use_container_width=True):
            write_all_labels(labels_csv, existing)
            st.success(f"Saved: {labels_csv}")

    if create_cvat_ready:
        st.divider()
        st.subheader("CVAT-ready export")
        if st.button("Build / update CVAT-ready folder", use_container_width=True):
            write_all_labels(labels_csv, existing)
            summary = export_cvat_ready_folder(
                existing,
                root_dir=root_dir,
                labels=labels,
                output_dir=cvat_ready_dir,
                task_name=cvat_task_name,
                create_zip=cvat_create_zip,
            )
            st.success(f"Exported {summary['exported_images']} labeled crops to {summary['output_dir']}")
            if "zip" in summary:
                st.info(f"CVAT ZIP: {summary['zip']}")
        if os.path.isdir(cvat_ready_dir):
            st.caption(f"Current CVAT-ready folder: {cvat_ready_dir}")

    st.divider()
    st.subheader("Jump")
    jump = st.number_input("Go to index", min_value=0, max_value=len(paths)-1, value=idx, step=1)
    if st.button("Jump", use_container_width=True):
        st.session_state.idx = int(jump)

st.caption("Output: labels.csv with columns crop_path, image_id, port_id, label")
