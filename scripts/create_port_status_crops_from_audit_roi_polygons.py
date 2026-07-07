#!/usr/bin/env python3
"""Create a train/val port-status classification crop dataset from audit ROI polygons.

Input is the manifest produced by scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py.
The output layout is compatible with Ultralytics classification training:

    datasets/<name>/
      train/<class>/*.jpg
      val/<class>/*.jpg
      manifest.csv
      dataset_summary.json
      contact_sheet.jpg

The split is performed by source full-image, not by individual crop, so crops from the
same NAP photo do not leak across train and validation.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]
VALID_CLASS_SET = set(VALID_CLASSES)


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_roi_poly(value: str) -> np.ndarray:
    pts = json.loads(value)
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    if arr.shape != (4, 2):
        raise ValueError(f"roi_poly_2d must contain 4 points, got {arr.shape}")
    return arr


def rotated_roi_crop(img_bgr: np.ndarray, poly: np.ndarray, border_value=(0, 0, 0)) -> np.ndarray:
    """Perspective-warp polygon points ordered TL, TR, BR, BL into a rectangle."""
    width = int(round(max(np.linalg.norm(poly[1] - poly[0]), np.linalg.norm(poly[2] - poly[3]))))
    height = int(round(max(np.linalg.norm(poly[3] - poly[0]), np.linalg.norm(poly[2] - poly[1]))))
    width = max(1, width)
    height = max(1, height)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv.getPerspectiveTransform(poly.astype(np.float32), dst)
    return cv.warpPerspective(
        img_bgr, M, (width, height),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=border_value,
    )


def axis_aligned_crop(img_bgr: np.ndarray, row: dict[str, str]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    xtl = max(0, int(np.floor(float(row["xtl"]))))
    ytl = max(0, int(np.floor(float(row["ytl"]))))
    xbr = min(w, int(np.ceil(float(row["xbr"]))))
    ybr = min(h, int(np.ceil(float(row["ybr"]))))
    if xbr <= xtl or ybr <= ytl:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return img_bgr[ytl:ybr, xtl:xbr]


def safe_name(*parts: str) -> str:
    raw = "__".join(parts)
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in raw)


def split_images_by_source(rows: list[dict[str, str]], val_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_image[row["image"]].append(row)
    images = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction))) if images else 0
    val_images = set(images[:n_val])
    train_images = set(images[n_val:])
    if not train_images:
        raise RuntimeError("Train split is empty; reduce --val-fraction")
    return train_images, val_images


def write_contact_sheet(dataset_root: Path, out_path: Path, max_per_class: int = 12) -> None:
    samples: list[tuple[Path, str]] = []
    for split in ["train", "val"]:
        for cls in VALID_CLASSES:
            samples.extend((p, f"{split}/{cls}") for p in sorted((dataset_root / split / cls).glob("*.jpg"))[:max_per_class])
    if not samples:
        return
    thumb_w, thumb_h, label_h = 160, 96, 34
    cols = 6
    rows = (len(samples) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (path, label) in enumerate(samples):
        x0 = (idx % cols) * thumb_w
        y0 = (idx // cols) * (thumb_h + label_h)
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((thumb_w, thumb_h))
            sheet.paste(im, (x0 + (thumb_w - im.width) // 2, y0))
        except Exception as exc:
            draw.text((x0 + 2, y0 + 2), f"ERR: {exc}", fill=(160, 0, 0))
        draw.text((x0 + 2, y0 + thumb_h + 2), label[:28], fill=(0, 0, 0))
        draw.text((x0 + 2, y0 + thumb_h + 16), path.stem[-28:], fill=(60, 60, 60))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest.csv from audit ROI polygon generation")
    ap.add_argument("--images-dir", required=True, help="Directory containing images_cvat output")
    ap.add_argument("--output-dir", required=True, help="Output classification dataset directory")
    ap.add_argument("--crop-mode", choices=["rotated-polygon", "axis-aligned"], default="rotated-polygon")
    ap.add_argument("--image-size", type=int, default=224, help="Resize crop to square size; pass 0 to keep native crop size")
    ap.add_argument("--val-fraction", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20260705)
    ap.add_argument("--clean", action="store_true", help="Remove output dir before writing")
    args = ap.parse_args()

    manifest = resolve_path(args.manifest)
    images_dir = resolve_path(args.images_dir)
    out_dir = resolve_path(args.output_dir)

    if not manifest.exists():
        raise FileNotFoundError(manifest)
    if not images_dir.exists():
        raise FileNotFoundError(images_dir)
    if out_dir.exists() and args.clean:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with manifest.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    valid_rows = [r for r in rows if r.get("status") in VALID_CLASS_SET]
    invalid_status = Counter(r.get("status", "") for r in rows if r.get("status") not in VALID_CLASS_SET)
    if not valid_rows:
        raise RuntimeError("No rows with valid status labels were found")

    train_images, val_images = split_images_by_source(valid_rows, args.val_fraction, args.seed)

    out_manifest_rows: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    image_cache: dict[str, np.ndarray] = {}

    for cls in VALID_CLASSES:
        (out_dir / "train" / cls).mkdir(parents=True, exist_ok=True)
        (out_dir / "val" / cls).mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(valid_rows, start=1):
        image_name = row["image"]
        status = row["status"]
        split = "val" if image_name in val_images else "train"
        image_path = images_dir / image_name
        try:
            if image_name not in image_cache:
                img = cv.imread(str(image_path), cv.IMREAD_COLOR)
                if img is None:
                    raise IOError(f"Could not read image {image_path}")
                image_cache[image_name] = img
            img = image_cache[image_name]
            if args.crop_mode == "rotated-polygon":
                crop = rotated_roi_crop(img, parse_roi_poly(row["roi_poly_2d"]))
            else:
                crop = axis_aligned_crop(img, row)
            if crop.size == 0:
                raise ValueError("empty crop")
            if args.image_size and args.image_size > 0:
                crop = cv.resize(crop, (args.image_size, args.image_size), interpolation=cv.INTER_AREA)
            filename = safe_name(Path(image_name).stem, row["port_id"], status) + ".jpg"
            dst = out_dir / split / status / filename
            ok = cv.imwrite(str(dst), crop)
            if not ok:
                raise IOError(f"cv.imwrite failed: {dst}")
            out_manifest_rows.append({
                "crop_path": dst.relative_to(PROJECT_ROOT).as_posix() if dst.is_relative_to(PROJECT_ROOT) else str(dst),
                "split": split,
                "class": status,
                "source_image": image_name,
                "config": row.get("config", ""),
                "port_id": row.get("port_id", ""),
                "column": row.get("column", ""),
                "splitter": row.get("splitter", ""),
                "splitter_number": row.get("splitter_number", ""),
                "splitter_port": row.get("splitter_port", ""),
                "port_number": row.get("port_number", ""),
                "relative_port_number": row.get("relative_port_number", ""),
                "source_manifest": str(manifest),
                "crop_mode": args.crop_mode,
                "image_size": str(args.image_size),
            })
        except Exception as exc:
            failures.append({"row": str(i), "image": image_name, "port_id": row.get("port_id", ""), "error": str(exc)})

    out_manifest = out_dir / "manifest.csv"
    fieldnames = [
        "crop_path", "split", "class", "source_image", "config", "port_id", "column", "splitter",
        "splitter_number", "splitter_port", "port_number", "relative_port_number", "source_manifest", "crop_mode", "image_size",
    ]
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_manifest_rows)

    split_class_counts = Counter((r["split"], r["class"]) for r in out_manifest_rows)
    class_counts = Counter(r["class"] for r in out_manifest_rows)
    source_image_counts = Counter(r["source_image"] for r in out_manifest_rows)
    bad_image_counts = {img: n for img, n in source_image_counts.items() if n != 24}
    summary = {
        "output_dir": str(out_dir),
        "source_manifest": str(manifest),
        "images_dir": str(images_dir),
        "crop_mode": args.crop_mode,
        "image_size": args.image_size,
        "source_rows": len(rows),
        "valid_rows": len(valid_rows),
        "invalid_status_counts": dict(invalid_status),
        "crops_written": len(out_manifest_rows),
        "failures": failures[:50],
        "failure_count": len(failures),
        "source_images": len(source_image_counts),
        "train_source_images": len(train_images),
        "val_source_images": len(val_images),
        "class_counts": dict(class_counts),
        "split_class_counts": {f"{split}/{cls}": count for (split, cls), count in sorted(split_class_counts.items())},
        "source_images_with_not_24_crops": bad_image_counts,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Dataset 3.1 Port-Status Crop Classification Dataset\n\n"
        f"- Source manifest: `{manifest}`\n"
        f"- Images directory: `{images_dir}`\n"
        f"- Crop mode: `{args.crop_mode}`\n"
        f"- Image size: `{args.image_size}`\n"
        "- Classes: `occupied`, `vacant_with_dustcap`, `vacant_without_dustcap`\n"
        "- Split policy: source full images are split before crops to avoid train/validation leakage.\n\n"
        "See `dataset_summary.json` and `manifest.csv` for counts and traceability.\n",
        encoding="utf-8",
    )
    write_contact_sheet(out_dir, out_dir / "contact_sheet.jpg")
    print(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
