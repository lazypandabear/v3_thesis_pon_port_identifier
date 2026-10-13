#!/usr/bin/env python3
"""Build Dataset5 two-stage NAP/PON port-status classifier datasets.

Stage 1: occupancy classifier
    occupied vs vacant
    moderate context crops by default: 1.00, 1.15

Stage 2: vacant dustcap classifier
    vacant_with_dustcap vs vacant_without_dustcap
    tight port-face crops by default: 0.60, 0.75, 0.85

Input is the corrected audit ROI polygon manifest produced by
scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py.
The output layout is compatible with Ultralytics classification training.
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
VALID_STATUS = {"occupied", "vacant_with_dustcap", "vacant_without_dustcap"}


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_scale_factors(value: str) -> list[float]:
    factors: list[float] = []
    for item in value.split(','):
        item = item.strip()
        if not item:
            continue
        f = float(item)
        if f <= 0:
            raise ValueError(f"Scale factors must be positive, got {f}")
        factors.append(f)
    if not factors:
        raise ValueError("At least one scale factor is required")
    return factors


def parse_roi_poly(value: str) -> np.ndarray:
    pts = json.loads(value)
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    if arr.shape != (4, 2):
        raise ValueError(f"roi_poly_2d must contain 4 points, got {arr.shape}")
    return arr


def scale_roi_poly(poly: np.ndarray, factor: float) -> np.ndarray:
    center = poly.astype(np.float32).mean(axis=0, keepdims=True)
    return (center + (poly.astype(np.float32) - center) * float(factor)).astype(np.float32)


def rotated_roi_crop(img_bgr: np.ndarray, poly: np.ndarray, border_value=(0, 0, 0)) -> np.ndarray:
    width = int(round(max(np.linalg.norm(poly[1] - poly[0]), np.linalg.norm(poly[2] - poly[3]))))
    height = int(round(max(np.linalg.norm(poly[3] - poly[0]), np.linalg.norm(poly[2] - poly[1]))))
    width = max(1, width)
    height = max(1, height)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv.getPerspectiveTransform(poly.astype(np.float32), dst)
    return cv.warpPerspective(
        img_bgr, M, (width, height), flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT, borderValue=border_value,
    )


def safe_name(*parts: str) -> str:
    raw = "__".join(parts)
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in raw)


def split_images_by_source(rows: list[dict[str, str]], val_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    images = sorted({r["image"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction))) if images else 0
    val_images = set(images[:n_val])
    train_images = set(images[n_val:])
    if not train_images:
        raise RuntimeError("Train split is empty; reduce --val-fraction")
    return train_images, val_images


def write_contact_sheet(dataset_root: Path, classes: list[str], out_path: Path, max_per_class: int = 12) -> None:
    samples: list[tuple[Path, str]] = []
    for split in ["train", "val"]:
        for cls in classes:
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


def build_dataset(
    *,
    dataset_root: Path,
    rows: list[dict[str, str]],
    images_dir: Path,
    train_images: set[str],
    val_images: set[str],
    classes: list[str],
    label_mapper,
    scale_factors: list[float],
    image_size: int,
    source_manifest: Path,
    image_cache: dict[str, np.ndarray],
) -> dict:
    for cls in classes:
        (dataset_root / "train" / cls).mkdir(parents=True, exist_ok=True)
        (dataset_root / "val" / cls).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []

    for i, row in enumerate(rows, start=1):
        src_status = row.get("status", "")
        dst_class = label_mapper(src_status)
        if dst_class is None:
            continue
        image_name = row["image"]
        split = "val" if image_name in val_images else "train"
        try:
            if image_name not in image_cache:
                image_path = images_dir / image_name
                img = cv.imread(str(image_path), cv.IMREAD_COLOR)
                if img is None:
                    raise IOError(f"Could not read image {image_path}")
                image_cache[image_name] = img
            img = image_cache[image_name]
            base_poly = parse_roi_poly(row["roi_poly_2d"])
            for scale_factor in scale_factors:
                crop = rotated_roi_crop(img, scale_roi_poly(base_poly, scale_factor))
                if crop.size == 0:
                    raise ValueError(f"empty crop at scale {scale_factor}")
                native_h, native_w = crop.shape[:2]
                if image_size and image_size > 0:
                    crop = cv.resize(crop, (image_size, image_size), interpolation=cv.INTER_AREA)
                scale_token = f"s{scale_factor:.2f}".replace(".", "p")
                filename = safe_name(Path(image_name).stem, row["port_id"], scale_token, src_status, "to", dst_class) + ".jpg"
                dst = dataset_root / split / dst_class / filename
                if not cv.imwrite(str(dst), crop):
                    raise IOError(f"cv.imwrite failed: {dst}")
                manifest_rows.append({
                    "crop_path": dst.relative_to(PROJECT_ROOT).as_posix() if dst.is_relative_to(PROJECT_ROOT) else str(dst),
                    "split": split,
                    "class": dst_class,
                    "source_status": src_status,
                    "source_image": image_name,
                    "config": row.get("config", ""),
                    "port_id": row.get("port_id", ""),
                    "column": row.get("column", ""),
                    "splitter": row.get("splitter", ""),
                    "splitter_number": row.get("splitter_number", ""),
                    "splitter_port": row.get("splitter_port", ""),
                    "port_number": row.get("port_number", ""),
                    "relative_port_number": row.get("relative_port_number", ""),
                    "source_manifest": str(source_manifest),
                    "crop_mode": "rotated-polygon",
                    "crop_scale": f"{scale_factor:.4g}",
                    "native_crop_width": str(native_w),
                    "native_crop_height": str(native_h),
                    "image_size": str(image_size),
                })
        except Exception as exc:
            failures.append({"row": str(i), "image": image_name, "port_id": row.get("port_id", ""), "error": str(exc)})

    fieldnames = [
        "crop_path", "split", "class", "source_status", "source_image", "config", "port_id",
        "column", "splitter", "splitter_number", "splitter_port", "port_number", "relative_port_number",
        "source_manifest", "crop_mode", "crop_scale", "native_crop_width", "native_crop_height", "image_size",
    ]
    with (dataset_root / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    split_class_counts = Counter((r["split"], r["class"]) for r in manifest_rows)
    class_counts = Counter(r["class"] for r in manifest_rows)
    source_status_counts = Counter(r["source_status"] for r in manifest_rows)
    scale_counts = Counter(r["crop_scale"] for r in manifest_rows)
    split_class_scale_counts = Counter((r["split"], r["class"], r["crop_scale"]) for r in manifest_rows)
    source_image_counts = Counter(r["source_image"] for r in manifest_rows)

    summary = {
        "output_dir": str(dataset_root),
        "source_manifest": str(source_manifest),
        "images_dir": str(images_dir),
        "crop_mode": "rotated-polygon",
        "image_size": image_size,
        "scale_factors": scale_factors,
        "classes": classes,
        "source_rows": len(rows),
        "crops_written": len(manifest_rows),
        "failures": failures[:50],
        "failure_count": len(failures),
        "source_images": len(source_image_counts),
        "train_source_images": len(train_images),
        "val_source_images": len(val_images),
        "class_counts": dict(class_counts),
        "source_status_counts": dict(source_status_counts),
        "scale_counts": dict(scale_counts),
        "split_class_counts": {f"{split}/{cls}": count for (split, cls), count in sorted(split_class_counts.items())},
        "split_class_scale_counts": {f"{split}/{cls}/scale_{scale}": count for (split, cls, scale), count in sorted(split_class_scale_counts.items())},
    }
    (dataset_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_contact_sheet(dataset_root, classes, dataset_root / "contact_sheet.jpg")
    if failures:
        raise RuntimeError(f"{len(failures)} crop failures in {dataset_root}; see dataset_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Corrected audit ROI polygon manifest.csv")
    ap.add_argument("--images-dir", required=True, help="Directory containing full images used by the manifest")
    ap.add_argument("--output-root", required=True, help="Root directory that will contain the two Dataset5 datasets")
    ap.add_argument("--occupancy-scales", default="1.00,1.15", help="Moderate context scales for occupied vs vacant")
    ap.add_argument("--dustcap-scales", default="0.60,0.75,0.85", help="Tight port-face scales for dustcap/no-dustcap")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--val-fraction", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20260705)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    manifest = resolve_path(args.manifest)
    images_dir = resolve_path(args.images_dir)
    output_root = resolve_path(args.output_root)
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    if not images_dir.exists():
        raise FileNotFoundError(images_dir)
    if output_root.exists() and args.clean:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with manifest.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r.get("status") in VALID_STATUS]
    if not rows:
        raise RuntimeError("No valid status rows found")
    train_images, val_images = split_images_by_source(rows, args.val_fraction, args.seed)
    image_cache: dict[str, np.ndarray] = {}

    occupancy_dir = output_root / "dataset5_occupancy_cls"
    dustcap_dir = output_root / "dataset5_vacant_dustcap_cls"

    occupancy_summary = build_dataset(
        dataset_root=occupancy_dir,
        rows=rows,
        images_dir=images_dir,
        train_images=train_images,
        val_images=val_images,
        classes=["occupied", "vacant"],
        label_mapper=lambda s: "occupied" if s == "occupied" else "vacant",
        scale_factors=parse_scale_factors(args.occupancy_scales),
        image_size=args.image_size,
        source_manifest=manifest,
        image_cache=image_cache,
    )
    dustcap_summary = build_dataset(
        dataset_root=dustcap_dir,
        rows=rows,
        images_dir=images_dir,
        train_images=train_images,
        val_images=val_images,
        classes=["vacant_with_dustcap", "vacant_without_dustcap"],
        label_mapper=lambda s: s if s in {"vacant_with_dustcap", "vacant_without_dustcap"} else None,
        scale_factors=parse_scale_factors(args.dustcap_scales),
        image_size=args.image_size,
        source_manifest=manifest,
        image_cache=image_cache,
    )

    readme = f"""# Dataset5 Two-Stage Port-Status Classification Datasets

Purpose: test whether splitting the status problem improves generalization after Dataset4 widened multi-scale crops showed rising validation loss and vacant-class confusion.

## Stage 1: `dataset5_occupancy_cls`

- Classes: `occupied`, `vacant`
- Mapping: `vacant_with_dustcap` and `vacant_without_dustcap` are merged into `vacant`.
- Crop strategy: moderate context, scale factors `{occupancy_summary['scale_factors']}`.
- Intended use: first determine whether a drop cable is present.

## Stage 2: `dataset5_vacant_dustcap_cls`

- Classes: `vacant_with_dustcap`, `vacant_without_dustcap`
- Input rows: only ports originally labeled as vacant.
- Crop strategy: tight port-face crops, scale factors `{dustcap_summary['scale_factors']}`.
- Intended use: classify dustcap presence only after Stage 1 predicts `vacant`.

## Shared rules

- Source manifest: `{manifest}`
- Images directory: `{images_dir}`
- Split policy: split by full source image before cropping to prevent train/validation leakage.
- Image size: `{args.image_size}`
- Seed: `{args.seed}`

## Counts

See each dataset's `dataset_summary.json`, `manifest.csv`, and `contact_sheet.jpg`.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")

    combined = {"output_root": str(output_root), "occupancy": occupancy_summary, "dustcap": dustcap_summary}
    (output_root / "dataset5_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
