#!/usr/bin/env python3
"""Build a train/val port-status classification crop dataset from two separate
audit-ROI-polygon packages (each a manifest.csv + images_cvat/ directory, as
produced by scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py):
one for the train split, one for the val split.

Unlike scripts/create_port_status_crops_from_audit_roi_polygons.py (which
carves an internal train/val split out of a single 180-image pool by
--val-fraction), this keeps the project's actual designated train/validation
sets separate: the held-out 40-image validation set never leaks into train.

Output layout (Ultralytics classification-compatible):
    datasets/<name>/
      train/<class>/*.jpg
      val/<class>/*.jpg
      manifest.csv
      dataset_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]
VALID_CLASS_SET = set(VALID_CLASSES)


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_roi_poly(value: str) -> np.ndarray:
    pts = json.loads(value)
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    return arr


def rotated_roi_crop(img_bgr: np.ndarray, poly: np.ndarray, border_value=(0, 0, 0)) -> np.ndarray:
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


def safe_name(*parts: str) -> str:
    raw = "__".join(parts)
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in raw)


def process_split(manifest_path: Path, images_dir: Path, split: str, out_dir: Path, image_size: int) -> tuple[list[dict], list[dict]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    valid_rows = [r for r in rows if r.get("status") in VALID_CLASS_SET]

    out_rows: list[dict] = []
    failures: list[dict] = []
    image_cache: dict[str, np.ndarray] = {}

    for i, row in enumerate(valid_rows, start=1):
        image_name = row["image"]
        status = row["status"]
        image_path = images_dir / image_name
        try:
            if image_name not in image_cache:
                img = cv.imread(str(image_path), cv.IMREAD_COLOR)
                if img is None:
                    raise IOError(f"Could not read image {image_path}")
                image_cache[image_name] = img
            img = image_cache[image_name]
            crop = rotated_roi_crop(img, parse_roi_poly(row["roi_poly_2d"]))
            if crop.size == 0:
                raise ValueError("empty crop")
            if image_size and image_size > 0:
                crop = cv.resize(crop, (image_size, image_size), interpolation=cv.INTER_AREA)
            filename = safe_name(Path(image_name).stem, row["port_id"], status) + ".jpg"
            dst = out_dir / split / status / filename
            ok = cv.imwrite(str(dst), crop)
            if not ok:
                raise IOError(f"cv.imwrite failed: {dst}")
            out_rows.append({
                "crop_path": dst.relative_to(PROJECT_ROOT).as_posix() if dst.is_relative_to(PROJECT_ROOT) else str(dst),
                "split": split,
                "class": status,
                "source_image": image_name,
                "port_id": row.get("port_id", ""),
                "splitter": row.get("splitter", ""),
                "port_number": row.get("port_number", ""),
                "relative_port_number": row.get("relative_port_number", ""),
                "source_manifest": str(manifest_path),
            })
        except Exception as exc:  # noqa: BLE001 - collect every failure, keep going
            failures.append({"row": str(i), "image": image_name, "port_id": row.get("port_id", ""), "error": str(exc)})
    return out_rows, failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--train-images-dir", required=True)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--val-images-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    args = ap.parse_args()

    out_dir = resolve_path(args.output_dir)
    for split in ("train", "val"):
        for cls in VALID_CLASSES:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)

    train_rows, train_failures = process_split(
        resolve_path(args.train_manifest), resolve_path(args.train_images_dir), "train", out_dir, args.image_size
    )
    val_rows, val_failures = process_split(
        resolve_path(args.val_manifest), resolve_path(args.val_images_dir), "val", out_dir, args.image_size
    )

    all_rows = train_rows + val_rows
    out_manifest = out_dir / "manifest.csv"
    fieldnames = ["crop_path", "split", "class", "source_image", "port_id", "splitter", "port_number", "relative_port_number", "source_manifest"]
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    summary = {
        "output_dir": str(out_dir),
        "train_manifest": str(args.train_manifest),
        "train_images_dir": str(args.train_images_dir),
        "val_manifest": str(args.val_manifest),
        "val_images_dir": str(args.val_images_dir),
        "image_size": args.image_size,
        "train_crops": len(train_rows),
        "val_crops": len(val_rows),
        "train_source_images": len(set(r["source_image"] for r in train_rows)),
        "val_source_images": len(set(r["source_image"] for r in val_rows)),
        "train_class_counts": dict(Counter(r["class"] for r in train_rows)),
        "val_class_counts": dict(Counter(r["class"] for r in val_rows)),
        "train_failures": train_failures[:50],
        "val_failures": val_failures[:50],
        "train_failure_count": len(train_failures),
        "val_failure_count": len(val_failures),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if train_failures or val_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
