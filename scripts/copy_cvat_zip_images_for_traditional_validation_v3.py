#!/usr/bin/env python3
"""Copy images out of a CVAT four-point annotation ZIP for traditional validation v3.

This script performs only the image-copy/extraction step. It does not create port
labels. Use create_traditional_validation_dataset_v3.py after this when you want
CVAT annotations generated from the side-face geometry.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract/copy CVAT ZIP images for traditional_validation_dataset_v3."
    )
    parser.add_argument(
        "--fourpoint-zip",
        default="dataset/validation/four_point_annotation_validation_dataset_v2.zip",
        help="CVAT ZIP containing images/ and side-face nap_face annotations.xml.",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset/validation/traditional_validation_dataset_v3/source_images",
        help="Destination folder for copied source images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory before copying.",
    )
    args = parser.parse_args()

    zip_path = resolve_path(args.fourpoint_zip)
    output_dir = resolve_path(args.output_dir)

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        image_members = [
            name for name in zf.namelist()
            if not name.endswith("/") and Path(name).suffix.lower() in IMAGE_EXTS
        ]
        for member in sorted(image_members, key=lambda n: Path(n).name.lower()):
            target = output_dir / Path(member).name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            rows.append({"source_zip_member": member, "copied_image": str(target)})

    manifest_path = output_dir / "image_copy_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_zip_member", "copied_image"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source_zip": str(zip_path),
        "output_dir": str(output_dir),
        "copied_images": len(rows),
        "manifest": str(manifest_path),
    }
    (output_dir / "image_copy_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
