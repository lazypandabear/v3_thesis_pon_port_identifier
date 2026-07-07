#!/usr/bin/env python3
"""Create per-image, per-relative-port status labels for PON/NAP validation images.

For the requested validation set pattern:
- relative ports 1-12 are labeled as occupied;
- relative ports 13-24 are labeled as vacant_without_dustcap.

The script does not generate geometry boxes by itself. It creates an auditable
manifest that downstream geometry-aware ROI/crop scripts can join with inferred
port polygons using image filename + relative_port_number.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CLASS_ID = {
    "occupied": 0,
    "vacant_with_dustcap": 1,
    "vacant_without_dustcap": 2,
}


def status_for_relative_port(relative_port_number: int) -> str:
    if 1 <= relative_port_number <= 12:
        return "occupied"
    if 13 <= relative_port_number <= 24:
        return "vacant_without_dustcap"
    raise ValueError(f"relative_port_number must be 1..24, got {relative_port_number}")


def splitter_for_relative_port(relative_port_number: int) -> tuple[int, int, str]:
    """Return splitter_number, splitter_port, and port_id using NP1_P1 style IDs."""
    splitter_number = ((relative_port_number - 1) // 8) + 1
    splitter_port = ((relative_port_number - 1) % 8) + 1
    port_id = f"NP{splitter_number}_P{splitter_port}"
    return splitter_number, splitter_port, port_id


def iter_images(images_dir: Path) -> list[Path]:
    return sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create validation labels for relative ports 1-24.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Folder containing converted JPG validation images.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Folder where labels and summary will be written.")
    parser.add_argument("--split", default="val", choices=["train", "val", "validation", "test"], help="Dataset split label.")
    parser.add_argument("--expected-images", type=int, default=None, help="Fail if image count does not match this value.")
    parser.add_argument("--dataset-name", default="validation_set_part2", help="Dataset name written into manifests.")
    args = parser.parse_args()

    images_dir = args.images_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not images_dir.exists() or not images_dir.is_dir():
        print(f"ERROR: images folder does not exist or is not a directory: {images_dir}", file=sys.stderr)
        return 2

    images = iter_images(images_dir)
    if args.expected_images is not None and len(images) != args.expected_images:
        print(
            f"ERROR: expected {args.expected_images} images, found {len(images)} in {images_dir}",
            file=sys.stderr,
        )
        return 3

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    image_summary_rows: list[dict] = []
    status_counts: Counter[str] = Counter()

    for image_index, image_path in enumerate(images, start=1):
        width, height = image_size(image_path)
        per_image_counts: Counter[str] = Counter()
        for relative_port_number in range(1, 25):
            status = status_for_relative_port(relative_port_number)
            splitter_number, splitter_port, port_id = splitter_for_relative_port(relative_port_number)
            row = {
                "dataset_name": args.dataset_name,
                "split": args.split,
                "image_index": image_index,
                "image_file": image_path.name,
                "image_path": str(image_path),
                "image_width": width,
                "image_height": height,
                "relative_port_number": relative_port_number,
                "splitter_number": splitter_number,
                "splitter_port": splitter_port,
                "port_id": port_id,
                "status": status,
                "class_id": CLASS_ID[status],
                "label_rule": "relative_port_1_12_occupied__13_24_vacant_without_dustcap",
            }
            manifest_rows.append(row)
            status_counts[status] += 1
            per_image_counts[status] += 1

        image_summary_rows.append(
            {
                "dataset_name": args.dataset_name,
                "split": args.split,
                "image_index": image_index,
                "image_file": image_path.name,
                "image_path": str(image_path),
                "image_width": width,
                "image_height": height,
                "total_ports_labeled": 24,
                "occupied": per_image_counts["occupied"],
                "vacant_with_dustcap": per_image_counts["vacant_with_dustcap"],
                "vacant_without_dustcap": per_image_counts["vacant_without_dustcap"],
            }
        )

    manifest_path = output_dir / "port_status_validation_manifest.csv"
    summary_csv_path = output_dir / "image_level_status_summary.csv"
    summary_json_path = output_dir / "dataset_summary.json"

    manifest_fields = [
        "dataset_name",
        "split",
        "image_index",
        "image_file",
        "image_path",
        "image_width",
        "image_height",
        "relative_port_number",
        "splitter_number",
        "splitter_port",
        "port_id",
        "status",
        "class_id",
        "label_rule",
    ]
    summary_fields = [
        "dataset_name",
        "split",
        "image_index",
        "image_file",
        "image_path",
        "image_width",
        "image_height",
        "total_ports_labeled",
        "occupied",
        "vacant_with_dustcap",
        "vacant_without_dustcap",
    ]
    write_csv(manifest_path, manifest_rows, manifest_fields)
    write_csv(summary_csv_path, image_summary_rows, summary_fields)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": args.dataset_name,
        "split": args.split,
        "images_dir": str(images_dir),
        "output_dir": str(output_dir),
        "image_count": len(images),
        "total_port_labels": len(manifest_rows),
        "ports_per_image": 24,
        "label_rule": {
            "relative_ports_1_to_12": "occupied",
            "relative_ports_13_to_24": "vacant_without_dustcap",
        },
        "class_id_mapping": CLASS_ID,
        "status_counts": dict(status_counts),
        "manifest_csv": str(manifest_path),
        "image_summary_csv": str(summary_csv_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
