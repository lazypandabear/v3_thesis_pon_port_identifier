#!/usr/bin/env python3
"""Convert HEIC/HEIF/JPEG/PNG image folders to normalized JPG files.

This utility was created for the PON/NAP thesis validation image workflow.
It preserves source images and writes converted JPG copies plus a conversion
manifest for auditability.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_ENABLED = True
except Exception:  # pragma: no cover - depends on host package availability
    HEIF_ENABLED = False

SUPPORTED_EXTENSIONS = {
    ".heic",
    ".heif",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
}


def iter_images(source_dir: Path, recursive: bool = False) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(source_dir.glob(pattern)):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def unique_output_path(output_dir: Path, source_path: Path) -> Path:
    candidate = output_dir / f"{source_path.stem}.jpg"
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = output_dir / f"{source_path.stem}_{index}.jpg"
        if not candidate.exists():
            return candidate
        index += 1


def convert_one(source_path: Path, output_dir: Path, quality: int) -> dict:
    output_path = unique_output_path(output_dir, source_path)
    with Image.open(source_path) as img:
        img = ImageOps.exif_transpose(img)
        original_size = img.size
        rgb = img.convert("RGB")
        rgb.save(output_path, "JPEG", quality=quality, optimize=True)

    with Image.open(output_path) as check:
        converted_size = check.size
        converted_mode = check.mode
        converted_format = check.format

    return {
        "source_path": str(source_path),
        "source_file": source_path.name,
        "output_path": str(output_path),
        "output_file": output_path.name,
        "source_extension": source_path.suffix.lower(),
        "original_width": original_size[0],
        "original_height": original_size[1],
        "converted_width": converted_size[0],
        "converted_height": converted_size[1],
        "converted_mode": converted_mode,
        "converted_format": converted_format,
        "status": "converted",
    }


def write_csv(rows: list[dict], csv_path: Path) -> None:
    fieldnames = [
        "source_file",
        "source_extension",
        "output_file",
        "source_path",
        "output_path",
        "original_width",
        "original_height",
        "converted_width",
        "converted_height",
        "converted_mode",
        "converted_format",
        "status",
        "error",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert a folder of images to JPG.")
    parser.add_argument("--source-dir", required=True, type=Path, help="Folder containing source images.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Folder where JPG files will be written.")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality, default: 95.")
    parser.add_argument("--recursive", action="store_true", help="Search source folder recursively.")
    parser.add_argument("--expected-count", type=int, default=None, help="Fail if converted count does not match this value.")
    parser.add_argument("--clean", action="store_true", help="Remove existing JPG files and manifests in output folder first.")
    args = parser.parse_args()

    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not source_dir.exists() or not source_dir.is_dir():
        print(f"ERROR: source folder does not exist or is not a directory: {source_dir}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for path in output_dir.glob("*.jpg"):
            path.unlink()
        for path in [output_dir / "conversion_manifest.csv", output_dir / "conversion_summary.json"]:
            if path.exists():
                path.unlink()

    rows: list[dict] = []
    failures: list[dict] = []
    source_images = list(iter_images(source_dir, recursive=args.recursive))

    for source_path in source_images:
        try:
            rows.append(convert_one(source_path, output_dir, args.quality))
        except Exception as exc:  # keep processing remaining images
            failure = {
                "source_path": str(source_path),
                "source_file": source_path.name,
                "source_extension": source_path.suffix.lower(),
                "status": "failed",
                "error": repr(exc),
            }
            rows.append(failure)
            failures.append(failure)

    converted = [row for row in rows if row.get("status") == "converted"]
    manifest_path = output_dir / "conversion_manifest.csv"
    summary_path = output_dir / "conversion_summary.json"
    write_csv(rows, manifest_path)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "heif_support_loaded": HEIF_ENABLED,
        "source_image_count": len(source_images),
        "converted_count": len(converted),
        "failed_count": len(failures),
        "expected_count": args.expected_count,
        "quality": args.quality,
        "manifest": str(manifest_path),
        "failures": failures,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if failures:
        print(json.dumps(summary, indent=2))
        return 1

    if args.expected_count is not None and len(converted) != args.expected_count:
        print(json.dumps(summary, indent=2))
        print(
            f"ERROR: expected {args.expected_count} converted images, got {len(converted)}",
            file=sys.stderr,
        )
        return 3

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
