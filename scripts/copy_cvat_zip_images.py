#!/usr/bin/env python3
"""Copy image files from a CVAT image/annotation ZIP into a dataset image folder.

This is intended for Sir Master Chief's PON/NAP validation workflow where a
four-point CVAT export ZIP contains images/ plus annotations.xml. The script
extracts/copies only image files, keeps the source ZIP unchanged, and writes a
manifest for auditability.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_member(name: str) -> bool:
    path = Path(name)
    return not name.endswith("/") and path.suffix.lower() in IMAGE_EXTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy images from a CVAT ZIP into a dataset images directory."
    )
    parser.add_argument("--zip", required=True, type=Path, help="Path to CVAT ZIP")
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Output image directory, e.g. dataset/validation/traditional_validation_dataset_v2/images",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Fail if the ZIP does not contain this number of image files.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing image files from output-dir before copying.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    zip_path = args.zip.resolve()
    output_dir = args.output_dir.resolve()

    if not zip_path.exists():
        print(f"ERROR: ZIP not found: {zip_path}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for existing in output_dir.iterdir():
            if existing.is_file() and existing.suffix.lower() in IMAGE_EXTS:
                existing.unlink()

    with zipfile.ZipFile(zip_path) as zf:
        members = [name for name in zf.namelist() if is_image_member(name)]
        members = sorted(members, key=lambda n: Path(n).name.lower())
        if args.expected_count is not None and len(members) != args.expected_count:
            print(
                f"ERROR: expected {args.expected_count} images in ZIP, found {len(members)}",
                file=sys.stderr,
            )
            return 1

        copied_rows: list[dict[str, str | int]] = []
        seen_basenames: set[str] = set()
        for member in members:
            basename = Path(member).name
            if basename in seen_basenames:
                print(f"ERROR: duplicate image basename in ZIP: {basename}", file=sys.stderr)
                return 1
            seen_basenames.add(basename)

            target = output_dir / basename
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            copied_rows.append(
                {
                    "source_zip": str(zip_path),
                    "zip_member": member,
                    "output_file": str(target),
                    "image_file": basename,
                    "bytes": target.stat().st_size,
                }
            )

    manifest = output_dir.parent / "image_copy_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source_zip", "zip_member", "output_file", "image_file", "bytes"],
        )
        writer.writeheader()
        writer.writerows(copied_rows)

    summary = output_dir.parent / "image_copy_summary.txt"
    summary.write_text(
        "\n".join(
            [
                "CVAT ZIP image copy summary",
                f"created_at={datetime.now().isoformat(timespec='seconds')}",
                f"source_zip={zip_path}",
                f"output_dir={output_dir}",
                f"copied_images={len(copied_rows)}",
                f"manifest={manifest}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Copied images: {len(copied_rows)}")
    print(f"Output dir: {output_dir}")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
