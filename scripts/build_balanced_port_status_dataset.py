#!/usr/bin/env python3
"""Build a balanced NAP port-status classification dataset.

Creates 3,000 training images per class from the existing individually labeled
port crop datasets. Original images are copied when available; missing samples
are generated with deterministic augmentation:
- geometric transforms: rotation, translation, scale, shear, perspective, flips
- photometric transforms: brightness/contrast/gamma, blur/noise, JPEG artifacts
- RandAugment-style random operation stack
- MixUp / CutMix within the same class to keep labels valid

Validation images are kept from original source images only to avoid inflated
metrics from synthetic/augmented validation samples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CLASSES = ['occupied', 'vacant_with_dustcap', 'vacant_without_dustcap']
DEFAULT_SOURCE_ROOTS = [
    '/home/lazypandabear/vscode/thesis_pon_port_identifier/status_dataset',
    '/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/status_dataset',
    '/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/status_dataset_regenerated_20260616_061447',
]

@dataclass(frozen=True)
class SourceImage:
    path: Path
    cls: str
    sha256: str
    width: int
    height: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def imread_rgb(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Could not read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, img: np.ndarray, quality: int = 94) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f'Could not encode {path}')
    enc.tofile(str(path))


def resize_letterbox(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas


def collect_sources(roots: Iterable[Path]) -> dict[str, list[SourceImage]]:
    by_class: dict[str, list[SourceImage]] = {c: [] for c in CLASSES}
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for cls in CLASSES:
            for split in ('train', 'val', 'valid', 'test'):
                d = root / split / cls
                if not d.exists():
                    continue
                for p in sorted(d.rglob('*')):
                    if p.suffix.lower() not in IMG_EXT or not p.is_file():
                        continue
                    try:
                        digest = sha256_file(p)
                        key = f'{cls}:{digest}'
                        if key in seen:
                            continue
                        img = imread_rgb(p)
                        h, w = img.shape[:2]
                    except Exception as exc:
                        print(f'[WARN] skipping {p}: {exc}')
                        continue
                    seen.add(key)
                    by_class[cls].append(SourceImage(p, cls, digest, w, h))
    return by_class


def geometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    angle = rng.uniform(-14, 14)
    scale = rng.uniform(0.84, 1.18)
    tx = rng.uniform(-0.10, 0.10) * w
    ty = rng.uniform(-0.10, 0.10) * h
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # mild perspective/keystone, useful for angled NAP side-face crops
    mag = rng.uniform(0.00, 0.055)
    src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    dst = src + np.float32([[rng.uniform(-mag, mag)*w, rng.uniform(-mag, mag)*h] for _ in range(4)])
    pmat = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(out, pmat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.25:
        out = cv2.flip(out, 1)
    return out


def color_noise(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.astype(np.float32)
    # brightness/contrast
    alpha = rng.uniform(0.75, 1.30)
    beta = rng.uniform(-28, 28)
    out = out * alpha + beta
    # gamma
    gamma = rng.uniform(0.78, 1.32)
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, gamma)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.2, 1.2))
    if rng.random() < 0.45:
        noise = rng.uniform(2, 12) * np.random.default_rng(rng.randrange(2**32)).normal(size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        # simulate compression artifacts
        quality = int(rng.uniform(45, 82))
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def randaugment(img: np.ndarray, rng: random.Random, n_ops: int = 2) -> np.ndarray:
    out = img.copy()
    ops = ['sharpness', 'solarize', 'posterize', 'equalize', 'graymix', 'cutout']
    for _ in range(n_ops):
        op = rng.choice(ops)
        if op == 'sharpness':
            blur = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.4))
            out = cv2.addWeighted(out, rng.uniform(1.2, 1.9), blur, -(rng.uniform(0.2, 0.9)), 0)
        elif op == 'solarize':
            thr = rng.randint(160, 230)
            out = np.where(out > thr, 255 - out, out).astype(np.uint8)
        elif op == 'posterize':
            bits = rng.choice([5, 6, 7])
            out = ((out >> (8 - bits)) << (8 - bits)).astype(np.uint8)
        elif op == 'equalize':
            ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        elif op == 'graymix':
            gray = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            a = rng.uniform(0.05, 0.25)
            out = cv2.addWeighted(out, 1 - a, gray, a, 0)
        elif op == 'cutout':
            h, w = out.shape[:2]
            ch, cw = int(h * rng.uniform(0.06, 0.16)), int(w * rng.uniform(0.06, 0.16))
            y = rng.randint(0, max(0, h - ch)); x = rng.randint(0, max(0, w - cw))
            color = [rng.randint(90, 160)] * 3
            out[y:y+ch, x:x+cw] = color
    return np.clip(out, 0, 255).astype(np.uint8)


def mixup_or_cutmix(img1: np.ndarray, img2: np.ndarray, rng: random.Random) -> np.ndarray:
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        lam = rng.uniform(0.35, 0.65)
        return np.clip(img1.astype(np.float32) * lam + img2.astype(np.float32) * (1 - lam), 0, 255).astype(np.uint8)
    out = img1.copy()
    h, w = out.shape[:2]
    cut_w = int(w * rng.uniform(0.25, 0.55)); cut_h = int(h * rng.uniform(0.25, 0.55))
    x = rng.randint(0, max(0, w - cut_w)); y = rng.randint(0, max(0, h - cut_h))
    out[y:y+cut_h, x:x+cut_w] = img2[y:y+cut_h, x:x+cut_w]
    return out


def make_augmented(srcs: list[SourceImage], rng: random.Random, size: int) -> tuple[np.ndarray, str]:
    a = rng.choice(srcs)
    img = resize_letterbox(imread_rgb(a.path), size)
    technique = []
    img = geometric(img, rng); technique.append('geometric')
    if rng.random() < 0.75:
        img = color_noise(img, rng); technique.append('photometric_noise')
    if rng.random() < 0.70:
        img = randaugment(img, rng, n_ops=rng.choice([1, 2, 3])); technique.append('randaugment')
    if len(srcs) > 1 and rng.random() < 0.35:
        b = rng.choice(srcs)
        img2 = resize_letterbox(imread_rgb(b.path), size)
        img = mixup_or_cutmix(img, img2, rng); technique.append('mixup_or_cutmix_same_class')
    return img, '+'.join(technique)


def build_dataset(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    out = Path(args.output)
    if out.exists() and args.clean:
        shutil.rmtree(out)
    for split in ('train', 'val'):
        for cls in CLASSES:
            (out / split / cls).mkdir(parents=True, exist_ok=True)
    by_class = collect_sources([Path(x) for x in args.sources])
    manifest_rows = []
    summary = {'classes': {}, 'target_train_per_class': args.target_per_class, 'image_size': args.image_size, 'seed': args.seed, 'sources': args.sources}
    for cls in CLASSES:
        srcs = by_class[cls]
        if not srcs:
            raise RuntimeError(f'No source images found for class {cls}')
        rng.shuffle(srcs)
        val_count = max(1, int(round(len(srcs) * args.val_fraction)))
        val_srcs = srcs[:val_count]
        train_srcs = srcs[val_count:] or srcs
        # original validation only
        for i, s in enumerate(val_srcs):
            img = resize_letterbox(imread_rgb(s.path), args.image_size)
            dst = out / 'val' / cls / f'val_original_{i:05d}_{s.sha256[:10]}.jpg'
            save_rgb(dst, img, quality=96)
            manifest_rows.append([str(dst), 'val', cls, 'original_holdout', str(s.path), s.sha256])
        # train originals first, then augmented until target
        n = 0
        for s in train_srcs[:args.target_per_class]:
            img = resize_letterbox(imread_rgb(s.path), args.image_size)
            dst = out / 'train' / cls / f'train_original_{n:05d}_{s.sha256[:10]}.jpg'
            save_rgb(dst, img, quality=96)
            manifest_rows.append([str(dst), 'train', cls, 'original', str(s.path), s.sha256])
            n += 1
        aug_n = 0
        while n < args.target_per_class:
            img, technique = make_augmented(train_srcs, rng, args.image_size)
            dst = out / 'train' / cls / f'train_aug_{aug_n:05d}.jpg'
            save_rgb(dst, img, quality=rng.randint(88, 96))
            manifest_rows.append([str(dst), 'train', cls, technique, '', ''])
            n += 1; aug_n += 1
        summary['classes'][cls] = {
            'unique_source_images': len(srcs),
            'train_originals_used': min(len(train_srcs), args.target_per_class),
            'train_augmented_created': aug_n,
            'train_total': args.target_per_class,
            'val_original_holdout': len(val_srcs),
        }
    (out / 'manifest.csv').parent.mkdir(parents=True, exist_ok=True)
    with (out / 'manifest.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'split', 'class', 'source_type_or_augmentation', 'source_path', 'source_sha256'])
        writer.writerows(manifest_rows)
    with (out / 'dataset_summary.json').open('w') as f:
        json.dump(summary, f, indent=2)
    with (out / 'README.md').open('w') as f:
        f.write('# Balanced NAP Port Status Dataset\n\n')
        f.write(f'- Target training images per class: {args.target_per_class}\n')
        f.write(f'- Image size: {args.image_size}x{args.image_size}\n')
        f.write('- Classes: occupied, vacant_with_dustcap, vacant_without_dustcap\n')
        f.write('- Validation split uses original holdout images only.\n')
        f.write('- Augmentation: geometric transforms, photometric/noise, RandAugment-style ops, same-class MixUp/CutMix.\n')
        f.write('\nSee `dataset_summary.json` and `manifest.csv`.\n')
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default='/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/datasets/port_status_balanced_3000')
    ap.add_argument('--sources', nargs='+', default=DEFAULT_SOURCE_ROOTS)
    ap.add_argument('--target-per-class', type=int, default=3000)
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--val-fraction', type=float, default=0.20)
    ap.add_argument('--seed', type=int, default=20260619)
    ap.add_argument('--clean', action='store_true')
    build_dataset(ap.parse_args())

if __name__ == '__main__':
    main()
