#!/usr/bin/env python3
"""Train and validate NAP port-status classifier on balanced dataset."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


def count_images(dataset: Path) -> dict:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    out = {}
    for split in ['train', 'val']:
        out[split] = {}
        split_dir = dataset / split
        for cls_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            out[split][cls_dir.name] = sum(1 for p in cls_dir.rglob('*') if p.suffix.lower() in exts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/datasets/port_status_balanced_3000')
    ap.add_argument('--model', default='/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/yolov8n-cls.pt')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--imgsz', type=int, default=224)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--project', default='/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/runs/classify')
    ap.add_argument('--name', default='nap_port_status_cls_balanced_3000')
    args = ap.parse_args()

    dataset = Path(args.dataset)
    run_name = f'{args.name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('[WARN] CUDA is not available; training will use CPU')
    else:
        print(f'[INFO] Using GPU: {torch.cuda.get_device_name(0)}')

    model = YOLO(args.model)
    results = model.train(
        data=str(dataset),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=device,
        project=args.project,
        name=run_name,
        pretrained=True,
        optimizer='auto',
        seed=20260619,
        deterministic=True,
        amp=True,
        cache=False,
        # Built-in online augmentation during training, in addition to offline generated balance set.
        degrees=8.0,
        translate=0.08,
        scale=0.15,
        shear=3.0,
        perspective=0.0008,
        fliplr=0.25,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.25,
        erasing=0.20,
        mixup=0.08,
        cutmix=0.08,
        verbose=True,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / 'weights' / 'best.pt'
    last = save_dir / 'weights' / 'last.pt'
    print(f'[INFO] Training run: {save_dir}')
    print(f'[INFO] Best weights: {best}')

    best_model = YOLO(str(best if best.exists() else last))
    metrics = best_model.val(data=str(dataset), imgsz=args.imgsz, batch=args.batch, device=device, project=args.project, name=f'{run_name}_val')

    # Export ONNX for deployment/interop, if possible.
    export_path = None
    try:
        export_path = best_model.export(format='onnx', imgsz=args.imgsz, device=device, simplify=True)
    except Exception as exc:
        print(f'[WARN] ONNX export failed: {exc}')

    summary = {
        'dataset': str(dataset),
        'class_counts': count_images(dataset),
        'run_dir': str(save_dir),
        'best_weights': str(best),
        'last_weights': str(last),
        'export_onnx': str(export_path) if export_path else None,
        'device': str(device),
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'epochs_requested': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'validation_top1': float(getattr(metrics, 'top1', 0.0)),
        'validation_top5': float(getattr(metrics, 'top5', 0.0)),
    }
    with (save_dir / 'TRAINING_SUMMARY.json').open('w') as f:
        json.dump(summary, f, indent=2)
    with (save_dir / 'README_MODEL_RUN.md').open('w') as f:
        f.write('# NAP Port Status Classifier - Balanced 3000/class\n\n')
        f.write(f'- Dataset: `{dataset}`\n')
        f.write(f'- Classes: occupied, vacant_with_dustcap, vacant_without_dustcap\n')
        f.write(f'- Training target: 3,000 train images per class\n')
        f.write(f'- Device: {summary["gpu_name"] or "CPU"}\n')
        f.write(f'- Best weights: `{best}`\n')
        f.write(f'- ONNX export: `{summary["export_onnx"]}`\n')
        f.write(f'- Validation top-1: {summary["validation_top1"]:.4f}\n')
        f.write(f'- Validation top-5: {summary["validation_top5"]:.4f}\n\n')
        f.write('## Dataset counts\n\n```json\n')
        f.write(json.dumps(summary['class_counts'], indent=2))
        f.write('\n```\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
