import os
import random
import shutil
from pathlib import Path

# -------- CONFIG --------
SCRIPT_DIR = Path(__file__).resolve().parent
# Check if dataset is in current dir or inside training/
if (SCRIPT_DIR / "yolo_pose_dataset").exists():
    DATASET_ROOT = SCRIPT_DIR / "yolo_pose_dataset"
else:
    DATASET_ROOT = Path("yolo_pose_dataset")

TRAIN_DIR = DATASET_ROOT / "images" / "train"
VAL_DIR   = DATASET_ROOT / "images" / "val"
VAL_RATIO = 0.20        # 20%
SEED = 42               # fixed seed for reproducibility
# ------------------------

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    # If train dir doesn't exist, check if images are in the parent 'images' folder
    if not TRAIN_DIR.exists():
        images_root = TRAIN_DIR.parent
        if images_root.exists():
            # Check for images in images_root
            raw_imgs = [p for p in images_root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
            if raw_imgs:
                print(f"[INFO] Found {len(raw_imgs)} images in {images_root}. Creating train/val structure...")
                TRAIN_DIR.mkdir(parents=True, exist_ok=True)
                for img in raw_imgs:
                    shutil.move(str(img), str(TRAIN_DIR / img.name))

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Train dir not found: {TRAIN_DIR.resolve()}")

    VAL_DIR.mkdir(parents=True, exist_ok=True)

    images = [p for p in TRAIN_DIR.iterdir() if p.suffix.lower() in IMG_EXT]
    if not images:
        raise RuntimeError("No images found in train directory.")

    random.seed(SEED)
    random.shuffle(images)

    n_val = int(len(images) * VAL_RATIO)
    val_images = images[:n_val]

    for img in val_images:
        dst = VAL_DIR / img.name
        shutil.move(str(img), str(dst))

    print(f"[OK] Moved {len(val_images)} images to val/")
    print(f"[INFO] Train: {len(images) - len(val_images)} | Val: {len(val_images)}")

if __name__ == "__main__":
    main()
