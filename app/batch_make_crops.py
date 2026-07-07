import os
import glob
import subprocess
from pathlib import Path
import sys
from datetime import datetime

# -------- CONFIG --------
PYTHON = sys.executable # Use the same Python interpreter running this script
NAP_SCRIPT = "app/nap_grid_axes.py"

IMAGES_DIR = "training/yolo_pose_dataset/images/train"   # change if different
CALIB_PATH = "calibration/S26ultra20260421_calibration.npz"

OUT_CROPS_DIR = "dataset/crops"
OUT_JSON_DIR  = "dataset/pose_json"
OUT_OVERLAY_DIR = "dataset/overlays"  # optional; can disable saving overlays
SAVE_OVERLAY = False                  # set True only if you want overlays
STATUS_LOG = "dataset/batch_status.txt"
RESET_LOGS = False
# Optional blur-quality gate produced by app/prepare_blur_filtered_dataset.py.
# When present, only images listed here are used for crop generation.
ACCEPTED_IMAGES_MANIFEST = "dataset/quality/accepted_images_train.txt"
# ------------------------

IMG_EXT = ("*.jpg", "*.jpeg", "*.png", "*.webp")

def main():
    Path(OUT_CROPS_DIR).mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON_DIR).mkdir(parents=True, exist_ok=True)
    Path(OUT_OVERLAY_DIR).mkdir(parents=True, exist_ok=True)
    Path(STATUS_LOG).parent.mkdir(parents=True, exist_ok=True)

    # Collect images. Prefer the blur-filtered accepted-image manifest when it exists.
    manifest = Path(ACCEPTED_IMAGES_MANIFEST)
    if manifest.exists():
        images = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        images = [p for p in images if Path(p).exists()]
        manifest_note = f"manifest={manifest}"
    else:
        images = []
        for ext in IMG_EXT:
            images.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
        manifest_note = "manifest=none"
    images = sorted(set(images))

    if not images:
        raise RuntimeError(f"No images found in {IMAGES_DIR} or {ACCEPTED_IMAGES_MANIFEST}")

    ok = 0
    fail = 0
    total = len(images)

    if RESET_LOGS:
        for p in (Path("dataset") / "batch_errors.txt", Path(STATUS_LOG)):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

    def log_status(message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with Path(STATUS_LOG).open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message}\n")

    log_status(f"START total={total} images_dir={IMAGES_DIR} {manifest_note} python={PYTHON}")

    for i, img_path in enumerate(images, start=1):
        stem = Path(img_path).stem
        json_out = str(Path(OUT_JSON_DIR) / f"{stem}.json")
        overlay_out = str(Path(OUT_OVERLAY_DIR) / f"{stem}_overlay.jpg")

        existing_crops = list(Path(OUT_CROPS_DIR).glob(f"{stem}__NP*_P*.jpg"))
        if len(existing_crops) >= 24 and Path(json_out).exists():
            ok += 1
            print(f"[{i}/{total}] SKIP {img_path} | existing crops={len(existing_crops)}", flush=True)
            log_status(f"SKIP {img_path} existing_crops={len(existing_crops)}")
            continue

        cmd = [
            PYTHON, NAP_SCRIPT,
            "--image", img_path,
            "--calib", CALIB_PATH,
            "--cols", "2",
            "--rows", "12",
            "--export_json", json_out,
            "--export_crops", OUT_CROPS_DIR,
            "--no_ui",
            "--no_depth",
        ]

        if SAVE_OVERLAY:
            cmd += ["--save", overlay_out]

        try:
            print(f"[{i}/{total}] RUN  {img_path}", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            ok += 1
            print(f"[{i}/{total}] OK   {img_path}", flush=True)
            log_status(f"OK   {img_path}")
        except subprocess.CalledProcessError as e:
            fail += 1
            err_first = (e.stderr or "").strip().splitlines()[:1]
            err_msg = err_first[0] if err_first else "Unknown error"
            print(f"[{i}/{total}] FAIL {img_path} | {err_msg}", flush=True)
            log_status(f"FAIL {img_path}")
            # Write one-line error log per image
            errlog = Path("dataset") / "batch_errors.txt"
            errlog.parent.mkdir(parents=True, exist_ok=True)
            with errlog.open("a", encoding="utf-8") as f:
                f.write(f"{img_path}\n{e.stderr}\n{'-'*60}\n")

    print(f"[DONE] OK: {ok} | Failed: {fail}")
    print(f"[CROPS] {OUT_CROPS_DIR}")
    print(f"[JSON ] {OUT_JSON_DIR}")
    if fail:
        print("[LOG ] dataset/batch_errors.txt")
    print(f"[STAT] {STATUS_LOG}")
    log_status(f"DONE ok={ok} fail={fail}")

if __name__ == "__main__":
    main()
