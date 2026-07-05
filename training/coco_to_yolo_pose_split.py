import os, json, shutil
from pathlib import Path
from PIL import Image

# ---- CONFIG ----
ROOT = Path("yolo_pose_dataset")
COCO_JSON = ROOT / "annotations" / "person_keypoints_Train.json"

IMG_TRAIN_DIR = ROOT / "images" / "train"
IMG_VAL_DIR   = ROOT / "images" / "val"

LBL_TRAIN_DIR = ROOT / "labels" / "train"
LBL_VAL_DIR   = ROOT / "labels" / "val"

NUM_KPTS = 4  # TR, BR, BL, TL
CLASS_ID = 0  # nap_side_face
# ---------------

def ensure_dims(img_path):
    im = Image.open(img_path)
    return im.size  # (w,h)

def write_yolo_pose_label(out_path, cls_id, bbox_xywh, kps_xyv, w, h):
    bx, by, bw, bh = bbox_xywh
    cx = (bx + bw/2) / w
    cy = (by + bh/2) / h
    bw_n = bw / w
    bh_n = bh / h

    yolo_kps = []
    if len(kps_xyv) != NUM_KPTS * 3:
        raise ValueError(f"Expected {NUM_KPTS*3} keypoint values, got {len(kps_xyv)}")

    for i in range(NUM_KPTS):
        kx = kps_xyv[i*3 + 0] / w
        ky = kps_xyv[i*3 + 1] / h
        v  = int(kps_xyv[i*3 + 2])  # 0/1/2 COCO visibility
        yolo_kps.extend([kx, ky, v])

    parts = [str(cls_id), f"{cx:.6f}", f"{cy:.6f}", f"{bw_n:.6f}", f"{bh_n:.6f}"]
    for j in range(NUM_KPTS):
        parts.append(f"{yolo_kps[j*3+0]:.6f}")
        parts.append(f"{yolo_kps[j*3+1]:.6f}")
        parts.append(str(yolo_kps[j*3+2]))

    out_path.write_text(" ".join(parts) + "\n", encoding="utf-8")

def main():
    for d in [LBL_TRAIN_DIR, LBL_VAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    coco = json.loads(COCO_JSON.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in coco["images"]}

    # Map filename -> split based on actual files in images/train and images/val
    train_files = {p.name for p in IMG_TRAIN_DIR.glob("*") if p.suffix.lower() in [".jpg",".jpeg",".png",".webp"]}
    val_files   = {p.name for p in IMG_VAL_DIR.glob("*")   if p.suffix.lower() in [".jpg",".jpeg",".png",".webp"]}

    # Group annotations per image_id
    ann_by_img = {}
    for ann in coco["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    kept = 0
    skipped = 0

    for image_id, imginfo in images.items():
        fname = Path(imginfo["file_name"]).name

        if fname in train_files:
            split = "train"
            img_path = IMG_TRAIN_DIR / fname
            lbl_dir = LBL_TRAIN_DIR
        elif fname in val_files:
            split = "val"
            img_path = IMG_VAL_DIR / fname
            lbl_dir = LBL_VAL_DIR
        else:
            # file not in either split folder
            continue

        anns = ann_by_img.get(image_id, [])
        if not anns:
            skipped += 1
            continue

        # Expect exactly one skeleton per image: take the first
        ann = anns[0]
        bbox = ann.get("bbox", None)
        kps  = ann.get("keypoints", None)

        if bbox is None or kps is None:
            skipped += 1
            continue

        # dims
        w = int(imginfo.get("width") or 0)
        h = int(imginfo.get("height") or 0)
        if w == 0 or h == 0:
            w, h = ensure_dims(img_path)

        out_lbl = lbl_dir / (Path(fname).stem + ".txt")
        try:
            write_yolo_pose_label(out_lbl, CLASS_ID, bbox, kps, w, h)
            kept += 1
        except Exception:
            skipped += 1

    print(f"[OK] Wrote labels for {kept} images. Skipped {skipped}.")

if __name__ == "__main__":
    main()
