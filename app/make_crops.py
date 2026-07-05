import os
import json
import cv2

IMAGE_PATH = "IMG001.jpg"          # original image
JSON_PATH  = "IMG001.json"         # output of nap_grid_axes.py
OUT_DIR    = "dataset/crops"

os.makedirs(OUT_DIR, exist_ok=True)

img = cv2.imread(IMAGE_PATH)
h, w = img.shape[:2]

with open(JSON_PATH, "r") as f:
    data = json.load(f)

for p in data["ports"]:
    x, y, bw, bh = p["bbox_2d"]

    # clip to image bounds
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + bw)
    y1 = min(h, y + bh)

    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        continue

    out_name = f"{os.path.splitext(os.path.basename(IMAGE_PATH))[0]}__{p['label']}.jpg"
    cv2.imwrite(os.path.join(OUT_DIR, out_name), crop)

print("Crops generated.")
