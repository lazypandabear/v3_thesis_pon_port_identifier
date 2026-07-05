import os
import csv
import glob
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image

# -----------------------------
# Config
# -----------------------------
DEFAULT_LABELS = [
    "occupied",
    "vacant_with_dustcap",
    "vacant_without_dustcap",
    "unknown",
]

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".webp")


@dataclass
class Record:
    crop_path: str
    image_id: str
    port_id: str
    label: str


def parse_ids_from_filename(path: str) -> Tuple[str, str]:
    """
    Expected filename format:
      IMG001__NP2_P5.jpg
    Returns: (image_id, port_id)
    If it can't parse, it falls back to (basename, "unknown_port")
    """
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    if "__" in name:
        image_id, port_id = name.split("__", 1)
        return image_id, port_id
    return name, "unknown_port"


def scan_images(root: str) -> List[str]:
    # recursive scan
    paths = []
    for ext in SUPPORTED_EXT:
        paths.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    # stable ordering
    paths = sorted(set(paths))
    return paths


def load_existing_labels(csv_path: str) -> Dict[str, Record]:
    records: Dict[str, Record] = {}
    if not os.path.isfile(csv_path):
        return records

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            crop_path = row.get("crop_path", "").strip()
            if not crop_path:
                continue
            image_id = row.get("image_id", "").strip()
            port_id = row.get("port_id", "").strip()
            label = row.get("label", "").strip()
            records[crop_path] = Record(crop_path=crop_path, image_id=image_id, port_id=port_id, label=label)
    return records


def write_all_labels(csv_path: str, records: Dict[str, Record]) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_path", "image_id", "port_id", "label"])
        writer.writeheader()
        for k in sorted(records.keys()):
            r = records[k]
            writer.writerow({
                "crop_path": r.crop_path,
                "image_id": r.image_id,
                "port_id": r.port_id,
                "label": r.label,
            })


def safe_open_image(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def next_unlabeled_index(paths: List[str], records: Dict[str, Record], start: int) -> int:
    n = len(paths)
    for i in range(start, n):
        if paths[i] not in records:
            return i
    return min(start, n - 1) if n else 0


def prev_unlabeled_index(paths: List[str], records: Dict[str, Record], start: int) -> int:
    for i in range(start, -1, -1):
        if paths[i] not in records:
            return i
    return max(start, 0)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="NAP Port ROI Labeler", layout="wide")

st.title("NAP Port ROI Labeler (Option A: Label Cropped Patches)")

with st.sidebar:
    st.subheader("Dataset")
    root_dir = st.text_input("Crops folder", value="dataset/crops")
    labels_csv = st.text_input("Labels CSV output", value="dataset/labels.csv")
    labels = st.text_area("Label set (one per line)", value="\n".join(DEFAULT_LABELS)).strip().splitlines()
    labels = [x.strip() for x in labels if x.strip()]

    st.divider()
    st.subheader("Behavior")
    autosave = st.checkbox("Autosave after each label", value=True)
    skip_labeled = st.checkbox("Jump to next unlabeled", value=True)
    sort_to_folders = st.checkbox("Copy labeled images into class folders", value=False)
    class_out_dir = st.text_input("Class folders output (optional)", value="dataset/class_sorted")

    st.divider()
    st.subheader("Shortcuts")
    st.write("Use the buttons below. Keyboard shortcuts depend on browser; keep it button-driven for reliability.")

if not os.path.isdir(root_dir):
    st.error(f"Folder not found: {root_dir}")
    st.stop()

paths = scan_images(root_dir)
if not paths:
    st.warning("No images found. Check your crops folder.")
    st.stop()

existing = load_existing_labels(labels_csv)

# session state index
if "idx" not in st.session_state:
    st.session_state.idx = 0

# start from first unlabeled if requested
if st.session_state.idx == 0 and skip_labeled:
    st.session_state.idx = next_unlabeled_index(paths, existing, 0)

idx = st.session_state.idx
idx = max(0, min(idx, len(paths) - 1))
current_path = paths[idx]
image_id, port_id = parse_ids_from_filename(current_path)
current_label = existing.get(current_path).label if current_path in existing else None

# Top status bar
c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
with c1:
    st.metric("Total crops", len(paths))
with c2:
    st.metric("Labeled", len(existing))
with c3:
    st.metric("Unlabeled", len(paths) - len(existing))
with c4:
    st.metric("Progress", f"{(len(existing)/len(paths))*100:.1f}%")

st.divider()

left, right = st.columns([3, 2])

with left:
    img = safe_open_image(current_path)
    st.write(f"**File:** `{os.path.relpath(current_path)}`")
    st.write(f"**Image ID:** `{image_id}`   |   **Port ID:** `{port_id}`")
    if current_label:
        st.info(f"Current label: **{current_label}**")
    else:
        st.warning("Current label: **UNLABELED**")

    if img is None:
        st.error("Cannot open image.")
    else:
        st.image(img, use_container_width=True)

with right:
    st.subheader("Assign label")

    def assign(label_value: str):
        existing[current_path] = Record(
            crop_path=current_path,
            image_id=image_id,
            port_id=port_id,
            label=label_value,
        )
        if sort_to_folders:
            # copy into class folder (keeps original intact)
            import shutil
            out_dir = os.path.join(class_out_dir, label_value)
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy2(current_path, os.path.join(out_dir, os.path.basename(current_path)))
        if autosave:
            write_all_labels(labels_csv, existing)

        # move forward
        next_i = idx + 1
        if skip_labeled:
            next_i = next_unlabeled_index(paths, existing, next_i)
        st.session_state.idx = max(0, min(next_i, len(paths) - 1))

    # label buttons
    for lab in labels:
        st.button(lab, use_container_width=True, on_click=assign, args=(lab,))

    st.divider()
    st.subheader("Navigation")

    nav1, nav2, nav3 = st.columns(3)

    with nav1:
        if st.button("◀ Prev", use_container_width=True):
            prev_i = idx - 1
            if skip_labeled:
                prev_i = prev_unlabeled_index(paths, existing, prev_i)
            st.session_state.idx = max(0, prev_i)

    with nav2:
        if st.button("Next ▶", use_container_width=True):
            next_i = idx + 1
            if skip_labeled:
                next_i = next_unlabeled_index(paths, existing, next_i)
            st.session_state.idx = min(len(paths) - 1, next_i)

    with nav3:
        if st.button("Save CSV now", use_container_width=True):
            write_all_labels(labels_csv, existing)
            st.success(f"Saved: {labels_csv}")

    st.divider()
    st.subheader("Jump")
    jump = st.number_input("Go to index", min_value=0, max_value=len(paths)-1, value=idx, step=1)
    if st.button("Jump", use_container_width=True):
        st.session_state.idx = int(jump)

st.caption("Output: labels.csv with columns crop_path, image_id, port_id, label")
