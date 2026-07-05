# Geometry-Aware NAP Port ROI Pipeline — Lessons Learned (2026-07-05)

## Context

This document explains four real bugs found and fixed on 2026-07-04/05 while building the
**"TRAIN SET FOR TRADITIONAL DETECTION"** CVAT package: a set of geometry-derived `port`
polygons (`roi_poly_2d`) for all 24 ports across 180 photographed NAP images, generated from
180 manually-annotated 4-point `nap_face` polygons plus a port-status configuration workbook.

Pipeline entry point: `scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py`
Shared helpers: `scripts/generate_dataset3_traditional_roi_boxes_cvat.py`
Core geometry: `app/nap_grid_axes.py` (`overlay_ports_from_side()`, used by both this
generator and `run_full_audit.py` in production)

All four bugs were silent — no exception, no crash, plausible-looking output — and were only
caught by **comparing generated output against ground truth/real photos**, not by reading the
code. That is the single biggest lesson here: a green CLI run (`"images": 180`, no `bad`
records) proves the pipeline executed, not that its output is correct.

---

## Bug 1 — Port status treated as 3 cyclable configs instead of 12 distinct ones

**Symptom:** none visible in code output; only detectable by comparing against the real
source-of-truth spreadsheet.

**Root cause:** the repo's working xlsx (`NAP_Port_Status_Dataset_Configuration_Matrix.xlsx`,
sheet `ThreeClass_8_8_8_Matrix`) only encodes 3 distinct configurations (`T1`/`T2`/`T3`). The
generator's `t_config_for_image()` mapped every T-folder to one of those 3 via
`(t_num - 1) % 3 + 1` — i.e. it assumed `T04` has the same port statuses as `T01`, `T07`, `T10`,
etc. The true photographer's raw config sheet
(`NAP PORT CONFIGURATION FOR DATASET CREATION.xlsx`, found in the user's Downloads folder, not
yet in the repo) has **12 genuinely distinct** `T1..T12` columns.

**How it was caught:** the user handed over a second xlsx and a written spec. Before trusting
it, it was cross-checked against the mod-3 cycling assumption: grouped `{T1,T4,T7,T10}`,
`{T2,T5,T8,T11}`, `{T3,T6,T9,T12}` and counted how many of the 72 (24 ports × 3 groups) status
values actually agreed within a group. Result: only 4/72 agreed — 68/72 mismatched. That is
decisive evidence the cycling assumption is wrong, not annotation noise.

**Fix:** `load_status_map()` (renamed from `load_threeclass_status_map`) in
`generate_dataset3_traditional_roi_boxes_cvat.py` auto-detects schema: a `Sheet1` with `T1..T12`
header columns (full authoritative source) vs. the legacy `ThreeClass_8_8_8_Matrix` (3-class
fallback). `t_config_for_image()` no longer cycles mod 3 — it maps `Txx` straight through.

**Lesson:** when a spreadsheet/config file is handed to you as "the source of truth", verify it
against what the code currently assumes by direct tabulation, not by reading a comment that
says what it should contain. A `# TODO: only 3 configs for now` comment (or its unwritten
equivalent) can silently outlive the data it was written for.

---

## Bug 2 — column/splitter/port_number computed from a formula instead of read from source

**Symptom:** looked *plausible* — every port got a column/splitter/port_number/relative_port
value, self-consistent, no crashes. This is the most dangerous kind of bug: it was initially
reported as fixed (Bug 1 fix alone) and only caught because the user pushed back with
"I think you misinterpret my requirement" and attached a written spec of the real physical
layout.

**Root cause:** `attrs_for_relative()` / `rel_for_audit_order()` in
`generate_dataset3_traditional_roi_boxes_cvat.py` derived `column` from
`port_number <= 4 → column 1 else column 2`, uniformly per splitter (assuming every 8-port
splitter splits into a right-half of 4 and a left-half of 4). The **real** physical layout,
read directly from the xlsx: splitter 1 is entirely column 1, splitter 3 is entirely column 2,
and splitter 2 straddles both (its ports 1-4 are column 1, ports 5-8 are column 2). A uniform
per-splitter formula cannot represent that.

**How it was caught:** tabulated `column`/`splitter`/`port_number`/`relative_port` directly from
the xlsx's `Sheet1` rows and compared to what the formula computed for the same
`relative_port_number`. They diverged for every splitter-1 and splitter-3 port.

**Fix:** added `load_port_config()` which reads `column`/`splitter`/`port_number`/
`relative_port_number` **verbatim per `port_id`** from `Sheet1` columns B/C/D/E — no formula.
Conveniently, `app/nap_grid_axes.py`'s `overlay_ports_from_side()` already returns a `"label"`
field per port (e.g. `"NP1_P5"`) built from the same continuous ordering
(`labels_right_then_left_by_8()`) that the xlsx's `relative_port_number` follows 1:1. So the
generator now looks up `port["label"]` directly against the xlsx-derived metadata dict instead
of recomputing anything.

**Lesson:** if a value can be read verbatim from an authoritative source keyed by a stable ID
(here, `port_id`), do that — don't re-derive it from a formula based on a *different* field
(`port_number`) that only holds for part of the data. Formulas encode an assumption about
structure; verbatim lookups don't. When the two disagree, the formula is usually the one that's
wrong, because someone wrote it based on an incomplete mental model of the physical system.

---

## Bug 3 — 4-point corner order silently mirrored for 178/180 images

**Symptom:** ROI polygons visibly drifted away from the real ports the farther a row was from
the annotated anchor corner — barely noticeable near the top, badly wrong (boxes landing on
blank tray, or off by more than a full port) by row 12+, worst in the second/left column.
Reported by the user as "ROI polygons are off some pixels to the left."

**Root cause:** `convert_cvat_face_to_audit_order()` in
`generate_dataset3_traditional_roi_boxes_cvat.py` had a comment/assumption that the CVAT
`nap_face` 4-point polygon was exported in `TR, TL, BL, BR` order, and unpacked it as such
(`tr, tl, bl, br = face_pts`). Measuring all 180 images' actual point order (classify each
point as top/bottom by y, then left/right by x) showed **178/180 are actually
`TL, TR, BR, BL`** — the standard clockwise-from-top-left winding. Only 2 images (both clipped
at the image's top edge, `y=0`) happen to match the assumed order. The mismatched assumption
silently mapped every corner to its **horizontal mirror opposite** for 178/180 images, which
corrupts the `cv.solvePnP` pose solved from those 4 points, in a way that compounds with
distance from the anchor.

**How it was caught:** this was a strong prior candidate for "drift that grows with distance
from an anchor" (a classic symptom of a wrong extrinsic pose, not a scale/spacing error), so
the actual point order was measured empirically across the whole dataset, rather than trusted
from the code comment.

**Fix:** classify each of the 4 points geometrically (sort by y, then by x within top/bottom
pairs) instead of trusting a fixed index order. This is correct regardless of which winding a
given CVAT export happens to use.

**Lesson:** a code comment describing an external data format ("CVAT exports points in order
X") is a *claim*, not a fact — CVAT's actual winding can depend on how the annotator drew the
polygon, and can silently differ between images in the same dataset. When 4-point (or N-point)
correspondence feeds a pose solver, verify the winding empirically across the *whole* dataset,
not a spot check of one image, and prefer deriving point identity from geometry (position)
over trusting input order at all, if the downstream cost of getting it wrong is a corrupted
extrinsic pose.

---

## Bug 4 — Image source silently double-undistorted

**Symptom:** a smaller residual misalignment remained after fixing Bug 3 — description from
the user: "the bounding box is 1 port shorter" (coverage fell short at the far end of a
column), plus generally looser/less-tight boxes than expected.

**Root cause:** `--images-dir` defaulted to
`outputs/traditional_detection_train_dataset3_1_180_nap_grid_axes_20260704/images_cvat`, a
directory produced by an *earlier* pipeline run that had already undistorted the images once.
`overlay_ports_from_side()` unconditionally undistorts its input
(`und = undistort(img_bgr, K, dist)`). Because `side_points` (from
`undistort_points_for_overlay()`) are only ever corrected for **one** undistortion pass, the
image being drawn/measured on (`und`) had gone through undistortion **twice**, while the points
used to solve pose and size the ROI had gone through it **once**. Lens-distortion correction
warps more the farther a pixel is from the optical center, so this mismatch grows with
distance from center — compounding Bug 3's drift pattern rather than being independent of it.

**How it was caught:** the user supplied the actual original CVAT export zip
(`dataset/four_point_annotation_train_dataset.zip`, containing both `annotations.xml` and the
untouched source images) as a sanity check ("probably the image and annotation shifts during
the process?"). Comparing that raw image against the `images_cvat` copy pixel-by-pixel showed
they were *not* the same image (mean abs diff ~46/255 — far more than JPEG re-encoding noise).
Testing the hypothesis directly: `undistort(undistort(raw))` matched `images_cvat` almost
exactly (mean abs diff 0.39/255), while a single `undistort(raw)` did not (32.8/255) — proving
`images_cvat` was undistorted once already, independent of this pipeline's own undistortion
step.

**Fix:** `--images-dir` in `generate_dataset3_traditional_audit_roi_polygons_cvat.py` now
defaults to `dataset/four_point_annotation_train_dataset_raw/images/All_Lighting_T-Setting_First`
— the raw, never-undistorted images extracted from the user-supplied zip (`*.jpg` is globally
gitignored, so this doesn't bloat the repo).

**Lesson:** any time a geometry/vision pipeline takes an image that has already passed through
*any* named "clean"/"undistorted"/"rectified"/"_cvat" directory, check whether that
preprocessing is idempotent with what happens *inside* the function you're about to call.
Directory names describing a processing stage (`images_cvat`) are not proof of what
transformations were or weren't already applied — verify by diffing pixels against a known-raw
copy, or by re-deriving the transform chain end to end, whenever a downstream symptom looks
like "small error that grows with distance from some reference point/center."

---

## Meta-lessons for whoever picks this up next (human or agent)

1. **A clean run is not a correct run.** All four bugs above produced valid-looking CVAT XML,
   correct row/column counts, and balanced class distributions. Visual/ground-truth
   verification is not optional for a geometry pipeline — it is the only thing that actually
   catches these bugs.
2. **Prefer verbatim lookups over re-derived formulas whenever an authoritative keyed source
   exists.** Every bug here except Bug 4 was "the code assumed a structure/order and computed a
   value from it, when the value was directly available (in a spreadsheet, or in another
   function's already-correct output) and should have just been read."
3. **Errors that grow with distance from a reference point/anchor/center are a specific
   fingerprint** — they mean a transform (pose, undistortion, projection) is being applied
   inconsistently between two things that are supposed to be in the same coordinate frame, not
   that a size/spacing constant is slightly off. Chase those by diffing the two things that are
   supposed to correspond (points vs. image; annotation vs. real photo) directly, rather than
   guessing at constants to retune.
4. **Trust but verify data-format comments.** A comment describing an external system's export
   order/schema ("CVAT nap_face order observed: ...") is describing someone's *observation at
   the time it was written* — check it against the current data before relying on it, especially
   before feeding it into a pose solver or anything else where wrong ordering fails silently
   instead of throwing.
5. **When a user hands you a second/updated source file (spreadsheet, zip, annotation export),
   assume it may reveal that earlier work was built on a wrong assumption** — diff it against
   what the code currently does before regenerating anything, the same way Bugs 1 and 4 were
   caught by exactly this.

---

## Where things live now (as of 2026-07-05)

- Authoritative port-status + layout workbook:
  `outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_20260704.xlsx`
  (its written spec: `outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_EXPLANATION.md`)
- Authoritative raw (never-undistorted) images + original annotations.xml:
  `dataset/four_point_annotation_train_dataset.zip`, extracted to
  `dataset/four_point_annotation_train_dataset_raw/`
- Corrected shared helpers: `scripts/generate_dataset3_traditional_roi_boxes_cvat.py`
  (`load_status_map`, `load_port_config`, `convert_cvat_face_to_audit_order`,
  `t_config_for_image`)
- Corrected generator: `scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py`
- Latest correct output package:
  `outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/`
  (4320 manifest rows, verified 0 mismatches against the xlsx on
  status/column/splitter/port_number/relative_port_number)

**Not yet fixed** (same class of bug, lower priority / not on the active path): the older
sibling generators `generate_dataset3_traditional_cvat.py`,
`generate_dataset3_traditional_polygon_cvat.py`, and
`generate_dataset3_traditional_roi_boxes_2d_cvat.py` still carry their own inline copies of the
old 3-class-cycling / formula-derived-column logic (Bugs 1 and 2). Only the active
`audit_roi_polygons` path was corrected.

## Reproducing the corrected package

```bash
source .venv/bin/activate
python scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py \
  --fourpoint-zip dataset/four_point_annotation_train_dataset.zip \
  --xlsx outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_20260704.xlsx \
  --calibration S26ultra20260421_calibration.npz \
  --output-dir outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705 \
  --task-name "TRAIN SET FOR TRADITIONAL DETECTION"
```

(`--images-dir` no longer needs to be passed explicitly — it now defaults to the raw image
folder extracted from `--fourpoint-zip`'s source zip.)
