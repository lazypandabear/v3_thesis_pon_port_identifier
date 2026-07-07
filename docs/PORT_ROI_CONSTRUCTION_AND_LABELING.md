# Port ROI Construction & Labeling

How `app/nap_grid_axes.py` turns 4 detected side-face keypoints into 24 labeled,
per-port regions of interest (ROIs) — the geometry-aware core shared by
`run_full_audit.py`, the CVAT dataset generators, and the classifier crop
pipeline. This is the algorithm behind `overlay_ports_from_side()`.

## 1. Physical model

The NAP splitter tray is modeled as a rigid cuboid with two vertical stacks of
8-port splitters, 24 ports total (3 splitters × 8 ports), arranged 2 columns × 12
rows:

```
 Stack 1 (right)        Stack 2 (left)
 ┌────────────┐         ┌────────────┐
 │ NP1_P1     │  row 0  │ NP2_P5     │
 │ NP1_P2     │  row 1  │ NP2_P6     │
 │ NP1_P3     │  row 2  │ NP2_P7     │
 │ NP1_P4     │  row 3  │ NP2_P8     │
 │ NP1_P5     │  row 4  │ NP3_P1     │
 │ NP1_P6     │  row 5  │ NP3_P2     │
 │ NP1_P7     │  row 6  │ NP3_P3     │
 │ NP1_P8     │  row 7  │ NP3_P4     │
 │ NP2_P1     │  row 8  │ NP3_P5     │
 │ NP2_P2     │  row 9  │ NP3_P6     │
 │ NP2_P3     │  row 10 │ NP3_P7     │
 │ NP2_P4     │  row 11 │ NP3_P8     │
 └────────────┘         └────────────┘
```

Fixed dimensions, in millimeters (`app/nap_grid_axes.py:16-20`):

| Constant | Value | Meaning |
|---|---|---|
| `PORT_LEN_MM` | 13.0 | front-face width (local X) |
| `PORT_HT_MM` | 9.5 | front-face height (local Y), one row |
| `PORT_DEPTH_MM` | 9.5 | side-face width (local Z), i.e. tray depth |
| `H_GAP_MM` | 12.0 | horizontal gap between the two stacks |
| `V_GAP_MM` | 3.0 | vertical gap between rows |

These are the only physical measurements the algorithm needs — everything else
(all 24 port positions, in 3D) is generated from them. The tray never needs to
be measured per-photo; only its *pose* (position + orientation relative to the
camera) does, and that's what the 4 keypoints are for.

## 2. Input: 4 side-face keypoints, and the corner-order invariant

The algorithm needs the pixel locations of the 4 corners of the tray's **side
face** (the narrow face connecting the two stacks, visible at an angle in a
typical phone photo). These come from either a YOLO pose model
(`run_full_audit.py::predict_side_points`) or manual clicks (`ClickCollector`).

**Critical invariant: `overlay_ports_from_side()` always consumes these 4 points
in `TR, BR, BL, TL` order** (top-right, bottom-right, bottom-left, top-left of
the side face). This order is baked into two places that must agree with each
other and with the caller:

- `side_plane_corners_mm(rows)` (`app/nap_grid_axes.py:299-311`) builds the 3D
  correspondence points in exactly this order — `solvePnP` pairs point *i* of
  the 3D array with point *i* of the 2D array, so a wrong order silently
  corrupts the pose instead of raising an error.
- `roi_axis_from_side_points_at_fraction()` (`app/nap_grid_axes.py:435-456`)
  unpacks `tr, br, bl, tl = pts`.

Any caller whose points come from a different convention **must reorder before
calling in**. This has been the single most expensive class of bug in this
pipeline — see `docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md` (Bug 3) for
the CVAT-export case, where 178/180 images were actually `TL, TR, BR, BL` and
trusting the wrong fixed order mirrored every projected ROI. The same class of
bug recurred later when the `v3` pose model's training labels
(`scripts/prepare_v3_yolo_datasets.py::order_quad_tl_tr_br_bl`) turned out to be
`TL, TR, BR, BL` too — `run_full_audit.py::predict_side_points` now rolls the
raw model output by one index (`[1, 2, 3, 0]`) before returning it, specifically
to restore `TR, BR, BL, TL`. **When wiring up a new keypoint source, verify its
actual order empirically (sort by y, then x) — never trust a label or a
docstring.**

## 3. Algorithm

Implemented in `overlay_ports_from_side()` (`app/nap_grid_axes.py:490-787`).

### 3.1 Undistort once

```
und = undistort(img_bgr, K, dist)
```

All subsequent pixel coordinates — the projected ports, the ROI polygons, the
crops — live in this undistorted frame. Any 2D anchor point computed on the
original (distorted) image (e.g. a CVAT-annotated `nap_face` polygon) must be
passed through `cv.undistortPoints` with the same new camera matrix *before*
being handed to this function — see Bug 4 in the lessons-learned doc for what
happens when an already-undistorted image is undistorted a second time while
its anchor points are only corrected once.

### 3.2 Solve the tray's 3D pose (PnP)

```
obj_side = side_plane_corners_mm(rows)          # 4 known 3D corners, TR/BR/BL/TL
rvec, tvec = solvePnP(obj_side, side_points_img, K_geom, dist_geom)
```

`K_geom` is `cv.getOptimalNewCameraMatrix(K, dist, ...)` with zero further
distortion — the same undistorted-frame camera model used to produce `und`.
`solvePnP` first tries `SOLVEPNP_ITERATIVE`, falling back to
`SOLVEPNP_IPPE_SQUARE` (see `_solve_pnp`, `app/nap_grid_axes.py:313-321`). The
result is one rotation + translation that places the whole 3D cuboid model
(all 24 ports) relative to the camera.

### 3.3 Resolve which physical stack is visually on the right

Camera angle and pose-detection can flip which physical stack (NP1's or NP3's)
lands on the left vs. right of the frame. Before labeling, the algorithm
projects the top-center point of both candidate stacks and compares their
projected image-x:

```
right_is_visual_right = project(right_stack_top).x > project(left_stack_top).x
col_defs = [right_stack_range, left_stack_range] if right_is_visual_right
           else [left_stack_range, right_stack_range]
```

This guarantees "Stack 1" in the output is always whichever stack the *camera*
sees on the right, regardless of which physical side the pose model happened to
anchor on (`app/nap_grid_axes.py:679-695`).

### 3.4 Project all 24 port rectangles

Two nested loops, columns (`c` = 0, 1) outside, rows (`r` = 0..11) inside:

```
for c in range(cols):                        # Stack 1, then Stack 2
    x0, x1 = col_defs[c]
    for r in range(rows):                    # top to bottom
        y0, y1 = r * row_step, r * row_step + PORT_HT_MM
        rect3d = rect_front(x0, x1, y0, y1)   # 4 corners, front face, Z=0
        pts2d = projectPoints(rect3d, rvec, tvec, K_geom, dist_geom)
        # pts2d is this port's "port_face_pts_2d" — drawn as the green
        # overlay polygon, and used for the traditional/direct-detector
        # training boxes.
```

where `row_step = PORT_HT_MM + V_GAP_MM` and the two column X-ranges are
`[0, PORT_LEN_MM]` (right stack) and `[PORT_LEN_MM + H_GAP_MM, +PORT_LEN_MM]`
(left stack) in the local 3D frame.

### 3.5 Assign the label

A single running index `idx` (0..23) is assigned as the loops execute, and
mapped to a label by `labels_right_then_left_by_8()`
(`app/nap_grid_axes.py:377-394`):

```python
def labels_right_then_left_by_8(cols, rows):
    idx = 0
    for c in range(cols):        # right stack first, then left
        for r in range(rows):    # top -> bottom
            split = idx // 8 + 1
            p = idx % 8 + 1
            labels.append(f"NP{split}_P{p}")
            idx += 1
    return labels
```

Because the index runs continuously across *both* columns rather than
resetting per column, splitter 2 (`NP2`) straddles the column boundary: `NP2_P1`
through `NP2_P4` are the bottom of the right stack (idx 8-11), and `NP2_P5`
through `NP2_P8` are the top of the left stack (idx 12-15). This is a property
of the physical tray, not a labeling artifact — the CVAT dataset generators
mirror it exactly (`attrs_from_port_id()` in
`scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py`, which also
derives `column` from `port_number` for this reason: column 1 iff
`port_number <= 4`).

### 3.6 Construct the classifier ROI (a *different*, larger polygon than the port face)

The green "port face" rectangle from 3.4 is the geometric port outline — useful
for direct-detector training and the visual overlay, but too tight to capture
whether a connector or dust cap is present. The status-classifier crop instead
uses `fic_aligned_roi()` (`app/nap_grid_axes.py:594-658`), built per port:

1. **Local axis, per-row.** Rather than one averaged angle for the whole side
   face (which visibly mismatches the top and bottom rows whenever the top and
   bottom side-face edges aren't quite parallel — a real effect of perspective
   and keypoint noise), the ROI's horizontal/vertical axes are interpolated at
   this exact row's vertical fraction via
   `roi_axis_from_side_points_at_fraction(pts_img, y_fraction)`: `y_fraction=0`
   follows `TL→TR` exactly, `y_fraction=1` follows `BL→BR` exactly, and rows in
   between blend the two.
2. **Deterministic size from the port's own projected height** — not from a
   free-form projected depth estimate (which is noisier and can overlap
   neighboring rows):
   ```
   roi_w = max(port_w, port_h * ROI_WIDTH_TO_PORT_HEIGHT_RATIO)   # ratio 3.05
   roi_h = port_h * ROI_HEIGHT_TO_PORT_HEIGHT_RATIO                # ratio 1.15
   ```
3. **Extension direction, probed not assumed.** A small 3D probe step
   (`± ROI_EXT_MM` along local Z) is projected to 2D and compared against the
   port center to decide whether the connector/dust-cap tip is expected toward
   larger or smaller local-u — `choose_z_ext_sign()`
   (`app/nap_grid_axes.py:573-590`) — so the ROI grows *away from* the port's
   anchor edge, toward wherever the FIC/dust-cap physically protrudes in this
   particular photo, rather than a fixed image direction.
4. The 4 final corners are emitted in **`TL, TR, BR, BL`** order in the ROI's
   own local axes — this is `roi_poly_2d` in the output, and it's the order
   `rotated_roi_crop()` expects on the way back in (§3.7). Note this is a
   *different* convention from the `TR, BR, BL, TL` input convention in §2 —
   one is the side-face anchor input, the other is a per-port output polygon;
   don't conflate them.

### 3.7 Crop

`rotated_roi_crop(img_bgr, roi_poly_2d)` (`app/nap_grid_axes.py:458-476`)
perspective-warps the (generally rotated, not axis-aligned) `roi_poly_2d`
quadrilateral into an upright rectangle sized to the polygon's own edge
lengths, via `cv.getPerspectiveTransform` + `cv.warpPerspective`. This crop is
what the status classifier (`occupied` / `vacant_with_dustcap` /
`vacant_without_dustcap`) actually sees.

## 4. Per-port output shape

Each of the 24 entries in `port_data_list` (returned by `overlay_ports_from_side`):

| Field | Meaning |
|---|---|
| `label` | `"NP{1-3}_P{1-8}"`, from §3.5 |
| `x`, `y`, `z` | port center, in the local 3D mm frame |
| `bbox_2d` | `[x, y, w, h]` — axis-aligned wrapper around `roi_poly_2d` (`cv.boundingRect`), for callers that just need a rectangle |
| `roi_poly_2d` | 4 points, `TL, TR, BR, BL`, in undistorted-image pixels — the classifier crop input (§3.6-3.7) |
| `port_center_2d` | projected 2D center of the port face (§3.4), used for the guidance arrow |
| `port_face_pts_2d` | 4 points, `TR, BR, BL, TL` — the projected geometric port rectangle (§3.4), used for overlay drawing and the direct-detector training boxes |

## 5. Where this is used

| Caller | Uses |
|---|---|
| `run_full_audit.py` | full pipeline: pose → `overlay_ports_from_side` → per-port `roi_poly_2d` crop → classifier or direct-detector confirmation → overlay + JSON |
| `scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py` | same geometry, driven by ground-truth `nap_face` 4-point CVAT annotations instead of a live pose prediction, to build training/validation packages |
| `scripts/build_port_status_crops_v2.py` | crops `roi_poly_2d` from an already-generated manifest into per-class folders for classifier training |
| `mobile_audit_api.py` | calls `run_full_audit.main()` directly; inherits this geometry unchanged |

## 6. Common failure modes

- **Corner order mismatch** (§2) — produces a plausible-looking but wrong pose;
  symptom is ROI drift that grows with distance from one anchor corner, worst
  in the second column. Always verify a new keypoint source's actual order
  empirically before wiring it in.
- **Double undistortion** — if the image handed to `overlay_ports_from_side`
  has already been undistorted upstream, but the side points were only
  corrected once, ROIs drift in the same distance-dependent way. `und` must
  always be produced from the same raw image the anchor points were measured
  on (after exactly one `undistortPoints` pass on the points).
- **Wrong pose model class order / status source** — unrelated to this
  geometry, but see `docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md`
  Bugs 1-2 for the two ways per-port *status* (not geometry) was previously
  sourced incorrectly.
