# label_crops_app.py — Local CVAT Alternative for Port-Status Labeling

`app/label_crops_app.py` is a Streamlit app that replaces CVAT for the one thing
this project actually needs from it: assigning a **status label**
(`occupied` / `vacant_with_dustcap` / `vacant_without_dustcap` / `unknown`) to
port annotations. It reads and writes the same **CVAT for images 1.1 XML**
format the rest of the pipeline uses, so anything labeled here plugs straight
into the dataset generators — no CVAT server, no Docker, no upload/download
round-trips.

Why it exists: with the geometry-aware pipeline, the *shapes* are never drawn
by hand — `overlay_ports_from_side()` generates all 24 port polygons per photo
from one 4-point annotation (see
[`PORT_ROI_CONSTRUCTION_AND_LABELING.md`](PORT_ROI_CONSTRUCTION_AND_LABELING.md)).
The only human work left is setting each port's status attribute, and full CVAT
is heavyweight for that. This app does exactly that step, with batch selection
tools CVAT doesn't have (line-paint, port ranges, per-splitter/per-column).

## Install & launch

Dependencies are already in `requirements.txt` (`streamlit==1.57.0`,
`streamlit-drawable-canvas==0.9.3`).

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
source .venv/bin/activate
streamlit run app/label_crops_app.py
```

Open the printed URL (default `http://localhost:8501`). **Run from the project
root** — the default paths in the sidebar are relative to the working
directory.

The sidebar's **Labeler mode** selector switches between the two modes below.

---

## Mode 1: "CVAT image annotation labeler" — the CVAT replacement

Use this when you have full NAP photos plus a CVAT `annotations.xml` (or a full
CVAT ZIP) containing `port` polygons/boxes, and you need to set or fix the
`status` attribute on each port. This is the mode used to build the status
ground truth for packages like
`dataset/validation/traditional_validation_dataset_v6.zip`.

### Inputs (sidebar, "CVAT image annotation labeler" section)

| Field | Meaning |
|---|---|
| Full images folder | Folder with the full photos referenced by the XML's `image name="..."` entries |
| Input annotations.xml / CVAT ZIP | The starting annotations — a bare `annotations.xml`, or a CVAT export ZIP (images inside the ZIP are auto-extracted to the "Extract uploaded ZIP images to" folder so they display) |
| Output annotations.xml | Where edited annotations are saved — kept separate from the input so the original is never overwritten |
| Shape label to edit | `port` (default) — only shapes with this label are shown/edited |
| Status attribute name | `status` (default) — the attribute the buttons write |
| Port ID display attribute | `port_id` (default) — used for the on-screen port list |

On refresh the app auto-loads the **output** XML first if it exists, so
in-progress work is never lost by a browser reload.

### Workflow

1. Click **Load / reload CVAT annotations**. The header shows totals: images in
   XML, editable shapes, and how many ports still have a **blank status** — that
   blank count is your remaining-work meter.
2. Navigate images with **◀ Previous / Next ▶** or jump by index. The left pane
   shows the photo with all 24 port polygons overlaid, color-coded by current
   status (red = occupied, blue = vacant_with_dustcap, yellow =
   vacant_without_dustcap, gray = unknown/blank). Fill opacity and text labels
   are off by default for a clean view — toggle them if needed.
3. Select the ports to change, using whichever is fastest:
   - **Line-paint selection** (the killer feature): draw one green stroke
     across the ports you want — every port polygon the stroke touches or
     crosses is selected. Click **Use line-paint selection** to commit it.
     Physically adjacent ports share a status often enough that one diagonal
     swipe usually replaces 8 individual clicks.
   - **From-to port number**: select ports 1–8, 9–16, etc. by their on-image
     ordering.
   - **By splitter** / **by column**: select all ports of splitter 1/2/3 or
     column 1/2 (these read the `splitter`/`column` attributes the geometry
     generators already stamp on every shape).
   - **Blank/unknown**: select everything not yet labeled.
   - Fine-tune the final set in the **Ports to update** multiselect.
4. Pick the status in **Assign status** and click **Apply status to selected
   ports** (or **Apply to ALL ports on this image**). With **Save XML
   immediately after batch update** checked (default), every apply writes the
   output XML — there is no separate "submit job" step like CVAT.

### Getting the result back into the pipeline

The output `annotations.xml` is format-identical to a CVAT task export. To feed
it to the dataset generator as status ground truth, zip it (the generator's
`--status-source-zip` expects a ZIP containing the XML; bundled images are not
required for status lookup):

```bash
cd /path/containing/the/output/xml
zip my_labeled_status.zip annotations_labeled_by_streamlit.xml
```

then:

```bash
python scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py \
  --fourpoint-zip dataset/validation/four_point_annotation_validation_dataset_V3.zip \
  --status-source-zip my_labeled_status.zip \
  --calibration calibration/S26ultra20260421_calibration.npz \
  --output-dir outputs/my_new_status_package
```

> Note: the status lookup matches ports by the `splitter` + `port_number`
> attributes on each shape (key `NP{splitter}_P{port_number}`), and images by
> basename — so don't strip those attributes, and keep image filenames stable.

---

## Mode 2: "Crop patch labeler" — one crop at a time

Use this when you have a folder of already-cropped port images (from
`app/batch_make_crops.py` / `export_port_crops`, or any
`datasets/*/train/<class>/` tree) and want to label or audit them individually
— e.g. reviewing crops the classifier got wrong.

### Filename convention

Crops named `IMG001__NP2_P5.jpg` (double underscore between image ID and port
ID) are parsed into `image_id` + `port_id` automatically; anything else falls
back to `(basename, "unknown_port")` and still works.

### Workflow

1. Set **Crops folder** (scanned recursively for jpg/jpeg/png/webp) and
   **Labels CSV output** in the sidebar. The label set is editable — one label
   per line — if a project ever needs classes beyond the default four.
2. The main pane shows one crop with progress metrics (total / labeled /
   unlabeled / %). Click a label button to assign it; with **Autosave** and
   **Jump to next unlabeled** on (defaults), each click saves the CSV and
   advances to the next unlabeled crop — labeling is one click per crop.
3. Optional toggles:
   - **Copy labeled images into class folders** — mirrors each labeled crop
     into `<class_out_dir>/<label>/`, i.e. directly produces the
     Ultralytics-classification folder layout.
   - **CVAT-ready export** — writes a folder + ZIP containing the crops and an
     `annotations.xml` with image-level `<tag>` labels, importable into real
     CVAT ("CVAT for images 1.1") if you ever need to hand the work to someone
     using the real thing. A `manifest.csv` maps every exported image back to
     its source crop path, image ID, and port ID.
4. **Import existing annotations** (sidebar): point at a previous
   `annotations.xml`/CVAT ZIP (or upload one) to pre-fill the CSV — supports
   both this app's tag-style exports and shape-label XMLs made elsewhere. By
   default it won't overwrite crops you've already labeled locally.

### Output

`labels.csv` with columns `crop_path, image_id, port_id, label` — the format
consumed by `scripts/execute_regenerated_status_pipeline.py` (`--labels-csv`).

---

## Comparison with real CVAT

| | CVAT (Docker server) | label_crops_app.py |
|---|---|---|
| Setup | Docker compose stack, accounts, task creation, label schema config | `streamlit run`, zero config |
| Drawing shapes | Yes — but this project generates shapes from geometry, so unused | Not needed (shapes come from `overlay_ports_from_side`) |
| Setting status attributes | One port at a time via attribute panel | Batch: line-paint, ranges, per-splitter, per-column, all-blank |
| Data round trip | Upload images → annotate → export ZIP | Reads/writes the same XML in place on disk |
| Format | CVAT for images 1.1 | Identical — outputs feed `--status-source-zip` / imports back into CVAT |

## Troubleshooting

- **"Line-paint selection needs streamlit-drawable-canvas"** — `pip install
  streamlit-drawable-canvas==0.9.3`. (The app includes a compatibility shim for
  Streamlit ≥1.57, whose image helper moved; don't upgrade the canvas package
  past 0.9.3 without checking that shim at the top of the file.)
- **"Image not found in folder ... for XML image name ..."** — the Full images
  folder doesn't contain the file the XML references. If you uploaded a CVAT
  ZIP, images were extracted to the "Extract uploaded ZIP images to" folder
  (default `dataset/imported_cvat_images`) — point Full images folder there.
  Matching is by relative path, then basename, then `images/<basename>`.
- **Selections reset when switching images** — line-paint selections are stored
  per image; apply them before navigating away.
- **Nothing shows in Mode 2** — the crops folder path is wrong or empty; it's
  resolved relative to the directory you launched Streamlit from (run from the
  project root).
