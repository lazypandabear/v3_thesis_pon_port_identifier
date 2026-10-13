# Dataset5 Two-Stage Port-Status Classification Results

Date: 2026-07-08

## Purpose

Dataset5 tested whether the original 3-class port-status classification problem should be split into two visual subtasks:

1. **Stage 1 — Occupancy detection**
   - `occupied`
   - `vacant`

2. **Stage 2 — Dustcap classification for vacant ports only**
   - `vacant_with_dustcap`
   - `vacant_without_dustcap`

This was recommended after the widened/multi-scale context crop experiment showed an overfitting pattern: training loss decreased while validation loss increased.

## Dataset5 artifacts

Root folder:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset5_two_stage_port_status_20260708
```

### Stage 1 dataset

```text
dataset5_occupancy_cls
```

- Crop strategy: moderate context rotated-polygon crops
- Scale factors: `1.00`, `1.15`
- Image size: `224x224`
- Classes: `occupied`, `vacant`
- Mapping rule: `vacant_with_dustcap` and `vacant_without_dustcap` were merged into `vacant`

Counts:

- Train `occupied`: 2,304
- Train `vacant`: 4,608
- Val `occupied`: 576
- Val `vacant`: 1,152
- Total crops: 8,640

### Stage 2 dataset

```text
dataset5_vacant_dustcap_cls
```

- Crop strategy: tighter port-face rotated-polygon crops
- Scale factors: `0.60`, `0.75`, `0.85`
- Image size: `224x224`
- Classes: `vacant_with_dustcap`, `vacant_without_dustcap`

Counts:

- Train `vacant_with_dustcap`: 3,456
- Train `vacant_without_dustcap`: 3,456
- Val `vacant_with_dustcap`: 864
- Val `vacant_without_dustcap`: 864
- Total crops: 8,640

## Training setup

Model:

```text
yolov8n-cls.pt
```

Common training parameters:

- Image size: `224`
- Batch size: `64`
- Max epochs: `80`
- Patience: `12`
- Augmentation: mild only
- MixUp: disabled
- CutMix: disabled
- Random erasing: disabled
- Device: NVIDIA GeForce RTX 5090 Laptop GPU

The mild augmentation policy was used because the visual difference between dustcap and no-dustcap is subtle.

## Stage 1 result: occupancy classifier

Run folder:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/dataset5_stage1_occupancy_mildaug_20260708_002133
```

Best weights:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/dataset5_stage1_occupancy_mildaug_20260708_002133/weights/best.pt
```

Validation result:

- Validation top-1 accuracy: **98.03%**
- Best top-1 epoch: 38
- Best top-1: 98.09%
- Best validation-loss epoch: 8
- Best validation loss: 0.08016

Interpretation:

The occupancy task is highly learnable. The model can reliably separate ports with visible drop cables from vacant ports. This confirms that the main classification difficulty is not `occupied` detection.

## Stage 2 result: vacant dustcap classifier

Run folder:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/dataset5_stage2_vacant_dustcap_tight_mildaug_20260708_002533
```

Best weights:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/dataset5_stage2_vacant_dustcap_tight_mildaug_20260708_002533/weights/best.pt
```

Validation result:

- Validation top-1 accuracy: **63.83%**
- Best top-1 epoch: 21
- Best top-1: 63.83%
- Best validation-loss epoch: 1
- Best validation loss: 0.71498
- Last epoch validation loss: 1.78955

Interpretation:

The dustcap/no-dustcap distinction remains the bottleneck. Even with tighter crops, the validation loss increased strongly after the first epoch, while training loss decreased. This indicates overfitting and/or insufficient visual separability in the current crop/label setup.

## End-to-end two-stage validation result

Evaluation folder:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/dataset5_two_stage_pipeline_eval_20260708
```

Evaluation method:

- Stage 1 probabilities were averaged across the two moderate crop scales.
- If Stage 1 predicted `occupied`, final prediction was `occupied`.
- If Stage 1 predicted `vacant`, Stage 2 probabilities were averaged across the three tight crop scales.
- Final class was evaluated against the original 3-class validation labels.

Overall result:

- Total validation ports: 864
- End-to-end 3-class accuracy: **75.35%**
- Stage 1 occupancy accuracy on validation ports: **98.03%**
- Stage 2 independent accuracy on true vacant validation ports: **65.10%**
- Vacant ports incorrectly blocked by Stage 1 as occupied: 6

Confusion matrix:

- `occupied -> occupied`: 277
- `occupied -> vacant_with_dustcap`: 8
- `occupied -> vacant_without_dustcap`: 3
- `vacant_with_dustcap -> occupied`: 1
- `vacant_with_dustcap -> vacant_with_dustcap`: 193
- `vacant_with_dustcap -> vacant_without_dustcap`: 94
- `vacant_without_dustcap -> occupied`: 5
- `vacant_without_dustcap -> vacant_with_dustcap`: 102
- `vacant_without_dustcap -> vacant_without_dustcap`: 181

## Conclusion

The two-stage approach successfully proved that **occupancy detection is already strong**. However, it did **not** improve the full 3-class task enough because the second stage remains weak.

The main bottleneck is now clearly isolated:

```text
vacant_with_dustcap vs vacant_without_dustcap
```

This is useful for the thesis because it gives a defensible experimental finding:

> Separating the classification task into occupancy detection and vacant-port subclassification produced very high occupancy accuracy, but overall 3-class performance remained limited by dustcap/no-dustcap visual ambiguity. This indicates that the vacant subclass problem requires either improved localized annotation, higher-resolution input, or a different visual strategy rather than wider contextual crops.

## Recommendation for next experiment

Do **not** continue widening the crop.

Recommended next experiment:

### Dataset6: dustcap-focused high-resolution audit

For vacant ports only:

1. Create a more precise ROI focused on the actual dustcap/open port face, not the full port housing.
2. Increase Stage 2 image size from `224` to `384` or `448`.
3. Train only the vacant subclass classifier.
4. Review the top misclassified validation crops manually.
5. If many errors are visually ambiguous to humans, mark this as a dataset/visibility limitation rather than a model limitation.

Priority actions:

1. Export misclassified `vacant_with_dustcap` and `vacant_without_dustcap` crops for manual review.
2. Check whether the current polygon crop is centered on the true dustcap/opening signal.
3. Try Stage 2 at `384` image size with the same tight crops.
4. If still weak, annotate a smaller dustcap-specific ROI instead of reusing the current port ROI polygon.

## Thesis-safe interpretation

Dataset5 should be presented as a diagnostic experiment, not a final model:

- Positive finding: occupancy recognition is reliable at approximately 98% validation accuracy.
- Negative finding: dustcap subclassification remains difficult and overfits.
- Research value: the experiment isolates the source of classification error and justifies the next methodological refinement.
