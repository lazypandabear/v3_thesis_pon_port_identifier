# Balanced NAP Port Status Dataset

- Target training images per class: 3000
- Image size: 224x224
- Classes: occupied, vacant_with_dustcap, vacant_without_dustcap
- Validation split uses original holdout images only.
- Augmentation: geometric transforms, photometric/noise, RandAugment-style ops, same-class MixUp/CutMix.

See `dataset_summary.json` and `manifest.csv`.
