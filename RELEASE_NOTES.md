
# Public-data reproduction update · 2026-12-06

- Updated BUS-BRA to the R3 seed 1 runs for U-KAN, Rolling-UNet-L and AT-UKANet, with five folds per model.
- Replaced only the BUS-BRA S_STATIC demonstration checkpoint with seed 1, fold 0. The other five demonstration checkpoint files are byte-identical to the November 30 release.
- Consolidated results, logs, validation and evidence under [reproducibility/](reproducibility/README.md).
- Preserved the November 30 snapshot and its old BUS-BRA seed 0 weight for comparison.

These six checkpoints are for use and demonstration. They cannot reproduce five-fold means or standard deviations. Use the stored evaluation records to reaggregate the public five-fold results.
