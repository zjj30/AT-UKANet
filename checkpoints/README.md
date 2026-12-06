
# Demonstration checkpoints

[Download the current six-checkpoint ZIP](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-r3-20261206/AT-UKANet_public6_fold0_weights_20261206.zip). Extract it at the repository root and run `python verify_release.py --weights`. The manifest [fold0_manifest.json](fold0_manifest.json) gives the exact filename, SHA-256, training seed, selected epoch and single-fold metrics for each dataset.

All six S_STATIC checkpoints use outer fold 0 and inner-validation IoU selection. BUS-BRA uses training seed 1 from the R3 results. The other five checkpoints are unchanged from the November 30 snapshot. The six files are for use and demonstration and cannot reproduce five-fold means or standard deviations. Keep the ZIP matched to the repository version so that the BUS-BRA hash and evaluation records agree.
