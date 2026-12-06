# AT-UKANet S_STATIC model card

This release contains six dataset-specific checkpoints of the same 66,215,330-parameter architecture. PCSA is disabled; ATConv is used at encoder stages 2 and 3 and the first decoder block.

## Intended use and limits

Research inference and reproduction checks on medical-image segmentation benchmarks. Clinical deployment and patient-/center-disjoint generalization were not validated by this release. Dataset-specific models should be identified by their training dataset rather than treated as a single universal pretrained model.

**Only fixed fold0 is released for each dataset. These partial checkpoints are for use and demonstration and cannot reproduce five-fold means or standard deviations.** The demonstration fold is fixed at 0. BUS-BRA uses training seed ID 1, selected after preliminary comparisons. The other datasets use seed ID 0.

## Released fold0 results

These are single-fold image-averaged scores, not five-fold summaries. Fold 0 results are from the archived outer-test records. See the reproducibility index for inference validation.

| Dataset | Outer-test images | Selected epoch (zero-based) | Fold0 IoU (%) | Fold0 Dice (%) |
| --- | ---: | ---: | ---: | ---: |
| busi | 130 | 269 | 73.0149 | 80.8719 |
| cvc | 123 | 372 | 84.2376 | 90.1615 |
| glas | 33 | 279 | 81.8705 | 89.4432 |
| busi_whu | 186 | 348 | 80.2181 | 88.3779 |
| bus_bra | 375 | 321 | 82.6009 | 89.7562 |
| tn3k | 699 | 266 | 72.1648 | 81.3418 |

Training: nested outer5-fold testing, inner holdout selection by validation IoU,400 epochs, strong augmentation, one training seed per fold. The exact seed IDs and SHA-256 values are in [the checkpoint manifest](checkpoints/fold0_manifest.json).

Inputs:256x256 OpenCV BGR, float32/255. Outputs: binary foreground probability from sigmoid(logits); threshold>0.5. See docs/DATA.md for mask processing and local-release limitations.

Licensing follows LICENSE_STATUS.txt; no new blanket license has been assigned. See the [reproducibility index](reproducibility/README.md) for records and version differences.
