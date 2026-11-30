# AT-UKANet S_STATIC model card

This release contains six dataset-specific checkpoints of the same66,215,330-parameter architecture. PCSA is disabled; ATConv is used at encoder stages2 and3 and the first decoder block.

## Intended use and limits

Research inference and reproduction checks on medical-image segmentation benchmarks. Clinical deployment and patient-/center-disjoint generalization were not validated by this release. Dataset-specific models should be identified by their training dataset rather than treated as a single universal pretrained model.

**Only fixed fold0 is released for each dataset. These partial checkpoints are for use and demonstration and cannot reproduce five-fold means or standard deviations.** No checkpoint was selected by outer-test performance.

## Released fold0 results

These are single-fold image-averaged scores, not five-fold summaries. All1,546 released-fold test cases were reinferred with the prepared code and their confusion counts matched the archived per-image records in the recorded RTX5090 environment.

| Dataset | Outer-test images | Selected epoch (zero-based) | Fold0 IoU (%) | Fold0 Dice (%) |
| --- | ---: | ---: | ---: | ---: |
| busi | 130 | 269 | 73.0149 | 80.8719 |
| cvc | 123 | 372 | 84.2376 | 90.1615 |
| glas | 33 | 279 | 81.8705 | 89.4432 |
| busi_whu | 186 | 348 | 80.2181 | 88.3779 |
| bus_bra | 375 | 215 | 82.4599 | 89.7358 |
| tn3k | 699 | 266 | 72.1648 | 81.3418 |

Training: nested outer5-fold testing, inner holdout selection by validation IoU,400 epochs, strong augmentation, one training seed per fold. Exact seeds and SHA256 are in checkpoints/fold0_manifest.json.

Inputs:256x256 OpenCV BGR, float32/255. Outputs: binary foreground probability from sigmoid(logits); threshold>0.5. See docs/DATA.md for mask processing and local-release limitations.

Licensing follows LICENSE_STATUS.txt; no new blanket license has been assigned. Known provenance and paper-value differences remain documented in docs/KNOWN_DIFFERENCES.md.
