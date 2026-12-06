
# AT-UKANet

**AT-UKANet: An Enhanced U-KAN Architecture with Attentive Convolution for Medical Image Segmentation**

[中文说明](README_ZH.md) · [Download checkpoints](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-r3-20261206) · [Public results and records](reproducibility/README.md) · [Dataset setup](docs/DATA.md) · [Model card](MODEL_CARD.md)

The final S_STATIC model uses ATConv at encoder stages 2–3 and the first decoder projection. PCSA is disabled. This repository contains the public-data code, evaluation records, and sample checkpoints.

## Quick start

1. Use Python 3.11 and install [PyTorch](https://pytorch.org/get-started/locally/) for your device. Install the inference dependencies with `python -m pip install -r requirements-inference.txt`.
2. [Download the current checkpoint ZIP](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-r3-20261206/AT-UKANet_public6_fold0_weights_20261206.zip) and extract it into the repository root. The six files should be at `weights/<dataset>/fold0.pth`.
3. Verify the release and run inference on an image.

```bash
python verify_release.py --weights
python predict.py --dataset busi --image /path/to/image.png --output outputs/prediction.png --device cpu
```

Use `busi`, `cvc`, `glas`, `busi_whu`, `bus_bra`, or `tn3k` for `--dataset`. Inference uses OpenCV BGR, 256×256 resize, and division by 255. It writes a binary segmentation mask.

**The six checkpoints are for use and demonstration. They cannot reproduce five-fold means or standard deviations.** BUS-BRA uses training seed ID 1. The other five use seed ID 0. All six use the fixed outer fold 0.

## Evaluate or check the paper results

```bash
python evaluate.py --dataset bus_bra --data-root /path/to/datasets --output outputs/bus_bra_fold0 --device cuda:0 --verify-input-hashes
python recompute_results.py --output outputs/recomputed
```

The first command evaluates the released fold on separately obtained data arranged as described in [dataset setup](docs/DATA.md). The second command reaggregates the stored public five-fold records and requires NumPy, without weights or images. The [reproducibility index](reproducibility/README.md) links to the paper-aligned results, original logs, and evidence for the R3 changes.

## Repository layout

| Location | Contents |
| --- | --- |
| [checkpoints](checkpoints/README.md) and [Releases](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-r3-20261206) | Weight manifest, download, and file verification |
| [reproducibility](reproducibility/README.md) | Public results, fold logs, hashes, profiling, and validation |
| [nets](nets/) and [revision_nested](revision_nested/) | Architecture and training code |
| [docs](docs/) and [protocols](protocols/) | Dataset setup and fixed splits |

The [November 30 snapshot](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-fold0-20261130) remains available with its original BUS-BRA seed 0 checkpoint. See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the differences and [LICENSE_STATUS.txt](LICENSE_STATUS.txt) for licensing.
