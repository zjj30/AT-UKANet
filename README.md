# AT-UKANet: public-data reproduction snapshot

This package contains the paper-aligned **S_STATIC** architecture, portable public-dataset protocols, archived experiment records, and evaluation tools. PCSA is disabled in the final model. The six unchanged checkpoints are distributed as a separate release asset.

**Checkpoint scope: one fixed `fold0` checkpoint for each of BUSI, CVC-ClinicDB, GlaS, BUSI-WHU, BUS-BRA, and TN3K. These are partial checkpoints for use and demonstration. The six files cannot reproduce five-fold means or standard deviations.** They were not selected by outer-test performance.

Archived CSVs for the public datasets can be reaggregated across all five folds. Reaggregating stored records is distinct from independently rerunning inference or retraining all five folds. See [known differences](docs/KNOWN_DIFFERENCES.md).

The repository may also retain historical top-level training/prediction scripts from earlier experiments. Use `predict.py`, `evaluate.py`, and `revision_nested.train_nested` for this release; compatibility of those historical entry points is not asserted.

## Contents

| Path | Contents |
| --- | --- |
| `nets/`, `revision_nested/` | Final model factory, selected ablation/baseline configurations, training entry point |
| `protocols/` | Public dataset manifests and all five outer/inner split files |
| `records/` | 140 public-data folds: epoch logs, original per-image metrics, completion records, portable metadata |
| `results/` | Recomputed public five-fold summaries with both SD definitions explicitly named |
| `checkpoints/fold0_manifest.json` | Exactly six checkpoint filenames, SHA256, seeds, selected epochs and fold0 metrics |
| `provenance/` | Source adaptation hashes, paper-value status and unresolved numerical differences |
| `profiles/` | Historical complexity records; measured hardware is recorded as RTX 5090 |
| `validation/` | Checks performed when this snapshot was prepared |

## Environment

Use Python 3.11. The observed environment used PyTorch 2.8.0+cu128 and CUDA 12.8; its package versions are in `environment/observed_environment.json`. Install a PyTorch build compatible with your device separately. The following matches the observed CUDA build:

```bash
python -m venv .venv
# Activate this environment using your shell's normal activation command.
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For inference only, use `requirements-inference.txt` after installing PyTorch. The final S_STATIC inference path does not require torchvision, timm or Albumentations. CPU inference is supported; its speed and numerical behavior need not match the recorded GPU environment.

## Install the six checkpoints

[Download the six-checkpoint ZIP](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-fold0-20261130/AT-UKANet_public6_fold0_weights_20261130.zip) · [Download the curated source snapshot](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-fold0-20261130/AT-UKANet_GitHub_source_20261130.zip) · [SHA256 sums](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-fold0-20261130/SHA256SUMS.txt)

**不能凭这六个权重复现五折均值和标准差。**

Extract the separately supplied `AT-UKANet_public6_fold0_weights_20261130.zip` **into this repository root**, preserving its `weights/` directory. No model file belongs in regular Git history. Validate the extracted source and weights:

```bash
python verify_release.py --weights
```

The weights are the original `model_best_inner_iou.pth` bytes, renamed to `weights/<dataset>/fold0.pth`. SHA256 values match the archived completion records. Epoch selection used maximum **inner-validation** IoU; exact ties retained the first epoch.

## Predict on your own image

```bash
python predict.py --dataset busi --image /path/to/image.png --output outputs/prediction.png --device cpu
```

Output is a 256x256 binary PNG. Input follows the original evaluation path: OpenCV **BGR**, linear resize to 256x256, float32 division by 255, and no ImageNet mean/std normalization. Prediction is `sigmoid(logits) > 0.5`. This command does not calculate an accuracy score without a reference annotation.

## Evaluate a complete released outer fold

Obtain the datasets from their original providers; images and masks are not redistributed. Arrange the exact local release as described in [DATA.md](docs/DATA.md). The public manifests give the required filenames and byte hashes. A provider download may use different names, encodings, subsets or annotations; the dataset name alone does not prove that it is the audited local release.

```bash
python evaluate.py --dataset busi --data-root /path/to/input_root --output outputs/busi_fold0 --device cuda:0 --batch-size 8 --verify-input-hashes
```

Use `--max-samples 2` for a smoke check. Such a run is explicitly marked as a partial fold. For every evaluated image, the tool compares new confusion counts to archived fold0 counts and returns a nonzero exit code if they differ. It never overwrites `records/`. Batch size 8 matches the original outer-test loader; device, numerical precision and library changes can affect pixels near the threshold.

## Reaggregate archived public records

This command requires numpy, but no checkpoints, medical images or server access:

```bash
python recompute_results.py --output outputs/recomputed
```

The mean is the unweighted average of five fold means. Both sample SD (`ddof=1`) and population SD (`ddof=0`) are output. The paper's traceable Dice SDs match `ddof=0` despite a sample-SD table caption; this snapshot does not silently relabel them. Four old U-KAN summaries remain unsupported by matching original runs; their later reruns are explicitly separated.

## Optional retraining and profiling

```bash
CUDA_VISIBLE_DEVICES=0 python -m revision_nested.train_nested --config-id S_STATIC --fold 0 --data-dir /path/to/input_root --protocol-dir protocols/busi --output-root outputs/retrained_busi --epochs 400 --batch-size 8
python profile_model.py --device cpu --output outputs/architecture_profile.json
```

Training requires one exposed CUDA device. Use folds 0 through 4 to produce your own full five-fold checkpoints; this preparation did not retrain the model. The source is a portable compatibility snapshot, with adaptations recorded in `provenance/source_file_hashes.csv`; exact training-time source versions are not recovered for every historical file. The optional Rolling-Unet adapter retains its pinned upstream source and license.

## Version and license

Prepared 2026-11-30 for repository https://github.com/zjj30/AT-UKANet . This snapshot is versioned by release tag [`public-repro-fold0-20261130`](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-fold0-20261130).

The existing AT-UKANet repository had no project-wide LICENSE at inspected commit `ef8f6627cf5f444f8fc072626e32fbe85d21f4d8`. Per the owner's instruction to retain the existing license if present, no new blanket license has been assigned to original code or weights. See `LICENSE_STATUS.txt`, `THIRD_PARTY_NOTICES.md` and the preserved upstream MIT notices. Datasets retain their providers' terms. Citation metadata should be completed using the final article record; no DOI is invented here.
