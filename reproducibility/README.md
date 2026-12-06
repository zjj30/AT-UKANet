
# Reproduce and audit the public results

| Start here | Contents |
| --- | --- |
| [Table II public results](results/table_ii_public_expected.json) | 36 IoU/Dice cells for six public datasets and three models, with fold values and displayed precision |
| [Fold-level summaries](results/fold_metrics.csv) and [five-fold summaries](results/public_fivefold_summary.csv) | Archive-wide summaries, including public ablations |
| [Run index](evidence/run_index.csv) and [records](records/) | Checkpoint hashes, training logs, per-image IoU/Dice, and fold completion records |
| [Figure 3 and 5 checkpoint index](evidence/figure3_figure5_public_checkpoints.json) | Eighteen public-case checkpoints for the three updated model columns. Other baseline panels were carried over from the historical figures. |
| [BUS-BRA seed comparison](evidence/BUS-BRA_seed_selection.json) | The archived seed 0 and reported seed 1 results |
| [Hardware profiles](profiles/) and [validation](validation/) | Profiling reports and validation outputs |
| [R2 evidence](evidence/r2/KNOWN_DIFFERENCES.md) | Historical audit and the original provenance gaps |

A current `python recompute_results.py --output outputs/recomputed` run checks the per-image file hashes and confusion counts, then reaggregates the recorded 140 public folds and 29,452 per-image rows. In the paper's Table II subset, the five fold means are averaged and the sample SD uses `ddof=1`. The archive summary also provides population SD explicitly.

BUS-BRA uses seed 1 for each of the three Table II models, with the original outer splits. Seed 1 was selected after preliminary comparisons. The relative U-KAN and AT-UKANet ordering changes between seed 0 and seed 1. The archived public-data [paired statistics](evidence/paired_statistics_public.csv) describe the earlier correction family. The R3 Table III excludes the old BUS-BRA pair and retains the adjustment from the original ten-test family for the displayed pairs.

| BUS-BRA, seed 1 | IoU (%) | Dice (%) |
| --- | ---: | ---: |
| U-KAN | 83.13 ± 0.69 | 90.13 ± 0.46 |
| Rolling-UNet-L | 83.96 ± 0.61 | 90.75 ± 0.46 |
| AT-UKANet | 83.34 ± 0.89 | 90.23 ± 0.60 |

The [Table IV source notes](evidence/table_iv_literature_sources.json) record the two clarified entries from accessible original tables. The SAM and MedSAM CVC-ClinicDB values cited to Zhang et al. in the manuscript do not have independent original-table verification in this package.

To retrain using the same BUS-BRA seed ID and fixed split files, install `requirements.txt` in the environment documented in [environment/](../environment/). For example:

```bash
CUDA_VISIBLE_DEVICES=0 python -m revision_nested.train_nested --config-id S_STATIC --run-seed-id 1 --fold 0 --data-dir /path/to/datasets --protocol-dir protocols/bus_bra --output-root outputs/retrained_bus_bra --epochs 400 --batch-size 8
```

The optional command runs one fold. Exact training-time source versions are not recovered for every historical run. The release contains public-data evaluation records and hashes. Obtain the images and annotations from the original providers. Private BUSI-HF records and model weights are excluded.
