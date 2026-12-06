# Historical R2 snapshot only

# Evidence scope and known numerical differences

This release retains unresolved discrepancies rather than relabeling all paper values as independently verified. `paper_value_traceability_public.csv` records the public-data and resource-value subset of the November17 server-side manuscript candidate. The journal portal's final archived version was not independently checked.

1. **Four old U-KAN summaries:** the reported GlaS, BUSI-WHU, BUS-BRA and TN3K mean/SD pairs have no matching original five-fold source in the searched evidence. Complete November16–17 UKAN_AUG reruns exist and are included as later reruns, not retroactively as the source of the old paper values. See `four_UKAN_reported_vs_rerun.csv`. At reported precision, all eight old SDs also match an earlier fifteen-fold summary while all eight means differ; a derivation for those changes has not been located. This is an unresolved provenance issue, not a determination of intent.
2. **Dice SD:** the traceable paper Dice SDs use population SD (`ddof=0`), whereas a table caption says sample SD. IoU uses sample SD. Both values are output explicitly; stored paper values are not silently overwritten.
3. **Hardware:** recovered training manifests and complexity/latency measurements record RTX5090; the manuscript says RTX4090. Historical timing must be attributed to the actual recorded device. New timing on another GPU is a different measurement.
4. **Rounding:** Rolling-UNet-L has28,324,929 recorded parameters (28.324929M), which directly rounds to28.32M rather than the paper's28.33M. Two adjusted p values involve double rounding. These display issues do not establish data fabrication.
5. **Literature:** SAM/CVC55.21 and MedSAM/CVC62.21 have not been checked against the original full experimental table. S-SAM/GlaS90.00 is objectwise DSC and differs from semantic foreground Dice. Literature values have no local training logs by design.
6. **Source versions:** some training-time source hashes differ from the collected current source. This portable snapshot records its adaptations and is validated for checkpoint compatibility; it is not asserted to be the exact original source state for every run. Training was not independently repeated.
7. **Release scope:** only six S_STATIC fold0 checkpoints are distributed. Public archived records cover140 folds; record reaggregation does not independently regenerate predictions for the unreleased folds. Private-dataset records and weights are excluded.

`../paired_statistics_public.csv` retains the public-dataset subset of previously recomputed contrasts. Its Holm-adjusted values come from the original ten-test confirmatory family, including private-dataset comparisons. Reapplying Holm to only the public subset would change the family and is not reproduction of those original adjusted values. The present count/summary script does not claim to rerun that complete inferential analysis.
