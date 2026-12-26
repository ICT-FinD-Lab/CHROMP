# Reference measurements

All CSV scores and accuracies are fractions. The reporting scripts convert
them to percentages. Differences are computed before rounding and expressed
in percentage points. No command below trains a model or fetches graph data.

```bash
python scripts/verify_data.py
python scripts/paper_results.py --output results/my_comparisons.json
```

The JSON includes comparison scopes, paired differences, the eight
backbone/noise settings before and after merging, per-graph adaptive scores
and aggregate Table S-V results. Select one part with `--study uniform`,
`--study original`, `--study adaptive` or `--study replication`.

## Diagnostic studies

The [diagnostic guide](diagnostics/README.md) covers Tables V, VI, S-III,
S-VI and S-XI, and the new measurements in Figs. 4–9 and S1–S3.
Run `python scripts/diagnostic_results.py --output runs/diagnostics`
to export the tables and figure data to a new directory.
The original CSVs below are unchanged. Fixed-embedding draws are separate
from the training seeds in those files.

## All-pairs evaluation

| Uniform layer normalization | Original normalization | Rows per file | Measurements |
| --- | --- | ---: | --- |
| [Main](main_table_per_seed.csv) | [Main](original_main_table_per_seed.csv) | 1,170 | Nine datasets, two backbones, five seeds, 12 noisy methods/settings plus one clean run per block |
| [Controls](controls_per_seed.csv) | [Controls](original_controls_per_seed.csv) | 640 | Conservative and size-matched random partitions on the eight smaller datasets |
| [Initial](no_merge_per_seed.csv) | [Initial](original_no_merge_per_seed.csv) | 40 | ogbn-arxiv with 33 groups, paired to the corresponding 32-group main-table row |

The two profiles share 390 main and 240 control records, marked by
`shared_with_original=1`. They are the six dataset/backbone combinations
that used layer normalization originally. The two profiles therefore do
not represent independent samples. In the uniform pre-merge file,
`same_host=1` marks the 28 pairs run on the same host. The primary comparison
retains all 40 pairs. Legacy source identifiers in the original files
remain unchanged.

For cell means and sample standard deviations, use the following commands.

```bash
python summarize.py --input results/main_table_per_seed.csv --output results/my_main.csv
python summarize.py --input results/controls_per_seed.csv --output results/my_controls.csv
python summarize.py --input results/no_merge_per_seed.csv --output results/my_initial.csv
python summarize.py --input results/original_main_table_per_seed.csv --output results/my_original.csv
python summarize.py --input results/original_controls_per_seed.csv --output results/my_original_controls.csv
python summarize.py --input results/original_no_merge_per_seed.csv --output results/my_original_initial.csv
```

The summary uses `max(raw_auc, 1 - raw_auc)` for each seed before averaging.
`CHROMA` and the earlier `TGRASP` label refer to CHROMP. The suffix
`-default` denotes the conservative partition. `Matched-random` and
`CHROMP-initial` identify the other controls. The development graphs are
Cora, CiteSeer and Computer. The held-out group is PubMed, Photo, CS,
Physics and WikiCS. ogbn-arxiv is reported separately.

## Validation-oriented evaluations

| File | Runs | Scope |
| --- | ---: | --- |
| [adaptive_per_seed.csv](adaptive_per_seed.csv) | 320 | Tables VII and S-IV, four methods per block |
| [replication_per_seed.csv](replication_per_seed.csv) | 400 | Table S-V, five independently trained methods per block including USP |

Each study has 80 dataset/backbone/seed blocks at sigma 1. Both use the
original profiles. The AUC columns are test scores with orientation fixed
on validation pairs. Applying the all-pairs reversal rule would change
the estimand. Empty group columns mean that the method has no partition.

The summaries label CHROMP as A100, A075 or A050 for shared variance
fractions 1, 0.75 and 0.50. The Table S-V file includes test accuracy,
split and pair digests, the true and inferred group counts, and 20 signed
PCA trials. Each `sign_00` through `sign_19` column holds the oriented
test AUC for one coordinate sign draw. The reported range uses the 20
paired mean differences across the same 80 blocks.

See [experiment settings](../docs/experiments.md) to generate training
commands or evaluate a new set of releases.
