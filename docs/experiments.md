# Experiment settings

The main comparison evaluates USP, GRASP, and CHROMP with GCN and GAT.
The main table, grouping controls and first-merge comparison use
`configs/main_table.json`. The earlier settings are stored separately in
`configs/original_main_table.json`.
Run the commands below from the repository root directory.

## Data and training

| Dataset | Epochs | Split |
| --- | ---: | --- |
| Cora / CiteSeer | 3,000 | Per-seed random 60/20/20 |
| PubMed | 5,000 | Per-seed random 60/20/20 |
| Computer | 5,000 | Included fixed split |
| Photo | 8,000 | Included fixed split |
| CS | 7,000 | Included fixed split |
| Physics | 8,000 | Included fixed split |
| WikiCS | 2,000 | First provided split; validation and stopping masks combined |
| ogbn-arxiv | 5,000 | Per-seed random 60/20/20 |

We normalize Amazon and Coauthor features and use the original Planetoid
features. The four bundled Amazon and Coauthor splits are approximately
60/20/20. The random-split proportions in the profiles have no effect on
these files. The main profile applies per-node layer normalization after any
residual addition and before ReLU and dropout at every layer, including the
last. Both GCN and GAT keep the original residual settings. Use
`--profile original` for the earlier layer, batch or no-normalization choice
for each dataset and backbone.

The first checkpoint attaining the highest validation accuracy is selected.
Classification accuracy is measured on the corresponding test split. Each run
records its actual split and all epoch measurements. Included fixed split
files are copied into the data directory only when absent; conflicting splits
produce an error.

## Perturbation and grouping

`sigma` is the Gaussian standard deviation. GRASP uses Bernoulli probability
0.7. USP uses independent noise. CHROMP samples one Gaussian vector per group,
with independent draws across groups. Noise is applied to the final-layer
representation during both training and evaluation. At zero noise, all methods
use the common `CLEAN` setting.

The CHROMP configuration in `configs/chromp.json` is shared across datasets,
backbones, seeds, and noise levels:

| Parameter | Value |
| --- | ---: |
| Edge-conflict cap `tau_E` | 0.08 |
| Local conflict cap `tau_Q` | 0.35 |
| Nominal group-size cap `tau_M` | 0.60 |
| Initial scaffold cap | 0.70 |
| Candidate budget | 128 |
| Local score weight | 0.5 |
| Knee risk weight | 0.5 |

Independent-set coloring supplies the initial groups. Oversized groups are
split deterministically. Constrained merging produces a sequence of partitions,
and the structural knee selects a partition from that sequence. The effective
group-size cap is `min(0.95, max(tau_M, initial_max_group_ratio + 0.02))`.
CHROMP builds the partition from the graph topology once and reuses it
across backbones, training seeds, and noise levels.

All nine final partitions are included. For ogbn-arxiv, `prepare_groups.py`
starts from the included initial partition and completes merging and selection.
`--rebuild-coloring` recomputes its initial coloring.
To reconstruct a partition without replacing a supplied file:

```bash
python prepare_groups.py --dataset cora --output rebuilt_groups
```

Use `--groups rebuilt_groups` when training with that partition. The input
`<dataset>.npy` must be a one-dimensional integer array with one entry per
node in dataset order. Group IDs must run consecutively from zero.

## Main evaluation

The reconstruction score is the rectified cosine similarity of row-centered
released embeddings. Evaluation uses all ordered node pairs, including the
zero diagonal negatives. The eight-dataset evaluation uses the dense score
matrix; ogbn-arxiv uses exact blockwise evaluation with no pair sampling or
score quantization. Large graphs require additional memory for attack evaluation.

Each run stores raw AUC and `AUC_sep = max(AUC, 1 - AUC)`. Aggregation applies
this transformation per seed before averaging. Per-seed files use fractions;
summaries report percentages and sample standard deviations. A cell is
marked complete when all five seeds, 0–4, share one experiment configuration.

Each run stores its configuration in `launch.json` and per-epoch metrics in
`epochs.jsonl`. Use `summarize.py` to aggregate completed runs across seeds.
Keep `protocol_sha256`, `smoke` and `alpha` when exporting runs to CSV for aggregation.

Reference control measurements are in `reference/controls_per_seed.csv` after
[installing the archive](reference.md).

## Grouping controls

The launcher selects the frozen conservative or size-matched random partition
with `--variant conservative` or `--variant random`. On ogbn-arxiv, compare
`--variant initial` (33 groups) to the selected partition (32 groups) for
the same backbone, noise level and seed. The merged measurements are the
CHROMP rows of the corresponding main table.

```bash
python scripts/make_main_grid.py --output runs/uniform.csv
python scripts/make_main_grid.py --controls --output runs/controls.csv
python scripts/make_main_grid.py --initial --output runs/initial.csv
python scripts/make_main_grid.py --profile original --output runs/original.csv
python scripts/make_main_grid.py --profile original --controls --output runs/original_controls.csv
python scripts/make_main_grid.py --profile original --initial --output runs/original_initial.csv
```

Each CSV lists commands and starts no jobs. A full profile lists 1,170 main
runs, 640 grouping controls and 40 pre-merge runs. The grids describe the
complete comparisons. See the [reference data](reference.md) for
observations shared by both profiles. The commands in the CSVs write to
`runs/uniform` and `runs/original` respectively. Each uses GPU 0 by default.
Run the commands for a profile once, keeping the three grids together. To inspect
a partial run, use `summarize.py`. To compute paper comparisons from completed
grids, select the matching profile and run directory.

```bash
python summarize.py --input runs/uniform --output runs/uniform_summary.csv
python scripts/paper_results.py --study uniform --runs runs/uniform --output runs/my_uniform.json
python scripts/paper_results.py --study original --runs runs/original --output runs/my_original.json
python scripts/diagnostic_results.py --study merge --inputs runs --output runs/my_merge --plots
```

The last command uses both completed profiles to plot Figs. 4 and S3. These
commands never fill in missing observations from the reference archive.

## Additional experiments

Use the [study guide](studies.md) to regenerate stopping rules, merge
trajectories, parameter sensitivity, timing, GAP and the GCN sweep from graph
data. The [table and figure index](diagnostics.md) maps each study to the paper.
For the archived measurements, [install the reference files](reference.md)
and omit `--runs` and `--inputs`.

## Partition runtime and stability

For Table VI, compute the coloring once, time three runs from that coloring,
and rebuild after ten random relabelings of the nodes.

```bash
python prepare_groups.py --dataset cora --output rebuilt_groups --threads 1 --repeats 3 --permutations 10 --save-initial
```

In `rebuilt_groups/cora.json`, `post_coloring_seconds` covers size splitting,
constrained merging and knee selection. The ten permutations each start from
a fresh coloring. The program maps the groups back to the original node order
before computing the adjusted Rand index (ARI). The report includes the mean and minimum ARI,
and the mean and sample standard deviation of the structural contrast `J`.

Use `--groups rebuilt_groups/initial` to train without merging, or
`--groups rebuilt_groups` to train with the selected partition.
For ogbn-arxiv, the supplied initial partition has already been split.
Its timer measures merging and selection.

## Adaptive evaluations

Both paired studies use the original normalization settings, the same frozen
group assignments and sigma 1. Each study selects its own checkpoints.

At a fixed noise variance, `--alpha` sets the fraction shared by nodes in a
group. The remaining variance comes from independent noise. Full sharing
is the default. Setting `--alpha 0` runs USP.

```bash
python main.py --dataset cora --method CHROMP --alpha 0.75 --sigma 1.0 --adaptive --device 0 --output runs/adaptive_example
python scripts/make_main_grid.py --adaptive --output runs/adaptive_grid.csv
python scripts/summarize_adaptive.py --input runs/adaptive --output runs/my_adaptive.csv
python scripts/paper_results.py --study adaptive --runs runs/adaptive --output runs/my_adaptive.json
```

The first command runs one experiment. The second lists the 320 training
commands for Tables VII and S-IV. After running the listed commands, use
the third for a partial summary and the fourth for a complete comparison. A dataset mean covers both backbones and five seeds. The development
set consists of Cora, CiteSeer and Computer. The other five graphs form the
held-out set. A pooled mean appears once all runs in that set are present.

Each run evaluates signed correlation, PCA-whitened correlation and Pair-MLP
on one release. It fits Pair-MLP and chooses score directions on up to 50,000
balanced validation pairs, then reports AUC on up to 100,000 balanced test
pairs. Both endpoints belong to the corresponding node split. For CHROMP,
`known_groups` also reports correlation after subtracting group means when
the evaluator has the partition. The per-run scores are in `adaptive.json`.

### Independent replication for Table S-V

This study trains USP, GRASP and CHROMP with shared variance fractions
1, 0.75 and 0.50. Every dataset/backbone/seed block contains all five
methods. Keep the same device for every method in a block. One command
for the equal mixture and one for listing all 400 runs are shown below.

```bash
python main.py --dataset cora --backbone gcn --method CHROMP --alpha 0.5 --sigma 1 --seed 0 --device 0 --replication --output runs/replication_example
python scripts/make_main_grid.py --replication --output runs/replication_grid.csv
```

In each run, `replication.json` stores evaluation results on a single
release. The evaluator runs on CPU. As in Table VII, pair seeds are 260821
and 260822 for validation and test, respectively. Pair-MLP uses seed 260821
and is trained only on validation pairs. Scores are signed. Validation fixes
their direction even if test AUC falls below 0.5.

Whitening floors covariance eigenvalues at 0.00001 times the largest
eigenvalue. We also rotate the whitened components back (ZCA), use cosine
instead of correlation, and evaluate 20 coordinate sign draws with seed
20261217. For group centering we compare an estimate from the release,
an estimate supplied only the true number of groups, and the true partition.
The first estimate sets the count to one plus the rank with the largest
adjacent eigenvalue ratio among the first min(127, d // 2) ranks. Both
estimates use k-means++ with ten starts and random state 17.

After [installing the archive](reference.md), use the first command for the saved results. Run the
second only after completing all 400 jobs in your own run directory.

```bash
python scripts/paper_results.py --study replication
python scripts/paper_results.py --study replication --runs runs/replication --output runs/my_replication.json
```

The second command checks protocol IDs, matching split and pair hashes, and
all 80 complete blocks. It skips smoke runs and reads only `replication.json`.
Hardware, sparse reductions and eigensolver sign choices can affect a new
training run. The stored per-seed data reproduce the reported comparisons
without requiring bitwise-identical retraining.
