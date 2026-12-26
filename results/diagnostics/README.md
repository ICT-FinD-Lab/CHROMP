# Diagnostic measurements

These files contain the measurements behind the additional CHROMP comparisons.
The exporter recomputes the tables, confidence interval and plot coordinates from
the records below. It never trains a model or downloads a graph. Start at the
repository root with Python 3.11 or later.

```bash
python scripts/verify_data.py
python scripts/diagnostic_results.py --output runs/diagnostics
```

Choose a new output directory on each run. Use `--study` to isolate one row
of the index. Without `--output`, the script prints a summary only. For
vector plots, install Matplotlib in a separate environment using the
[offline instructions](../../README.md#check-results-offline), then run
`python scripts/diagnostic_results.py --plots --output runs/figures`.
We tested plotting with Matplotlib 3.7.2 and 3.11.1.

| Study | Paper | Exported CSVs |
|---|---|---|
| `stopping` | Table S-VI, Fig. S2 | `table_S_VI`, `stopping_by_graph`, `stopping_ci`, `figure_S2` |
| `development` | Tables V and S-III, Figs. 5–6 | `table_V`, `components_by_graph`, `table_S_III`, `figure_5`, `figure_6`, `structure_fits` |
| `gap` | Figs. 8–9, new series of Fig. S1 | `gap_validation`, `figure_8`, `figure_9`, `gap_effects`, `figure_S1_chromp` |
| `tradeoff` | New series of Fig. 7 | `figure_7_chromp` |
| `timing` | Tables VI and S-XI | `table_VI`, `table_S_XI` |
| `merge` | Figs. 4 and S3 | `figure_4`, `figure_S3` |

The CSV exports retain precision. Columns ending in `_pct` are percentages,
`_pp` denotes percentage points, and time is in seconds. In the **input**
files, accuracies, AUC and sharing rates are fractions. Each attack score
becomes `max(raw_auc, 1 - raw_auc)` **before** averaging when reporting
AUC_sep. Fig. 7 uses raw AUC. The scripts read `.csv.gz` files directly.
Their compressed bytes are covered by the [manifest](../../assets/manifest.json).

## Stopping and merge trajectories

- [merge_path.csv](merge_path.csv) lists all 278 partitions across eight graphs.
  Step 0 is the initial partition. The 118 rows with `feasible=1` include step 0
  and end at the last feasible step T on each graph. Later steps continue to
  one group solely to show the trajectory. The exporter selects steps using
  the structural columns alone.
- [stopping.csv.gz](stopping.csv.gz) holds 47,200 evaluations for Table S-VI.
  Each feasible step has two backbones, four noise scales (0.5, 1, 1.5, 2)
  and 50 fresh noise seeds (1000–1049). The balanced pairs are fixed.
- [trajectory.csv.gz](trajectory.csv.gz) holds 11,120 evaluations for Fig. S2
  and the path-based rows of Table V. All 278 steps use the same two backbones
  and four scales, with five draws (0–4). These draws are separate from Table S-VI.

Here `r_edge` and `r_nonedge` are the fractions of edges and non-edges
whose endpoints share noise. The structural contrast J is their difference
(non-edge minus edge). Normalize edge sharing by its value at T, and non-edge
gain since step 0 by the gain at T. For a knee of weight rho, maximize
normalized gain minus rho times normalized edge sharing. Ties go to the
earliest step. The uniform rule averages every feasible step within a graph,
so its exported `step` is empty. The table weights the eight graphs equally.

For the default knee (rho = 0.5), retained gain is 95.15%. Maximizing J
retains 54.80%. Both the default knee and the endpoint round to 62.02% AUC_sep.
The 95% paired interval for endpoint minus knee is [−0.024, 0.023] percentage
points. Each observation is the mean difference for one noise seed across
all 64 graph/backbone/scale settings. This interval describes variation over
noise draws with the graph data, reference embeddings and classifiers fixed.

## Development graphs

Cora, CiteSeer and Computer use 10,556, 9,104 and 50,000 balanced pairs,
respectively, for the five-draw comparison. Accuracy refers to validation
nodes. These scores should not be pooled with the [main training runs](../README.md).

| Input | Observations and use |
|---|---|
| [settings.csv](settings.csv) and [development.csv](development.csv) | Eight configurations, GRASP and a size-matched random control. Each has 120 scores (three graphs, two backbones, four scales and five draws). Table S-III takes the maximum over five-draw cell means. Fig. 5 varies one parameter at a time around the conservative setting and includes a joint comparison. |
| [matched_groups.csv](matched_groups.csv) | Structural rates for the size-matched random control in Table V. The GRASP rates are theoretical, both equal to 0.7 squared. |
| [random_paths.csv](random_paths.csv) and [random_scores.csv.gz](random_scores.csv.gz) | 100 random feasible merge paths per graph, 40 evaluations per path. Join on `dataset,draw`. Retain all 300 draws even when two draws reach the same partition. Partition numbers are local to a graph. |
| [structure.csv](structure.csv) | Fig. 6 uses six, seven and eight distinct partitions on Cora, CiteSeer and Computer. Each has three draws on fixed GCN embeddings at each of two noise scales. The exporter computes Spearman correlations for raw AUC and least-squares lines for both metrics. |

For the step comparisons, the original normalization settings apply to
clean reference encoders (seed 123). The training budgets are 500 epochs on
Cora, CiteSeer and WikiCS, 1,000 on Physics, 1,500 on PubMed and Photo, and
3,000 on Computer and CS. The archived scores support aggregate checks
without redistributing embeddings or model checkpoints.

## GAP and the GCN sweep

[gap_validation.csv](gap_validation.csv) holds 42 validation measurements
on Photo (seeds 13, 17). Among three placements, retain those improving mean
AUC_sep over GAP+GRASP by at least 0.5 points and losing at most two accuracy
points from the clean model at the same placement. Select the lowest eligible
AUC_sep. The selected placement perturbs the classifier input.

[gap.csv](gap.csv) contains two separate sets of 225 runs on Photo, Physics
and WikiCS. Each compares GAP, GAP+GRASP and GAP+CHROMP at five scales, including
zero. Match encoders within each placement, graph, scale and seed. The
`encoder_sha256` column is a digest for checking that match. Use only nonzero
scales when averaging changes across the 12 graph/scale cells.

| Placement | Seeds | CHROMP minus GRASP on GAP, AUC_sep | Accuracy |
|---|---|---:|---:|
| Classifier input (Fig. 8) | 101–105 | −6.10 pp | −0.07 pp |
| Two aggregations (Fig. 9) | 0–4 | −0.25 pp | +0.53 pp |

[gap_readouts.csv](gap_readouts.csv) contains the separate 75 GAP+CHROMP
runs for Fig. S1 (seeds 1101–1105). The readouts are ridge classification on
Photo, a refitted linear head at positive noise on Physics and probability
propagation on WikiCS. These measurements do not enter Figs. 8–9.

[gcn_sweep.csv](gcn_sweep.csv) contains 1,005 GCN runs without layer or
batch normalization. Each point in the CHROMP series of Fig. 7 averages five
runs at a given scale. There are 42 points on Cora, 36 on CiteSeer, 42 on
PubMed, 39 on Computer and 42 on CS. The separate historical baselines in
Figs. 7 and S1 are from the [GRASP paper](https://doi.org/10.1145/3711896.3736992).
The generated plots include only the new measurements for those two figures.
See [attribution and reuse](../../NOTICE.md).

## Timing, stability and first merge

Table VI uses three [post-coloring measurements](post_coloring.csv) and ten
[node relabelings](permutations.csv) per graph. Table S-XI reports a separate
[CPU benchmark](end_to_end.csv), also with three trials per graph, including
coloring. Its total excludes file I/O and training. These are measurements
from different environments. See [experiment settings](../../docs/experiments.md#partition-runtime-and-stability)
to measure the current implementation on another machine.

Figs. 4 and S3 reuse the [main and pre-merge files](../README.md) for
ogbn-arxiv. The exporter first subtracts the pre-merge score from the selected
score for each matched seed. Error bars are the sample standard deviation of
those five differences.
