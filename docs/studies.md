# Generate new study measurements

Use the [training environment](../README.md#quick-start) and run commands
from the repository root. All four studies use graph data and the bundled
inputs. None of them reads scores from the [reference archive](reference.md).

## Plan and test a study

```bash
python -m experiments fixed --dry-run
python -m experiments fixed --smoke
python -m experiments timing --smoke
python -m experiments gap --smoke
python -m experiments tradeoff --smoke
```

`--dry-run` prints a JSON plan using only the Python standard library.
`--smoke` uses a synthetic graph on CPU, short schedules and separate output
directories such as `runs/fixed-smoke`. The exporters reject smoke results.
With neither option, each command runs **all matching jobs**.

| Command | Full jobs | Unit of work |
| --- | ---: | --- |
| `fixed` | 8 | One graph with two clean encoders and all noise draws |
| `timing` | 8 | One graph with repeated timings and relabelings |
| `gap` | 47 | One graph, cohort and seed, including all methods and noise scales for that block |
| `tradeoff` | 201 | One graph and noise scale with five consecutive GCN runs |

Use `--dataset` to restrict a plan, `--data-dir` for a local graph cache and
`--device 0` for GPU 0. The default is CPU. Use a fresh output directory per
study. To add jobs or continue an interrupted study, repeat the command with
`--resume`. For example, the second command below checks the completed Cora
job and runs the remaining seven graphs.

```bash
python -m experiments fixed --dataset cora --device 0 --output runs/fixed
python -m experiments fixed --device 0 --output runs/fixed --resume
```

Each completed job has its own subdirectory, CSV files and `complete.json`.
A resumed run checks the study, device, PyTorch version, source, bundled
inputs, graph cache location and output checksums. Keep the cached datasets
unchanged. An interrupted job restarts at its beginning. If inputs or
settings change, choose a new output directory. Use the same environment
throughout a study.

## Fixed embeddings

The preceding commands regenerate the eight fixed-embedding jobs. Each
graph supplies a GCN and a GAT encoder trained without noise at seed 123
under the original normalization profile. The selected embeddings and the
classifier stay fixed while the grouping or noise changes. This isolates
the effect of a partition on a given representation. The [main comparison](experiments.md)
trains each method with noise.

- Use the feasible prefix for all 13 stopping rules. At each feasible step
  evaluate 50 fresh draws per backbone and scale. The separate five-draw
  trajectory extends to one group for visualization only.
- On Cora, CiteSeer and Computer, reconstruct the [sensitivity grid](../configs/sensitivity.json),
  keep the eight reporting settings, and deduplicate the 30 candidates by
  partition for Fig. 6. Include the size-matched random control and GRASP.
- Generate 100 random feasible paths per development graph with the
  [recorded seeds](../configs/merge_seeds.json). Count each draw even when
  two paths select the same partition.

```bash
python scripts/diagnostic_results.py --study stopping --inputs runs/fixed --output runs/my_stopping --plots
python scripts/diagnostic_results.py --study development --inputs runs/fixed --output runs/my_development --plots
```

## Timing and stability

The timing study uses one CPU thread. Each graph has three trials after
coloring, three trials including coloring and ten random node relabelings.
Wall times depend on the machine. Compare the two clocks separately.

```bash
python -m experiments timing --output runs/timing
python scripts/diagnostic_results.py --study timing --inputs runs/timing --output runs/my_timing
```

## GAP

The two-hop implementation uses the raw input features on Photo and Physics.
The four cohorts serve different purposes. Filter with `--cohort` and
`--seed` to run one block, or omit both to run all four cohorts.

| Cohort | Seeds | Measurement |
| --- | --- | --- |
| `validation` | 13, 17 | Compare three placements on Photo validation nodes |
| `release` | 101–105 | Perturb the input to the classifier, Fig. 8 |
| `aggregation` | 0–4 | Perturb the two neighbor sums, Fig. 9 |
| `readouts` | 1101–1105 | Separate CHROMP series with dataset-specific classifiers, Fig. S1 |

The validation comparison uses induced validation pairs. The exporter reports
the eligible placement with the lowest validation AUC_sep, if any. The two
matched studies retain the placements specified in the paper even if the
winner on a new machine differs. They use one clean encoder per block and
match the three methods on a common split. The readout study starts directly
from the input features, fits a clean classifier and uses ridge classification
on Photo, a refitted head on Physics and probability propagation on WikiCS
at positive noise. The comparison measures empirical reconstruction and
classification performance. It does not establish a differential privacy guarantee.

```bash
python -m experiments gap --cohort validation --device 0 --output runs/gap
python -m experiments gap --device 0 --output runs/gap --resume
python scripts/diagnostic_results.py --study gap --inputs runs/gap --output runs/my_gap --plots
```

## GCN sweep

Fig. 7 uses a [separate training grid](../configs/gcn_sweep.json) with no
layer or batch normalization. Each noise scale starts its own random stream
and contributes five consecutive runs. The full sweep trains 1,005 models.
Use the first command to inspect one point without training.

```bash
python -m experiments tradeoff --dataset cora --sigma 1 --dry-run
python -m experiments tradeoff --device 0 --output runs/tradeoff
python scripts/diagnostic_results.py --study tradeoff --inputs runs/tradeoff --output runs/my_tradeoff --plots
```

## Interpreting new results

The [index](diagnostics.md) specifies observation counts, units and the
distinction between raw AUC and AUC_sep. Use `--inputs` for new diagnostic
measurements and `--runs` for [new training runs](experiments.md#grouping-controls).
Both require complete studies. Omit `--plots` for CSV output alone.

Seeds control the draws within a given implementation and environment.
CPU and CUDA random streams can differ at the same seed. Device type,
library versions and numerical reductions can also change the checkpoint
selected during training. For exact checks of the paper's arithmetic, use the
[archived measurements](reference.md). Historical baseline curves in Figs. 7
and S1 are available in the [GRASP paper](https://doi.org/10.1145/3711896.3736992).
