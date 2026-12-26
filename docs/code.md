# Code structure

All paths below are relative to the repository root directory.

| Component | Implementation |
| --- | --- |
| Experiment entry point | `main.py` |
| Dataset/backbone settings | `configs/main_table.json`, `configs/original_main_table.json` |
| CHROMP grouping parameters | `configs/chromp.json` |
| GNN and noise injection | `model.py` |
| Data loading and splits | `dataset.py`, `data_utils.py` |
| Training and checkpoints | `train.py`, `logger.py` |
| Initial coloring and group splitting | `coloring/initialization.py` |
| Constrained merging and knee selection | `coloring/merging.py` |
| Partition statistics | `coloring/metrics.py` |
| Similarity-based reconstruction | `GraphAttacker.py` |
| Exact blockwise AUC | `exact_auc.py` |
| Run logging and evaluation dispatch | `scripts/run_entry.py` |
| Validation pairs, embedding diagnostics, and checkpoint export | `diagnostics/` |
| Independent Table S-V evaluation | `diagnostics/replication.py` |
| [Additional studies](studies.md) and resumable outputs | `experiments/__main__.py`, `experiments/protocol.py` |
| Clean encoders, GCN sweep and graph inputs | `experiments/encoders.py`, `experiments/graphs.py` |
| Merge trajectories, ablations and timing | `experiments/partitions.py`, `experiments/fixed.py` |
| GAP comparisons and readouts | `experiments/gap.py`, `experiments/readouts.py` |
| [Optional measurements](reference.md) | `scripts/fetch_results.py`, `assets/reference.json` |
| Table and figure export | [Table and figure index](diagnostics.md), `scripts/diagnostic_results.py`, `scripts/plot_diagnostics.py` |
| Result aggregation | `summarize.py`, `scripts/summarize_adaptive.py`, `scripts/paper_results.py` |

Start a main or adaptive run with `python main.py` from the repository root. It loads the configuration,
prepares the partition path and output directory, and dispatches the training
loop in `train.py`.

These runs write the following files.

```text
launch.json          Resolved configuration and code/input hashes
train.log            Training output
epochs.jsonl         Per-epoch metrics
actual_split.npz     Training, validation, and test indices
models/              Selected checkpoint
result.json          All-pairs metrics and selected epoch (main comparison)
adaptive.json        Validation-oriented scores and pair counts (adaptive runs)
replication.json     Table S-V scores, pair digests and 20 sign trials (replication runs)
exit.json            Process exit status
```

The four `python -m experiments` studies write `study.json` at the output
root and one folder per [completed job](studies.md#plan-and-test-a-study).
The manifest in `assets/manifest.json` covers the bundled partitions,
splits and configurations. The separate `assets/reference.json` lists the
optional reference ZIP and each measurement file.

Run the training and synthetic tests directly. Checks that require archived
measurements are skipped in a checkout without the archive. To include every
test, install the archive first as shown below.

```bash
python scripts/fetch_results.py
python scripts/verify_data.py --reference
python -m unittest discover -s tests -v
```
