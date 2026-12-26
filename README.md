# CHROMP

*Coloring-based Graph Reconstruction Defense with Organized Merging of Perturbation*

[中文说明](docs/README_CN.md) · [Check the results](#check-results-offline) · [Training](#quick-start) · [Experiments](docs/experiments.md) · [Attribution](NOTICE.md)

**CHROMP** protects graph structure against reconstruction from node embedding similarities.
It colors the graph to group nonadjacent nodes, then merges groups under size and
edge-conflict constraints. Nodes in each group share a Gaussian noise vector.

## Check results offline

From the repository root, run the following with Python 3.11 or later.
These checks use only the standard library and the measurements in this checkout.
No graph downloads, training or GPU are needed.

```bash
python scripts/verify_data.py
python scripts/paper_results.py
python scripts/diagnostic_results.py --output runs/diagnostics
```

The last command writes tables and plot coordinates to a **new** directory.
For the 13 stopping rules alone, run `python scripts/diagnostic_results.py --study stopping`.
For the nine vector plots, install Matplotlib in a separate environment.
The plot exporter needs no training packages.

```bash
python -m pip install "matplotlib>=3.7"
python scripts/diagnostic_results.py --output runs/figures --plots
```

See the [table and figure index](results/diagnostics/README.md) for inputs and units.
Fig. 7 and Fig. S1 include only the new measurements here. The historical baseline
curves are not redistributed. See [sources and reuse](NOTICE.md) for scope.

To train a model, start with the [two-epoch CPU check](#run-a-cpu-check).

## Quick start

The installation below is for model training and the full test suite.
The pinned training dependencies include older versions with known security
advisories. Review the pins before installing them, use an isolated environment
and only load trusted datasets and checkpoints. For the reported numbers
and plots, use the [offline commands](#check-results-offline) above.

### Install dependencies

Use Python 3.11. Clone the repository and run all commands from its root.

```bash
git clone https://github.com/ICT-FinD-Lab/CHROMP.git
cd CHROMP
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`.

For a CPU environment, including the quick check and tests:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
```

For GPU experiments with CUDA 12.4, use these commands in a fresh environment:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

### Run a CPU check

Verify the supplied inputs and run two epochs of training and evaluation on Cora:

```bash
python scripts/verify_data.py
python main.py --dataset cora --method CHROMP --device cpu --smoke
```

## Reproduce the experiments

### Check the paper numbers without training

Use `--output` for a full-precision JSON report. Choose an unused output filename.

```bash
python scripts/paper_results.py --output results/my_comparisons.json
```

| Study | Command | Result to check |
| --- | --- | --- |
| Tables III–IV and Fig. 4 | `python scripts/paper_results.py --study uniform` | CHROMP lowers mean AUC_sep by 8.53 pp on eight graphs and 12.28 pp on ogbn-arxiv vs. GRASP |
| Original settings, Tables S-VII–S-IX and Fig. S3 | `python scripts/paper_results.py --study original` | Corresponding reductions of 8.02 and 11.29 pp |
| Tables VII and S-IV | `python scripts/paper_results.py --study adaptive` | 320 runs, whitening AUC falls by 25.15 pp from full to half sharing |
| Table S-V | `python scripts/paper_results.py --study replication` | 400 separate runs including USP, whitening AUC falls by 24.61 pp |

All differences use the underlying observations before rounding. The
[reference files](results/README.md) give the units, overlaps and comparison groups.
The [diagnostic studies](results/diagnostics/README.md) cover ablations, stopping,
parameter sensitivity, GAP, inference from embeddings and partition construction.

### Cora

```bash
python main.py --dataset cora --backbone gcn --method USP --sigma 1.0 --seed 0 --device 0
python main.py --dataset cora --backbone gcn --method GRASP --sigma 1.0 --seed 0 --device 0
python main.py --dataset cora --backbone gcn --method CHROMP --sigma 1.0 --seed 0 --device 0
```

The same commands support `citeseer`, `pubmed`, `amazon-computer`, `amazon-photo`, `coauthor-cs`,
`coauthor-physics`, and `wikics`. Use `--backbone gat` for GAT.
Datasets are downloaded to `data/`; use `--data-dir PATH` to reuse existing data.

### ogbn-arxiv

The selected and pre-merge partitions are included. Use `--variant initial`
to run the pre-merge control.

```bash
python main.py --dataset ogbn-arxiv --backbone gcn --method GRASP --sigma 1.0 --seed 0 --device 0
python main.py --dataset ogbn-arxiv --backbone gcn --method CHROMP --sigma 1.0 --seed 0 --device 0
python main.py --dataset ogbn-arxiv --backbone gcn --method CHROMP --variant initial --sigma 1.0 --seed 0 --device 0
```

### Main table

The default profile applies layer normalization at every GCN or GAT layer.
Use `--profile original` for the earlier per-backbone settings. The paired
studies (`--adaptive`, `--replication`) always use the original settings.
The main comparison uses seeds 0–4 and noise standard deviations 0.5, 1.0, 1.5,
and 2.0. Use `--method CLEAN --sigma 0` for the zero-noise baseline. See
[experiment settings](docs/experiments.md) for the data splits and evaluation protocol.

```bash
# List the training commands for the full comparison.
python scripts/make_main_grid.py --output main_grid.csv
# Summarize the supplied per-seed results.
python summarize.py --input results/main_table_per_seed.csv --output results/reference_summary.csv
```

Each training run writes its log, checkpoint, and metrics to `runs/`. Use separate
`--output` roots for different normalization profiles. To summarize one profile,
use `python summarize.py --input runs --output results/my_summary.csv`.
See [reference results](results/README.md) for the main comparison and controls.

To reproduce the [partition study](docs/experiments.md#partition-runtime-and-stability) or
[adaptive evaluations](docs/experiments.md#adaptive-evaluations), see the experiment settings.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`main.py`](main.py), [`train.py`](train.py) | Experiment launcher and training loop |
| [`coloring/`](coloring/), [`model.py`](model.py) | Build CHROMP groups and apply noise to node embeddings |
| [`configs/`](configs/), [`assets/`](assets/) | Experiment settings, partitions, and data splits |
| [`scripts/`](scripts/), [`tests/`](tests/) | Experiment commands, input verification, and tests |
| [`results/`](results/), [`summarize.py`](summarize.py) | Per-seed reference results and summary tool |

See [the code guide](docs/code.md) for module details and the files produced by each run.

## GRASP citation

```bibtex
@inproceedings{guo2025grasp,
  author    = {Guo, Zhiyu and Liu, Yang and Ao, Xiang and He, Qing},
  title     = {{GRASP}: Differentially Private Graph Reconstruction Defense with Structured Perturbation},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  year      = {2025},
  pages     = {767--777},
  doi       = {10.1145/3711896.3736992}
}
```

## Acknowledgements

CHROMP builds on [GRASP (Guo et al., KDD 2025)](https://doi.org/10.1145/3711896.3736992)
and its [original implementation](https://github.com/ZhiyuZone/GRASP). The code
uses [PyTorch](https://pytorch.org/), [PyTorch Geometric](https://pyg.org/),
[OGB](https://ogb.stanford.edu/), and [NetworkX](https://networkx.org/).
The training logger and parts of the data utilities adapt [OGB](https://github.com/snap-stanford/ogb).
See [attribution and reuse](NOTICE.md) for third-party notices. This version has no repository-wide license.
