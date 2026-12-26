# CHROMP

*Coloring-based Graph Reconstruction Defense with Organized Merging of Perturbation*

[中文说明](docs/README_CN.md) · [Training](#quick-start) · [Experiments](docs/experiments.md) · [Reference results](#reference-results) · [Sources and reuse](NOTICE.md)

CHROMP groups nonadjacent nodes by graph coloring, then merges groups under
size and edge-conflict constraints. Sharing a Gaussian perturbation within
each group reduces the extent to which node embedding similarities reveal edges.

The repository contains the implementation, training configurations, splits
and group assignments. The [reference archive](https://github.com/ICT-FinD-Lab/CHROMP/releases/download/v1.0.0/CHROMP-reference-v1.zip)
is optional. You can train and evaluate every study below without installing it.

## Quick start

Use Python 3.11 and run all commands from the repository root. The training
environment pins older packages, some with known advisories. Review the
[pins](requirements.txt), use an isolated environment and load only trusted
datasets and checkpoints. To check the reported numbers with the Python
standard library alone, skip to [reference results](#reference-results).

```bash
git clone https://github.com/ICT-FinD-Lab/CHROMP.git
cd CHROMP
python -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

For CPU training and tests, run

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
```

For CUDA 12.4, use a fresh environment with the matching wheels.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

### Run a CPU check

The first command checks the supplied inputs. The second runs two epochs
on Cora, downloading the dataset to `data/` on first use. The third runs a
small synthetic example of the stopping study without a dataset download.

```bash
python scripts/verify_data.py
python main.py --dataset cora --method CHROMP --device cpu --smoke
python -m experiments fixed --smoke
```

### Train a model

Train CHROMP and GRASP under the same settings on GPU 0. Use `--device cpu`
for CPU training, `--data-dir PATH` for an existing data directory and
`--dry-run` to inspect a command without training.

```bash
python main.py --dataset cora --backbone gcn --method CHROMP --sigma 1 --seed 0 --device 0 --output runs/uniform
python main.py --dataset cora --backbone gcn --method GRASP --sigma 1 --seed 0 --device 0 --output runs/uniform
python summarize.py --input runs/uniform --output runs/summary.csv
```

The default profile applies layer normalization at every GCN or GAT layer.
Use `--profile original` for the earlier per-backbone settings. The main
comparison covers nine datasets, two backbones, five seeds and four nonzero
noise scales. Use `--method USP` for independent noise and `--method CLEAN
--sigma 0` for the common clean baseline.

## Reproduce the experiments

| Study | Entry point | Guide |
| --- | --- | --- |
| Main comparison, grouping controls and first merge | `python scripts/make_main_grid.py --output main_grid.csv` | [Training grids and aggregation](docs/experiments.md#grouping-controls) |
| Adaptive evaluation and independent replication | `python main.py` with `--adaptive` or `--replication` | [Paired evaluations](docs/experiments.md#adaptive-evaluations) |
| Stopping, trajectories, random merging and sensitivity | `python -m experiments fixed` | [Fixed embeddings](docs/studies.md#fixed-embeddings) |
| Partition construction and node relabeling | `python -m experiments timing` | [CPU timings](docs/studies.md#timing-and-stability) |
| GAP validation, matched comparisons and readouts | `python -m experiments gap` | [GAP](docs/studies.md#gap) |
| GCN noise sweep | `python -m experiments tradeoff` | [Figure 7](docs/studies.md#gcn-sweep) |

The grid script **lists commands**. The four `python -m experiments` commands
**run full studies** by default. Add `--dry-run` to inspect their jobs or
`--smoke` to test each on synthetic data. [The study guide](docs/studies.md)
explains how to run a subset, resume work and export new measurements.
The [code guide](docs/code.md) maps the entry points to their modules.

## Reference results

Install the [separate archive](https://github.com/ICT-FinD-Lab/CHROMP/releases/download/v1.0.0/CHROMP-reference-v1.zip)
once to recompute the published comparisons without training, graph downloads
or a GPU. A local copy also works with `python scripts/fetch_results.py
--archive CHROMP-reference-v1.zip`. The installer verifies the archive and
all 24 files against [their checksums](assets/reference.json).

```bash
python scripts/fetch_results.py
python scripts/verify_data.py --reference
python scripts/paper_results.py --output runs/comparisons.json
python scripts/diagnostic_results.py --output runs/diagnostics
```

The last two commands work offline after installation. Choose new output paths.
The [measurement guide](docs/reference.md) explains the study populations and
units. Relative to GRASP, CHROMP lowers mean AUC_sep by 8.53 percentage points
across the eight smaller graphs and 12.28 points on ogbn-arxiv. The original
normalization settings give 8.02 and 11.29 points, respectively.

To render the nine figures, use an environment with Matplotlib.

```bash
python -m pip install "matplotlib>=3.7"
python scripts/diagnostic_results.py --output runs/figures --plots
```

See the [table and figure index](docs/diagnostics.md) for the exported series.
Figs. 7 and S1 include the CHROMP measurements only. For the historical
baseline curves, see the [GRASP paper](https://doi.org/10.1145/3711896.3736992).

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
