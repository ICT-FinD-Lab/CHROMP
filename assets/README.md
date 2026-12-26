# Partitions and splits

`groups/<dataset>.npy` contains an integer group ID for every node, in dataset
node order. Each of the nine datasets includes its selected CHROMP partition.
The eight smaller graphs also include `<dataset>_conservative.npy` and
`<dataset>_random.npy`. The random assignment preserves the sizes of the
selected groups. These are the fixed assignments from the control runs.

`ogbn-arxiv_initial.npy` stores the 33 groups just before merging.
`ogbn-arxiv.npy` stores the 32 groups after merging two of them. Use
`python prepare_groups.py --dataset ogbn-arxiv --output rebuilt_groups`
to reconstruct the latter from the former without changing either input.

`splits/` contains the fixed Amazon and Coauthor split indices. Each `.npz`
file has `train`, `valid`, and `test` arrays. The runner checks for conflicting
split files before copying them into the data directory.

`manifest.json` records SHA-256 checksums for these inputs, the experiment
configurations, the per-seed reference results, and the [diagnostic measurements](../results/diagnostics/README.md).
Compressed inputs are checked before decompression.

```bash
python scripts/verify_data.py
```
