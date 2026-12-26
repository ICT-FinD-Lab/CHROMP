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

`manifest.json` records SHA-256 checksums for 26 group arrays, four split
files and six experiment configurations. These include the GCN sweep,
sensitivity grid and random merge seeds. Check the local inputs with

```bash
python scripts/verify_data.py
```

The [separate results package](../docs/reference.md) has its own
[manifest](reference.json). The verifier also checks these 24 files when
installed. Use `--reference` to require them. Training needs only the
supplied inputs and graph data from the dataset providers.
