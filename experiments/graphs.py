"""Load graph inputs, never paper scores. Edge indices here exclude loops."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch_geometric.utils import remove_self_loops, to_undirected

from data_utils import load_fixed_splits
from dataset import load_dataset
from diagnostics.selection import validate_group_partition

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT / 'configs' / (name + '.json')).read_text(encoding='utf-8'))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@dataclass
class Graph:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    edges: torch.Tensor
    group: torch.Tensor
    splits: list[dict[str, torch.Tensor]]

    @property
    def n(self):
        return len(self.y)

    @property
    def classes(self):
        return int(self.y.max()) + 1

    def split(self, seed=0):
        return self.splits[seed % len(self.splits)]


def load_graph(name, data_dir, seed=123, *, gap=False):
    seed_all(seed)
    folder = data_dir.resolve().as_posix() + '/'
    if gap and name in ('amazon-photo', 'coauthor-physics'):
        # GAP used raw PyG features. The main GNN loader applies NormalizeFeatures.
        from torch_geometric.datasets import Amazon, Coauthor
        source = (Amazon(root=folder + 'Amazon', name='Photo') if name == 'amazon-photo'
                  else Coauthor(root=folder + 'Coauthor', name='Physics'))
        item = source[0]
        x, y, edge = item.x, item.y, item.edge_index
    else:
        data = load_dataset(folder, name)
        x, y, edge = data.graph['node_feat'], data.label, data.graph['edge_index']
    n = len(y)
    edges = remove_self_loops(to_undirected(edge, num_nodes=n))[0]
    fixed = ROOT / 'assets/splits' / f'{name}_split.npz'
    if fixed.exists():
        with np.load(fixed, allow_pickle=False) as store:
            splits = [{k: torch.from_numpy(store[k]).long() for k in ('train', 'valid', 'test')}]
    elif name == 'wikics':
        splits = load_fixed_splits(folder, data, name)[:5]
    else:
        splits = [data.get_idx_split(train_prop=.6, valid_prop=.2)]
    for split in splits:
        ids = torch.cat(list(split.values()))
        if ids.min() < 0 or ids.max() >= n or ids.unique().numel() != len(ids):
            raise ValueError(f'Invalid train, validation or test indices for {name}')
    labels = np.load(ROOT / 'assets/groups' / f'{name}.npy', allow_pickle=False)
    group = validate_group_partition(torch.from_numpy(labels), n)
    return Graph(name, x.float(), y.long().flatten(), edges, group, splits)


def tiny_graph(name):
    """A sparse test fixture with within-split edges and non-edges."""
    generator = torch.Generator().manual_seed(73)
    idx = torch.arange(60)
    left = torch.cat([idx, idx[::3], idx[:7]])
    right = torch.cat([idx.roll(-1), (idx[::3] + 7) % len(idx), idx[:7] + 16])
    edges = to_undirected(torch.stack((left, right)), num_nodes=len(idx))
    split = dict(train=idx[:30], valid=idx[30:45], test=idx[45:])
    return Graph(name, torch.randn(len(idx), 12, generator=generator),
                 idx % 3, edges, idx % 5, [split])
