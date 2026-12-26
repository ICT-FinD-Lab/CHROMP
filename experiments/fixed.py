"""Fixed-embedding stopping, random merging and sensitivity experiments."""
from collections import defaultdict
from itertools import product

import numpy as np
import torch

from coloring.metrics import CachedPartitionEvaluator
from diagnostics.reference import BACKBONES, DEV, SIGMAS
from diagnostics.selection import correlation_pair_scores, sample_balanced_validation_pairs
from model import get_noise
from .encoders import accuracy, clean
from .graphs import ROOT, digest
from .partitions import candidates, full_path, random_paths, rates


def paired_auc(features, pairs):
    """The sampler returns equally many positives and negatives, positives first."""
    positive, negative = correlation_pair_scores(features, pairs).relu().chunk(2)
    negative = negative.sort().values
    low = torch.searchsorted(negative, positive)
    high = torch.searchsorted(negative, positive, right=True)
    return (low + high).sum().double() / (2 * len(positive) * len(negative))


@torch.inference_mode()
def evaluate(reference, group, pairs, sigma, seed):
    torch.manual_seed(seed)
    x = reference.x
    noise = get_noise(x, sigma=sigma, group=group, k=1.5, p=.7)
    noisy = x + noise
    logits = noisy @ reference.weight.T + reference.bias
    acc = accuracy(logits, reference.y, reference.valid)
    return dict(sigma=sigma, seed=seed, raw_auc=float(paired_auc(noisy, pairs)),
                validation_acc=float(acc))


def fixed(graph, device, smoke=False):
    rows = defaultdict(list)
    meta, path, coloring = full_path(graph, smoke=smoke)
    rows['merge_path.csv'] = meta
    pairs, labels = sample_balanced_validation_pairs(
        graph.edges, torch.arange(graph.n), graph.n, 50_000, 20260818)
    if not labels[:len(labels)//2].all() or labels[len(labels)//2:].any():
        raise ValueError('Expected balanced pairs with positives first')
    pairs = pairs.to(device)
    development = graph.name in DEV
    if development:
        settings, choices, unique = candidates(graph, coloring)
        if graph.name == DEV[0]:
            rows['settings.csv'] = settings
        choices['grasp'] = None
        if smoke:
            matched = graph.group.flip(0)
        else:
            arr = np.load(ROOT / 'assets/groups' / f'{graph.name}_random.npy', allow_pickle=False)
            matched = torch.from_numpy(arr).long()
        choices['matched'] = matched
        stats = CachedPartitionEvaluator(graph.edges, graph.n).evaluate(matched)
        rows['matched_groups.csv'].append(dict(dataset=graph.name,
                                              r_edge=stats['edge_conflict_ratio'],
                                              r_nonedge=stats['nonedge_share_ratio']))
        random = list(random_paths(graph, path[0].group, smoke))
        rows['random_paths.csv'] = [row for row, _ in random]

    for backbone in BACKBONES:
        ref = clean(graph, backbone, device, smoke)
        cache = {}

        def scores(group, fresh=False):
            key = (digest(group) if group is not None else 'grasp', fresh)
            if key not in cache:
                assignment = None if group is None else group.to(device)
                seeds = range(1000, 1050) if fresh else range(5)
                grid = product((1.,) if smoke else SIGMAS, seeds[:2] if smoke else seeds)
                cache[key] = [evaluate(ref, assignment, pairs, s, h) for s, h in grid]
            return cache[key]

        for state, point in zip(path, meta, strict=True):
            key = dict(dataset=graph.name, backbone=backbone, step=state.step)
            rows['trajectory.csv.gz'].extend(dict(**key, **row) for row in scores(state.group))
            if point['feasible']:
                rows['stopping.csv.gz'].extend(dict(**key, **row)
                                               for row in scores(state.group, fresh=True))

        if development:
            for label, group in choices.items():
                rows['development.csv'].extend(dict(dataset=graph.name, setting=label,
                                                    backbone=backbone, **row) for row in scores(group))
            # Identical partitions reuse scores but each draw keeps its full weight.
            for draw, group in random:
                rows['random_scores.csv.gz'].extend(dict(dataset=graph.name, draw=draw['draw'],
                                                        backbone=backbone, **row) for row in scores(group))
            if backbone == 'gcn':
                for index, state in enumerate(unique):
                    for row in scores(state.group):
                        if row['sigma'] in (1., 2.) and row['seed'] < 3:
                            rows['structure.csv'].append(dict(
                                dataset=graph.name, partition=index, **rates(state),
                                sigma=row['sigma'], seed=row['seed'], raw_auc=row['raw_auc']))
    return dict(rows)
