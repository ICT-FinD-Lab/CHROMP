"""Regenerate the merge paths, parameter grid, random controls and timings."""
from time import perf_counter

import torch

from coloring.merging import (PathState, _merged_dense, generate_soft_path,
                              select_structural_knee)
from coloring.metrics import CachedPartitionEvaluator
from prepare_groups import construct, permutation_study, recolor

from .graphs import config, digest


def rates(state):
    return dict(r_edge=state.metrics['edge_conflict_ratio'],
                r_nonedge=state.metrics['nonedge_share_ratio'])


def extend_path(graph, states, cfg):
    """Only the plotting extension drops feasibility constraints. Never fit a knee here."""
    evaluator = CachedPartitionEvaluator(graph.edges, graph.n)
    group = states[-1].group
    path = list(states)
    while int(group.max()) > 0:
        size, cross, cost = evaluator.pair_matrices(group)
        i, j = torch.triu_indices(len(size), len(size), offset=1)
        edges = cross[i, j]
        scores = (size[i] * size[j] - edges) / (1 + edges + cfg['lambda_local'] * cost[i, j])
        # Same ordering as the feasible prefix, descending (score, left, right).
        k = len(scores) - 1 - int(scores.flip(0).argmax())
        pair = int(i[k]), int(j[k])
        group = _merged_dense(group, *pair)
        path.append(PathState(len(path), group, evaluator.evaluate(group), pair, float(scores[k])))
    return path


def full_path(graph, *, smoke=False):
    cfg = config('chromp')
    coloring = recolor(graph.edges, graph.n)
    states, knee = construct(graph.edges, graph.n, coloring, cfg)
    if not smoke and not torch.equal(states[knee['selected_index']].group, graph.group):
        raise ValueError(f'{graph.name}: reconstructed partition differs from the training input')
    cap = min(.95, max(cfg['tau_M'], states[0].metrics['max_group_ratio'] + .02))
    path = extend_path(graph, states, cfg)
    rows = [dict(dataset=graph.name, step=s.step, groups=s.metrics['num_colors'],
                 feasible=int(s.step < len(states)), **rates(s), q95=s.metrics['local_conflict_p95'],
                 max_share=s.metrics['max_group_ratio'], size_cap=cap) for s in path]
    return rows, path, coloring


def candidates(graph, coloring):
    """Form all 30 candidates before deduplicating partitions for Figure 6."""
    grid = config('sensitivity')
    unique, reported = {}, {}
    settings = []
    for label, values in grid['grid'].items():
        cfg = dict(zip(grid['parameters'], values, strict=True))
        path, knee = construct(graph.edges, graph.n, coloring, cfg)
        state = path[knee['selected_index']]
        unique[digest(state.group)] = state
        if label in grid['report']:
            reported[label] = state.group
    for label in grid['report']:
        values = grid['grid'][label]
        settings.append(dict(setting=label, **dict(zip(
            ('tau_E', 'tau_Q', 'tau_M', 'tau_0', 'budget', 'local_weight', 'rho'),
            values, strict=True))))
    return settings, reported, [unique[k] for k in sorted(unique)]


def random_paths(graph, initial, smoke):
    cfg = config('chromp')
    seeds = config('merge_seeds')[graph.name]
    ids = {}
    for index, seed in enumerate(seeds[:2] if smoke else seeds):
        path = generate_soft_path(
            graph.edges, graph.n, initial, random_seed=seed, lambda_local=cfg['lambda_local'],
            global_conflict_cap=cfg['tau_E'], local_conflict_p95_cap=cfg['tau_Q'],
            max_group_ratio_cap=cfg['tau_M'], audit_top_b=cfg['audit_B'],
        )
        state = select_structural_knee(path, risk_weight=cfg['knee_risk_weight'])
        partition = ids.setdefault(digest(state.group), len(ids))
        yield dict(dataset=graph.name, draw=index, partition=partition, step=state.step,
                   terminal_step=len(path)-1, **rates(state)), state.group


def timing(graph, smoke=False):
    """Keep coloring out of the first clock and include it in the second one."""
    cfg = config('chromp')
    edge, n = graph.edges, graph.n
    rows, _, coloring = full_path(graph, smoke=smoke)
    cached, full = [], []
    for rep in range(1 if smoke else 3):
        start = perf_counter()
        states, knee = construct(edge, n, coloring, cfg)
        duration = perf_counter() - start
        cached.append(dict(dataset=graph.name, repetition=rep, seconds=duration))
        reference = states[knee['selected_index']].group

        start = perf_counter()
        fresh = recolor(edge, n)
        mid = perf_counter()
        states, knee = construct(edge, n, fresh, cfg)
        stop = perf_counter()
        if not torch.equal(reference, states[knee['selected_index']].group):
            raise ValueError('Inconsistent partition across timing trials')
        full.append(dict(dataset=graph.name, trial=rep+1, color_seconds=mid-start,
                         rest_seconds=stop-mid, total_seconds=stop-start))

    shuffled = permutation_study(edge, n, reference, cfg, 2 if smoke else 10)
    permutations = [dict(dataset=graph.name, seed=row['seed'], r_edge=row['r_edge'],
                         r_nonedge=row['r_nonedge'], ari=row['ARI'])
                    for row in shuffled['permutations']]
    return {'merge_path.csv': rows, 'post_coloring.csv': cached,
            'end_to_end.csv': full, 'permutations.csv': permutations}
