"""Structural stopping rules (Table S-VI) and the full merge sweep (Fig. S2)."""
from math import sqrt
from statistics import fmean, stdev

from .reference import BACKBONES, GRAPHS, SIGMAS, avg, check_grid, group, load

METRICS = ('edge_pct', 'nonedge_pct', 'gain_pct', 'auc_sep_pct', 'validation_acc_pct')


def paths():
    grouped = group(load('merge_path.csv'), 'dataset')
    if set(grouped) != set(GRAPHS):
        raise ValueError('Expected all eight merge paths')
    for graph, path in grouped.items():
        path.sort(key=lambda r: r['step'])
        end = sum(r['feasible'] for r in path) - 1
        for t, row in enumerate(path):
            if (row['step'] != t or row['groups'] != len(path) - t
                    or row['feasible'] != int(t <= end)):
                raise ValueError(f'{graph}: broken path or non-contiguous feasible prefix')
            if row['feasible'] and (row['r_edge'] > .08 or row['q95'] > .35
                                    or row['max_share'] > row['size_cap'] or row['groups'] < 2):
                raise ValueError(f'{graph}: constraint violation at step {t}')
        if end < 1 or path[-1]['r_edge'] != 1 or path[-1]['r_nonedge'] != 1:
            raise ValueError(f'{graph}: incomplete merge sweep')
    return grouped


def select(path):
    """Use only structural measurements. None denotes the exact uniform expectation."""
    safe = [r for r in path if r['feasible']]
    end = len(safe) - 1
    edge = [r['r_edge'] for r in safe]
    nonedge = [r['r_nonedge'] for r in safe]
    gain = nonedge[-1] - nonedge[0]
    if edge[-1] <= 1e-15 or gain <= 1e-15:
        raise ValueError('Table S-VI requires a path with both normalization denominators positive')
    x = [e / edge[-1] for e in edge]
    y = [(n - nonedge[0]) / gain for n in nonedge]

    def knee(rho):
        best = 0
        for t in range(1, end + 1):
            if y[t] - rho * x[t] > y[best] - rho * x[best] + 1e-15:
                best = t
        return best

    steps = range(end + 1)
    choices = {
        'initial': 0, 'first': 1, 'half': end // 2, 'uniform': None,
        'max_J': max(steps, key=lambda t: nonedge[t] - edge[t]),
        'max_N_minus_half_E': max(steps, key=lambda t: nonedge[t] - .5 * edge[t]),
        'penultimate': end - 1, 'gain_90': next(t for t in steps if y[t] >= .9),
        'endpoint': end,
    }
    for rho in (.25, .5, 1, 2):
        choices[f'knee_{rho}'] = knee(rho)
    return choices, y


def scores(filename, lengths, seeds):
    by_step = group(load(filename), 'dataset', 'step')
    expected = {(g, t) for g, n in lengths.items() for t in range(n)}
    if set(by_step) != expected:
        raise ValueError(f'{filename}: scores do not cover the specified merge steps')
    for cell in by_step.values():
        check_grid(cell, backbone=BACKBONES, sigma=SIGMAS, seed=seeds)
    return by_step


def trajectory(all_paths):
    """Retain extended steps only in the five-draw diagnostic sweep."""
    data = scores('trajectory.csv.gz', {g: len(p) for g, p in all_paths.items()}, range(5))
    return [
        dict(dataset=g, step=t, groups=r['groups'], feasible=r['feasible'],
             raw_auc_pct=100 * avg(data[g, t], 'raw_auc'),
             auc_sep_pct=100 * avg(data[g, t], 'sep'),
             validation_acc_pct=100 * avg(data[g, t], 'validation_acc'))
        for g in GRAPHS for t, r in enumerate(all_paths[g])
    ]


def stopping(all_paths):
    seeds = range(1000, 1050)
    sizes = {g: sum(r['feasible'] for r in p) for g, p in all_paths.items()}
    data = scores('stopping.csv.gz', sizes, seeds)
    per_graph = []
    differences = {s: [] for s in seeds}
    for g in GRAPHS:
        path = all_paths[g]
        choices, gain = select(path)
        points = []
        for t in range(sizes[g]):
            cell = data[g, t]
            points.append(dict(edge_pct=100 * path[t]['r_edge'],
                               nonedge_pct=100 * path[t]['r_nonedge'], gain_pct=100 * gain[t],
                               auc_sep_pct=100 * avg(cell, 'sep'),
                               validation_acc_pct=100 * avg(cell, 'validation_acc')))
        for rule, t in choices.items():
            # Average over steps inside a graph before giving each graph equal weight.
            values = points[t] if t is not None else {k: avg(points, k) for k in METRICS}
            per_graph.append(dict(dataset=g, rule=rule, step=t, **values))

        # Each paired observation is one noise seed, averaged over graphs and settings.
        for rule, sign in [('endpoint', 1), ('knee_0.5', -1)]:
            for row in data[g, choices[rule]]:
                differences[row['seed']].append(sign * row['sep'])
    summary = [dict(rule=rule, **{k: avg(records, k) for k in METRICS})
               for rule, records in group(per_graph, 'rule').items()]
    paired = [100 * sum(v) / (len(GRAPHS) * len(BACKBONES) * len(SIGMAS))
              for v in differences.values()]
    mean = fmean(paired)
    margin = 2.009575234489209 * stdev(paired) / sqrt(len(paired))  # t(49), two-sided 95%
    interval = dict(contrast='endpoint_minus_knee_0.5', seeds=len(paired), mean_pp=mean,
                    lower_pp=mean - margin, upper_pp=mean + margin)
    return {'table_S_VI': summary, 'stopping_by_graph': per_graph, 'stopping_ci': [interval]}
