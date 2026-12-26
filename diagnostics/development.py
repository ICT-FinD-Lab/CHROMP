"""Development graphs: components, parameter sensitivity and structural contrast."""
from statistics import correlation, linear_regression

from .reference import BACKBONES, DEV, SIGMAS, avg, check_grid, group, load
from .stopping import select


def sensitivity(settings, evaluations):
    baseline = avg(evaluations['grasp'], 'validation_acc')
    table, curves = [], []
    for config in settings:
        label = config['setting']
        data = evaluations[label]
        cells = group(data, 'dataset', 'backbone', 'sigma')
        table.append(dict(**config, auc_sep_pct=100 * avg(data, 'sep'),
                          max_cell_pct=100 * max(avg(v, 'sep') for v in cells.values()),
                          validation_acc_pct=100 * avg(data, 'validation_acc'),
                          delta_acc_pp=100 * (avg(data, 'validation_acc') - baseline)))
    for label in ['grasp', *(r['setting'] for r in settings)]:
        graphs = group(evaluations[label], 'dataset')
        for g in DEV:
            curves.append(dict(setting=label, dataset=g, auc_sep_pct=100 * avg(graphs[g], 'sep')))
    return table, curves


def structure():
    data = load('structure.csv')
    by_graph = group(data, 'dataset')
    points = []
    if set(by_graph) != set(DEV):
        raise ValueError('Missing or unexpected development graph')
    for g, count in zip(DEV, (6, 7, 8)):
        check_grid(by_graph[g], partition=range(count), sigma=(1., 2.), seed=range(3))
        for i, rows in group(by_graph[g], 'partition').items():
            rates = {(r['r_edge'], r['r_nonedge']) for r in rows}
            if len(rates) != 1:
                raise ValueError(f'Inconsistent sharing rates for {g} partition {i}')
            edge, nonedge = rates.pop()
            for sigma, cell in group(rows, 'sigma').items():
                points.append(dict(dataset=g, partition=i, sigma=sigma, J=nonedge - edge,
                                   raw_auc_pct=100 * avg(cell, 'raw_auc'),
                                   auc_sep_pct=100 * avg(cell, 'sep')))
    return points


def structure_fits(points):
    """The six plotted cells have distinct contrasts and raw-AUC means."""
    def ranks(values):
        ordered = sorted(values)
        if len(set(ordered)) != len(ordered):
            raise ValueError('Tied ranks in the archived structural sweep')
        return [ordered.index(v) for v in values]

    fits = []
    for (graph, sigma), cell in group(points, 'dataset', 'sigma').items():
        x = [r['J'] for r in cell]
        y = [r['raw_auc_pct'] for r in cell]
        row = dict(dataset=graph, sigma=sigma, raw_spearman=correlation(ranks(x), ranks(y)))
        for field in ('raw_auc_pct', 'auc_sep_pct'):
            slope, intercept = linear_regression(x, [r[field] for r in cell])
            row[field + '_slope'] = slope
            row[field + '_intercept'] = intercept
        fits.append(row)
    return fits


def components(all_paths, sweep, evaluations):
    """Each random path has equal weight, including repeated partitions."""
    random_paths = load('random_paths.csv')
    random_scores = load('random_scores.csv.gz')
    check_grid(random_paths, dataset=DEV, draw=range(100))
    check_grid(random_scores, dataset=DEV, draw=range(100), backbone=BACKBONES,
               sigma=SIGMAS, seed=range(5))
    matched = load('matched_groups.csv')
    check_grid(matched, dataset=DEV)
    curves = {(r['dataset'], r['step']): r for r in sweep}
    estimates = []

    def add(g, label, edge, nonedge, auc, acc):
        estimates.append(dict(dataset=g, variant=label, r_edge=edge, r_nonedge=nonedge,
                              J=nonedge - edge, auc_sep_pct=auc, validation_acc_pct=acc))

    for g in DEV:
        choices, _ = select(all_paths[g])
        for rule in ('knee_0.5', 'initial', 'max_J', 'endpoint'):
            t = choices[rule]
            r, cell = all_paths[g][t], curves[g, t]
            add(g, rule, r['r_edge'], r['r_nonedge'], cell['auc_sep_pct'], cell['validation_acc_pct'])
        for label, groups, scores in [('grasp', None, evaluations['grasp']),
                                      ('matched', matched, evaluations['matched']),
                                      ('random_merge', random_paths, random_scores)]:
            if groups is None:
                edge = nonedge = .7 ** 2
            else:
                partitions = [r for r in groups if r['dataset'] == g]
                edge, nonedge = avg(partitions, 'r_edge'), avg(partitions, 'r_nonedge')
            scores_g = [r for r in scores if r['dataset'] == g]
            add(g, label, edge, nonedge, 100 * avg(scores_g, 'sep'), 100 * avg(scores_g, 'validation_acc'))

    metrics = ('r_edge', 'r_nonedge', 'J', 'auc_sep_pct', 'validation_acc_pct')
    order = ('grasp', 'knee_0.5', 'initial', 'random_merge', 'max_J', 'endpoint', 'matched')
    by_variant = group(estimates, 'variant')
    table = [dict(variant=label, **{k: avg(by_variant[label], k) for k in metrics}) for label in order]
    return table, estimates


def development(all_paths, sweep):
    settings = load('settings.csv')
    labels = [r['setting'] for r in settings]
    if len(set(labels)) != 8 or len(labels) != 8:
        raise ValueError('Expected eight different grouping configurations')
    data = load('development.csv')
    check_grid(data, dataset=DEV, setting=labels + ['grasp', 'matched'],
               backbone=BACKBONES, sigma=SIGMAS, seed=range(5))
    by_setting = group(data, 'setting')
    sensitivity_table, curves = sensitivity(settings, by_setting)
    table, detail = components(all_paths, sweep, by_setting)
    points = structure()
    return {'table_V': table, 'components_by_graph': detail, 'table_S_III': sensitivity_table,
            'figure_5': curves, 'figure_6': points, 'structure_fits': structure_fits(points)}
