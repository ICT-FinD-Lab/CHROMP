"""Keep validation, test and historical comparisons in separate cohorts."""
from statistics import fmean, stdev

from .reference import GRAPHS, SIGMAS, avg, check_grid, group, load
from .stopping import select

GAP_GRAPHS = ('amazon-photo', 'coauthor-physics', 'wikics')
METHODS = ('GAP', 'GAP+GRASP', 'GAP+CHROMP')
SCALES = (0., *SIGMAS)


def placement_selection():
    """Compare placements using Photo validation observations only (Section S-J)."""
    data = group(load('gap_validation.csv'), 'placement')
    priority = ('release', 'aggregate', 'aggregate_no0')
    if set(data) != set(priority):
        raise ValueError('Invalid GAP placement candidates')
    report = []
    for name in priority:
        records = data[name]
        zero = [r for r in records if r['sigma'] == 0]
        noisy = [r for r in records if r['sigma'] != 0]
        check_grid(zero, dataset=['amazon-photo'], method=['GAP'], seed=[13, 17])
        check_grid(noisy, dataset=['amazon-photo'], method=METHODS, sigma=(1., 2.), seed=[13, 17])
        arms = group(noisy, 'method')
        current = arms['GAP+CHROMP']
        auc = 100 * avg(current, 'sep')
        improvement = 100 * avg(arms['GAP+GRASP'], 'sep') - auc
        loss = 100 * (avg(zero, 'validation_acc') - avg(current, 'validation_acc'))
        report.append(dict(placement=name, auc_sep_pct=auc, improvement_pp=improvement,
                           accuracy_loss_pp=loss, eligible=improvement >= .5 and loss <= 2))
    selected = min((r for r in report if r['eligible']), key=lambda r: r['auc_sep_pct'], default=None)
    for row in report:
        row['selected'] = row is selected
    return report


def matched_gap(records, seeds):
    check_grid(records, dataset=GAP_GRAPHS, method=METHODS, sigma=SCALES, seed=seeds)
    for k, block in group(records, 'dataset', 'sigma', 'seed').items():
        if len({r['encoder_sha256'] for r in block}) != 1:
            raise ValueError(f'Unmatched GAP encoders in {k}')
    cells = group(records, 'dataset', 'method', 'sigma')
    points = []
    for (g, method, sigma), cell in cells.items():
        baseline = cells[g, 'GAP+GRASP', sigma]
        clean = cells[g, method, 0.]
        auc, acc = avg(cell, 'sep'), avg(cell, 'test_acc')
        points.append(dict(dataset=g, method=method, sigma=sigma, auc_sep_pct=100 * auc,
                           test_acc_pct=100 * acc, delta_clean_pp=100 * (auc - avg(clean, 'sep')),
                           delta_grasp_pp=100 * (auc - avg(baseline, 'sep')),
                           delta_acc_pp=100 * (acc - avg(baseline, 'test_acc'))))
    return points


def gap():
    cohorts = group(load('gap.csv'), 'placement')
    if set(cohorts) != {'release', 'aggregation'}:
        raise ValueError('Expected two matched GAP cohorts')
    report = {'gap_validation': placement_selection()}
    effects = []
    for name, number, seeds in [('release', 8, range(101, 106)), ('aggregation', 9, range(5))]:
        points = matched_gap(cohorts[name], seeds)
        report[f'figure_{number}'] = points
        noisy = [r for r in points if r['sigma'] > 0]
        subset = [r for r in noisy if r['method'] == 'GAP+CHROMP']
        change = [r['delta_clean_pp'] for r in noisy]
        effects.append(dict(placement=name, cells=len(subset),
                            delta_auc_pp=avg(subset, 'delta_grasp_pp'),
                            delta_acc_pp=avg(subset, 'delta_acc_pp'),
                            min_vs_clean_pp=min(change), max_vs_clean_pp=max(change)))
    report['gap_effects'] = effects

    # Alternative readouts are a separate experiment, not a fourth arm in Figs. 8–9.
    other = load('gap_readouts.csv')
    check_grid(other, dataset=GAP_GRAPHS, sigma=SCALES, seed=range(1101, 1106))
    report['figure_S1_chromp'] = [
        dict(dataset=g, sigma=s, auc_sep_pct=100 * avg(v, 'sep'), test_acc_pct=100 * avg(v, 'test_acc'))
        for (g, s), v in group(other, 'dataset', 'sigma').items()
    ]
    return report


def tradeoff():
    """Fig. 7 uses raw attack AUC, including settings that cross 50%."""
    counts = {'cora': 42, 'citeseer': 36, 'pubmed': 42, 'amazon-computer': 39, 'coauthor-cs': 42}
    graphs = group(load('gcn_sweep.csv'), 'dataset')
    if graphs.keys() != counts.keys():
        raise ValueError('Unexpected GCN sweep datasets')
    points = []
    for g, n in counts.items():
        cells = group(graphs[g], 'sigma')
        if len(cells) != n:
            raise ValueError(f'Incomplete sweep for {g}')
        for sigma, cell in sorted(cells.items()):
            check_grid(cell, run=range(5))
            points.append(dict(dataset=g, sigma=sigma, raw_auc_pct=100 * avg(cell, 'raw_auc'),
                               test_acc_pct=100 * avg(cell, 'test_acc')))
    return {'figure_7_chromp': points}


def timing(all_paths):
    """Table VI times exclude coloring. Table S-XI is a separate CPU benchmark."""
    fixed = load('post_coloring.csv')
    repeats = load('end_to_end.csv')
    shuffled = load('permutations.csv')
    check_grid(fixed, dataset=GRAPHS, repetition=range(3))
    check_grid(repeats, dataset=GRAPHS, trial=range(1, 4))
    check_grid(shuffled, dataset=GRAPHS, seed=range(260821, 260831))
    for r in repeats:
        if abs(r['total_seconds'] - r['color_seconds'] - r['rest_seconds']) > 1e-8:
            raise ValueError('Inconsistent end-to-end timing')
    stability, total = [], []
    for g in GRAPHS:
        path = all_paths[g]
        knee = select(path)[0]['knee_0.5']
        times = [r['seconds'] for r in fixed if r['dataset'] == g]
        trials = [r for r in repeats if r['dataset'] == g]
        order = [r for r in shuffled if r['dataset'] == g]
        j = [r['r_nonedge'] - r['r_edge'] for r in order]
        ari = [r['ari'] for r in order]
        stability.append(dict(dataset=g, initial_groups=path[0]['groups'], groups=path[knee]['groups'],
                              seconds=fmean(times), seconds_sd=stdev(times), J=fmean(j), J_sd=stdev(j),
                              ari_mean=fmean(ari), ari_min=min(ari)))
        total.append(dict(dataset=g, color_seconds=avg(trials, 'color_seconds'),
                          rest_seconds=avg(trials, 'rest_seconds'), total_seconds=avg(trials, 'total_seconds'),
                          total_sd=stdev(r['total_seconds'] for r in trials)))
    return {'table_VI': stability, 'table_S_XI': total}
