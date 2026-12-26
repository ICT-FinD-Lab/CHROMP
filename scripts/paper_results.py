"""Recompute paper comparisons from per-seed measurements. No model downloads."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_protocol import canonical_method, check_digest
from scripts.fetch_results import check_reference
from scripts.make_main_grid import MAIN, ORIGINAL, SMALL, SIGMAS, grid
from scripts.summarize_adaptive import SCOPES, read_runs
from summarize import input_records, run_settings

RESULTS = ROOT / 'reference'
LARGE = 'ogbn-arxiv'
CONTROLS = {'conservative': 'CHROMP-default', 'random': 'Matched-random',
            'initial': 'CHROMP-initial'}
ATTACKS = ('correlation', 'whitened_correlation', 'pair_mlp')
EXTRA = ('zca_correlation', 'whitened_cosine')
GROUP = ('estimated_groups', 'known_k', 'known_groups')
SIGNS = tuple(f'sign_{j:02d}' for j in range(20))


def read_csv(name):
    with (RESULTS / name).open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError(f'Expected a fraction in [0, 1], got {value}')
    return number


def key(row):
    return row['dataset'], row['backbone'], float(row['sigma']), int(row['seed'])


def new_all_pairs(folder, profile):
    """Read only formal results and match each result to its launch and split."""
    if not folder.is_dir():
        raise ValueError(f'Expected a training output directory: {folder}')
    records = defaultdict(list)
    profiles = MAIN if profile == 'uniform' else ORIGINAL
    protocols, splits = {}, {}
    for row, launch in input_records(folder):
        if row['smoke'] is True:
            continue
        if not launch.is_file() or row['smoke'] is not False:
            raise ValueError(f'Invalid training record at {launch}')
        check_digest(row.get('protocol_sha256'))
        settings = run_settings(row, launch)
        info = json.loads(launch.read_text(encoding='utf-8'))
        graph, model, sigma, seed = key(row)
        cfg = profiles[graph][model]
        if (info['normalization'] != profile or info['profile'] != cfg
                or row['epochs'] != cfg['epochs'] or row.get('alpha') not in (None, 1)
                or row['attack_backend'] != ('blockwise_exact' if graph == LARGE else 'dense_exact')):
            raise ValueError(f'Unexpected {profile} configuration at {launch}')
        variant = row['variant']
        method = canonical_method(row['method'])
        if method not in ('CHROMP', 'GRASP', 'USP', 'CLEAN'):
            raise ValueError(f'Unexpected training method at {launch}')
        if (row.get('alpha') is not None) != (method == 'CHROMP'):
            raise ValueError(f'Unexpected sharing fraction at {launch}')
        if variant != 'selected' and (variant not in CONTROLS or method != 'CHROMP'):
            raise ValueError(f'Unexpected grouping control at {launch}')
        row['method'] = CONTROLS.get(variant, method)
        setting = graph, model, sigma, row['method']
        if protocols.setdefault(setting, settings) != settings:
            raise ValueError(f'Mixed protocols in {setting}')
        split = check_digest(row['split_sha256'])
        if splits.setdefault((graph, model, seed), split) != split:
            raise ValueError(f'Different splits for {graph}, {model}, seed {seed}')
        study = 'initial' if variant == 'initial' else 'main' if variant == 'selected' else 'controls'
        records[study].append(row)
    return records


def all_pairs(profile, folder=None):
    """Check every observation, including the five clean runs for each encoder."""
    prefix = 'original_' if profile == 'original' else ''
    runs = new_all_pairs(folder, profile) if folder is not None else None
    groups = defaultdict(dict)
    for study, filename in [('main', 'main_table'), ('controls', 'controls'), ('initial', 'no_merge')]:
        expected = {(CONTROLS.get(job['variant'], canonical_method(job['method'])), key(job))
                    for job in grid(study, profile)}
        data = runs[study] if runs is not None else read_csv(f'{prefix}{filename}_per_seed.csv')
        for row in data:
            method = canonical_method(row['method'])
            point = key(row)
            if (method, point) not in expected:
                raise ValueError(f'Duplicate or unexpected {filename} point: {method}, {point}')
            expected.remove((method, point))
            raw = fraction(row['raw_auc'])
            sep = max(raw, 1 - raw)
            if abs(fraction(row['auc_sep']) - sep) > 1e-10:
                raise ValueError(f'Wrong AUC orientation for {point}')
            row.update(sep=sep, raw=raw, acc=fraction(row['accuracy']))
            groups[method][point] = row
        if expected:
            raise ValueError(f'Missing {len(expected)} points from {profile} {filename}')
    return groups


def compare(rows, baseline, points):
    deltas = [100 * (rows[k]['sep'] - baseline[k]['sep']) for k in points]
    settings = defaultdict(list)
    for k, diff in zip(points, deltas):
        settings[k[:3]].append(diff)
    return dict(n=len(points), auc_sep_pct=mean(100 * rows[k]['sep'] for k in points),
                accuracy_pct=mean(100 * rows[k]['acc'] for k in points),
                delta_auc_pp=mean(deltas),
                delta_accuracy_pp=mean(100 * (rows[k]['acc'] - baseline[k]['acc']) for k in points),
                below_half_pct=100 * sum(rows[k]['raw'] < .5 for k in points) / len(points),
                lower_auc_runs=sum(d < 0 for d in deltas),
                complete_cells=sum(len(v) == 5 for v in settings.values()),
                lower_auc_cells=sum(mean(v) < 0 for v in settings.values() if len(v) == 5))


def comparison_tables(profile, folder=None):
    groups = all_pairs(profile, folder)
    selected = groups['CHROMP']
    scopes = {**SCOPES, LARGE: (LARGE,)}
    summary = {}
    for scope, datasets in scopes.items():
        points = sorted(k for k in selected if k[0] in datasets)
        summary[scope] = compare(selected, groups['GRASP'], points)
    small = sorted(k for k in selected if k[0] in SMALL)
    for label, method in [('conservative', 'CHROMP-default'), ('random', 'Matched-random'), ('USP', 'USP')]:
        summary[label] = compare(groups[method], groups['GRASP'], small)

    initial = groups['CHROMP-initial']
    merge = {}
    for name in ('all', 'gcn', 'gat'):
        points = sorted(k for k in initial if name == 'all' or k[1] == name)
        merge[name] = compare(selected, initial, points)
    if profile == 'uniform' and folder is None:
        points = sorted(k for k, row in initial.items() if row['same_host'] == '1')
        if len(points) != 28 or sum(k[1] == 'gcn' for k in points) != 8:
            raise ValueError('Unexpected same-machine subset')
        merge['same_host'] = compare(selected, initial, points)
    cells = []
    for backbone in ('gcn', 'gat'):
        for sigma in SIGMAS:
            points = [(LARGE, backbone, sigma, seed) for seed in range(5)]
            cell = dict(backbone=backbone, sigma=sigma)
            for label, runs in [('initial', initial), ('merged', selected)]:
                for metric in ('sep', 'acc'):
                    values = [100 * runs[k][metric] for k in points]
                    cell[f'{label}_{metric}_pct'] = mean(values)
                    cell[f'{label}_{metric}_sd'] = stdev(values)
            cells.append(cell)
    return dict(relative_to_grasp=summary, merged_minus_initial=merge, merge_cells=cells)


def check_shared():
    """The two profiles reuse cells already trained with layer normalization."""
    uniform, original = all_pairs('uniform'), all_pairs('original')
    shared = dict(main=0, controls=0)
    for method, records in uniform.items():
        for point, row in records.items():
            dataset, backbone = point[:2]
            expected = ORIGINAL[dataset][backbone]['ln']
            if row['shared_with_original'] != str(int(expected)):
                raise ValueError(f'Incorrect reuse marker: {method}, {point}')
            if expected:
                other = original[method][point]
                if any(abs(row[k] - other[k]) > 1e-10 for k in ('raw', 'sep', 'acc')):
                    raise ValueError(f'Inconsistent shared run: {method}, {point}')
                shared['controls' if method in CONTROLS.values() else 'main'] += 1
    if shared != dict(main=390, controls=240):
        raise ValueError(f'Unexpected overlap: {shared}')
    return shared


def arm(row):
    method = canonical_method(row['method'])
    alpha = row.get('alpha')
    if method == 'CHROMP':
        return {1.: 'A100', .75: 'A075', .5: 'A050'}[float(alpha)]
    if alpha not in (None, ''):
        raise ValueError('Only CHROMP uses alpha')
    return method


def oriented(score):
    if score['orientation'] != (1 if fraction(score['validation_auc']) >= .5 else -1):
        raise ValueError('Orientation must be set on validation pairs')
    return fraction(score['test_auc'])


def read_adaptive(folder):
    for row in read_runs(folder):
        yield dict(row, study='adaptive', validation_pairs=row['validation_pair_count'],
                   test_pairs=row['test_pair_count'],
                   **{name: oriented(score) for name, score in row['attacks'].items()})


def read_replication(folder):
    """Use complete formal runs only. Never substitute earlier adaptive results."""
    protocols = {}
    for path in sorted(folder.rglob('replication.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['smoke'] is True:
            continue
        if row['smoke'] is not False or row['attack_backend'] != 'replication':
            raise ValueError(f'Invalid Table S-V run at {path}')
        launch = path.with_name('launch.json')
        info = json.loads(launch.read_text(encoding='utf-8'))
        if (info['normalization'] != 'original' or info['variant'] != 'selected'
                or info['profile'] != ORIGINAL[row['dataset']][row['backbone']]):
            raise ValueError(f'Incorrect Table S-V configuration at {path}')
        check_digest(row['protocol_sha256'])
        settings = run_settings(row, launch)
        cell = row['dataset'], row['backbone'], arm(row)
        if protocols.setdefault(cell, settings) != settings:
            raise ValueError(f'Mixed settings for {cell}')
        if len(row['sign_trials']) != len(SIGNS):
            raise ValueError(f'Expected 20 sign trials in {path}')
        yield dict(row, study='replication', validation_pairs=row['validation_pair_count'],
                   test_pairs=row['test_pair_count'], split_sha256=row['split_tensor_sha256'],
                   **{name: oriented(score) for name, score in row['attacks'].items()},
                   **{name: oriented(score) for name, score in zip(SIGNS, row['sign_trials'])})


def paired_tables(study, records=None):
    """Summarize matched runs. A test AUC below 0.5 is a valid observation."""
    replication = study == 'replication'
    records = read_csv(study + '_per_seed.csv') if records is None else records
    expected = {(arm(job), key(job)) for job in grid(study)}
    groups, pairs = defaultdict(dict), {}
    columns = ATTACKS + (EXTRA + ('accuracy',) + SIGNS if replication else ())
    group_columns = GROUP if replication else ('known_groups',)
    for row in records:
        method, point = arm(row), key(row)
        if row['study'] != study or (method, point) not in expected:
            raise ValueError(f'Unexpected or duplicate {study} run: {method}, {point}')
        expected.remove((method, point))
        if int(row['epochs']) != ORIGINAL[point[0]][point[1]]['epochs']:
            raise ValueError(f'Incorrect epoch count for {point}')
        signature = (int(row['validation_pairs']), int(row['test_pairs']))
        if any(n <= 0 or n % 2 for n in signature):
            raise ValueError('Invalid balanced pair counts')
        if replication:
            signature += (check_digest(row['split_sha256']), check_digest(row['pairs_sha256']))
        if pairs.setdefault(point, signature) != signature:
            raise ValueError(f'Different node splits or evaluation pairs for {point}')
        scores = {name: 100 * fraction(row[name]) for name in columns}
        if method.startswith('A'):
            scores.update({name: 100 * fraction(row[name]) for name in group_columns})
            if replication:
                scores['k_recovered'] = int(row['k']) == int(row['estimated_k'])
        elif any(row.get(k) not in ('', None) for k in group_columns):
            raise ValueError('Group scores supplied for a method without groups')
        groups[method][point] = scores
    if expected:
        raise ValueError(f'Missing {len(expected)} runs. Complete all matched blocks before aggregation.')
    summaries = {}
    scopes = {'all': SMALL} if replication else {**{d: (d,) for d in SMALL}, **SCOPES}
    for scope, datasets in scopes.items():
        summaries[scope] = {}
        for method, rows in groups.items():
            data = [scores for k, scores in rows.items() if k[0] in datasets]
            values = {k: mean(x[k] for x in data) for k in data[0] if k not in SIGNS and k != 'k_recovered'}
            if 'k_recovered' in data[0]:
                values['k_recovered_count'] = sum(x['k_recovered'] for x in data)
            summaries[scope][method] = dict(n=len(data), **values)
    def reduction(metric):
        return mean(groups['A100'][k][metric] - groups['A050'][k][metric] for k in groups['A100'])
    effects = {name: reduction(name) for name in ('whitened_correlation',) + (EXTRA if replication else ())}
    if replication:
        sign_deltas = [reduction(k) for k in SIGNS]
        effects.update(sign_min=min(sign_deltas), sign_max=max(sign_deltas))
    return dict(means_pct=summaries, pure_minus_half_pp=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    studies = ('uniform', 'original', 'adaptive', 'replication')
    parser.add_argument('--study', choices=studies, help='Default: report all four studies separately')
    parser.add_argument('--runs', type=Path, help='Complete new runs for the chosen --study, without reference files')
    parser.add_argument('--output', type=Path, help='Optional full-precision JSON file')
    args = parser.parse_args()
    if args.runs and not args.study:
        parser.error('Choose one --study with --runs')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if not args.runs:
        try:
            check_reference()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    report = {}
    for study in ([args.study] if args.study else studies):
        if study in ('uniform', 'original'):
            data = comparison_tables(study, args.runs)
            for scope, row in data['relative_to_grasp'].items():
                print(f"{study:12s} {scope:14s} vs GRASP    AUC_sep {row['delta_auc_pp']:+.2f} pp"
                      f"    ACC {row['delta_accuracy_pp']:+.2f} pp   n={row['n']}")
            for scope, row in data['merged_minus_initial'].items():
                print(f"{study:12s} {scope:14s} first merge AUC_sep {row['delta_auc_pp']:+.2f} pp"
                      f"    ACC {row['delta_accuracy_pp']:+.2f} pp   n={row['n']}")
        else:
            reader = read_replication if study == 'replication' else read_adaptive
            data = paired_tables(study, reader(args.runs) if args.runs else None)
            for method, row in data['means_pct']['all'].items():
                scores = '  '.join(f'{k}={v:.2f}' for k, v in row.items() if k not in ('n', 'k_recovered_count'))
                print(f"{study:12s} {method} n={row['n']}  {scores}")
            for metric, value in data['pure_minus_half_pp'].items():
                print(f'{study:12s} pure minus half, {metric} = {value:.2f} pp')
        report[study] = data
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    main()
