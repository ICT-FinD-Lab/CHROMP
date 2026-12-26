"""Write launch commands for one experiment, without starting training."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = json.loads((ROOT / 'configs/main_table.json').read_text(encoding='utf-8'))
ORIGINAL = json.loads((ROOT / 'configs/original_main_table.json').read_text(encoding='utf-8'))
SMALL = tuple(sorted(set(MAIN) - {'ogbn-arxiv'}))
DATASETS = dict(main=sorted(MAIN), controls=SMALL, initial=['ogbn-arxiv'],
                adaptive=SMALL, replication=SMALL)
SIGMAS = (.5, 1., 1.5, 2.)


def settings(study):
    """Return method, standard deviation, sharing fraction and partition."""
    if study in ('adaptive', 'replication'):
        if study == 'replication':
            yield 'USP', 1., None, 'selected'
        yield 'GRASP', 1., None, 'selected'
        for alpha in (1., .75, .5):
            yield 'CHROMP', 1., alpha, 'selected'
        return
    if study == 'main':
        yield 'CLEAN', 0, None, 'selected'
    for sigma in SIGMAS:
        if study == 'main':
            for method in ('USP', 'GRASP', 'CHROMP'):
                yield method, sigma, None, 'selected'
        elif study == 'controls':
            for variant in ('conservative', 'random'):
                yield 'CHROMP', sigma, None, variant
        elif study == 'initial':
            yield 'CHROMP', sigma, None, 'initial'


def grid(study='main', profile=None, datasets=None):
    paired = study in ('adaptive', 'replication')
    profile = profile or ('original' if paired else 'uniform')
    if paired and profile != 'original':
        raise ValueError('Both paired studies use the original profiles.')
    profiles = ORIGINAL if profile == 'original' else MAIN
    datasets = datasets or DATASETS[study]
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(DATASETS[study]):
        raise ValueError(f'Select unique datasets from {DATASETS[study]} for {study}.')
    for dataset in datasets:
        for backbone in ('gcn', 'gat'):
            for seed in range(5):
                for method, sigma, alpha, variant in settings(study):
                    command = (f'python main.py --dataset {dataset} --backbone {backbone} '
                               f'--method {method} --sigma {sigma} --seed {seed} --device 0 '
                               f'--profile {profile}')
                    if paired:
                        command += f' --{study}'
                        if alpha is not None:
                            command += f' --alpha {alpha}'
                    if variant != 'selected':
                        command += f' --variant {variant}'
                    command += f' --output runs/{study if paired else profile}'
                    yield dict(dataset=dataset, backbone=backbone, method=method, sigma=sigma,
                               seed=seed, epochs=profiles[dataset][backbone]['epochs'],
                               profile=profile, study=study, variant=variant, alpha=alpha, command=command)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=sorted(MAIN))
    p.add_argument('--profile', choices=('uniform', 'original'))
    study = p.add_mutually_exclusive_group()
    for name, label in [('controls', '640 conservative and size-matched random controls'),
                        ('initial', '40 ogbn-arxiv points before the first merge'),
                        ('adaptive', '320 runs for Tables VII and S-IV'),
                        ('replication', '400 independent runs for Table S-V')]:
        study.add_argument('--' + name, action='store_const', dest='study', const=name, help=label)
    p.set_defaults(study='main')
    a = p.parse_args()
    if a.output.exists():
        p.error(f'Output already exists: {a.output}')
    try:
        rows = list(grid(a.study, a.profile, a.datasets))
    except ValueError as error:
        p.error(str(error))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} commands to {a.output}. No experiments launched.')


if __name__ == '__main__':
    main()
