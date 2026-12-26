"""Small, standard-library readers for the diagnostic measurement files."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import csv
import gzip
from itertools import product
from math import isfinite
from operator import itemgetter
from pathlib import Path
from statistics import fmean

_inputs = ContextVar('measurements', default=None)
DIRECTORY = Path(__file__).resolve().parents[1] / 'reference' / 'diagnostics'
GRAPHS = ('cora', 'citeseer', 'pubmed', 'amazon-computer', 'amazon-photo',
          'coauthor-cs', 'coauthor-physics', 'wikics')
DEV = ('cora', 'citeseer', 'amazon-computer')
BACKBONES = ('gcn', 'gat')
SIGMAS = (0.5, 1.0, 1.5, 2.0)
LABELS = {'dataset', 'method', 'setting', 'backbone', 'placement', 'encoder_sha256'}
INTEGERS = {'step', 'groups', 'feasible', 'seed', 'partition', 'draw', 'run',
            'trial', 'repetition', 'budget', 'terminal_step'}


@contextmanager
def use_measurements(index):
    """Restrict the report to a specific set of newly generated files."""
    token = _inputs.set(index)
    try:
        yield
    finally:
        _inputs.reset(token)


def load(name):
    index = _inputs.get()
    if index is None:
        return _read(DIRECTORY / name)
    if name not in index:
        raise ValueError(f'Missing generated measurements: {name}')
    return [row for file in index[name] for row in _read(file)]


def _read(path):
    """Convert recorded fractions once. AUC orientation is per observation."""
    name = path.name
    opener = gzip.open if path.suffix == '.gz' else open
    records = []
    with opener(path, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if key in LABELS:
                    continue
                number = int(value) if key in INTEGERS else float(value)
                if not isfinite(number):
                    raise ValueError(f'{name}: non-finite {key}')
                if key in ('raw_auc', 'validation_acc', 'test_acc', 'r_edge', 'r_nonedge',
                           'q95', 'max_share', 'size_cap') and not 0 <= number <= 1:
                    raise ValueError(f'{name}: {key} is outside [0, 1]')
                row[key] = number
            if 'raw_auc' in row:
                raw = row['raw_auc']
                row['sep'] = max(raw, 1 - raw)
            records.append(row)
    return records


def group(rows, *fields):
    result = defaultdict(list)
    key = itemgetter(*fields)
    for row in rows:
        result[key(row)].append(row)
    return dict(result)


def check_grid(rows, **dimensions):
    """Require the full Cartesian product. A duplicate cannot replace a missing draw."""
    expected = set(product(*dimensions.values()))
    for row in rows:
        key = tuple(row[field] for field in dimensions)
        if key not in expected:
            raise ValueError(f'Duplicate or unexpected {tuple(dimensions)}: {key}')
        expected.remove(key)
    if expected:
        raise ValueError(f'Missing {len(expected)} rows, including {min(expected)}')


def avg(rows, field):
    return fmean(row[field] for row in rows)
