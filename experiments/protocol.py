"""Study definitions and checked CSV shards. This module uses only the standard library."""
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnostics.comparisons import GAP_GRAPHS
from diagnostics.reference import GRAPHS

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {'validation': (13, 17), 'release': range(101, 106),
           'aggregation': range(5), 'readouts': range(1101, 1106)}
STUDIES = ('fixed', 'timing', 'gap', 'tradeoff')


def jobs(study, smoke=False):
    if study in ('fixed', 'timing'):
        for dataset in (('cora',) if smoke else GRAPHS):
            yield dict(dataset=dataset)
    elif study == 'tradeoff':
        grid = json.loads((ROOT / 'configs/gcn_sweep.json').read_text(encoding='utf-8'))
        for dataset, settings in grid.items():
            if not smoke or dataset == 'cora':
                for sigma in ([1.] if smoke else settings['sigmas']):
                    yield dict(dataset=dataset, sigma=sigma)
    elif study == 'gap':
        for dataset, (cohort, seeds) in product(GAP_GRAPHS, COHORTS.items()):
            if (cohort == 'validation' or (smoke and cohort != 'readouts')) and dataset != 'amazon-photo':
                continue
            for seed in seeds[:1] if smoke else seeds:
                yield dict(dataset=dataset, cohort=cohort, seed=seed)
    else:
        raise ValueError(f'Unknown experimental study: {study}')


def name(job):
    prefix = job['dataset']
    if 'sigma' in job:
        return f"{prefix}-s{job['sigma']:g}"
    if 'cohort' in job:
        return f"{prefix}-{job['cohort']}-{job['seed']}"
    return prefix


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint():
    """Do not resume across changes in source, configuration or bundled graph inputs."""
    patterns = ('*.py', 'experiments/*.py', 'diagnostics/*.py', 'coloring/*.py',
                'configs/*.json', 'assets/groups/*.npy', 'assets/splits/*.npz')
    files = {p.relative_to(ROOT).as_posix(): checksum(p)
             for pattern in patterns for p in ROOT.glob(pattern)}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def save(directory, metadata, tables):
    """Publish the directory only after all files of this job have been written."""
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / 'part'
        stage.mkdir()
        files = {}
        for filename, rows in tables.items():
            if not rows:
                raise ValueError(f'Empty experiment file: {filename}')
            path = stage / filename
            opener = gzip.open if path.suffix == '.gz' else open
            with opener(path, 'wt', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            files[filename] = checksum(path)
        (stage / 'complete.json').write_text(json.dumps(dict(**metadata, files=files), indent=2)
                                             + '\n', encoding='utf-8')
        stage.rename(directory)


def check(directory, expected):
    record = json.loads((directory / 'complete.json').read_text(encoding='utf-8'))
    files = record.pop('files')
    if record != expected or not files:
        raise ValueError(f'Incompatible run at {directory}. Choose a fresh output directory.')
    for filename, digest in files.items():
        if Path(filename).name != filename or not filename.endswith(('.csv', '.csv.gz')):
            raise ValueError(f'Invalid file in {directory}')
        if checksum(directory / filename) != digest:
            raise ValueError(f'Changed experiment output: {directory / filename}')
    return files


def measurements(folder, study):
    """Collect a complete new study without ever falling back to reference data."""
    metadata = json.loads((folder / 'study.json').read_text(encoding='utf-8'))
    if metadata['study'] != study or metadata['smoke'] is not False:
        raise ValueError(f'Expected a full {study} study in {folder}')
    index = defaultdict(list)
    for job in jobs(study):
        directory = folder / name(job)
        if not (directory / 'complete.json').is_file():
            raise ValueError(f'Missing job {directory.name}. Complete the study with --resume.')
        for filename in check(directory, dict(**metadata, job=job)):
            index[filename].append(directory / filename)
    return dict(index)
