"""Check report readers against launch files without accessing archived scores."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics.development import structure_fits
from main import make_plan
from run_protocol import protocol_digest
from scripts.paper_results import all_pairs, new_all_pairs, paired_tables, read_adaptive

ROOT = Path(__file__).resolve().parents[1]


class NewRunChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def fixture(self, folder, split='a', **overrides):
        args = dict(dataset='cora', backbone='gcn', method='CHROMP', alpha=None, sigma=1.,
                    seed=0, device='cpu', data_dir=self.root, groups=ROOT / 'assets/groups',
                    output=self.root, smoke=False)
        launch = make_plan(Namespace(**{**args, **overrides}))
        launch.update(code_sha256={'train.py': 'b' * 64})
        if launch['group_file']:
            launch.update(group_sha256='c' * 64)
        launch['protocol_sha256'] = protocol_digest(launch)
        path = self.root / folder
        path.mkdir()
        (path / 'launch.json').write_text(json.dumps(launch), encoding='utf-8')
        row = {k: launch[k] for k in ('dataset', 'backbone', 'method', 'sigma', 'seed',
                                     'epochs', 'smoke', 'attack_backend', 'protocol_sha256')}
        row.update(accuracy=.75, split_sha256=split * 64)
        if launch['attack_backend'] == 'adaptive':
            score = dict(validation_auc=.6, orientation=1, test_auc=.43)
            row.update(validation_pair_count=20, test_pair_count=30,
                       attacks={k: score for k in ('correlation', 'whitened_correlation',
                                                    'pair_mlp', 'known_groups')})
            file = path / 'adaptive.json'
        else:
            row.update(raw_auc=.42, auc_sep=.58)
            file = path / 'result.json'
        file.write_text(json.dumps(row), encoding='utf-8')
        return file

    def test_controls_and_main_records_remain_separate(self):
        self.fixture('quick', smoke=True)
        self.fixture('default')
        self.fixture('control', variant='conservative')
        self.fixture('random', variant='random')
        self.fixture('before', variant='initial', dataset='ogbn-arxiv')
        self.fixture('baseline', method='GRASP')
        rows = new_all_pairs(self.root, 'uniform')
        self.assertCountEqual([r['method'] for r in rows['main']], ['CHROMP', 'GRASP'])
        self.assertCountEqual([r['method'] for r in rows['controls']], ['CHROMP-default', 'Matched-random'])
        self.assertEqual(rows['initial'][0]['method'], 'CHROMP-initial')
        with patch('scripts.paper_results.read_csv', side_effect=AssertionError('archive accessed')):
            with self.assertRaisesRegex(ValueError, 'Missing'):
                all_pairs('uniform', self.root)

    def test_paired_records_must_share_a_split(self):
        self.fixture('one')
        self.fixture('two', method='USP', split='d')
        with self.assertRaisesRegex(ValueError, 'Different splits'):
            new_all_pairs(self.root, 'uniform')

    def test_profile_and_protocol_must_match(self):
        file = self.fixture('main')
        with self.assertRaisesRegex(ValueError, 'configuration'):
            new_all_pairs(self.root, 'original')
        row = json.loads(file.read_text(encoding='utf-8'))
        row['protocol_sha256'] = 'f' * 64
        file.write_text(json.dumps(row), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Protocol ID'):
            new_all_pairs(self.root, 'uniform')

    def test_adaptive_reads_new_runs_without_flipping_the_test_auc(self):
        self.fixture('paired', adaptive=True, alpha=.5)
        self.fixture('quick', adaptive=True, smoke=True)
        rows = list(read_adaptive(self.root))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['alpha'], .5)
        self.assertEqual(rows[0]['correlation'], .43)
        with patch('scripts.paper_results.read_csv', side_effect=AssertionError('archive accessed')):
            with self.assertRaisesRegex(ValueError, 'Missing'):
                paired_tables('adaptive', rows)

    def test_adaptive_validates_the_launch_before_aggregation(self):
        file = self.fixture('paired', adaptive=True).with_name('launch.json')
        launch = json.loads(file.read_text(encoding='utf-8'))
        launch['normalization'] = 'uniform'
        file.write_text(json.dumps(launch), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'adaptive configuration'):
            list(read_adaptive(self.root))

    def test_average_ranks_for_new_sweeps_with_ties(self):
        points = [dict(dataset='cora', sigma=1., J=i, raw_auc_pct=y, auc_sep_pct=y)
                  for i, y in enumerate([60, 70, 70, 80])]
        self.assertAlmostEqual(structure_fits(points)[0]['raw_spearman'], (9 / 10) ** .5)
        for row in points:
            row['raw_auc_pct'] = 50
        self.assertIsNone(structure_fits(points)[0]['raw_spearman'])
