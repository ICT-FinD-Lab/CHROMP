"""End-to-end CPU fixtures for the additional studies, with no graph or result downloads."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from diagnostics.reference import group, load, use_measurements
from experiments.__main__ import main, run
from experiments.fixed import paired_auc
from experiments.gap import release_noise
from experiments.graphs import config, tiny_graph
from experiments.protocol import STUDIES, check, jobs, measurements, name, save
from experiments.readouts import propagate, ridge


class ProtocolChecks(unittest.TestCase):
    def test_complete_job_grids_are_unique(self):
        for study, size in zip(STUDIES, (8, 8, 47, 201), strict=True):
            cases = list(jobs(study))
            self.assertEqual(len(cases), size)
            self.assertEqual(len({name(job) for job in cases}), size)
        self.assertEqual(Counter(x['cohort'] for x in jobs('gap')),
                         dict(validation=2, release=15, aggregation=15, readouts=15))
        self.assertEqual(sum(len(x) for x in config('merge_seeds').values()), 300)
        self.assertEqual(len(config('sensitivity')['grid']), 30)
        self.assertEqual(len(config('sensitivity')['report']), 8)

    def test_dry_run_filters_without_loading_data(self):
        out = StringIO()
        argv = ['experiments', 'tradeoff', '--dataset', 'cora', '--dry-run']
        with patch('sys.argv', argv), redirect_stdout(out), patch('experiments.__main__.execute') as execute:
            main()
        execute.assert_not_called()
        self.assertEqual(len(json.loads(out.getvalue())['jobs']), 42)

    def test_resume_checks_content_and_does_not_mix_with_reference(self):
        meta = dict(study='fixed', smoke=False)
        job = next(jobs('fixed'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            location = root / name(job)
            (root / 'study.json').write_text(json.dumps(meta))
            record = dict(**meta, job=job)
            save(location, record, {'trajectory.csv.gz': [dict(step=1, raw_auc=.4)]})
            self.assertEqual(list(check(location, record)), ['trajectory.csv.gz'])
            with use_measurements({'trajectory.csv.gz': [location / 'trajectory.csv.gz']}):
                self.assertEqual(load('trajectory.csv.gz')[0]['sep'], .6)
                with self.assertRaisesRegex(ValueError, 'Missing generated'):
                    load('merge_path.csv')
            with self.assertRaisesRegex(ValueError, 'Missing job'):
                measurements(root, 'fixed')
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                check(location, dict(record, smoke=True))
            (location / 'trajectory.csv.gz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed'):
                check(location, record)

    def test_synthetic_jobs_never_count_as_paper_results(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / 'study.json').write_text(json.dumps(dict(study='fixed', smoke=True)))
            with self.assertRaisesRegex(ValueError, 'full fixed'):
                measurements(Path(tmp), 'fixed')


class GenerationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        cls.reports = {}
        with redirect_stdout(StringIO()):
            for study in STUDIES:
                for job in jobs(study, smoke=True):
                    graph = tiny_graph(job['dataset'])
                    cls.reports[study, name(job)] = run(study, graph, 'cpu', True, job)

    def test_stopping_draws_do_not_enter_the_extended_tail(self):
        report = self.reports['fixed', 'cora']
        points = report['merge_path.csv']
        last = points[-1]
        self.assertEqual((last['groups'], last['feasible']), (1, 0))
        self.assertEqual(len(report['trajectory.csv.gz']), len(points) * 4)
        self.assertEqual(len(report['stopping.csv.gz']), sum(p['feasible'] for p in points) * 4)
        self.assertEqual({r['seed'] for r in report['stopping.csv.gz']}, {1000, 1001})
        self.assertEqual({r['seed'] for r in report['trajectory.csv.gz']}, {0, 1})
        self.assertEqual(len(report['random_scores.csv.gz']), 8)
        self.assertEqual(len({r['setting'] for r in report['development.csv']}), 10)
        self.assertEqual(len(self.reports['timing', 'cora']['permutations.csv']), 2)
        self.assertEqual(len(self.reports['tradeoff', 'cora-s1']['gcn_sweep.csv']), 1)

    def test_rank_auc_counts_ties_as_half(self):
        x = torch.ones(6, 5)
        pairs = torch.tensor([[0, 1, 2, 3], [2, 4, 3, 5]])
        self.assertEqual(float(paired_auc(x, pairs)), .5)
        x = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.], [1., 0.], [1., 0.]])
        self.assertEqual(float(paired_auc(x, pairs)), 1.)

    def test_matched_gap_blocks_and_validation_arms(self):
        for block in ('release-101', 'aggregation-0'):
            rows = self.reports['gap', 'amazon-photo-' + block]['gap.csv']
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({r['encoder_sha256'] for r in rows}), 1)
            clean = group(rows, 'sigma')[0.]
            self.assertEqual(len({(r['test_acc'], r['raw_auc']) for r in clean}), 1)
        rows = self.reports['gap', 'amazon-photo-validation-13']['gap_validation.csv']
        self.assertEqual(len(rows), 12)
        self.assertTrue(all('test_acc' not in row for row in rows))
        self.assertEqual(len(group(rows, 'placement')), 3)

    def test_noise_draws_and_readouts(self):
        labels = torch.tensor([0, 1, 0])
        z = release_noise(labels, 12, 'GAP+CHROMP', 1., 3)
        self.assertTrue(torch.equal(z[0], z[2]))
        self.assertFalse(torch.equal(z[0], z[1]))
        for dataset in ('amazon-photo', 'coauthor-physics', 'wikics'):
            rows = self.reports['gap', dataset + '-readouts-1101']['gap_readouts.csv']
            self.assertEqual([row['sigma'] for row in rows], [0., 1.])
            self.assertTrue(all(0 <= row['test_acc'] <= 1 and 0 <= row['raw_auc'] <= 1 for row in rows))

    def test_readouts_ignore_nontraining_labels(self):
        graph = tiny_graph('wikics')
        train = graph.split()['train']
        y = graph.y.clone()
        y[len(train):] = (y[len(train):] + 1) % 3
        probs = ridge(graph.x, train, graph.y, 3)
        self.assertTrue(torch.equal(ridge(graph.x, train, y, 3), probs))
        p = propagate(graph.x, probs, train, y)
        self.assertTrue(torch.equal(p, propagate(graph.x, probs, train, graph.y)))
        self.assertTrue(torch.allclose(p.sum(1), torch.ones(graph.n), atol=1e-5))
