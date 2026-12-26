"""Paper-level guards for the normalization profiles and independent paired cohorts."""
from argparse import Namespace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.replication import evaluate
from main import make_plan
from model import MPNNs
from scripts.make_main_grid import grid, MAIN, ORIGINAL
from scripts.paper_results import check_shared, comparison_tables, paired_tables, read_csv


def plan(**overrides):
    args = dict(dataset='cora', backbone='gcn', method='CHROMP', alpha=None, sigma=1., seed=0,
                device='cpu', data_dir=ROOT/'data', groups=ROOT/'assets/groups',
                output=ROOT/'runs', smoke=False)
    args.update(overrides)
    return make_plan(Namespace(**args))


class LaunchChecks(unittest.TestCase):
    def test_profiles_differ_only_in_normalization(self):
        self.assertEqual(MAIN.keys(), ORIGINAL.keys())
        for dataset, profiles in MAIN.items():
            for backbone, profile in profiles.items():
                self.assertEqual(profile, dict(ORIGINAL[dataset][backbone], ln=True, bn=False))
                current = plan(dataset=dataset, backbone=backbone)
                old = plan(dataset=dataset, backbone=backbone, profile='original')
                self.assertNotEqual(current['work_dir'], old['work_dir'])
                self.assertIn('--ln', current['training_args'])
                self.assertNotIn('--bn', current['training_args'])
                self.assertIn('--defence_limit', current['training_args'])
                self.assertEqual('--ln' in old['training_args'], old['profile']['ln'])
                self.assertEqual('--bn' in old['training_args'], old['profile']['bn'])

    def test_every_layer_is_normalized_but_only_the_last_gets_noise(self):
        for backbone in ('gcn', 'gat'):
            model = MPNNs(4, 8, 2, local_layers=3, res=True, ln=True, bn=False,
                          gnn=backbone, defence_sigma=1.5, defence_limit=True)
            self.assertEqual(model.get_layer_noise_sigmas(), [0., 0., 1.5])
            seen = []
            for norm in model.lns:
                norm.register_forward_hook(lambda module, args, value: seen.append(module))
            nodes = torch.arange(8)
            model.eval()
            with torch.no_grad():
                model(torch.ones(8, 4), torch.stack((nodes, nodes.roll(1))))
            self.assertEqual(seen, list(model.lns))

    def test_commands_are_unique_and_resolve_to_the_right_profiles(self):
        paths, commands = set(), set()
        for study, size in [('main', 1170), ('controls', 640), ('initial', 40),
                            ('adaptive', 320), ('replication', 400)]:
            paired = study in ('adaptive', 'replication')
            for profile in (['original'] if paired else ['uniform', 'original']):
                rows = list(grid(study, profile))
                self.assertEqual(len(rows), size)
                for job in rows:
                    self.assertNotIn(job['command'], commands)
                    commands.add(job['command'])
                    self.assertIn(f'--output runs/{study if paired else profile}', job['command'])
                    if job['seed'] != 0:
                        continue
                    args = {k: job[k] for k in ('dataset', 'backbone', 'method', 'alpha',
                                                'sigma', 'seed', 'profile', 'variant')}
                    entry = plan(**args, adaptive=study == 'adaptive', replication=study == 'replication')
                    if entry['group_file']:
                        self.assertTrue(Path(entry['group_file']).is_file())
                    self.assertEqual(entry['epochs'], job['epochs'])
                    self.assertEqual(entry['normalization'], profile)
                    self.assertNotIn(entry['work_dir'], paths)
                    paths.add(entry['work_dir'])
        self.assertEqual(len(commands), 4420)
        self.assertEqual(len(paths), 884)

    def test_partitions_and_first_merge(self):
        def groups(name):
            labels = np.load(ROOT / 'assets/groups' / (name + '.npy'), allow_pickle=False)
            self.assertEqual(labels.ndim, 1)
            self.assertTrue(np.array_equal(np.unique(labels), np.arange(labels.max() + 1)))
            return labels

        for dataset in MAIN:
            selected = groups(dataset)
            if dataset == 'ogbn-arxiv':
                initial = groups(dataset + '_initial')
                self.assertEqual((initial.max(), selected.max()), (32, 31))
                pairs = np.unique(np.column_stack((initial, selected)), axis=0)
                self.assertEqual(len(pairs), 33)
                self.assertEqual(sorted(np.bincount(pairs[:, 1])), [1] * 31 + [2])
            else:
                randomized = groups(dataset + '_random')
                self.assertEqual(len(groups(dataset + '_conservative')), len(selected))
                self.assertFalse(np.array_equal(selected, randomized))
                self.assertEqual(sorted(np.bincount(selected)), sorted(np.bincount(randomized)))

    def test_studies_cannot_be_substituted(self):
        self.assertEqual(plan(replication=True)['profile'], ORIGINAL['cora']['gcn'])
        self.assertEqual(plan(adaptive=True)['profile'], ORIGINAL['cora']['gcn'])
        for args in [dict(adaptive=True, profile='uniform'), dict(replication=True, sigma=.5),
                     dict(replication=True, adaptive=True), dict(replication=True, alpha=.25),
                     dict(replication=True, dataset='ogbn-arxiv'), dict(variant='initial'),
                     dict(variant='conservative', method='USP'), dict(variant='random', alpha=.75)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(**args)


class PaperChecks(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'reference').is_dir(), 'Optional reference archive not installed')
    def test_matched_all_pairs_comparisons(self):
        self.assertEqual(check_shared(), dict(main=390, controls=240))
        result = comparison_tables('uniform')
        full = result['relative_to_grasp']
        self.assertEqual(full['all']['lower_auc_runs'], 310)
        self.assertEqual(full['all']['lower_auc_cells'], 64)
        for name, auc, acc in [('all', -8.53, -.03), ('ogbn-arxiv', -12.28, .75),
                               ('conservative', -7.67, -.03), ('random', .80, -.03)]:
            self.assertEqual(round(full[name]['delta_auc_pp'], 2), auc)
            self.assertEqual(round(full[name]['delta_accuracy_pp'], 2), acc)
        orig = comparison_tables('original')['relative_to_grasp']
        self.assertEqual(round(orig['all']['delta_auc_pp'], 2), -8.02)
        self.assertEqual(round(orig['ogbn-arxiv']['delta_auc_pp'], 2), -11.29)
        merge = result['merged_minus_initial']
        self.assertEqual(merge['all']['lower_auc_runs'], 37)
        self.assertEqual(merge['all']['lower_auc_cells'], 8)
        self.assertEqual(round(merge['all']['delta_auc_pp'], 2), -2.45)
        self.assertEqual(round(merge['same_host']['delta_auc_pp'], 2), -1.97)

    @unittest.skipUnless((ROOT / 'reference').is_dir(), 'Optional reference archive not installed')
    def test_replication_is_separate_from_the_earlier_releases(self):
        for study, delta in [('adaptive', 25.15), ('replication', 24.61)]:
            data = paired_tables(study)
            self.assertEqual(round(data['pure_minus_half_pp']['whitened_correlation'], 2), delta)
        table = data['means_pct']['all']
        self.assertEqual(table['A050']['k_recovered_count'], 5)
        self.assertEqual(round(table['A050']['estimated_groups'], 2), 71.51)
        self.assertEqual(round(table['USP']['pair_mlp'], 2), 84.12)
        self.assertEqual(round(data['pure_minus_half_pp']['sign_min'], 2), 24.58)
        self.assertEqual(round(data['pure_minus_half_pp']['sign_max'], 2), 24.62)
        rows = read_csv('replication_per_seed.csv')
        for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], study='adaptive')] + rows[1:],
                    [dict(rows[0], pairs_sha256='a'*64)] + rows[1:]]:
            with self.assertRaises(ValueError):
                paired_tables('replication', bad)

    def test_replication_on_one_small_synthetic_release(self):
        nodes = torch.arange(45)
        edges = torch.stack((nodes, nodes.roll(1)))
        x = torch.randn(45, 8, generator=torch.Generator().manual_seed(42))
        split = dict(train=nodes[:15], valid=nodes[15:30], test=nodes[30:])
        output = evaluate(x, edges, split, nodes % 3)
        self.assertEqual(output['k'], 3)
        self.assertEqual(output['test_pair_count'], 28)
        self.assertEqual(len(output['sign_trials']), 20)
        self.assertEqual(set(output['attacks']), {'correlation', 'whitened_correlation', 'pair_mlp',
                         'zca_correlation', 'whitened_cosine', 'estimated_groups', 'known_k', 'known_groups'})
        for row in [*output['attacks'].values(), *output['sign_trials']]:
            self.assertEqual(row['orientation'], 1 if row['validation_auc'] >= .5 else -1)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            evaluate(x, edges, dict(split, test=split['valid']))
