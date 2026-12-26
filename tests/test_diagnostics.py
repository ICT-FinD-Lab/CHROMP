"""Offline checks for cohort boundaries, published precision and report generation."""
import csv
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostics.comparisons import matched_gap
from diagnostics.reference import GRAPHS, check_grid, group, load
from diagnostics.stopping import select
from scripts.diagnostic_results import collect, export


@unittest.skipUnless((ROOT / 'reference').is_dir(), 'Optional reference archive not installed')
class DiagnosticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = collect()

    def test_stopping_uses_feasible_prefix_and_equal_graph_weights(self):
        points = self.report['figure_S2']
        self.assertEqual(len(points), 278)
        self.assertEqual(sum(p['feasible'] for p in points), 118)
        self.assertEqual(sum(p['groups'] == 1 for p in points), 8)
        choices = self.report['stopping_by_graph']
        self.assertEqual(len(choices), 8 * 13)
        for g, path in group(points, 'dataset').items():
            end = max(p['step'] for p in path if p['feasible'])
            for r in (v for v in choices if v['dataset'] == g):
                if r['rule'] == 'uniform':
                    self.assertIsNone(r['step'])
                else:
                    self.assertLessEqual(r['step'], end)
        table = {r['rule']: r for r in self.report['table_S_VI']}
        self.assertEqual(len(table), 13)
        self.assertAlmostEqual(table['uniform']['auc_sep_pct'], 62.52, places=2)
        self.assertAlmostEqual(table['knee_0.5']['gain_pct'], 95.15, places=2)
        self.assertAlmostEqual(table['max_J']['gain_pct'], 54.80, places=2)
        ci, = self.report['stopping_ci']
        self.assertEqual(ci['seeds'], 50)
        self.assertAlmostEqual(ci['mean_pp'], table['endpoint']['auc_sep_pct'] -
                               table['knee_0.5']['auc_sep_pct'])
        self.assertAlmostEqual(ci['lower_pp'], -.024, places=3)
        self.assertAlmostEqual(ci['upper_pp'], .023, places=3)

    def test_earliest_ties_and_excluded_extension(self):
        path = [dict(r_edge=e, r_nonedge=n, feasible=f)
                for e, n, f in [(0., .25, 1), (.25, .5, 1), (.5, .75, 1), (.5, 1., 0)]]
        chosen, gains = select(path)
        self.assertEqual(chosen['max_J'], 0)
        self.assertEqual(chosen['knee_1'], 0)
        self.assertEqual(gains, [0., .5, 1.])
        self.assertEqual(chosen, select(path[:-1])[0])

    def test_development_uses_five_draws_per_cell(self):
        check_grid(load('development.csv'), dataset=('cora', 'citeseer', 'amazon-computer'),
                   setting=[r['setting'] for r in self.report['table_S_III']] + ['grasp', 'matched'],
                   backbone=('gcn', 'gat'), sigma=(.5, 1., 1.5, 2.), seed=range(5))
        components = {r['variant']: r for r in self.report['table_V']}
        self.assertEqual(len(components), 7)
        self.assertAlmostEqual(components['random_merge']['auc_sep_pct'], 60.15, places=2)
        self.assertAlmostEqual(components['max_J']['auc_sep_pct'], 59.53, places=2)
        sensitivity = self.report['table_S_III']
        self.assertEqual([round(r['auc_sep_pct'], 2) for r in sensitivity],
                         [59.79, 59.55, 60.15, 59.56, 59.70, 59.63, 60.27, 59.60])
        self.assertEqual(len(self.report['figure_5']), 27)
        self.assertAlmostEqual(sensitivity[1]['max_cell_pct'], 84.32, places=2)

    def test_structure_and_raw_gcn_sweep(self):
        points = self.report['figure_6']
        self.assertEqual(len(points), 42)
        self.assertTrue(any(r['raw_auc_pct'] < 50 for r in points))
        self.assertTrue(all(r['auc_sep_pct'] >= 50 for r in points))
        ranks = [r['raw_spearman'] for r in self.report['structure_fits']]
        self.assertAlmostEqual(min(ranks), -1.)
        self.assertAlmostEqual(max(ranks), -.88, places=2)
        sweep = self.report['figure_7_chromp']
        self.assertEqual(len(sweep), 201)
        self.assertAlmostEqual(min(r['raw_auc_pct'] for r in sweep), 35.30, places=2)

    def test_gap_keeps_placements_separate(self):
        chosen = [r['placement'] for r in self.report['gap_validation'] if r['selected']]
        self.assertEqual(chosen, ['release'])
        self.assertEqual(len(self.report['figure_S1_chromp']), 15)
        release, aggregation = self.report['gap_effects']
        self.assertLess(release['max_vs_clean_pp'], 0)
        self.assertGreater(aggregation['min_vs_clean_pp'], 0)
        for row, auc, acc in [(release, -6.10, -.07), (aggregation, -.25, .53)]:
            self.assertEqual(row['cells'], 12)
            self.assertAlmostEqual(row['delta_auc_pp'], auc, places=2)
            self.assertAlmostEqual(row['delta_acc_pp'], acc, places=2)
        records = [r for r in load('gap.csv') if r['placement'] == 'release']
        records[0]['encoder_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            matched_gap(records, range(101, 106))

    def test_merge_error_bars_are_paired(self):
        for key, sd in [('figure_4', 1.92837784), ('figure_S3', 1.30966892)]:
            rows = self.report[key]
            self.assertEqual(len(rows), 8)
            self.assertAlmostEqual(rows[0]['sep_sd_pp'], sd)

    def test_distinct_timing_protocols(self):
        fixed, full = self.report['table_VI'], self.report['table_S_XI']
        self.assertEqual(len(full), len(GRAPHS))
        self.assertAlmostEqual(fixed[0]['seconds'], .059, places=3)
        self.assertAlmostEqual(full[0]['total_seconds'], 1.077, places=3)
        self.assertAlmostEqual(fixed[0]['J'], .3422, places=4)

    def test_duplicate_or_missing_draw_is_not_an_average(self):
        one = {'backbone': 'gat', 'seed': 0}
        for rows in ([one], [one, one]):
            with self.assertRaises(ValueError):
                check_grid(rows, backbone=['gat'], seed=range(2))

    @unittest.skipUnless(find_spec('matplotlib'), 'Optional Matplotlib dependency')
    def test_plot_export_covers_each_figure(self):
        from scripts.plot_diagnostics import plot
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            plot(self.report, path)
            expected = {key for key in self.report if key.startswith('figure_')}
            self.assertEqual({p.stem for p in path.glob('*.pdf')}, expected)
            for name in expected:
                self.assertTrue((path / f'{name}.pdf').read_bytes().startswith(b'%PDF-'))

    def test_isolated_cli_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'figures'
            cmd = [sys.executable, '-I', '-S', str(ROOT / 'scripts/diagnostic_results.py'),
                   '--study', 'gap', '--output', str(out)]
            run = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            with (out / 'figure_8.csv').open(encoding='utf-8', newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 45)
            self.assertFalse((out / 'table_V.csv').exists())
            with self.assertRaises(FileExistsError):
                export(self.report, out)


if __name__ == '__main__':
    unittest.main()
