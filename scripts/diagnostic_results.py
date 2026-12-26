"""Export diagnostic tables and figure coordinates with Python 3.11+, offline."""
import argparse
import csv
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostics.comparisons import gap, timing, tradeoff
from diagnostics.development import development
from diagnostics.reference import BACKBONES, SIGMAS, use_measurements
from diagnostics.stopping import paths, stopping, trajectory
from scripts.paper_results import LARGE, all_pairs
from scripts.verify_data import verify_checksums

STUDIES = ('stopping', 'development', 'gap', 'tradeoff', 'timing', 'merge')


def first_merge(profile, folder=None):
    """The error bars use paired changes; marginal SDs cannot reconstruct them."""
    runs = all_pairs(profile, folder)
    after, before = runs['CHROMP'], runs['CHROMP-initial']
    rows = []
    for model in BACKBONES:
        for sigma in SIGMAS:
            keys = [(LARGE, model, sigma, seed) for seed in range(5)]
            row = dict(backbone=model, sigma=sigma)
            for field in ('sep', 'acc'):
                change = [100 * (after[k][field] - before[k][field]) for k in keys]
                row[field + '_delta_pp'] = fmean(change)
                row[field + '_sd_pp'] = stdev(change)
            rows.append(row)
    return rows


def collect(studies=STUDIES):
    report = {}
    if set(studies) & {'stopping', 'development', 'timing'}:
        partitions = paths()
    if 'stopping' in studies or 'development' in studies:
        sweep = trajectory(partitions)
    if 'stopping' in studies:
        report.update(stopping(partitions), figure_S2=sweep)
    if 'development' in studies:
        report.update(development(partitions, sweep))
    if 'gap' in studies:
        report.update(gap())
    if 'tradeoff' in studies:
        report.update(tradeoff())
    if 'timing' in studies:
        report.update(timing(partitions))
    if 'merge' in studies:
        report.update(figure_4=first_merge('uniform'), figure_S3=first_merge('original'))
    return report


def export(report, directory):
    directory.mkdir(parents=True, exist_ok=False)
    for name, rows in report.items():
        with (directory / (name + '.csv')).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=STUDIES, help='default: all six studies')
    parser.add_argument('--output', type=Path, help='new directory for full-precision CSVs')
    parser.add_argument('--inputs', type=Path, help='one complete study directory from python -m experiments')
    parser.add_argument('--plots', action='store_true', help='also save figures (requires Matplotlib)')
    args = parser.parse_args()
    if args.plots and not args.output:
        parser.error('--plots requires --output')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if args.plots:
        try:
            from scripts.plot_diagnostics import plot
        except ModuleNotFoundError as error:
            if error.name != 'matplotlib':
                raise
            parser.error('Install Matplotlib for --plots or omit it to export only CSV files.')

    try:
        if args.inputs:
            from experiments.protocol import measurements
            if not args.study:
                parser.error('--inputs requires a single --study')
            if args.study == 'merge':
                report = dict(figure_4=first_merge('uniform', args.inputs / 'uniform'),
                              figure_S3=first_merge('original', args.inputs / 'original'))
            else:
                kind = 'fixed' if args.study in ('stopping', 'development') else args.study
                with use_measurements(measurements(args.inputs, kind)):
                    report = collect([args.study])
        else:
            print(f'Checked {verify_checksums()} files.')
            report = collect([args.study] if args.study else STUDIES)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for name, rows in report.items():
        print(f'{name:24} {len(rows):3} rows')
    if 'table_S_VI' in report:
        print('\nTable S-VI (%)          R_E     R_N    gain  AUC_sep  Val.ACC')
        for r in report['table_S_VI']:
            print(f"{r['rule']:19} {r['edge_pct']:7.2f} {r['nonedge_pct']:7.2f}"
                  f" {r['gain_pct']:7.2f} {r['auc_sep_pct']:8.2f} {r['validation_acc_pct']:8.2f}")
        ci = report['stopping_ci'][0]
        print(f"Endpoint minus knee: {ci['mean_pp']:+.5f} pp, paired 95% CI "
              f"[{ci['lower_pp']:.3f}, {ci['upper_pp']:.3f}] pp")
    for r in report.get('gap_effects', []):
        print(f"GAP {r['placement']}, CHROMP minus GRASP: AUC_sep {r['delta_auc_pp']:+.2f} pp,"
              f" ACC {r['delta_acc_pp']:+.2f} pp")
    if args.output:
        export(report, args.output)
        if args.plots:
            plot(report, args.output)
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
