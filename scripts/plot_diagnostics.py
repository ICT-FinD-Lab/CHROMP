"""Optional vector plots from the same in-memory rows as the CSV export."""
from string import ascii_lowercase

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from diagnostics.comparisons import GAP_GRAPHS, METHODS
from diagnostics.reference import DEV, GRAPHS, group

NAMES = dict(zip(GRAPHS, ('Cora', 'CiteSeer', 'PubMed', 'Computer', 'Photo', 'CS', 'Physics', 'WikiCS')))
COLORS = ('#2166ac', '#ce5b21', '#00816c')
MARKS = ('o', 's', '^')
AUC = r'$\mathrm{AUC}_{\mathrm{sep}}$ (%)'


def panels(nrows, ncols, width=3.15, height=2.35):
    return plt.subplots(nrows, ncols, figsize=(ncols * width, nrows * height),
                        squeeze=False, layout='constrained')


def legend(fig, labels):
    handles = [Line2D([], [], color=c, marker=m, label=text)
               for text, c, m in zip(labels, COLORS, MARKS)]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(labels), frameon=False)


def series(ax, data, x, y, i):
    rows = sorted(data, key=lambda r: r[x])
    ax.plot([r[x] for r in rows], [r[y] for r in rows], color=COLORS[i],
            marker=MARKS[i], linestyle=('-', '--', '-.')[i])


def paired(data):
    fig, axes = panels(1, 2, width=3.55)
    for ax, field, label in zip(axes[0], ('sep', 'acc'), ('Change in AUC$_{sep}$', 'Change in accuracy')):
        ax.axhline(0, color='.55', lw=.7)
        for i, (model, rows) in enumerate(group(data, 'backbone').items()):
            ax.errorbar([r['sigma'] + (2 * i - 1) * .035 for r in rows],
                        [r[field + '_delta_pp'] for r in rows],
                        yerr=[r[field + '_sd_pp'] for r in rows], color=COLORS[i],
                        marker=MARKS[i], capsize=3, linestyle='none', label=model.upper())
        ax.set(xlabel=r'Noise $\sigma$', ylabel=label + ' (pp)', xticks=(.5, 1, 1.5, 2))
        ax.margins(x=.14)
    axes[0, 0].legend(frameon=False, ncol=2)
    return fig


def sensitivity(data):
    fig, axes = panels(2, 2, width=3.8, height=2.25)
    lookup = {(r['dataset'], r['setting']): r['auc_sep_pct'] for r in data}
    dimensions = [
        (r'Global cap $\tau_E$', (.01, .05, .08), ('global_001', 'conservative', 'global_008')),
        (r'Knee weight $\rho$', (.5, .75, 1.), ('knee_050', 'knee_075', 'conservative')),
        (r'Tail cap $\tau_Q$', (.1, .25), ('tail_010', 'conservative'))]
    for i, (title, ticks, settings) in enumerate(dimensions):
        ax = axes.flat[i]
        for j, g in enumerate(DEV):
            ax.plot(ticks, [lookup[g, s] for s in settings], color=COLORS[j], marker=MARKS[j])
        ax.set(xlabel=f'({ascii_lowercase[i]}) {title}', xticks=ticks, ylabel=AUC)
        ax.get_xticklabels()[settings.index('conservative')].set_fontweight('bold')
    ax = axes[1, 1]
    ax.set_axis_off()
    cells = [[NAMES[g]] + [f'{lookup[g, s]:.2f}' for s in ('grasp', 'both_caps', 'selected')] for g in DEV]
    summary = ax.table(cellText=cells, colLabels=['Graph', 'GRASP', 'Both caps', 'Selected'],
                       colWidths=[.26, .21, .28, .24], cellLoc='center', loc='center', edges='horizontal')
    summary.auto_set_font_size(False)
    summary.set_fontsize(8.5)
    summary.scale(1, 1.45)
    ax.set_title('(d) Joint settings · ' + AUC)
    legend(fig, [NAMES[g] for g in DEV])
    return fig


def structure(data, fits):
    fig, axes = panels(3, 2, width=3.55, height=2.35)
    by_graph = group(data, 'dataset')
    lines = {(r['dataset'], r['sigma']): r for r in fits}
    for j, g in enumerate(reversed(DEV)):
        rows = by_graph[g]
        for i, (metric, label) in enumerate([('raw_auc_pct', 'Raw AUC (%)'), ('auc_sep_pct', AUC)]):
            ax = axes[j, i]
            correlations = []
            for n, (s, cell) in enumerate(sorted(group(rows, 'sigma').items())):
                fit = lines[g, s]
                x = [r['J'] for r in cell]
                ax.scatter(x, [r[metric] for r in cell], color=COLORS[n], marker=MARKS[n], s=22)
                ends = [min(x), max(x)]
                line = [fit[metric + '_slope'] * v + fit[metric + '_intercept'] for v in ends]
                ax.plot(ends, line, color=COLORS[n], linewidth=.9, ls='--')
                rho = fit['raw_spearman']
                correlations.append(f'{rho:.2f}' if rho is not None else 'n/a')
            low, high = ax.get_ylim()
            if low < 50 < high:
                ax.axhline(50, color='.4', ls=':', lw=1)
            panel = ascii_lowercase[j] + ("'" if i else '')
            title = f'({panel}) {NAMES[g]}'
            if i == 0:
                title += '   $r_s$: ' + ', '.join(correlations)
            ax.set(title=title, xlabel='Structural contrast $J$', ylabel=label)
    handles = [Line2D([], [], color=COLORS[i], marker=MARKS[i], linestyle='none',
                      label=rf'$\sigma={i+1}$') for i in range(2)]
    fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False)
    return fig


def tradeoff(data):
    fig, axes = panels(1, 5, width=2.55, height=2.65)
    for ax, (g, rows) in zip(axes[0], group(data, 'dataset').items()):
        ax.scatter([r['raw_auc_pct'] for r in rows], [r['test_acc_pct'] for r in rows],
                   s=19, c=COLORS[2], alpha=.85)
        ax.set(title=NAMES[g], xlabel='Raw AUC (%)')
    axes[0, 0].set_ylabel('Test accuracy (%)')
    fig.suptitle('CHROMP · GCN sweep')
    return fig


def gap(data, readouts=False):
    fig, axes = panels(2, 3)
    groups = group(data, 'dataset')
    for j, g in enumerate(GAP_GRAPHS):
        rows = groups[g]
        by_method = {} if readouts else group(rows, 'method')
        methods = [rows] if readouts else [by_method[m] for m in METHODS]
        for i, (metric, label) in enumerate([('auc_sep_pct', AUC), ('test_acc_pct', 'Test accuracy (%)')]):
            ax = axes[i, j]
            for n, cell in enumerate(methods):
                series(ax, cell, 'sigma', metric, n)
            ax.set(ylabel=label, xticks=(0, .5, 1, 1.5, 2))
            if i == 0:
                ax.set_title(NAMES[g])
            else:
                ax.set_xlabel(r'Noise $\sigma$')
    if readouts:
        fig.suptitle('GAP+CHROMP · Alternative readouts')
    else:
        legend(fig, METHODS)
    return fig


def sweep(data):
    fig, axes = panels(4, 2, width=4.4, height=2.15)
    groups = group(data, 'dataset')
    order = ('cora', 'citeseer', 'amazon-computer', 'amazon-photo', 'pubmed',
             'coauthor-cs', 'coauthor-physics', 'wikics')
    for i, (ax, g) in enumerate(zip(axes.flat, order)):
        rows = groups[g]
        steps = [r['step'] for r in rows]
        twin = ax.twinx()
        twin.grid(False)
        ax.plot(steps, [r['auc_sep_pct'] / 100 for r in rows], color=COLORS[0], marker='o')
        twin.plot(steps, [r['validation_acc_pct'] for r in rows], color='#ca363d', marker='s', ls='--')
        ax.set_title(f'({ascii_lowercase[i]}) {NAMES[g]}')
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        ax.set_ylabel(r'$\mathrm{AUC}_{\mathrm{sep}}$', color=COLORS[0])
        twin.set_ylabel('Validation accuracy (%)', color='#ca363d')
        ax.tick_params(axis='y', colors=COLORS[0])
        twin.tick_params(axis='y', colors='#ca363d')
        if i >= 6:
            ax.set_xlabel('Merge step')
    return fig


def plot(report, directory):
    functions = {'figure_4': paired, 'figure_5': sensitivity,
                 'figure_6': lambda rows: structure(rows, report['structure_fits']),
                 'figure_7_chromp': tradeoff, 'figure_8': gap, 'figure_9': gap,
                 'figure_S1_chromp': lambda rows: gap(rows, readouts=True),
                 'figure_S2': sweep, 'figure_S3': paired}
    with plt.rc_context({'font.size': 9, 'axes.titlesize': 10, 'axes.grid': True,
                         'axes.axisbelow': True, 'grid.alpha': .22, 'lines.markersize': 3.3,
                         'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'axes.formatter.useoffset': False}):
        for name, draw in functions.items():
            if name in report:
                fig = draw(report[name])
                fig.savefig(directory / f'{name}.pdf', metadata={'CreationDate': None})
                plt.close(fig)
