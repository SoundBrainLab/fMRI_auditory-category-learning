''' Shared style and panel helpers for the paper figures (09_integration/paper_figures/fig*.py).

One look across figures: learners blue, natives orange (as in every two-group notebook),
plain-English labels, lowercase panel letters, 8 pt text, PNG + SVG into 09_integration/figures/.
'''
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
for sub in ('', '06_univariate', '10_multivariate'):
    path = os.path.join(REPO, sub)
    if path not in sys.path:
        sys.path.insert(0, path)

FIG_DIR = os.environ.get('PAPER_FIG_DIR', os.path.join(REPO, '09_integration', 'figures'))   # override for test runs

# cluster paths (as in the notebooks)
BIDS_DIR = '/ix1/bchandrasekaran/krs228/data/FLT/data_denoised'
NILEARN_GROUP_DIR = os.path.join(BIDS_DIR, 'derivatives', 'nilearn', 'group_space-T1w_fwhm-0.00')
ROI_DIR = os.path.join(NILEARN_GROUP_DIR, 'roi-values_scrubbed-splitfb')
UNIVARIATE_STATS_DIR = os.path.join(NILEARN_GROUP_DIR, 'stats_two-group')

GROUPS = ('non-Mandarin', 'Mandarin')
COLORS = {'non-Mandarin': '#2a6fdb', 'Mandarin': '#d9822b'}
LABELS = {'non-Mandarin': 'Learners', 'Mandarin': 'Natives'}
STAGES = ('early', 'middle', 'final')
STAGE_LABELS = ('Early', 'Middle', 'Final')

REGION_NAMES = {
    'HG': "Heschl's gyrus", 'PT': 'planum temporale', 'PP': 'planum polare',
    'STGa': 'anterior STG', 'STGp': 'posterior STG', 'ParsOp': 'pars opercularis', 'ParsTri': 'pars triangularis',
    'aCAU': 'anterior caudate', 'pCAU': 'posterior caudate', 'aPUT': 'anterior putamen', 'pPUT': 'posterior putamen',
    'NAc-core': 'NAc core', 'NAc-shell': 'NAc shell',
    'FMC': 'vmPFC (FMC)', 'Primary': 'primary auditory', 'Association': 'auditory association', 'IFG': 'IFG',
}


def setup():
    mpl.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'svg.fonttype': 'none', 'figure.dpi': 150, 'savefig.dpi': 300,
    })


def save(fig, name, exts=('png', 'svg'), fig_dir=None):
    fig_dir = fig_dir or FIG_DIR
    os.makedirs(fig_dir, exist_ok=True)
    for ext in exts:
        fig.savefig(os.path.join(fig_dir, f'{name}.{ext}'), bbox_inches='tight')
    print('saved', os.path.join(fig_dir, name), exts)


def panel_letter(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')


def p_text(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


def stat_text(d=None, p=None, q=None, perm=False):
    ''' "d = -1.16, q = .028" style annotation '''
    parts = []
    if d is not None and np.isfinite(d):
        parts.append(f'd = {d:.2f}')
    if q is not None and np.isfinite(q):
        parts.append(p_text(q).replace('p', 'q', 1))
    elif p is not None and np.isfinite(p):
        parts.append(p_text(p).replace('p', 'p$_{perm}$', 1) if perm else p_text(p))
    return ', '.join(parts)


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan
    return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def group_strip(ax, values, x0=0.0, width=0.8, seed=0, size=14, show_mean=True):
    ''' per-participant points for both groups at x0 -/+ width/4, with mean +/- 95% CI.
    values: {group: array} '''
    rng = np.random.default_rng(seed)
    for k, group in enumerate(GROUPS):
        v = np.asarray(values.get(group, []), float)
        v = v[np.isfinite(v)]
        x = x0 + (k - 0.5) * width / 2
        ax.scatter(x + rng.uniform(-width / 10, width / 10, len(v)), v, s=size, color=COLORS[group], alpha=0.55,
                   linewidths=0, zorder=2)
        if show_mean and len(v) > 1:
            ax.errorbar(x, v.mean(), yerr=ci95(v), fmt='o', ms=5.5, color=COLORS[group], mec='0.1', mew=0.8,
                        ecolor='0.1', elinewidth=1.2, capsize=0, zorder=3)


def stage_lines(ax, per_stage, participants=True, dodge=0.06):
    ''' per_stage: {group: DataFrame, participants x STAGES}. Faint participant lines and the
    group mean +/- SEM, dodged so the error bars don't overlap '''
    for k, group in enumerate(g for g in GROUPS if g in per_stage):
        wide = per_stage[group].reindex(columns=list(STAGES))
        offset = (k - 0.5) * 2 * dodge if len(per_stage) > 1 else 0
        if participants:
            for _, row in wide.iterrows():
                ax.plot(np.arange(3) + offset, row.values, color=COLORS[group], alpha=0.18, lw=0.7, zorder=1)
        ax.errorbar(np.arange(3) + offset, wide.mean(), yerr=wide.sem(), marker='o', ms=4.5, lw=1.8, capsize=2.5,
                    color=COLORS[group], label=f'{LABELS[group]} (n = {len(wide.dropna())})', zorder=3)
    ax.set_xticks(range(3), STAGE_LABELS)
    ax.set_xlim(-0.35, 2.35)


def zero_line(ax, **kw):
    ax.axhline(0, color='0.6', lw=0.8, zorder=0, **kw)


def group_legend(fig_or_ax, **kw):
    handles = [mpl.lines.Line2D([], [], marker='o', ls='', color=COLORS[g], label=LABELS[g]) for g in GROUPS]
    return fig_or_ax.legend(handles=handles, frameon=False, **kw)
