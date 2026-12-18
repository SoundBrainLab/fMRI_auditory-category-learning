#!/usr/bin/env python
''' Figure 4, feedback in the striatum:
(a-c) response to correct feedback by learning stage, both groups: anterior caudate, anterior putamen,
      and caudate − putamen (the planned learner-specific test);
(d-f) learners: correct − wrong feedback by stage, same three;
(g-i) robustness of the learners' caudate − putamen decline (f): leave-one-out, exact sign-flip
      permutation, bootstrap.
Supplementary: learners' correct − wrong, final − early, on the striatal schematic (same colour scale as
the sound maps), figures/supp_feedback_correct-vs-wrong_learners_striatal-map.png.

Reads the ROI tables (extract_roi_values.py, scrubbed-splitfb) and, if present,
stats_two-group/planned_trend_group_tests.tsv (group_level_two_group.ipynb section 4; recomputed otherwise).

Example: python fig4_feedback.py           # --no_map to skip the striatal schematic
'''
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import fig_style as fs
import group_stats as gs

TITLES = {'aCAU': 'Anterior caudate', 'aPUT': 'Anterior putamen', 'diff': 'Caudate − putamen'}
VLIM = 4   # as the sound maps (fig2_sound.py)


def load(roi_dir, stats_dir):
    df = gs.load_roi_values(roi_dir, networks=('tian-S2',), contrasts=('fbcorrect', 'fbcorrectvswrong'))
    fpath = os.path.join(stats_dir, 'planned_trend_group_tests.tsv')
    if os.path.exists(fpath):
        planned = pd.read_csv(fpath, sep='\t')
    else:
        print('not found, recomputing:', fpath)
        trends = gs.subject_trends(df)
        planned = gs.trend_group_difference(gs.differential_trend(trends, 'fbcorrect', 'aCAU', 'aPUT'),
                                            'fbcorrect', 'aCAU-minus-aPUT')
    return df, planned


def per_stage(df, contrast):
    ''' {column: {group: participants x stages}} for aCAU, aPUT and their difference '''
    bilat = gs.bilateral_mean(df[(df.contrast == contrast) & df.region.isin(['aCAU', 'aPUT'])])
    wide = bilat.pivot_table(index=['participant_id', 'participant_group', 'learning_stage'],
                             columns='region', values='beta')
    wide['diff'] = wide.aCAU - wide.aPUT
    out = {}
    for column in TITLES:
        out[column] = {g: wide.xs(g, level='participant_group')[column].unstack('learning_stage')
                       .reindex(columns=list(fs.STAGES)).dropna()
                       for g in fs.GROUPS if g in wide.index.get_level_values('participant_group')}
    return out


def plot(df, planned, n_boot=10000, seed=0):
    from plot_robustness_checks import _panel_bootstrap, _panel_loso, _panel_permutation, sign_flip_null_means

    fs.setup()
    fig = plt.figure(figsize=(7.2, 6.9))
    grid = fig.add_gridspec(3, 3, hspace=0.72, wspace=0.45, height_ratios=[1, 1, 0.8])
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(3)])

    # (a-c) correct feedback, both groups
    correct = per_stage(df, 'fbcorrect')
    for ax, column in zip(axes[0], TITLES):
        fs.stage_lines(ax, correct[column])
        fs.zero_line(ax)
        ax.set_title(TITLES[column])
    axes[0, 1].sharey(axes[0, 0])
    axes[0, 0].set_ylabel('Response to correct feedback (β)')
    test = planned[(planned.region == 'aCAU-minus-aPUT') & planned.test.str.contains(' - ')].iloc[0]
    axes[0, 2].set_title(f'{TITLES["diff"]}\ntrend, learners − natives:\n{test.estimate:.2f}, '
                         f'{fs.p_text(test.permutation_p).replace("p", "p$_{perm}$", 1)}', fontsize=7.5)
    fs.group_legend(fig, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.95))

    # (d-f) learners, correct - wrong
    cvw = per_stage(df[df.participant_group == 'non-Mandarin'], 'fbcorrectvswrong')
    for ax, column in zip(axes[1], TITLES):
        fs.stage_lines(ax, {'non-Mandarin': cvw[column]['non-Mandarin']})
        fs.zero_line(ax)
        ax.set_title(TITLES[column])
    axes[1, 1].sharey(axes[1, 0])
    axes[1, 0].set_ylabel('Learners:\ncorrect − wrong feedback (β)')
    diff = cvw['diff']['non-Mandarin']
    trend = (diff.final - diff.early).values   # [-1, 0, 1] weights
    t, p = stats.ttest_1samp(trend, 0)
    axes[1, 2].set_title(f'{TITLES["diff"]}\ntrend: t({len(trend) - 1}) = {t:.2f}, {fs.p_text(p)}',
                         fontsize=7.5)

    # (g-i) robustness of the learners' caudate - putamen trend
    _panel_loso(axes[2, 0], trend)
    _panel_permutation(axes[2, 1], trend)
    null_means = sign_flip_null_means(trend)
    p_exact = float(np.mean(np.abs(null_means) >= abs(trend.mean()) - 1e-12))
    axes[2, 1].set_title(f'exact {fs.p_text(p_exact)} ({len(null_means)} perms)')
    _panel_bootstrap(axes[2, 2], trend, n_boot, np.random.default_rng(seed))
    for ax in axes[2]:
        ax.title.set_fontsize(6.5)
        ax.xaxis.label.set_fontsize(7)
        for text in ax.texts:
            text.set_fontsize(6.5)
    axes[2, 0].set_xlabel('t without each learner')
    axes[2, 1].set_xlabel('Sign-flip null (mean trend)')
    axes[2, 2].set_xlabel('Bootstrap mean trend')

    for ax, letter in zip(axes.flat, 'abcdefghi'):
        fs.panel_letter(ax, letter, x=-0.62 if ax in axes[:2, 0] else -0.42, y=1.1)
    fig.text(0.5, axes[2, 1].get_position().y1 + 0.055, 'Robustness of the learners\' caudate − putamen decline (f)',
             ha='center', fontsize=8.5)
    return fig


def render_map(df, masks_dir):
    ''' learners' correct - wrong, final vs. early, paired t per region and hemisphere '''
    import sys
    sys.path.insert(0, fs.REPO)
    from roi_surface_plotting import build_mask_path_dict
    from striatal_roi_plotting import plot_striatal_roi_stat

    learners = df[(df.participant_group == 'non-Mandarin') & (df.contrast == 'fbcorrectvswrong')]
    wide = learners.pivot_table(index=['participant_id', 'region_hemi'], columns='learning_stage', values='beta')
    stat, significant, rows = {}, [], []
    for region_hemi, sub in wide.groupby(level='region_hemi'):
        sub = sub[['early', 'final']].dropna()
        t, p = stats.ttest_rel(sub.final, sub.early)
        stat[region_hemi] = t
        rows.append((region_hemi, p))
    q = gs.fdr([p for _, p in rows])
    significant = [rh for (rh, _), qq in zip(rows, q) if qq < .05]
    groups = {'Caudate': ['aCAU', 'pCAU'], 'Putamen': ['aPUT', 'pPUT'], 'NAc': ['NAc-core', 'NAc-shell']}
    mask_paths = build_mask_path_dict(list(stat), masks_dir, 'tian-S2', 'MNI152NLin2009cAsym')
    fig = plot_striatal_roi_stat(stat, mask_paths, groups, vlim=VLIM, highlight=significant,
                                 title='Learners: correct − wrong feedback, final − early',
                                 cbar_label='final − early (paired t)')
    fs.save(fig, 'supp_feedback_correct-vs-wrong_learners_striatal-map')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--roi_dir', default=fs.ROI_DIR)
    parser.add_argument('--stats_dir', default=fs.UNIVARIATE_STATS_DIR)
    parser.add_argument('--masks_dir', default=os.path.join(os.path.dirname(fs.NILEARN_GROUP_DIR), 'masks'))
    parser.add_argument('--no_map', action='store_true')
    args = parser.parse_args()

    df, planned = load(args.roi_dir, args.stats_dir)
    fs.save(plot(df, planned), '4_feedback')
    if not args.no_map:
        render_map(df, args.masks_dir)


if __name__ == '__main__':
    main()
