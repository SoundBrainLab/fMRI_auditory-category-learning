#!/usr/bin/env python
''' Figure 5, striatum–cortex coupling (gPPI):
(a) background coupling and (b) coupling during the sound between each dorsal striatal seed (caudate:
    aCAU, pCAU; putamen: aPUT, pPUT) and primary auditory cortex, by group;
(c) the caudate target switch: caudate coupling with IFG − with primary auditory cortex, and the putamen
    control, per participant.

Reads the per-seed ROI tables on the cluster (ppi_roi.py --gather: roi-values_ppi-seed-<seed>) and, from
the repo, the statistics ppi_two_group.ipynb saved in 06_univariate/results/ppi/
(ppi_striatal-division_group_difference.tsv, ppi_target-switch.tsv).

Example: python fig5_coupling.py
'''
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_style as fs
import group_stats as gs
import multivariate_data as mvd

SEED_X = {'aCAU': 0, 'pCAU': 1, 'aPUT': 2.6, 'pPUT': 3.6}
PPI_STATS = os.path.join(fs.REPO, '06_univariate', 'results', 'ppi')
COMPOSITE_NETWORK = 'auditory-composite'


def load(group_dir):
    values = []
    for seed in SEED_X:
        df = mvd.add_composites(gs.load_roi_values(os.path.join(group_dir, f'roi-values_ppi-seed-{seed}'),
                                                   networks=('auditory',), contrasts=('seed', 'ppisound')))
        df = df[(df.network == COMPOSITE_NETWORK) & df.region.isin(['Primary', 'IFG'])]
        # per participant: hemispheres, then stages, averaged (as ppi_two_group.ipynb's per_participant)
        per = (gs.bilateral_mean(df).groupby(['contrast', 'region', 'participant_id', 'participant_group'],
                                             as_index=False).beta.mean())
        values.append(per.assign(seed_roi=seed))
    values = pd.concat(values, ignore_index=True)
    division = pd.read_csv(os.path.join(PPI_STATS, 'ppi_striatal-division_group_difference.tsv'), sep='\t')
    switch = pd.read_csv(os.path.join(PPI_STATS, 'ppi_target-switch.tsv'), sep='\t')
    return values, division, switch


def seed_panel(ax, values, contrast, division, title):
    sub = values[(values.contrast == contrast) & (values.region == 'Primary')]
    for i, (seed, x0) in enumerate(SEED_X.items()):
        v = sub[sub.seed_roi == seed]
        fs.group_strip(ax, {g: v.loc[v.participant_group == g, 'beta'] for g in fs.GROUPS}, x0=x0, width=0.8,
                       seed=i, size=10)
    fs.zero_line(ax)
    ax.set_xticks(list(SEED_X.values()), list(SEED_X))
    for x, name in ((0.5, 'caudate'), (3.1, 'putamen')):
        ax.text(x, -0.16, name, transform=ax.get_xaxis_transform(), ha='center', fontsize=7.5, color='0.3')
    stat = division[(division.score == 'caudate − putamen') & (division.contrast == contrast)
                    & (division.region == 'Primary')].iloc[0]
    ax.set_title(f'{title}\n(caudate − putamen) × group:\n{fs.stat_text(d=stat.d, q=stat.q)}', fontsize=7.5)


def switch_panel(ax, values, switch):
    bg = values[values.contrast == 'seed'].pivot_table(index=['participant_id', 'participant_group'],
                                                       columns=['seed_roi', 'region'], values='beta')
    scores = {'Caudate': (bg['aCAU'] + bg['pCAU']) / 2, 'Putamen': (bg['aPUT'] + bg['pPUT']) / 2}
    for i, (name, w) in enumerate(scores.items()):
        s = (w['IFG'] - w['Primary']).reset_index(name='score')
        fs.group_strip(ax, {g: s.loc[s.participant_group == g, 'score'] for g in fs.GROUPS}, x0=i * 1.7,
                       width=0.8, seed=10 + i, size=12)
        stat = switch[switch.score.str.startswith(name.lower())].iloc[0]
        ax.text(i * 1.7, 1.0, fs.stat_text(d=stat.d, p=stat.permutation_p, perm=True).replace(', ', '\n'), ha='center', va='bottom',
                transform=ax.get_xaxis_transform(), fontsize=6.5, color='0.25')
    fs.zero_line(ax)
    ax.set_xticks([0, 1.7], list(scores))
    ax.set_xlim(-0.75, 2.45)
    ax.set_ylabel('Background coupling,\nIFG − primary auditory (β)')
    ax.set_title('Target switch\n\n', fontsize=7.5)


def plot(values, division, switch):
    fs.setup()
    fig = plt.figure(figsize=(7.2, 3.1))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.3, 1.05], wspace=0.6)
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[i]) for i in range(3))
    seed_panel(ax_a, values, 'seed', division, 'Background coupling\nwith primary auditory cortex')
    seed_panel(ax_b, values, 'ppisound', division, 'Coupling during the sound\nwith primary auditory cortex')
    ax_a.set_ylabel('PPI β (stages, hemispheres averaged)')
    switch_panel(ax_c, values, switch)
    fs.group_legend(fig, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.2))
    for ax, letter in zip((ax_a, ax_b, ax_c), 'abc'):
        fs.panel_letter(ax, letter, x=-0.25 if ax is not ax_c else -0.45, y=1.25)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--group_dir', default=fs.NILEARN_GROUP_DIR)
    args = parser.parse_args()
    fs.save(plot(*load(args.group_dir)), '5_coupling')


if __name__ == '__main__':
    main()
