#!/usr/bin/env python
''' Figure 2, sound responses: (a) auditory cortex and (b) medial prefrontal maps of learners − natives,
(c) each group's sound response vs. baseline per auditory, IFG and striatal region (what both groups share),
(d) vmPFC (FMC) per participant. (Posterior STG per participant is in Figure 3g, next to its tone information.)

Maps (a, b) are separate PNGs (3D surface renders; as SVG they run to 100+ MB), to be placed with
the plot panels when the figure is assembled:
  figures/2a_sound_group-diff-map_auditory.png, 2b_sound_group-diff-map_medial-pfc.png
  figures/2_sound.{png,svg}   (c, d)

Reads the ROI tables (extract_roi_values.py, scrubbed-splitfb) and, if present,
stats_two-group/group_difference_stage-avg.tsv from group_level_two_group.ipynb (recomputed otherwise).

Map labels: check they don't overlap; move them with AUDITORY_LABEL_OFFSETS / PFC_LABEL_OFFSETS.
Maps are cropped to the drawn content; '* q < .05' is written under the colour bar.

Example: python fig2_sound.py            # add --no_maps to skip the surface renders
'''
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_style as fs
import group_stats as gs

AUDITORY = ['HG', 'PP', 'PT', 'STGa', 'STGp', 'ParsOp', 'ParsTri']   # network 'auditory' includes IFG
IFG = ('ParsOp', 'ParsTri')
STRIATUM = ['aCAU', 'pCAU', 'aPUT', 'pPUT', 'NAc-core', 'NAc-shell']
VLIM = 4   # shared colour scale for every learners − natives map
# (dx, dy, dz) in mm on the inflated mesh; y = anterior, z = superior. Starting guesses: check the render
AUDITORY_LABEL_OFFSETS = {'PP': (0, 4, 7), 'STGa': (0, 0, -8), 'PT': (0, -6, 7), 'HG': (0, 0, 4),
                          'STGp': (0, -8, -5), 'R-ParsOp': (0, -6, 5)}
PFC_LABEL_OFFSETS = {'OFC': (0, -8, -5), 'FMC': (0, 4, 6)}


def load(roi_dir, stats_dir):
    df = gs.load_roi_values(roi_dir, contrasts=('sound',))
    fpath = os.path.join(stats_dir, 'group_difference_stage-avg.tsv')
    if os.path.exists(fpath):
        group_diff = pd.read_csv(fpath, sep='\t')
    else:
        print('not found, recomputing:', fpath)
        group_diff = gs.group_difference_tests(df, contrasts=('sound',))
    return df, group_diff[group_diff.contrast == 'sound'], gs.baseline_tests(df)


def baseline_panel(ax, means, baseline):
    ''' each group's mean +/- 95% CI per region; filled = q < .05 vs. 0 (FDR within group x network) '''
    rows = [('auditory', r) for r in AUDITORY] + [('tian-S2', r) for r in STRIATUM]
    y = {}
    for i, key in enumerate(rows):
        y[key] = -(i + (0.6 if key[1] in IFG else 0) + (1.2 if key[0] == 'tian-S2' else 0))
    for k, group in enumerate(fs.GROUPS):
        for key in rows:
            v = means[(means.network == key[0]) & (means.region == key[1]) & (means.participant_group == group)].beta
            if not len(v):
                continue
            q = baseline[(baseline.network == key[0]) & (baseline.region == key[1])
                         & (baseline.participant_group == group)].q
            sig = len(q) and q.iloc[0] < .05
            yy = y[key] + (0.17 if k == 0 else -0.17)
            ax.errorbar(v.mean(), yy, xerr=fs.ci95(v), fmt='o', ms=4.5, color=fs.COLORS[group],
                        mfc=fs.COLORS[group] if sig else 'white', mew=1.1, elinewidth=1.1, capsize=0)
    ax.axvline(0, color='0.6', lw=0.8, zorder=0)
    ax.set_yticks(list(y.values()), [r for _, r in rows])
    ax.set_ylim(min(y.values()) - 0.7, 0.7)
    for name, ys in (('auditory', [y[k] for k in rows if k[0] == 'auditory' and k[1] not in IFG]),
                     ('IFG', [y[k] for k in rows if k[1] in IFG]),
                     ('striatum', [y[k] for k in rows if k[0] == 'tian-S2'])):
        ax.text(-0.42, np.mean(ys), name, transform=ax.get_yaxis_transform(), rotation=90, va='center',
                ha='center', fontsize=7.5, color='0.35')
    ax.set_xlabel('Response to sound (β, mean ± 95% CI)')
    ax.set_title('Sound vs. baseline, each group')
    handles = [plt.Line2D([], [], marker='o', ls='', color=fs.COLORS[g], label=fs.LABELS[g]) for g in fs.GROUPS]
    handles.append(plt.Line2D([], [], marker='o', ls='', color='0.3', mfc='white', label='hollow: q ≥ .05'))
    ax.legend(handles=handles, frameon=False, loc='lower right', fontsize=6.5, handletextpad=0.2)


def strip_panel(ax, means, group_diff, network, region, title):
    v = means[(means.network == network) & (means.region == region)]
    fs.group_strip(ax, {g: v.loc[v.participant_group == g, 'beta'] for g in fs.GROUPS}, width=1.6,
                   seed=len(region))
    fs.zero_line(ax, ls='--')
    ax.set_xticks([-0.4, 0.4], [fs.LABELS[g] for g in fs.GROUPS])
    ax.set_xlim(-0.8, 0.8)
    stat = group_diff[(group_diff.network == network) & (group_diff.region == region)]
    note = fs.stat_text(d=stat.d.iloc[0], q=stat.q.iloc[0]) if len(stat) else ''
    ax.set_title(f'{title}\n{note}')
    ax.set_ylabel('Response to sound (β)')


def plot_panels(df, group_diff, baseline):
    fs.setup()
    means = gs.subject_means(df)
    fig = plt.figure(figsize=(5.6, 3.8))
    gsp = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.55)
    ax_c, ax_d = (fig.add_subplot(gsp[i]) for i in range(2))
    baseline_panel(ax_c, means, baseline)
    strip_panel(ax_d, means, group_diff, 'pfc', 'FMC', 'vmPFC (FMC)')
    for ax, letter in zip((ax_c, ax_d), 'cd'):
        fs.panel_letter(ax, letter, x=-0.35 if ax is ax_c else -0.45)
    return fig


def render_maps(df, group_diff, masks_dir):
    from nilearn import datasets
    from roi_surface_plotting import build_mask_path_dict, plot_roi_surface_stat

    fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    region_hemis = df[['network', 'region', 'region_hemi']].drop_duplicates()
    for network, views, name, offsets in (('auditory', ('lateral',), 'auditory', AUDITORY_LABEL_OFFSETS),
                                          ('pfc', ('medial',), 'medial-pfc', PFC_LABEL_OFFSETS)):
        sub = group_diff[group_diff.network == network].set_index('region')
        names = region_hemis[(region_hemis.network == network) & region_hemis.region.isin(sub.index)]
        stat = {rh: sub.loc[r, 't'] for r, rh in zip(names.region, names.region_hemi)}
        significant = [rh for r, rh in zip(names.region, names.region_hemi) if sub.loc[r, 'q'] < .05]
        mask_paths = build_mask_path_dict(list(stat), masks_dir, network, 'MNI152NLin2009cAsym')
        fig = plot_roi_surface_stat(stat, mask_paths, fsaverage=fsaverage, vlim=VLIM, views=views,
                                    title=None, highlight=significant,
                                    cbar_label='learners − natives (t)', hemi_prefix_labels=False,
                                    label_offsets=offsets, label_fontsize=8)
        for ax in fig.axes:
            if ax.name == '3d':
                ax.set_title('')   # hemisphere is obvious from the view; titles only add white space
        cbar_ax = fig.axes[-1]
        cbar_ax.text(0.5, -0.08, '* q < .05', transform=cbar_ax.transAxes, ha='center', va='top', fontsize=8)
        fname = f'2{"a" if network == "auditory" else "b"}_sound_group-diff-map_{name}'
        fs.save(fig, fname, exts=('png',))
        plt.close(fig)
        crop_whitespace(os.path.join(fs.FIG_DIR, f'{fname}.png'))


def crop_whitespace(fpath, margin=20, threshold=250):
    ''' crop a rendered map to its non-white content (3D axes leave wide white bands) '''
    from PIL import Image
    img = Image.open(fpath)
    gray = np.asarray(img.convert('L'))
    rows, cols = np.where(gray < threshold)
    if not len(rows):
        return
    box = (max(cols.min() - margin, 0), max(rows.min() - margin, 0),
           min(cols.max() + margin, gray.shape[1]), min(rows.max() + margin, gray.shape[0]))
    img.crop(box).save(fpath, dpi=img.info.get('dpi', (300, 300)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--roi_dir', default=fs.ROI_DIR)
    parser.add_argument('--stats_dir', default=fs.UNIVARIATE_STATS_DIR)
    parser.add_argument('--masks_dir', default=os.path.join(os.path.dirname(fs.NILEARN_GROUP_DIR), 'masks'))
    parser.add_argument('--no_maps', action='store_true')
    args = parser.parse_args()

    df, group_diff, baseline = load(args.roi_dir, args.stats_dir)
    fs.save(plot_panels(df, group_diff, baseline), '2_sound')
    if not args.no_maps:
        render_maps(df, group_diff, args.masks_dir)


if __name__ == '__main__':
    main()
