#!/usr/bin/env python
''' Figure 2, sound responses: (a) auditory cortex map of learners − natives, (b) each group's sound response
vs. baseline per auditory, IFG and striatal region (what both groups share; a bracket and '*' mark regions where
learners and natives differ, hemisphere-averaged q < .05). Posterior STG per participant is in
Figure 3g, next to its tone information.

Supplementary (prefrontal; not part of the main argument): (a) medial PFC map of learners − natives, (b) each
group's sound response vs. baseline per PFC region, (c) vmPFC (FMC) per participant -- learners' sound-evoked
deactivation, read as default-mode deactivation with the higher task demands for learners.

Maps are separate PNGs (3D surface renders; as SVG they run to 100+ MB), to be placed with the plot panels
when the figures are assembled:
  figures/2a_sound_group-diff-map_auditory.png, 2_sound.{png,svg} (b)
  figures/supp_sound_pfc_group-diff-map_medial.png, supp_sound_pfc.{png,svg} (b, c)

Reads the ROI tables (extract_roi_values.py, scrubbed-splitfb) and, if present,
stats_two-group/group_difference_stage-avg.tsv from group_level_two_group.ipynb (recomputed otherwise).

Map labels: check they don't overlap; move them with AUDITORY_LABEL_OFFSETS / PFC_LABEL_OFFSETS.
Maps are cropped to the drawn content; '* q < .05' is written under the colour bar.
Map colours: each hemisphere's own learners − natives t (stages averaged), written with per-hemisphere FDR q
to stats_two-group/group_difference_stage-avg_by-hemisphere_sound.tsv. Stars: the hemisphere-averaged test
(group_difference_stage-avg.tsv, as in the plot panels and the text), shown on both hemispheres.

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


def baseline_panel(ax, means, baseline, rows, sections, gap_before=(), group_diff=None):
    ''' each group's mean +/- 95% CI per region; filled = q < .05 vs. 0 (FDR within group x network).
    rows: [(network, region)]; sections: [(label, [rows])] bracket labels; gap_before: rows preceded by a gap.
    group_diff: hemisphere-averaged learners − natives tests; rows with q < .05 get a bracket and '*' '''
    y, offset = {}, 0.0
    for i, key in enumerate(rows):
        offset += 0.8 if key in gap_before else 0
        y[key] = -(i + offset)
    right_end = {}   # per row: largest mean + CI over both groups, for the group-difference bracket
    for k, group in enumerate(fs.GROUPS):
        for key in rows:
            v = means[(means.network == key[0]) & (means.region == key[1]) & (means.participant_group == group)].beta
            if not len(v):
                continue
            q = baseline[(baseline.network == key[0]) & (baseline.region == key[1])
                         & (baseline.participant_group == group)].q
            sig = len(q) and q.iloc[0] < .05
            yy = y[key] + (0.17 if k == 0 else -0.17)
            right_end[key] = max(right_end.get(key, -np.inf), v.mean() + fs.ci95(v))
            ax.errorbar(v.mean(), yy, xerr=fs.ci95(v), fmt='o', ms=4.5, color=fs.COLORS[group],
                        mfc=fs.COLORS[group] if sig else 'white', mew=1.1, elinewidth=1.1, capsize=0)
    ax.axvline(0, color='0.6', lw=0.8, zorder=0)
    marked = False
    if group_diff is not None:
        span = np.ptp(ax.get_xlim())
        for key in rows:
            stat = group_diff[(group_diff.network == key[0]) & (group_diff.region == key[1])]
            if key in right_end and len(stat) and stat.q.iloc[0] < .05:
                x = right_end[key] + 0.04 * span
                ax.plot([x - 0.015 * span, x, x, x - 0.015 * span],
                        [y[key] + 0.17, y[key] + 0.17, y[key] - 0.17, y[key] - 0.17], color='0.15', lw=0.8)
                ax.text(x + 0.012 * span, y[key], '*', ha='left', va='center', fontsize=10, color='0.15')
                marked = True
    ax.set_yticks(list(y.values()), [r for _, r in rows])
    ax.set_ylim(min(y.values()) - 0.7, 0.7)
    for name, keys in sections:
        ax.text(-0.36, np.mean([y[k] for k in keys]), name, transform=ax.get_yaxis_transform(), rotation=90,
                va='center', ha='center', fontsize=7.5, color='0.35')
    ax.set_xlabel('Response to sound (β, mean ± 95% CI)')
    ax.set_title('Sound vs. baseline, each group')
    handles = [plt.Line2D([], [], marker='o', ls='', color=fs.COLORS[g], label=fs.LABELS[g]) for g in fs.GROUPS]
    handles.append(plt.Line2D([], [], marker='o', ls='', color='0.3', mfc='white', label='hollow: q ≥ .05'))
    if marked:
        handles.append(plt.Line2D([], [], marker='$*$', ls='', ms=6, color='0.15',
                                  label='learners ≠ natives, q < .05'))
    # below the x label so it never covers data
    ax.legend(handles=handles, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2,
              fontsize=6.5, handletextpad=0.2, columnspacing=1.2)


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
    ''' main Figure 2b '''
    fs.setup()
    means = gs.subject_means(df)
    auditory = [('auditory', r) for r in AUDITORY if r not in IFG]
    ifg = [('auditory', r) for r in IFG]
    striatum = [('tian-S2', r) for r in STRIATUM]
    fig, ax = plt.subplots(figsize=(3.4, 3.8))
    baseline_panel(ax, means, baseline, auditory + ifg + striatum,
                   [('auditory', auditory), ('IFG', ifg), ('striatum', striatum)], gap_before=(ifg[0], striatum[0]),
                   group_diff=group_diff)
    fs.panel_letter(ax, 'b', x=-0.45)
    return fig


def plot_pfc_panels(df, group_diff, baseline):
    ''' supplementary PFC figure, b and c '''
    fs.setup()
    means = gs.subject_means(df)
    pfc = [('pfc', r) for r in sorted(means.loc[means.network == 'pfc', 'region'].unique())]
    fig = plt.figure(figsize=(5.6, 3.4))
    gsp = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.55)
    ax_b, ax_c = (fig.add_subplot(gsp[i]) for i in range(2))
    baseline_panel(ax_b, means, baseline, pfc, [], group_diff=group_diff)
    ax_b.set_title('Sound vs. baseline, each group (PFC)')
    strip_panel(ax_c, means, group_diff, 'pfc', 'FMC', 'vmPFC (FMC)')
    for ax, letter in zip((ax_b, ax_c), 'bc'):
        fs.panel_letter(ax, letter, x=-0.35 if ax is ax_b else -0.45)
    return fig


def hemisphere_group_differences(df, contrast='sound'):
    ''' learners − natives per region x hemisphere (stages averaged per participant): Welch t, d, and
    q FDR-corrected over region x hemisphere within each network. The ROI statistics in the text average
    the hemispheres; the maps show each hemisphere's own test so the two sides can differ. '''
    sub = df[df.contrast == contrast].assign(hemisphere=lambda d: d.region_hemi.str.split('-').str[0])
    per = sub.groupby(['network', 'region', 'region_hemi', 'hemisphere', 'participant_id', 'participant_group'],
                      as_index=False).beta.mean()
    rows = []
    for (network, region, region_hemi, hemisphere), grp in per.groupby(['network', 'region', 'region_hemi',
                                                                         'hemisphere']):
        a = grp.loc[grp.participant_group == fs.GROUPS[0], 'beta'].values
        b = grp.loc[grp.participant_group == fs.GROUPS[1], 'beta'].values
        if len(a) < 2 or len(b) < 2:
            continue
        st = gs.two_group_stats(a, b, n_perms=0)
        rows.append({'network': network, 'region': region, 'region_hemi': region_hemi, 'hemisphere': hemisphere,
                     'contrast': contrast, 'n_learners': len(a), 'n_natives': len(b),
                     't': st['t'], 'p': st['p'], 'd': st['d']})
    out = pd.DataFrame(rows)
    out['q'] = out.groupby('network').p.transform(gs.fdr)
    return out


def render_maps(df, group_diff, masks_dir, stats_dir=None):
    from nilearn import datasets
    from roi_surface_plotting import build_mask_path_dict, plot_roi_surface_stat

    fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    hemi_stats = hemisphere_group_differences(df)
    if stats_dir and os.path.isdir(stats_dir):
        fpath = os.path.join(stats_dir, 'group_difference_stage-avg_by-hemisphere_sound.tsv')
        hemi_stats.to_csv(fpath, sep='\t', index=False)
        print('wrote', fpath)
    for network, views, offsets in (('auditory', ('lateral',), AUDITORY_LABEL_OFFSETS),
                                    ('pfc', ('medial',), PFC_LABEL_OFFSETS)):
        sub = hemi_stats[hemi_stats.network == network]
        stat = dict(zip(sub.region_hemi, sub.t))
        # stars: the hemisphere-averaged test reported in the text (group_diff), marked on both hemispheres
        averaged_sig = set(group_diff.loc[(group_diff.network == network) & (group_diff.q < .05), 'region'])
        significant = list(sub.loc[sub.region.isin(averaged_sig), 'region_hemi'])
        mask_paths = build_mask_path_dict(list(stat), masks_dir, network, 'MNI152NLin2009cAsym')
        fig = plot_roi_surface_stat(stat, mask_paths, fsaverage=fsaverage, vlim=VLIM, views=views,
                                    title=None, highlight=significant,
                                    cbar_label='learners − natives (t)', hemi_prefix_labels=False,
                                    label_offsets=offsets, label_fontsize=8)
        for ax in fig.axes:
            if ax.name == '3d':
                ax.set_title('')   # hemisphere is obvious from the view; titles only add white space
        cbar_ax = fig.axes[-1]
        cbar_ax.text(0.5, -0.08, '* q < .05\n(hemispheres\naveraged)', transform=cbar_ax.transAxes, ha='center', va='top', fontsize=8)
        fname = '2a_sound_group-diff-map_auditory' if network == 'auditory' else 'supp_sound_pfc_group-diff-map_medial'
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
    fs.save(plot_pfc_panels(df, group_diff, baseline), 'supp_sound_pfc')
    if not args.no_maps:
        render_maps(df, group_diff, args.masks_dir, args.stats_dir)


if __name__ == '__main__':
    main()
