#!/usr/bin/env python
''' Figure 3, tone information in cortex (RSA; decoding goes to the supplement):
(a) tone fit (RSA, categorical tone model) per participant in the three planned composites (stages, hemispheres averaged);
(b-d) tone fit by learning stage per composite;
(e-h) activation vs. information in superior temporal cortex: sound response and tone fit, anterior and
      posterior STG (natives respond more; learners carry more tone information). Tone-fit q: FDR over
      STGa and STGp.
Stats: q throughout. (a) the notebook's planned family; (e, g) the univariate ROI family; (f, h) and the
supplementary grid FDR-corrected here (f, h over the two STG regions; supplement within each measure over
the three composites).
Supplementary:
  supp_tone-info_controls: per composite, tone-across-talker decoding, talker fit, talker-across-tone
      decoding, tone − talker fit, mean cross-validated distance, cvsignal, tone fit on correct trials only;
  supp_tone-info_decoding_by-stage: tone-across-talker decoding by stage.

Reads (cluster) FLT2's per-subject RDMs, decoding and dimensionality outputs through
10_multivariate/multivariate_data.py exactly as rsa_two_group.ipynb section 9 does, the univariate ROI
tables, and the notebook's tone-information_planned.tsv for the planned statistics (recomputed if absent).
Needs rsatoolbox (as the RSA notebook).

Example: python fig3_tone_information.py
'''
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_style as fs
import group_stats as gs

COMPOSITES = ('Primary', 'Association', 'IFG')
STG = ('STGa', 'STGp')
TITLE = {'Primary': 'Primary auditory', 'Association': 'Auditory association', 'IFG': 'IFG',
         'STGa': 'Anterior STG', 'STGp': 'Posterior STG'}
RDM_VARIANT = 'crossnobis-noiseshrinkage_cv-rep'
MEASURE_LABELS = {
    'tone_fit': 'Tone fit (τ$_a$)', 'talker_fit': 'Talker fit (τ$_a$)',
    'tone_across_talker': 'Tone decoding\nacross talkers (− chance)',
    'talker_across_tone': 'Talker decoding\nacross tones (− chance)',
    'tone_minus_talker_fit': 'Tone − talker fit', 'mean_distance': 'Mean distance\n(signal)',
    'cvsignal': 'cvsignal\n(signal)', 'tone_fit_correct': 'Tone fit,\ncorrect trials only',
}
SUPP_MEASURES = ('tone_across_talker', 'talker_fit', 'talker_across_tone', 'tone_minus_talker_fit',
                 'mean_distance', 'cvsignal', 'tone_fit_correct')


def load(bids_dir, roi_dir, stats_dir):
    ''' returns info_stage: participant x region x stage x measure (hemispheres averaged; column `beta`),
    sound: participant x region (STGa, STGp; stages, hemispheres averaged), planned stats, sound stats '''
    import multivariate_data as mvd
    glm_dir = os.path.join(mvd.DERIV_DIR, mvd.GLMSINGLE_DIRNAME)
    rdm_dir = os.path.join(glm_dir, f'rsa-roi_glmsingle_rdmcalc-{RDM_VARIANT}')
    dec_dir = os.path.join(glm_dir, 'decoding_generalization')
    regions = list(COMPOSITES) + list(STG)

    participants = mvd.load_participants(bids_dir)
    rdms = mvd.load_subject_rdms(rdm_dir, participants)
    parts = [mvd.add_composites(mvd.model_fits(rdms, participants, method='tau-a')),
             mvd.add_composites(mvd.mean_distance(rdms, participants)),
             mvd.add_composites(mvd.load_decoding(dec_dir, participants)).drop(columns='n_voxels')]
    try:
        parts.append(mvd.add_composites(mvd.load_dimensionality(
            os.path.join(glm_dir, 'representational_dimensionality'), participants, 'cvsignal')))
    except FileNotFoundError as err:
        print('no cvsignal:', err)
    correct_dir = rdm_dir + '_trials-correct'
    if os.path.isdir(correct_dir):
        correct = mvd.add_composites(mvd.model_fits(mvd.load_subject_rdms(correct_dir, participants), participants,
                                                    method='tau-a'))
        parts.append(correct[correct.contrast == 'tone_fit'].assign(contrast='tone_fit_correct'))
    long = pd.concat(parts, ignore_index=True)
    info_stage = gs.bilateral_mean(long[long.region.isin(regions)])

    uni = gs.load_roi_values(roi_dir, networks=('auditory',), contrasts=('sound',))
    sound = gs.subject_means(uni[uni.region.isin(STG)])

    rsa_stats = os.path.join(glm_dir, 'stats_two-group', f'rsa_{RDM_VARIANT}', 'tone-information_planned.tsv')
    planned = pd.read_csv(rsa_stats, sep='\t') if os.path.exists(rsa_stats) else None
    uni_stats = os.path.join(stats_dir, 'group_difference_stage-avg.tsv')
    sound_stats = pd.read_csv(uni_stats, sep='\t') if os.path.exists(uni_stats) else None
    return info_stage, sound, planned, sound_stats


def per_participant(info_stage):
    ''' stages averaged: participant x region rows, one column per measure '''
    info = (info_stage.groupby(['participant_id', 'participant_group', 'region', 'contrast']).beta.mean()
            .unstack('contrast').reset_index())
    if {'tone_fit', 'talker_fit'} <= set(info.columns):
        info['tone_minus_talker_fit'] = info.tone_fit - info.talker_fit
    return info


def two_group(values, n_perms=10000):
    a = np.asarray(values.get('non-Mandarin', []), float)
    b = np.asarray(values.get('Mandarin', []), float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return gs.two_group_stats(a, b, n_perms=n_perms, rng=np.random.default_rng(0))


def group_values(data, column):
    return {g: data.loc[data.participant_group == g, column] for g in fs.GROUPS}


def fdr_notes(tests, n_perms=10000):
    ''' tests: {key: {group: values}} -> {key: "d = .., q = .."}, permutation p FDR-corrected over the keys '''
    results = {key: two_group(values, n_perms=n_perms) for key, values in tests.items()}
    q = gs.fdr([r['permutation_p'] for r in results.values()])
    return {key: fs.stat_text(d=r['d'], q=qq) for (key, r), qq in zip(results.items(), q)}


def strip(ax, data, column, x0=0.0, seed=0, note=''):
    fs.group_strip(ax, group_values(data, column), x0=x0, width=0.9, seed=seed, size=10)
    ax.text(x0, 1.0, note.replace(', ', '\n'), transform=ax.get_xaxis_transform(), ha='center', va='bottom',
            fontsize=6.3, color='0.25')


def plot_main(info_stage, sound, planned, sound_stats, n_perms=10000):
    fs.setup()
    info = per_participant(info_stage)
    fig = plt.figure(figsize=(7.2, 5.8))
    top = fig.add_gridspec(1, 4, left=0.08, right=0.98, top=0.86, bottom=0.56, width_ratios=[1.9, 1, 1, 1],
                           wspace=0.55)
    bottom = fig.add_gridspec(1, 4, left=0.08, right=0.98, top=0.37, bottom=0.07, wspace=0.6)

    # (a) planned composites, per participant
    ax_a = fig.add_subplot(top[0])
    for i, region in enumerate(COMPOSITES):
        note = None
        if planned is not None:
            row = planned[(planned.measure == 'tone_fit') & (planned.region == region)]
            if len(row):
                note = fs.stat_text(d=row.d.iloc[0], q=row.q.iloc[0])
        if note is None:   # planned table missing: FDR over the three composites, as the notebook does
            note = fdr_notes({r: group_values(info[info.region == r], 'tone_fit') for r in COMPOSITES},
                             n_perms=n_perms)[region]
        strip(ax_a, info[info.region == region], 'tone_fit', x0=i * 1.5, seed=i, note=note)
    fs.zero_line(ax_a)
    ax_a.set_xticks([i * 1.5 for i in range(3)], ['Primary', 'Association', 'IFG'])
    ax_a.set_xlim(-0.65, 3.65)
    ax_a.set_ylabel(MEASURE_LABELS['tone_fit'])
    ax_a.set_title('Tone information (RSA)\n\n')

    # (b-d) by stage
    axes_stage = [fig.add_subplot(top[1])]
    axes_stage += [fig.add_subplot(top[i + 1], sharey=axes_stage[0]) for i in range(1, 3)]   # autoscale over all
    tone = info_stage[info_stage.contrast == 'tone_fit']
    for ax, region in zip(axes_stage, COMPOSITES):
        sub = tone[tone.region == region]
        fs.stage_lines(ax, {g: sub[sub.participant_group == g].pivot(index='participant_id',
                                                                     columns='learning_stage', values='beta')
                            for g in fs.GROUPS})
        fs.zero_line(ax)
        ax.set_title(TITLE[region])
        if ax is not axes_stage[0]:
            ax.tick_params(labelleft=False)
    axes_stage[0].set_ylabel(MEASURE_LABELS['tone_fit'])
    fs.group_legend(fig, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0))

    # (e-h) activation vs. information, STGa and STGp
    axes_stg = [fig.add_subplot(bottom[i]) for i in range(4)]
    stg_notes = fdr_notes({r: group_values(info[info.region == r], 'tone_fit') for r in STG}, n_perms=n_perms)
    for k, region in enumerate(STG):
        ax_s, ax_t = axes_stg[2 * k], axes_stg[2 * k + 1]
        note = ''
        if sound_stats is not None:
            row = sound_stats[(sound_stats.contrast == 'sound') & (sound_stats.region == region)]
            if len(row):
                note = fs.stat_text(d=row.d.iloc[0], q=row.q.iloc[0])
        if not note:
            print(f'no univariate sound stats for {region}: panel left unannotated')
        strip(ax_s, sound[sound.region == region], 'beta', seed=k, note=note)
        strip(ax_t, info[info.region == region], 'tone_fit', seed=k + 5, note=stg_notes[region])
        ax_s.set_ylabel('Response to sound (β)')
        ax_t.set_ylabel(MEASURE_LABELS['tone_fit'])
        for ax in (ax_s, ax_t):
            fs.zero_line(ax)
            ax.set_xticks([-0.225, 0.225], ['L', 'N'])
            ax.set_xlim(-0.6, 0.6)
        ax_s.set_title('Activation\n\n')
        ax_t.set_title('Tone information\n\n')
        fig.text(np.mean([ax_s.get_position().x0, ax_t.get_position().x1]), 0.47,
                 TITLE[region], ha='center', fontsize=9, fontweight='bold')

    for ax, letter in zip([ax_a] + axes_stage + axes_stg, 'abcdefgh'):
        fs.panel_letter(ax, letter, x=-0.3 if ax is not ax_a else -0.22, y=1.2 if ax in axes_stg + [ax_a] else 1.06)
    fig.text(0.08, 0.015, 'L, learners; N, natives. Learners − natives: Cohen\'s d, FDR q (permutation tests; '
                          'a: three composites; e, g: univariate ROIs; f, h: STGa and STGp).',
             fontsize=6.3, color='0.4')
    return fig


def plot_controls(info_stage, n_perms=10000):
    fs.setup()
    info = per_participant(info_stage)
    measures = [m for m in SUPP_MEASURES if m in info.columns]
    fig, axes = plt.subplots(len(COMPOSITES), len(measures), figsize=(1.15 * len(measures) + 0.6, 6.0),
                             squeeze=False)
    notes = {m: fdr_notes({r: group_values(info[info.region == r], m) for r in COMPOSITES}, n_perms=n_perms)
             for m in measures}   # FDR within each measure, over the three composites
    for r, region in enumerate(COMPOSITES):
        for c, measure in enumerate(measures):
            ax = axes[r, c]
            strip(ax, info[info.region == region], measure, seed=r * 10 + c, note=notes[measure][region])
            if measure not in ('mean_distance', 'cvsignal'):
                fs.zero_line(ax)
            ax.set_xticks([-0.225, 0.225], ['L', 'N'])
            ax.set_xlim(-0.6, 0.6)
            ax.tick_params(labelsize=6.5)
            if r == 0:
                ax.set_title(MEASURE_LABELS[measure] + '\n\n', fontsize=7)
        axes[r, 0].set_ylabel(TITLE[region], fontsize=8, fontweight='bold')
    fig.tight_layout(h_pad=2.2, rect=(0, 0.03, 1, 1))
    fig.text(0.02, 0.005, 'L, learners; N, natives. Learners − natives: Cohen\'s d, permutation p FDR-corrected '
                          'within each measure over the three composites.', fontsize=6.5, color='0.4')
    return fig


def plot_decoding_by_stage(info_stage):
    fs.setup()
    dec = info_stage[info_stage.contrast == 'tone_across_talker']
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.4), sharey=True)
    for ax, region in zip(axes, COMPOSITES):
        sub = dec[dec.region == region]
        fs.stage_lines(ax, {g: sub[sub.participant_group == g].pivot(index='participant_id',
                                                                     columns='learning_stage', values='beta')
                            for g in fs.GROUPS})
        fs.zero_line(ax)
        ax.set_title(TITLE[region])
    axes[0].set_ylabel('Tone decoding across talkers\n(accuracy − chance)')
    fs.group_legend(fig, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--bids_dir', default=fs.BIDS_DIR)
    parser.add_argument('--roi_dir', default=fs.ROI_DIR)
    parser.add_argument('--stats_dir', default=fs.UNIVARIATE_STATS_DIR)
    args = parser.parse_args()

    info_stage, sound, planned, sound_stats = load(args.bids_dir, args.roi_dir, args.stats_dir)
    print('participants per region x measure:')
    print(info_stage.groupby(['region', 'contrast']).participant_id.nunique().unstack('contrast'))
    fs.save(plot_main(info_stage, sound, planned, sound_stats), '3_tone-information')
    fs.save(plot_controls(info_stage), 'supp_tone-info_controls')
    fs.save(plot_decoding_by_stage(info_stage), 'supp_tone-info_decoding_by-stage')


if __name__ == '__main__':
    main()
