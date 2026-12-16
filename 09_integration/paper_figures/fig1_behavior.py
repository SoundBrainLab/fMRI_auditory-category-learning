#!/usr/bin/env python
''' Figure 1, behavior: (a) accuracy by run, (b) response time by run, (c) learners' strategy
(SPC vs. the best other model, by stage), (d) response confusion matrices per group x run.

Reads, on the cluster:
  derivatives/behavior/run_accuracies.tsv and
  derivatives/behavior/sub-*/sub-*_run-0*_tonecat_confusion_matrix.tsv
      (04_behavior/create_behav_confusion_matrices.py)
  sub-*/func/sub-*_task-tonecat_run-*_events.tsv          (response_time on resp_ rows)
and, from the repo, 08_behavioral-modeling/model_comparison/spc_relative_bic_early_late.csv
and spc_trend_test_summary.csv.

Writes figures/1_behavior.{png,svg} and, next to run_accuracies.tsv,
rt_by_run_two-group.tsv and rt_tests_two-group.tsv (group x run mixed ANOVA on per-run median RT;
run 1 vs run 6 within each group).

Example: python fig1_behavior.py
'''
import argparse
import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import fig_style as fs

IGNORE_SUBS = ('sub-FLT27', 'sub-FLT07')
TONE_LABELS = ('T1', 'T2', 'T3', 'T4')   # keys 7, 6, 1, 2 (create_behav_confusion_matrices.py)
MODEL_DIR = os.path.join(fs.REPO, '08_behavioral-modeling', 'model_comparison')


def load_participants(bids_dir):
    p = pd.read_csv(os.path.join(bids_dir, 'participants.tsv'), sep='\t')
    p = p[p.group.isin(fs.GROUPS) & ~p.participant_id.isin(IGNORE_SUBS)]
    return p[['participant_id', 'group']].rename(columns={'group': 'participant_group'})


def load_rt(bids_dir, participants):
    ''' per participant x run: median RT (s) over trials with a response '''
    rows = []
    for pid, group in zip(participants.participant_id, participants.participant_group):
        for fpath in sorted(glob(os.path.join(bids_dir, pid, 'func', f'{pid}_task-tonecat_run-*_events.tsv'))):
            run = int(os.path.basename(fpath).split('_run-')[1][:2])
            ev = pd.read_csv(fpath, sep='\t')
            resp = ev[ev.trial_type.astype(str).str.startswith('resp_')
                      & ~ev.trial_type.astype(str).str.contains('None')]
            rt = pd.to_numeric(resp.response_time, errors='coerce').dropna()
            rows.append({'participant_id': pid, 'participant_group': group, 'run': run,
                         'rt': rt.median(), 'n_responses': len(rt)})
    return pd.DataFrame(rows)


def load_confusion(beh_dir, participants):
    ''' {(group, run): array participants x 4 x 4}, rows = correct tone, columns = response '''
    out = {}
    for group in fs.GROUPS:
        for run in range(1, 7):
            mats = []
            for pid in participants.loc[participants.participant_group == group, 'participant_id']:
                fpath = os.path.join(beh_dir, pid, f'{pid}_run-0{run}_tonecat_confusion_matrix.tsv')
                if os.path.exists(fpath):
                    m = np.loadtxt(fpath, delimiter='\t')
                    if m.shape == (4, 4):
                        mats.append(m)
                    else:
                        print(f'skipping {fpath}: shape {m.shape}')
            out[(group, run)] = np.array(mats)
    return out


def rt_tests(rt):
    import pingouin as pg
    rows = []
    for group in fs.GROUPS:
        wide = rt[rt.participant_group == group].pivot(index='participant_id', columns='run', values='rt')
        both = wide[[1, 6]].dropna()
        t, p = stats.ttest_rel(both[6], both[1])
        rows.append({'test': f'{fs.LABELS[group].lower()}: run 6 vs run 1 (paired t)', 'n': len(both),
                     'run1': both[1].mean(), 'run6': both[6].mean(), 'stat': t, 'df1': len(both) - 1, 'p': p})
    complete = rt.groupby('participant_id').rt.transform('count') == 6
    aov = pg.mixed_anova(data=rt[complete], dv='rt', within='run', between='participant_group',
                         subject='participant_id', correction=True)
    col = lambda *names: next((c for c in names if c in aov.columns), None)
    for _, r in aov.iterrows():
        rows.append({'test': f"group x run ANOVA: {r['Source']}", 'n': rt[complete].participant_id.nunique(),
                     'stat': r['F'], 'df1': r[col('DF1', 'ddof1')], 'df2': r[col('DF2', 'ddof2')],
                     'p': r[col('p_unc', 'p-unc')],
                     'p_GG': r[col('p_GG_corr', 'p-GG-corr')] if col('p_GG_corr', 'p-GG-corr') else np.nan,
                     'np2': r['np2']})
    return pd.DataFrame(rows)


def by_run_panel(ax, data, value, ylabel):
    for group in fs.GROUPS:
        wide = data[data.participant_group == group].pivot(index='participant_id', columns='run', values=value)
        for _, row in wide.iterrows():
            ax.plot(wide.columns, row.values, color=fs.COLORS[group], alpha=0.18, lw=0.7, zorder=1)
        mean, ci = wide.mean(), wide.apply(fs.ci95)
        ax.fill_between(wide.columns, mean - ci, mean + ci, color=fs.COLORS[group], alpha=0.18, lw=0, zorder=2)
        ax.plot(wide.columns, mean, 'o-', color=fs.COLORS[group], lw=1.8, ms=4, zorder=3,
                label=f'{fs.LABELS[group]} (n = {len(wide)})')
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.7, 6.3)
    ax.set_xlabel('Run')
    ax.set_ylabel(ylabel)


def plot(acc, rt, cms, spc, spc_test):
    fs.setup()
    fig = plt.figure(figsize=(7.2, 5.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15], hspace=0.02)
    ax_acc, ax_rt, ax_spc = top.subplots(1, 3, gridspec_kw={'wspace': 0.55})

    # (a) accuracy
    by_run_panel(ax_acc, acc, 'accuracy', 'Accuracy')
    ax_acc.axhline(.25, color='0.6', lw=0.8, ls='--', zorder=0)
    ax_acc.annotate('chance', (6.3, .25), xytext=(0, 3), textcoords='offset points', fontsize=6.5, color='0.45', ha='right')
    ax_acc.set_ylim(0, 1.02)
    ax_acc.set_title('Categorization accuracy')
    ax_acc.legend(loc='lower right', frameon=False, handlelength=1.2)

    # (b) RT
    by_run_panel(ax_rt, rt, 'rt', 'Median response time (s)')
    ax_rt.set_title('Response time')

    # (c) strategy, learners: SPC - best other model BIC by stage (negative = SPC fits better)
    wide = spc.set_index('subject')[list(fs.STAGES)]
    for _, row in wide.iterrows():
        ax_spc.plot(range(3), row.values, color=fs.COLORS['non-Mandarin'], alpha=0.25, lw=0.7, zorder=1)
    ax_spc.errorbar(range(3), wide.mean(), yerr=wide.sem(), marker='o', ms=4.5, lw=1.8, capsize=2.5,
                    color=fs.COLORS['non-Mandarin'], zorder=3)
    fs.zero_line(ax_spc, ls='--')
    ax_spc.set_xticks(range(3), fs.STAGE_LABELS)
    ax_spc.set_xlim(-0.35, 2.35)
    ax_spc.set_xlabel('Learning stage')
    ax_spc.set_ylabel('ΔBIC (SPC − best other model)')
    ax_spc.set_title(f'Learners\' strategy (n = {len(wide)})')
    t = spc_test.iloc[0]
    ax_spc.text(0.97, 0.97, f'final − early: {t.mean_late_minus_early_delta_bic:.1f}\n'
                            f'{fs.p_text(t.exact_permutation_p).replace("p", "p$_{perm}$", 1)}',
                transform=ax_spc.transAxes, fontsize=6.5, color='0.25', ha='right', va='top')
    ax_spc.text(0.03, 0.03, 'below 0: procedural (SPC)\nmodel fits better', transform=ax_spc.transAxes,
                fontsize=6.5, color='0.45')

    for ax, letter in zip((ax_acc, ax_rt, ax_spc), 'abc'):
        fs.panel_letter(ax, letter, x=-0.3)

    # (d) confusion matrices: rows = group, columns = run
    axes = bottom.subplots(2, 6, gridspec_kw={'wspace': 0.12, 'hspace': 0.3})
    im = None
    for r, group in enumerate(fs.GROUPS):
        for c in range(6):
            ax = axes[r, c]
            mats = cms[(group, c + 1)]
            im = ax.imshow(mats.mean(axis=0) if len(mats) else np.full((4, 4), np.nan),
                           cmap='Reds', vmin=0, vmax=1)
            ax.set_xticks(range(4), TONE_LABELS if r == 1 else [''] * 4, fontsize=6.5)
            ax.set_yticks(range(4), TONE_LABELS if c == 0 else [''] * 4, fontsize=6.5)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(f'Run {c + 1}', fontsize=8)
        axes[r, 0].set_ylabel('Correct tone', fontsize=7)
        axes[r, 0].text(-0.75, 0.5, fs.LABELS[group], transform=axes[r, 0].transAxes, rotation=90, va='center',
                        ha='center', fontsize=8.5, fontweight='bold', color=fs.COLORS[group])
    for ax in axes[1]:
        ax.set_xlabel('Response', fontsize=7)
    cbar = bottom.colorbar(im, ax=axes, fraction=0.02, pad=0.02, shrink=0.8)
    cbar.set_label('Proportion of responses', fontsize=7)
    fs.panel_letter(axes[0, 0], 'd', x=-0.9, y=1.12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--bids_dir', default=fs.BIDS_DIR)
    args = parser.parse_args()
    beh_dir = os.path.join(args.bids_dir, 'derivatives', 'behavior')

    participants = load_participants(args.bids_dir)
    acc = pd.read_csv(os.path.join(beh_dir, 'run_accuracies.tsv'), sep='\t').merge(participants, on='participant_id')
    acc['run'] = acc.run.str.extract(r'(\d+)').astype(int)
    rt = load_rt(args.bids_dir, participants)
    cms = load_confusion(beh_dir, participants)
    print('confusion matrices per group x run:', {k: len(v) for k, v in cms.items()})

    rt_summary = rt.groupby(['participant_group', 'run']).rt.agg(['count', 'mean', 'std', 'sem']).reset_index()
    rt_summary.to_csv(os.path.join(beh_dir, 'rt_by_run_two-group.tsv'), sep='\t', index=False)
    tests = rt_tests(rt)
    tests.to_csv(os.path.join(beh_dir, 'rt_tests_two-group.tsv'), sep='\t', index=False)
    print(tests.round(4).to_string(index=False))

    spc = pd.read_csv(os.path.join(MODEL_DIR, 'spc_relative_bic_early_late.csv'))
    spc_test = pd.read_csv(os.path.join(MODEL_DIR, 'spc_trend_test_summary.csv'))
    fig = plot(acc, rt, cms, spc, spc_test)
    fs.save(fig, '1_behavior')


if __name__ == '__main__':
    main()
