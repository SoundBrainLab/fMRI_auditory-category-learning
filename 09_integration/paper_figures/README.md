# Paper figures

One script per paper figure, sharing `fig_style.py` (learners blue, natives orange, plain-English labels,
panel letters, 8 pt, PNG + SVG). Each reads the cluster outputs and writes into `09_integration/figures/`.
Set `PAPER_FIG_DIR` to write somewhere else (e.g. for a test run).

| Script | Figure | Needs |
|---|---|---|
| `fig1_behavior.py` | `1_behavior`: accuracy, RT (+ `rt_tests_two-group.tsv`), learners' strategy (SPC ΔBIC), confusion matrices per group × run | `create_behav_confusion_matrices.py` outputs, events files; model comparison CSVs from the repo |
| `fig2_sound.py` | `2a` auditory map (lateral; per-hemisphere colour, stars from the hemisphere-averaged test) + `2_sound` (b: each group vs baseline, auditory/IFG/striatum; STGp per participant is in Fig 3g). Supplementary PFC: `supp_sound_pfc_group-diff-map_medial` + `supp_sound_pfc` (each group vs baseline per PFC region; vmPFC/FMC per participant) | ROI tables; `group_difference_stage-avg.tsv`; masks for the maps |
| `fig3_tone_information.py` | `3_tone-information` (RSA tone fit; STG activation vs information); `supp_tone-info_controls` (incl. decoding), `supp_tone-info_decoding_by-stage` | FLT2 RDMs, decoding, dimensionality (rsatoolbox); ROI tables; `tone-information_planned.tsv` |
| `fig4_feedback.py` | `4_feedback` (correct fb both groups; learners correct − wrong; robustness); `supp_feedback_..._striatal-map` | ROI tables; `planned_trend_group_tests.tsv` |
| `fig5_coupling.py` | `5_coupling` (four seeds × primary auditory; target switch) | PPI ROI tables; stats in `06_univariate/results/ppi/` |

Run on the cluster from this folder (rerun group_level_two_group / rsa_two_group first if their stats files are stale):

```
cd 09_integration/paper_figures
python fig1_behavior.py
python fig2_sound.py
python fig3_tone_information.py
python fig4_feedback.py
python fig5_coupling.py
```

## Statistics shown

Two-group comparisons are shown as Cohen's d with an FDR q. Fig 3a uses the RSA notebook's planned
family (the three composites). Fig 3e, 3g and the supplementary FMC panel use the univariate ROI family. Fig 3f and 3h are
corrected here over STGa and STGp. The supplementary controls grid is corrected within each measure
over the three composites. Single planned tests show an uncorrected permutation p (Fig 1c, 4c, 4f–h,
5c).

PFC is supplementary only: its one group difference (vmPFC/FMC sound, learners deactivate) wasn't predicted
and reads as default-mode deactivation with the higher task demands for learners. IFG (ParsOp/ParsTri) is in
the auditory network and stays in the main figures.
