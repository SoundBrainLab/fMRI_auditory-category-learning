# Paper figures

One script per paper figure, sharing `fig_style.py` (learners blue, natives orange, plain-English labels,
panel letters, 8 pt, PNG + SVG). Each reads the cluster outputs and writes into `09_integration/figures/`.
Set `PAPER_FIG_DIR` to write somewhere else (e.g. for a test run).

| Script | Figure | Needs |
|---|---|---|
| `fig1_behavior.py` | `1_behavior`: accuracy, RT (+ `rt_tests_two-group.tsv`), learners' strategy (SPC ΔBIC), confusion matrices per group × run | `create_behav_confusion_matrices.py` outputs, events files; model comparison CSVs from the repo |
| `fig2_sound.py` | `2_sound` (c–e: each group vs baseline, STGp, vmPFC); `2a`/`2b` maps (auditory lateral, PFC medial) | ROI tables; `group_difference_stage-avg.tsv`; masks for the maps |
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
