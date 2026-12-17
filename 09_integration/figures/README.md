# Figures for the paper outline

Copies gathered 2026-12-10 and numbered by `PAPER_OUTLINE.md` section. These are working figures, not final panels:
regenerate from the source when the numbers change. Files marked "notebook output" were pulled from the
notebook's saved cell output; their saved files live on the cluster.

| File | Outline section | Source |
|---|---|---|
| `0_behavior_accuracy-by-run` | 0. Behavior | `04_behavior/behav_acc_two-group` |
| `1-3_key-group-differences` | 1 (FMC, STGp sound), 3 (aCAU − aPUT trend) | `06_univariate/figures/two-group/group-diff_key-results` |
| `1_sound_group-diff_forest` | 1. Sound | `two-group/group-diff_forest` |
| `1_sound_group-diff-map_{auditory,pfc,tian-S2}` | 1. Sound | `two-group/group-diff_network-*_contrast-sound_stage-averaged` |
| `2_tone-info_planned-composites_per-participant` | 2. Tone information (planned test + controls) | `rsa_two_group.ipynb` §9, notebook output |
| `2_tone-info_rsa-tone-fit_by-stage` | 2. Tone information | `rsa_two_group.ipynb` §2, notebook output |
| `2_tone-info_decoding_by-stage` | 2. Tone information | `generalization_two_group.ipynb` §2, notebook output |
| `3_feedback_correct_aCAU-aPUT_by-stage` | 3. Feedback, both groups | `two-group/stage-profiles_contrast-fbcorrect_aCAU-aPUT` |
| `3_feedback_correct-vs-wrong_learners_by-stage` | 3. Feedback, learners | `06_univariate/figures/network-tian-S2_contrast-fbcorrectvswrong_boxplot-stage` |
| `3_feedback_correct-vs-wrong_learners_striatal-map_final-early` | 3. Feedback, learners | `network-tian-S2_contrast-fbcorrectvswrong_striatal-tstat_diff-final-early` |
| `4_ppi_striatal-division_primary` | 4. PPI main figure: four seeds (caudate, putamen) by group, background and sound coupling with primary auditory cortex | `06_univariate/results/ppi/ppi_striatal-division_primary` |
| `4_ppi_background-coupling_by-stage` | 4. PPI background coupling, four seeds × composites by stage | `06_univariate/results/ppi/ppi_seed-term_by-stage` |
| `supp_ppi_striatal-division_{association,ifg}` | 4. PPI: the main figure for the other two composites | `06_univariate/results/ppi/ppi_striatal-division_{association,ifg}` |
| `supp_ppi_aCAU_per-participant` | 4. PPI quality check (aCAU background, sound, planned feedback) | `06_univariate/results/ppi/ppi_seed-aCAU_per-participant` |

Not yet available:
- strategy modeling (section 0)
- the integration analysis
- FMC timing check

## Regenerated paper figures (in progress)

`09_integration/paper_figures/fig1–5_*.py` (run on the cluster) write the paper versions here:
`1_behavior`, `2_sound` + `2a` map (PFC map and FMC panel moved to `supp_sound_pfc*`), `3_tone-information`, `4_feedback`, `5_coupling`, and supplementary
`supp_tone-info_controls`, `supp_tone-info_decoding_by-stage`, `supp_feedback_correct-vs-wrong_learners_striatal-map`.
They replace `0_behavior_*`, `1-3_key-group-differences`, `1_sound_group-diff-map_{auditory,pfc}`, `2_tone-info_*`,
`3_feedback_*` and `4_ppi_striatal-division_primary`; delete those once the new versions are checked.
Kept as supplementary: `1_sound_group-diff_forest`, `1_sound_group-diff-map_tian-S2`, `4_ppi_background-coupling_by-stage`,
`supp_ppi_*`.
