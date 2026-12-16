# Revision Plan: Striatal 7T fMRI Auditory Category Learning Manuscript

## Context

The manuscript ("Distinct 7T functional MRI response patterns to stimulus and feedback across dorsal striatum during auditory learning") was rejected by *Journal of Neuroscience* after two rounds of revision (JN-RM-0379-25R2, decision 2026-08-16). Both reviewers' core complaint is that the manuscript **drifted across revisions**: RSA was cut, behavioral modeling (SPC vs. decision-bound models) and PFC connectivity were added late and poorly integrated. R2 was largely positive about the two "core" results (DWI structural-connectivity gradient; univariate feedback/sound response profiles across striatal subregions) but flagged integration/reporting gaps. R1 was more skeptical: doubted the feedback results would replicate at n=12, and flagged the behavioral modeling for lacking a direct model comparison, a structurally biased comparison, and a small (16-stimulus) stimulus set relative to the decision-bound literature.

**Decisions already made with the user:**
- **Framing (2026-12-10): new submission; learners vs native listeners, with within-session learning carried by striatal feedback.** The paper plan is `09_integration/PAPER_OUTLINE.md`; `09_integration/TWO_GROUP_MANUSCRIPT_PLAN.md` is the results and methods reference; this file is the progress log.
- Keep the SPC/decision-bound modeling (sound method, under-described/poorly integrated) — fix via write-up + integration, not removal.
- Stay journal-agnostic for now; plan is venue-neutral. (*PLOS Biology* would need a broad-significance reframe for a confirmatory n=12 paper; *Neurobiology of Language*/*eNeuro* are likelier fits given the reviews are about integration/rigor, not novelty.)
- Open to new analyses beyond robustness checks, as long as n=12 is respected (no new data, no comparison-multiplying analyses without justification).

**Key repo findings shaping what's feasible:**
- Manuscript text lives outside the repo (Word/Overleaf) — this plan is a roadmap, not literal text edits.
- **SPC/decision-bound modeling code doesn't exist in this repo or its history** — run externally, never integrated. First blocking item below.
- HCP structural-connectivity work (`hcp7t_mrtrix3_TianS2/`) uses an **independent normative sample** (up to 100 HCP 7T participants), not this study's own 12 — confirms R1's "not unique to this study" critique; rules out within-subject structure↔function↔behavior analysis (this study never collected its own DWI — `02_denoising/single_sub_dwi_denoise.sh` denoises *functional* data, not diffusion).
- The striatum–PFC full ANOVA R2 asked for is **already computed** (`hcp7t_mrtrix3_TianS2/connectivity_statistics.ipynb` → `stats_exports/anova_pfc_full.tsv`) — just needs pulling into the manuscript.
- Univariate stats live in `06_univariate/group_level_all_ROI.ipynb` (Tian-S2 8-ROI striatal parcellation × hemisphere + NAc, up to 3–4-way RM-ANOVAs at n=12) — consistent with both reviewers' power concerns.
- `07_rsa/` (old pipeline) moved to `archive/07_rsa/` (2026-11-17); multivariate group analysis is now `10_multivariate/`, reading FLT2's per-subject outputs.
- Fig 4C/3B duplicate is a manuscript-assembly error, not a pipeline bug (no duplicate output files).
- *(Historical, fixed — see Progress.)* The three original GLM scripts had aCompCor disabled, no motion scrubbing, and fMRIPrep pinned to 22.1.1. The user's `sitek/SSP` repo already runs fMRIPrep 23.2.1 with `load_confounds_strategy(denoise_strategy='scrubbing', fd_threshold=0.9, std_dvars_threshold=1.5)` — the validated setup this revision adopts (Workstream 7).

## Workflow conventions
- **All work happens on `manuscript-revision`** (off `main`); nothing merges back until the user signs off.
- **Keep `README.md` current as changes land**, not as a final catch-up pass.
- **`.gitignore`** covering `__pycache__/`, `*.pyc`, `.DS_Store`, `.ipynb_checkpoints/`, local venvs.
- **`environment.yml`** capturing exact package versions behind the already-reviewed manuscript numbers, before any upgrades. External cluster tools (FreeSurfer, FSL, AFNI, ANTs, MRtrix3, Singularity) are `module add`-based, not conda — version them in README/script comments instead. Regenerate once Workstream 7 lands.

## Progress (2026-08-19)

Working on `manuscript-revision` (off `main`, not yet merged):
1. `.gitignore` added.
2. `03_fmriprep/run_fmriprep_denoised_25.2.5.sh` (new, separate derivatives tree), starter `environment.yml`, confound/scrubbing modernization applied to the three original `06_univariate/*.py` scripts.
3. T1w-space atlas support: `05_masking/warp_atlases_to_T1w.sh` (Tian S2, `subcort_aud`, `carpet_dseg`), three new `make_atlas_region_masks.py` branches, two bugs fixed in `make_striatum_mask.py` (hardcoded `22.1.1` path ignoring `--fmriprep_dir`; sourced from `masks-tian-S3` instead of `-S2`).
4. README updated to match.
5. **Consolidated the three GLM scripts into `06_univariate/univariate_glm.py`** with a `--grouping` flag (`none`/`grouped`) — they were ~90% duplicated. Low-quality runs after scrubbing are no longer auto-excluded (every run counts at n=12) — logged to `derivatives/nilearn/qc/sub-*_confound-scrubbing-qc.csv` instead. Multi-condition contrasts now use one `save_glm_to_bids(contrasts=stim_list, ...)` call. Fixed a real bug: the feedback run script was passing `--event_type=stimulus`.
6. **Fixed the feedback run script's grouping to `--grouping=grouped`** (was `none`) — Table 8's results are learning-stage breakdowns, not a single all-runs GLM.
7. `/code-review` pass: fixed silent exception-swallowing in the grouped-run loop, an SBATCH/fMRIPrep memory mismatch (54G vs. 64000MB — both now 64G), and ~35 lines of duplicated save logic (now one shared helper; variance maps dropped rather than reconciling an inconsistency).
8. **Built and tested `06_univariate/robustness_checks.py`** (Workstream 5): LOSO stability, exact sign-flip + Monte Carlo permutation, bootstrap CI, sharing one per-subject learning-stage trend scalar. Scoped to the anterior-caudate-vs-putamen feedback effect only. 15/15 checks passed against synthetic data.
9. **Traced `group_level_all_ROI.ipynb`'s structure — corrected an earlier mischaracterization.** It's a deliberate 3-network (striatal/cortical/PFC) × 2-contrast (sound/feedback) grid, and cell 213 already writes exactly the TSV `robustness_checks.py` needs. Fixed three schema assumptions in the script to match reality: tab-separated (not CSV), stage labels `early`/`middle`/`final` (not `earlythird`/etc.), no `event_type` column. Re-validated, 17/17 checks. Bonus: cells 223–232 already have reusable brain-behavior correlation scaffolding for Workstream 1.
10. Checked Workstream 2/3 for quick wins: color-gradient legends (Workstream 3) were already fine in code. Connectivity's caudate×rostral-caudal gap (Workstream 2) confirmed real; raw HCP connectome data turned out to be available locally — **user computing this themselves**.
11. **User delivered the behavioral modeling results** (`2023-06-08_DecisionBoundModelingOutput.txt`, per-subject-run BIC for every candidate model). Flagged two data-quality issues (low SPC win-rate; a sentinel-like BIC value and an apparent optimizer blowup) for resolution before writing comparison code.
12. **Confirmed the file mixes Mandarin/non-Mandarin participants** — only non-Mandarin (n=12, matches manuscript) is analyzed, cross-checked against the notebook's own cached sample list. The sentinel BIC value turned out to belong entirely to excluded subjects. Identified the correct test: SPC's own BIC trend across runs 1→6, not raw win-count.
13. **User decided to drop CJH1/CJH2** entirely (erratic behavior). Candidate set: UDX/UDY/CON/SPC/RAN.
14. **Built and tested the formal model comparison** (`08_behavioral-modeling/model_comparison.py`), factoring LOSO/permutation/bootstrap logic out into a shared `resampling_stats.py`. All paths are required CLI args (real cluster path noted: `/ix1/...`, not `/bgfs/...`). 20/20 checks passed (real-data smoke test + synthetic effect-detection).
15. **Final `/code-review` pass before cluster pull.** Fixed six issues: no defense against malformed rows/out-of-range run numbers in `model_comparison.py`; unverified `Block`-column assumption now checked; `'late'`→`'final'` label drift between scripts fixed; `resampling_stats.py` now raises on n<2 instead of returning silent NaNs; `make_atlas_region_masks.py`'s unsupported space/atlas combo now exits cleanly. 45/45 tests pass.

## Progress (2026-08-19 → 2026-09-04)

Cluster access obtained — fMRIPrep, atlas warping, and the univariate GLM have now actually been run, not just written. Most of this period went into getting the reprocessed feedback results trustworthy enough to report, which required several real bug fixes beyond the originally-scoped confound modernization.

16. **Ran fMRIPrep 25.2.5 to completion** (Workstream 7). Hit and resolved a FreeSurfer/fsaverage race condition (concurrent jobs colliding on a shared `subjects_dir`) by pre-seeding `fsaverage` before batch submission. Output at `data_denoised/derivatives/denoised_fmriprep-25.2.5/`, separate from 22.1.1.

17. **Ran the T1w atlas warps; extended masking to PFC** (Workstream 8). Refactored `make_atlas_region_masks.py` (`resolve_atlas_paths()`, import-safe); added a T1w `carpet_pfc` branch (previously MNI-only). Built `05_masking/atlas_warp_qa.ipynb` to validate the warps, reusing existing nilearn/repo code. **Finding:** `vol_to_surf`/fsaverage requires MNI-space input (fixed template mesh, no per-subject registration) — can't validate a T1w warp via surface plotting directly. QA notebook's cortical-surface tier switched to MNI atlases; same constraint recurs in #20.

18. **Standardized `univariate_glm.py`'s two grouping modes and iterated on the feedback design** — the largest thread this period, directly answering R1's replication concern:
    - Unified `nilearn_glm_across_runs`/`nilearn_glm_grouped_runs` on one scheme (single `save_glm_to_bids` call, `stim_list` varying by `event_type`); removed a needless `_fit_and_save_contrasts` indirection.
    - Fixed `minimize_memory=True` silently breaking `save_glm_to_bids`'s model-level maps (R², residuals) — added `minimize_memory=False`. Confirmed per-contrast maps were unaffected by the bug.
    - Confirmed `slice_time_ref` auto-inference matches the old manual formula (~3%); removed the dead manual computation.
    - Added `--no_scrubbing` (ablation flag) and, based on what it showed, **made a "collapsed-nuisance" feedback design permanent**: `sound_*`/`resp_*` collapse into single `sound`/`resp` regressors (matching `sound`-mode's own design); `fb_correct`/`fb_wrong` stay split as the actual contrast of interest.
    - Flattened the output-directory scheme to one variant tag (`scrubbed` / `noscrub` / `collapsed-nuisance` / `noscrub_collapsed-nuisance`), later renaming the baseline from `scrubbed_model-full` to `scrubbed` (`sound`/`stimulus`/`trial` never had an uncollapsed "full" design to contrast against). Propagated through the QA scripts and notebook.
    - **Found and fixed two occurrences of one nilearn issue**: `FirstLevelModel.fit()` rejects a `sample_masks` list mixing `None` with real arrays. First in `--no_scrubbing`; then in the **default path** — `load_confounds_strategy` legitimately returns `None` for any zero-censoring run, silently crashing a whole run-group when a sibling run had partial scrubbing. Root-caused as why sub-FLT20's `early` feedback run-group went missing (confirmed via SLURM `sacct` + empirical reproduction in scratch venvs, ruling out several wrong theories — filesystem caching, nilearn version mismatch, wrong output directory, positional vs. absolute run numbering in `save_glm_to_bids` filenames, which is expected behavior). Fixed by normalizing `None`→`np.arange(len(conf))` in both paths. Also fixed an `ImportError` (`nilearn.glm` vs. `nilearn.interfaces.bids` for `save_glm_to_bids`, version/env-dependent) with a try/except fallback.
    - Added a post-write file-count check after every `save_glm_to_bids` call, printing diagnostics if a run-group writes zero files — a tripwire for any future silent failure.

19. **Confirmed the collapsed-nuisance design recovers the manuscript's key striatal findings — the central result of this period.** Compared five feedback-GLM variants for the `aCAU` final-vs-early effect (original manuscript, scrubbed+full, noscrub+full, noscrub+collapsed, scrubbed+collapsed) and found a monotonic trend toward the manuscript's result as scrubbing was ablated / nuisance collapsed. Once the FLT20 bug was fixed, the true n=12 **`scrubbed`+collapsed-nuisance** result matched the manuscript: `aCAU` final-vs-early **t=-3.30, p=.043** (manuscript: t=-4.03, p=.012); `aPUT` across all runs **t=3.21, p=.049** (matches manuscript's overall effect); no other region survives correction in either comparison. **Directly answers R1's replication skepticism** — feedback's design is now permanently collapsed-nuisance based on this result.

20. **Fixed plotting bugs in `group_level_all_ROI.ipynb`**: a `plot_roi(title=...)` banner not anchored to its subplot (fixed with `ax.set_title()`); nilearn's removed `darkness` kwarg; a `plot_surf_contours` `ValueError` for small ROIs (now try/except per region). More substantially: all 12 surface-plot cells now build ROI vertex geometry from MNI-space masks while still plotting T1w-derived statistics (same constraint as #17). Also updated `variant_tag_by_event_type`: `feedback`→`collapsed-nuisance`, `sound`→`scrubbed`.

21. **Reran `sound` under the modernized pipeline — new discrepancy, not yet diagnosed.** Some auditory-cortex ROIs significant in the manuscript (e.g. left planum polare) are no longer significant. **Decided (2026-11-03): keep `sound` on `scrubbed`** for consistency with feedback's scrubbing — no unscrubbed sound variant comparison; the discrepancy is reported, not diagnosed. See Workstream 3 (and #27: the sound striatal/cortical tables turned out to be n=11).

**Cluster-access blockers from the last update are resolved**: fMRIPrep 25.2.5 and the ANTs atlas warps both ran (transform-filename assumption confirmed correct); `sound` and `feedback` GLMs have been run and re-run repeatedly as bugs were fixed. `robustness_checks.py` (Workstream 5) has now been run on real data — see #22.

22. **Ran `robustness_checks.py` against the real n=12 `scrubbed`+collapsed-nuisance feedback data — the anterior-caudate-vs-putamen double dissociation robustly confirmed.** `aCAU`'s learning-stage decline: LOSO 12/12 folds preserved, exact permutation p=.0034, bootstrap CI excludes 0. `aPUT` shows no trend (expected — its claim is a sustained, not declining, response). The differential `aCAU`-minus-`aPUT` trend (the actual headline claim): LOSO 12/12, exact permutation p=.0024, bootstrap CI excludes 0. See Workstream 5 for full numbers. **⚠ Superseded by #26** — these numbers came from an older ROI table, not the current `scrubbed`+collapsed-nuisance output; the conclusion holds but the effect sizes are smaller.

**Not started:** Workstream 1's methods write-up, Workstream 2 (user doing it themselves), Workstream 4, Workstream 6. Workstream 3 has a new open item (#21) alongside the already-resolved legend check.

## Progress (2026-09-10 → 2026-09-15)

23. **Integration plan added, split into a Phase 1/Phase 2 roadmap** (`09_integration/INTEGRATION_PLAN.md`, archived 2026-11-17 to `09_integration/archive/`) for connecting this manuscript's striatal-feedback/behavioral findings with representational-dimensionality work in the sibling `FLT2`/`FST1` repos — this is the groundwork Workstream 1's neural-integration analysis needs. Phase 1 (going into this revision): one pre-registered link between the striatal feedback learning-stage trend (already in this repo) and an auditory-cortex representational-dimensionality trend (recomputed in `FLT2`). Phase 2 (later, on request): the SPC-behavior/dimensionality links, an FST1 acoustic-baseline comparison, RSA/language-group extensions.

24. **`FLT2`/`FST1` dimensionality recompute now running on the cluster on fMRIPrep 25.2.5, in native T1w — matching this repo's own revised pipeline**, not left on the old 22.1.1/MNI outputs. Getting the first real run working surfaced and fixed several bugs in the sibling repos (not this one, but load-bearing for Workstream 1): `FLT2` wasn't saving GLMsingle betas as NIfTI at all; its design matrix was collapsing repeated within-run trials into one column per condition instead of one per trial, which both violates GLMsingle's own documented method and silently dropped every masked beta downstream; a stale-cache bug treated an interrupted GLMsingle run's output directory as "already complete" and crashed trying to load files that were never written. Also separately confirmed GLMsingle is methodologically valid for `FST1`'s 20-second block-design stgrid task (checked directly against GLMsingle's own docs, not assumed) and removed both repos' manual `slice_time_ref` computation to match this repo's own validated auto-inference (`univariate_glm.py`, #18). `FLT2` tonecat dimensionality output now exists for 23 of ~25 subjects; the remaining two are rerunning with the fixes applied. `FST1` stgrid GLMsingle has also been run. Full detail in `09_integration/archive/INTEGRATION_PLAN.md`, Workstream I.

## Progress (2026-11-03 → 2026-11-04)

25. **Reran `group_level_all_ROI.ipynb` and made the robustness figure** (`plot_robustness_checks.py --mode=roi`) from the real feedback ROI table. Real filename/folder for the record: `derivatives/nilearn/group_space-T1w_fwhm-0.00/univariate-results_network-tian-S2_contrast-fbcorrectvswrong.tsv` (no hyphens in the contrast; `group_space-T1w_...`, not `group_fwhm-0.00/`). **Added the per-subject trend export** for `09_integration` Phase 1: the notebook's last cell writes `group_space-T1w_fwhm-0.00/roi_trend_scalars.csv` (`aCAU_trend`, `aPUT_trend`, `aCAU_minus_aPUT_trend`, n=12), reusing `robustness_checks.py`'s trend functions so values match the robustness checks exactly.

26. **Robustness numbers corrected — #22's values didn't match the current data.** Recomputed from the exported trend values (`resampling_stats.py`, seed 0). The trend is final−early, so `aCAU`'s t=−3.30 reproduces #19 exactly; #22's t=−4.03 is the *original manuscript's* value, i.e. `robustness_summary.csv` was built from an older ROI table. Conclusion unchanged (both claims significant, LOSO 12/12), effects smaller. **`robustness_checks.py` rerun on the current TSV (2026-11-04)** — confirms the recomputed values, but the `aCAU` Monte Carlo stage-shuffle test is now **not significant (p=.138; was .024)**: the effect is an early→final difference, not a clearly monotonic decline. Numbers and interpretation in Workstream 5.

27. **Found why "Compare contrasts" fails with `Data is unbalanced` — the sound striatal and sound cortical ROI tables are n=11 (sub-FLT20 missing).** Their save cells (40, 109) are commented out, so the notebook loads TSVs written before the FLT20 fix (#18); sound PFC and all three feedback tables are n=12. **This means Table 5's sound striatal/cortical stats are currently n=11.** Fix: re-enable the save cells for those two sections, rerun them (FLT20's sound GLM output exists), then rerun the notebook — this may also shift the #21 auditory-cortex results. **Done (2026-11-04)**: all six ROI tables now n=12, notebook runs end-to-end with no errors. Reviewed results:
- **#21 stands:** with FLT20 back, left planum polare is still not significant for sound (t(11)=0.79, q=.45); right PP is (t=5.24, q<.001). Left ParsTri n.s.; right ParsTri *negative* (t=−2.88, q=.021). Report as planned.
- **"Compare contrasts" ran** (`compare_contrasts_anova.tsv`; event × stage RM-ANOVA per ROI, FDR per effect across ROIs). No event × stage interaction survives FDR; the smallest is `pPUT`, F(2,22)=4.74, p=.019 uncorrected (q≈.4 across 24 tests). *Updated 2026-11-17 (`scrubbed-splitfb` model, duplicates dropped, 22 tests): pPUT F(2,22)=5.07, p=.015, q≈.34; still nothing survives for the interaction or stage effects (closest stage: ParsOp, FO q≈.19).* The `pPUT` follow-ups (sound declines early→final, t=3.49, q=.030; feedback flat) only stand if `pPUT` is a priori — otherwise frame as exploratory.
- **Duplicate regions in the FDR family:** `ParsOp`/`IFGo` and `ParsTri`/`IFGt` give identical F/p for every effect, so the auditory and PFC networks contain the same two regions. Drop one copy of each before FDR (24 → 22 tests) and avoid reporting both.
- **Superseded by #28** for the sound numbers: sound now comes from the single `scrubbed-splitfb` model, so Table 5 / left PP need re-checking after the rerun.
- **Interpretation caution:** the `event_type` main effect compares a sound-vs-baseline beta to a correct-minus-wrong *difference* beta — different quantities, so "sound > feedback" isn't meaningful on its own. Lead with the interaction (difference in stage pattern), not the main effect. Also found the cause of the "manually fix these for some reason TBD" lines: `make_stats_df` has `if network_name == 'auditory' or 'pfc':`, which is always true, so Tian-S2 names get parsed as cortical (`L-HG`-style) names. The manual fix after it is correct; the condition should be `network_name in ('auditory', 'pfc')`.

28. **Decided (2026-11-04): one first-level model for every contrast — `scrubbed-splitfb`.** The old `sound` model (`scrubbed`: sound/resp/fb, feedback outcomes merged) and the feedback model (`collapsed-nuisance`: sound/resp collapsed, `fb_correct`/`fb_wrong`/`fb_noresp` split) differed only in the feedback regressors, so sound now comes from the feedback design too. `univariate_glm.py --event_type=feedback` saves `sound`, `resp`, `fbcorrectvswrong` and the new `fbcorrect` (correct feedback vs. baseline, for the two-group analysis — natives have too few wrong trials for the differential contrast) to `fmriprep-25.2.5/scrubbed-splitfb/.../{stage}_event-all/`. Contrasts naming a regressor missing from any run (e.g. no `fb_wrong`) are now skipped and logged instead of silently dropping the whole stage. `fbcorrectvswrong` maps are unchanged by this (same design); sound values will shift slightly. Notebook reads `scrubbed-splitfb` for all contrasts. Old `scrubbed/` and `collapsed-nuisance/` outputs are left untouched for comparison. **To do:** rerun first-level for all 26 (`loop_univariate_groupedruns.sh`, feedback only now), rerun notebook, confirm aCAU t=−3.30 reproduces, re-check Table 5 (#21).

29. **Two-group pipeline built (2026-11-04), validated on fake data only.** `06_univariate/extract_roi_values.py` (+ `run_extract_roi_values.sh`) writes per-ROI tables for both groups to `group_space-T1w_fwhm-0.00/roi-values_scrubbed-splitfb/`, replacing the notebook's hand-toggled masking cells. `06_univariate/group_level_two_group.ipynb` + `group_stats.py` run TWO_GROUP_MANUSCRIPT_PLAN R2–R4: within-group baseline tests, the `fbcorrect`-vs-`fbcorrectvswrong` check in learners (R3), the planned aCAU and aCAU−aPUT trend group difference (Welch + group-label permutation + LOSO + bootstrap; two-group functions added to `resampling_stats.py`), and exploratory group × stage mixed ANOVAs (FDR per contrast × effect; IFGo/IFGt dropped as duplicates of ParsOp/ParsTri). Its section 1b checks the learners' rows against `group_level_all_ROI.ipynb`'s tables. **To do:** run on real data after #28's rerun.

30. **Two-group notebook run on real data (2026-11-04); `group_difference_tests()` added (section 5b: per-ROI learners − natives, stage-averaged and per stage, Welch + Cohen's d + permutation, FDR across regions).** Mandarin n=13: includes FLT15 (see TWO_GROUP_MANUSCRIPT_PLAN Sample); section 5b has a without-FLT15 check. Results:
    - R3 fails: in learners, the aCAU `fbcorrect` trend is −0.33 (p=.083) vs. −0.59 (p=.007) for `fbcorrectvswrong`, r=.24 between them. Because contrasts are linear, the headline decline splits roughly half and half: correct feedback down, wrong feedback (implied +0.26) up. `fbcorrect` alone can't carry "learner-specific"; this needs reframing.
    - Planned test (`fbcorrect`): aCAU group difference is not significant (t=−1.59, p=.13). aCAU−aPUT: learners − natives −0.66, t=−2.52, p=.019, permutation p=.018, LOSO 25/25, CI [−1.15, −0.17].
    - Stage-averaged per-ROI group differences surviving FDR: `sound` FMC (d=−1.44, q=.013; holds without FLT15) and `sound` STGp (natives > learners, d=−1.23, q=.036; q=.079 without FLT15). None in striatum.
    - Section 1b still fails (`sound` max diff up to 52) because `group_level_all_ROI.ipynb` hasn't been rerun on `scrubbed-splitfb` yet. Rerun it, then the robustness scripts.

31. **Decided (2026-11-04): `resp` stays in the first-level model as a nuisance regressor, but no `resp` results are reported.** The response follows the sound by <1 s, too close to separate at TR=3 s; for group comparisons, response-time differences between groups would also confound it. `extract_roi_values.py` still extracts it (harmless), but `group_stats.CONTRASTS` and the two-group notebook no longer load or test it. Before this change the two-group run had found a `resp` NAc-shell group effect (q=.008), which is not reported for these reasons. `group_level_all_ROI.ipynb` never reported `resp`.

32. **Both notebooks rerun on `scrubbed-splitfb` (2026-11-04).**
    - Section 1b of the two-group notebook now passes: the max difference is 0.0 for every network × contrast.
    - Headline unchanged: the exported trends are identical to the 4th decimal, and aCAU t=−3.30 / aCAU−aPUT t=−2.90 reproduce.
    - **Table 5 discrepancy (#21) resolved by the single model:** left PP sound is t=3.14, q=.012 (was t=0.79, n.s. under the old `scrubbed` sound model). Left ParsOp is q=.048 (was .053). Other auditory ROIs are similar to before.
    - The striatal sound baseline tests went up, e.g. aCAU t=4.54 (was 3.32) and pCAU now nominally significant. **These numbers were inflated: see below.**

33. **Bug fixed in `group_level_all_ROI.ipynb` (2026-11-04): pseudoreplicated one-sample t-tests.** Ten cells (91, 147, 155, 198, 206, 243, 294, 300, 344, 352) tested each region on the per-participant × stage (or × hemisphere, or × region) rows without averaging within participant first. That gave n=36 (or 24) per test while exporting df=11, so the p-values were too small; the p-values in cells 91, 147, 198, 243 and 300 imply df≈35 or 23. The fix averages within participant first, so n=12. Per-hemisphere (Table 5) and per-stage (Table 8) tests were already correct; only the tests that collapse stage, hemisphere or region were affected. Any manuscript numbers taken from the "collapse over stage / hemisphere" tables (striatal sound by region, cortical sound by region, feedback by region across stages, PFC by stage) must be re-taken from the rerun. **Rerun done (2026-11-04, commit 2bf49c3)**; only the fixed cells changed. Results that changed significance:
    - Striatal sound, stages collapsed: pCAU (t=1.67, q=.147) and pPUT (t=1.83, q=.141) are no longer significant. NAc-core, aCAU and aPUT hold.
    - Auditory sound, hemispheres collapsed: ParsOp is no longer significant (t=2.13, q=.066); the others hold.
    - PFC sound, hemispheres collapsed: IFGo (q=.103) and PCG (q=.156) are no longer significant; FMC, FO, FP, OFC and PreCG hold.
    - Striatal feedback, stages collapsed: aPUT holds but is close to the threshold (t=3.21, q=.049).
    - Auditory feedback, stages collapsed: STGp is now significant (t=3.84, q=.019; was q=.085). t can go *up* when averaging removes within-participant noise.
    - PFC feedback by stage (cell 352): early and final are no longer significant (q=.176 and .132).
    - The two-group notebook reran with `resp` removed and no errors; section 1b is still 0.0 everywhere.
    **To do:** update any manuscript text or tables that cite these collapsed tests.

34. **`group_level_all_ROI.ipynb` reads `extract_roi_values.py` output and runs for either group (2026-11-11).**
    - The six "ONLY RUN ONCE" masking cells (40, 109, 160, 211, 268, 308) now load this group's rows from `roi-values_scrubbed-splitfb/` and write the same `univariate-results_*.tsv` tables. `mask_stat_maps`, `make_stats_df` (with its always-true `or 'pfc'` bug) and the stat-map lookups are gone. Cell numbering is unchanged.
    - `analysis_group` in the setup cell picks the group. `'non-Mandarin'` (default) keeps every output name as before. `'Mandarin'` adds `_group-Mandarin` to the ROI tables and the trend export, and writes to `stats_tables_group-Mandarin/` and `figures/group-Mandarin/`. Natives' feedback contrast (`contrast_list[2]`) is `fbcorrect`.
    - The stray resets of `stats_out_dir`/`fig_out_dir` in cells 63, 181, 230 and 329 are removed, as are the hard-coded df=11 and n=12 in cells 363–366 and 368.
    - Tested end to end on fake tables for both groups. The only failures were the fake environment (no masks, no `yabplot`) and cells 141/240, which get an empty post hoc table when no comparison reaches p<.05 (random data).
    - Section 1b of the two-group notebook is now only a consistency check, since both notebooks read the same tables.
    - **Run order now:** first-level GLMs → `run_extract_roi_values.sh` → notebook (learners) → notebook with `analysis_group = 'Mandarin'`.

35. **Both groups run through `group_level_all_ROI.ipynb` (2026-11-11, commit `0e616aa`).**
    - Learners: the rerun reproduced the tables exactly (two-group section 1b max diff 4e-16). The manuscript numbers in #32/#33 stand.
    - Natives: full results summarized in `09_integration/TWO_GROUP_MANUSCRIPT_PLAN.md` §0c.
    - Two new learner-specific candidates, both in `sound`:
      - pPUT sound declines across stages in learners (early vs final t=3.52, q=.029) but not natives (t=1.03).
      - Learners show sound-evoked FMC/OFC/FP deactivation that natives mostly lack.
    - Natives show no stage-related change in any striatal response, and a left-weighted striatal sound response (hemisphere F=6.87, p=.022) that learners don't.
    - **Housekeeping:** the committed notebook has `analysis_group = 'Mandarin'` and holds only the natives' outputs. Set it back to `'non-Mandarin'`, and keep an executed copy per group (e.g. save as `group_level_all_ROI_group-Mandarin.ipynb` after the native run) so both sets of outputs are reviewable. *Done 2026-11-12: learners in `group_level_all_ROI.ipynb`, natives in `group-Mand_ROI.ipynb`.*

36. **pPUT sound trend and group × hemisphere tests (2026-11-12, commit `073fb77`).**
    - New in `group_level_two_group.ipynb`: section 4b (`gs.trend_group_difference(trends, 'sound', 'pPUT')`) and section 5c (`gs.laterality_tests`: left − right per participant, stages averaged; the group difference is the group × hemisphere interaction).
    - pPUT sound trend: learners −1.41 (t=−3.52, p=.005, LOSO 12/12); natives −0.71 (t=−1.03, p=.32); difference t=−0.88, p=.39. **Not learner-specific.**
    - Striatal sound laterality: natives t=2.62 (t²=6.87 reproduces the `group_level_all_ROI` hemisphere F), learners t=0.65; group p=.22. **Not a group difference.**
    - Exploratory: learners' PFC sound response is left-weighted (t=3.27; group p=.088); STGa `fbcorrect` laterality differs between groups (p=.013, q=.093). Nothing survives FDR.
    - Learner rerun reproduced the tables again (section 1b max diff 4e-16); all other two-group results unchanged.

37. **Equivalence tests (TOST) added and run (2026-11-12).**
    - `group_stats.tost` (one-sample or Welch; 90% CI, smallest bound reached, JZS BF01) and `equivalence_tests` (per region, FDR within claim). Checked against `pingouin.tost`.
    - `group_level_two_group.ipynb` section 5d: four striatal claims, bounds set by rule from learner effects (`TWO_GROUP_MANUSCRIPT_PLAN.md` R2). Output `stats_two-group/equivalence_tests.tsv`.
    - Results: only natives' `fbcorrect` trend in aCAU and NAc-core is equivalent to 0 (q=.024, BF01≈3.5), with caveats on the bound. Sound-level similarity, natives' sound stability and the pPUT group comparison are inconclusive. Details in `TWO_GROUP_MANUSCRIPT_PLAN.md` R2.

38. **Group-difference figures (2026-11-13, commits `d650ffd`, `1e25cbd`).**
    - Two-group notebook section 6b: forest plot (d with 95% CI, every ROI, stage-averaged and trend), 12 ROI maps of learners − natives t (bilateral t on both hemispheres, ±4 scale, `*` = q<.05), key-results panel. Figures in `06_univariate/figures/two-group/`.
    - Surface-map SVGs are 100–230 MB (3D mesh), which GitHub rejects; surface maps are now saved as PNG only (committed, `ea27a9a`). Striatal SVGs are fine.
    - New exploratory result: auditory `fbcorrect` trend group differences in ParsTri, STGa and ParsOp (q=.030–.046; natives increase, learners don't). See `TWO_GROUP_MANUSCRIPT_PLAN.md` R2.
    - ~~The key-results cell didn't run.~~ Rerun 2026-11-13 (`ea27a9a`); all figures present.

39. **FLT15 kept; behavior rescored (2026-11-13).**
    - FLT15's "bad responses" were a scoring bug: keys stored as floats (`resp_6.0`) were read as `'0'`, so every trial scored wrong (0% accuracy). Real accuracy is .90 → 1.00. Fixed in `create_behav_confusion_matrices.py` (`f36d397`) and `behavior_analysis.ipynb`; native notebook rerun on the corrected file.
    - Their missed responses are labelled `fb_wrong`; only `fbcorrectvswrong` is affected, which natives aren't analysed on. Included in every analysis (n=12 learners, 13 natives). Details: `TWO_GROUP_MANUSCRIPT_PLAN.md` §1.
    - New `04_behavior/two_group_accuracy.py`: per-run accuracy for both groups, run 6 vs run 1, group × run mixed ANOVA, and the two-group figure `04_behavior/behav_acc_two-group.{png,svg}`. Results: learners .38→.82 (t(11)=6.68, p<.001, unchanged from before); natives .945→.984 (t(12)=2.29, p=.041; was p=.087 at n=12), almost all run 1→2; group × run F(5,115)=19.06, p<.001, ηp²=.45.

40. **Reading of the two-group feedback result; figure status (2026-11-17).** No new analyses.
    - aCAU−aPUT `fbcorrect` trend difference is a *relative* change: none of its four components is significant (learners aCAU −0.33, aPUT +0.07; natives aCAU +0.07, aPUT −0.20). Learners' aCAU starts above natives' and ends level (stage gaps +0.30, +0.15, −0.11; all n.s.); describe, don't claim.
    - FMC is ventromedial PFC (presumably Harvard-Oxford "Frontal Medial Cortex"; confirm against the mask source). Use "vmPFC" in text and slides.
    - Figures: behavior plot committed (`4cc8a48`). The section 6 stage-profile figure needs a paper/slide version (two `fbcorrect` panels, shared y-axis, readable titles). Surface maps need cropping. The striatal trend map is supplementary.
    - Details in `TWO_GROUP_MANUSCRIPT_PLAN.md` §0b, R3, R4, §3 and work order 9d.

41. **Plans consolidated; framing decided (2026-11-17).**
    - Framing: both groups, plus learners-only analyses (`fbcorrectvswrong` headline, `fbwrong` decomposition, analysis B). `TWO_GROUP_MANUSCRIPT_PLAN.md` decisions 1 and 2 closed.
    - `TWO_GROUP_MANUSCRIPT_PLAN.md` is now the only live plan. It absorbed the live parts of `MANUSCRIPT_INTEGRATION_PLAN.md` and `INTEGRATION_PLAN.md`: FLT2 result and fixes (R5), FST1 status and the fMRIPrep/grid integrity checks (R6), the analysis-B spec with its striatal scalar fixed to `fbcorrectvswrong` and the merge layer (R7), Methods/figure notes (§3), cross-repo risks (§5), repo table (Appendix). Both originals moved to `09_integration/archive/` with pointer headers.
    - This file: added the reviewer-issue status table; marked the old sequencing as historical and the superseded sound-discrepancy and connectivity items.

42. **`10_multivariate/` added; `07_rsa/` archived (2026-11-17).**
    - Split: per-subject multivariate processing stays in FLT2 (GLMsingle, masking, PR/RSA); group-level analysis that produces reported numbers lives here.
    - `multivariate_data.py` loads FLT2's per-stage dimensionality CSVs into the `extract_roi_values.py` schema so `group_stats.py` runs unchanged, and adds Primary/Association composites (separate FDR family).
    - `dimensionality_two_group.ipynb`: planned PR trend test on the composites (learners vs natives), group × stage × level mixed model, exploratory per-region tests, D_sheng robustness, PR trend export for analysis B. Tested end to end on synthetic outputs (a planted learner-only decline was recovered; a missing participant is reported). Not yet run on real data.
    - `07_rsa/` (nilearn LSS, MNI, 22.1.1) moved to `archive/07_rsa/`. Gaps before RSA/decoding are listed in `TWO_GROUP_MANUSCRIPT_PLAN.md` R5.

43. **RSA modernized (2026-11-17).**
    - FLT2 (`dfa4908`, branch `representational-dimensionality`): `rsa_roi.py` restructured on SSP's `GLMsingle_rsa-roi.py`, reading the `--glmsingle_dirname` tree (it read the old untagged `glmsingle/`, 22.1.1/MNI), ROIs found from the masked folders, `--stage` for per-stage RDMs, opt-in `--noise=shrinkage` (neither repo passed a noise estimate, so "crossnobis" was cross-validated Euclidean), stored noise matrices dropped before saving. `mask_glmsingle_betas.py`: `--rois` subset, and a failed mask no longer saves the previous trial's values under the next trial's name. Masking run script adds the 12 striatal Tian-S2 ROIs.
    - Here: `multivariate_data.py` gains model RDMs (tone, talker), per-subject tau-a fits in the `extract_roi_values.py` schema, group-mean RDMs and a leave-one-out noise ceiling. `10_multivariate/rsa_two_group.ipynb` runs fit vs 0, tone-fit trend learners vs natives (full battery on composites, aCAU, aPUT), per-stage group differences and the group × stage ANOVA.
    - Tested end to end on synthetic trial betas run through FLT2's `rsa_roi.py`: a planted learner-only tone-fit rise and natives-ahead-early pattern were recovered. Talker fit fell in learners although talker structure was constant -- tau-a fits trade off; noted in the notebook.

44. **Dimensionality method fixed; cross-validation over repetitions (2026-11-17, FLT2 `6bcaa4e`).**
    - Simulation showed plain PR is inflated by noise and by low trial/voxel counts, and D_sheng saturates at 15. Neither can carry a stage or group claim. FLT2's existing PR results are on hold.
    - Cross-validated PR (`PRcv`, cvPCA) replaces it; `cvsignal` is saved to check PRcv against signal strength (PRcv reads low at weak signal).
    - Cross-validation splits each run's repetitions of a stimulus into balanced halves (`FLT2/trial_splits.py`) instead of splitting runs, because learning changes responses between runs (the user's point). In simulation a run split erased signal present in only one of a stage's runs (PRcv 1.00, tone tau-a −0.02); the repetition split kept it (1.54, 0.32). Same change for crossnobis in `rsa_roi.py` (`--cv=rep`, default).
    - `10_multivariate`: PR notebook now uses `PRcv` with checks against `cvsignal`, split type (natives) and voxel count; RSA notebook reads the `_cv-rep` RDMs and compares splits in natives. Both retested on synthetic data.

45. **Multivariate scope set; generalization decoding and RSA change measures added (2026-11-17).**
    - No standalone decoder (redundant with crossnobis; leave-one-run-out would penalize learning).
    - FLT2 `decoding_generalization.py`: tone across talkers and talker across tones, per ROI and stage, folds split by stimulus. Null simulation sits at chance; talker-specific codes fall slightly below it. `10_multivariate/generalization_two_group.ipynb` runs above-chance, trend and per-stage group tests and the held-out-run sensitivity check.
    - RSA notebook sections 6–7: stage-to-stage RDM stability (with a mean-distance check) and native-likeness (natives' leave-one-out template, same-stage peer-likeness as control); loaders in `multivariate_data.py`.
    - All three recovered planted effects on a 25-subject synthetic dataset run through the FLT2 scripts.

46. **Learners' feedback decomposition (2026-11-17, two-group section 4c, added on the cluster).**
    - `fbwrong` derived exactly as `fbcorrect` − `fbcorrectvswrong` (same model; nilearn averages per-run contrasts; ROI values are means, so it's linear). No first-level rerun.
    - All 12 learners, every stage. aCAU trend: headline −0.59 (p=.007, LOSO 12/12) = correct −0.33 (p=.083) minus wrong +0.26 (p=.25). Neither part is reliable alone; they covary (r=.59), likely shared baseline variance that cancels in the difference.
    - Consequences: decomposition reported descriptively; the "half and half" claim dropped; the cross-group test on `fbcorrect` is conservative, and resting it on aCAU−aPUT is justified. Details in `TWO_GROUP_MANUSCRIPT_PLAN.md` R3.

47. **Two small fixes (2026-11-17).**
    - `group_level_all_ROI.ipynb` "Compare contrasts" (cell 356): IFGo/IFGt dropped before the per-region ANOVAs, so the FDR family is 22 tests, not 24 with two duplicated (open since #27). Rerun on the cluster: 22 regions per effect; no interaction or stage effect survives (pPUT interaction q≈.34); results unchanged in substance. The natives' copy (`group-Mand_ROI.ipynb`, cell 356) still has the duplicates -- same edit needed if its table is reported.

48. **Framing reopened (2026-11-17).** The three-panel stage-profile figure (aCAU, aPUT, aCAU − aPUT) shows the planned group difference is half natives' low early value, half learners' final-stage drop, with the groups equal at the middle stage. Together with the decomposition (#46), the striatal group difference is too weak to carry the paper. Decision 1 in `TWO_GROUP_MANUSCRIPT_PLAN.md` §6 now depends on the multivariate results: group × stage effects in tone geometry or cross-talker generalization → two-group paper; otherwise back toward learners-only with natives as a short control.
    - `group_level_two_group.ipynb` section 6a: paper/slide figure of correct-feedback stage profiles in aCAU and aPUT (shared y-axis, readable titles, participant lines), saved to `figures/two-group/stage-profiles_contrast-fbcorrect_aCAU-aPUT.{png,svg}`.

49. **Feedback in the trial betas: correct-only reruns and outcome decoding (2026-11-20, FLT2 `a204ef9`, `676fce5`, `d79bd5d`).**
    - `check_feedback_separability.py`: on the 3 s TR grid feedback lands one TR after its sound on every trial (up to 10% in the same TR). Single-trial feedback columns would raise sound-beta VIF ~6.5× (feedback VIF ~7.7); condition-level ones ~1.08× but split only by HRF shape. So no GLMsingle rerun.
    - `trial_outcomes.py` labels each beta correct/wrong from the events files; `--trials=correct` in `rsa_roi.py` and `decoding_generalization.py`. Noise shrinkage on unequal trial counts uses `prec_from_unbalanced` with `prec_from_measurements`' dof (identical on balanced data).
    - `decoding_outcome.py`: correct vs wrong per ROI and stage, held-out-talker folds, three centerings. Generalization notebook section 7; RSA section 9 correct-only cell.

50. **Crossnobis noise normalization made primary (2026-11-23, FLT2 `69c1c20`).** Without it several participants' STGp RDMs had mean distances of −374 to 956 (≈0.1 elsewhere): a few high-variance voxels. Shrinkage RDMs for all 25 (plus correct-only, and natives' run split for the check); `rsa_roi.py` defaults to shrinkage for crossnobis; `run_rsa_roi.sh` drops the unused whole-session RDM (it caused time-outs); analysis loops use the 25 analyzed participants (FLT16 doesn't exist).

51. **IFG split out of the Association composite (2026-11-23, `98a98ad`).** Composites are now Primary (HG, PT, PP), Association (STGa, STGp), IFG (ParsOp, ParsTri); all three in the planned FDR family (2 measures × 3). Methods should say IFG was first grouped with STG.

52. **Multivariate results in (2026-11-23).** Details and numbers: `TWO_GROUP_MANUSCRIPT_PLAN.md` §0d.
    - Planned test: learners > natives in Association (STG) tone fit, d=1.50, q=.008, LOSO 25/25; tone-specific, not signal strength, holds on correct trials; present from the early stage. Decoding same direction (d=1.03, q=.052).
    - Talker-invariant tone code in both groups. No learning trends in RSA, decoding or PRcv. Outcome decoding at chance once stimulus is controlled. aCAU geometry claim dropped.
    - Natives' repetition- and run-split tone fits agree (repetition split validated).
    - Analysis B respecified: learners' aCAU `fbcorrectvswrong` trend vs STG tone fit (a level; predicted negative r), with STG talker fit and aPUT trend as specificity checks (plan R7). PRcv has no decline to correlate with.
    - Notebook text and plan updated; ad hoc STGp outlier cells removed from `rsa_two_group.ipynb`.

53. **Striatum–cortex PPI (2026-11-24; rerun with all four dorsal striatal seeds 2026-12-16).** `06_univariate/ppi_roi.py`: ROI-to-ROI generalized PPI per stage, bilateral aCAU seed (aPUT, pCAU and pPUT as comparison seeds) → 14 auditory ROIs and the three composites. The univariate `scrubbed-splitfb` design plus seed and seed × condition terms; no deconvolution (TR 3 s); no resp interaction term (VIF ≈ 350 against sound, ≈ 3 without it); runs with < 20 residual dof left out (`--min_dof`; drops one run, FLT12 middle run 4, 31 of 126 volumes kept). Checked on simulated data (planted effects recovered, nulls ≈ 0). `ppi_two_group.ipynb` for the group stats. Run: `loop_ppi_roi.sh`, then `python ppi_roi.py --gather --bidsroot=...`, then the notebook.
    - **Planned** (`ppifbcorrect`, aCAU, learners − natives in the composites, level and trend): null (level, trend and group × stage ANOVA; all q > .47).
    - **Rerun check (2026-12-16):** aCAU and aPUT results identical to the 2026-11-24 run.
    - **Pattern across the four seeds: caudate for background coupling, putamen for sound coupling.** Not yet tested formally (seed division × group); see the to-do in `09_integration/PAPER_OUTLINE.md`.
    - **Background coupling (seed term; exploratory, the main PPI finding): caudate-wide.** Learners' caudate is less coupled with primary auditory cortex than natives', in both caudate seeds:
      - aCAU–Primary: 0.021 vs 0.073, d = −1.16, permutation p = .009; q = .028 within seed, .056 across all 4 seeds × 3 composites; group × stage ANOVA group effect F = 8.4, q = .024.
      - pCAU–Primary: −0.012 vs 0.056, d = −1.36, permutation p = .002; q = .016 within seed, .056 across seeds; ANOVA group F = 11.6, q = .007. Learners ≈ 0 at every stage (−0.021, −0.003, −0.013).
      - Putamen normal: aPUT–Primary 0.117 vs 0.109; pPUT–Primary 0.128 vs 0.107 (both n.s.).
      Specific to caudate–Primary: learners' Primary couples normally with both putamen seeds, and learners' aCAU couples normally with IFG (0.088 vs 0.061). Each region is fine paired with something else, so global signal quality in either region doesn't explain it; per-ROI tSNR not logged (only worth adding if a reviewer asks). Seed voxel counts similar (729 vs 701). Not a learning effect: learners' trend 0.002 (p = .95), group × stage p = .41, the gap is present at every stage. Frame as a stable group difference (consistent with lifelong tone experience in natives), not as "learners' striatum becomes coupled with learning". pCAU likewise: group × stage p = .98.
    - **pCAU–IFG background coupling (exploratory, unpredicted).** The only background effect that changes with stage: learners > natives stages averaged (0.123 vs 0.076, d = 1.04, q = .032; .084 across seeds), and the trend differs (natives decline −0.086, LOSO 13/13; learners +0.052, p = .089; difference p = .002, permutation p = .001, q = .005; group × stage F = 7.5, q = .005). Natives early 0.128 → final 0.042; learners 0.108 → 0.160. Caudate–frontal coupling staying high in learners would fit the reflective system staying engaged, but it wasn't predicted and is one test of many: report as exploratory, don't build on it.
    - **Caudate target switch (post hoc, 2026-12-16; cell at the end of `ppi_two_group.ipynb` section 7, table `ppi_target-switch.tsv`).** Background coupling, per participant: caudate (aCAU, pCAU averaged) IFG − Primary, the same for the putamen, and their difference (target × division).
      - Caudate IFG − Primary: learners 0.101 (t = 4.32, p = .001), natives 0.004 (n.s.); learners − natives d = 1.56, permutation p < .001. Natives' caudate is about equally coupled with IFG and primary auditory cortex; learners' is IFG-weighted.
      - Putamen IFG − Primary: learners −0.061 (p = .012), natives −0.028 (n.s.); difference d = −0.52, p = .21 (the control).
      - Target × division × group: learners 0.163 vs natives 0.032, d = 1.53, permutation p = .001.
      - About 60% of the caudate group difference is the lower caudate–Primary coupling and about 40% the higher caudate–IFG coupling (IFG half mostly pCAU: d = 1.04; aCAU d = 0.47). Supports "learners' caudate is weighted toward frontal rather than auditory cortex"; "more coupled with frontal cortex" alone rests mostly on pCAU.
      - The reflective-system half of the dual-system reading; the putamen sound result is the reflexive half. Post hoc, and IFG isn't the canonical reflective-system region: the a priori check is a PPI rerun with prefrontal targets (`--target_networks auditory pfc`, MFG/SFG).
    - **Putamen during the sound (exploratory): both putamen seeds, neither caudate seed.**
      - aPUT: learners couple negatively with Primary during the sound (−0.64 vs natives 0.05, d = −1.08, q = .034; 11/12 learners below 0); Association −0.28 vs 0.31, d = −0.97, q = .034. By stage, learners are negative throughout (−0.55, −0.75, −0.63; none q < .05 alone) and natives are positive only early (0.44, q = .028). No trend.
      - pPUT: same direction and size, slightly weaker: Primary −0.29 vs 0.24, d = −0.99, permutation p = .024; Association −0.21 vs 0.37, d = −0.87, permutation p = .039; both q = .061. Natives positive early (Primary 0.95, q = .002), then ≈ 0. Learners' own pPUT values aren't different from 0 (Primary p = .13).
      - aCAU and pCAU ≈ 0 in both groups, no group difference. The aCAU − aPUT (Primary d = 1.14, q = .032) and aCAU − pPUT (d = 1.08, q = .049) differences are carried by the putamen seeds.
      - The group difference is driven as much by natives' early positive coupling as by learners' negative values; too unstable in natives to lean on alone.
    - **Learners' wrong feedback.** `ppifbwrong` in Primary negative in the middle stage only (q = .001; mean 24 wrong trials), not in the overall or trend tests. Not interpreted.
    - **Comparison seeds pPUT (added 2026-12-03) and pCAU (added on the cluster, run 2026-12-16).** pPUT: posterior putamen, the main target of auditory corticostriatal projections and the procedural (reflexive) system in dual-learning accounts. pCAU: tells an anterior-caudate effect from a caudate-wide one. Notebook section 6 loops over all comparison seeds; `q_all_seeds` corrects background coupling across 4 seeds × 3 composites. No seed shows a correct-feedback (`ppifbcorrect`) effect.
    - **Division × position × group, run 2026-12-16** (`ppi_two_group.ipynb` section 7; tables in `06_univariate/results/ppi/ppi_striatal-division_*.tsv`). Primary auditory cortex, stages averaged, learners − natives:
      - Background coupling, caudate − putamen × group: −0.118 vs −0.044, d = −1.57, permutation p < .001, q = .003. Both groups couple less with the caudate than the putamen; the gap is larger in learners.
      - Sound coupling, caudate − putamen × group: 0.561 vs −0.221, d = 1.45, permutation p = .001, q = .006. In learners the putamen couples less than the caudate (within-group q = .030); natives lean the other way (n.s.).
      - Anterior − posterior × group: null for both (background d = 0.09, p = .83; sound d = −0.41, p = .31).
      - Overall (mean of four seeds) × group: null for both (background p = .13; sound p = .19). So it isn't a striatum-wide group difference.
      - Three-way (division × position × group): sound null (p = .99); background marginal (d = 0.80, permutation p = .056, q = .17), in the direction of a larger deficit in pCAU than aCAU.
      - No score changes with learning stage in either group (all trend q > .06).
      - Other composites: same direction, weaker (sound caudate − putamen × group, Association d = 0.70, p = .09; background, IFG d = 0.81, p = .066, opposite sign, the pCAU–IFG result).
      - Post hoc (chosen after the seed-by-seed pattern): report as an exploratory follow-up.
    - **Notebook restructured (2026-12-16):** new section 7 tests the four seeds as division (caudate/putamen) × position (anterior/posterior) × group. Four per-participant scores (overall, caudate − putamen, anterior − posterior, division × position); each score's learners − natives test is that effect × group in the mixed ANOVA, with Welch t, d and permutation p; background and sound coupling; FDR across composites within score × contrast; level, within-group and trend tables. Post hoc (chosen after the seed-by-seed pattern), so an exploratory follow-up. New main PPI figure: Primary, four seeds by group, background and sound panels. Dropped: aCAU − seed differences, the 42-panel per-participant figure, per-region tables for the comparison seeds, the aCAU sound-by-stage panel. Checked on fake four-seed data (planted caudate and putamen effects recovered, position null), then run on the real data (above). Outputs now go to `06_univariate/results/ppi/`.
    - Beta-series correlation (GLMsingle trial betas) remains an alternative, but each trial beta mixes the sound and feedback responses.

## Reviewer issues: status (2026-11-23)

The paper is now a new submission (2026-12-10): framing, section order and to-do list are in `09_integration/PAPER_OUTLINE.md`; `09_integration/TWO_GROUP_MANUSCRIPT_PLAN.md` is the results and methods reference. This table tracks each reviewer concern from the earlier submission; the workstream sections below keep the original detail.

| Concern | Status | Where |
|---|---|---|
| R1: feedback decline won't replicate at n=12 | Robust in learners (aCAU t=−3.30, aCAU−aPUT t=−2.90, LOSO 12/12); natives added as a control (aCAU−aPUT `fbcorrect` trend differs, p=.019) | Workstream 5; plan R3 |
| R1/R2: is it learning at all? | Two-group design; learners-only `fbcorrectvswrong` kept. Cortex: learners carry more tone-specific STG information than natives (d=1.50, q=.008), not feedback or signal strength; no learning trends at stage resolution | Plan Framing, R3, §0d |
| R1: behavioral modeling lacks a direct comparison; 16 stimuli | Comparison code built, not run on the full file; write-up not started | Workstreams 0–1 |
| R2: integrate behavior, striatum and cortex | Analysis B respecified (2026-11-23): learners' aCAU feedback trend vs STG tone fit (PRcv doesn't decline). Spec written, not run. PPI (#53): learners' aCAU–primary auditory background coupling is below natives' at every stage (exploratory); feedback-locked coupling null | Plan R7 |
| R2: power / n=12 limitations | Not written | Workstream 4 |
| Univariate reporting (Table 5/8, Compare contrasts, figures) | Pipeline rerun on `scrubbed-splitfb` (#28–#33); text not updated | Workstream 3; plan R2, R4 |
| HCP connectivity (R2 ANOVA, caudate breakout, citations) | Moved to a separate manuscript | Workstream 2 |
| Discussion wording (p.11, p.17) | Writing only, last | Workstream 6 |

## Workstreams (in priority order)

### 0. Obtain subject-specific behavioral modeling results (blocking; code assumed unavailable)
**Status: results delivered, partially reviewed.** `2023-06-08_DecisionBoundModelingOutput.txt` — per-subject-run `BestFit`/`BestFitBIC` plus an `AllFits` column with BIC for every candidate model. This is the fit-statistics table formal model comparison needs.

**Decided:** drop CJH1/CJH2 entirely. Remaining candidates: UDX_1–5, UDY_1–6, CON_1–5, SPC, RAN.

**Confirmed:** the file covers Mandarin + non-Mandarin; only non-Mandarin (exactly 12: `FLT02, 04, 06, 09, 11, 12, 13, 14, 20, 25, 28, 30`) is analyzed, matching the notebook's own cached sample. `FLT07` is excluded separately (bad QA).

Data-quality flags re-checked against this grouping (mostly moot after dropping CJH):
- Sentinel BIC value — all 7 occurrences were `CJH1_1` wins in excluded/Mandarin subjects.
- SPC's low win-rate (11%, non-Mandarin) isn't explained by the Mandarin split. **Real test**: SPC's own BIC trend across runs 1→6 relative to the reduced candidate set, not raw win-count.
- `FLT02_01`'s `RAN` winner (`BestFitBIC=-6490.4`, malformed params) is still an apparent optimizer blowup — worth excluding.
- Methods detail still needs reconstructing from notes/drafts (fitting code unavailable).
- Model-recovery simulation (Workstream 1) still needs the actual model code — likely dropped.

**Formal model comparison — built and tested, not yet run on real data.** `08_behavioral-modeling/model_comparison.py` parses `AllFits`, restricts to non-Mandarin via `participants.tsv`, flags implausible BIC as failed fits, and produces (1) a direct per-subject comparison and (2) the real claim test — SPC's BIC relative to the best competitor, early vs. late, via the shared LOSO/permutation/bootstrap logic in `resampling_stats.py`. All paths are required CLI args (real path: `/ix1/bchandrasekaran/krs228/data/FLT/data_denoised/derivatives/behavior/2023-06-08_DecisionBoundModelingOutput.txt`). 20/20 checks passed (real-data smoke test + synthetic effect-detection).

### 1. Behavioral modeling: write-up + real model comparison + neural integration
- **Methods detail:** write model spec, fitting procedure, stimulus structure (16 = 4 tones × 4 talkers) from notes/drafts.
- **Formal model comparison:** unblocked — test SPC's BIC trend across runs 1→6 against UDX/UDY/CON/SPC/RAN, restricted to n=12.
- **16-stimulus defense:** dropped the model-recovery-simulation option (needs unavailable code) — fall back to a qualitative defense (trial count per stimulus across repeated runs; precedent in small-stimulus-set studies).
- **Neural integration (most-requested fix, both reviewers, fully feasible):** correlate each subject's SPC fit trajectory with feedback BOLD change in anterior caudate vs. putamen — exactly R2's proposed linkage. Needs only the Workstream 0 results table + existing `06_univariate/` pipeline. **Head start:** cells 223–232 of the notebook already have reusable merge/correlation scaffolding (built for raw accuracy, not SPC — adapt rather than rebuild).

### 2. Connectivity (HCP) reporting fixes — mostly low-effort
*Moved to a separate manuscript (decided by 2026-10-30); not part of this revision. Kept for that paper.*
- Pull the already-computed `anova_pfc_full.tsv` into the manuscript (R2's ask).
- **Caudate×rostral-caudal breakout — gap confirmed real; user computing it themselves.** No file in `hcp7t_mrtrix3_TianS2/stats_exports/` (22 checked) splits both factors at once for either auditory or PFC connectivity. Raw per-subject connectome data is available locally (`/Users/dsj3886/data_local/derivatives/HCP_7T_diffusion/msmt_csd_nthreads-1/`), and `connectivity_statistics.ipynb` already has the right dataframe columns — just never exported this comparison.
- Same caudate-only rostral-caudal breakout needed on the PFC side, for reporting parity.
- Add citations for the frontal ROI selection (ms lines 280–283) — literature search, not code.
- State explicitly that connectivity draws on an independent normative HCP sample, not this study's participants.

### 3. Univariate fMRI reporting fixes
- *Superseded by #28/#32: one model (`scrubbed-splitfb`) for every contrast; left PP is t=3.14, q=.012 again.* **Sound discrepancy (#21) — decided: report `scrubbed`, don't diagnose.** Some Table 5 (sound) auditory-cortex ROIs lose significance under the modernized pipeline (e.g. left planum polare). Kept on `scrubbed` for consistency with feedback; the text should state that the updated preprocessing (scrubbing, fMRIPrep 25.2.5, T1w) changed these results. Confirmed at n=12 (#27): left PP still n.s. (t=0.79), right PP significant.
- **"Compare contrasts" section** — run (#27). To fix before reporting: drop the duplicated `IFGo`/`IFGt` (= `ParsOp`/`ParsTri`) from the FDR family; frame `pPUT` follow-ups as exploratory unless a priori; don't interpret the `event_type` main effect on its own.
- Table 5/8: state explicitly that non-significant regions were excluded via the univariate screening step — logic likely already exists upstream, just needs documenting in text.
- **Color-gradient legends — checked, not a code bug.** All three plotting paths already build a labeled colorbar; if submitted figures lacked one, it's a stale-figure/assembly issue, not code. Regenerate and confirm visually.
- Fig 4C/3B duplicate — not a pipeline bug; trace the correct source image and fix in the manuscript document directly.

### 4. Power / limitations framing
- Add a paragraph acknowledging n=12 constrains the univariate analyses (R2's ask); justify exploratory pairwise testing (a priori regions, transparency for replication).
- Consider narrowing some ANOVAs to targeted a priori contrasts (anterior caudate vs. putamen specifically) instead of exhaustive 8-ROI×hemisphere×stage designs.

### 5. New analyses to strengthen the small-N case
**Status: headline claim confirmed on the current data (corrected 2026-11-04, #26).** Input: `derivatives/nilearn/group_space-T1w_fwhm-0.00/univariate-results_network-tian-S2_contrast-fbcorrectvswrong.tsv` (n=12, `scrubbed`+collapsed-nuisance). Results: `group_space-T1w_fwhm-0.00/robustness_summary.csv` (rerun 2026-11-04 on the current TSV):
- **`aCAU` learning-stage trend**: mean −0.59, t=−3.30 (p=.007, d=−0.95), exact sign-flip permutation p=.0073, **LOSO 12/12 folds preserved**, bootstrap 95% CI [−0.92, −0.25]. **Monte Carlo stage-shuffle p=.138 — not significant** (see caveat below).
- **`aPUT` trend**: t=0.08, p=.94 (Monte Carlo p=.93), not significant — expected, not a failure: the manuscript's putamen claim is a *sustained* (non-declining) response.
- **`aCAU`-minus-`aPUT` trend (the actual double-dissociation claim)**: mean −0.61, t=−2.90 (p=.014, d=−0.84), exact sign-flip p=.0166, **LOSO 12/12**, bootstrap CI [−1.01, −0.21].

**Caveat — the two permutation tests disagree for `aCAU`.** The exact sign-flip tests the `[-1,0,1]` contrast itself (final − early; middle has weight 0) and is significant. The Monte Carlo test shuffles all three stage labels within subject, so permutations that move the middle stage into early/final widen the null — p=.138. Interpretation: the data support a final-vs-early *difference*, not a clearly monotonic three-stage *decline*. Plan for the manuscript: lead with the sign-flip/LOSO/bootstrap results (they test the claim as stated), report the Monte Carlo p alongside it with that interpretation, and phrase the claim as early→final rather than a linear decline. Check the robustness figure's per-subject panel for whether the middle stage is the noisy one.

Still answers R1's "wouldn't replicate at n=12" — the differential effect survives every leave-one-out fold — but with smaller effects than the old (superseded) numbers: t=−4.03/−4.21, exact p=.0034/.0024. Don't use those in the manuscript.

**Figure — done (2026-11-03)**: `06_univariate/plot_robustness_checks.py --mode=roi`, run against the real TSV above — a "robustness panel" (per-subject slopes · LOSO caterpillar · exact-permutation null · bootstrap CI), one row per contrast (aCAU / aPUT / aCAU−aPUT). The one-row `--mode=spc` variant (SPC behavioral trend from `model_comparison.py`'s `spc_relative_bic_early_late.csv`) is not yet run. See `09_integration/archive/INTEGRATION_PLAN.md` for the fuller menu of robustness-plot options.

**Scope — headline claims only.** Primary target: anterior-caudate-vs-putamen feedback learning-stage interaction (Table 8). Table 5 (sound) is a secondary extension if time allows.

**Summary scalar (reused, not re-derived per check):** per-subject linear learning-stage trend (weights `[-1,0,1]` across early/middle/late) per ROI, and the aCAU-minus-aPUT difference in that trend — the same scalar Workstream 1's neural-linkage analysis needs.

**Three checks:**
1. **LOSO stability** — 12 folds, report how many preserve direction/significance.
2. **Permutation**, alongside (not replacing) parametric stats — exact sign-flip (2^12=4096, fully enumerable) for pairwise pieces; Monte Carlo (~10,000 iters) for the full 3-level stage factor/interactions.
3. **Bootstrap 95% CI** on effect size (~10,000 resamples) — avoids leaning on RM-ANOVA's normality/sphericity assumptions at n=12.

**Where this lives:** `group_level_all_ROI.ipynb` writes the per-subject/ROI/stage beta table (the TSV above) and, in its last cell, the per-subject trend scalars (`group_space-T1w_fwhm-0.00/roi_trend_scalars.csv`). `06_univariate/robustness_checks.py` loads the TSV and writes `group_space-T1w_fwhm-0.00/robustness_summary.csv`. No new dependencies (`pandas`/`numpy`/`scipy`); LOSO/bootstrap/permutation are plain loops for Methods-section precision.

**Explicitly ruled out:** individual-differences connectivity work (no within-subject DWI); further exploratory modeling/classifiers (worsens multiple comparisons); behavioral model-recovery simulation (needs unavailable code).

### 6. Discussion text clarifications (writing-only)
- P.17 lines 541–543: specify whether the caudate/putamen claim is sound-related, feedback-related, or both.
- P.17 lines 568–570: clarify whether the caudal-dorsal-striatum auditory-transmission claim is supported by DWI, fMRI, or both.
- P.11 lines 334–336: adopt R2's suggested rephrasing.

### 7. Processing / GLM modernization
**Status: run to completion on the cluster (2026-09-04).** fMRIPrep 25.2.5 finished (#16); the confound/GLM upgrade is live in `univariate_glm.py` and iterated well beyond original scope (#18/#19). Feedback now matches the manuscript's key findings; the sound discrepancy (#21) was resolved by the single model (#28/#32).

- **Confound/GLM upgrade — done.** Replaced the manual `conf_keep_list` (aCompCor disabled, no scrubbing) with `load_confounds_strategy(denoise_strategy='scrubbing', fd_threshold=0.9, std_dvars_threshold=1.5)`, passing `sample_mask` into `model.fit()`. Every run is kept regardless of retained-fraction (n=12 means every run counts); per-run stats logged to `derivatives/nilearn/qc/`.
- **fMRIPrep bump — decided: 25.2.x LTS**, not just 23.2.1. The 22.1.1→23.2.1 jump fixes fieldmap/SDC masking; 25.2.x additionally picks up brain-mask dilation fixes and a support window through Oct 2029. No version in range is 7T-specific — this is a general-accuracy/longevity upgrade.
  - New output tree, not overwriting 22.1.1 (`03_fmriprep/run_fmriprep_denoised_25.2.5.sh`) — **done, run**.
  - New Singularity container (`fmriprep-25.2.5.simg`, built from head node) — **done**.
  - FreeSurfer regenerated fresh under the new version rather than reusing 22.1.1-era recon-all output — **done**.
  - `--skip-bids-validation`, explicit `--output-layout bids` — **done**. SBATCH/internal memory mismatch (54G vs. 64000MB) — **found and fixed, both 64G**.
  - **Cost:** cascades through `05_masking/`, `06_univariate/`, `07_rsa/` (if revisited), Workstream 1 — effectively a full pipeline re-run against a second derivatives tree.

### 8. Native (T1w) participant-space analysis
**Status: run to completion on the cluster (2026-09-04).** ANTs atlas warps ran successfully (transform-filename assumption confirmed correct). T1w masking now also covers PFC (`carpet_pfc`, added on request — see #17). Both `sound` and `feedback` GLMs now default to T1w. The MNI-space surface-plotting constraint (anticipated for whole-brain figures) also affected per-ROI surface figures in the notebook — fixed in #20.

Scope: three atlases warped to T1w — **Tian S2** (striatum; S3 dropped), **`subcort_aud`** (CN/SOC/IC/MGN), **`carpet_dseg`** (cortical+subcortical). `carpet_motor`/`carpet_pfc` reuse the same atlas file as `carpet_dseg` (label-subset only) — trivial follow-on once `carpet_dseg` exists in T1w.

- **Atlas warps** via `antsApplyTransforms ... -n GenericLabel` using fMRIPrep's MNI↔T1w transform (`GenericLabel` interpolation matters for discrete multi-label atlases, especially the small brainstem/thalamic `subcort_aud` targets). Written as `05_masking/warp_atlases_to_T1w.sh` — **run, transform filename confirmed correct**.
- **Three new `make_atlas_region_masks.py` branches** (`T1w`+`tian_S2`/`subcort_aud`/`carpet_dseg`), pointing at the warped per-subject files, reusing existing `roi_dict_*` definitions — **done**.
- **`T1w`+`tian_S3` intentionally not built** (out of scope).
- **Fixed `make_striatum_mask.py`**: repointed from `masks-tian-S3` to `masks-tian-S2`; fixed a hardcoded `22.1.1` path that ignored `--fmriprep_dir` — **done**.
- **Run scripts now pass `--space=T1w`** — **done**.
- **Kept a parallel MNI-space pipeline for whole-brain/gradient visualization** (`SecondLevelModel` group maps need a shared voxel grid) — ROI-level stats/ANOVAs move to T1w; whole-brain figures (`striatal_roi_plotting.py`/`roi_surface_plotting.py`/`striatal_yabplot.py`) stay MNI.
- `07_rsa/` inherits the same masking dependency and gains T1w "for free" once confirmed there's no searchlight/voxelwise component assuming a shared grid.
- **Manuscript framing caveat:** T1w warping is a precision/denoising improvement (avoids MNI-normalization interpolation blur for small structures), not more anatomically individualized ROI boundaries — still population-average parcellations.

## Suggested sequencing
*Historical (2026-11-04). The current to-do list is `09_integration/PAPER_OUTLINE.md`; reviewer status is in the table above.*

1. ✅ **Done.** Housekeeping: branch, `.gitignore`, starter `environment.yml`.
2. ✅ **Delivered; comparison code built, not yet run on the real full file.** CJH1/CJH2 dropped; `model_comparison.py` validated (20/20). 🔲 Methods write-up not started. 🟡 Neural-integration analysis: groundwork (sibling-repo dimensionality recompute, #24) now running on the cluster; the actual correlation/write-up (analysis B, `09_integration/TWO_GROUP_MANUSCRIPT_PLAN.md` R7) hasn't started.
3. ✅ **Run to completion.** fMRIPrep 25.2.x built and run to a separate tree (Workstream 7); `05_masking/` re-run against it.
4. ✅ **Run to completion.** Tian S2/`subcort_aud`/`carpet_dseg`/`carpet_pfc` warped to T1w (Workstream 8); transform confirmed correct.
5. ✅ **Done, substantially beyond original scope.** Confound/GLM upgrade live; run scripts use `--space=T1w`. Found/fixed real data-loss/API bugs, added scrubbing ablation + permanent collapsed-nuisance design, confirmed feedback replicates the manuscript (#19). Sound stays on `scrubbed` despite its discrepancy (#21, decided). README needs a catch-up pass (not yet done).
6. 🟡 **Partially started.** Univariate: all analyses run at n=12 (#27). Remaining code fix: de-duplicate `ParsOp`/`IFGo` and `ParsTri`/`IFGt` in "Compare contrasts" FDR; rest of Workstream 3 is writing. Connectivity reporting (Workstream 2) not started — user doing it themselves.
7. 🟡 **Model comparison done; write-up not started; neural linkage groundwork in progress** (see item 2 / #24). `08_behavioral-modeling/` exists, README current.
8. ✅ **Headline double-dissociation confirmed on current data** (Workstream 5, corrected #26): `aCAU`-minus-`aPUT` learning-stage trend t=−2.90, survives all 12 LOSO folds, exact permutation p=.0166, bootstrap CI excludes 0. `aCAU` Monte Carlo stage-shuffle p=.138 (n.s.) — frame as early→final, not linear decline. Robustness figure, trend export, and `robustness_summary.csv` all current.
9. 🔲 **Not started.** Power-limitations paragraph (Workstream 4), then discussion clarifications (Workstream 6) — last, once analyses are final.
10. 🔲 **Not started.** Final formatting/scope pass once a journal is chosen. Merge to `main` only once the user is fully satisfied.

## Verification
- Re-run `group_level_all_ROI.ipynb` and `connectivity_statistics.ipynb` end-to-end after any stats change, to confirm tables/figures match text.
- Sanity-check the behavioral results table before trusting it: comparable fit-statistic basis across models; no inconsistent per-run/pooled mixing.
- Cross-check every reviewer comment against the final manuscript line-by-line before resubmission.
