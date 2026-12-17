# Two-group FLT results and methods reference: learners (non-Mandarin) vs native listeners (Mandarin)

*Reference for writing the paper: what each analysis found, how it was done, and how to word it. **The paper's
framing, section order and to-do list are in [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md)** (2026-12-10); this file no
longer holds a work order or open decisions. Cleaned up 2026-12-10: superseded results (plain PR, old-pipeline
numbers), the earlier framing debate and the response-to-reviewers plan removed. `../REVISION_PLAN.md` is the
progress log; the older plans are in `09_integration/archive/`.*

Learners n = 12 (FLT02 04 06 09 11 12 13 14 20 25 28 30), natives n = 13 (FLT03 05 08 10 15 17 18 19 21 22 23 24 26);
FLT07 excluded (QA). Every test uses one value per participant (REVISION_PLAN #33).

## Feedback contrasts: one job each

| Role | Contrast | Groups | What it shows |
|---|---|---|---|
| Headline | `fbcorrectvswrong` aCAU trend; aCAU−aPUT | learners | The original finding and its robustness (leave-one-out, permutation at n=12) |
| Specificity | `fbcorrect` aCAU−aPUT trend difference | both | The correct-feedback part of the shift is absent in natives |
| Decomposition | `fbwrong` = `fbcorrect` − `fbcorrectvswrong` | learners | Descriptive: correct −0.33, wrong +0.26, neither reliable alone; only their difference is (R3). Natives speak only to the correct part |
| Shared vs different | `sound` | both | Auditory cortex, aPUT, NAc-core in both; vmPFC (FMC) and STGp differ |

Say in Methods why the contrast changes: natives average ~1 wrong-feedback trial per run and six have none. Don't call the `fbcorrectvswrong` decline itself "learner-specific" -- that can't be tested.

Other model facts for Methods:
- One first-level model, `scrubbed-splitfb`, gives every contrast for both groups (`sound`, `fbcorrect`, `fbcorrectvswrong`). Per-ROI tables from `06_univariate/extract_roi_values.py`; stats in `06_univariate/group_stats.py` and `group_level_two_group.ipynb`.
- `resp` is modeled as a nuisance regressor, not reported: the response follows the sound by <1 s (TR = 3 s), and group RT differences would confound it.

## 0. Design logic

The stimuli are Mandarin tone categories (4 tones × 4 talkers). Natives already have the categories; learners learn
them in the scanner. Same sounds, feedback and session length. Accuracy: `04_behavior/two_group_accuracy.py` (§0b).

- An effect of **learning** should change across stages in learners and be absent or flat in natives (group ×
  stage).
- An effect of **auditory processing or repetition** should appear in both groups.
- An effect of **category knowledge** should be present in natives from run 1 and emerge over runs in learners.

In practice most group effects are level differences present from the first stage (§0b, §0d); within-session change
is carried by the striatal feedback response (R3).

## 0b. Where the evidence stands (updated 2026-12-10)

New-pipeline ROI numbers below are from `group_level_two_group.ipynb`: hemispheres and stages
averaged per participant, FDR across regions within group × contrast × network, learners n=12,
natives n=13. "q" is FDR-corrected.

Provenance: **new** = fMRIPrep 25.2.5, native T1w, current code (reportable once frozen).
Strength: ● supports the claim · ◐ suggestive / indirect · ○ no evidence yet.

### Similarities between groups

| Claim | Current evidence | Prov. / n | Strength | Missing |
|---|---|---|---|---|
| Sound drives auditory cortex in both groups | Sound > baseline: HG, PP, PT, STGa and STGp q<.05 in both groups (learners t=4.65–8.21; natives t=5.65–10.2); ParsOp in natives only (t=2.78). **But it's stronger in natives:** STGp natives > learners (d=−1.23, q=.036) | new, 12/13 | ● for "both"; ◐ for the STGp difference | Equivalence tests for the other auditory ROIs |
| Sound drives dorsal striatum in both groups | Sound > baseline: aPUT (learners t=6.96, natives 7.05) and NAc-core (3.93, 2.62) q<.05 in both groups. aCAU only in learners (3.54 vs 1.02); pPUT (3.62) and NAc-shell (2.86) only in natives. **No striatal ROI differs between groups** (aCAU t=1.40, all q>.05) | new, 12/13 | ● for aPUT/NAc-core; ◐ elsewhere | TOST, since "significant in one group only" is not a group difference |
| Practice speeds responses in both groups | RT run 1→6: learners t=-3.29, p=.007; natives t=-3.05, p=.011 | behavior, 12/12 | ● | Group × run test. Implication: any neural effect that only tracks RT is not learning |
| Cortical dimensionality similar | Cross-validated PR (PRcv, §0d): no group difference in any composite; learners higher in HG (d=.98) and PP (d=.84), q=.17. No PRcv trend in either group | new, 12/13 | ◐ | Equivalence test |
| Talker-invariant tone code in auditory cortex, both groups | Tone decoded across held-out talkers above chance in Primary, Association and IFG composites at every stage in learners (t=1.95–3.85); natives weaker and less consistent (§0d) | new, 12/13 | ● | -- |

### Differences between groups

| Claim | Current evidence | Prov. / n | Strength | Missing |
|---|---|---|---|---|
| Learners learn; natives are at ceiling | Accuracy run 1→6 (`two_group_accuracy.py`, 2026-11-13): learners .38→.82 (t(11)=6.68, p<.001); natives .945→.984 (t(12)=2.29, p=.041, nearly all run 1→2, then flat ≈.98: task familiarisation). **Group × run** F(5,115)=19.06, p<.001, ηp²=.45; group F(1,23)=38.9; run F=25.9, p_GG=.0001 | behavior, 12/13 | ● | Rest the claim on the interaction, not on "natives don't change". GG correction not reported for the interaction (pingouin); F is large enough not to matter |
| Medial frontal cortex responds differently to sound | FMC sound: learners below baseline (−0.35), natives above (+0.40); d=−1.44, q=.013, also the only group main effect surviving FDR in the group × stage ANOVA (F=13.0, q=.033) | new, 12/13 | ● (strongest striatal/frontal ROI group difference) | **Supplement only (decided 2026-12-17):** the PFC network is dropped from the main figures. One Results sentence, framed as default-mode deactivation with learners' higher task demands; `supp_sound_pfc*` figures. IFG stays (auditory network). `resp`-timing check not needed for the main text |
| aCAU feedback response changes with learning (relative to aPUT) | Learners, headline `fbcorrectvswrong`: aCAU trend t=−3.30, exact p=.007, LOSO 12/12; aCAU−aPUT t=−2.90, p=.017, LOSO 12/12. **Cross-group test (`fbcorrect`):** aCAU trend learners −0.33 (p=.083), natives +0.07 (p=.70), difference t=−1.59, p=.13, LOSO 1/25 -- not significant. **aCAU−aPUT trend differs between groups:** −0.66, t=−2.52, p=.019, permutation p=.018, LOSO 25/25, 95% CI [−1.15, −0.17]. **A relative difference:** none of the four component trends is significant (learners aCAU −0.33, aPUT +0.07; natives aCAU +0.07, aPUT −0.20). Learners' aCAU starts above natives' and ends level with them (stage gaps +0.30, +0.15, −0.11; t=1.40, 0.62, −0.41) | new, 12/13 | ◐ -- the differential trend is robust, but `fbcorrect` only partly captures the headline effect (R3) | Reframe around what `fbcorrect` measures (§2 R3). Describe the convergence descriptively; it isn't tested |
| NAc-shell feedback differs by group | `fbcorrect` NAc-shell: learners −0.22, natives +0.13; d=−1.06, p=.016, q=.099 | new, 12/13 | ○ (not FDR-significant) | Exploratory only |
| **Learners carry more tone information in superior temporal cortex** | Planned test (§0d): Association (STGa+STGp) tone fit d=1.50, q=.008, LOSO 25/25; decoding d=1.03, q=.052. Tone-specific (tone − talker d=1.24, p=.005), not signal strength (adjusted p=.002–.003), holds on correct trials only (d=1.39, p=.002). Present from the early stage | new, 12/13 | ● | Equal-trial control optional (§0d) |
| Caudate is less coupled with primary auditory cortex in learners | PPI background (seed-term) coupling with Primary, both caudate seeds: aCAU 0.021 vs 0.073, d=−1.16, permutation p=.009, q=.028 within seed; pCAU −0.012 vs 0.056, d=−1.36, permutation p=.002, q=.016; both q=.056 across 4 seeds × 3 composites. Putamen normal (aPUT 0.117 vs 0.109, pPUT 0.128 vs 0.107); aCAU–IFG normal. Present at every stage; no trend (aCAU group × stage p=.41, pCAU p=.98) (`ppi_two_group.ipynb`, REVISION_PLAN #53) | new, 12/13 | ◐ (exploratory) | Division test done: caudate − putamen × group d=−1.57, permutation p<.001, q=.003; position × group null (`ppi_two_group.ipynb` §7) |
| Putamen decouples from auditory cortex during the sound in learners | PPI `ppisound`, both putamen seeds: aPUT Primary −0.642 vs 0.049, d=−1.08, permutation p=.013, q=.034, Association d=−0.97, q=.034; pPUT Primary −0.29 vs 0.24, d=−0.99, permutation p=.024, Association d=−0.87, p=.039 (both q=.061). IFG n.s. Learners negative at every stage (aPUT); natives positive only early (both seeds). aCAU and pCAU ≈0 in both groups | new, 12/13 | ◐ (exploratory) | Division test done: caudate − putamen × group d=1.45, permutation p=.001, q=.006; position × group null. Natives' early-only coupling makes the per-seed values unstable |
| Learners' caudate is weighted toward frontal rather than auditory cortex | PPI seed term, caudate (aCAU + pCAU) IFG − Primary: learners 0.101 (p=.001), natives 0.004 (n.s.), d=1.56, permutation p<.001. Putamen control n.s. (d=−0.52); target × division × group d=1.53, permutation p=.001. About 60% from the Primary deficit, 40% from higher caudate–IFG (mostly pCAU, d=1.04). pCAU–IFG also diverges with stage (natives decline, trend difference q=.005) | new, 12/13 | ◐ (exploratory, post hoc) | Claim is IFG-specific (no PFC targets; MFG/SFG rerun dropped with PFC, 2026-12-17). Say post hoc in Methods |
| ~~Striatal–auditory coupling during correct feedback differs~~ | **Planned PPI test, null:** aCAU `ppifbcorrect`, all q>.47 (level, trend, ANOVA) | new, 12/13 | ○ | -- |
| ~~Tone-category structure emerges with learning~~ | **Not supported (2026-11-23):** no tone-fit or decoding trend in any region or composite, either group. Replaces the old learners-only RSA (22.1.1/MNI, pseudoreplicated "all regions" tests) | new, 12/13 | ○ | -- |
| Spectrotemporal (FST1) baseline differs | Pooled group sound map (n=21) only; group-difference section never updated; no stgrid PR yet | old | ○ | Everything |

### Feedback group difference: what it is made of, and how to word it
- **Decomposition (2026-11-17, R3):** neither the correct (−0.33, p=.083) nor the wrong (+0.26,
  p=.25) part of the headline changes reliably alone; only their difference does.
- **Wording for the feedback result (2026-11-17):** the groups differ in how aCAU changes
  *relative to* aPUT, not in either region alone. Don't write "learners' aCAU decreased while
  aPUT increased": learners' aPUT trend is ≈0 and no single-region trend is significant.
- **What drives it (stage-profile figure, two-group 6a):** caudate − putamen is the same in both
  groups at the middle stage. Learners drop in the final stage (≈ −0.03 → −0.61); natives start
  low (≈ −0.59) and rise. So "learners shift, natives don't" is wrong; write "in learners it fell
  in the final stage, whereas in native listeners it rose from a low early value". Natives' low
  early value may be task novelty (their accuracy also changed only run 1→2) -- a hypothesis.
  Check with the per-participant version (`show_participants = True`) whether a few natives
  drive it. The TOST result (natives' aCAU trend equivalent to 0) is about final − early only;
  don't extend it to "natives' caudate response is stable".

## 0c. Within-group results (2026-11-11)

From `group_level_all_ROI.ipynb` run separately for each group (learners: commit `2bf49c3`, values
unchanged by the refactor; natives: `0e616aa`, `analysis_group = 'Mandarin'`). One value per
participant throughout; q = FDR across regions within the table. **Feedback rows compare
different contrasts:** learners `fbcorrectvswrong`, natives `fbcorrect`. Learners' `fbcorrect` is
in the two-group notebook (section 2).

| | Learners (n=12) | Natives (n=13) | Reading |
|---|---|---|---|
| **Sound, striatum** (stages averaged) | aPUT 6.96, NAc-core 3.93, aCAU 3.54 (q<.01); pCAU, pPUT, NAc-shell n.s. | aPUT 7.05, pPUT 3.62, NAc-shell 2.86, NAc-core 2.62 (q<.05); **aCAU 1.02, pCAU −0.02 n.s.** | aPUT/NAc-core shared. aCAU sound response only in learners; pPUT/NAc-shell only in natives. None of these is a significant *group difference* (two-group 5b) |
| **Sound, striatum, hemisphere** | no hemisphere effect (F=0.42, p=.53) | hemisphere effect (F(1,12)=6.87, p=.022) and hemisphere × axis (p=.040); left t-values larger (aPUT-lh 9.06 vs rh 4.96; pPUT-lh 4.05 vs rh 2.38) | Left-weighted in natives only, but **not a group difference**: group × hemisphere (left − right, all striatal regions) −0.41, t=−1.25, p=.22, permutation p=.23 (two-group 5c; natives' t²=6.87 reproduces the F) |
| **Sound, striatum, stage** | pPUT declines: early vs final t=3.52, q=.029 (early t=3.06 vs baseline, then ~0.7) | pPUT sustained: early vs final t=1.03, p=.32 (early 4.31, middle 2.39, final 1.95) | **Not learner-specific.** Group test on the `[-1,0,1]` trend (two-group 4b): learners −1.41 (t=−3.52, exact p=.003, LOSO 12/12), natives −0.71 (t=−1.03, p=.32, very variable), difference −0.70, t=−0.88, p=.39, CI [−2.15, 0.81]. Both groups trend downward; reportable only as "declines in learners". No striatal stage main effect in either group |
| **Sound, auditory cortex** | HG, PP, PT, STGa, STGp q<.001; ParsOp q=.066 | Same regions, larger t (PT 10.2, STGp 9.47); ParsOp q=.020; **left PP t=3.96, q=.003** | Shared; stronger in natives (STGp group difference, two-group 5b). Table 5's left PP replicates in natives |
| **Sound, PFC** | Below baseline: FP −6.64, OFC −4.39, FMC −3.10 (q<.03); PreCG, FO positive | FP −2.97 (q=.043) only; **OFC −0.54, FMC +2.35 (q=.080)**; PreCG, FO, IFGo positive | Sound-evoked medial/orbitofrontal deactivation is **learner-specific** (FMC group difference q=.013; OFC q=.060). PFC hemisphere effect in learners only (F=11.96, p=.005) |
| **Feedback, striatum** | `fbcorrectvswrong`: aCAU decline (final − early t=−3.30, q=.043); aPUT positive (3.21, q=.049) | `fbcorrect`: aPUT positive (4.23, q=.007); **no stage change in any region** (all early-vs-final q=.90; stage F=0.17) | Natives' correct-feedback response is flat across the session |
| **Feedback, auditory cortex** | `fbcorrectvswrong`: STGp positive (3.84, q=.019) | `fbcorrect`: below baseline, strongest early (PT early t=−4.23, q=.025; HG/PP/PT stage-averaged q≈.09) | Learners' `fbcorrect` is also below baseline here (HG t=−6.15, two-group section 2): auditory cortex dips after correct feedback in both groups |
| **Feedback, PFC** | nothing survives | nothing survives | -- |
| **Sound vs feedback** (Compare contrasts) | sound > feedback in aCAU, aPUT, NAc-core and most cortex | sound > feedback in aPUT, pPUT, NAc-core, NAc-shell; **not aCAU** (F=1.50, p=.25); HG event × stage p=.040 | Mirrors the sound results above |
| **Brain–behavior** (uncorrected) | `fbcorrectvswrong` early: aCAU r=−.75, pCAU r=−.78 with accuracy | few, scattered (accuracy at ceiling) | Exploratory; natives' ceiling makes their correlations uninformative (§5 Risks) |

**What this adds to §0b**
- The clearest *new* learner-specific result is in the `sound` contrast: learners (not natives)
  show sound-evoked medial/orbitofrontal deactivation (FMC group difference q=.013). The other two
  candidates did not hold up as group differences (2026-11-12): pPUT's sound decline (group
  p=.39; natives decline too, just more variably) and the natives' left-weighted striatal sound
  response (group × hemisphere p=.22).
- Per-region trend group differences (two-group 6b, `gs.trend_difference_tests`, exploratory,
  2026-11-13): the correct-feedback (`fbcorrect`) trend differs between groups in **ParsTri**
  (d=−1.18, q=.030), **STGa** (d=−1.15, q=.030) and **ParsOp** (d=−1.00, q=.046). Learners stay
  flat or decline slightly (−0.13 to −0.24); natives increase (+0.47 to +0.76). Nothing survives
  in the striatum or PFC, and no `sound` trend differs. FDR is only within the 7 auditory regions;
  12 such families were searched. Check before interpreting: natives' auditory feedback response
  is below baseline early (§0c), so their "increase" may be recovery from an early dip rather
  than a learning effect.
- Laterality elsewhere (two-group 5c, exploratory): learners' PFC sound response is left-weighted
  (t=3.27, p=.008; natives t=1.54; group p=.088), and learners' `fbcorrect` is left-weighted in
  auditory cortex and PFC (t=2.58, 2.37). Only STGa `fbcorrect` differs between groups at p<.05
  (t=2.70, p=.013, q=.093). Nothing survives FDR.
- Natives show no stage-related change in any striatal response, sound or feedback. That fits
  "learning-related change is learner-specific", but it's absence of evidence until tested as
  group × stage (TOST or Bayes factor, §1 Power).

## 0d. Multivariate results (2026-11-23)

All 25 participants (12 learners, 13 natives), GLMsingle single-trial betas, fMRIPrep 25.2.5 T1w.
Notebooks in `10_multivariate/` (methods in R5). Stages and hemispheres averaged per participant
unless stated; LOSO = leave-one-out fits that keep the effect.

**Planned test: learners − natives tone information** (`rsa_two_group.ipynb` section 9; FDR over
2 measures × 3 composites):

| | RSA tone fit | Tone-across-talker decoding |
|---|---|---|
| Association (STGa, STGp) | **d=1.50, p=.001, q=.008, LOSO 25/25** | d=1.03, p=.017, q=.052, LOSO 25/25 |
| Primary (HG, PT, PP) | d=0.80, q=.068, LOSO 4/25 | d=0.85, q=.068, LOSO 10/25 |
| IFG (ParsOp, ParsTri) | d=0.84, q=.068, LOSO 8/25 | d=0.74, q=.080, LOSO 1/25 |

- **Time course:** Association tone fit d=0.90 / 0.84 / 1.04 (early / middle / final, each
  p<.05) -- present from the early stage, not built over the session. Decoding grows more
  (0.49 → 0.96, final p=.026). Per region, the group main effect in the group × stage ANOVA
  survives FDR in STGa (q=.011) and STGp (q=.034).
- **Not signal strength:** mean cross-validated distance and cvsignal don't differ in
  Association (p=.28, .46); the tone-fit effect survives either as covariate (Freedman–Lane
  p=.003, .002; decoding .042, .023).
- **Tone-specific:** tone − talker fit d=1.24, p=.005, LOSO 25/25; talker fit and talker
  decoding don't differ. Tone − talker decoding same direction, p=.086.
- **IFG is general, not tone-specific:** learners' cvsignal is higher there (d=.89, p=.039), and
  the IFG effect drops after adjustment (p=.10–.26). Effort/engagement fits IFG; STG is the
  tone result.
- **Not feedback:** feedback follows the sound by one TR, so each trial beta includes it (FLT2
  `check_feedback_separability.py`: separate single-trial feedback betas would inflate sound-beta
  variance ~6.5×). On correct trials only, Association tone fit holds (d=1.39, p=.002, LOSO 25/25)
  and Primary strengthens (d=1.16, p=.010, 25/25). Correct-only decoding drops (d≈.3–.4, n.s.),
  most likely from lost trials (learners keep about half their early trials; 46% of their early
  RDM pairs are empty), not removed feedback.
- **Held-out-run decoding** (train on one run, test on the other) is weak everywhere (Association
  d=.52, p=.21): the most conservative version; report as such.

**Other multivariate results**
- **Talker-invariant tone code:** tone decodes across held-out talkers in all three composites
  in learners at every stage; natives weaker and less consistent.
- **No learning trends anywhere:** RSA tone fit, decoding and PRcv show no `[-1,0,1]` trend in
  either group or between groups, any region or composite. Stage-to-stage RDM stability: nothing
  robust (learners' STGp settling p=.057).
- **Native-likeness:** learners' Primary native-minus-peer likeness rises (p=.022, LOSO 12/12;
  vs natives p=.013, 25/25). Uncorrected across 3 composites + 2 striatal ROIs × 2 measures;
  exploratory, supplement at most.
- **aCAU geometry (dropped):** with non-normalized RDMs learners' aCAU RDMs converged on each
  other; with noise normalization that's n.s. (p=.15), natives converge too (p=.014), and it
  rested largely on one stimulus (di3_aN). No behavioral (accuracy/confusion) model fit beyond
  tone. Supplementary at most.
- **Outcome decoding (correct vs wrong):** with stimulus centering (main), learners are at
  chance in every ROI including aCAU, with no trend. The univariate feedback decline has no
  trial-level pattern counterpart. Without centering IFG/STG are above chance (stimulus
  difficulty confound); natives come out below chance (7 qualify, ~7 errors each; centering
  artefact) -- not estimable.
- **PRcv:** null (no trend, no group × stage × level effect; HG/PP level d≈.9, q=.17). The
  learners' IFG decline in plain PR (12/12) is not supported by PRcv; plain PR is noise-inflated.

**Methods decisions behind these numbers**
- Crossnobis with noise shrinkage (multivariate noise normalization) is primary. Without it,
  a few high-variance voxels dominated several STGp RDMs (mean distances −374 to 956 vs ≈0.1
  elsewhere). Non-normalized RDMs: sensitivity check only; same direction, weaker.
- Repetition-split cross-validation validated: in natives, repetition- and run-split tone fits
  agree (difference 0.000 ± 0.006 per stage).
- Composites: IFG split out of the original four-region association composite (2026-11-23) on
  anatomical grounds; all three stay in the planned family. Splitting strengthened Association
  (four-region d=1.20 → STG-only 1.50). Say in Methods that IFG was first grouped with STG.

**Reading:** learners' superior temporal cortex holds more, tone-specific information than
natives' from the first stage, and it doesn't grow measurably after that. Consistent with
rapid, task-driven plasticity for the trained dimension (Feng et al. 2018; Yi et al. 2016;
animal work) finishing faster than the 2-run stage resolution, or with attention to tone in
listeners still learning it; timing can't separate them, but tone specificity argues against
general gain. Don't write that cortex doesn't change.

**Still optional:** a trial-matched correct-only control (subsample natives' correct trials to
learners' counts) would make the correct-only decoding comparison fair. Not needed for the RSA
result, which holds as is.

## 1. Sample (for Methods)

| Group | Behavior | Imaging | Notes |
|---|---|---|---|
| non-Mandarin (learners) | 12: FLT02 04 06 09 11 12 13 14 20 25 28 30 | same 12 | Behavioral modeling n = 11: FLT28 is absent from the 2023 fits file; FLT02 is included with all 6 runs, run 1 too (its response coding is corrupted; dropping it changes nothing) |
| Mandarin (natives) | 13: FLT03 05 08 10 15 17 18 19 21 22 23 24 26 | same 13 | |
| Excluded | FLT07 (bad QA) | | |

FLT15's 2025 reconversion stored keys as floats (`resp_6.0`), which the old accuracy scripts scored as wrong; fixed
in `create_behav_confusion_matrices.py` (`f36d397`) and `behavior_analysis.ipynb`. Their missed responses are labelled
`fb_wrong` (no `fb_noresp`), which affects only `fbcorrectvswrong`, a contrast natives aren't analysed on.

Power, stated once and used everywhere: 12 vs 12, two-sided α=.05, 80% power needs d≈1.2 for a group difference;
interactions need more. Keep the number of primary group tests small, report effect sizes with CIs, and support
every "absent in natives" claim with an equivalence test (TOST) or Bayes factor, not a non-significant p.

## 2. Analyses, section by section

*Out of scope: the HCP structural-connectivity (DWI) analyses (separate manuscript).*

### R1. Behavior and strategy (main text)
- Accuracy: `04_behavior/two_group_accuracy.py` reads the corrected `run_accuracies.tsv` and writes per-run means
  with 95% CIs, run 6 vs run 1 within each group, the group × run mixed ANOVA and
  `04_behavior/behav_acc_two-group.{png,svg}`. Accuracy is per-category accuracy averaged over categories, on
  answered trials.
- RT: group × run model still to port from the old repo's `behavior_analysis.ipynb` (outline to-do).
- Response confusion matrices for both groups (old repo has the code and outputs).
- Strategy modeling (`08_behavioral-modeling/model_comparison.py`, run 2026-12-11 on the full 2023 fits file;
  outputs in `08_behavioral-modeling/model_comparison/`): **learners only**. Natives at ceiling make strategy fits
  uninformative -- say so. Optionally show natives' best-fitting model descriptively; the BIC file includes them.
  Feeds the dual-system interpretation (outline).
  - **Sample: n = 11.** FLT28 is missing (no rows in the fits file; check whether they were ever fit). FLT02 is
    included with all 6 runs, run 1 too, although its response coding is corrupted; dropping it: −10.7, p = .025,
    permutation p = .028.
  - **As run** (SPC − best other model, late − early): mean Δ-BIC −11.2, t(10) = −2.74, p = .021, exact permutation
    p = .022, bootstrap CI [−18.7, −3.6], direction kept in 11/11 leave-one-out folds; 9/11 learners improve.
  - **Caveat: failed fits are uneven.** Rule-model fits often return a non-converged BIC of about 2012–2015 (filtered
    as invalid); SPC never does and RAN almost never does. Failures cluster early: 81% of rule fits invalid in run 1,
    50% in run 6, and five runs have no valid rule fit at all (FLT11 runs 1, 3; FLT13 runs 1, 4; FLT20 run 1). So in
    6 early runs the "best other" is RAN, and part of the as-run effect is behavior moving away from random (best
    rule − RAN also improves: −28.6, p = .001).
  - **SPC − best rule model only** (59 runs with a valid rule fit): −8.8, p = .064, permutation p = .065. This is the
    comparison the dual-system claim needs; same sign, marginal.
  - Overall winners: a rule model (UDX/UDY/CON) for 9/11, SPC for 2/11 (FLT12, FLT14).
  - Wording until resolved: "a modest shift toward procedural (SPC) fits, marginal against rule-based models". Don't
    rest the striatal interpretation on it alone.
  - Open: what the ~2012/2015 values are (2023 fitting code's failure value, or rule models that can't fit
    near-chance responding?); a refit with better starts would be the clean fix; recover FLT28.

### R2. Striatal sound response (Tian S2) -- run 2026-11-04
- Done: all 26 participants through `univariate_glm.py --event_type=feedback` (one model,
  `scrubbed-splitfb`, grouped by stage), which saves `sound` alongside the feedback contrasts.
  The sound discrepancy (REVISION_PLAN #21) is resolved by this model.
- Results: see §0b. aPUT and NAc-core respond in both groups; no striatal ROI differs between
  groups in overall level or at any single stage; no striatal group × stage interaction
  survives FDR.
- Prediction check: "sound response in posterior striatum in both groups" is only partly met --
  pPUT is significant in natives only, and pCAU in neither once tests use one value per
  participant (REVISION_PLAN #33).
- TOST implemented 2026-11-12 (two-group section 5d, `gs.equivalence_tests`); not yet run on the
  real data. **Equivalence bounds -- fixed here before running; don't change them after seeing
  the results.** Raw beta units, each tied to a learner effect and computed in the notebook:

  | Claim | Test (striatal regions; FDR within claim) | Bound |
  |---|---|---|
  | Striatal sound level similar in both groups | learners − natives, stage-averaged `sound` (Welch) | half the striatal mean sound response (all six regions, both groups) |
  | Natives' striatal feedback response doesn't change | natives' `fbcorrect` `[-1,0,1]` trend vs 0 | \|learners' headline aCAU `fbcorrectvswrong` trend\| (≈0.59) |
  | Natives' striatal sound response doesn't change | natives' `sound` trend vs 0 | \|learners' pPUT `sound` trend\| (≈1.41, their largest sound change) |
  | pPUT sound decline similar in both groups | learners − natives, `sound` trend | same as above |

  Report each result as the verdict plus `bound_reached` (the smallest bound that equivalence
  would pass) and BF01. With 12 vs 13 expect equivalence only at large bounds (≈ d 1.2
  two-sample, 0.85 one-sample); an inconclusive TOST is worded "we can't rule out a difference
  smaller than `bound_reached`".
- **TOST results (2026-11-12):**
  - Sound level: no region equivalent at ±0.66. `bound_reached` 1.26 (aPUT) to 2.87 (pCAU); BF01
    1.4–2.6. "Present in both groups" can only mean "significant within each group"; don't
    write "similar".
  - Natives' feedback change: **equivalent in aCAU** (trend 0.07, 90% CI [−0.26, 0.40], q=.024,
    BF01=3.4) and NAc-core (q=.024, BF01=3.6); the other four just miss (q=.084, `bound_reached`
    0.64–0.67 vs 0.59). Natives' aCAU `fbcorrect` change is smaller than the learners' headline
    effect. **Caveat:** the bound comes from learners' `fbcorrectvswrong` (0.59), but learners'
    own `fbcorrect` aCAU trend is only −0.33, inside natives' `bound_reached` (0.40). So this
    shows natives lack a change of the headline's size, not that they differ from learners on
    the same contrast (that's the planned test, p=.13). Don't re-pick the bound after the fact.
  - Natives' sound change: none equivalent at ±1.41 (`bound_reached` 1.38–2.30; BF01 2.0–3.4).
  - pPUT sound decline, learners − natives: inconclusive (`bound_reached` 2.08, BF01=2.1).
    The pPUT result is neither learner-specific nor shown to be shared.
- Done 2026-11-12 (two-group 4b): pPUT sound trend × group. Learners decline (t=−3.52), natives
  don't significantly (t=−1.03), but the groups don't differ (t=−0.88, p=.39). Report as a
  within-learner effect, not a learner-specific one; secondary (chosen after the §0c results).
- Done 2026-11-12 (two-group 5c, `gs.laterality_tests`): group × hemisphere. Striatal sound:
  natives left > right (t=2.62), learners not (t=0.65), group p=.22. No striatal laterality claim
  beyond "natives' response is left-weighted".

### R3. Striatal feedback
**Constraint:** natives get ~1 wrong-feedback trial per run (~2 per stage), so
`fb_correct − fb_wrong` cannot be estimated for them by stage.
- **Contrast A (both groups): `fb_correct` vs baseline**, per stage. Learning account: correct
  feedback is informative early for learners and becomes predictable → aCAU decline in learners;
  uninformative throughout for natives → low and flat.
- **Contrast B (learners only): `fb_correct − fb_wrong`** -- the existing headline, unchanged.
- ~~Code~~ Done: `fbcorrect` is saved by `univariate_glm.py`. Contrasts naming a regressor missing
  from a run are skipped and logged (`_estimable_contrasts`). `fb_wrong` coverage in natives:
  `fbcorrectvswrong` exists for 6/13 early, 3/13 middle, 1/13 final; six natives have none.
- ~~Stats~~ Done in `group_stats.trend_group_difference` (Welch t, group-label permutation 10k,
  bootstrap CI, LOSO), with two-group functions added to `resampling_stats.py`, instead of a
  `--group_col` option on `robustness_checks.py`.

**Results (2026-11-04):**
- **The A-reproduces-B check failed.** In learners, aCAU `fbcorrect` trend −0.33 (t=−1.91,
  p=.083) vs `fbcorrectvswrong` −0.59 (t=−3.30, p=.007); the two trends correlate r=.24 (p=.45).
- Because contrasts are linear, B − A = −`fb_wrong`, so learners' implied wrong-feedback trend is
  about +0.26. **The headline decline is roughly half less response to correct feedback and half
  more response to wrong feedback.** Natives have too few errors to measure the second half.
- Planned group tests on A: aCAU difference not significant (t=−1.59, p=.13, LOSO 1/25).
  aCAU−aPUT differs robustly (−0.66, t=−2.52, p=.019, permutation p=.018, LOSO 25/25,
  CI [−1.15, −0.17]): learners −0.39 (p=.052), natives +0.27 (p=.18).
- Components (2026-11-17): learners aCAU −0.33, aPUT +0.07; natives aCAU +0.07, aPUT −0.20.
  None is significant alone, so the result is the *relative* change. In learners it's mostly aCAU
  falling; in natives it's mostly aPUT falling while aCAU stays flat (TOST-equivalent to 0, R2).
- Convergence (descriptive): learners − natives aCAU `fbcorrect` by stage is +0.30, +0.15, −0.11
  (t=1.40, 0.62, −0.41). Learners' aCAU starts above natives' and ends at their level. No stage
  differs significantly; a formal test would be the trend difference above (aCAU alone p=.13).
  Fine to show in a figure and describe; don't claim it as a result.

**Reporting (decided 2026-11-17):** lead with the aCAU−aPUT differential `fbcorrect` trend as the cross-group result, keep `fbcorrectvswrong` as the learner-only headline, and report its decomposition into correct and wrong parts (`fbwrong`, learners only). Say plainly that `fbcorrect` captures only the correct-feedback part.

**Decomposition results (2026-11-17, two-group section 4c; all 12 learners, every stage):**

| aCAU trend, learners | mean | t | p | LOSO |
|---|---|---|---|---|
| `fbcorrectvswrong` (headline) | −0.59 | −3.30 | .007 | 12/12 |
| `fbcorrect` | −0.33 | −1.91 | .083 | 1/12 |
| `fbwrong` (derived, exact) | +0.26 | 1.22 | .25 | 0/12 |

aCAU−aPUT: −0.61 (p=.014) / −0.39 (p=.052) / +0.22 (p=.37). aPUT: nothing.
- Neither part is reliable alone; only the difference is. The parts covary across learners
  (aCAU r=.59, p=.042), most likely because both are measured against the same implicit
  baseline, and that shared variance cancels in the difference.
- **Wording:** "the caudate's response to correct feedback declined relative to wrong
  feedback", with the components given descriptively. Don't claim "half less correct, half more
  wrong" as a finding.
- **For the group test:** natives can only be tested on `fbcorrect`, which is marginal even in
  learners, so the aCAU-alone group test (p=.13) is weak by design and its null says little. The
  aCAU−aPUT difference removes shared variance, which is the stated reason the cross-group claim
  rests on it (p=.019). The group test is conservative: it uses the noisier half of the effect.

### R4. Cortical and PFC ROI networks -- run 2026-11-04; per-group 2026-11-11
Between-group tests are in `group_level_two_group.ipynb` (IFGo/IFGt dropped as duplicates of
ParsOp/ParsTri). Since 2026-11-11, `group_level_all_ROI.ipynb` also runs the full per-group
analysis (ANOVAs, post hocs, Table 5/8-style tables, brain plots) for either group via
`analysis_group`; within-group results are in §0c.
- PFC sound: learners' FMC/OFC/FP deactivation is mostly absent in natives (§0c). Worth framing
  as a learner-specific frontal response to the sounds, with FMC as the FDR-surviving group
  difference.
- Per-ROI group differences (section 5b; stage-averaged and per stage): `sound` FMC and STGp
  survive FDR (§0b); OFC `sound` is close (q=.060). Nothing survives per stage.
- Group × stage ANOVA: only FMC `sound` (group main effect) survives FDR.
- **Naming:** FMC is presumably Harvard-Oxford "Frontal Medial Cortex" (the other PFC labels
  match that atlas; confirm against the mask source). Anatomically it's ventromedial PFC. In the
  text and on slides, write "ventromedial prefrontal cortex (vmPFC; Harvard-Oxford FMC)" once,
  then vmPFC. Task-related vmPFC deactivation is common, which gives the learner-only
  deactivation an interpretation (effortful listening) -- untested, so Discussion only.
- Learners' `fbcorrect` is below baseline in auditory cortex (HG t=−6.15, PP, PT); natives'
  isn't significant but has the same sign.

### R5. Cortical tone information, decoding and dimensionality (FLT2)
- **Dimensionality: cross-validated PR (`PRcv`; cvPCA, Stringer et al. 2019), null** (§0d). Plain PR on
  stimulus means is inflated by noise and depends on trial and voxel counts, so FLT2's earlier plain-PR results
  (pooled stage decline, group × ROI topography) are not reportable. D_sheng saturates and isn't used. `PRcv` uses
  two halves that split each run's repetitions of a stimulus, not runs (a run split counts learning as noise);
  `PRcvrun` is the natives' check; results are checked against `cvsignal`. Group level:
  `10_multivariate/dimensionality_two_group.ipynb` (planned Primary-composite trend, group × stage × level mixed
  model, per-region tests). Supplement at most.
- Per-subject processing stays in FLT2; every reported number is computed in `10_multivariate/` from
  `participants.tsv`.
- **RSA (run 2026-11-23; results §0d):** FLT2 `rsa_roi.py`, per stage, crossnobis on GLMsingle
  single-trial betas with **noise shrinkage (the default since FLT2 `69c1c20`)**,
  cross-validated over repetition splits (`--cv=rep`, as for `PRcv`; `--cv=run` is the natives'
  check). `run_rsa_roi.sh` / `loop_run_rsa_roi.sh` (25 participants, stages only). Group level:
  `10_multivariate/rsa_two_group.ipynb` -- tone/talker tau-a fits, noise ceilings (≈0
  everywhere), trends, per-stage group differences, stability, native-likeness, behavioral model
  RDMs (supplementary), and the planned test (section 9). Caveat: tau-a fits to tone and talker
  trade off; the tone − talker specificity check addresses it.
- **Composites** (`multivariate_data.COMPOSITES`, mean of member-region values): Primary (HG, PT,
  PP), Association (STGa, STGp), IFG (ParsOp, ParsTri). Used by all three multivariate notebooks.
- **Multivariate scope (decided 2026-11-17; extended 2026-11-23):**
  - No standalone tone decoder: crossnobis tone fit already measures tone discriminability, and
    leave-one-run-out decoding would count learning between runs against it.
  - **Cross-talker generalization decoding** (FLT2 `decoding_generalization.py`,
    `10_multivariate/generalization_two_group.ipynb`): tone trained on three talkers, tested on
    the fourth -- the direct test of a talker-invariant category code -- and talker across tones
    as the control. Folds split stimuli, not runs; `--hold_out_run` as the conservative version.
  - **Planned learners-vs-natives tone-information test** (RSA section 9): tone fit and tone
    decoding in the three composites, with signal (mean distance, cvsignal), unlearned-dimension
    (talker) and specificity (tone − talker) controls, and adjusted (Freedman–Lane) tests.
  - **Feedback control:** feedback can't be modeled separately per trial (one TR after the
    sound; FLT2 `check_feedback_separability.py`), so tone measures are rerun on correct trials
    only (`--trials=correct` in `rsa_roi.py` and `decoding_generalization.py`; trial outcomes from
    `trial_outcomes.py`).
  - **Outcome decoding** (FLT2 `decoding_outcome.py`, generalization notebook section 7):
    correct vs wrong per ROI and stage, centered within run × stimulus (main), run × response
    key, or run only.
  - **RSA, representational change** (stage stability) and **native-likeness** (natives'
    leave-one-out template, peer-likeness control).
  - Deferred: representational connectivity (striatum–cortex RDM similarity); striatal noise
    ceilings are ≈0, so not worth it here.
  - Out of this paper: trial-level evidence vs choice, stimulus-vs-choice on errors (motor
    confound), group-membership decoding, run-level time courses (single-run RDMs too noisy).
  - The old `07_rsa/` is archived (`archive/07_rsa/`).

### R6. Acoustic baseline (FST1, stgrid) -- in or out of the paper: undecided (outline)
Stgrid has no learning and no tone categories, so it answers: **are the FLT2 group differences
already present for basic spectrotemporal sound structure (trait/baseline), or specific to tone
categories (experience)?**
- PR: group × ROI on stgrid; then within-subject tonecat-vs-stgrid × group.
- **Trial matching is mandatory:** stgrid has 2 runs (2 presentations per stimulus); tonecat has
  ~18 per stimulus. Recompute tonecat PR from 2 presentations per stimulus (e.g. first
  presentation of each stimulus in runs 1–2) before any cross-task comparison.
- Tuning maps (`analyze_stgrid_spectrotemporal.py`): group × ROI on spectral/temporal preference
  and selectivity. Port to the 25.2.5/T1w GLMsingle dir, and replace the current per-ROI test
  against the grand mean of all ROIs (non-independent reference) with an RM/mixed ANOVA or a
  stimulus-label permutation.
- All current FST1 outputs are 22.1.1/MNI; nothing is reportable until rerun.
- Status (2026-10-30): stgrid GLMsingle (T1w, block design via `stimdur`; one block per stimulus
  per run, so already single-trial) re-run; masking + `dimensionality_roi.py` not recorded; RD
  notebook never executed; `analyze_stgrid_spectrotemporal.py` still reads `glmsingle_stgrid/` in
  MNI.
- **Integrity checks (open, very low importance):** with one T1w per participant, T1w space doesn't move on a
  rerun, and a re-estimated MNI→T1w transform shifts atlas boundaries by about a voxel, so neither check can plausibly
  change the tonecat results; item 2 matters only if FST1 is in. fMRIPrep ran twice into the same `denoised_fmriprep-25.2.5/` tree
  (`--task tonecat` in this repo, then FST1's `run_fmriprep_stgrid.sh` with `--task stgrid`).
  1. Did the stgrid pass rewrite anatomical outputs this repo depends on (`desc-preproc_T1w`,
     `from-MNI152NLin2009cAsym_to-T1w` xfm, brain mask)? Compare mtimes/checksums with the
     tonecat-era files. If they changed, the T1w masks from `05_masking/warp_atlases_to_T1w.sh`
     were built on a transform that no longer matches -- re-warp or show equivalence.
  2. tonecat vs stgrid `space-T1w` BOLD affine/shape, one file each per subject (nibabel, five
     minutes). There's one mask directory per subject, resampled to whichever task's file sorts
     first; if the grids differ, the fix is per-task mask trees, not a different reference.

### R7. Integration (outline section 4; PPI is the fallback)
- **Striatum ↔ cortex (analysis B), learners. Respecified 2026-11-23** (the original cortical
  scalar, the PR trend, has no change to correlate with: PRcv trend ≈0 in learners, §0d). Write
  this spec, dated, at the top of `integration_B.ipynb` before computing any correlation:
  - Striatal scalar: aCAU `fbcorrectvswrong` `[-1,0,1]` trend (main; decided 2026-11-17);
    aCAU−aPUT differential (secondary). From `roi_trend_scalars.csv` (learners' univariate
    export).
  - Cortical scalar: **STG tone fit** -- RSA tone fit (tau-a, noise-normalized crossnobis) in the
    Association composite (STGa+STGp), hemispheres and stages averaged per learner. A *level*,
    not a trend: the learner advantage is present from the first stage and doesn't grow (§0d).
    From `stats_two-group/rsa_crossnobis-noiseshrinkage_cv-rep/model_fits.tsv` (RSA notebook
    export). Secondary, pre-specified: STG tone-across-talker decoding (same averaging), from
    `stats_two-group/decoding_generalization/decoding.tsv`.
  - Question: do learners whose STG carries more tone information show a larger striatal
    feedback decline? Predicted sign: **negative r** (higher tone fit ↔ more negative aCAU
    trend). Two-sided test; the sign is the prediction, not a one-tailed test.
  - Specificity, both sides, no new runs: (a) cortical -- STG **talker** fit should not
    correlate with the aCAU trend; (b) striatal -- the aPUT `fbcorrectvswrong` trend should not
    correlate with STG tone fit. Report both alongside the main r.
  - Test: Pearson (Spearman as robustness), bootstrap 95% CI, LOSO, exact sign-flip permutation
    (`resampling_stats.py`); table via `stats_fmt.py`. n=12, correlational: "co-varies with".
    Power is low (r≈.7 needed for 80% at n=12); a null is uninformative and should be reported
    with its CI.
  - Natives: not in the test (the headline contrast isn't estimable in participants who rarely
    err). Their STG tone fit can go on the plot's x-axis range descriptively.
- **Merge layer** (`09_integration/`): `subjects.csv` (§1); `roi_crosswalk.csv` (Tian S2 ↔
  auditory `dseg` ↔ carpet labels); this repo's trend export `roi_trend_scalars.csv` -- done
  2026-11-03 (last cell of `group_level_all_ROI.ipynb`); the RSA and decoding exports above;
  `integration_B.ipynb` merges on `participant_id` and runs the battery.
- **Brain ↔ behavior, learners:** accuracy gain (final − early) and final accuracy vs aCAU trend
  and vs STG tone fit.
- **Group difference ↔ baseline:** does the STG tone-fit group difference survive covarying the
  same subject's stgrid cross-validated signal or PR in STG (R6)? Tells experience from trait.
- **SPC strategy ↔ striatum (promoted 2026-12-10):** SPC `late_minus_early` Δ-BIC (learners) ↔ aCAU feedback
  trend, and ↔ STG tone fit. Tests the dual-system interpretation the paper now uses (outline). Use the SPC − best
  rule-model Δ (R1 caveat), n = 11 (no FLT28).

## 3. Methods notes and figures

- **Methods:** participants and language background; same task for both groups; GLMsingle; stage
  split; feedback contrasts and why (`fbcorrect` both groups, `fbcorrectvswrong` learners); equivalence testing. State that
  response onsets are modeled as a nuisance regressor and not reported (sound–response
  separation <1 s at TR=3 s), and that all ROI tests use one value per participant.
- **Methods additions for FLT2/FST1:** GLMsingle single-trial estimation (HRF library,
  GLMdenoise, fracridge; one column per trial) and how it differs from the nilearn
  condition-level GLM used for the striatum; PR definition and ceiling (min(n_stimuli,
  n_voxels); 16 stimuli in both tasks) and the voxel-count check (FLT2 §8d-ii); shared stage split
  (runs 1–2 / 3–4 / 5–6) and `[-1,0,1]` trend; same per-subject T1w `carpet_dseg` masks as the
  univariate analyses; stgrid task, block design, `stimdur`, separate fMRIPrep pass.
- **Methods additions for the multivariate analyses:** crossnobis with noise shrinkage and why
  (high-variance voxels); repetition-split cross-validation and the natives' run-split check;
  cross-talker decoding folds; composites (IFG first grouped with STG, split on anatomical
  grounds); why feedback can't be modeled per trial and the correct-only rerun; outcome-decoding
  centering.
- **Figures:** every main figure becomes two-group (learners and natives side by side, same
  axes). Fig: behavior; Fig: striatal sound/feedback by stage × group;
  Fig: cortical tone information; Fig: PPI; Fig: integration scatter.
  Status (2026-12-10):
  - Behavior: `04_behavior/behav_acc_two-group.{png,svg}` -- done.
  - Striatal feedback by stage × group: `stage_profiles_by_group.png` (two-group section 6) has
    the right data but isn't paper-ready: four panels (keep the two `fbcorrect` panels, aCAU and
    aPUT), unshared y-axes, code-name titles ("aCAU · fbcorrect"), saved to the stats folder.
    Make a two-panel version with a shared y-axis and readable titles in `figures/two-group/`.
    Pair it with the aCAU−aPUT panel from `group-diff_key-results.png`.
  - Group differences: `group-diff_forest.png` (supplement), `group-diff_key-results.png` and the
    ROI maps in `06_univariate/figures/two-group/`. Surface maps are PNG only (SVGs exceed
    GitHub's limit) and need cropping. The `tian-S2 fbcorrect trend` map shows per-region
    differences, none significant, so it's supplementary, not a main panel.
  - **Cortical tone information (proposed 2026-11-23, not started):** (A) cross-talker decoding
    schematic and tone-across-talker accuracy by composite × stage × group (finding 2);
    (B) planned test strip plot per participant, tone fit and decoding × three composites (RSA
    section 9 figure is the draft); (C) learner − native d by stage with CIs, showing the
    difference present at every stage (not growing); (D) signal controls (mean distance,
    cvsignal) beside it. Supplement: correct-only rerun with the trial-loss table, held-out-run
    decoding, tone − talker, outcome decoding, aCAU/di3_aN, non-normalized RDMs.
  - Analysis B: scatter of aCAU trend vs STG tone fit (learners), LOSO-stable fit and bootstrap
    band, with the talker-fit and aPUT specificity checks beside it; supplement reuses
    `plot_robustness_checks.py`. Not started.
  - Stgrid baseline: not started (only if FST1 is in).

## 4. Risks and wording constraints

- **Response timing.** `resp` isn't reported, but RT differences between groups can still shift
  variance between the `sound` and `resp` regressors. Group differences in `sound` (FMC, STGp)
  carry a milder version of this caveat; the FMC check is on the outline's to-do list.
- **Unit of analysis.** Collapsing over stage, hemisphere or region must average within
  participant first (REVISION_PLAN #33). The old RSA "all regions" tests have the same problem.
- **Ceiling in natives** limits any correlation or trend analysis within that group; use them
  as a reference, not a second sample for correlations.
- **Confounds beyond learning:** natives also differ in RT (~0.9 vs ~1.2 s), task difficulty,
  and possibly arousal. RT can enter as a covariate for striatal analyses; difficulty cannot be
  separated from learning in this design -- say so.
- **Two beta estimators.** FLT2/FST1 use GLMsingle single-trial betas; the striatum uses the
  nilearn condition-level GLM. Fine for subject-level scalar correlations (each side is internally
  consistent), but say so in Methods and don't imply one unified model. Same fMRIPrep version,
  space (T1w) and masks on both sides, so no cross-space caveat.
- **Causality.** One cohort, correlational: "consistent with / co-varies with", never "drives".

## Appendix: repos and what each provides

Same cohort, same sessions, same `data_denoised/sub-*` list in all repos.

| Repo | Role | Per-subject outputs used |
|---|---|---|
| `fMRI_auditory-category-learning` (this repo, `manuscript-revision`) | Home of the manuscript: striatal/cortical GLMs, robustness checks, SPC model comparison, masks | ROI betas by stage (`roi-values_scrubbed-splitfb/`), trend scalars (`roi_trend_scalars.csv`), SPC `late_minus_early` Δ-BIC |
| `FLT2` (branch `representational-dimensionality`, unmerged) | R5: per-subject multivariate pipeline (PRcv, RSA, generalization and outcome decoding, feedback separability) | `stage-*/sub-*_dimensionality_*.csv`; `rsa-roi_glmsingle_rdmcalc-crossnobis-noiseshrinkage_cv-rep[_trials-correct]/`; `decoding_generalization[_trials-correct]/`; `decoding_outcome/`; GLMsingle 25.2.5/T1w in `glmsingle_fmriprep-25.2.5_space-T1w` |
| `FST1` | R6: stgrid acoustic baseline | stgrid PR, tuning maps (once rerun in T1w) |
| `auditory_category_learning` (`sitek/`, original pipeline) | Source material only | Combined-group behavior summary (its RSA outlier fix isn't needed: noise normalization covers it) |
