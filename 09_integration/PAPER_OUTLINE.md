# Paper outline (new submission)

Agreed 2026-12-10. Replaces the old draft's structure as the reference for the paper. This is a new journal, so the
paper doesn't answer the previous reviews point by point. The numbers are pointers to where each result lives; the
current values, methods notes and wording constraints are in `TWO_GROUP_MANUSCRIPT_PLAN.md` (now a results and
methods reference, not a plan).

## Framing

Learners (non-Mandarin, n = 12) and natives (Mandarin, n = 13) differ in how auditory cortex and striatum handle tone
categories, and only learners' striatal feedback response changes as they learn. Group differences carry most of the
paper; feedback carries the within-session learning. Both groups are reported throughout, except for contrasts
natives can't support (they make almost no errors). Methods says why, once.

Interpretive frame: dual learning systems. Reflective rule-testing (prefrontal cortex and anterior caudate) dominates
early; reflexive, procedural categorization (posterior striatum) takes over with learning. Behavioral modeling gives
the behavioral side; the striatal results give the neural side.

## Results

### 0. Behavior and strategy (main text)
- Learners improve and natives are near ceiling: group × run interaction on accuracy (`04_behavior/`,
  `two_group_accuracy.py`). Rest the claim on the interaction, not on "natives don't change".
- Both groups get faster, so a neural effect that only tracks RT isn't learning.
- Strategy modeling, learners only (natives are at ceiling): formal model comparison, and whether the striatal
  pattern classifier's (SPC) fit improves across runs relative to the best rule-based competitor
  (`08_behavioral-modeling/model_comparison.py`). **Run 2026-12-11, n = 11: FLT28 missing from the fits file;
  FLT02 included with all runs, run 1 too.** SPC improves relative to the best other model (p = .021), but only
  marginally against rule models alone (p = .064): rule-model fits fail more often early, so early comparisons are
  partly against the random model. Most learners stay best fit by rule models. Details in the reference, R1.

### 1. Sound responses
- Shared: auditory cortex, aPUT and NAc-core respond to sound in both groups (`group_level_two_group.ipynb`).
  "Shared" needs equivalence tests, or stay at "present in both".
- Different: FMC (learners below baseline, natives above) and STGp (natives > learners).
- **Open check:** FMC wasn't predicted and RT differs by group. Confirm it isn't response timing in the sound
  regressor before interpreting it.

### 2. Tone information in superior temporal cortex
- Learners > natives in the planned Association composite (STGa + STGp) tone fit; decoding agrees
  (`rsa_two_group.ipynb`, `generalization_two_group.ipynb`). Say "superior temporal cortex", not STGp: the planned
  test is the composite, and STGa is the stronger region.
- Controls: tone-specific (tone − talker), not signal strength, holds on correct trials only.
- Present from the early stage; no trend in either group.
- Pairs with section 1: natives activate STGp more, but learners' superior temporal cortex carries more tone
  information.

### 3. Feedback in the striatum: the within-session learning
- Both groups: aCAU correct-feedback response; the aCAU − aPUT trend differs between groups.
- Learners only: the correct − wrong decline across stages in aCAU and in aCAU − aPUT (the original finding, with
  leave-one-out robustness).
- Wording: the decline can't be called learner-specific (natives can't be measured on correct − wrong). The group
  difference is the aCAU − aPUT correct-feedback trend.

### 4. Striatum–cortex link
- **Integration analysis (to try first):** within learners, does the aCAU feedback trend relate to superior temporal
  tone fit? Spec in `TWO_GROUP_MANUSCRIPT_PLAN.md` R7.
- **PPI** (`ppi_two_group.ipynb`), the fallback if integration is null:
  - Planned test, reported as null: coupling during correct feedback.
  - Exploratory, all four dorsal striatal seeds (aCAU, pCAU, aPUT, pPUT), split by division:
    - **Caudate:** learners' caudate (both seeds) is less coupled with primary auditory cortex (background coupling)
      at every stage; the putamen's background coupling is normal.
    - **Putamen:** learners' putamen (both seeds) decouples from auditory cortex during the sound; the caudate
      doesn't.
    - **Tested directly** (division × position × group, primary auditory cortex): the caudate − putamen difference
      differs between groups for background coupling (d = −1.57, q = .003) and for sound coupling (d = 1.45,
      q = .006). Anterior vs posterior doesn't differ between groups, and neither does the four-seed mean; nothing
      changes with stage. So the group difference is in how the caudate and putamen relate to auditory cortex, not
      in the striatum overall. It fits the dual-system frame (reflective caudate, procedural putamen). Post hoc, so
      exploratory.
    - **Caudate target switch** (post hoc): learners' caudate background coupling is weighted toward IFG and away
      from primary auditory cortex (IFG − Primary, d = 1.56); natives' is balanced. The putamen shows no such shift
      (target × division × group d = 1.53). The clearest reflective-system result: learners' caudate is tied to
      frontal rather than auditory cortex. About 60% of it is the Primary deficit; the IFG increase is mostly pCAU.
      Wording: "weighted toward frontal rather than auditory cortex", not "more coupled with frontal cortex".
    - Pairing for the discussion: reflective side = caudate tied to frontal rather than auditory cortex
      (background); reflexive side = putamen not tracking auditory cortex during the sound. Both stable across the
      session, both post hoc: "consistent with", not "demonstrates".
- Claims differ: integration would show striatal learning tracks cortical tone information within learners; PPI
  shows only that the striatum–auditory link differs between groups. Word the discussion to match whichever holds.

## Discussion threads
- More tone information with less activation in learners' superior temporal cortex.
- Feedback-driven change in the caudate, alongside weak caudate–auditory coupling: the reflective striatal system is
  learning from feedback but not yet tied to the cortex holding the tone information. Relate to the strategy
  modeling (reflective → reflexive) and to posterior striatum (pPUT). The PPI caudate/putamen split (it holds as
  a direct test) is the connectivity side of this.
- Limitation: no pre-training baseline, so group differences may reflect language experience or traits.

## Decision pending
- **FST1 (stgrid spectrotemporal baseline): in or out.** It's the partial answer to the no-baseline limitation: a
  superior temporal group difference that also appears for non-tone sounds points to trait, not tone experience.
  Least finished piece: everything is still 22.1.1/MNI, and tonecat must be trial-matched (2 presentations per
  stimulus) before any cross-task comparison. Details: `TWO_GROUP_MANUSCRIPT_PLAN.md` R6. If out, say so in the
  limitation.

## To do before writing
Details for each are in `TWO_GROUP_MANUSCRIPT_PLAN.md` (the results and methods reference).

Checks
- [ ] FMC response-timing check (sound regressor vs group RT differences)
- [ ] Confirm FMC is Harvard-Oxford frontal medial cortex, then name it vmPFC throughout (R4)
- [ ] (Very low importance) fMRIPrep anatomical timing: one look at whether the stgrid pass left the T1w or the
  MNI→T1w transform newer than the ROI masks. With one T1w per participant, T1w space doesn't move on a rerun, and a
  re-estimated transform shifts atlas boundaries by about a voxel, so this can't plausibly change results. Drop it if
  nothing is flagged.

Analyses
- [x] Behavioral model comparison on the full results file (run 2026-12-11; n = 11, FLT28 missing, FLT02 run 1
  included)
- [ ] Model comparison follow-up: what the ~2012/2015 rule-model BICs are (refit if they're recoverable failures);
  whether FLT28 can be fit
- [ ] RT group × run (port from the old repo's `behavior_analysis.ipynb`)
- [x] pPUT and pCAU PPI rerun (2026-12-16)
- [x] PPI: division × position × group test (2026-12-16; `ppi_two_group.ipynb` section 7)
- [x] PPI: caudate target switch, IFG − Primary × group (2026-12-16); commit the cluster notebook with this cell
- [ ] PPI rerun with prefrontal targets (`--target_networks auditory pfc`): a priori check of the caudate–frontal
  half (MFG/SFG)
- [ ] Integration analysis (R7 spec, as written before results)
- [ ] SPC strategy (late − early Δ-BIC) ↔ aCAU feedback trend and ↔ STG tone fit: tests the dual-system reading (R7)
- [ ] Brain ↔ behavior in learners: accuracy gain vs aCAU trend and vs STG tone fit (R7)
- [ ] Equivalence tests for "shared" sound responses (cortex not yet covered)

Figures and bookkeeping
- [ ] Cortical tone-information figure (§3 of the reference: decoding by stage, per-participant planned test, group
  d by stage, signal controls)
- [ ] `09_integration/subjects.csv`: group and per-analysis inclusion, so every n traces to one file
- [ ] Merge FLT2's `representational-dimensionality` branch once numbers are frozen
