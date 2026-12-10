# Paper outline (new submission)

Agreed 2026-12-10. Replaces the old draft's structure as the reference for the paper. This is a new journal, so the
paper doesn't answer the previous reviews point by point. The numbers are pointers to where each result lives; the
current values are in the notebooks and `TWO_GROUP_MANUSCRIPT_PLAN.md`.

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
  (`08_behavioral-modeling/model_comparison.py`). **To run on the full file.**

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
  - Exploratory: learners' aCAU is less coupled with primary auditory cortex (background coupling) at every stage;
    learners' aPUT decouples from auditory cortex during the sound.
  - **pPUT seed not run yet**; it may sharpen (caudate-only deficit) or broaden the result. Fix the text after it.
- Claims differ: integration would show striatal learning tracks cortical tone information within learners; PPI
  shows only that the striatum–auditory link differs between groups. Word the discussion to match whichever holds.

## Discussion threads
- More tone information with less activation in learners' superior temporal cortex.
- Feedback-driven change in the caudate, alongside weak caudate–auditory coupling: the reflective striatal system is
  learning from feedback but not yet tied to the cortex holding the tone information. Relate to the strategy
  modeling (reflective → reflexive) and to posterior striatum (pPUT).
- Limitation: no pre-training baseline, so group differences may reflect language experience or traits.

## To do before writing
- [ ] Run behavioral model comparison on the full results file
- [ ] pPUT PPI rerun (`loop_ppi_roi.sh`, `--gather`, notebook)
- [ ] Integration analysis
- [ ] FMC response-timing check
- [ ] Equivalence tests for "shared" sound responses
