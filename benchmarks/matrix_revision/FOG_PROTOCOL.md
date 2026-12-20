# Do predictions and weak effects improve together?

Prospective synthetic search, 20 December 2026. Implementation follows this
design. Keep the existing matrix-revision and inhibition code unchanged.

**What is hidden?** Use six independent score families and three continuous
outputs. Every family has a strong detector and eight correlated satellites.
One satellite per family has an effect, chosen at random. Supply all six
imperfect parent anchors and three imperfect weak anchors. The remaining
three weak effects are hidden among 45 unlabelled candidates. The candidate
bank supplies local directions. This tests discovery inside a dictionary.
All output coefficients must be learned. Do not supply teacher output
profiles, omitted identities or true corrections to the learner.

**Test for masking.** Pair scenarios by seed, with the same underlying
private inputs and noise. Vary strength ratio, overlap, sample size,
frequency and anchor error. Include accurate anchors, an all-null satellite
set and row-permuted outcomes. The primary challenge is 48:1, correlation
.9, imperfect anchors, 1024 fitting rows. The primary comparator is a
jointly fitted full bank. Also compare a frozen bank, correction alone,
expansion after fitting the supplied anchors, scalar versus learned
inhibition, and an exact-support, exact-angle reference. Freeze the
previously learned gate. Adapt its inputs to many unknown output profiles.
A training-only soft screen tests whether residual-based expansion helps.
The primary intervention is the combination of gated fitting and soft
expansion. Use equal fitting and validation data across practical arms.

**Readouts.** Measure independent noisy predictive R² against the training
mean, clean excess MSE, relative gains versus full-bank learning and
separate scores on hidden and supplied weak components. Change only the
private part of a candidate while keeping all strong inputs unchanged.
Compare predicted changes with the noiseless change, including nulls.
Measure the fraction of hidden effects with positive individual skill
and the mean squared response to null interventions. Check explicit
selection leakage by changing test data, replay seeds and include the
clean-data ceiling. A lower overall loss alone does not establish escape
from masking. Compare the combined model to both the full-bank comparator
and its ungated expansion ablation. Check whether increasing the strength
ratio hurts recovery and whether the new path reduces this penalty.

Independent procedural draws, no reuse of the earlier gate training tasks.
Use development seeds outside the reported trials. Local pilot seeds
2001–2008. Independent larger Linux search seeds 3001–3060. No pooling
across conditions as independent replicates. Keep raw metrics, settings,
elapsed training time and paired differences. These simulations cannot
establish generalisation to measurements or to previously unseen families.

## Development and controls added before the pilot

Development seed 1981 showed high R² with very poor intervention skill
when observations were scarce. Include two additional stress cases with
256 fitting examples, threshold 1.65, correlation .97 and ratios 4
and 120. Use them as secondary diagnostics. A matched comparator sees
the same 54 columns from the beginning but moves only the original nine
directions. This separates learning order from extra degrees of freedom.
Report intervention skill over all satellites, charging nonzero effects
on decoys. The soft screen follows initial fitting and estimates the
remaining candidate evidence by partial regression. The numerical
constants and eight steps are frozen before the pilot.

## After the eight-seed pilot

The primary regime was relatively easy for all-joint fitting. The
staged method looked better with rare features. The high-ratio,
low-data stress suggested positive hidden-only skill may coexist
with negative overall intervention skill. Test primary, rare,
hard4, hard120, null and permuted on fresh local seeds 2101–2130.
Keep all models and thresholds fixed. Compare soft_gate to all_joint,
all_gate, matched and soft. Count joint wins on clean error and
intervention skill. Also report observable noisy R². Retain the
original 3001–3060 search for independent Linux exploration.
