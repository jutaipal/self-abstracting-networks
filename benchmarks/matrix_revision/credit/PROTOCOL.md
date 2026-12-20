# Can a feature earn its place by improving predictions after its rivals refit?

20 December 2026. Follow-up to the [Linux fog search](../linux_analysis/README.md).
Prompt for this step, “OK, continue in this direction. give me code to run on my linux if needed”.

## Hypothesis

The gains from evidence-dependent shrinkage could come from suppression
of unsupported readout coefficients alone. Test whether feeding predictive
evidence into each round of detector revision adds anything. Use the
paired difference in clean excess MSE and net hidden intervention skill.
Report both, plus noisy R², hidden-only skill, decoy cost and overall
intervention skill. A negative net skill means it would be better to predict
no response to the unlabelled bank. Check observed responses on nulls.

## Proposed operation

Use one regularised inverse to compare the leave-one-row-out error of
a linear readout with and without each feature, refitting its rivals.
Use the change in error to set the next diagonal penalty smoothly. In
the main version retain supplied anchors and regulate all other columns.
Test a symmetric version too. The leave-one-out identity conditions on
the current feature matrix and penalties. These depend on training labels.
Only untouched test data assess generalisation of the full algorithm.

## Design before development

Use the original generator, output scaling, inhibition and train/validation/test
separation. No training with true support or test labels. Compare against
joint scalar and gated fits, the previous staged soft screen, a readout-only
version of the new score, and a penalty applied regardless of evidence.
Use eight angle updates. Check the matrix identity by literal removal of
features and individual rows. Test permutation equivariance, held-out isolation,
finite gradients by numerical differences, same-seed replay, noise and missing
dictionary entries. Distinguish a local pilot on development seeds 4001–4008
from an independent Linux run starting at 5101. Freeze its design after
the pilot. Do not pool across cells as independent observations.
