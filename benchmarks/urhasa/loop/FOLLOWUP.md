# Exploratory follow-up after the paired one-label results

One clean label with the correct route supplied reached the ceiling.
Without the identity, one label left two signed hypotheses. In 96 fresh
episodes per seed, choose the first input among a 32-case pool where
the hypotheses fitted to label one disagree. Score both after the second
label and compare with a random second example. Include 15% support
corruption, no query corruption and a fixed 10% assumed flip probability.

On a separate set of 48 calibration episodes per seed let the named
prior be correct on all, half or none of them. An incorrect prior is the
unchanged named feature from a dictionary unrelated to the new target.
Fit Red Plenty using independent calibration outcomes and compare the
two unblended predictions and their mixture on new test episodes.
Include a calibration-to-test reversal to expose dependence on reliability.
Score one and eight examples. Calibration never uses target query labels.

## One deliberately chosen label

To separate knowing the sign from knowing the feature, take two stored
source routes with their fitted signs fixed. Choose one at random per
episode but hide its identity. Compare one random support observation
with one chosen by predicting where the two routes disagree. This
exploratory test reuses the follow-up inputs, with a new target family.
Report how often the route itself is determined, rather than scoring
only query accuracy. The sign restriction is essential.
