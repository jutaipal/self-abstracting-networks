# Can discarded effects transfer at a lower weight?

19 December 2026. Parent f50a7097. Parameter files and comparisons frozen
before scoring the new evaluation labels. This extends the prior study,
which suggested a descriptive multiplier of 0.281 on its own 100,000
test rows. None of those rows are used to estimate the present multiplier.

## Cohorts

Exclude the previous 886,103 rows, including all previously scored inputs
in this branch history. Take the next 250,000 eligible rows from the HF
validation shard under the previous ordering. Use seed 18201 to draw
600,000 other rows from the two HF training shards. Check that all
1,736,103 canonical 80-base inputs are distinct, treating reverse
complements as identical. No broader homology exclusion. Do not use
the first 100,000 calibration outcomes. Use only their features to
estimate the inner product. Five disjoint groups of 100,000 supply
training moments. This is a single assay with fixed upstream models.

## Comparisons

* Primary test. Starting at the previous rank-nine prediction with
  spectral update, add the sum of its 51 discarded contributions times
  one coefficient estimated by pooled least squares through the origin
  on the five calibration groups, clipped to [0,1]. Compare to rank nine
  on fresh paired squared error. Also report the full-weight alternative.
* Secondary fixed candidate. Combine shared sensitivity, spectral update
  and all 60 contributions, with and without slope modulation. Pool
  reliability by family and depth in a binary tree (joint_tree).
  Compare to rank nine, the shared slope with slope-scaled update, a
  five-coefficient blend, nine pooled columns, unshrunk least squares,
  one global shrinkage factor, individual shrinkage and the ungated tree.
  Compare with eight within-family order permutations and their mean.
  No choosing a tree on the evaluation set.
* Secondary rare-input subset. Reuse the parent definition. Include a
  row if at least one channel with second-stage training prevalence in
  (0,1%] of a peak at least 100 reaches that threshold. Report complement.
  The subset describes rare inputs, without causal or recovery labels.
* Report approximate paired 95% normal intervals conditional on fitted
  models, assuming independent rows. All comparisons except the primary
  are exploratory and unadjusted. Also report fresh Pearson squared
  and the archived designed DREAM scores. These latter rows have been
  studied repeatedly. No submission. Check the upstream evaluator
  on soft and joint_tree. No test-dependent changes to predictions.
