# Follow-up diagnostics after viewing the confirmation means

Retain all original results unchanged. The 18-round product approximation
agreed with dense solves on the non-permuted cases but discrepancies were
larger on permuted responses. Log operator residual, condition number and
resulting metric differences at 18, 26 and 34 rounds on all 16 permutation
seeds. These are numerical checks without training changes.

The wide comparison suggests a specific test. For each seed compute the
benefit of exploratory motion over early screening in the rotated coordinates,
subtract the same effect on the same data in original coordinates. Summarise
this interaction with a paired bootstrap and two-sided exact sign test.
Also compare no motion and late damping. No correction for post hoc
selection. Inspect each real hidden feature's independent response error
and initial support. A feature is provisionally weakly supported for
description when initial probability is below .1. Keep units of inference
at the seed level, never treat three effects from a single fit as independent.
