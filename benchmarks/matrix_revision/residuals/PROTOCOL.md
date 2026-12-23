# Can a merged feature keep the evidence needed to split again?

21 December 2026, from matrix-exploration at 2d0856f0ae6f7139f425847ce102c7739851679a.
Goal is an operator on arbitrary feature matrices. Require smooth computation,
a shared predictive component, orthogonal innovations and reversible
changes to effective complexity. No true feature IDs or levels enter
the gate. Test identities and derivatives before interpretation.

1. Compute an ordered orthogonal basis in parallel by a triangular mask
   on the feature Gram. Test arbitrary prefixes including non-adjacent
   ancestors against direct least squares, and distinguish marginal
   prediction from conditional contribution after other features refit.
   Verify reconstruction, held-out transport, repeated input columns,
   all-zero columns with a positive lift, and full end-to-end derivatives.
2. Use smooth recursive binary splits from a matrix of context logits.
   Keep candidate contrasts alive in the evidence calculation even if
   their ancestors do not currently contribute. Independent predictive
   gates should recover a useful deep contrast behind silent levels.
   Check reversibility, invariance of the unpenalised complete fit to
   basis order, and sensitivity of gated predictions to that order.
3. Small paired synthetic test, seeds 9101–9108. Three correlated roots,
   three levels of candidate splits (21 contrasts), shared maximum
   coefficient 120 versus true unit contrasts. Compare merged roots,
   all contrasts, ordinary ridge with unpenalised roots, a gate without
   orthogonalisation, the matrix procedure, the same procedure gated by
   its ancestors and the same procedure with reversed within-level order.
   Use active shallow and deep cases, a branch with silent ancestors,
   a root-only null and whole-row permutation. Independent held-out
   rows and private context replacement assess mechanism skill and false
   responses. Include n=256 and 1024. Do not infer raw feature discovery
   from a supplied bank. Measure the nuisance of replacing a true
   feature's neighbours by preserving their original draws.
4. Report negative results. If promising, keep the protocol and run
   fresh seeds. Test rotation of a trainable splitter through autodiff.
   A general improvement requires comparison against simple shrinkage,
   not just against a path blocked by its ancestors.
