# Can a temporary path rescue a wrong abstraction?

27 December 2026. [Plumber](PLUMBER.md) follow-up on the [two-context sign trap](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/REACHABILITY_TRAP.md) and a noisy four-context extension.

**Yes for a particular optimisation failure.** A shared rank-one predictor can fit frequent within-context pairs while getting the relative signs between contexts wrong. Temporary rank two followed by rank-one compression recovered the shared rule. A direct rank-one analytical refit did just as well. This tests recovery from over-compression when one rule really exists. It does not test deciding which exceptions to retain, feature discovery under weak evidence or an entire aggressive abstraction architecture.

## Exact counterexample

At the repository's strict rank-one local minimum, the original plumber stays put. The gradient is zero and the smallest Hessian eigenvalue is 3/32 in the reference units. Append an all-zero pair of factors. For this pair the Hessian has lowest eigenvalue λ − σmax(g) where g is the weighted residual. Here that is 3/64 − 53/64 = −25/32. A strict local minimum has become a saddle in the expanded model. The implementation multiplies the full objective by .256 to use the existing ridge coefficient and reports loss in reference units.

The exact line search adds 5/8 to all four predictions. The new constant mode has singular value 1.25, ahead of the old sign-changing mode at 1.125. Keeping just the leading mode drops loss from .854492 to .234375. Ordinary training then reaches the certified .091992 optimum. The existing spectral refit alone reaches .091994 before further training. [Executable check](fog_escape.py) and [output](fog_escape.log).

## Noisy random starts

64 matched seeds 86101–86164. No trap initialisation, rule template or sign oracle. All interventions run on every seed at step 562. Cross-context test RMSE is averaged over all worlds, including those where training already succeeded.

| Method | Step 662 | Step 1778 | Original 12 stalls resolved by 1778 |
|---|---:|---:|---:|
| Continue gradient descent | .380 | .380 | 0 |
| Existing rank-one plumber | .380 | .380 | 0 |
| Restart, confirmation choice | .242 | .243 | 8 |
| Spectral refit at rank one | .180 | .180 | 12 |
| Random extra path, 100 updates | .221 | .200 | 11 |
| Plumber extra path, 100 updates | .193 | .180 | 12 |
| Same with rollback | .186 | .180 | 12 |
| Plumber extra path, immediate compression | .380 | .380 | 0 |

- Stalls are a retrospective diagnostic. In 12/64 worlds loss changed by less than 1e−5 between 316 and 562 with wrong signs on unseen cross-context pairs. All persisted through step 1778 without intervention. Among those 12, final RMSE fell from 1.246 to .181 with temporary plumber expansion. Across all 64, paired difference −.200 (descriptive 95% bootstrap interval −.307 to −.102). Wrong cross signs fell from 9.90% to zero, within-context RMSE from .214 to .181 and errors above 1.6 from 5.01% to zero.
- **What helped?** The immediate-compression ablation was added after the main run on the same seeds. Its failure suggests the new direction needs time to grow before recompression. Random expansion missed only one more rescue than curvature. Negative curvature fired on all 64 expansions, including 52 already correct worlds. It is a poor detector of which abstractions need changing. Direct refit accepted a training gain in exactly 12 worlds and avoided expansion entirely.
- **Information control.** Random independent sign flips per ordered cross-block applied to both training and confirmation preserve the anchors and within-block signal structure while scrambling the shared relation. Final cross RMSE was 1.245 for gradient descent, 1.301 for expansion with or without rollback and 1.359 for refit. Confirmation shares the corruption, so it cannot reliably detect this mismatch with intact truth. No evidence for seeing through missing information.

## Protocol and limitations

Each 32 × 32 noiseless target is an outer product of independent random signs with amplitudes uniform on [.8,1.2], observed with Gaussian SD .35. Four groups of eight per axis. Balanced splits within each block give 288 training pairs, 128 confirmation pairs and 608 test pairs. Within-group pairs have six training observations per row per block with weight 2/15 each, cross-group pairs one with weight 1/15. Context membership defines sampling and weights. The model sees weighted pairs and shares identities across splits. This is interpolation. These cross effects are sparsely observed, not intrinsically weak.

Full-batch gradient descent uses step .18 and ridge .012. The temporary path is either random or zero followed by one existing plumber visit. Train jointly for 100 updates then keep the top singular component of the prediction matrix, with balanced factors. All endpoints have identical rank. Rollback uses only noisy confirmation MSE at 662 to choose once between the edited and untouched continuations. Restart and other select controls use the same comparison in the summary. The unconditional restart created 14 new sign failures. Masked test-label replays matched for the first seed of each condition. No test truth enters the fits. Bootstrap resamples 10,000 sets of worlds with seed 86200. All comparisons are exploratory, with correlated checkpoints and no multiplicity adjustment.

The rank-one refit can rebuild the entire predictor here. The useful next comparison is in a multicomponent model where a local refit must preserve other learned rules. Match compute and compare short expansion against refit and random expansion before paying for a Hessian. This small CPU pilot matched update counts only. Expansion doubles factor storage temporarily and rollback carries another trajectory. PWM500 and nonlinear networks remain untested.

[Primary scores](fog_escape.tsv) · [Immediate compression](fog_immediate.tsv) · [Paired summary](fog_summary.txt)

Run from this directory with Python and NumPy.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python fog_escape.py > fog_escape.log && python fog_immediate.py && python fog_summary.py > fog_summary.txt' > fog-run.log 2>&1 &
```
