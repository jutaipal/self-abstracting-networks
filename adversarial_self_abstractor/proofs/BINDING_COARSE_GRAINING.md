# When does a plateau imply that a problem is solved?

**A measurement can stop helping while arbitrarily many bits remain unresolved.** Whether a residual exists depends on the observations and the prediction task. In the example below one exact observation solves the equilibrium curve, and an entire curve can still fail to resolve even one of the bits needed to predict individual perturbations.

This note accompanies [the Lean proof](BindingCoarseGraining.lean), [exhaustive checks](BindingCoarseGrainingCheck.lean) and [verification output](BindingCoarseGraining.txt) on `binding-coarse-graining`, 2027-01-01. It extends the finite coding argument on `subfield-symmetry-separation` at `968443444942f770c0c6db71b4278a9cb2560748`. The proof and checks are pinned to `26fa8e9157b51d39613eafe64f0e5045cef133e8`.

## Model and question

Fix a temperature, n ≥ 1 labelled states per ensemble and one binding site. An unbound state contributes weight 1 or 2. A bound state contributes c times its weight of 1 or 2, where c is dimensionless free ligand activity. Let A and B be the unscaled sums. Equilibrium occupancy is

$$P(c)=\frac{c B}{A+c B}.$$

The ratio of occupied to total statistical weight is the physical premise. See [Bintu et al., 2005](https://doi.org/10.1016/j.gde.2005.02.007) for the equilibrium framework. The binary weights and ideal perturbations define this mathematical example. All bit lengths condition on n, the model and the coding convention. They concern tables and prediction targets, with no claim about the complexity of fundamental laws.

## How much information does a curve need?

Each sum is n plus the number of weights equal to 2. Each count lies between 0 and n. The binary width is the least k with n < 2^k. The encoder uses two k-bit fields. Lean proves that the actual binary word recovers both sums exactly, giving the entire symbolic function for any activity. Equivalent ratios can share a curve, so this is an upper bound for the curve.

| Target with n = 1,000,000 | Worst-case bit budget | Lean statement |
| --- | --- | --- |
| Full labelled table | Exactly 2,000,000 | `literal_size`, `million_separation` |
| Exact equilibrium curve | At most 40 | `curve_word_exact`, `million_separation` |
| Recover the table when A and B are supplied free | At least 1,999,960 | `million_residual` |

The lower bound fixes a lossless encoder first. Among all 2^(2n) possible tables some table needs at least 2n bits. If a residual code always saved more than two k-bit fields, concatenating those fields with that code would contradict the same bound. Variable-length injective codes are allowed. The hard table can depend on the code. These are finite counting statements.

## A counterexample with a fixed prediction target

The target is the direction of each response to toggling exactly one labelled weight between 1 and 2. This assumes perfect selectivity and exact measurement. At any positive rational activity, lowering an unbound weight increases occupancy and lowering a bound weight decreases it. Each sign therefore reveals the original bit. The impact of every individual weight is strict, even though many joint changes leave the equilibrium curve unchanged.

Consider the subfamily in which both tables equal the same arbitrary n-bit string x. Every one of the 2^n possibilities gives A = B and the identical curve c/(1+c). The response pattern identifies x. Predicting that pattern requires exactly n extra bits in the worst case both before and after seeing the entire curve. This is `zero_gain_large_residual`. The diagonal family is a separate counterexample and does not assume independent tables.

| Information already available | Prediction target | Extra fixed-width bits |
| --- | --- | --- |
| One exact positive-activity occupancy | Whole equilibrium curve in this model | 0 |
| No observations, diagonal family known | Individual response signs | n |
| Whole equilibrium curve, diagonal family known | Same response signs | n |
| All 2n ideal response signs | Both original tables, unrestricted family | 0 |

The formal comparisons use exact integer cross products at rational activities. Exact coefficient recovery also permits symbolic evaluation at real activities. The checks include zero activity as a negative control, where occupancy is always zero and the strict sign result fails.

## What follows for a hierarchy?

`Enough` defines residual size as the extra fixed-width message needed to distinguish all cases that require different predictions. `zero_iff` gives a criterion for completion. Every pair of worlds that fit the available observations must agree on the target. `refine_observations` proves that more informative data cannot increase the required budget. `chain_bound` proves that two successive budgets add to an upper bound. The residual may stay constant, decrease or reach zero.

The counterexample concerns a particular physical readout. Complete microscopic information would determine all responses in this model. A plateau supports a stopping claim only to the extent that the proposed measurements could detect the remaining target differences. For real measurements, noise, finite precision, other binding stoichiometries and perturbations affecting multiple states would all require separate analysis. The proof establishes no general claim about how close biology is to completion.

## Verification

Lean 4.16.0 checked 32 public statements with warnings treated as errors. Their axiom reports contain neither `sorryAx` nor `Classical.choice`. Two runs including a clean replay from the committed sources gave identical reports and enumeration tables. No sampling was used.

For n from 1 through 6 the checks enumerate 5,460 tables. They compare bit counts against independent integer sums, check the binary round trip, test all 185,688 single-weight responses at activities 1/7, 1 and 11/3, and check ties at zero. At n = 6, 4,096 tables give 49 pairs of sums, 39 distinct curves and 4,096 distinct sign patterns. The million-state statements use the general proof and exact arithmetic on the widths.

Run from a clean repository root with Lean 4.16.0 on PATH.

```bash
nohup bash -eu -o pipefail <<'LEAN_CHECK' >binding-verification.log 2>&1
cd adversarial_self_abstractor/proofs
export LEAN_PATH=.
lean --version
lean -DwarningAsError=true -o KolmogorovSubfieldIncompressibilityTheory.olean KolmogorovSubfieldIncompressibilityTheory.lean
lean -DwarningAsError=true -o SubfieldSymmetrySeparation.olean SubfieldSymmetrySeparation.lean
lean -DwarningAsError=true -o BindingCoarseGraining.olean BindingCoarseGraining.lean
lean -DwarningAsError=true BindingCoarseGrainingCheck.lean
sha256sum KolmogorovSubfieldIncompressibilityTheory.lean SubfieldSymmetrySeparation.lean BindingCoarseGraining.lean BindingCoarseGrainingCheck.lean
LEAN_CHECK
```
