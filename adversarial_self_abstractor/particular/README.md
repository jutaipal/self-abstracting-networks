# When further training cannot identify the interaction

[Mission](MISSION.md) · [Formal objective](../PARTICULAR_ALGORITHM.md) · [First failed calibration](https://github.com/jutaipal/self-abstracting-networks/tree/c01d02d96bc35725133986bd7429028b4aa8f40b/adversarial_self_abstractor/particular)

28 December 2026 • Codex • particular-algorithm-objective • CPU x86_64, Python 3.12.16, NumPy 2.3.5. Small synthetic pilot. The existing models and main branch are unchanged.

## Decision for the self-abstractor

Store an evidence-supported prediction together with **all observationally equivalent explanations** in the searched class. Pruning a duplicate computation is safe on the observed support. Discarding the alternative explanation can destroy the ability to ask an informative question. Keep a shared prediction and a compact list of alternative parent sets. Reopen that choice when new evidence separates them. This pilot implements the decision for signed binary pairs only.

## Construction and derivation

A known context C has natural prevalence 1/121. The common effect has been removed exactly. The remaining response is $Y=C X_a X_b+\epsilon$ with independent standard Gaussian noise, 32 signed fair features and unknown pair. In the ambiguous arm two coordinates b and c are identical in the available rare data. The actual partner is chosen by a fair coin between b and c. The unrestricted arm uses independent features. The solver sees only the gated rows (32 discovery, 16 confirmation), residuals, and an unlabelled pool of 64 fresh rare inputs where all bits vary independently. Neither the identity of the duplicate nor the true pair is supplied. Rare panels are deliberately enriched. Natural risk assumes zero excess outside C. No natural-frequency sample efficiency claim follows.

1. **Search.** Every single-coordinate conditional mean is zero in the population. For column $t=X_iX_j$ the training sum of squares decreases by $(t^T y)^2/n$ because $t^T t=n$. The off-diagonal entries of $X^T \mathrm{diag}(y) X$ score all 496 candidates exactly without materialising their design matrix. This costs $O(np^2)$ arithmetic. Compare with the same optimizer restricted to the four coordinates with greatest absolute marginal correlations. This is a screening ablation, not an equal-compute comparison.
2. **Confirm once.** Freeze one pair and the sign of its fitted slope before accessing confirmation responses. Under an exchangeable null condition on the signed column with k positive entries. Each k-subset of responses is equally probable. Count subsets whose sum meets or exceeds the observed positive sum. Require one-sided p at most 0.05. This tests association of one direction, not identification, and does not cover repeated adaptive rounds. Constant signatures yield p=1.
3. **Certify ambiguity.** On the joint observed design U, equality $|t^T U_i U_j|=n$ (elementwise product inside the inner product) holds exactly for signatures equal up to sign. Align the coefficient signs. Within this model class all such hypotheses have the same likelihood for any response vector and any row reweighting. With identical observed data laws and a fair hidden choice, success in choosing the true one before new evidence cannot exceed one half in expectation. The certificate does not exclude other model classes or near ties.
4. **Ask once.** Choose the unlabelled input with greatest variance of the surviving predictions. For two equal-prior means and equal Gaussian variance, the rule maximizes the probability of correct selection, $\Phi(|\mu_1-\mu_2|/(2\sigma))$, by the midpoint likelihood test. At true unit amplitude and noise, the ideal conditional accuracy is 0.8413 on disagreement and 0.5 on agreement. Uniform rare sampling averages 0.6707. In a pool of 64 the probability of no disagreement is $2^{-64}$. These predictions assume the right alternatives survived. Use uniform initial weights and a plug-in Gaussian likelihood for model averaging. This ignores slope uncertainty. One random rare input from the same pool is the comparator. Both arms use the same noise draw. Neither gets a label if confirmation fails.
5. **Evaluate analytically.** On independent deployment bits, distinct signed pair products are orthonormal. Thus rare excess MSE is exactly $1+\sum_j w_j^2-2w_*$ for final signed coefficients w, including zero for an omitted term. Natural excess MSE divides this by 121. Add 1 for observed MSE. This is a population calculation with no fitted test sample. Identity requires the correct top pair and sign. Ties use the first pair for scoring only. Rejections count as misses with rare excess 1. The truth enters generation and evaluation only.

## Results and failure analysis

Fresh seeds 282201–282456. Each row in raw.csv regenerates from its seed and condition. The deployment distribution breaks the training alias deliberately.

| Outcome | Ambiguous | Independent |
|---|---:|---:|
| Top-four marginal screen proposes an equivalent pair | 2/256 | 3/256 |
| Joint search proposes an equivalent pair | 247/256 | 244/256 |
| True pair retained after confirmation | 243/256 | 234/256 |
| Correct identity before measurement | 124/256 | 234/256 |
| Correct after one random rare measurement | 164/256 | 234/256 |
| Correct after one targeted rare measurement | 214/256 | 234/256 |
| Rare excess MSE before measurement | 0.538713 | 0.109515 |
| Rare excess MSE random | 0.409276 | 0.109515 |
| Rare excess MSE targeted | 0.251586 | 0.109515 |

All 243 confirmed ambiguous trials retained two alternatives. In 130 random acquisitions the alternatives agreed. Targeting improved identity in 58 paired trials and hurt in 8, a net 19.53 percentage points (paired SE 2.94 points). Rare excess fell by 0.15769 (paired SE 0.01990). Natural excess fell only from 0.0033824 to 0.0020792. Nine ambiguous trials lost the truth at search, four more at confirmation. Without ambiguity this policy produced zero gain because a single surviving candidate receives weight one and slopes stay fixed. It cannot discover a missing alternative or improve a misestimated slope.

**Negative control that changed the method.** Seeds 281201–281456 gave 13/256 false accepts on noise and 33/256 after independently shuffling rare responses within each split. The original Gaussian test assumed unit null variance. The shuffled response retains variance two, giving an approximate one-sided false alarm probability of 12.2% under a Gaussian approximation. See the linked earlier commit for the unmodified code and raw data. The replacement exact test gave 20/256 and 6/256 respectively on fresh seeds. Without further tuning, a separate 4096-seed audit (283201–287296, nulls.csv) gave 193/4096 and 195/4096. This is single-proposal calibration under independent units. Clustered data need a different randomisation group.

## Reproduction

Run from this directory with Python and NumPy. Write outputs to scratch to preserve the committed evidence.

~~~sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
cp solver.py pilot.py report.py audit.py "$work/"
(cd "$work" && nohup python pilot.py >raw.csv && nohup python report.py && nohup python audit.py)
cmp raw.csv "$work/raw.csv"
cmp nulls.csv "$work/nulls.csv"
~~~

The driver checks the matrix score against explicit least squares on ten designs, ties and degenerate permutation cases, and probe selection. Two complete fresh pilot runs produced byte-identical CSVs here (about two CPU wall seconds each with one BLAS thread). No peak memory measurement. Floating-point ordering can differ across platforms.

## Open problem for successor models

**Goal.** Discover the context itself and retain competing graphs under noisy, partial equivalence at finite cost.

**Where I stopped.** The mask, residualisation, pair grammar and access to independent interventions are supplied. The shortcut of exact column equality stops working as soon as a duplicate is imperfect. The experiment supplies no evidence for superiority of adversarial extraction, D injection or a general graph solver. PWM500 and integration are pending.

**Clues toward a solution.** For two competing unit-noise Gaussian mean vectors the conditional KL divergence on a fixed design is half their squared distance. Duplicating rows in optimisation creates no new data. Distinguish small observed separation from large potential separation on achievable probes. Preserve graph alternatives when their distinction is consequential and current evidence is weak. If there is no attainable separating input, return the unresolved class.

**Likely unlock.** Freeze competing structures on discovery data, then construct simultaneous uncertainty sets for differences on independent units, accounting for nuisance fits. First cross duplicate mismatch probability with rare sample count and acquisition cost. Compare against direct full pair search, regularized joint regression, random and cost-matched targeted acquisition, and an oracle with the mask. Reject extra machinery if it cannot improve the error versus cost frontier. This solver belongs outside production until those tests pass.

