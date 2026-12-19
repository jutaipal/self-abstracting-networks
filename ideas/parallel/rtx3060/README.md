# RTX 3060 results and a test of recursive extraction

19 December 2026 · [Plan](../PLAN.md) · [Original archive with source](matrix_results.zip) · [Numerical audit](audit.py)

The repeated first-layer edit cut overall test error by 49%. The harder question was whether a specific direction can replace part of a computation without losing an exception. On the noisy sign switch the edit got the common case right more often while the rare cases became worse. An explicit multiplication and alternating projection recovered the switch. Selecting that option by validation was essential on other tasks.

![Overall error and rare error on the sign switch](comparison.svg)

Panel a averages eight core conditions within each of 80 seeds. Panel b uses rare cases on the sign switch at nuisance SD 1. The first two rows are a planned comparison. The remaining rows are descriptive. Both selection policies near the bottom have access to seven discrete candidate widths. Bar labels show mean MSE. [Editable SVG](comparison.svg) · [Figure source](figure.py)

## What the frozen tests established

The archive contains all 8 smoke, 192 discovery and 960 confirmation cells, with 49 methods per cell. The 24 discovery seeds and 80 confirmation seeds gave the same direction of effect on every planned contrast. The two extra task families were run on the confirmation seeds and excluded from the main comparisons.

| Reference → candidate | Core MSE | Reduction, paired 95% interval | Wins / 80 | Decision |
|---|---:|---:|---:|---|
| Independent pair → compensated rotation pair | .3910 → .4389 | −.0479 [−.0511, −.0446] | 0 | Worse |
| Ordinary → repeated agreement edit | .4552 → .2324 | .2228 [.2187, .2269] | 80 | Pass |
| Agreement edit → add half rewind | .2324 → .2582 | −.0258 [−.0267, −.0250] | 0 | Worse |
| Reference blend → hybrid blend | .3038 → .2517 | .0521 [.0503, .0538] | 80 | Pass |

The reference blend combines independent predictions with a label-derived quadratic fit. The hybrid combines agreement plus rewind with an agreement-derived quadratic. It still lost to the simpler agreement edit on every seed. A single final edit gave .3479. Repeating the edit with one network's own moments gave .2333. Building the span directly from noisy labels and editing one network reached .2290, beating two-network agreement on 72/80 seeds. This points to repeated suppression of irrelevant directions as the main benefit. It gives little support to requiring two learners.

Each planned comparison passed the risk check on **mean** intervention error, including the two with worse prediction MSE. The 20,000-draw paired bootstrap resampled whole seeds. The two-sided sign-flip test assumes exchangeable differences under the null. All 80 differences had the same strict sign in each comparison. Exactly two of the 2⁸⁰ sign assignments attain the maximum absolute sum, giving an exact Holm-adjusted p of 6.62 × 10⁻²⁴ for each, including the losses. The archived Monte Carlo estimates reached their finite resolution of .00004 after adjustment. These statements apply to random seeds on this fixed generator.

## Where a common solution hides the exception

At nuisance SD 1 the sign task has a common product of two signs reversed when four other signs are positive. This happens in 1/16 of cases. The held-out intervention toggles the last sign and holds the other inputs fixed.

| Method | Overall MSE | Rare MSE | Fraction of true change recovered |
|---|---:|---:|---:|
| Ordinary | 1.1058 | 1.653 | .001 |
| Repeated agreement | .3821 | 2.909 | .010 |
| Label-based edit | .3818 | 2.927 | .010 |
| Validation selection without discrete candidates | .1240 | 1.260 | .569 |
| Same selection with seven discrete candidates | .0129 | .038 | .984 |

The last column is the regression coefficient of predicted change on true change through the origin. The full selector chose the four-sign candidate on all 80 seeds in this setting. Its rare MSE had median .00075 and maximum 1.086. The additional candidates reduced overall MSE here by .1111 [.1068, .1152] and rare MSE by 1.222 [1.150, 1.292]. This comparison is exploratory. The method was designed after studying this family. **All of its incremental benefit over the same selector without discrete candidates came from the sign task.** The other 800 cells never chose a discrete candidate. Transfer MSE was .2390 in both cases. The contextual rule at high nuisance still recovered just 1.7% of the true intervention.

## Does a simpler choice suffice?

After looking at the results, we rescored a smaller choice using only saved noisy validation MSE. The alternatives were one neural network with the direct-label edit and seven matrix fits with candidate widths 2 to 8. They require no second network. The validation winner was width four for all 160 sign-switch cells and the neural edit for all 800 others. Core MSE was .15384 versus .15354 for the full 21-option choice. The paired interval on the extra error was [−.000006, .000624]. This comparison lacks a prespecified equivalence margin or a new test set. Computational savings need a timed implementation.

A counterexample emerged when we picked the best aligned projection below 0.10 spacings on validation inputs, falling back to the label edit otherwise. That rule used no validation responses. It scored .2747, worse than the label edit's .2290 on 80/80 seed panels. On the low-noise independent task it always found a sharp two-feature projection and raised MSE from .0585 to .8415. A real pattern can feed the wrong output function.

## What did the projection find?

A separate [NumPy probe](probe.py) on seeds 27101–27124 inspected the unrounded projection on unseen states. The check used width two for the nested and independent cases and width four for the sign case. Scoring used absolute cosine above .99 with the planted sum. At nuisance SD .45, both additive tasks recovered the sum of the two parent signs on 24/24 seeds. The sign task recovered the four switch signs' sum on 24/24 at both noise levels. At SD 1 recovery fell to 5/24 for nested and 0/24 for independent. No permuted control exceeded .99. Training labels were shuffled within common product sign for the interaction and globally for additive tasks. These are fresh simulations, not reconstructed GPU activations. [Individual records](probe.tsv)

## Can the same matrix operation uncover a second rule?

The first direction often carries the parent. For independent additive rules the clean target is
\(2(A-1/4)-3(R-1/16)\), where A is the event that both parent signs are positive and R requires four unrelated signs to be positive. If the first level represents the parent sum exactly, subtracting the population conditional mean leaves \(-3(R-1/16)\). The absolute residual on exceptions is √15 standard deviations and on other cases it is 1/√15. This explains why a two-standard-deviation threshold can isolate R in the ideal case. It does not establish that we can recover the parent projection in noise.

On 24 new seeds (28101–28124) we ran two successive searches, each allowing 2 to 8 hidden signs. Each search alternates rounding and projection for eight rounds and picks the width with the smallest level spacing error on validation inputs. The first search uses a product sign estimate. We average responses by the inferred discrete level. The second search starts from absolute deviations larger than twice the residual SD. A matched parallel alternative makes the same search on deviations from the global mean. A joint table of both levels fits the final response. The one-round baseline selects between a table on the first level and one that also uses the estimated common sign. The parallel and recursive selectors each add just one joint table, chosen by noisy validation error.

| Family | Nuisance SD | One round MSE | Parallel MSE | Recursive MSE | Recursive wins vs parallel | Rare MSE, one → recursive |
|---|---:|---:|---:|---:|---:|---:|
| Independent | .45 | .45523 | .28549 | .000935 | 24/24 | 5.759 → .0033 |
| Independent | 1 | 1.1360 | .8694 | .9553 | 3/24 | 7.374 → 4.116 |
| Nested | .45 | .00685 | .00685 | .00168 | 10/24 | .00244 → .00125 |
| Nested | 1 | .3772 | .3566 | .3076 | 7/24 | 1.519 → 2.414 |

At SD .45 both families chose widths two then four on all seeds. The rare event rate is 1/16. **The second round relies on a good first fit.** For nested rules at high nuisance, mean error improved while rare error rose. On the independent task with high nuisance, parallel estimates beat the recursive selector in 21/24 cases.

**Falsification.** Shuffling training responses within each pair of parent signs preserves the parent relationship and breaks association with the remaining switch inputs. At SD .45 no shuffled task selected the second fit. For independent rules, both one and two rounds then gave .5272 MSE. At high nuisance the shuffled nested task still selected the second fit on 24/24, lowering average error from .674 to .447 while worsening rare MSE from 2.707 to 5.040. The extra fit can repair the parent without recovering the child. On parent-only nulls the recursive option was selected on 3/24 and 2/24 seeds at low and high nuisance respectively and slightly increased mean test error.

The CPU simulation used a new generator stream, 2,048 training, 512 validation and 1,536 held-out cases per cell. Train and held-out pools share no full 16-bit states. The first eight bits are stratified and their configurations recur across splits. The same underlying sign distribution, shared orthogonal rotation, generator, inputs within seed and measurement noise are reused across comparisons. These are tests of generalisation to new combinations of nuisance features under the same rules. They cannot establish performance on novel mechanisms or natural data. Earlier GPU baselines and these CPU numbers are not paired. The widths and two-stage readout are exploratory priors. A useful next test would compare alternative first directions under high nuisance and reserve fresh families with non-discrete features.

[Two-round code](recurse.py) · [Scores, chosen widths and controls](recurse.tsv)

## Reproduction and checks

Use Python with NumPy and pandas, plus Matplotlib for the figure. From this directory run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python audit.py && python probe.py && python recurse.py && python figure.py
```

The analysis used NumPy 2.3.5 and pandas 2.2.3. Each CPU study checks one identical-seed rerun. Adding the parallel comparator reproduced every pre-existing score exactly. The audit checks the original archive hash, ZIP integrity, source equality, seed coverage, duplicate cells, finite scores, rare/common error decomposition, intervention error bound, selected scores, all means and paired bootstrap decisions. The ZIP contains scores, not predictions or trained weights. We verified the recorded selection and arithmetic, without retraining the GPU models. The split design was inspected in the archived source. Across 960 confirmation cells, four linear selector indices differed from argmin on the separately reported validation scores. All were weak-nuisance interaction cases with ties or discrepancies of at most 1.50 × 10⁻⁸, consistent with float32 reductions. The selected scores reproduce exactly from the recorded indices. These selectors do not enter the four planned contrasts.

Recorded cell time totalled 987.2 seconds on the RTX 3060, including the smoke run, with shared computations. No per-method timing claim follows. In the contrast tables, reductions are reference minus candidate, including columns for gain and sign where higher raw values are desirable. Only the four primary core comparisons on confirmation seeds carry a decision.

[Confirmation means](confirm_means.tsv) · [Contrasts](confirm_contrasts.tsv) · [Choices](confirm_choices.tsv) · [Discovery means](discover_means.tsv) · [Discovery contrasts](discover_contrasts.tsv) · [Discovery choices](discover_choices.tsv)
