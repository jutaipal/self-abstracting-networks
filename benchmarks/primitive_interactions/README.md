# When do primitive interactions give an optimum?

1 January 2027 · [Lean theory](Core.lean) · [Instrument proof](Shared.lean) · [Detector proof](Unions.lean) · [Prompt](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-primitive-interaction-optimality.md)

**There is an exact minimum for the measured problem.** The other branch's first nine screens require four optional families. Adding the 24 later screens raises the minimum to five. In the detector experiment a three-way union reaches the maximum number of correct weak assignments under two empirical constraints on each of three panels. Six rules tie on the new panel. Optimality depends on the candidate set, objective, data and prices.

## The mathematical question

Let C(a,b) be the total cost for choices on the two sides, including errors priced in the same units as storage, wiring and computation. Relative to (a,b), define the separate switching costs d₁ = C(x,b) − C(a,b) and d₂ = C(a,y) − C(a,b). Define the additional joint saving

    J = C(x,b) + C(a,y) − C(a,b) − C(x,y).

By [joint_iff](Core.lean), **(a,b) is globally optimal exactly when J ≤ d₁ + d₂ for every joint change**. The identity clarifies what a local test lacks. It does not speed up search by itself. If credible upper bounds on J are below lower bounds on the two switching costs combined, the corresponding joint changes can safely be skipped. A large interaction can occur alongside an expensive change that should still be rejected.

Three ways to justify a search shortcut are proved in the same file.

1. **Price the interface.** If fixing the interface state makes the remaining costs additive, optimize each side conditional on that state, then optimize over the states including their fees. The state must capture shared budgets, dependencies and wiring. A bounded omitted cost in [lo, hi] gives worst-case regret at most hi − lo.
2. **Bound interaction order.** The empty-context mixed differences reconstruct a score by summing over all sublists. These coefficients are unique. On the list domain truncating at order k gives the whole score function exactly iff all higher differences vanish. A pair-only predictor can still choose the right minimum by accident. The finite six-family numerical audit below uses canonical bit masks with no repetitions.
3. **Bound the unobserved cases.** For independent score intervals a proposed winner is optimal under every completion iff its upper endpoint is at most every rival's lower endpoint. With no such structure, any unexamined joint choice can hide a lower cost. The theorem `unseen` constructs two indistinguishable records with incompatible optima. No universal guarantee follows from trying eight of 64 choices.

## The shared Wave 0 library

The [protocol](https://github.com/jutaipal/self-abstracting-networks/blob/74a713b43ef2ef4b2d1dfcdd3abc24a540e1e741/benchmarks/optimal_wormholes/SIEVE_PROTOCOL.md) loads the raw channel means in every fit. The optional families, in bit order, are squared means Q, covariance ellipsoid H, local extremes L, Fourier features F, fast group radii G and topology-directed features T. The [shared selector](https://github.com/jutaipal/self-abstracting-networks/blob/d694d430e1f29092ef0b22fa9bf53e7c1eaef4b4/benchmarks/optimal_wormholes/sieve_refit.py) minimizes the number of families subject to screen RMSE at most 1.01 times the full library in **each** task. It uses CO, NOx and NO₂ from the same [UCI Air Quality](https://doi.org/10.24432/C59K5F) sensor record. The solver seeds do not represent independent sites.

[Shared.lean](Shared.lean) checks the [integer ratios](Measurements.lean) for all 64 masks on all nine original screens. Since the samples within each task match, it compares 10,000 times the subset SSE with 10,201 times the full SSE. Exactly masks 15, 31, 47 and 63 pass. The smallest is uniquely QHLF. The [best worst-case ratio](shared_profiles.tsv) achievable with three or fewer families is 1.188.

| Original survivor | Later screens within 1% | Later confirmations within 1% | Later tests within 1% |
|---|---:|---:|---:|
| QHLF | 14/15 observed | 12/15 observed | 21/24 |
| QHLFG | 23/24 | 21/24 | 21/24 |
| QHLFT | 24/24 | 24/24 | 24/24 |
| QHLFGT | 24/24 | 24/24 | 24/24 |

For the later screens use the [observed RMSE ratios](shared_ratios.tsv) and compare 100 times the subset RMSE with 101 times the full RMSE. The NO₂ run with seed 3163 rules out both QHLF and QHLFG already on screen. QHLFT and the full library have all later screens. Even allowing every missing evaluation to pass cannot save a ruled-out candidate. Lean checks both limits and the unique five-family minimum for the combined screens. The confirmation and test counts above come from Python. They are retrospective checks on the same dates. This proof concerns the families fed into Semantic Composer. T internally depends on the peeler's groups, so omitting G's radius columns need not eliminate its preparation cost.

### Search and deployment can require different parts

[NOx seed 1601](gate.json) is a concrete example. Exactly eight of the 64 fits produce the same coefficients, offsets and Q–H gate after reindexing. Lean verifies their pattern from the exported mask list. Both Q and H must be present, together with any two of L, F and T. G is immaterial to that event. The gate itself multiplies the standardized ellipsoid radius by an indicator on a standardized squared channel. Its stored expression uses neither L nor F. Fitting QH directly produced a different expression. The observed dependency could be a property of the fitting algorithm, including feature order and internal search. It does not demonstrate a physical four-way interaction.

Under the branch's short family code, raw costs 401 screen bits. Fitting QHLF and pricing every loaded family gives 404. Pricing only QH after freezing the expression gives 396. This alternative assumes shared feature definitions, transformations and fitting context. Charging the stored coefficients as well makes raw cheaper, 623 versus 765 bits. All discovery work remains payable. Under the conditional post-fit price, this model passed confirmation and its later RMSE was 163.35 versus 205.48 for raw. This one case was identified retrospectively.

The [support audit](support.tsv) reindexed every stored term, including both arguments of gates, and checked the inverse mapping. In 543 of 576 fits at least one family could be omitted from the frozen expression. In 136 the compact expression differed from refitting the reduced input set. [Core.lean](Core.lean) proves expression evaluation is unchanged when all referenced atom values and operations are unchanged. Python checks the actual references and coefficients. No proof is claimed for floating-point refitting or the full Semantic Composer search space.

### Full rankings and approximations

The [score audit](audit.py) matched all 480 [policy routes](paths.tsv) against the original [selection code](https://github.com/jutaipal/self-abstracting-networks/blob/74a713b43ef2ef4b2d1dfcdd3abc24a540e1e741/benchmarks/optimal_wormholes/sieve_search.py). Of 72 bounded routes on original tasks under the short family price, 59 selected the exact screen winner and 11 paid strictly more bits. The other two lost tie-breaks. None of 12 cyclic reference controls promoted a nonraw candidate. All [84 rankings](selections.tsv) were computed in Python. They comprise 36 original price and task combinations, 36 frozen-support variants and 12 controls. No fitted coefficients were exported upstream for shifted controls.

The [mixed differences](coefficients.tsv) include nonzero sixth-order terms in five of nine original short-code tables. Keeping terms through order two reconstructs the whole table in three of nine and selects a minimum-bit mask in seven of nine. The [proxy](orders.tsv) breaks bit ties by size and mask, without reading an unseen RMSE. A nonzero high-order term can arise from model selection or coding. It is not a claim about pollutant chemistry.

## The detector combinations

[Challenge protocol](CHALLENGE.md) · [Raw new rows](challenge.tsv) · [All 16 subsets](unions.tsv) · [Lean counts](Counts.lean)

Take a union of any subset of H (earlier H-ASA), R (original peeler), F (fixed serial) and A (adaptive serial). Each voter can propose a station term, a detector term, both or neither. Require all strong cases exact and no false term even in a single-effect case. Among eligible rules maximize exact weak recoveries. This does not price compute or guarantee future error rates.

| Panel | H + A | H + F + A | All optimal unions |
|---|---:|---:|---|
| Original target panel | 825/960 | 827/960 | HFA |
| Second panel | 809/960 | 815/960 | FA, HFA |
| New check | 199/240 | 199/240 | F, HF, A, HA, FA, HFA |

The three-way union recovered 48 of the original 181 misses with no observed losses. It had no advantage on the new check, where all 240 strong cases were correct and all 336 controls were clear. No forecast changed there. The original peeler alone triggered 21/336 controls. If number of voters breaks ties, either serial peeler by itself is sufficient on the new outcomes. These are schedule-matched simulations with shared errors across interventions. The new seeds supply independent noise on familiar histories, not new detector measurements. Nothing here changes earlier physical conclusions.

[Unions.lean](Unions.lean) enumerates the 16 sets on the grouped observations. Each group retains both term vote masks, true state, amplitude class and multiplicity. Lean checks eligibility, the exact upper bound, attainment and ties. [Python](unions.py) is trusted for extracting the counts from outcome files. All methods are unchanged.

## Verification and limits

Use Lean 4.16.0 and Python 3.11 or later. Run `nohup bash replay.sh > replay.log 2>&1` here with both branches' history available. Alternatively set SIEVE_INPUTS to a directory with the files in [INPUTS](INPUTS) and [LATER](LATER). The runner verifies digests, regenerates data summaries and proof inputs, and checks the proofs in an isolated directory. The completed check reproduced [16 digests](CHECKSUMS). For a new simulation replay use `--simulate` with the earlier [pinned detector environment](../theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/weak/adaptive/README.md) and IRON directory. The new data were simulated once and the score and proof replay used the saved rows.

The verified scope is the general [identities](core-check.txt), [shared-set proof](shared-check.txt) and [union proof](union-check.txt). The index and measurement adapters, calibration code, source data, model search and full set of detailed rankings remain outside this Lean boundary. No changes were made to the source selector, instrument pipeline or production defaults.

**Goal.** Certify interactions with less than exhaustive enumeration. **Where I stopped.** The observed screen tables have substantial higher-order terms. **Clues.** Short-lived families can make a fitted gate discoverable. **Likely unlock.** Prove conditional bounds for the actual SC search or preserve and directly replay promising interaction expressions as candidate primitives. **Smallest discriminating experiment.** On previously unseen sites compare QH alone, QH with the frozen gate offered explicitly, and QHLF. Permute column order and add unused columns as controls, charging search, representation and calibration separately.
