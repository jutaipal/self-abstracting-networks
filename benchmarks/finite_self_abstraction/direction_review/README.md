# What does the experimental direction head actually maximise?

Independent check of [c4ca191](https://github.com/jutaipal/self-abstracting-networks/commit/c4ca191ef3b86add1bfc7e8c6cab31ffcfa13a55), subsequent to the parent review at 3b16b4f. The planner itself lives on h-asa-recursive-director. The original synthetic replay in the parent directory still targets 3b16b4f. No SAN implementation changes in this audit.

## Verdict

Keep the covariance update as a proposal mechanism. Distinguish three questions.

1. **Is the update correct for the supplied model?** Yes. The rank-one posterior covariance update matched 100 direct inversions to a maximum absolute difference of 4.45 × 10⁻¹⁶ or less. The [information score](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/san/hasa/experimental_direction.py#L271-L293) deliberately returns the full log determinant ratio. In a real-valued linear Gaussian model expected information in bits is half the base-2 log determinant ratio. One unit observation gives 0.5 bit here, where the function returns 1. Rescale absolute thresholds with the units. Uniform scaling leaves rank order unchanged.
2. **Does the allocation maximise the stated objective?** Sometimes. The implementation greedily packs discrete choices. Strict concavity of log determinant in the information matrix cannot ensure that selecting multiple sources strictly wins. A single source won one constructed example and two sources won another. The [baseline](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/san/hasa/experimental_direction.py#L683-L704) admits four times the per-source cap used by the planner. Use identical time horizons and caps. With one source and a cap of one, the two methods should tie. The reported ratio is 0.431.
3. **Does the objective measure what matters?** Only when global uncertainty is the aim. Let x and y be independent standard normal variables, and predict x − y. With independent unit Gaussian measurement noise, observing x + y gives 0.792 bits about the pair and leaves target variance at 2. Observing x gives 0.5 bit and lowers target variance to 1.5. The head selects the first option. Both coordinates matter. The direction of the target matters too. See [Attia, Alexanderian & Saibaba, theorem 3.3](https://arxiv.org/abs/1802.06517) for goal-oriented design.

## Evidence and limitations

All three new test functions ran successfully. I did not rerun the full suite. I also repeated the standalone checks twice with identical outputs. The tables in [summary.json](summary.json) and [trials.csv](trials.csv) are synthetic diagnostics with independent noise, positive prior variance on two axes, no setup costs and known loadings. They use direct enumeration, independent of the planner's scoring routine. Each of 400 random cases has four candidate measurements and 16 possible subsets before budget filtering.

| Costs | Budget | Below optimum | Mean relative shortfall | Worst shortfall |
| --- | ---: | ---: | ---: | ---: |
| One per source | 2 | 4/200 | 0.07% | 8.0% |
| One to four per source | 4 | 40/200 | 3.35% | 51.9% |

These are two different stress distributions. Their frequencies do not estimate real deployment error or isolate the causal effect of changing cost alone. The seeds are 341 for inversion and 45731 for random catalogues. The three existing tests also use constructed examples. Their success cannot justify universal dominance.

The [driver](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/experiments/run_biophysics_experimental_plan.py#L287-L327) supplies numerical diagnostics, projections, costs and precisions. [Wave 0](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/san/hasa/experimental_direction.py#L353-L413) calculates an expected covariance change. It does not ingest those datasets or refit a predictor. An expected covariance forecast can legitimately be independent of observed values under the assumed linear Gaussian model. Labelling the sources as loaded overstates the evidence. The code will also spend the entire budget on an existing source earning 0.069 bit even when another feasible source offers 1 bit. The zero-budget check misses cost-free information.

The separate [retrospective evaluation](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/experiments/run_hasa_biophysics_vs_eki.py#L454-L535) holds out clusters in its outer loop. On the [saved 18-protein, 13-cluster open-catalogue table](https://github.com/jutaipal/self-abstracting-networks/blob/c4ca191/results/hasa_biophysics_vs_eki.json), director v2 improves mean per-protein MAE from 0.74080 to 0.52361 versus v1. The user model scores 0.49891. The head was added later and this comparison does not validate acquisition. Uncertainty estimates use the user ensemble's spread as an input, even where its mean prediction is excluded. The reported bootstrap resamples proteins. Resample clusters to reflect dependence. Aggregate results and code were inspected only. Upstream model training overlap and the unavailable local parquet remain unverified.

## Reproduce and challenge

From this directory in a clone containing the pinned experimental commit run

    nohup bash replay.sh > replay.log 2>&1 &

I ran audit.py against the pinned head, with Python 3.12.16 and NumPy 2.3.5, one BLAS thread. The helper script is syntax checked and uses a temporary directory. It compares results byte for byte. Floating-point last digits may differ across environments. For other versions compare computed scores numerically.

**Goal** — Predict the actual value of obtaining information for a stated decision.

**Where I stopped** — The finite tests falsify the universal claim. No prospective utility experiment is established by the stored plans.

**Clues** — The sum versus difference example separates objective choice from optimiser quality. A finite menu can reveal exact missed value.

**Likely unlock** — Hide existing sources by independent groups in a non-biological benchmark. Freeze predicted gains, reveal only selected groups and score realised improvement on held-out cases. Include null, duplicate, complementary and misleading sources. Randomly audit rejected proposals on a separate small disclosure budget. Preserve the option to reconsider them. Count uncertainty calibration, severe errors, genuine recoveries and cost.
