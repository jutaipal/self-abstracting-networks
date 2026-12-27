# Can the recovery test recognise a perfect predictor?

27 December 2026 · [Rung 1 baseline](https://github.com/jutaipal/self-abstracting-networks/tree/1124e045f4ecb1d0e020bf01d2c1c6fa5b94b24d/benchmarks/algo_eval_ic50) · [Code](audit.py) · [Raw probes and scores](audit.tsv)

**The current score can reject exact predictions.** At 48 masking motifs and seed 10, predictions from the noiseless generating function recover 3/6 rare effects under the historical rule. Omitting all rare mechanisms still gives test R² 0.9665, close to 0.9817 for the true function. Average prediction and rare-effect recovery answer different questions.

## Why the score fails

An edit of a zero-coefficient motif can change other occupancies. For edit pair i targeting motif k the total effect is the sum over j of βⱼ Δoᵢⱼ. Only the term with j = k must vanish when βₖ = 0. The [legacy evaluator](../eval_ic50.py) treats the RMS of the four predicted mean control effects as noise. Even with perfect predictions the real effects on those controls have RMS 0.2691 in this case. Three rare effects have absolute means below the resulting 0.8073 cutoff. A predictor that ignores real collateral effects can lower its own cutoff.

## Proposed companion diagnostic

For each rare target k compare the vector of 100 predicted paired changes with all 100 true total changes. Divide the Euclidean norm of the prediction errors by the norm of the target's own contribution βₖ Δoₖ. This asks whether the remaining error is small compared with the effect we want to resolve. A perfect predictor has score zero. Omitting exactly k from an otherwise perfect predictor has score one. An unexcited target is uninformative. Only the evaluator uses ground truth. Keep continuous errors, with ≤0.5 as an exploratory recovery threshold. Report RMS prediction **error** on the four control means separately.

This measures predictive fidelity on perturbations. It cannot prove that a network internally represents k. Other errors can mask or cancel the target effect. The scale requires a known additive decomposition and does not transfer automatically to interacting mechanisms or measured human data.

## Control results at 48 masking motifs

Each cell gives recovered targets out of 96, clustered within 16 simulation seeds. The shuffled model fits known-feature ridge to independently permuted IID labels in train and validation. The omission control keeps all true background effects. The ridge model sees the correct dictionary.

| Seed panel | Exact, legacy → paired | Ridge, legacy → paired | Omit six, legacy → paired | Shuffled, legacy → paired |
|---|---:|---:|---:|---:|
| 100–115 | 91 → 96 | 86 → 96 | 1 → 0 | 2 → 0 |
| 200–215 | 92 → 96 | 90 → 96 | 0 → 0 | 0 → 0 |
| 300–315 | 92 → 96 | 88 → 96 | 0 → 0 | 0 → 0 |

The first two panels informed diagnostic development. The paired rule was fixed before running the last panel. On that panel a threshold of 0.25 gave 95/96 for ridge. At 0.75 the shuffled control passed 3/96. Zero passes in one panel is not a false discovery guarantee. The controls share simulator structure. No competing networks were retrained or re-ranked.

Two other diagnostics were weaker. Replacing the old noise term with control prediction error still missed one ridge target in the last panel. Joint projection of paired predictions onto all occupancy changes gave a shuffled hit and an ill-conditioned design at seed 313 (condition number 1.38 × 10⁹). The first run stopped there. Projection is now explicitly unavailable above 10⁶, recorded as nan, and all other results for that seed are retained. No seeds were removed.

## Reproduction and next comparison

From this directory run `OPENBLAS_NUM_THREADS=1 nohup python audit.py > audit.log 2>&1`. Python 3.12.16 and NumPy 2.3.5 produced byte-identical TSVs in two full runs. The independent lookup-table scanner and vectorised sampling reproduce four archived ridge metrics to 0.0001 on all eight seed/ladder combinations from [the original table](../results/rung1_consolidate_m50.tsv). This checks the simulation and scoring replay, not neural training. The TSV stores per-target summaries. Regenerate individual pairs from the seeds.

Before attributing any gain to consolidation, toggle it within a single loop. The [consolidated](../test_rung1_consolidate.py) and [comparison](../test_joint_refine.py) paths also differ in feature cap (total + 16 versus + 12), refinement steps (24 versus 20), final steps (40 versus 35) and search resets. Match proposal budget and seeds, compare both equal steps and equal time, and freeze the metrics before fresh evaluation. Save pair-level predictions. Report the original and candidate scores together, including errors on previously recovered features after each edit.
