# Benchmark ladders

Measure where a method begins to work, how quickly it improves, and where further investment stops paying off. Treat a small pilot as a forecast to validate. Choose the cheapest axis that tests the claim. These are defaults that can be revised when a better test is available.

## What must be independent?

| Question | Economical design | What one replicate means |
|---|---|---|
| Does longer training help? | Save validation metrics at quarter-decades of steps or elapsed compute (×1.78). | One independently seeded trajectory. Its checkpoints are repeated measurements. |
| How much training data is sufficient? | Train from scratch at half-decades of unique training examples (×3.16). Reuse nested subsets across methods. | One seeded series of matched fits. Rungs share examples and must stay paired. |
| Can a learner adapt as data arrive? | Add examples to one continuing run and checkpoint at the same sizes. Log cumulative exposures, order and replay. | One independently seeded data stream. A fresh fit at selected sizes tests whether training history matters. |
| Which mechanisms improve? | Stratify saved predictions by frequency, effect size, masking or similarity to training examples. | Use the independent experiment, family or locus as appropriate. Related variants share evidence. |
| Is capacity limiting? | Change width or another capacity variable at a few informative scales with comparable tuning budgets. | Fit each architecture separately. Report both matched compute and performance at convergence when feasible. |

For a low-cost pilot, start with three independent training seeds if affordable. For each seed, pair the methods on the same data, ordering where feasible and evaluation units. Three runs with nine checkpoints each provide three trajectories. Seeds on one fixed dataset measure training variability alone. To assess sensitivity to sampling, also vary the nested draw or the independent experimental source. Keep these sources of uncertainty distinct. Report individual paired differences when replication is sparse.

## Planning and cost

Run the standard-library planner from the repository root. It prints JSON and never launches training.

```bash
nohup python3 benchmarks/ladders/plan.py checkpoint 100 10000
nohup python3 benchmarks/ladders/plan.py data 1000 1000000
nohup python3 benchmarks/ladders/plan.py data 1000 1000000 --refine 100000 316228
nohup python3 -m unittest discover -s benchmarks/ladders -p 'test_plan.py'
```

The planner works down from the full budget and includes the requested minimum. Rounding removes duplicate integers. Record zero as a separate control where meaningful. The data example yields 1,000, 3,162, 10,000, 31,623, 100,000, 316,228 and 1,000,000. At fixed epochs and linear cost, total training work is ΣNᵢ/Nmax = 1.462013 full fits per seed. At fixed steps the same ladder could cost seven full fits. Checkpoints add evaluation, storage and I/O. Measure actual time and memory.

Use one primary sweep and a few targeted checks for interactions. Preserve original rungs. Add a geometric midpoint near a suspected crossover, delayed improvement or plateau using development evidence only. Record what triggered it and its extra cost. Refining the example adds 177,828 examples of training per epoch across fits. Avoid a full factorial sweep by default.

## Evaluation and decisions

1. **Define the comparison.** Before fitting, record the objective, minimum useful gain, resource limits, baselines, information supplied, split unit, seeds and validation rule. Split by independent origin and check homology before downsampling. Permute training groups once per draw and take growing prefixes of intact groups. Log realised sizes. Fit all data-derived features and preprocessing inside each rung. Keep validation and test independent from training and from each other. Use validation for curves and model selection. Reserve a fresh evaluation for locked claims.
2. **Report each objective separately.** Track prediction, calibrated variant effects, rare recovery, false positives, catastrophic errors and cost where meaningful. Count independent informative observations per mechanism when known. Report unsupported cases separately. Include matched controls, dependence-preserving nulls and known-truth checks. Conditional slices alone cannot establish the effect of changing the training distribution.
3. **Describe the curve.** Report a bracket for threshold crossing, a local gain per doubling (change in score divided by log₂ of the resource ratio) and the largest observed performance. Show uncertainty across paired runs or resample independent groups with their whole curves intact. Flag absent or multiple crossings. A flat interval can reflect inadequate exposure, optimisation or capacity. Call saturation provisional unless uncertainty excludes a useful gain over the measured range. A fitted power law and an asymptote are optional hypotheses.
4. **Test the screening rule.** Hide larger development rungs, select on the small ones and measure how often the shortlist retains later winners, the performance lost by screening and the compute saved. Compare with random selection at the same budget. Retain diverse or fast-improving candidates and periodically advance a random sample of rejected candidates to detect missed gains. Report which candidates were actually followed up. Never count unobserved outcomes as losses.

## Why the objective matters

In the [archived DREAM comparison](https://github.com/jutaipal/self-abstracting-networks/blob/2fb561c85ba1a7a40fbb3660ef24f2923a5bf9b4/benchmarks/vep_game/steric/gpu_p2/p2_dream_official_results.tsv), ranking seven designs by mean overall expression correlation would place the sparse ADMC2 model fifth at 50k (0.7557) and first at 500k (0.8295). The best SNV correlation came from the same two-layer model at both scales. Epochs changed from 16 to 10. This retrospective example motivates checking the screen separately by objective. It does not isolate a causal effect of sample size.
