# R017 | Why a small residual may fail to replicate

20 December 2026 · [Protocol](POWER_PROTOCOL.md) · [R016](RESIDUAL_RESULTS.md) · [Input data and credits](DATA_SOURCE.md)

**The 2,663-pair holdout can easily favour the wrong model for a difference this small.** On the observed data the pooled model remains the simpler choice. Shrinkage helped in several controlled simulations, but the existing holdout gives no positive evidence for activating a residual. More compute can narrow simulation error. Additional independent data would address the empirical uncertainty.

## Two power questions

1. **What if the earlier observed improvement were the true one?** For the frozen R016 contrast model vs orthonormal pooling, the previous gain was 0.00045947 log-loss units per pair. The two estimates of paired SD were 0.01718 and 0.01729. A two-sided 5% normal test at 2,663 pairs has 27.9–28.1% power. A nominal 80% target would require about 11,000 independent pairs, or about 44,000 at half that gain. These are [planning scenarios](sahu_r017/planning.tsv). The larger panel suggested the experiment and may overstate its gain.
2. **What if the selected model gave exactly the correct conditional probabilities?** On the fixed reserve design its expected log-loss advantage is only 0.00017141. In [10,000 simulated label sets](sahu_r017/power.tsv) it won 69.25% of the time. Pooling won 30.75%. The 95% interval favoured the selected model in 7.39% of draws and pooling in 0.62%. Rejection in either direction was 8.01%. The expected advantage is smaller here because it is computed from the two models' predictions, independently of the observed reserve labels. At the interpolated equal-risk point, the two-sided rejection rate was 4.71%.

For logit change d from pooled logit z and true matched probability p, expected gain is
$$
g= p d + \log(1+e^z)-\log(1+e^{z+d}).
$$
The conditional variance is p(1−p)d². For independent pairs resampled from this mix the variance adds the between-pair variance of g. Under the second scenario the implied SD is 0.01845, so an illustrative 80% target is about 91,000 pairs. Use the formula only for frozen predictors and the stated mix. For paired SD s and gain G, two-sided power is $\Phi(-1.96-G\sqrt n/s)+\Phi(G\sqrt n/s-1.96)$. A winner in a sample can differ from the better model in expectation. These simulations cannot determine which fitted predictor is true.

## Sequence dependence

The input checks recovered the frozen losses on both panels to within 1e−9. For each 80-mer, either strand, a match within eight substitutions must be exact in at least one of nine disjoint blocks. All block candidates were checked by full Hamming distance. A single hit to either member dropped the entire pair.

| Comparison to pooled model | Pairs | Gain of the selected AC model | Paired 95% interval |
|---|---:|---:|---:|
| Earlier evaluation | 11,455 | +0.000459 | +0.000145 to +0.000774 |
| Earlier after filtering | 11,408 | +0.000454 | +0.000139 to +0.000770 |
| Reserve | 2,663 | −0.000082 | −0.000739 to +0.000575 |
| Reserve after filtering | 2,653 | −0.000079 | −0.000738 to +0.000580 |

[Filtering](sahu_r017/filtered_contrasts.tsv) compared to discovery, R011 and R014 confirmation and the other evaluation panel. [Removed pairs](sahu_r017/neighbours.tsv) are zero-indexed. Near matches do little to explain the discrepancy. Shifted homology, indels, shared motifs and experimental origin remain potential dependencies. Reference observations were kept together within original-shuffle pairs. The independence unit in simulation is one matched pair. No additional biological samples were introduced.

## How much residual should be restored?

Freeze the R016 pooled predictor. Project the three within-family contrasts off nuisance and family-mean columns under the logistic Fisher metric, using discovery data only. Whiten the projected columns to obtain B with $B^T W B=I$, where $W_{ii}=p_i(1-p_i)$ under the pooled model. A single score update is $u=B^T(y-p)$. Conditional on the pooled null, u has mean zero and identity covariance. Under small local alternatives its approximate mean is the whitened effect θ. For an update fraction a, local quadratic risk is proportional to
$$
(1-a)^2\lVert\theta\rVert^2 + 3a^2.
$$
The best constant fraction under this approximation is $a^*=\lVert\theta\rVert^2/(\lVert\theta\rVert^2+3)$. Substituting the nonnegative moment estimate of squared signal yields $\max(0,1-3/\lVert u\rVert^2)$. Positive-part James–Stein uses 1 in place of 3. The hard gate keeps the whole step above the 95th percentile of a chi-square with three degrees of freedom. R016 used cross-validation for a different selection rule.

### Controlled experiment

Each cell is the mean reduction in expected log loss per million matched predictions relative to pooling. Higher is better. Each row uses 1,024 simulated discovery label sets, with test loss integrated exactly over labels on the fixed reserve feature distribution. Within a row the models see identical draws. Scenarios share random numbers. Scaling the estimated signal is a stress test, not a measurement of biological effect size.

| Simulated residual | Full step | Half step | Hard gate | James–Stein | Moment |
|---|---:|---:|---:|---:|---:|
| None | −102.8 | −25.7 | −18.7 | −55.2 | −17.7 |
| Half fitted amplitude | −41.1 | +20.1 | −25.5 | −15.2 | +2.7 |
| Fitted amplitude | +142.0 | +155.8 | +77.0 | +148.3 | +139.8 |
| Double fitted amplitude | +862.0 | +690.1 | +860.8 | +862.6 | +856.5 |
| Orthogonal direction, fitted norm | +165.2 | +173.4 | +93.3 | +170.7 | +158.8 |

The fitted signal is the full R016 logit change projected onto B, with squared Fisher norm 7.28. At this amplitude the half step beat the hard gate by 78.8 units per million (paired Monte Carlo SE 2.4). At double amplitude it lost by 170.7 (SE 3.3). Under the null the hard gate activated 5.47% of the time. The moment rule activated 37.6% of the time with a smaller mean weight. Its null loss was similar to the hard gate's, illustrating why low predictive cost cannot validate individual feature discoveries. [All simulation estimates and errors](sahu_r017/shrinkage.tsv).

### Observed labels

On the [actual reserve panel](sahu_r017/retrospective.tsv) the half step changed loss by −0.000114 in gain units (95% interval −0.000521 to +0.000293), the moment rule by −0.000144, and the full step by −0.000348. The hard gate stayed pooled. Earlier evaluation favoured all active updates. A model that generates the data according to a fixed pooled baseline is simpler than the real inference problem. The simulations condition on the mined features, fitted baseline and exact sequence mix. They neither rerun motif discovery nor account for uncertainty in the nuisance model.

## Reproduce on CPU

From this directory run `bash run_r017.sh` with Python, NumPy, SciPy and curl. The wrapper downloads only the two pinned input files if missing, verifies their digests, runs tests, regenerates the design and writes separate outputs under `run_r017/`. Reuse that directory for another seed with `SEED=9180 bash run_r017.sh`. The script uses vectorized CPU operations. No CUDA packages are required.

[Parameters](sahu_r017/parameters.json) · [Power calculation](residual_power.py) · [Projection and audit](residual_design.py) · [Filter sensitivity](similarity_sensitivity.py) · [Simulation](residual_simulation.py) · [Tests](test_residual_power.py) · [Raw outputs](sahu_r017)

The first normal-equation implementation missed the orthogonality check. Direct weighted least squares retained rank 137 of 178 and reduced the largest absolute cross-product to 6.47e−12 or less. All four R017 tests passed. Repeating the full simulations with the same seeds on the frozen design reproduced all ten numerical archives and four simulation summary and metadata files byte for byte. The pilot is a same-seed subset. Each scenario archive stores the generating contrast, simulated scores and gain matrix. The fixed-model archives store each simulated gain and paired SE. Monte Carlo errors exclude variation in the experimental design.

The CPU wrapper reproduced the pilot summaries and the sequence audit using the local pinned inputs and precomputed feature cache. The direct download step was not exercised in that wrapper test. Inputs were retrieved separately through GitHub, verified by SHA-256 and used to regenerate the cache. The illustrative 91,000-pair planning scenario uses the selected model as truth and a resampled mix of pairs. Neither target accounts for technical or biological clustering.
