# Can a trained ReLU network expose the rules it missed?

**Sometimes the network contains a good estimate of a direction yet activates at the wrong threshold.** In the orthogonal experiment, no individual neuron matched the two rare directions particularly well on average (best absolute cosine .690). Combining the weights into a single signed matrix raised the match to .942. The original network reproduced just 7.5% of the rare change in slope on average. After finding new thresholds and jointly refitting a smaller layer, that rose to 75.9%.

The most useful step for a trained layer was to **keep the directions, then relearn where to switch them on**. When starting from scratch, adding a direction from unexplained variation at each step performed nearly as well as first training a wide network.

## One matrix from the network

For each unit write its computation as $a_j[u_j^\top x-t_j]_+$ with unit length $u_j$. Build

$$
M=U\,\mathrm{diag}(a_j\phi(t_j))\,U^\top.
$$

Here $\phi$ is the standard normal density. This is the exact Hessian of the trained function after Gaussian smoothing. Contributions from copies of a unit add even if the incoming weights have different scales. Take eigenvectors in descending order of absolute eigenvalue. Compare the two signs of an axis by allowing either orientation and a linear skip. Re-estimate thresholds using the training labels, fit an affine readout, and finally adjust the whole compact layer. Only the initial matrix is computed from the network alone.

[Proof, counterexample and variance identity](ALGEBRA.md) · [Matrix and training code](core.py) · [Refit](edit.py)

## Synthetic test

The learner received continuous 20-dimensional Gaussian inputs and noisy scalar labels. It had no mechanism labels, input groups, directions or activation thresholds. The generator has six rotated hinges. The last two activate on 8.38% and 4.95% of examples. The compact model search includes six among several widths and uses the same activation family as the generator.

Each cell gives mean excess test MSE / number of rare effects recovered out of 24 across 12 paired seeds. An effect is recovered if the estimated change in slope is between 50% and 150% of its correct signed value. A high cosine alone earns no credit.

| Estimator | Orthogonal | Overlapping | Tied eigenvalues | Orthogonal, less data |
|---|---:|---:|---:|---:|
| Original 96-unit network | .409 / 0 | .402 / 0 | .523 / 0 | .655 / 0 |
| Largest individual units, refitted | .128 / 14 | .134 / 14 | .074 / 24 | .477 / 1 |
| Random axes, refitted | .107 / 18 | .115 / 18 | .089 / 24 | .469 / 2 |
| Unsigned matrix, refitted | .086 / 21 | .104 / 19 | .062 / 24 | .353 / 4 |
| Direct data moment, refitted | .061 / 22 | .081 / 20 | .061 / 24 | .368 / 4 |
| Signed matrix, new thresholds, fixed axes | .163 / 13 | .387 / 0 | .341 / 3 | .483 / 0 |
| **Signed matrix, joint refit** | **.059 / 23** | **.068 / 22** | **.058 / 24** | **.300 / 6** |

The original network and the compact version have different optimisation procedures. Attributing the entire gain to the matrix would be wrong. On orthogonal data the direct data moment finished within .00141 MSE of signed curvature (paired SE .00107). On overlapping inputs the difference was .01354 (SE .00556) in favour of the trained network's matrix, winning 8/12. The signed estimator used 6.0, 6.42, 6.08 and 6.0 units on average, respectively. With 768 training examples it still missed 18/24 rare effects.

**Threshold ablation.** On orthogonal data the exact third-derivative formula applied to the wide fitted function, followed by readout refitting alone, recovered 0/24. Replacing those thresholds by a training-data search recovered 13/24. Only the subsequent joint refit reached 23/24. Tied eigenvalues weaken the interpretation of the initial axes. That condition also changes the signal strengths, and all the refitted controls recovered both rare effects on all seeds.

## Adding one direction at a time

In a separate experiment start from the affine fit. For residuals $r_i$ on training inputs $x_i$, compute

$$
M_r=\frac1n\sum_i (r_i-\bar r)x_i x_i^\top.
$$

Add the leading eigenvector by absolute eigenvalue, estimate its bend on the residuals and refit all current units. Repeat up to ten units. A hybrid starts with the four strongest directions of the trained layer, then uses the same residual step. Four is a design choice that coincides with the number of common rules. The version starting from scratch avoids that choice.

Twenty fresh paired seeds per setting. Each cell is mean MSE / rare effects recovered out of 40. Training and validation counts differ from the earlier test.

| Starting point and update | 768 train, 256 validation | 1,536 train, 512 validation |
|---|---:|---:|
| One data moment, fit each width | .371 / 7 | .110 / 31 |
| One trained matrix, fit each width | .297 / 9 | .096 / 31 |
| Add a residual direction each time | .283 / 10 | .091 / 34 |
| Same with weaker readout penalty | .316 / 13 | .099 / 34 |
| Trained matrix then residual directions | .280 / 9 | .089 / 35 |

At 1,536 training examples the hybrid improved mean risk by 19.1% versus a single data moment. Its edge over growing directly from residuals was only .00184 (SE .00233). At 768 examples weakening regularisation recovered three more effects than standard growth, at the cost of higher error. This remains an unresolved low-sample problem. The hybrid pays for training the initial wide network. No compute advantage has been established.

[Experiment](scarcity.py) · [Growing the layer](grow.py) · [All 200 rows](scarcity.tsv)

## Real-data check

On scikit-learn handwritten digits, predict even or odd from 32 principal components fitted to the training set. Twelve stratified splits of 900 training, 300 validation and 597 test examples. The same examples can recur across splits. The primary preprocessing scales all components together to unit average variance. A second condition whitens them individually.

| Model | Mean units | Accuracy | MSE on ±1 labels |
|---|---:|---:|---:|
| Original network | 96 | 98.80% | .1077 |
| Full network, joint refit | 96 | 98.91% | .0907 |
| Random compact initialisation, refitted | 9.50 | 98.48% | .1140 |
| Signed curvature, refitted | 8.42 | 98.58% | .1218 |

The edit compressed the layer and worsened squared error. With whitening, signed curvature achieved 97.95% accuracy and .1446 MSE versus 97.78% and .1494 originally, still behind the full refit (98.16%, .1330). This task supplies no ground truth about hidden mechanisms. It does not establish a real-data predictive advantage.

[Digits code](digits.py) · [All 360 rows](digits.tsv)

## Protocol and reproduction

- The initial [benchmark](benchmark.py) uses seeds 8601–8612, 2,048 train examples (768 in the small condition), 1,024 validation and 4,096 fresh clean test examples. Label noise SD is .8. Conditions reuse seeds. Pilot seeds 8501–8503 informed the method. Directions are random orthonormal columns, or share a common component giving pairwise cosine .3. The tied condition sets two pairs of signed eigenvalues equal. Exact coefficients are in [the generator](core.py).
- Adam trains the 96-unit ReLU network for 80 epochs with checkpoints every four epochs. Candidates use 4, 5, 6, 7, 8 or 10 units and an affine skip. The direct data moment uses labels after removing affine effects. The unsigned control discards the signs of the outgoing coefficients. The pruning control takes the largest absolute individual curvature weights. Random axes are orthonormal. All compact alternatives use the same threshold grid from −2 to 2 in increments of .25, selected by absolute normalised correlation after removing affine effects, except the explicit analytic control.
- Initial readouts use validation-selected ridge penalties .1, 1, 10 and 100. Joint refitting uses at most 60 L-BFGS iterations with an exact ridge readout of penalty 1 inside each evaluation. It optimises directions and biases. Validation selects the width separately for each method and stage. The tests use no clean targets for selection. `wide_refit` fits the original width with the same solver through its final iteration, without intermediate selection. `steps` is the original checkpoint epoch, joint refit iteration count for the chosen candidate, or zero for readout alone. [All 720 rows](nonlinear.tsv).
- To score an effect, shift 384 test inputs to the true threshold and to ±.75 on either side along a dual vector that preserves every other teacher preactivation. Divide the mean central second difference by .75 and the signed true slope change. Three unused orthogonal axes give a null RMS check. Reported recovery counts refer to two rare mechanisms per seed. These repeated probes are not independent replicates. All SEs use paired differences across seeds.
- The growth comparison uses fresh seeds 8801–8820, widths 1–10 (hybrid 4–10) and at most 36 compact iterations per width. The two independent fits restart at each width. The recursive paths reuse the preceding solution. The light penalty is .1. Width is selected by validation. Seeds 8701–8712 are reserved for digits. These are exploratory comparisons and not matched for total compute.

From this directory with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark.py
python digits.py
python scarcity.py
python summary.py
python summary.py digits.tsv
python summary.py scarcity.tsv
python -m unittest -v test_nonlinear
```
