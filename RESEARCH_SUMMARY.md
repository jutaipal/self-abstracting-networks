# Self-abstracting neural networks: research summary
Updated 2026-12-12

## Objective

Develop neural networks that autonomously discover simpler reusable computational representations of the knowledge they acquire, while preserving genuine particulars and removing unsupported distinctions arising from finite sampling. The ultimate objective is better real-world predictive modelling, not simply compression or faster search.

General solutions often occupy lower-dimensional spaces than memorised solutions. We want multiple overlapping general principles, their compositions, and supported local residual features, rather than a single universal rule or a reward for abstraction level. Search may be computationally expensive within reason; representation complexity and predictive performance take priority.

The working hypothesis is that alternating learning with structural exploration can expose simpler solutions that ordinary parameter optimisation cannot readily reach. During wake, the network learns from external observations. During sleep, it generates candidate abstractions from its current computational state, temporarily expands or rewrites its graph, explores alternatives, and consolidates a simpler representation. External observations need not be available during every sleep procedure. This restriction is a design goal; some historical experiments use observations or validation data for fitting and selection.

## Mathematical framework

For a computational graph G representing F_G, aim to minimise supported predictive loss plus a complexity penalty:

    J(G) = L_supported(G) + lambda C(G).

C should ultimately be a description length in bits, including graph structure, primitive definitions, numerical precision, residuals, and sparse index encoding. Current experiments use parameter counts or approximate sparse costs; these are not full MDL.

Useful transformations:

- Hasse lattices: general-to-particular containment; overlapping sets can represent different generalisations of the same observations. For disjoint A and B, the indicator of their union equals the sum of their indicators. This gives exact weight-transfer directions.
- Null spaces: in a fixed membership representation M, M delta = 0 leaves predictions unchanged. Approximate null directions can remove unsupported distinctions, provided they are checked on supported inputs. A fixed dictionary with squared loss plus an L1 penalty is convex, but this does not prove convexity of discrete graph selection or general neural-network training.
- Tensor lifting and low-rank factorisation: expose shared computational directions. For example Q_c = U V_c + R_c expresses context-specific bilinear rules using shared primitives and residuals. The exact expansion is always possible by setting R_c = Q_c - U V_c; compression arises only if R_c is itself simple.
- Quotient/equivalence representations: affine alignment can expose common activation shapes; transformations must include appropriate changes to weights and biases. Algebraic identities, e.g. ab = ((a+b)^2 - (a-b)^2)/4, can connect distinct computational structures. Equality saturation and other symbolic rewriting techniques are relevant established mathematics, not claims of novelty here.
- Subspace jumps: optimise a whole candidate support jointly (including continuous weights analytically when possible), rather than traverse each neuron or memorised input individually. Random proposals are an essential control.

### What a wormhole means

A prediction-preserving rewrite into a different computational graph can expose new moves. An invertible change of coordinates alone cannot remove a true barrier of the same objective. An expanded architecture can, however, create a new path: if two graphs compute F and G, a parallel graph computing (1-t)F+tG connects them in function space. For convex loss in predictions, the loss along this path is no higher than the larger endpoint loss. This says nothing about a complexity barrier, or whether the cheaper endpoint can be discovered. Exact rewrites alone cannot improve predictions. Generalisation requires selecting approximate changes using evidence and complexity.

The target is to discover transitions between compact computational subspaces without representing all memorised states. There is no general proof that these transitions reach a global optimum.

## Experimental progress

The archive contains exploratory experiments, including failed approaches and incomplete runs. The following selected numerical examples are from the stored result tables; they are not pooled effect sizes, not a fully audited reproduction, and not independent evidence of broad superiority.

| Direction | Evidence and limitations |
|---|---|
| Static and dynamic Hasse search | In synthetic sparse-rule problems, upward traversal reduced search effort. Random jumps and restarts were often equally good or better at finding minima. Reconstructing the graph from learned activations helped in some noisy settings but did not consistently beat random transformations. |
| Wake-sleep and learned primitives | Alternating training with learned activation shapes substantially improved some synthetic smooth-rule tasks compared with ordinary ReLU and retrospective abstraction. The spline basis and candidate operators were supplied in advance. Recursive and affine-aligned sharing compressed related functions but could overgeneralise unrelated ones. |
| Overlapping subspaces | In the high-noise overlapping polynomial benchmark, independent, partition and overlapping representations had mean RMSE 0.661, 0.527 and 0.417 respectively; parameter counts 112, 87.5 and 64. Only two balanced seeds per condition. See [overlap_tensor_hasse.tsv](archive/overlap_tensor_hasse.tsv). |
| Algebraic rewriting with residuals | On the mixed bilinear benchmark (10 seeds per noise condition), dense, pruning, factor-only and adaptive rewrite gave RMSE 0.414, 0.491, 0.694, 0.185 at low noise, and 1.360, 1.044, 1.190, 0.868 at high noise. Adaptive rewriting kept 94.4 of 256 parameters on average at low noise. It also chose pruning in sparse-only cases and retained dense models in low-noise unstructured cases. The benchmark is favourable to the factorisation family. See [algebraic_graph_rewrite.tsv](archive/algebraic_graph_rewrite.tsv). |
| Real regression and DNA | Simple ridge regression often won on diabetes progression. Synthetic DNA motif-grammar CNNs did not show a consistent Hasse advantage over pruning or distillation. We have not demonstrated superiority on independent real DNA-binding data. |
| Real handwritten digits | A covariance-weighted CNN rewrite retained dense accuracy at 46% lower parameter count. Adaptive rank/residual selection compressed further. Fixed factorisation remained highly competitive; gains over retrospective compression are small. |

## Recent convolutional experiments

All are small sklearn digits CNN pilots, not production-scale networks. The convolution is evaluated densely in these implementations, so parameter reduction is not an inference-speed result. Training schedules differ between studies; comparisons should be within each paired experiment.

- [Fixed-rank wake-sleep CNN](experiments/wake_sleep_conv.py) ([results](results/wake_sleep_conv.tsv)): five seeds per noise condition. Dense: 3706 parameters, 77.75% clean and 76.64% noisy test accuracy. Covariance-weighted wake-sleep: 2002 parameters, 77.75% and 76.86%. Fixed factorisation: 78.33% and 75.32%. Random factorisation was markedly worse.
- [Adaptive rank and residual capacity](experiments/adaptive_wake_sleep_conv.py) ([results](results/adaptive_wake_sleep_conv.tsv)): three seeds per condition. Select lambda by average validation loss within each method/noise condition, never test accuracy. Clean adaptive wake-sleep: 1652.7 parameters, 72.69% accuracy; dense: 73.07%; fixed factorisation: 73.58%. Adaptive noisy accuracy was 71.09% versus 72.69% for fixed factorisation.
- [Downstream sensitivity](experiments/downstream_wake_sleep.py) ([results](results/downstream_wake_sleep.tsv)): three seeds per condition. Under the same mean-validation-loss selection convention, covariance-only clean accuracy was 74.04% (1906 parameters), downstream Jacobian 73.16% (1642), hybrid 73.24% (1818). Hybrid noisy accuracy was 73.07%, compared with 72.69% fixed and 71.64% dense. Exact output matching did not win. This table uses a uniform validation-selection convention applied to the stored TSV, so some figures differ slightly from earlier conversational summaries.
- [Persistent sensitivity](experiments/persistent_wake_sleep.py) ([results](results/persistent_wake_sleep.tsv)): newly run, four seeds per condition, four disjoint wake batches of 240 examples, four epochs per batch, Gaussian probes estimated from the first batch. All methods use the same gradient-update schedule; adaptive methods temporarily restore the dense representation for learning, and sleep selects rank and residual capacity. The current, mean and persistent (median) Jacobian methods use identical candidates. Two lambda values (.04, .16) are tested; .04 wins on mean validation loss for all three methods in both noise conditions.

### Latest results: independent wake batches

| Method | Clean test accuracy | 25% corrupted labels | Mean clean parameters | Mean noisy parameters |
|---|---:|---:|---:|---:|
| Dense | 73.46% | 71.17% | 3706 | 3706 |
| Fixed factorisation | 74.60% | 73.46% | 2002 | 2002 |
| Current sensitivity | 73.51% | 73.91% | 1642 | 1840 |
| Historical mean sensitivity | 73.51% | 73.91% | 1642 | 1840 |
| Persistent sensitivity (median) | 73.51% | 73.91% | 1642 | 1840 |

Historical sketches do not improve test accuracy here: the candidate pools and ranking are insufficiently different. This is a negative result for the specific historical sensitivity estimator, not a test of every possible memory-based method. The median can suppress transient directions, but also genuine rare ones. Sketches are not invariant to channel reparameterisation, and stored sensitivity is not a direct measure of future learning potential. The overhead of historical sketches is not included in final model parameter counts. No statistical superiority is established with four seeds.

Reproduce from repository root (Python 3, NumPy, scikit-learn, PyTorch; run in an environment matching the experiment where possible):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/persistent_wake_sleep.py 4

This overwrites the corresponding TSV. The latest run used PyTorch 2.10.0+cpu and scikit-learn 1.8.0. The historical SHA256SUMS belongs to the original snapshot, not subsequently added experiments.

## Next priorities

1. **Learning potential rather than past sensitivity.** For a proposed compressed representation with feasible parameter tangent space T, measure the portion of a future or independent wake gradient excluded by T. In a common functional metric, penalise ||(I-P_T)g||^2, or estimate actual held-out short-horizon adaptation regret. Unlike a Jacobian-only criterion, this explicitly tests future learning. Use independent wake batches, align coordinates or compare in function space, and protect statistically supported rare contexts. Do not select by final test outcomes.
2. **More expressive structural proposals.** Generate candidate low-dimensional subspaces from learned dependencies, use exact graph rewrites and overlapping groups, and refine primitives and residuals jointly. Alternate temporary expansion and contraction. Compare with exhaustive small cases, random restarts, structured pruning, low-rank-plus-sparse methods and direct training of the same final model.
3. **Real data and robust controls.** Use DNA-binding sequence prediction on independent sequence/experiment splits; evaluate held-out motif variants, interactions, and supported rare preferences. Run strong ridge/sparse and CNN baselines, repeated seeds, learning curves, equal final sizes and matched training/total compute where relevant. Report both successes and negative results.
4. **Theory and reproducibility.** Define graph description length in bits and a formal criterion for admissible exact/approximate rewrites. Separate provable properties of fixed dictionary and convex prediction problems from conjectures about general neural graphs. Verify historical pilots before using them as publication evidence.

### Cross-ecosystem revision addendum (2026-12-26)

Formal proofs and real L2 benchmarks in [`jutaipal/composable-science`](https://github.com/jutaipal/composable-science) (multi-lab human MAX SELEX and multi-assay human PTEN DMS) together with [`jutaipal/solving-biology`](https://github.com/jutaipal/solving-biology) motivate four concrete updates to how self-abstraction is formulated and evaluated here:

1. **`P2`-ceiling-gated residual pruning and `H_split` context branching.** Single-context complexity minimisation (`J(G) = L_supported(G) + lambda C(G)`) can discard residuals that are small or invisible in one assay yet decisive in another (e.g., PTEN catalytic active-site variants such as `p.Cys124Ser` and `p.Asp92Ala`, which appear wild-type in protein abundance yet catalytically dead in phosphatase activity). Do not prune residual $R_c$ unless its remaining error lies within the empirical reproducibility ceiling (`P2`), and trigger a graph **split** (`H_split`) rather than forced pooling whenever cross-context or cross-assay residuals exceed `P2`.
2. **Assay calibration anchors before prior integration.** On real multi-lab MAX SELEX, pooling uncalibrated raw data across selection cycles gave worse absolute RMSE than a lossy PFM until shared reference anchors aligned assay scales (5.5× RMSE drop, plus automatic detection of corrupted lots). When integrating in vitro biophysical priors (`TFin3D`, SELEX) with cellular expression data, factor the model into **shared biophysical primitives** plus **assay-specific calibration/nuisance layers** (tracking shared-library/barcode dependence `F08`/`F17`).
3. **Multi-loss / distributional compression during sleep (fact–value separation).** Compressing a representation under a single scalar loss (global MSE) systematically discards rare or asymmetric-cost tail signals (such as high-FN-cost clinical VEP variants). Evaluate candidate graph compressions against calibrated distributional / worst-subpopulation / multi-loss regret rather than global MSE alone.
4. **Prioritise sparse-interaction, multi-context biological testbeds over low-dimensional image pilots.** The flat negative results on tiny `sklearn digits` wake–sleep pilots (`persistent_wake_sleep.py`) occurred in a low-dimensional, single-context regime with little combinatorial fog. Concentrate future self-abstraction tests where abstractions have genuine theoretical leverage ($k \ll X$, strong interactions, rare mechanisms, and cross-context shifts): `PWM500`, `TFin3D`/SELEX, multi-assay DMS, and real sequence-to-expression benchmarks (`DREAM`/`Sahu`) under GAME-compatible splits.

## Status

The most defensible conclusion is that structured expansion and simplification, especially shared primitives with residuals, can improve controlled synthetic prediction and compress some real CNNs without material accuracy loss. An autonomous algorithm that consistently surpasses strong real-world predictive baselines, discovers its own primitive families, or reliably jumps to global minima has not yet been established. The repository is a private research notebook, not a finished scientific result or a claim that the individual mathematical methods are new.
