# Which matrix operation uncovers an exception?

A shared direction can reduce average error while making the rare cases worse. On the sign-reversal task a better approach was to multiply the observed response by the estimated common sign. That makes the exception visible to a linear projection. Repeatedly rounding this projection and mapping it back into the input space helped when hidden features were discrete. A continuous control exposed the limit of this idea.

[Independent replication and figure](BANDS.md) · [Original comparison plan](PLAN.md) · [RTX 3060 runner](matrix_run.py)

**[Completed RTX 3060 run and two-round follow-up](rtx3060/README.md).** The repeated agreement edit cut core MSE from .4552 to .2324 over 80 confirmation seeds. A single network using label moments achieved .2290. Alternating projection helped specifically on the sign-switch family. A separate test found that subtracting the first fit can expose another rule when the first direction is accurate.

## A pattern that ordinary correlation misses

Let the latent coordinates be independent balanced signs. The learner sees a dense orthogonal mixture of the coordinates and Gaussian distractions. Write the clean response as

$$
y = g (1-2R), \qquad g=z_0z_1, \qquad R=\mathbf{1}\{z_2=z_3=z_4=z_5=1\}.
$$

The exception changes the answer in one case out of sixteen. The linear moments of both y and its square vanish because one independent sign still averages to zero, or the square is constant. The response-weighted second moment has only the symmetric entries (0,1) and (1,0) in latent coordinates. Each is 7/8. The two nonzero eigenvectors are proportional to the sum and difference of the first two coordinate directions. Their signed squared projections recover g. Rotation conjugates this population matrix and rotates the recovered directions with it. This calculation assumes independent centred nuisance and mean-zero independent output noise.

Now multiply the observed response by the estimated sign. With the exact sign the clean product is 1 − 2R. Its correlation with each of the four switch coordinates is −1/8, because the coordinate is always positive when R holds. All other correlations vanish. Subtracting the common rule leaves the factor g in the residual, so the same linear search fails. This is an exact calculation for this family. The experiment estimates g from finite noisy data.

A second step uses the training matrix to constrain a provisional projection. Try seven candidate counts of binary features in parallel. Alternate rounding to equally spaced sums and projecting back into the column space of the observations. On new cases the final linear scores can separate without rounding. The [independent check](BANDS.md) reports both the advantage and the failures of this shortcut.

![Separation of the rare cases on unrounded test scores](projection.png)

## First comparison, before designing the switch estimator

The [original plan](https://github.com/jutaipal/self-abstracting-networks/blob/3213f0370f3ebc5250c2b11f3d3f7a616456afaa/ideas/parallel/PLAN.md) fixed four paired comparisons. The CPU pilot used 12 independent seeds. Each seed paired four tasks with two levels of nuisance. The table averages the eight cells within each seed, then averages seeds. Lower is better in all three columns. Change error compares predicted and true effects of turning the last switch on, normalised by the mean squared true change. Predicting zero change gives 1.

| Method | Test MSE | Rare MSE | Change error |
|---|---:|---:|---:|
| Ordinary training | .744 | 2.508 | .703 |
| Twice as many optimiser steps | .731 | 2.518 | .705 |
| Two independent starts, mean predictions | .623 | 2.312 | .688 |
| Compensated rotation, mean predictions | .733 | 2.510 | .704 |
| Compensated rotation, mean aligned weights | .739 | 2.517 | .707 |
| Random span | .776 | 2.786 | .812 |
| Uniform shrinkage | .632 | 2.655 | .771 |
| Input principal components | .696 | 2.148 | .730 |
| Agreement span, final edit only | .557 | 2.280 | .645 |
| Repeated edit from one network | .413 | 1.975 | .518 |
| Repeated edit from two networks | .407 | 1.957 | .515 |
| Repeated edit from observed labels | .400 | 1.969 | .512 |
| Half rewind alone | .754 | 2.533 | .706 |
| Agreement plus half rewind | .421 | 2.008 | .535 |
| Agreement, rewind and quadratic blend | .407 | 2.005 | .551 |
| Independent pair and label quadratic blend | .455 | 2.313 | .663 |

**What helped.** The repeated two-network edit reduced test MSE by .338 against ordinary training, with a paired 95% bootstrap interval of .320 to .354. The direct-label edit was slightly better on average with a single trained model. The rotated pair lost to independent initialisations on all 12 panels. The half rewind also lost on all 12 against the same edit without rewind. A validation blend improved on the reference blend, yet the single label-based edit was competitive.

**What failed.** Under strong distraction on the sign-reversal task, the two-network edit improved MSE from 1.309 to .624 while rare MSE rose from 1.701 to 2.473. Its predicted change along the true intervention was only 0.6% of the correct size on average. Learning the ordinary product masked the exceptions.

[Original code](https://github.com/jutaipal/self-abstracting-networks/tree/859a840c9c4855d2d4954187251d94f28771fe16/ideas/parallel) · [All 29 variants](pilot/means.tsv) · [Paired comparisons](pilot/primary.tsv) · [Individual scores](pilot/scores.tsv)

## The edit and its controls

Centre the input columns to form H, and centre each warm network output to get f. Take the cross-moments of H with f and its centred square, each standardised, to form the two columns of A. Form B as the response-weighted covariance of H. Divide each matrix by its Frobenius norm. For two starts a and b use the leading eight eigenvectors U by signed eigenvalue of

$$
S=(A_a A_b^T+A_b A_a^T+B_a B_b^T+B_b B_a^T)/2.
$$

With one source use the same matrix twice. The direct-label version uses the noisy labels for that source. Freeze the span at the end of warm-up. After every two training blocks edit the input weights by

$$
W_1 \leftarrow (W_1+U(U^T W_1))/2.
$$

This preserves the selected component and halves the perpendicular component. The optional rewind interpolates all parameters halfway to their values before the last two blocks, then applies the edit. It does not reverse gradients. The rotation control maps X to XQ and initial weights to QᵀW, preserving the initial function. Adam can follow a different path because it rescales coordinates individually. A test checks equivalence under plain gradient descent. Other alternatives fit the 44 linear and quadratic terms in each eight-dimensional representation with ridge penalty .03 times training size, or mix predictions using one validation coefficient.

Ordinary, direct-label and single-source edits train one network. The agreement edit adds a second warm-up. A prediction ensemble trains and evaluates two networks. The extended control doubles ordinary steps. Pure spectral estimators can use just the labels and inputs. The suite shares work and batches replicas for convenience. Its elapsed time measures the combined workload. Neither a speedup nor convergence to the globally simplest rule has been demonstrated.

## Exploratory alternatives

After seeing the rare failure, [product.py](product.py) tested multiplication on 24 new seeds, with an additive correction, shuffled direction, out-of-fold estimates, another feedback round and a matched no-reversal control. The simple product fit subtracts the diagonal of the training Gram matrix when finding the threshold. It estimates the common sign on the same training rows. Only the cross-fit variant estimates that sign out of fold.

| Cases / dimensions | Nuisance SD | Rare MSE of common sign | With multiplication | Normalised change error after |
|---|---:|---:|---:|---:|
| 512 / 64 | .45 | 4.000 | .571 | .201 |
| 512 / 64 | 1 | 3.745 | 2.333 | .838 |
| 2,048 / 128 | .45 | 4.000 | .052 | .014 |
| 2,048 / 128 | 1 | 3.991 | 1.676 | .546 |

At 2,048 cases with weaker nuisance, the additive correction gave rare MSE 4.023. With no true reversal the product fit increased average test error from zero to .00052. The data size and dimension change together. [All product controls](pilot/product_means.tsv)

A [37-variant replay](https://github.com/jutaipal/self-abstracting-networks/tree/3098a0c422cd88f54d23c19c942d802c975b9913/ideas/parallel) reused the original pilot seeds. The six-way validation selector averaged .395 test MSE. Adding the sign estimate, three multiplication variants, squared residuals and an additive correction gave .338. A feedback variant won validation on 24/24 sign tasks and 2/72 others. The improvement came mainly from the family used to design the additions. On strongly distracted sign tasks average rare MSE rose from 2.238 to 2.335. The original 29 variants' scores agreed to within 0.000001 across runs. [Replay scores](recheck/means.tsv) · [Selections](recheck/diagnostics.tsv)

## Run on the RTX 3060

Use an environment with Python 3.10 or later, NumPy and a CUDA-enabled PyTorch. The script generates its inputs locally. It needs no other repository files. This command pins the version used for the final CPU checks.

```bash
mkdir -p "$HOME/matrix3060-dec19" && cd "$HOME/matrix3060-dec19" &&
curl -fL --retry 3 https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/4c3f7d9e536ee578a1ca70ef1b8f1036b7612023/ideas/parallel/matrix_run.py -o matrix_run.py &&
python -u matrix_run.py --device cuda --stage suite --out run
```

The runner prints progress and a stage ETA. Use Ctrl-C once to finish a cell and save. Repeat the command with the same environment to resume. An optional `--hours 4` limits each invocation, allowing the current cell to finish. Keep the entire run directory for resumption. Return **run/matrix_results.zip** for analysis. The ZIP contains the source, manifests and TSVs. To rebuild the archive from local checkpoints, repeat the Python command with `--report-only`.

| Stage | Seed range | Cells per seed | Training examples | Depth × width | Adam steps |
|---|---|---:|---:|---:|---:|
| Smoke | 20101 | 8 | 256 | 3 × 32 | 12 |
| CPU pilot, separate | 21101–21112 | 8 | 512 | 3 × 64 | 96 |
| Discovery | 22101–22124 | 8 | 2,048 | 4 × 128 | 192 |
| Confirmation | 23101–23180 | 12 | 2,048 | 4 × 128 | 192 |

The suite runs smoke, discovery and confirmation, giving 1,160 cells. Each cell tests 49 variants with shared computations. The large run uses 64 warm-up steps at .004 followed by four cycles of 32 at .002. Adam moments restart at the beginning of each cycle. Each case has 16 hidden signs with random Gaussian distractions, all mixed by a random orthogonal matrix. The first eight signs are stratified and full 16-bit states do not overlap between splits. Noise SD is .35 on training and validation responses. There are 512 validation and 2,048 clean test cases per large cell, plus 1,024 held-out intervention pairs with matched nuisance. Only validation blends and selectors receive validation responses. The core tasks have nested, independent, sign-changing and mixed effects. The extra families test overlapping and contextual rules.

The later exploratory selectors compare the same validation budget across the original menu, the expanded menu, two extra linear fits, seven discrete projections and a check on their alignment. The manifest gives the order for decoding zero-based choices in diagnostics.tsv. All new variants remain exploratory. The four original comparison rules in [PLAN.md](PLAN.md) remain fixed. The 80-seed comparison uses the eight core cells only. Transfer scores are separate. A partial confirmation run writes local checkpoints but withholds confirmation metrics from the ZIP until completion. Avoid inspecting those checkpoints or changing the design after discovery. The guard on worsening intervention error is an aggregate, so inspect rare errors by family even after a positive overall result. Seed counts do not guarantee power for arbitrary effect sizes.

## Local checks

From this directory run `python -m unittest -v test_matrix`. The tests cover split integrity, interventions, compensated rotation, projection algebra, validation isolation, agreement between NumPy and PyTorch fits, resumption and partial reporting. The CPU checks also included a full-size discovery cell. The linked RTX 3060 archive contains the completed CUDA run.

For the separate CPU studies run `python product.py`, `python bands.py` and `python replicate.py` in a scratch checkout. They regenerate their respective TSV files. The figure additionally requires Matplotlib and can be rebuilt with `python figure.py`. To reproduce historical pilot versions use the linked revisions. The current script with `--device cpu --stage pilot --out local` includes all later exploratory variants.
