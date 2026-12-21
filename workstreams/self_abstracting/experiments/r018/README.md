# R018 · Learning a second shared mechanism from residuals

21 December 2026 · [First derivation](PROTOCOL.md) · [Second derivation](SECOND.md) · [Research log](../../RESEARCH_LOG.md)

**A second shared direction recovered weak effects hidden by a dominant competing group.** Repeating the weighting step added little in that experiment. Prediction and discovery give different rankings. These are controlled Gaussian simulations with a supplied feature dictionary, independent observational rows and multiple outputs. No Sahu data or new biological evidence.

## What is reversible?

1. Fit a general prediction from G. Remove its span from all candidate features X in one solve. Retain an orthogonal basis Q and the triangular change of coordinates implicitly. Orthogonality applies to the discovery sample.
2. Compute a matrix of conditional scores Z using the dual basis. Each row gives a named feature's evidence after accounting for all others. This is equivalent to one partial regression per candidate. The same representation need not be both orthogonal and feature-specific.
3. For each row, learn a shared context direction u from the other rows. Project the remaining evidence into its orthogonal complement and learn v there. Each row splits into three mutually orthogonal pieces, along u, along v and private. Preserve the full split and attenuate only the predictive contributions. The second level sees unattenuated residuals. Reapplying the fit to new evidence can reopen any piece.

The decomposition is lossless given its stored state. A final attenuated prediction alone cannot recover the data. This is soft merging and specialisation of **response profiles** across contexts with fixed dimensionality. It does not grow a network, discover raw input features, infer causality or guarantee conditional independence. Smoothness requires full rank. The implemented second axis needs an even number of outputs. Hard selection appears only in evaluation and conventional comparators. The model never sees true axes, active indices, label classes, confirmation labels or test data during fitting.

## Discovery and prediction

The first [16-seed pilot](pilot/summary.tsv) on shared profiles confirmed 1.625 of four weak mechanisms by merging alone but lost both private effects. Restoring private evidence gave 0.938 weak and 1.813 private confirmations, lowering excess MSE from .04621 to .02691. The one-pass model found 1.063 weak. With strong competing profiles the first recursive model lost to group lasso. That failure motivated R018b.

### Fresh competing profiles

24 paired seeds, 512 discovery rows, 512 independent confirmation rows and 2,048 independent test rows per seed. Two of four weak effects are rare, two are products. The private group is stronger and orthogonal to the common signal. All models use the same 64 candidates and 12 outputs. Higher counts and lower excess MSE are better.

| Model | Weak / 4 | Rare / 2 | Products / 2 | True / 14 | Excess MSE |
|---|---:|---:|---:|---:|---:|
| Feature-first conditional OLS | .208 | .167 | .042 | 7.667 | .15305 |
| Row spike/slab | .208 | .167 | .042 | 7.667 | .03835 |
| CV ridge | .333 | .167 | .167 | 6.708 | .07473 |
| CV multi-task group lasso | .292 | .167 | .125 | 7.917 | .03382 |
| Rank-two reduced-rank regression | .667 | .375 | .292 | **9.625** | .03416 |
| One learned axis, revised | .125 | .042 | .083 | 6.958 | .03966 |
| Two learned axes, one pass | .708 | .333 | .375 | 9.333 | .02400 |
| Two learned axes, revised | **.750** | .375 | .375 | 9.333 | **.02368** |

* Primary paired difference for two vs one revised axis was +.625 weak (Monte Carlo SE .168) and −.01597 excess MSE (SE .00103). Weak count improved in 10 seeds and tied in 14. Risk improved in all 24. For the two prespecified endpoints, exact two-sided paired sign tests ignoring ties give .00195 and 1.19e−7 under equiprobable signs. These test simulated seed variation only. Mean squared projection of the planted common direction into the learned subspace rose from .048 to .894. The extra dimension alone can improve projection.
* Against a single pass with the same two directions, weak gain was .042 (SE .042), one win and 23 ties. Risk difference −.00032 (SE .00033). Against rank-two regression, weak gain .083 (SE .103), total recovery −.292 (SE .175), risk −.01048 (SE .00099). The benefit of an extra direction is clearer than any unique sensitivity advantage from reweighting. Regularised reduced-rank alternatives remain important controls.
* Shared profiles gave .625 weak and .02633 risk for the two-axis model against .250 and .03125 for group lasso. Merge alone recovered 1.000 weak but zero private effects. On unrelated profiles the two-axis model lost on risk (.03935 vs .03187) and total recovery (7.333 vs 8.333). Both recovered .125 weak. The second axis added essentially nothing on the shared problem. No general advantage.

### False discoveries and leakage

Discovery ranks up to twelve nonzero fitted profiles. An independent directional conditional Z test uses one-sided .05/12 within each method and seed. Under the specified Gaussian noise this controls family error even with correlated candidates. It does not cover searching across methods or scenarios. Simulated sample splits use separate RNG streams. Row overlap is checked using continuous row tags. Candidate correlations, products and shared covariates remain within rows. Leave-one-feature-out estimation excludes the target score itself, but other scores remain correlated with it. Only the external confirmation is an independent test. Cases and budgets reuse seeds for pairing.

Two-axis revision had false calls on 0/24 pure-null and 2/24 permuted replicates. Whole response vectors were permuted independently in each split, preserving context dependence. Permuted signals add non-Gaussian variability, so the unit noise test is a stress test there. All 4,096 context sign patterns applied jointly across candidates on each Gaussian null gave 3.37% mean family error. The one-axis model gave 7.28% in the original 16-seed audit and 3.39% on the fresh seeds. Patterns share data, leaving only 16 and 24 independent seeds. These small studies do not establish calibration outside the Gaussian model.

## Reproduce on CPU

Use a new output directory, from this directory in the final research branch. The tested environment used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. No GPU needed. The installed libraries perform heavy numerical loops. Run the following after installing those packages.

```bash
nohup bash run.sh replay_first > first.log 2>&1 &
nohup bash run.sh replay_fresh --second --seed 18100 --count 24 > fresh.log 2>&1 &
```

After a run finishes, use `nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python audit.py replay_fresh > audit.log 2>&1 &` for the sign-flip audit and replay check. The first pilot's exact source and metadata are on [r018-matrix-pilot](https://github.com/jutaipal/self-abstracting-networks/tree/r018-matrix-pilot/workstreams/self_abstracting/experiments/r018). The final branch adds optional two-axis models. [Four tests](test_matrix.py) check dual scores, orthogonality, exact reconstruction, self-exclusion, replay and full-model directional derivatives by complex step vs finite differences. An independent replay of competing seed 18100 matched 43 numerical arrays and every metric except timing. The NumPy implementation was exercised here. Optional [PyTorch gradcheck](check_torch.py) is supplied for an environment with PyTorch. That backend was not tested here.

### Larger workstation sweep

From an existing clone, use a separate working tree to leave local changes alone.

```bash
nohup bash -eu -c '
  git fetch origin refs/heads/r018-residual-abstraction
  git worktree add --detach ../r018-work FETCH_HEAD
  cd ../r018-work/workstreams/self_abstracting/experiments/r018
  bash workstation.sh
' > r018.log 2>&1 &
tail -f r018.log
```

The [workstation wrapper](workstation.sh) uses seeds 18200–18327 with n = 256, 512, 1024 per discovery and confirmation sample. This is a proposed sample-efficiency check, not a completed experiment. Keep the primary comparison on competing profiles vs the one-pass two-axis model and rank-two regression. Treat weak recovery, total recovery and risk separately. A single excluded smoke seed 17995 exercised every size, case, replay and resume. All five tables matched byte for byte after resume. To resume enter the new experiment directory and run `nohup bash workstation.sh > resume.log 2>&1 &`. Use the same environment and parameters. The default output is `r018_workstation/`. A changed source or configuration requires a different OUT directory.

The runner commits each completed seed/size/case to an atomic NPZ checkpoint, recording conditional scores, labels, coefficients, gates, axes, CV losses, shortlists, confirmation statistics and calls. The repository stores the raw per-fit tables and deterministic generation code. Regenerate the full NPZ arrays locally. The timing proxy covers standalone discovery fit including geometry, tuning and ranking, excluding simulation, confirmation, test prediction and I/O. The exploratory joint target is ≥2 confirmed weak, zero false calls and excess MSE ≤.035. On fresh competing profiles revised two-axis met it in 6/24, one-pass two-axis 5/24, other models 0/24. Mean fit times were 12.0 ms and 10.3 ms respectively here. No hardware speed claim. Cost rows report cumulative fit time at the first successful size or the final attempted size if unsolved. Null cases cannot meet this target. Sizes are paired by seed, not strictly nested samples.

## Numerical record

| Run | Per-fit data | Means | Paired estimates and SE | Joint target | Sign flips | Configuration |
|---|---|---|---|---|---|---|
| Initial | [640 rows](pilot/raw.tsv) | [Means](pilot/summary.tsv) | [Revised minus comparator](pilot/paired.tsv) | [Cost](pilot/cost.tsv) | [Audit](pilot/null_signs.tsv) | [Versions](pilot/parameters.json) |
| Fresh | [1,320 rows](fresh/raw.tsv) | [Means](fresh/summary.tsv) | [Revised two-axis minus comparator](fresh/paired.tsv) | [Cost](fresh/cost.tsv) | [Audit](fresh/null_signs.tsv) | [Versions](fresh/parameters.json) |

`screen` counts shortlisted weak mechanisms. `expected` integrates confirmation noise conditional on discovery and confirmation design. `risk` uses the noiseless independent target, `mse` includes noise. `alignment` is descriptive only for planted common directions. −1 marks unused alignment or tuning. `row_eb` is a fixed-prior Gaussian mixture shrinker, with no prior fitting. Its radial monotonicity preserves rankings and directions, explaining identical discovery counts to unshrunk OLS. The candidate set contains all true interactions in advance. Recovery of these terms tests conditional sensitivity, not de novo construction of epistasis.
