# Which earlier directions does an object actually use?

**Exploratory SAN experiment · 31 December 2026**  
[Previous local failure](../README.md) · [Graph programming direction](../../../../GRAPH_PROGRAM_SYNTHESIS.md) · [Checks](checks.txt)

**Result.** A shared basis with reversible projection recovered all three dimensions on the clean nested construction. A simple spectral gap rule also worked there. When the objects occupied disjoint subspaces, assigning each object all earlier directions failed. Allowing it to use selected blocks helped. The data do not establish a need for a learned director or even the extra regression stage in this setting.

## Evidence in order of discovery

The unit of replication is an independently generated cloud, with 8 seeds per stage. Within each cloud, fit on 448 unlabelled rows, use another 256 for model selection, then score 64 independent test rows per latent dimension. The test distribution is balanced to expose minority failures. All splits share the same underlying subspaces within a seed. This measures new points on those objects, not zero-shot prediction for unseen objects. The experimental design changed between stages. Only compare arms on the same seeds.

1. [Initial attempt](blocks/summary.txt), seeds 81001–81008. Four small training spectra and two validation spectra were used to look for replicated peaks in log eigenvalue gaps. The combined estimator got **16.7%** exact on the nested case, including **53.8%** abstentions. A 112-row block contains about 20 samples from the largest subspace on average. Those rows cannot span 24 extra dimensions if fewer than 24 are present. The endpoint varied across blocks. This is one plausible contributor, not an isolated causal explanation.
2. [Pooled spectra](pooled/summary.txt), seeds 82001–82008. Pool within each split. Also change the regression target to the clipped log spectrum and use step functions in place of isolated pulses. Filter the peak dictionary at a 1.5-fold drop. The combined estimate reached **100% exact** for nested objects. A twofold drop alone tied it. The [local chord baseline](../README.md) was within 25% on only **11.1%** of test points here. A simple first prefix reaching 95% energy, with no rank selection, reached **93.8% within 25%** and **54.0% exact**. The shared basis accounts for much of the practical improvement.
3. [Revising membership](reuse/summary.txt), seeds 83001–83008. Keep proposed boundaries fixed. Test whether all previous blocks are needed by the validation group that stops at each boundary. The new rule rescued five of eight disjoint cases. In the three failures the middle boundary was absent. Adding Layer Cake to restricted peak selection changed **none of 168** per-seed, per-case, per-target prediction vectors for this rule. The simpler arm wins on parsimony.

| Fresh follow-up, balanced exact % | All earlier blocks | Selected blocks | Refit rank within group |
|---|---:|---:|---:|
| Nested | 100.0 | 100.0 | 95.8 |
| Disjoint except at the origin | 33.3 | 75.0 | 75.0 |
| Nested with prevalence reversed | 82.1 | 82.1 | 82.1 |
| Nested with additive noise | 82.3 | 82.3 | 0.0 |
| Nested with weak axes | 66.7 | 66.7 | 43.7 |
| Largest object at 3% prevalence | 66.7 | 66.7 | 66.7 |
| One 8-dimensional Gaussian | 100.0 | 100.0 | 100.0 |
| One Gaussian matching the mixture covariance | 100.0 | 100.0 | 100.0 |

These are the three `both+mix` readouts. Unresolved cases count as errors. On white noise in 1,024 coordinates all three abstained on every point given the 64-direction search limit. The 66.7% aggregates hide complete failure on one object. With weak axes the 8-dimensional group was missed. At 3% prevalence the 32-dimensional group had **zero exact recoveries**. There are only 13.44 such training rows in expectation. The measured residual span alone cannot supply all 24 additional directions. Estimating a missing rank from a distributional assumption is a different question from recovering its directions.

## Why the revision works in the ideal case

Suppose an orthogonal decomposition supplies blocks $B_i$ of widths $b_i$. Write a point as a sum of its projections plus an archived remainder. If an object fills exactly the direct sum of the blocks in $S$, its dimension is

$$
d(S)=\sum_{i\in S} b_i.
$$

This follows by concatenating the orthonormal bases. For a chain of nested objects the sets are prefixes. A general family of subsets is partially ordered by inclusion. On a successful run for disjoint objects the cumulative ranks were 2, 10, 42. The learned masks were 1, 01, 001, giving 2, 8, 32. For nested data they were 1, 11, 111 with cumulative ranks 2, 8, 32. See [validation rules](reuse/rules.tsv) for seed 83001. The identity requires complete active blocks. It does not show that arbitrary curved objects, partial overlaps or oblique subspaces have this representation.

The [first two stages](pilot_layers.py) verify that sequential projection, with saved coefficients, gives the same first accepted rank as the prefix calculation and reconstructs every test vector on reversal for the combined arm. A fixed orthogonal basis makes these algebraically equivalent. The [third stage](reuse.py) changes attribution after grouping and also tests a direct group refit. No iterative re-learning of the full basis, automatic discovery of arbitrary intersections or HASA training is claimed.

## Exact procedure

- Synthetic points have a known common origin in 1,024 coordinates and a random orthonormal frame. Isotropic Gaussian latent coefficients have expected squared radius one. Default dimensions 2, 8, 32 occur in proportions 6:3:2 in expectation. The fitting code receives no labels, dimensions or number of objects. The test generator uses labels only for construction and scoring. In the reverse case the proportions reverse. The rare case uses 66%, 31%, 3%. For thin objects all axes after the first two have 15% relative standard deviation and total variance is renormalized. Jitter adds Gaussian noise of RMS norm 0.15. We score latent pre-noise dimension. The disjoint objects occupy separate orthogonal blocks. See [generator](pilot_layers.py).
- The uncentred training Gram matrix supplies the basis. The first 64 ranks are eligible. Consecutive spectral drops use natural logs, floor eigenvalues at $10^{-10}$ times the largest and cap each drop at $\log 100$. Rank positions have their adjacent ranks as neighbours. `gap2` keeps drops of at least $\log 2$. `peaks` uses [Autoseed fixed_size_peaks](https://github.com/jutaipal/autoseed_graph/blob/6a458540f4c6008843e702109fddf10034f3fdcf/autoseed_graph/shoulders.py) with scores rounded to millionths and, after the initial attempt, the 1.5-fold minimum. Peak restriction and the lower threshold are distinct choices. In the pooled stage the 1.5-fold threshold alone gave identical cuts in 58/72 clouds. The comparison to `gap2` cannot isolate the effect of finding local maxima.
- `cake` uses all candidate ranks. `both` restricts them to peaks. The [actual Gaussian Layer Cake fitter](https://github.com/jutaipal/autoseed_graph/blob/6a458540f4c6008843e702109fddf10034f3fdcf/autoseed_graph/layer_cake.py) selects one feature per layer with independent validation spectra, up to 12 layers. Keep positive fitted coefficients. These are new uses of existing functions. The ordered spectrum entries are dependent. Its internal permutation screen is a search heuristic here, with no claim of calibrated significance. No ground-truth labels are regression targets.
- A row reaches a boundary when the prefix explains at least 95% of its squared norm. `+mix` retains an internal cut only if the validation fraction reaching it exceeds the mean over eight row-mixed controls by at least five percentage points. Keep the terminal proposal. Each control randomly permutes and signs validation rows, then mixes blocks of 16 by an orthogonal Hadamard transform. For orthogonal $Q$, $(QX)^T(QX)=X^TX$ exactly. IID zero-mean Gaussian rows preserve their joint law under this operation. A mixture need not. This checks for excess low-rank mass beyond covariance. On the matched Gaussian, `both` alone gave two or more different positive outputs in **8/8** pooled clouds, versus **0/8** after this check. Non-Gaussianity alone can also change the result. This is a diagnostic, not a validated test of object count.
- `reuse` groups validation rows by their first accepted boundary. Keep the last block. Keep an earlier block if its mean energy per axis reaches one tenth of the mean over the whole prefix. Store its mask and sum the selected widths. `refit` counts eigenvalues of the group's original Gram matrix exceeding $10^{-8}$ times its largest. Both fall back to the prefix with fewer than eight validation members. Neither changes test group selection. Validation data are used adaptively. Future confirmation requires independent draws and further geometries.
- Zero means unresolved. Score exact equality only for integer methods. Use the 25% band for comparison with continuous chord estimates. The chord baseline uses 96 nearest training points per test query and one random disjoint matching. No significance threshold controls exploration.

## Where to go next

**Goal.** Learn which blocks are shared and which are particular without losing the rarest component.  
**Where this stops.** Discovery fails when a spectral boundary is weak, when a rare component has too few independent rows or when two objects share a terminal boundary.  
**Clue.** In the disjoint failures, revising membership could only split 2 from 40. It could not create a missing split of 40 into 8 and 32.  
**Candidate change.** Reopen a block when its residual distribution disagrees with the row-mixed control. Compare recursive splitting against a mixture of local low-rank models. Keep the unsplit alternative. For a genuinely undersampled block, direct new measurements to unexplained examples.  
**Smallest discriminating test.** Hide two distinct groups of equal dimension, rotate part of one subspace into the other and vary the number of independent rare examples through the missing rank. Compare object membership, principal angles, pre-noise dimension and held-out decision loss. Give a director the same proposal budget as a simple fixed alternative before attributing gains to HASA.

## Reproduce

Run in this directory with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and a local checkout of [autoseed_graph at 6a458540](https://github.com/jutaipal/autoseed_graph/tree/6a458540f4c6008843e702109fddf10034f3fdcf). The script checks the two upstream source hashes, loads the regression module and extracts only the self-contained peak function. Pass the repository root as AS. Allow for floating-point differences on other builds.

```bash
export AS=/absolute/path/to/autoseed_graph
nohup bash -euo pipefail -c '
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
here=$PWD
work=$(mktemp -d)
echo "$work"
cd "$work"
mkdir blocks pooled reuse
(cd blocks && python3 "$here/pilot_layers.py" "$AS")
(cd pooled && python3 "$here/pilot_layers.py" "$AS" pooled)
(cd reuse && python3 "$here/reuse.py" "$AS" pooled)
for stage in blocks pooled reuse
do
  python3 "$here/score.py" "$stage" > "$stage/summary.txt"
  for f in "$stage"/*.tsv "$stage/summary.txt"
  do
    cmp "$here/$f" "$f"
  done
done
python3 "$here/checks.py" "$AS" pooled > checks.txt
cmp "$here/checks.txt" checks.txt
' > replay.log 2>&1
```

Each stage preserves the 64 individual estimates for every target, method and seed in order in `estimates.tsv`. Each `scores.tsv` has seed-specific scores and cuts. The first two stages include `profiles.tsv` with mean spectral drops and coverage. The third includes `rules.tsv` with validation counts, inferred masks and alternative ranks. Summary tables were regenerated from archived estimates. Selected cases reproduced on a second run. [Checks](checks.py) also replace test inputs to verify cut selection is unchanged.
