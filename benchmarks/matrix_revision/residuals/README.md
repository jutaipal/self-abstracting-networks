# Orthogonal residuals and reversible feature changes

**Keep the ungated fit and express each possible merge as a subspace
of that fit.** One matrix per candidate residual is unnecessary. Once
the input bank is orthogonalised, all decisions about what to merge
can be evaluated in the small coefficient space.

[Matrix identities and proofs](ALGEBRA.md) · [Conditional evidence](DUAL.md) · [Whole branches and overlapping merges](GROUPS.md) · [PyTorch](matrices.py) · [Group operations](groups.py) · [Tests](test_matrices.py)

## The three matrices

For centred inputs X, obtain a change of basis T with Q=XT, QᵀQ=I
using the parallel triangular recurrence. Put C=QᵀY. For a set J
of original columns, U is the orthonormalisation of the columns
Tᵀ[:,J]. The following expressions work for a single feature, a
subtree or an arbitrary set spanning multiple abstraction levels.

    E = Y − QC
    residual after dropping J and refitting = E + Q U Uᵀ C
    loss of explanatory power = ||Uᵀ C||²
    prediction at retention s = Q [C − (1−s) U Uᵀ C]

Thus even a feature downweighted to zero in prediction can be evaluated
for re-entry. Conditional training loss and independent predictive value
are different questions. For simultaneous overlapping merges, use the
joint positive-definite update in [GROUPS](GROUPS.md). Its implementation
uses matrix products, masks and scalar functions. It preserves the
original C for revision. The overlapping update has algebra and gradient
tests only. The numerical benchmark below assesses individual contrasts.

To fragment a feature h propose h₊ and h₋ equal to h times
(1 ± tanh(ZW))/2. Store their sum h and difference d. Both children
are recoverable. The split direction W can be learned by optimising the
ungated residual signal. Continuous retention acts on fixed candidate
slots. Exact discrete rank changes cannot be differentiable everywhere.
For dependent inputs use the lifted basis and note that orthogonality
then holds in the augmented space. The unlifted implementation assumes
independent columns. No algorithm can attribute identical effects uniquely.

## Fresh three-level experiment

[Protocol](PROTOCOL.md) · [Development and frozen extension](DEV.md) · [All 2,592 fits](fresh/results.zip) · [Means](fresh/means.tsv) · [Paired differences](fresh/paired.tsv)

Three correlated supplied roots with coefficients 120, −15 and 4 feed
21 potential contrasts across three levels. The independent context
inputs determine smooth binary splits. The original deep features have
unit coefficients. In the harder primary case they have magnitude .3,
so the largest root to detail coefficient ratio is **400:1**. These are
new synthetic splits. They do not reproduce the earlier fog geometry.
Training sizes are nested, evaluation uses 1,024 new rows and independently
replaced context values. Private recovery requires squared response error
under half the corresponding true effect power. Net skill charges
squared error on all affected context replacements and false response
power on all unaffected ones. The 24 seeds 9301–9324 are paired across
conditions. Results are means.

| n | Method | Clean MSE ↓ | Net skill ↑ | Recovered of 3 ↑ |
|---:|---|---:|---:|---:|
| 1024 | All ancestors must approve | .013547 | .001 | 0.00 |
| 1024 | All contrasts, least squares | .002505 | .855 | 3.00 |
| 1024 | Ridge with training GCV | .002542 | .850 | 3.00 |
| 1024 | Root-residualised raw gate | .000813 | .969 | 3.00 |
| 1024 | Ordered orthogonal gate | .001043 | .953 | 3.00 |
| 1024 | Conditional gate | .000805 | .970 | 3.00 |
| 1024 | Conditional gate with joint refit | .000791 | .971 | 3.00 |
| 256 | All contrasts, least squares | .012053 | .311 | 2.88 |
| 256 | Ridge with training GCV | .010398 | .434 | 2.58 |
| 256 | Root-residualised raw gate | .007379 | .609 | 1.96 |
| 256 | Conditional gate with joint refit | .007715 | .582 | 1.79 |

**Interpretation.** A gate requiring approval at every ancestor can
erase a predictive deep feature. At n=1024 dual_joint beat ridge on
both net and clean MSE in 24/24 seeds, but did not recover more features.
The net gain over the simpler raw gate was .00167 (paired bootstrap
95% interval −.00105 to .00445). At n=256 there was a real tradeoff
between the number of recovered mechanisms and false response power.
At unit effects and n=1024, dual_joint had lower clean MSE than ridge
for deep (.00123 vs .00250) but higher MSE for shallow (.00447 vs
.00244). Neither depth nor regularisation is uniformly beneficial.

In the weak case at n=1024, dual_joint decoy MSE was 8.23e−6 vs
1.87e−4 for ridge and 6.81e−6 for raw_gate. Its mean fit time was 14.2 ms
vs 2.4 ms for ridge in this environment. Null detail decoy MSE was
1.00e−5. Mean whole-label-permutation R² was −.0169 with large false
responses. Matrix multiplication alone gave no speed advantage.
The maximum m−1 unrolled rounds are a correctness reference. This dense
form is expensive for wide banks. The model uses a given hierarchy.
It does not identify the correct hierarchy from raw data.

## Learning a previously unknown split

[Design](LEARN.md) · [Code](learn.py) · [64 raw results](learn.tsv).
Across 16 seeds, one unknown six-dimensional split direction behind a
120-fold stronger parent was trained for 20 gradient steps. Mean absolute
directional cosine improved .344 → .994. Held-out intervention skill
improved .170 → .984, and clean MSE .3364 → .00723. Under label
permutation the cosine stayed .344, mean test R² was .00295 and
intervention skill deteriorated from −11.2 to −40.9. Large false effects
and unstable gradients under this stress test are unresolved. This is
a well-specified single split. Learning a multi-level hierarchy and
improving sequence-to-expression accuracy remain open.

## Reproduction

Use Python 3.10+, NumPy and PyTorch (tested with 2.6.0 CPU and float64).
From this directory, run in a separate output folder to preserve the
committed results. Each command is a foreground step inside one nohup
shell. The pilot saves raw per-seed progress, then produces a ZIP.

```bash
nohup bash -euc '
  src="$PWD"
  python -m unittest -v test_matrices
  dest=$(mktemp -d)
  echo "$dest"
  cd "$dest"
  python -u "$src/pilot.py" fresh
  python "$src/summary.py" fresh
  python "$src/learn.py"
' > "$HOME/matrix-residuals.log" 2>&1 &
```

The full-rank calculation, positive lift, prefix predictions, raw-column
and group deletions, overlap order, replay, held-out mapping and
gradients are covered by 11 tests. Literal dense solvers are used for
test references and the conventional ridge baseline. The proposed model
uses no explicit solver. Model fitting never accesses held-out labels.
