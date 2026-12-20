# Let the connections move

20 December 2026 · [Matrix update](routing.py) · [Protocol](ROUTING_PROTOCOL.md) · [Simulation](routing_testbed.py) · [Seed results](routing_run.tsv) · [Weights](local_weights.tsv)

Keep a collection of local detectors available to several parent features.
Learn how their responses are combined. Applying the nonlinearity before
combination preserves distinctions that would disappear at a mean location.

![Detector assignments across four synthetic tasks](routes.svg)

The vertical axis is the fraction of each parent's outgoing weight received
by each detector, normalised per seed and averaged over 30 seeds. Initial
centres are 0 and 1.2. Normalisation hides the 12 to 1 absolute strength
ratio. Panels show different tasks at 1,200 updates, not a time sequence.
[Editable figure](routes.svg) · [Plot code](plot_routes.py).

## A recurrent matrix update

H is the sample by detector response matrix, B is the supplied parent by
output profile matrix and Y contains target outputs. P has a row per
detector and a column per parent. Predict Y with H P B. Each column can
assign weight to several detectors. Each row can carry several parent
profiles. The output contribution of a shared detector is computed once
using the corresponding row of P B. Splitting here gives children the
same parent output profile. Sharing a detector does not irrevocably fuse
the parent identities.

For n examples form three matrices once.

    C = Hᵀ Y Bᵀ / n        G = Hᵀ H / n        K = B Bᵀ

Given a binary local connectivity mask M and cost Λ, start P and V at zero.

    P_next = M ⊙ ReLU(V + η (C − G V K − Λ))
    V_next = P_next + t/(t+3) (P_next − P)       t = 0, 1, …

The key equality is C − G V K = Hᵀ (Y − H V B) Bᵀ / n. An already
explained strong response cancels from the next drive even when it
dominates the raw similarity. Competitors interact in proportion to both
response overlap G and profile overlap K. Negative correlations can
facilitate rather than inhibit. Unlike a softmax, a column can be zero.
There is no mandatory one-to-one matching or fixed allocation of mass.

This is accelerated projected proximal gradient for the convex objective

    ||Y − H P B||²_F / (2n) + sum(Λ ⊙ P), with P ≥ 0 and P = M ⊙ P.

The Hessian in column order is K ⊗ G. The product of the maximum absolute
row sums of K and G bounds its spectral norm. Use its reciprocal as η.
The repeated step requires two matrix products, additions, scaling, a mask
and rectification. These pointwise operations are essential. Any composition
of fixed linear maps alone would remain linear. There is no eigensolver,
explicit split/merge search or backpropagation through the iterations in
this prototype. Training uses labels. Inference only needs H and P B.

The mathematical building blocks are established. Compare
[competitive sparse coding](https://pubmed.ncbi.nlm.nih.gov/18439138/),
[Slot Attention](https://arxiv.org/abs/2006.15055) and
[doubly stochastic attention](https://proceedings.mlr.press/v151/sander22a.html).
The research question is whether residual competition over reversible
local connections preserves weak signals during revision of imperfect priors.

## What the tests establish

30 paired seeds 961–990, 512 fitting and 512 test rows per seed. The same
draws are reused across cases. Inputs are uniform on [−4,5]. Noise SD
is .08 per output. The 27 candidates are unit-width Gaussians with
centres spaced by .2. Each parent has radius 1.0 and the cost is .00025.
The two unit output signatures have cosine .8 unless varied explicitly.
No unique detector count is inferred. Total MSE is against clean outputs.
Weak MSE measures the weak parent's reconstructed scalar response alone.

The sum of the 12 and 1 amplitude Gaussians separated by 1.2 truly has
one peak. Its log curvature is −1 plus the posterior variance of the
two centres, at most −1 + 1.2²/4 = −.64. The same argument holds for
the first output. The second output in the default experiment provides
additional information about the weak source. This is a favourable
controlled example.

| Test | Initial locations only | Single best local match | Global routing | Local routing | Local then average locations |
|---|---:|---:|---:|---:|---:|
| Shoulder, correct prior | .00001 | .03805 | .00027 | .00026 | .00016 |
| Move both by .2 | .17988 | .05078 | .00027 | .00027 | .00016 |
| Split the strong parent | .47279 | .17400 | .00009 | .00009 | .07061 |
| Both use .6 | 1.27378 | .00001 | .00019 | .00018 | .00002 |
| Split between grid points | .35555 | .13801 | .00009 | .00009 | .04693 |

The single-match control chooses each parent's largest normalised raw
correlation before amplitude fitting. The collapsed control averages each
local distribution into one location and refits amplitudes. These values
are mean test MSE. Global routing nearly ties local routing here. The
results offer no general superiority claim for the mask. Correct frozen
locations and single matches can win when their assumptions hold.

- In the shoulder case the single-match weak location was .2 in every
  trial. The local weak maximum was at least .8 in 30/30. Mean recovered
  weak mass was .987 for a true value of 1. Weak MSE fell from .08077 to
  .00057. In the displaced case the local weighted average positions were
  .203 and 1.351 for true .2 and 1.4.
- When the strong feature occupied −.6 and .4, its two flanks had more
  weight than its central valley in 30/30. The estimated lobes were broad.
  When the two true components shared .6, both parents had the same top
  detector in 30/30. These are descriptive post hoc diagnostics.
- [Depth sweep](depth.tsv) on the same seeds. The split score requires
  the maxima at locations ≤ −.4 and ≥ .2 both to exceed the weight at zero
  and .05. Zero of 30 met this at 512 steps, all 30 at 1,200 and 4,800.
  At 512 steps test MSE was already .000205. Training is iterative and
  the study has no compute-matched attention comparison.
- With equal profiles, redistributing weight between the two parents
  on a shared detector can leave every prediction unchanged. Local total
  MSE was .00009 but weak MSE was .87818. With a .05 radian error in the
  dominant signature weak MSE reached .09482. With no weak effect the
  weak mass averaged .00535. Permuted training rows gave MSE 6.077
  and nonzero assignments. Weights alone provide no statistical test.

## Can a local group move together?

[Motion calculation](moving.py) · [Fresh results](moving_run.tsv)

For each parent calculate mass and the first moment of detector offset.
Multiply both by a neighbourhood adjacency matrix and divide pooled
moment by pooled mass. This gives a common displacement. Charge .00025
times one plus four times distance to the translated anchor and fit
again. With two parents the neighbourhood includes both. The static
control uses zero displacement. Seeds 1001–1030 are independent of
the pilot. This extension costs an extra fit.

For shared motion by .2, moving costs improved weak MSE from .00058
(static cost) to .00006. For an actual split, uniform cost performed
better on total error. When identical signatures moved by .6 together,
the moving prior still misassigned mean weak mass 5.30 versus truth 1.
When only the weak component moved strongly inward, the moving prior
suppressed it to .009. A prior selects an allocation where the data
cannot determine it. Do not treat a selected allocation as ground truth.

## What we tried first

[Directional rule](shoulder.py) · [Mixture trial](bumps_run.tsv) · [Previous score benchmark](scores_run.tsv)

A matrix of similarities to fixed anchors can keep half the original
squared distance advantage over rivals. In the 2D mixture, a common
perpendicular shift gave MSE .00024 versus .72836 with a radius limit.
Moving along the line between the anchors gave weak MSE 5.47 versus
.023 for free fitting. With an omitted strong component, preventing
crossings still gave weak MSE .422 versus weak power .074. In the earlier
nonlinear score benchmark, the directional rule with expansion lost to
fixed-angle expansion on the dominant variant (.02346 versus .00961).
These failures motivated keeping multiple locations available.

## Reproduce

Run the following from this directory. The scripts create new files
exclusively, so use a fresh output directory. NumPy is sufficient for
tests and experiments. Only the optional SVG uses Matplotlib.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -v
src="$PWD"
mkdir run_local
cd run_local
python "$src/routing_testbed.py"
python "$src/routing_depth.py"
python "$src/moving_testbed.py"
python "$src/shoulder_bumps.py"
python "$src/shoulder_scores.py"
python "$src/shoulder_summary.py" routing_run.tsv moving_run.tsv bumps_run.tsv scores_run.tsv
```

In the saved summaries, an argmax for an entirely zero column returns
the first grid index. Ignore those locations and inspect mass instead.
All 14 tests passed and the primary per-seed results and weights
reproduced byte for byte on the same CPU environment.

The next test should withhold the true profiles and infer them from
separate observations. The present layer revises mixtures over supplied
detectors. No evidence here establishes de novo feature generation,
biological plausibility, or transfer to measured expression.
