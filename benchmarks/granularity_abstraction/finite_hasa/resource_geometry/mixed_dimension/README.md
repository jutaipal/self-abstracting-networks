# Local dimension when several objects share a space

**Exploratory SAN benchmark · 31 December 2026**  
[Parent geometry note](../README.md) · [Summary](summary.txt) · [Raw estimates](raw.tsv) · [Fresh neighbourhood test](neighbours.txt) · [Raw follow-up](neighbours.tsv)

**Recommendation.** Keep the polygon as a diagnostic of how covering cost grows with sample size. For SAN, estimate local geometry at several scales and keep competing assignments of points to objects. A small estimate is insufficient reason to prune a direction. A point from a sparse high-dimensional population may be surrounded almost entirely by a denser low-dimensional population.

**Follow-up.** [Reversible spectral extraction and block membership](residual_pilot/README.md) tests the nested case, disjoint objects and equal-covariance controls using Autoseed and Layer Cake ablations.

## What worked and what failed

We tested whether polygon length could replace other estimators in a mixture of objects with latent dimensions 2, 8 and 32 in 1,024 measured coordinates. The anticipated difficulty was fitting a slope close to one. A larger problem in this construction was deciding which points belonged together.

| Method on 96 points | Separated, target 2 | Target 8 | Target 32 | Nested, target 32 |
|---|---:|---:|---:|---:|
| Short polygon | 2.03 | 7.15 | 21.19 | 3.41 |
| Minimum spanning tree | 2.16 | 9.05 | 49.93 | 4.01 |
| SAN TwoNN | 1.93 | 6.98 | 18.63 | 2.13 |
| Neighbour likelihood, k = 16 | 1.88 | 6.30 | 15.39 | 2.11 |
| PCA retaining 95% variance | 2 | 8 | 27 | 7 |
| Disjoint chord angles | 1.99 | 8.00 | 32.35 | 3.02 |

Entries are medians over 12 anchors per object in each of eight clouds. Neighbours were selected without labels. **These are different estimands.** We score each as a proxy for the dimension used to generate the anchor. A mixture itself has no single target. The separated cloud pooled into one estimate gave 3.74 for the polygon and 3.05 for TwoNN. Neither describes all three objects.

- **Useful but unstable.** On the separated 32-dimensional component, the polygon beat TwoNN on the median estimate here. Across all three separated objects, 63.2% of polygon estimates and 63.9% of TwoNN estimates were within 25% of target. PCA and chords both reached 100%. The latter two benefited from a deliberately favourable geometry. At 48 points their rates were 75.3% and 100%. The 25% band is a descriptive tolerance, not a statistical test.
- **Weak directions.** Shrinking all but the first two axes to 15% of their standard deviation left the dimension at 32. The chord estimate dropped to 6.36, polygon to 9.35, TwoNN to 14.87 and PCA to 22. With additive noise, the two-dimensional target instead gave 3.09, 4.45, 18.52 and 32 respectively. Never equate weak variance with irrelevance to the task.
- **Wrong neighbours.** With known membership and all 128 samples, the nested 32-dimensional object gave 32.11 by chords and 26.71 by polygon. With ordinary 96-point windows, 96.15% of the points on average belonged to other objects. The separated versus nested comparison in the table holds window size and latent draws fixed, isolating neighbourhood selection more cleanly than the comparison to known membership.
- **Simple negative control.** In a single 8-dimensional population with arbitrary group labels the chord median was 7.97 and the polygon median 6.97. This checks one control distribution. It does not validate a test for the existence or number of objects.

### Fresh follow-up after seeing the failure

Keep the chord estimator fixed. For each pair rank the points by the worse of their two directed neighbour ranks, breaking ties by distance. Compare with ordinary distance on eight new seeds. The budget here fixes the number of neighbours, not compute. Reciprocal ranking needs access to both neighbourhoods.

| Nested target 32 | Other points by distance | Other points by reciprocal rank | Median by distance | Median by reciprocal rank |
|---|---:|---:|---:|---:|
| 48 points | 96.0% | 67.1% | 2.79 | 10.36 |
| 96 points | 96.1% | 76.3% | 3.01 | 7.53 |

The 32-dimensional median improved in all eight seeds at both scales. At 96 points, **zero** of the 96 high-dimensional anchors landed within 25% of truth under either rule. The fraction within tolerance for the 2-dimensional group fell from 97.9% to 77.1%. Better selection helped the minority while hurting another group. [All conditions](neighbours.txt) include noisy nesting, separation and a homogeneous control. Overlapping windows are dependent. The independent unit is a cloud, not an anchor.

## What the polygon measures

The [parent note](../README.md) derives the perimeter heuristic and a separate finite bound on the number of representative decisions along a tour. Keep the bound even if the heuristic fails. A short all-points polygon of length $L_n$ suggests a dimension $d=1/(1-\alpha)$ from a log-length slope $\alpha$ under suitable sampling assumptions. The derivative is $d^2$. At 32 dimensions, changing the slope from 0.96875 to 0.97875 changes the inferred dimension from 32 to 47.1. A large ambient space alone does not cause this instability. High intrinsic dimension does.

Even ideal lengths can give the wrong answer to the question "how many dimensions does each object have?" Suppose separated objects with fixed proportions have within-object lengths $L_j(n)=c_j n^{1-1/d_j}$. Joining their tours gives a feasible tour with a bounded cost for the bridges in a bounded space. In the illustrative additive model $L=C+\sum_j L_j$ with constant $C\ge0$,

$$
1-\frac{d\log L}{d\log n}=\frac{C+\sum_j L_j/d_j}{C+\sum_j L_j}.
$$

Without bridges this describes a length-weighted harmonic mean. At finite counts, the mixture weights and bridges matter. This is a calculation for the additive model, not an equality for a general optimal tour. One slope cannot recover the list of dimensions.

### An alternative using the directions of edges

Shuffle the points, then take **disjoint** successive pairs. For each pair form its unit difference vector $u_i$. These are alternate edges of a random polygon, not consecutive edges of the optimized tour. In Euclidean space one can also obtain the dot product of two unnormalised edges $b-a$ and $d-c$ from the four squared distances

$$
2(b-a)\cdot(d-c)=\|b-c\|^2+\|a-d\|^2-\|b-d\|^2-\|a-c\|^2.
$$

For $m$ independent, identically distributed unit directions, define

$$
H=\binom{m}{2}^{-1}\sum_{i<j}(u_i^\top u_j)^2,\qquad M=\mathbb E(uu^\top).
$$

Independence and the trace identity give $\mathbb E H=\operatorname{tr}(M^2)$. Since $\operatorname{tr} M=1$, its reciprocal is the participation ratio of the **directional** second moment. Cauchy-Schwarz bounds it above by the rank of $M$, with equality only when the nonzero eigenvalues are equal. The plug-in estimate $1/H$ need not be unbiased or satisfy that population bound.

**Finite precision under spherical symmetry.** IID points drawn from a spherically symmetric distribution on a flat $d$-dimensional subspace with no ties give independent uniform chord directions on its unit sphere. Hence $\mathbb E H=1/d$. The conditional expectation of each squared cosine given one endpoint direction is still $1/d$. Two distinct summands sharing a direction therefore have zero covariance. By rotational invariance the fourth moment of a cosine is $3/[d(d+2)]$. To see this, write $a=\mathbb E u_1^4$ and $b=\mathbb E u_1^2u_2^2$. Rotating the first coordinate to $(u_1+u_2)/\sqrt2$ gives $a=3b$, and expanding $\|u\|^4$ gives $da+d(d-1)b=1$ for $d\ge2$. The case $d=1$ is immediate. Thus

$$
\operatorname{Var}(dH)=\frac{2(d-1)}{(d+2)\binom{m}{2}}.
$$

With 96 points ($m=48$) the relative standard deviation of **inverse dimension** is at most 4.22% under those assumptions. [512 independent simulated sets per dimension](moments.txt) at $d=2,8,32,128$ check the moments. This is neither a confidence interval for $1/H$ nor a guarantee for selected neighbours. Fitting a shortest tour, selecting overlapping windows or sharing endpoints changes the sampling law.

The connection to [angle-based intrinsic dimensionality](https://arxiv.org/abs/2006.12880) is close. The construction tested here uses disjoint chords instead of vectors from a common centre. No claim of novelty. The distinction between effective directions and intrinsic dimension matters. Uniform data on a sphere of intrinsic dimension $d$ have isotropic chords in $d+1$ dimensions. A very thin ellipsoid has all its dimensions but few strong directions. Mixing components, anisotropy, curvature and measurement noise all change $M$. The Euclidean proof does not extend automatically to SAN's action-advantage pseudometric.

## Experimental design

- [mixed.py](mixed.py) uses NumPy seeds 70101–70108. Each cloud has 384, 192 and 128 independent points in orthogonally embedded subspaces spanned by the first 2, 8 and 32 columns of the same random orthonormal frame. Isotropic Gaussian coordinates have expected squared radius 1. Centres are shifted by 5 along distinct extra axes. `reverse` reverses the group sizes. `nested` removes the shifts so the subspaces nest. Other cases keep the shifts unless specified.
- `thin` changes relative axis scales as above and renormalizes total variance. `sphere` normalizes a Gaussian in one extra intrinsic coordinate to unit length. `noise` adds independent Gaussian noise with RMS norm 0.15 in 1,024 coordinates. Its support is full-dimensional, and the evaluation target is explicitly the **pre-noise** dimension. `null` replaces all groups with one common unshifted 8-dimensional Gaussian. [neighbours.py](neighbours.py) uses seeds 70301–70308, including a version of nested with the same noise level.
- Fit on the full mixture, each known object separately, or windows of 48 and 96 nearest points including the anchor. The first 12 IID rows per group give equally weighted evaluation cohorts. Membership is used to generate and score the data, construct the known-object comparison and balance anchor counts. It is unavailable to the local estimators. No supervised training or test-set fitting. The follow-up is exploratory, chosen after the first results.
- Shuffle each fixed window once for all estimators. For polygon and MST fit log length against log count at nested prefixes of 1/8, 1/4, 1/2 and all points, retaining counts of at least 12. Growing a nearest-neighbour radius while estimating this slope would also change the sampling region. The [parent pilot](../pilot.py) constructs a tree preorder tour with two 2-opt sweeps. Finite search error is possible. Slopes outside $[0,1)$ count as infinite errors. Raw slopes remain available.
- TwoNN uses the exact distance-ratio and trimmed fitting functions from [SAN 6f0118bf](https://github.com/jutaipal/self-abstracting-networks/blob/6f0118bfa752ffbda6957c86f52aaa635c2d7545/san/hasa/intrinsic_dimension.py), source hash checked. This tests its TwoNN component only. The full session, correlation-integral crossover detector and algebraic estimator were not evaluated. See [Facco et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610237/).
- The [nearest-neighbour likelihood](https://papers.nips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html) baseline divides 15 by the window mean of $\sum_{j=1}^{15}\log(r_{16}/r_j)$, excluding self. PCA counts the smallest number of eigenvalues explaining 95% of centred sample variance, capped by sample rank. The chord method pairs points once after shuffling. For the mixed pool, a zero in the raw target column means undefined. The other-object fraction includes the anchor in its denominator.
- [Summary](summary.txt) reports the median of individual estimates, median absolute relative error, share within 25% and invalid counts. In the null case cross-label fractions refer only to arbitrary labels. The examples are synthetic and small. No benchmark on real representations, downstream prediction, automatic segmentation, exact TSP or optimized large-scale runtime is implied.

## Next discriminating experiment for SAN

**Goal.** Distinguish the dimension of an object, the number of strong directions at a scale and the distinctions needed to choose an action at a budget. Track estimates by location, radius and candidate membership. Keep uncertainty and competing hypotheses visible.

**Where this stops.** The benchmark diagnoses a neighbourhood failure. It does not infer the correct partition. Even a perfect estimate of the geometry of a contaminated sample may answer the wrong question.

**Clue.** The objects can share coordinates and centres. A single threshold on local density or effective rank can discard an entire sparse component. Look for coherent deviations from the common subspace in the residuals.

**Candidate approach.** Compare [Hidalgo](https://pmc.ncbi.nlm.nih.gov/articles/PMC7536196/) with a [mixture of probabilistic PCA models](https://www.microsoft.com/en-us/research/publication/mixtures-of-probabilistic-principal-component-analyzers/) allowing different ranks and noise levels. Infer soft membership jointly with local geometry. Retain a residual branch for poorly explained points. Avoid imposing a single best assignment at an intersection. These are proposals, not tested arms.

**Smallest discriminating experiment.** On fresh clouds hide labels and the number of objects. Include one homogeneous control, intersecting objects of equal dimension and one weak axis that alone changes the best action. Sweep prevalence independently of dimension. Fit on training clouds, choose rank and scale using validation data and score new points on untouched clouds. Compare with ordinary and reciprocal neighbours and the oracle. Report per-object recovery, spurious splits, abstentions and rare-case decision regret at equal search cost. A cleaner dimension estimate is useful to SAN only if the resulting decisions improve.

## Reproduce

Run from this directory in a checkout containing the pinned SAN commit. If necessary fetch that revision first. Recorded with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The existing C kernel and Python tour code are in the parent directory. One complete comparison and follow-up were run. The moment check and selected first-seed cases were repeated exactly. Floating point tie-breaking may vary by platform.

```bash
nohup bash -euo pipefail -c '
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
here=$PWD
work=$(mktemp -d)
echo "$work"
git show 6f0118bfa752ffbda6957c86f52aaa635c2d7545:san/hasa/intrinsic_dimension.py > "$work/intrinsic_dimension.py"
cc -Wall -Wextra -O3 -std=c99 -shared -fPIC ../tour.c -o "$work/tour.so"
cd "$work"
python3 "$here/mixed.py" ./tour.so intrinsic_dimension.py > summary.txt
python3 "$here/neighbours.py" ./tour.so > neighbours.txt
python3 "$here/check_chords.py" > moments.txt
for f in raw.tsv summary.txt neighbours.tsv neighbours.txt moments.txt
do
  cmp "$here/$f" "$f"
done
' > replay.log 2>&1
```
