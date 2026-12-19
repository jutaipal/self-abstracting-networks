# Pool inputs with similar signed effects

**The useful operation was a thresholded comparison of rows.** Two inputs can share a computation even when their outputs overlap with other rules. On new seeds it worked better than the original cube, but failed when one input needed several rules.

## The edit

Let $W$ be a fitted layer and $s_i$ its per-row standard error. Keep entries exceeding $2s_i$ in absolute value for estimating cosine similarity $C$ between rows. Compare those profiles, including their sign, then average the original rows.

$$
A_{ik}=\operatorname{sgn}(C_{ik})\,\mathbf{1}\{|C_{ik}|\ge t\},\quad
A_{ii}=1,\quad P_{ik}=A_{ik}/\sum_l |A_{il}|,\quad H=PW.
$$

Zero small pooled entries below $z\sqrt{\sum_k P_{ik}^2 s_k^2}$, fit one scalar gain per row by projection of $W_i$ onto the resulting $H_i$, and restore individual weights where the discrepancy exceeds $4s_i$. The scale would be the standard error for fixed pooling with independent errors. The comparison reuses data, so it is a heuristic here. The test includes a fixed version with $t=.30$ and $z=3$.

[The implementation](pool.py) compiles equal and opposite pooled rows into one hidden unit per unique profile, one signed route per input and sparse residual connections. The compiler checks predictions on a full basis for every fit, which suffices for a linear layer. A ranked decomposition can still use fewer weights.

## Why a single comparison can suffice

Suppose $W_i=a_i v_{g(i)}$ for nonzero scalars and nonzero templates. Assume the estimated cosines differ from the clean cosines by at most $\epsilon$ entrywise, and the maximum absolute cosine across different templates is $\mu$. For $\mu+\epsilon<t<1-\epsilon$, the threshold recovers precisely the within-group pairs and their relative signs. Indeed the within-group absolute cosine is at least $1-\epsilon$, the others at most $\mu+\epsilon$. For a group of size $m$ with sign vector $q_i=\operatorname{sgn}(a_i)$, its block of $P$ is therefore $qq^\top/m$. This is an orthogonal projector. The clean pooled rows equal the same template times the mean absolute gain and the row sign. A scalar refit reconstructs every clean row exactly if pooled thresholding leaves the template intact. Outputs may overlap arbitrarily subject to the cosine gap.

With equal absolute gains and a fixed correct projector, independent noise variance falls from $s^2$ to $s^2/m$ per entry **before** refitting gains and exceptions. This oracle calculation does not guarantee the same reduction after adaptive selection. Exact groups correspond to a partition of particulars under a parent. Approximate neighbourhoods can overlap without forming a partial order.

## Fresh comparison

20 seeds per case, 8301–8320. Each cell gives mean clean MSE / percentage of rare effects recovered. [Full protocol and definitions](LAYER.md) · [Raw rows](pool.tsv).

| Case | Signed pooling | Signed nearest neighbours | Ordinary gated SVD | Normalised gated SVD |
|---|---:|---:|---:|---:|
| Separate outputs | .00266 / 82 | .00386 / 82 | .00593 / 50 | .00491 / 64 |
| Shared outputs | .00301 / 74 | .00404 / 79 | .00644 / 49 | .00652 / 45 |
| Random low-count inputs | .00195 / 100 | .00335 / 99 | .00629 / 96 | .00607 / 97 |
| Mixed inputs | .01517 / 71 | .01082 / 81 | .00789 / 80 | .00924 / 82 |
| Scrambled signs | .01675 / 39 | .01678 / 38 | .01810 / 39 | .01603 / 49 |

- Separate outputs gave 45.8% lower risk than normalised SVD, 20/20 wins. Shared outputs gave 53.3% lower risk than ordinary gated SVD, 20/20 wins (paired difference −.003432, SE .000174). With shared outputs the signed model used 20.05 profiles and 46.45 exceptions on average, about 2,741 stored real values versus 16,384 dense, excluding indices. Signed nearest neighbours recovered **more** rare effects there but required 112.8 profiles. Ordinary gated SVD used only about 1,743 values.
- On shared outputs the fixed rule gave .00322 / 78. Disallowing negative matches gave .00463 / 59. Removing gain refits gave .00390 / 75. Removing private corrections gave .01478 / 49 and increased private MSE from .090 to 3.355. Raw estimates recovered 79% but had .05517 risk, compared with .00301. Rare recovery alone does not measure suppression of spurious outputs.
- Randomly reassigning low counts across inputs breaks the association with small groups. Signed recovery was 99.52% by active entry, dominated by larger rules. In the mixed case we added a permuted copy of the shared signal to half of the rows. A row may then need several templates. Signed pooling lost to ordinary gated SVD on all 20 seeds. In the scrambled control the selected model kept 126.7 profiles on average and nearly tied entry thresholding (.01678). Forcing the fixed rule there was harmful (.02948).
- Development included an exploratory sweep on old seeds 8201–8205. Validation on each new seed selected $t$ in {.2, .25, .3, .35, .4, .5, .6, .8, 1.1} and $z$ in {2, 2.5, 3, 3.5, 4}. The nearest-neighbour comparison used the same gain, support, exception and pooling rules with 1, 2, 3, 4, 5, 8, 12, 16 or 24 neighbours including self. No group identities or ranks are passed to the estimator.
- The TSV column `gate` records the cosine threshold or neighbour count for pooling, the entry threshold for SVD and cube. `rank` denotes the number of stored profiles for pooling, retained rank for SVD and −1 when neither applies. `restored` counts private corrections.

Run `OPENBLAS_NUM_THREADS=1 python pool.py`. This is a structured linear denoising test. It supplies input identities, repeated measurements, and known noise scales. Similarity-based sharing has precedents in [parameter pruning](https://arxiv.org/abs/1507.06149) and [neuron merging](https://arxiv.org/abs/2010.13160). These data do not establish discovery of arbitrary features inside a nonlinear network.
