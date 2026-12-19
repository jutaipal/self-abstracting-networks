# Let an input use several shared rules

**The change that fixed mixed inputs was allowing combinations.** First compare signed rows as in [the pooling experiment](POOL.md). Use the resulting profiles as a basis for a subspace. Project every individual row of the original noisy layer onto that same subspace, so a particular input can now use several shared rules. This also gives a [precise connection to the Hasse diagram](THEORY.md#a-precise-sense-in-which-the-layers-can-encode-a-hasse-diagram).

## What changed in the estimate

Let $H$ contain the signed pooled profiles before adding exceptions, including the fitted gains. For the leading $r$ right singular vectors in the columns of $V_r$, form

$$
Q_r=V_r V_r^\top,\qquad G=WQ_r=(WV_r)V_r^\top.
$$

An input can use any linear combination of these $r$ profiles. If the clean rows lie in their span, the clean map is preserved exactly before thresholding. With a **fixed** rank-$r$ projector and independent equal-variance errors within row $i$, the expected squared noise norm drops from $d s_i^2$ to $r s_i^2$. In fact the covariance becomes $s_i^2 Q_r$ by idempotence. A projector selected from the noisy observations need not realise that bound.

Threshold $G_{ij}$ at $z s_i\sqrt{(Q_r)_{jj}}$ and restore the original estimate when its discrepancy exceeds $4s_i$. Thresholding can raise rank. The selected rank describes the intermediate representation. The final result can be stored sparsely. For mixed inputs the signed version averaged 8 intermediate directions and 4,632 nonzero final weights out of 16,384. This is a reduction in nonzero values, without accounting for addressing costs.

## Does the preliminary pooling matter?

20 new seeds, 8401–8420. Each cell gives clean MSE / rare-effect recovery in percent. The key comparison is between the two rightmost columns. Both use the same projection, threshold and residual algorithm.

| Condition | Single signed profile | Projection from gated weights, tuned | Projection from signed pools |
|---|---:|---:|---:|
| Separate outputs | .00292 / 78.6 | .00398 / 74.0 | **.00267 / 86.0** |
| Shared outputs | **.00308 / 77.4** | .00484 / 67.4 | .00341 / 83.8 |
| Random low-count inputs | **.00185 / 99.8** | .00398 / 97.3 | .00307 / 98.6 |
| Mixed inputs | .01443 / 75.8 | .00562 / 86.7 | **.00546 / 87.3** |
| Scrambled signs | .01699 / 39.9 | .01707 / 39.5 | .01707 / 39.5 |

- Signed pooling before projection reduced error by 32.8% for separate outputs and 29.5% for shared outputs, each on 20/20 seeds versus tuned gating. For shared outputs the paired difference was −.001427 (SE .000101). Rare recovery improved by 16.4 percentage points. The single-profile method still gave lower overall risk there.
- In the mixed case the signed projection cut error 62.2% versus single-profile pooling (20/20 wins). It beat projection from tuned gated weights by only 2.9% (15/20, mean difference −.000161, SE .000162). The evidence for extra benefit from signed pooling in this case is weak. Most of the gain came from allowing combinations and thresholding the result.
- Both projections chose the full-dimensional fallback in every scrambled run. Here the operation found no useful common subspace. Rare recovery is conditional on a truly active effect. As in [the first experiment](LAYER.md), spurious predictions are separately measured by null MSE and a magnitude threshold.
- A validation choice between the single and composed signed estimators gave .00268, .00301, .00185, .00546 and .01699 risk in table order. This comparison and the tuned control were added after inspecting the original projection results. They are exploratory.

## Controls and replication

[Code](compose.py) · [All 900 rows](compose.tsv). Run `OPENBLAS_NUM_THREADS=1 python compose.py` here. The same [generator, metrics and five conditions](POOL.md) were used. An exploratory comparison on 8301–8305 preceded this run. Parameters are selected using validation data only. The clean map is used only for scoring.

- `signed_span` uses a cosine threshold of .30, a pooled threshold of 3 and gain refitting to construct $H$. `gated_span` starts from weights retained above two standard errors. `self_only` uses three, equivalent to routing each input only to itself before the projection. `adaptive` searches over 0, 1.5, 2, 2.5, 3, 3.5 and 4 standard errors. This is the tuned comparison in the table.
- Projection ranks are 1–10, 12, 16, 24, 32, 48, 64 and the identity fallback. Candidate $z$ values are 0, 2, 2.5, 3, 3.5 and 4. `pooled_z` records this final threshold for projections. The two `_linear` controls skip this threshold but keep private corrections. `identity` skips projection. `single` repeats the earlier validation-tuned signed pool, coded with rank −1. `choice` selects the smaller validation error of `single` and `signed_span`.
- Paired SE is the sample standard deviation of differences divided by the square root of the number of seeds. These comparisons describe the specified simulations. Testing this operation on unknown internal units of a trained nonlinear model remains open.
