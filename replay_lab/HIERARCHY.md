# Can the network expose a rule and its exception without recurrent replay?

**Yes, on a controlled task.** A fourth-order statistic revealed binary factors distributed across neurons. Scoring a broad rule and an exception together recovered the hierarchy even when the strongest single rule pointed in the wrong direction. The strongest results require controlled changes of an irrelevant identity, or a special geometry that separates identities from signal. The same input geometry worked without the trained first layer. This is a way of extracting a compact alternative explanation of a network's responses. It does not prove that the original network had already implemented that explanation.

![Four recovered features, the two selected gates and the held-out predictions](https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/hierarchy.png)

In this example, a four-hidden-layer ReLU network memorised noisy labels. The replacement uses four threshold units and two conjunctions. In the recovered coordinate order, the parent requires bit 2 on and bit 4 off. The child also requires bit 1 on and bit 3 off. Both contributions apply to the child.

$$
\hat y=-0.309+2.031\,1_{\{*1*0\}}-2.764\,1_{\{1100\}}.
$$

On the first seed of the final comparison, 10281, test MSE fell from .813 to .00483. This illustrates a favourable case. The trained network saw one identity per state. The extractor also saw **two unlabelled identity changes per training state**. At prediction time the replacement uses the original input alone. [Runnable example](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/compile_rules.py) · [Saved circuit](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/example_circuit.npz) · [Plot](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/hierarchy_figure.py)

## What the earlier Hasse studies established

- The [binary weight transfer](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/archive/hasse_weight_transfer.py) used a factored upward sum over partial assignments. [All nine comparisons](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/archive/hasse_weight_transfer.tsv) matched flat scoring in test RMSE. The saved mean times were .0147 s versus .3634 s for that implementation.
- In the 90 small cases with an exact optimum under the rule cap, [Hasse jumps](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/archive/hasse_minima_jumps.tsv) reached it in 83 cases, matched random jumps in 84 and local descent in 61. Coordinated changes helped. The geometry alone had no demonstrated advantage over those random changes.
- On four [overlapping-context trials](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/archive/overlap_tensor_hasse.tsv) allowing overlapping groups reduced mean RMSE from .313 for the partition to .263. For fully shared contexts the partition was slightly better. A network may need several overlapping rules.

## What can be read from firing?

A binary incidence matrix $F$ has one row per example and one column per neuron. For two nonempty gates, $(F^T F)_{BA}/(F^T F)_{BB}$ measures how often A is present when B fires. If this is one and the reverse is smaller, B is a strict subset of A on these examples. Only immediate inclusions after collapsing ties are Hasse edges. A smaller support alone does not establish that an event is an exception to a rule.

**Why pairwise correlations can fail.** The four even-parity and four odd-parity patterns of three bits have identical column means and Gram matrices. In the odd set the first two bits being on implies the third is on. In the even set it implies the third is off. A three-way incidence distinguishes the two. Equivalently, add a column for the conjunction of the first two bits and test its containment in the third.

One can test all small co-firing groups without materialising them. For two binary patterns agreeing in $m$ of $p$ neurons, the number of shared signed conjunctions of order $k$ is $\binom{m}{k}$. Sum $\binom{m}{k}/\binom{p}{k}$ through order $d$ and divide by $d$ to obtain an exact kernel. The signs include inactivity. On 64 [earlier replay starts](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/SLEEP.md), calibrated test MSE was .424 for single gates, .397 through pairs and .386 through order four. A quadratic kernel on real activation strengths reached .364. Thus arbitrary conjunctions of raw firing events are useful but insufficient as an explanation. All these static regressions use labels on the three training views, ridge selection and affine calibration on the validation view. Comparisons with the replay experiment use different fitting procedures and computational budgets. [Code](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/incidence.py) · [Results](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/incidence.tsv)

## Extracting the factors

Our [task](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/README.md) has eight binary coordinates mixed by an unknown rotation with a nuisance ID. The clean response is $2(A-1/4)-3(B-1/16)$ with A requiring two bits and B the same two plus two more. The default split uses 128 states of one parity to train and 128 of opposite parity for testing. Each test state carries eight reassignments of familiar tags. A structural hit requires **both** membership masks to match exactly on all 1,024 test rows and the clauses to be strictly nested. The hierarchy is scored by known truth only after extraction. We count the seed as the replicate.

1. **Suppress nuisance variation.** Stack the two paired input differences in $D$. Keep the span of the centred training signals after projecting with $I-D^+D$. Apply the same projector to first-layer weights and whiten their preactivations. This can be folded into a single linear map on the input. It assumes a linear separation of the nuisance and signal subspaces. A disconnected set of permutations can leave extra dimensions.
2. **Separate distributed bits.** For a whitened row $h$, treated as a column, choose a fixed random unit vector $r$ and diagonalise
   $$
   T_r=E[(r^T h)^2 hh^T]-I-2rr^T .
   $$
   This is a contraction of a fourth cumulant, as in independent component analysis. If $h=Us$ with $U$ orthogonal and balanced signs $s$ independent through order four, then
   $$
   T_r=-2U\,\mathrm{diag}((U^Tr)_j^2)\,U^T .
   $$
   Expand the fourth moment. The three pairings produce $I+2rr^T$. The all-equal index has fourth moment one instead of the pairing sum three, giving the remaining term. The parity split preserves fourth moments, so the population calculation is exact on that balanced table. Distinct absolute projections recover the axes up to sign and permutation. Whitening alone leaves the rotation undetermined.
3. **Refine if needed.** For whitened data $H$ and initial rotation $R=I$ in the recovered coordinates, take three symmetric cubic updates $R\leftarrow\mathrm{polar}(3R-H^T(HR)^{\odot 3}/n)$. The polar step replaces singular values by one. This is a fixed-point ICA refinement. It need not converge for arbitrary distributions. Threshold the resulting coordinates at zero.
4. **Extract rules from the trained model's predictions.** Use the stored responses on the original training inputs. The extractor does not get the clean teacher coefficients or the true bit assignments. Only the explicitly named label controls substitute the training labels for predictions.

On the [120 clean starts](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/recover.tsv) covering two ID geometries and five strengths, the paired method recovered both masks in 120/120, **as did an input-only variant**. With no changes, keeping the dominant input singular subspace before the first layer gave 48/60 for simplex tags and 10/60 for dense tags. Applying the fourth-order step to the leading eight unfiltered neuron directions produced 0/120. In the paired experiment removing the charge for each extra literal in the greedy score gave 0/120 nested hits despite near-perfect prediction. The same mapping admits a more fragmented description.

For centred simplex tags of scale $\alpha$, the training Gram is $BB^T+\alpha^2(I-11^T/n)$, where $B$ holds the latent signs. Its top eigenspace coincides with that of $B$. A new state $b$ carrying a familiar tag $j$ projects to $(nb+\alpha^2 B_j)/(n+\alpha^2)$ in the unrotated whitened basis. Signs give the state for $\alpha^2<n$ and the ID for $\alpha^2>n$. The optional `alias` control exploits this specific geometry. For strong tags, subtract $\alpha^2/(n+\alpha^2)$ times the observed sign before decoding. That fraction is the bulk to leading squared singular value ratio. It rescued scale 15 here. At equality the opposing signs can cancel. There is no analogous guarantee for dense tags. [Extraction code](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/recover.py)

## Recordings only

A second experiment uses the recording design and first-layer measurements, with no input vectors or synaptic weights in the decoder. Each row links one state and one ID. A pseudoinverse of this bipartite incidence matrix estimates additive state and ID effects, unique up to an offset on a connected graph. First-layer drives have this additive structure exactly. ReLU gating can break it. Use an eight-dimensional state representation in this experiment. For new IDs, subtract the recording of a reference state with the same ID and add back its estimated state contribution. **This requires an extra matched measurement at test time.** A separate familiar-ID control infers the nearest stored ID in the complement of the state span.

| Signal and matched reference | Exact nested hits |
|---|---:|
| Binary gates, unshifted | 0/48 |
| ReLU activity, unshifted | 0/48 |
| Preactivation | 48/48 |
| ReLU activity after adding one training maximum per neuron | 39/48 |
| Same shift and three cubic refinements | 48/48 |
| Twice the training maximum | 48/48 |
| Eight adaptive binary threshold measurements and three refinements | 48/48 |

The unshifted experiment uses seeds 10131–10142. Shifted probes use 10151–10162 with dense ID scales 1, 5, 10 and 15. On those same fresh starts unshifted ReLU with three refinements recovered 4/48. Fixed-range quantisation simulates binary search over [−16,16]. Four bits plus refinement recovered 0/48. The shift is a deliberate intervention to expose linear drives. If it opens every gate, the constant cancels in the differences. It is not evidence that biological sleep implements this operation. [Code](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/recording.py) · [Passive recordings](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/recording.tsv) · [Threshold probes](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/probe.tsv)

## Joint scoring is the useful shortcut

On a Boolean cube, a rule is a conjunction of signed literals. Forgetting one literal moves up one level. A strict descendant can be several covers below its parent. A single upward zeta transform of the two-channel table of counts and centred prediction sums gives $(n_C,S_C)$ for every clause $C$. If child $B$ implies parent $A$, the least-squares gain over the intercept is

$$
G(A,B)=\frac{S_B^2}{n_B}+\frac{(S_A-S_B)^2}{n_A-n_B}+
\frac{S_A^2}{n-n_A}.
$$

**Proof.** Split the samples into the child, the parent outside the child, and everything outside the parent. These indicator columns are mutually orthogonal and span the same subspace as the intercept, parent and child. Each contributes its squared sum divided by its count. The outside sum is $-S_A$ by centring. Fitting all three levels jointly lets a negative child effect reveal a positive parent even when their marginal effects cancel.

The implementation scores 72,352 possible strict pairs in eight dimensions before support filtering. Each region must have at least four examples. Children have at most five literals. Compare models using $n\log(\max(\mathrm{MSE},10^{-10}))+k\log n+2L$, where $k$ counts non-intercept coefficients and $L$ is a description-length heuristic in natural units. Charge a clause of length $j$ for length, positions and signs. For a nested pair encode the child and the choice of its nonempty proper subset. This costs less than encoding two unrelated rules. A parent-first control uses the same score but commits to the best single clause as ancestor. A second greedy control ranks one clause at a time by conditional gain per literal and stops at a fixed evidence threshold. The adaptive method lets this unrestricted proposal compete with the joint model under the same description score.

| Test on dense IDs of scale 5 | Greedy | Parent first | Joint |
|---|---:|---:|---:|
| 128 states, noise SD .5 | 13/24 | 0/24 | 24/24 |
| 128 states, noise SD 1 | 2/24 | 1/24 | 24/24 |
| 96 states, noise SD .5 | 5/24 | 0/24 | 22/24 |
| Random split, 128 states, noise SD .5 | 10/24 | 1/24 | 22/24 |

These are exact nested hits from [joint.tsv](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/joint.tsv) and [holdout.tsv](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/holdout.tsv). On the 128-state .5 condition, MSE was .12376 for greedy and .00523 for joint. The estimated improvement was .11853 with a paired seed bootstrap interval [.03029,.22063]. Earlier [sampling stress tests](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/stress.tsv) show real limits. With only 64 clean states the original greedy pipeline recovered 1/16 after three refinements and 4/16 after ten. The joint method was developed after seeing those failures.

**Check on new seeds after introducing the competing model.** The last experiment uses seeds 10281–10304, 24 per condition. Each network sees 128 states with dense tags at scale 5. Training noise SD is .5 except in the shuffled-label null. The method is never told which structure generated its responses.

| Structure | Greedy MSE | Forced nested family MSE | Adaptive MSE |
|---|---:|---:|---:|
| Nested, parity split | .05595 | .00446 | .00446 |
| Nested, random split | .11728 | .01417 | .01417 |
| Independent rules | .00680 | .51910 | .00680 |
| Overlapping, neither contains the other | .05250 | .27712 | .01919 |

The adaptive fit recovered the exact nested pair in 24/24 balanced and 21/24 random splits. It chose a nonconstant rule on **one of 24** shuffled-label controls, so the score is not a guarantee against spurious structure. The overlapping task uses an additional four-literal rule that shares just one bit with the parent. The null measures squared prediction around zero. [Scores and paired bootstrap intervals](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/joint_summary.tsv) · [Per-run selections](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/adaptive.tsv) · [Implementation](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/joint.py)

The calculation is static after feature extraction. It still uses a $3^d$ table for $d$ factors and a bounded enumeration of pairs. It fits at most one explicit nested pair or one short greedy list. These are serious limits for wider representations. A next test would estimate the same sufficient statistics on small, overlapping candidate groups extracted from noisy continuous layers.

## What can replace the recurrent computation itself?

The [rank-one sleep experiment](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/SLEEP.md) has a separate exact shortcut. With nonnegative $u$ and gain $g\ge0$, sort the positive-weight coordinates by increasing $-z_i/u_i$. For each prefix (including the empty one) form $a_k=g\sum_{i\le k}u_i^2$ and $b_k=g(\sum_{i\le k}u_i z_i-m)$. The unclipped return equals $\max_k(a_k s+b_k)$ because the active indices are exactly a prefix and each additional inactive summand would be nonpositive.

For $g<1$ and unit $u$, every slope is below one. The scalar equilibrium is

$$
s_*=\mathrm{clip}_{[-L,L]}\left(\max_k \frac{b_k}{1-a_k}\right).
$$

Indeed the unclipped map is at most $s$ exactly when all inequalities $(1-a_k)s\ge b_k$ hold. Their leftmost feasible point is the unique root before clipping. For larger gains the same inequalities may add an upper bound. The return is monotone. Iterate from below that upper endpoint and the limit is the clipped lower endpoint, except for a flat interval of fixed points. Above it, or with no feasible point, the limit is the upper cap. An initial fixed point stays fixed. [Code](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/settle.py) handles these branches.

Across the [48 earlier starts](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/settle.tsv), the largest waking prediction discrepancy against the iterative calculation was below $8\times10^{-14}$. Median time for the training-view shift calculation was .81 ms for sorting and prefix sums versus 3.47 ms for 48 rounds on this CPU. This is one timing per run, not a throughput benchmark. At gain 1.5 the largest discrepancy against 64 rounds reached .0465 because some trajectories had not settled. This shortcut solves the equilibrium only. It neither emulates every finite transient nor replaces the separate readout fit.

## Reproduction

From `ideas/competition` with Python, NumPy, pandas, SciPy and Matplotlib, run the commands below. PyTorch is used by the existing tests. Each new experiment runs on CPU. The extractions use the [same pretrained network](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/deep.py), four width-32 hidden layers and 128 full-batch Adam steps. Labels train the original model. The later Hasse fits use its predictions, with the exceptions noted above. All experiments here are synthetic.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python settle.py
python incidence.py
python recover.py --first 10111 --seeds 12
python recording.py
python stress.py
python joint.py
python hierarchy_summary.py
python compile_rules.py
python hierarchy_figure.py
python -m unittest -v test_hierarchy test_sleep test_circular test_competition test_wormhole test_depth
```

[Algebra tests](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/test_hierarchy.py) · [Summary calculations](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/hierarchy_summary.py) · [Sampling stress code](https://github.com/jutaipal/self-abstracting-networks/blob/f65bb62c78d3ceab926d1919f3da4ef31269e1b2/ideas/competition/stress.py)

