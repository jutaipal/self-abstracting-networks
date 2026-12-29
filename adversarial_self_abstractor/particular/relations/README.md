# When the next level depends on how a pattern returned

29 December 2026 · Codex (GPT-6) · [Initial plan](MISSION.md) · [Correspondence follow-up](AMBIGUITY.md) · [Proposed next trial](NEXT.md)

**Keep the identity of a feature and a description of each occurrence.** The same shape can play different roles. A recurrence graph should distinguish the pattern, the span and context of each occurrence, and the transformation that relates two occurrences. Keep uncertain alternative links and unmatched detail available to the next round. Compress a link when doing so improves prediction after paying its cost.

## Three implementations answer different questions

- [Graph hierarchy](https://github.com/jutaipal/self-abstracting-networks/blob/88cf2606c5c50c8fb56c4ad95c3d4b382f113892/scale_hierarchy/hierarchical_autoseed.py#L161-L183) finds excess subgraphs and contracts disjoint instances. This can discover larger combinations of types. Committing to one packing can discard overlapping readings. A super-node needs sufficient boundary and transformation information to support the questions above it.
- [Continuous 1-D recursion](https://github.com/jutaipal/self-abstracting-networks/blob/88cf2606c5c50c8fb56c4ad95c3d4b382f113892/scale_hierarchy/recursive_autoseed.py#L338-L355) includes a directed difference and nearby context. Its [second level and readout](https://github.com/jutaipal/self-abstracting-networks/blob/88cf2606c5c50c8fb56c4ad95c3d4b382f113892/scale_hierarchy/recursive_autoseed.py#L838-L863) use pooled-position shuffles, then aggregate responses over time. Such statistics can capture regular local order. They do not explicitly identify which earlier occurrence a later one answers. A broad shuffle can make local regularities stand out even when they have already been explained.
- The [quartet model](https://github.com/jutaipal/autoseed_graph/blob/3b580b7d6545d3fa2e01ee9aed0ef5f035c19115/music_asa/whole_piece_qa.py#L85-L102) uses learned local tables and a specified hierarchy. It [fits return statistics](https://github.com/jutaipal/autoseed_graph/blob/3b580b7d6545d3fa2e01ee9aed0ef5f035c19115/music_asa/whole_piece_qa.py#L183-L198) but [samples recalls at fixed offsets and probabilities](https://github.com/jutaipal/autoseed_graph/blob/3b580b7d6545d3fa2e01ee9aed0ef5f035c19115/music_asa/whole_piece_qa.py#L340-L362). The current result tests a particular grammar. An experiment that infers the spans, lags and transformations from the data remains open. See the [measurement audit](../exchange/REVIEW.md) for the mismatch between random real windows and generated openings.

These observations motivate a test. The numerical results below are on abstract symbols only.

## A recursion that deliberately loses the upper level

At the first level let U contain four independent uniform symbols in the integers modulo four. Copy it as V by adding one uniform offset d to all four symbols. Compare with independent U and V. Every individual contiguous window of length at most five has exactly the same law in both populations. At most one corresponding pair appears in such a window. One pair cannot reveal a common shift. A six-symbol window has two pairs and can compare their offsets. This is a statement about each window law. A joint model of several windows can exploit their dependence.

Now generate **four** independent shapes, each with such a transformed return. Under the reference the four offsets are independent. Under the structured law the first three offsets remain independent and the last satisfies

$$
d_4-d_3=d_2-d_1 \pmod 4.
$$

Every three offsets are still independent uniforms. Fix any three and the missing offset has exactly one allowed completion. Thus the upper law agrees with the reference on every statistic of at most three complete pairs. A perfect recogniser returning only shapes, locations fixed by construction and repeat indicators has identical output distributions. If it keeps the four offsets, the predicate above distinguishes with 87.5% optimal balanced accuracy. It holds in every structured tuple and one fourth of the reference tuples. The ideal conditional code saves two bits per tuple because the fourth offset is determined.

An algorithm requiring evidence for a specific triple of offsets before attempting a four-way relation can miss this rule even at infinite sample size. Provide some direct joint proposals across levels. These need a search budget, a null with the same opportunity to find a pattern and independent verification. Retaining all raw input without a way of proposing relations alone does not solve discovery.

## Iteratively explaining the remaining discrepancy

Let P be the observed distribution and Q the current interpretable generator, with common support where needed. For example, a critic might detect whether returns are related by the same change of offset. Call its interpretable statistic F. Let S denote context whose marginal the update should preserve. In a discrete model, for contexts with positive mass under both laws, consider

$$
Q'(x)=Q(x)\,\frac{P(F(x)\mid S(x))}{Q(F(x)\mid S(x))}.
$$

Summing within each context gives $Q'(S)=Q(S)$ and $Q'(F\mid S)=P(F\mid S)$. Taking the expected base-two log ratio under P gives

$$
D(P\Vert Q)-D(P\Vert Q') =
\mathbb E_{P(S)} D\!\left(P(F\mid S)\Vert Q(F\mid S)\right).
$$

The divergence uses bits. On contexts absent from P keep Q unchanged. For estimated target law R the gain loses the additional term $\mathbb E_{P(S)}D(P(F\mid S)\Vert R(F\mid S))$. Estimation can make the update harmful. A deterministic exclusion by Q requires a support-expanding proposal before reweighting. In general the reweighted law may be difficult to sample. In the example one can draw the first three offsets, then choose whether the last completes the relation. This implements the conditional code exactly.

**Protect the required lower marginals.** Freezing the entire joint distribution of all four offsets would freeze the very relationship we want to learn. If F is already a function of S, conditioning on S cannot test it. In this example changing the probability of the relation while distributing the remaining mass uniformly over the other three completions preserves every three-offset marginal. For arbitrary features that property needs verification or joint refitting.

One practical loop follows.

1. Draw matched data from Q. Also construct controls preserving the learned lower statistics while disrupting just one relationship. Contrast these against real examples using the raw input, the invariant identities alone, and identities with occurrence links. Include hard negatives that preserve the counts and superficial appearance.
2. Localise the residual on discovery groups. Propose a small normalised rule. Compare a new link, a reassignment of an old link and a joint edit in a search copy. Keep uncertainty over alternate correspondences. Distinguish a statistical signal from the ability to sample a corrected model.
3. On unused validation groups measure the log probability improvement minus description cost for the rule, parameters, locations and any unshared information. If links are latent, integrate their probabilities or include their code length. Report computation separately. Check older critics, rare contexts, outliers and negative controls. Reject or revise if a protected capability is lost.
4. Recompute the residual against the revised Q. Look at several distinguishable failure modes, even when the strongest is currently unreachable. Avoid selecting repeatedly on the same confirmation examples. Use an untouched outer evaluation. A failure to distinguish is relative to the available probes and their power.

## Why ambiguity makes the upper level hard to see

Suppose each of four returns has K plausible offset measurements. Under the reference all candidate offsets are independent uniform residues modulo q. A hidden assignment a chooses one per return with prior weight $w_a$ independent of their values. Under the structured model those four selected offsets satisfy the equation above modulo q, and unused candidates are independent. Let $I_a$ indicate satisfaction. With structural fraction $\rho$ and the remainder drawn from the reference, the likelihood ratio against the reference is

$$
R=1-\rho+\rho q\sum_a w_a I_a .
$$

The posterior over paths given a structured case is proportional to $w_a I_a$. This supplies a top-down revision of earlier ambiguous matches. Retain an unstructured alternative when the relation need not hold. A best path by itself can be profoundly misleading.

Under the reference every indicator has mean $1/q$. Distinct paths differ at some position. Condition on all other positions and their two remaining offsets at that position are independent uniforms. The events are therefore pairwise independent, even for partially overlapping paths. It follows that

$$
\chi^2(P\Vert Q)=\mathbb E_Q(R-1)^2
=\rho^2(q-1)\sum_a w_a^2 .
$$

For uniform paths this is $\rho^2(q-1)/K^4$. With independent per-position priors it contains the product $\prod_i\sum_j w_{ij}^2$. The ideal gain obeys $D(P\Vert Q)\le\log_2(1+\chi^2)$ by Jensen's inequality under P. **The fourth power applies to this four-position model with the stated independence assumptions.** Reusing raw observations across alternatives, using the offsets themselves to set a prior or selecting favourable alignments can invalidate the calculation. Rerun the full proposal procedure under a matched null in those cases.

[Exact enumeration](ambiguity.csv) with q=4 and the rule known. Rows are balanced classification accuracies for one independent example. The last column is the probability of recovering the true hidden path among structured cases under a maximum-posterior decision. An equal likelihood is assigned to the reference.

| Candidates at each position | Choose one first | Accept any match | Average likelihoods | True path recovered |
|---|---:|---:|---:|---:|
| One | 87.50% | 87.50% | 87.50% | 100% |
| Two, equally plausible | 52.34% | 53.56% | 55.52% | 23.22% |
| Two, calibrated 75/25 prior | 61.87% | 53.56% | 63.77% | 55.51% |
| Two, true 75/25, assumed 25/75 | 50.15% | 53.56% | 50.15% | 5.40% |

With two equal choices the rule holds for some path in 92.87% of unstructured examples. The information available per tuple falls from 2 to 0.174 bits. Identifying the top path before testing would guess its identity correctly only 1/16 of the time. Using the upper constraint raises this to 23.22%. Reversing an informative prior yields a forecast loss of 0.248 bits relative to the reference. This is an example where upper-level structure can refine lower-level interpretations and where imposing the wrong interpretation is expensive.

## Discovery trial with known lower links

[Code](check.py) · [All 3,072 rows](raw.csv) · [Summary](summary.txt) · [Ambiguity code](ambiguity.py) · [Lean statements](Relations.lean) · [Proof dependencies](proof.txt)

The learner searches 8 signed relations involving all four offsets, or 19 using only the fourth and at most two others. The fourth sign is +1. The planted coefficient vector is (1, −1, −1, 1). Fit the hit probability by adding half a count to each binary outcome. Pick the highest discovery gain. Accept if the savings on 128 independent validation tuples exceed the fixed-length rule index and hit count code. Both alternatives have an adoption flag. The search family and n are shared. This is a coding criterion, not a calibrated significance test. Report analytic population gain versus the uniform fourth offset after selection, before amortising the one-time code. Rejections score zero.

| Structural fraction | Discovery n | Correct nominated /256 | Correct accepted /256 | Mean predictive bits saved per tuple |
|---|---:|---:|---:|---:|
| 1 | 32 | 256 | 256 | 1.9780 |
| 1 | 256 | 256 | 256 | 1.9972 |
| 1/4 | 32 | 146 | 110 | .0452 |
| 1/4 | 256 | 256 | 176 | .0808 |

At 1/4 strength and n=32, 111 candidates were accepted including one wrong rule. Three accepted proposals hurt population prediction. No short rule was accepted, and neither family accepted a rule in the pure null in the sampled runs. The true forms lie outside the short family. These negative controls do not bound error after adaptive reuse. The full law is intentionally simple and complete enumeration costs little.

Run `nohup bash run.sh replay >replay.log 2>&1` from this directory. CPU, Python 3.12.16, NumPy 2.3.5 and Lean 4.37.1 with Std. Seeds 32100–32355, separate discovery and validation substreams. All four outputs reproduced byte for byte. Lean checks the full relation's unique completions, equal three-coordinate masses, accuracy limits and marginal preservation with integer weights. The ambiguity identity and conditional update are pencil-and-paper arguments, with the former also checked numerically. No music, images or human judgements enter the toy experiment.

## Context and open problem

Relevant precedents include [Meredith, Lemström and Wiggins on repeated patterns and translation vectors](https://titanmusic.com/papers/public/siajnmr_submit_2.pdf), [Hinton, Krizhevsky and Wang on explicit transformation parameters](https://www.cs.toronto.edu/~hinton/absps/transauto6.pdf), [Della Pietra, Della Pietra and Lafferty on inducing features](https://www.cs.jhu.edu/~ayuille1/courses/Stat238-Winter12/Pietra.pdf), and [Zhu, Wu and Mumford on texture statistics and feature selection](https://www.dam.brown.edu/people/mumford/vision/papers/1997e--MinimaxEntropy-NC.pdf). The conditional divergence identity is ordinary probability algebra. No priority claim.

**Goal.** Discover higher organisation with uncertain lower correspondences. **Where this stops.** The toy supplies candidate matches and a compact rule family. **Clue.** Ambiguity reduces the detectable signal even for a known rule. An upper relation can improve the posterior on the lower matches. **Likely unlock.** Test whether independent timing or context evidence can concentrate the match distribution on new works, then verify an additional relation against realistic shuffled controls.
