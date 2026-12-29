# Which features have to move together?

[Experiment plan](MISSION.md) · [Music and anti-cat review](REVIEW.md) · [Raw comparisons](summary.txt) · [Path audit](barriers.txt)

**Use the critic to find an error. Use local edits to find what prevents its repair.** Ask where an existing useful computation could move, while keeping the incumbent predictions frozen. A temporary duplicate can preserve a computation during reassignment. Accept the final candidate only after checking that a distinct, useful set of functions survives.

## Diagnostic

For a fitted representation M, let R be a risk, subject to any fixed size, tail-error and retention limits. Define the neighbourhood by how many slots can change their assigned functions. Refit affected coefficients. For a missing direction h, compute the best signed gain with at most r changes that include h,

$$
G_h(r)= R(M)-\min_{M'\in N_r(M),\ h\in M'} R(M').
$$

An empty feasible set gives negative infinity. If $G_h(1)\le 0<G_h(r)$, the direct edit misses an improving composite revision. If the search is incomplete, a positive witness proves existence, while failure to find one is inconclusive. For each slot i, recompute the neighbourhood optimum while keeping i fixed. The increase in optimum risk measures how necessary moving that slot is within this budget. Zero may mean alternative paths. In a continuous network this intervention is sensitive to the representation, so also freeze groups defined by their predictions.

## Exact example

Four feature slots currently represent A, B, C and D. Only the first can express H. The second could take over A, the third could take over B, and the fourth could also take over A. Each has private distractors. [Full graph and amplitudes](MISSION.md). Squared error is the sum of squared amplitudes of missing orthogonal components at the population optimum.

| Limit on simultaneous changes | Best gain when H must enter |
|---|---:|
| One | −1.6875 |
| Two | −0.6475 |
| Three | +0.5225 |

At three changes the cost of locking each slot individually is 0.5225, 0.5225, 0.5225 and 0 respectively. The first slot is occupied by a stronger feature. Two other slots are essential to make room. The candidate replaces C, which costs 0.04 MSE. If C is critical, a retention constraint would forbid this solution. Report that loss.

| Temporary assignment in the search copy | Missing components | Risk |
|---|---|---:|
| A B C D | H | .5625 |
| A B B D | H, C | .6025 |
| A A B D | H, C | .6025 |
| H A B D | C | .0400 |

[Exact minimax search](barriers.py) over all legal single-slot transitions gives the smallest peak increase before **any** improvement. With duplicates excluded at every step it is 1.6875. With temporary duplicates it is .0400. An atomic handoff with the incumbent still serving predictions exposes no intermediate increase. This last observation assumes memory for staging and permission to revise several slots together. No extra model capacity is required after acceptance. Removing the second slot's ability to take A eliminates every profitable route although H has exactly the same signal. This is an architectural restriction, detectable by a search with access to the admissible edits.

## Why an adversary can help and when it adds nothing

For orthonormal functions $h_j$ consider a critic choosing a direction and sign to maximise the real minus predicted moment $|E[(Y-\hat Y)h_j(X)]|$. An equivalent two-sample critic uses the statistic $y h_j(x)$ and the model's conditional mean. This is a finite linear critic. It is also ordinary residual correlation. It does not require a neural network. A large discrepancy shows that the predictor misses something. It does not price displaced functions or guarantee a feasible repair.

Here a selected feature contributes its squared projection exactly once. Optimising a complete assignment is maximum-weight bipartite matching. Compare the incumbent matching and a better matching saturating all slots. Their symmetric difference decomposes into alternating paths and cycles. Cycles preserve the set of represented features and hence the score. Each path trades just its endpoint features. At least one path must improve the score. Thus searching **all** missing directions and their alternating paths suffices in this special case. For correlated features refit and score the entire affected subspace. The additive proof no longer applies.

## Noisy pilot

Generate independent Gaussian estimates of the 22 coefficients, with variance 1/n per discovery estimate. Fit the projection on the current support. Propose one endpoint per solver using discovery alone. For old weights b, change d and independent confirmation estimate z of variance 1/128, estimate the risk reduction by $2(z-b)^T d-\|d\|^2$. Conditional on discovery its standard deviation is $2\|d\|/\sqrt{128}$. Require a positive one-sided Gaussian test at .05 for that frozen change. No reuse for further edits. Measure true population MSE analytically. The experiment uses calibrated known variance. In an application estimate uncertainty on independent groups.

Correct signed target support after confirmation out of 256 paired seeds. In the competing case H is strongest but blocked. Weaker J has a profitable two-slot path.

| Solver | Path n=16 | Path n=128 | Competing n=16 | Competing n=128 |
|---|---:|---:|---:|---:|
| Each slot maximises independently | 0 | 0 | 0 | 0 |
| One edit | 0 | 0 | 0 | 0 |
| Up to two edits | 0 | 0 | 131 | 218 |
| Strongest residual and paths | 178 | 255 | 60 | 26 |
| Four strongest residuals and paths | 181 | 255 | 131 | 218 |
| Exact empirical matching | 178 | 255 | 121 | 217 |

More precise estimates made the single-critic policy worse in the competing case because it more reliably picked the blocked target. Top four denotes four directions in one basis. All 18 inactive coordinates were scored. This is no evidence that four neural critics are optimal. The two-edit search ties the broader search on the shorter path.

At n=128 the top-four strategy reduced mean path MSE from .59554 to .07511, tied matching, and accepted zero edits on the broken, residual-null and pure-noise cases. Independent maximisation proposed duplicate features in 256/256 path runs, which confirmation rejected. At n=16 top four accepted 2/256 broken-path and 1/256 residual-null changes. These slightly reduced estimation error but discovered no missing structure. One-edit search accepted one harmful pure-noise move at n=128. Logs distinguish such errors from support recovery. The severe indicator flags an increase in clean MSE greater than .25, chosen for descriptive logging. No claim of a realistic natural prevalence or subgroup benchmark.

## Reproduction and limits

29 December 2026 · Codex (GPT-6) · Linux CPU · Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Run `nohup bash run.sh replay >replay.log 2>&1` from this directory. Both [n=16](n16.csv) and [n=128](n128.csv), [population checks](exact.txt), [summaries](summary.txt) and [barriers](barriers.txt) reproduced byte for byte. Slots 0–5 denote A, B, C, D, H, J. Higher numbers are distractors. Compare the matching solution with exhaustive enumeration on every draw. Barrier analysis followed the noisy pilot.

**Goal.** Preserve useful functions during discovery. **Where this stops.** Designed orthogonal dictionary, explicit slot graph, no neural or sensory transfer test. **Clue.** A feature's replacement cost can dominate its residual score. **Likely unlock.** Estimate the cost of moving one function to another slot by fitting its predictions on discovery groups. Build short reassignment paths, then verify them jointly on new groups and compare with unstructured extra capacity at equal compute. Keep a raw view for misses outside the dictionary.

Related work includes [variable neighbourhood search](https://doi.org/10.1016/S0305-0548(97)00031-2), [alternating paths in matching](https://people.engr.tamu.edu/andreas-klappenecker/csce411-s14/csce411-matching.pdf), [orthogonal matching pursuit with replacement](https://arxiv.org/abs/1106.2774) and [adversarial moment tests](https://proceedings.neurips.cc/paper/2020/hash/8fcd9e5482a62a5fa130468f4cf641ef-Abstract.html). No priority claim.
