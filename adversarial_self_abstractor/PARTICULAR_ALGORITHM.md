# Recovering a compact algorithm for a particular experimental system

Research handoff • 28 December 2026 • Open problem, with elementary bounds and a proposed experiment. No training runs or novelty claims.

Companions are the [self-abstractor mission](MISSION.md), the [repository objectives](../AGENTS.md) and the [E-to-D mission](https://github.com/jutaipal/self-abstracting-networks/blob/3deab556366ff9c754806535c0e94e2648f0b2a8/e_to_d_mission/MISSION.md).

## What to solve

Fix a scientific setting, available measurements, relevant interventions and deployment distribution before searching. Distinguish the recovered algorithm $a$ from the search procedure $S(D,E,B)$ that constructs it from observations, existing knowledge and budget. Different search procedures can recover the same algorithm.

For independent experimental units $i$, let $F_i$ be the available feature vector and $O_i$ the observation. A working hypothesis for a scalar response is

$$
O_i = g_*(h_*(F_i))+\xi_i,\qquad h_*:\mathbb R^p\to\mathbb R^d,\quad d\ll p,\qquad
\mathbb E[\xi_i\mid F_i]=0 .
$$

Many coordinates of $F$ may be nuisance variables. Distinguish these from response noise. A single real-valued latent coordinate can encode an entire finite dataset. Bound the complexity of both maps, including how the relevant coordinates are selected. Require explicit operations, finite precision, and a stated code for parameters, exceptions and any learned tables. A graph is one candidate representation. Compare with sparse formulas, rules and simple additive models.

Let $P_0$ be the natural population and $P_j$ locked rare contexts or experimental regimes. Define $m_j(f)=\mathbb E_j[O\mid F=f]$. Supply regime information to the predictor only when available at use time. With squared error,

$$
R_j(a)=\mathbb E_j[(O-a(F))^2]
=\underbrace{\mathbb E_j[\mathrm{Var}_j(O\mid F)]}_{v_j}
+\underbrace{\mathbb E_j[(m_j(F)-a(F))^2]}_{\Delta_j(a)} .
$$

This follows by conditioning the cross term on $F$. Specify whether $e$ bounds observed RMSE or RMS error relative to the signal. The first is impossible below $\sqrt{v_j}$. For the second, my proposed particular-system objective is

$$
a^*\in\arg\min_{a\in\mathcal A_E} L(a\mid E)
\quad\text{subject to}\quad
\Delta_j(a)\le e_j^2\quad(j=0,\ldots,J),\quad C_{\rm eval}(a)\le B_{\rm eval}.
$$

Fix the code and shared knowledge across solvers. Charge for any extra information supplied to only one arm. Require separate tolerances on measured intervention contrasts when claiming mechanism recovery. Report the attainable error versus complexity curve if tolerances are unknown or infeasible. Compare search procedures by independent samples, experimental cost and compute to first confirmed feasibility. A finite search certifies minimality only over candidates exhaustively ruled in or out.

On real data estimate noise using appropriate independent replicates under matched conditions. Replicate noise can omit unmeasured context variation. Without a defensible noise estimate report observed risk and paired differences, leaving absolute excess risk unresolved. For generative modelling also score conditional distributions with a proper scoring rule. Compare real $(F,O)$ against $(F,\tilde O)$ at identical inputs to isolate conditional errors. Audit input generation separately.

## When is this solvable?

1. **Approximation.** The allowed algorithms must contain a solution with slack. Low latent dimension alone supplies neither a tractable search nor a sample bound.
2. **Information.** If $F_1=F_2$ throughout training, the rules $a=F_1$ and $b=F_2$ cannot be distinguished by reweighting or classification. Request a measurement where they differ. If impossible, retain the equivalence class. For a context occurring once per 121 independent draws, missing it entirely has probability $(120/121)^n$. It takes 361 draws for a 95% chance of seeing even one occurrence. Repeating that observation cannot provide independent replication.
3. **Resolution.** For $M$ candidates frozen before independent confirmation, $K$ prespecified regimes, losses in $[0,1]$ and $n_j$ independent observations per regime, Hoeffding plus a union bound gives simultaneous deviations at most

$$
b_j=\sqrt{\frac{\log(2MK/\delta)}{2n_j}}
$$

with probability at least $1-\delta$. Use $\hat R_j+b_j$ for an upper bound and subtract only a simultaneous lower bound on $v_j$ for excess risk, allocating confidence to both. For bounded squared loss use the appropriate scale. Unbounded loss, dependent replicates or repeated adaptive access require different bounds or fresh data. This certifies performance, not unique structure.
4. **Search.** For a fixed small dictionary, enumerate subsets and solve coefficients analytically by least squares. Compare approximate search to this reference. Include parity on two independent fair bits. Each bit has zero marginal predictive value, yet their interaction predicts perfectly. An irreversible single-feature screening step can make an easy problem impossible.

## Candidate solver to falsify

1. **Analytical start.** Encode only established invariants as constraints. Propose a small graph from existing knowledge and fit its readout analytically where possible. Keep competing graphs and a route for entirely new features. Alternate structure search, continuous training and reversible simplification.
2. **E to D injection.** Translate empirical priors into labelled auxiliary examples $D_E$ with a separate task head sharing relevant representations. Vary their strength on development data. Compare with a soft analytical prior using the same evidence. Do not count generated examples as independent observations or silently use the same evidence twice.
3. **Discovery.** Increase exposure to rare contexts using training-only weights $w(F)>0$. Log the actual sampling probabilities including overlap. Train a flexible learner on out-of-fold residuals and a discriminator on real versus generated pairs. Permit diverse new classifiers, joint edits and interactions. Extract compact candidate terms. A classifier failure triggers a stronger test or a power assessment.
4. **Return to natural frequencies.** Under $dQ=w\,dP/Z$ with $Z=\mathbb E_P w$, $R_P(a)=\mathbb E_Q[Z\ell(a)/w]$. This corrects risk for a fixed candidate. Prefer refitting the extracted structure on natural training data, followed by separate calibration. If the response is a rare binary indicator of prevalence $1/121$, oversampling positives 120-fold changes the best constant from $1/121$ to $1/2$. Dividing by 120 yields $1/240$, which is wrong. In contrast, rescaling a linear input by $c$ permits exact coefficient conversion by multiplication by $c$ when returning to its original units. That preserves the fitted function only.
5. **Acceptance.** Use development data to reject edits that violate locked natural or rare error budgets. A weaker discriminator alone cannot justify worse functional predictions. Check historical critics, uncertainty calibration and intervention predictions. Freeze finalists before confirmation. If surviving models disagree outside observed support, select new measurements by expected reduction in decision loss per cost and compare against random acquisition.

## Smallest discriminating experiment

Start with 12 independent binary features, one rare indicator of prevalence $1/121$, and an independent noise term. Use $m=F_1+F_2+3F_3(F_4\oplus F_5)$, with $F_3$ rare and the remaining bits fair. Centre neither the rare response nor the evaluation distribution. Compare against a null interaction and a version with the same rare mean but no parity. Supply a correct prior for the common terms and separately a plausible wrong prior. Hide truth from the proposing solver.

Enumerate singletons and pairwise XOR terms gated by a third bit, fitting one extra term over the common baseline. Compare natural training, direct residual search, balanced discovery plus natural refit, and the full loop. Remove analytical initialisation, auxiliary supervision, exposure weighting and the discriminator one at a time. Match information and compute. Use paired fresh seeds 281201–281205 for exploration and reserve fresh confirmation seeds. Repeat one seed. Preserve raw per-seed predictions, proposed and rejected terms, costs and uncertainty. Include full-pipeline label permutations within exchangeable units and an independent rare-enriched test panel. Report natural and rare MSE, rare intervention contrasts, false terms and code length. Compare the exact small search and the approximate solver over the same candidate class.

**Goal.** Discover the smallest adequate algorithm and identify the cheapest next observation when the data cannot decide.

**Where I stopped.** The bounds above address fixed candidates. Efficient discovery of hidden compositions amidst many nuisance dimensions remains open.

**Clues toward a solution.** Compare failure against exhaustive search on small instances. Separate absence of evidence, missed proposals, poor parameter fits and loss of rare terms during natural refitting.

**Likely unlock.** A search method that preserves weak partial hypotheses until joint evidence becomes available, with a measurable bound on excess search cost. Replace the graph heuristic if a simpler method reaches the same locked tolerances sooner.
