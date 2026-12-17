# Conditional evidence and overlapping abstractions

2026-12-17. Follow-up to [ungrouped collective abstraction](UNGROUPED_ABSTRACTION.md). Question: can the learner preserve genuine context-specific distinctions, including those lying inside the span of an existing abstraction? This is a statistical diagnostic, not a demonstration of an end-to-end neural architecture.

## Exact contrast lemma

For matched observations x_i0=b_i+e_i0 and x_i1=b_i+delta_i+e_i1, where b_i is an arbitrary shared nuisance and the errors are independent N(0,I_d), the normalized contrast z_i=(x_i1-x_i0)/sqrt(2) is N(delta_i/sqrt(2),I_d). Cancellation does not require estimating b_i. In particular it does not depend on whether delta_i lies inside or outside the span of b_i. Projecting away a known common feature subspace U, by contrast, removes P_U delta_i and cannot detect a nonzero delta_i in U using the complement alone.

Generalization: observe a contexts-by-features matrix X=B A+H D+E, where B is a known full-column-rank nuisance design, H contains candidate context contrasts, A and D are arbitrary coefficient matrices, and columns of E are independent N(0,Sigma) with known positive-definite context covariance. Whiten by Sigma^(-1/2), then choose an orthonormal basis K for the complement of col(Sigma^(-1/2) B). The residual contrast K^T Sigma^(-1/2) X removes B A exactly and has independent standard Gaussian noise entries. A target contrast remains identifiable only to the extent that K^T Sigma^(-1/2) H is nonzero (or full rank for simultaneous estimation of all target columns). In unpaired or confounded observations, this requires a justified nuisance design and adequate independent variation; cancellation is not automatic. Estimated covariance requires separate uncertainty handling. The mathematical tools are standard GLS and contrast estimation.

## Independent confirmation with overlapping representations

Let z_i be a whitened independent confirmation vector with distribution N(theta_i,I_d). For an orthonormal bank V_i chosen exclusively on independent discovery observations, ||V_i^T z_i||^2 is chi-square(rank V_i) under theta_i=0 and noncentral chi-square with noncentrality ||V_i^T theta_i||^2 otherwise, conditional on discovery and latent parameters. A bank may overlap other banks or the common baseline. Do not treat its evidence as independent of another bank computed on the same confirmation vector.

A simple evidence-preserving omnibus test combines the local-bank p-value p_L and full-space p-value p_F by p=min(1,2 min(p_L,p_F)); the union bound gives a valid p-value under theta_i=0 even though the two tests are dependent. Conditional independence across candidate confirmation vectors permits BH across all candidates for a prespecified method. For multiple rounds of adaptive search, new families and evidence reuse need additional error accounting. This does not constitute a test of membership in a shared subspace, or establish which direction generates a significant contrast.

The architectural implication is that the active compact representation and the evidence available for discovering exceptions need not be identical. A shared representation need not erase distinctions that change the use of shared coordinates. Keeping an omnibus fallback preserves some sensitivity to out-of-bank effects, but requires storing/accessing additional evidence; cost is not free.

## Executed simulation

Source: [conditional_abstraction.py](experiments/conditional_abstraction/conditional_abstraction.py). Rounded aggregate results: [summary.tsv](experiments/conditional_abstraction/summary.tsv). Run from that directory:

    python conditional_abstraction.py --seed 6100 --reps 20 --out conditional_abstraction.tsv

NumPy 2.3.5, SciPy 1.17.0, single-thread BLAS. 20 independent seeds, 2240 matched candidates per seed, 128 ambient dimensions; four supplied context groups with 1600/400/160/80 candidates. Every context's two-dimensional signal span includes one direction in the common three-dimensional baseline span and one context-specific direction. Random labels: 35% null, 28% shared-direction contextual effect, 27% distinct contextual effect, 10% private random direction orthogonal to all planted structured directions. Nonzero contrast noncentrality uniform on [18,55]. Arbitrary matched nuisance includes a high-dimensional candidate-specific component. Three independent noisy matched pairs (A,B discovery, C confirmation) per candidate. Signal vectors are fixed across these repeated pairs. All methods use the same confirmation contrasts and one BH family of 2240 tests at q=.05 per seed/method. Global FDP is measured over pure-zero effects only and repeated across contexts in the TSV; ranks for omnibus methods refer to the compact bank, not the additional full-space computation. Rank selection uses a Gaussian operator norm threshold; no general rank consistency claim with private contamination.

Compare full-space energy; pooled spectral bank learned from A+B; local spectral bank learned from A+B within known contexts; pooled A bank plus context-conditioned complementary bank learned from independent B; local discovery after removing the exact oracle common baseline span; oracle local bank; and two Bonferroni omnibus tests. This is a comparison of statistical testing strategies, not parameter-matched neural training or a fully unknown context discovery problem.

640 seed/context/method records generated, 32 aggregate rows archived. The full raw per-seed TSV was generated in the conversation environment and can be regenerated with the source; it is not included in this commit. No independent clean-checkout reproduction.

## Main findings

Rarest context (80 candidates), mean detection rates across 20 seeds, percent:

| Method | Overlap effects | Distinct contextual effects | Private effects |
|---|---:|---:|---:|
| Full |51.96|48.90|47.77|
| Pooled |97.74|69.64|5.55|
| Pooled plus local residual |97.43|97.96|4.08|
| Local |98.80|99.52|3.11|
| Local after deleting oracle baseline span |1.75|99.52|0.38|
| Local or full |98.48|99.11|47.21|
| Pooled plus residual or full |97.21|97.20|49.04|
| Oracle local |99.16|99.52|2.35|

Macro-average across four context groups: local-or-full private recall 47.27%, local alone 3.52%, with near-99% structured-effect recall in both. Mean global FDP local-or-full 1.6923%, pooled-plus-residual-or-full 1.6131%; these are empirical fractions for a single prespecified method per seed, not proof of general FDR under arbitrary dependencies.

Positive: rare-context residual expansion repairs much of pooled discovery loss; deleting the exact common subspace destroys overlap effects; omnibus fallback retains much more private-effect detection without a large structured-effect recall cost in this model.

Negative: simple context-local spectral discovery outperforms hierarchical expansion on rare structured effects in this benchmark. Supplied contexts make local discovery unusually easy. The fallback detects about half of private effects, and does not identify their underlying directions; weaker private features may remain inaccessible. No unknown grouping, multi-level recursion, raw-input prediction, or resource-matched advantage over strong joint learners is demonstrated. No claim of novelty for contrasts, PCA, Bonferroni or BH.

Next: test learned overlapping context assignments rather than supplied labels, with continuous context weights and alternative subspace mixtures. Use independent evidence for proposal/confirmation and compare against joint mixture-of-factor-analyzers, multitask regression and local discovery. Measure prediction and parameter cost, sensitivity to private effects, and whether reusing learned abstractions makes another level of structure discoverable. A particularly useful target is discovering latent groups in which repeated, weak deviations share a low-dimensional structure without preassigning context groups. Keep unresolved evidence rather than treating a negative test as proof of absence.
