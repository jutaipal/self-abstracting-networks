# Mathematical framework: two complementary strands

**Principal distinction:** statistical identifiability/discovery power asks whether genuine features can be inferred from the observations at controlled error; optimisation tractability asks whether a specified learner can reach a good solution given that evidence. Neither entails the other.

| Strand | Main document | What is established under assumptions | What is not established |
|---|---|---|---|
| A — Statistical identifiability and discovery power | [STATISTICAL_IDENTIFIABILITY.md](STATISTICAL_IDENTIFIABILITY.md) | Independent-catalogue multiplicity threshold, power-law detection frontier, projection variance/bias and local noise perturbation | Same-data two-stage selection magically reduces multiplicity; universal statistical advantage |
| B — Optimisation tractability and anchored learning | [OPTIMISATION_TRACTABILITY.md](OPTIMISATION_TRACTABILITY.md) | Equal-curvature trajectory identity; regularised factorized strict local minimum and attracting basin; same-objective finite feature proposal | All holistic optimizers fail; globally optimal feature discovery; universal convergence |

## New result: collective counterexamples

[Collective counterexamples](COLLECTIVE_COUNTEREXAMPLES.md) establishes an exact likelihood-ratio second moment and a weak-signal detection boundary for a coordinated correction to an existing rule. With m paired variant contrasts of standardized amplitude d and independently learned soft sign estimates of quality kappa, the detection scale is m*d^4 + m*kappa*d^2. If it vanishes, even a joint test with all the model's observations cannot reliably distinguish the mixture alternative from the null; if it diverges, combined guided and energy tests are consistent at fixed size. A learned contrast can therefore reveal a split invisible to unguided tests of the entire new-context vector. The original averages are preserved, and the projection risk identity quantifies the cost of imperfect abstraction. This is analytical under supplied pairing, shared-sign priors and Gaussian noise, not Lean-checked or a proof against joint neural learning. [Numerical illustration](experiments/collective_counterexamples/results.tsv) and [simulation](experiments/collective_counterexamples/simulate.py) are archived.

[Learning counterexample families](LEARNED_COUNTEREXAMPLE_FAMILIES.md) removes supplied variant pairs and known context-group assignments in a separated Gaussian latent-sign model. Covariance clustering identifies the number, membership and relative orientations of groups when m*rho^4 diverges. Centered templates then detect and assign new shared contexts when m*rho^2*d^2 diverges, even if m*d^4 vanishes; independent private effects need not be falsely assigned. This is a one-step analytical theorem, not arbitrary overlapping-group recovery or an optimisation guarantee. [Numerical check](experiments/learned_counterexample_families/README.md). [CollectiveCounterexamples.lean](SelfAbstraction/CollectiveCounterexamples.lean) formalizes deterministic identities and margins for the earlier collective-detection result; consult CI for build status, not a formalization of the full probability argument.

[Amortised abstraction and certified reconstruction](AMORTISED_ABSTRACTION.md) connects both strands through a shared definition cost: a reusable rule may improve penalised population risk only when activated in several contexts together, so bounded local edits face a strict objective barrier. A paired Gaussian confirmation bound gives simultaneous endpoint descent and a terminal oracle inequality relative to the checked proposals. Temporary expanded graphs preserve prediction at their starting endpoint and admit a squared-loss chord to a better prediction endpoint; complexity need not decrease during the move. [Simulation](experiments/amortised_abstraction/README.md) illustrates the barrier and the conservatism of simultaneous certification. [Lean certificates](SelfAbstraction/AmortisedAbstraction.lean) are included in CI (check build status). The previous CollectiveCounterexamples.lean build passed [CI run 50149610645](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50149610645); probability proofs remain analytical. Neither new theorem nor simulation solves unknown overlapping-template discovery or proves a runtime advantage over joint optimisation.

[Constructive abstraction](CONSTRUCTIVE_ABSTRACTION.md) gives a polynomial anchor proposal bound for one amortised shared rule. If the optimal bundle has leading eigenvalue s and energy E, testing normalized residual columns and selecting their positive-gain uses loses at most s(1-s/E) relative to the one-rule oracle, and is exact for rank-one bundles. Alternating support/eigenvector refinement preserves the bound; independent scalar confirmation certifies positive population-optimal gains. [Numerical comparison](experiments/constructive_abstraction/README.md) with the exact small-dimensional subset oracle finds near-optimal solutions but includes an explicit anchor-only failure. [Lean certificates](SelfAbstraction/ConstructiveAbstraction.lean) cover deterministic ingredients, not the full spectral/probability proof. The previous AmortisedAbstraction module passed [CI run 50151385705](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50151385705). Unknown overlapping multirule discovery, direction-dependent description cost and efficient global optimisation remain open.

[Efficiency and few-shot transfer](EFFICIENCY_TRANSFER.md) separates the falsifiable IID, compositional, transfer and executed-compute hypotheses. For a fixed shared rank-r linear computation with d inputs and J outputs, exact execution saves MACs iff r(d+J)<dJ; there is no such saving for a single uncached output. For independent Gaussian target examples, a learned orthonormal rank-r representation has expected OLS excess risk q+(sigma²+q)r/(n-r-1), where q is discarded signal energy; it beats full OLS for n>d+1 iff q<sigma²(d-r)/(n-d-1). [Predeclared experiment and results](experiments/efficiency_transfer/README.md): reconstructed/PCA transfer reaches the error target with 32 vs 128 target examples for shared tasks, while a frozen rank-matched anchor bank does not attain it. Conventional PCA is identical here, and large private effects reverse the advantage. Actual exact factor execution reduces MACs and measured CPU latency for larger multi-output workloads but slows small calls. [Lean algebraic certificates](SelfAbstraction/EfficiencyTransfer.lean), CI status separate; the inverse-Wishart and statistical derivation is analytical. No human analogy or universal superiority claim. Nonlinear compositional transfer, repeated revision beyond PCA, matched source cost, and comparisons with actual pruning/distillation remain open.

[Compositional transfer](COMPOSITIONAL_TRANSFER.md) proves held-out additive context identifiability exactly when the endpoints are connected; minimum unbiased contrast variance scales with graph effective resistance. A reusable independent rank-r span reduces zero-shot variance from d to r times edge variance times resistance, at the cost of projection bias. [Held-out graph experiments](experiments/compositional_transfer/README.md) demonstrate few-shot gains for stable structure but failure of wholesale replacement when old knowledge remains useful. [Fresh partial-revision follow-up](experiments/compositional_transfer/PARTIAL_RESULTS.md) reduces error versus frozen, unrestricted PCA and tested covariance shrinkage in a deliberately favourable old/new subspace model; it does not improve the predeclared sample threshold over strong graph-transfer controls, and large private effects still hurt transfer. [Lean certificates](SelfAbstraction/CompositionalTransfer.lean) cover deterministic components; graph and probability proofs are analytical. Prior EfficiencyTransfer module passed [CI 50155613780](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50155613780). Unknown composition law, nonlinear TF combinations and matched training compute remain open.

[Nonlinear composition](NONLINEAR_COMPOSITION.md) establishes Boolean low-order identifiability by Möbius inversion, impossibility for independent unobserved higher-order terms, exact noise amplification for degree-two extrapolation, and independent projected pair tests. [Predeclared 32-seed experiment](experiments/nonlinear_composition/README.md) is a negative result for current partial revision: the old bank is retained in 28/32 changed cases and ordinary full joint ridge has lower held-out prediction error. Stable shared structure helps, but stringent confirmation misses most pairs and hard pruning harms prediction. Next use joint nuisance-adjusted evidence for proposals and validate the fitted endpoint rather than raw contrasts, retaining uncertain residuals. [Lean certificates](SelfAbstraction/NonlinearComposition.lean) cover deterministic identities and inequalities; consult CI. Prior CompositionalTransfer correction passed [CI 50158840457](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50158840457). Supplied low-degree language, idealized source coefficient observations and unmatched training compute remain limitations.

[Conditional revision](CONDITIONAL_REVISION.md) explains the shared-noise covariance of marginal interaction contrasts and why joint nuisance-adjusted proposals and fitted-model validation can be preferable. [Fresh 16-seed factorial](experiments/nonlinear_composition/CONDITIONAL_RESULTS.md) reduces changed-rule held-out risk by 47% vs original revision and 27% vs full joint ridge; soft private residuals give 30% vs ridge. [Eight further fresh seeds with same-evidence continuous shrinkage](experiments/nonlinear_composition/SAME_EVIDENCE_RESULTS.md) retain a partial-revision advantage (hard 31%, soft 23%, each 6 wins/1 tie/1 loss). This is favorable supplied orthogonal old/new structure and conventional constrained covariance estimation, not autonomous neural grammar learning. No sample-count advantage against strong controls at the prespecified threshold; raw-sequence tests and execution costs remain open. Prior NonlinearComposition Lean module passed [CI 50175854488](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50175854488). The new explanatory identities are analytical.

## Where existing mathematics belongs

- **Statistical strand:** [RECURSIVE_FOG.md](RECURSIVE_FOG.md), [RECURSIVE_DISCOVERY.md](RECURSIVE_DISCOVERY.md), [COLLECTIVE_ABSTRACTION.md](COLLECTIVE_ABSTRACTION.md), and [UNGROUPED_ABSTRACTION.md](UNGROUPED_ABSTRACTION.md) develop detection, shared directions and recursive information under specified models. Propagation/Discovery/Collective Lean modules certify deterministic parts, not all probabilistic claims.
- **Optimisation strand:** [Structural.lean](SelfAbstraction/Structural.lean) gives the exact discrete one-swap trap and temporary expansion path. The new three-factor example addresses continuous gradient flow instead. [Fog.lean](SelfAbstraction/Fog.lean) is a mixed result: statistical evidence is available, but raw greedy loss ranking can miss it under uneven noise.
- **Bridge:** [Memory.lean](SelfAbstraction/Memory.lean) gives exact empirical loss reconstruction within a specified feature language; [Reconstruction.lean](SelfAbstraction/Reconstruction.lean) supplies structural certificates. Anchored feature coordinates reduce gradient-noise exposure when independently established, but need not remove all optimisation barriers. Correct abstraction can make later discoveries statistically possible; discovering and accepting it is an algorithmic task.

**Interpretation:** with identical data, structural prior, objective and a global solver, features-first has no automatic statistical advantage. Its potential distinctive contribution is a computationally attainable, evidence-anchored sequence of representational changes that discovers and retains genuine features, and enables subsequent discovery. The two strands must be evaluated separately and ultimately connected in an integrated benchmark.

The new Lean modules [Identifiability.lean](SelfAbstraction/Identifiability.lean) and [Tractability.lean](SelfAbstraction/Tractability.lean) formalize deterministic certificates; consult CI for compilation status. Full stochastic/ODE arguments remain analytical. Existing formal modules and prior experimental results are unchanged. Do not interpret the catalogue threshold as a theorem of gradient-descent failure or the structural trap as a multiple-testing theorem.

## Earlier mathematical foundations and detailed derivations

This first formalisation distinguishes a statistical ranking failure from a structural local optimum. The theorems in the Lean files are intended to be checked by Lake/Mathlib. The probabilistic derivations below are analytical (not yet machine-checked). The claims are conditional on an explicitly specified candidate language, not on arbitrary deep networks.

## 1. Statistical fog, even with IID observations

Fix orthogonal unit-norm candidate columns, grouped in disjoint observation contexts with independent Gaussian errors of SD sigma_j within each context. Conditional on this design, s_j=x_j^T y and z_j=s_j/sigma_j. For a unit-norm candidate and residual with inner product s, the loss at coefficient w is L0-2sw+w²=L0-s²+(w-s)². Its exact optimal gain is sigma_j² z_j². All unselected gains are unchanged by previous orthogonal additions. Population orthogonality alone does not imply this finite-design identity. This is a conditional fixed-design Gaussian sequence model (not a claim of unconditional orthogonal IID random-design columns).

If true scores satisfy T <= z_true² <= U, and at least K null scores satisfy L <= z_null² < T, with sigma_null² L > sigma_true² U, unweighted greedy search cannot select a genuine feature for its first K additions. Any validation-selected prefix of that path has the same defect. A discovery threshold T plus independent confirmation recovers the true support if all true scores pass and all nulls fail at least one stage. Population prediction error of omitting an orthogonal true mechanism is at least its variance contribution, regardless of how selected null coefficients are refitted. Weighted gain removes this particular ranking failure. Lean: Fog.lean (conditional deterministic separation, maximum step, finite blocking-set budget invariant, exact coordinate minimization, support equivalence). No formal stochastic guarantee claimed by these lemmas.

### Concrete probabilistic example

One true z~N(6,1), SD 1; 100 null z~N(0,1), SD 10; all discovery projections independent, confirmation true z'~N(6,1) independent. Let event E require 4<=z_true<=8, z'_true>=4, every null |z|<4, at least 10 nulls |z|>.8. On E, every eligible null has gain >64, true gain <=64. Raw greedy first ten additions all miss the signal; threshold z²>=16 with independent same-direction confirmation finds exactly the true term. Let A=P(|Z|<4), B=P(.8<|Z|<4). Exact E probability = [Phi(2)-Phi(-2)] Phi(2) A^100 P(Bin(100,B/A)>=10) = .9268947385 (SciPy). Conditional design distributions assumed; confirmation all nulls need not be examined because none pass discovery. This illustrates a high-probability counterexample, not an empirical neural experiment. If finite columns are only approximately orthogonal, perturbation bounds and adaptive residual covariance are required.

### Asymptotic analytical extension (not Lean-verified)

For M independent null scores, fixed K, fixed SD ratio r>1, let t_M=sqrt(2 log(2 M log M)), delta_M=(log M)^(1/4), true standardized mean mu_M=t_M+delta_M. Threshold |z|>=t_M controls discovery false positives by 1/log M (Gaussian Chernoff/union bound). With probability tending to one true discovery and same-direction independent confirmation pass, and z_true<=b_M=t_M+2delta_M. Each null has probability P(|Z|>b_M/r)=M^(-1/r²+o(1)) by Gaussian tail asymptotics. Expected number M^(1-1/r²+o(1)) diverges; binomial concentration implies at least K with probability tending to one. Therefore raw greedy first K additions miss the true feature with probability tending to one, while feature evidence recovers it. No uniform impossibility claim: change to noise-weighted search, increase the budget, or use other moves and the result may disappear. The changing standardized signal can be realised by increasing sample information; it does not assert a fixed-sample limit for all datasets.

## 2. Exact population structural trap (simplified rational variant)

Let independent centred unit-variance A,B,U,V. Target A+B. Four supplied candidates A, B, P=A+B+U, Q=A+B-U+V. With coefficients a,b,p,q, population excess squared loss is

R=(1-a-p-q)^2+(1-b-p-q)^2+(p-q)^2+q².

Minimum risks (two-slot support, weights jointly and exactly optimized):
| support | minimum |
|---|---:|
| A,B | 0 |
| A,P or B,P | 1/2 |
| A,Q or B,Q | 2/3 |
| P,Q | 2/11 |

For a single slot P gives 2/3; other three minimum risks 1. Greedy first chooses P, then Q. Every single-support replacement of the proxy pair worsens even population risk. Thus a strict one-swap local minimum for a two-slot budget. No finite-sample noise is necessary. Exhaustive two-slot search solves it, and the full continuous coefficient space is convex; this is not failure of an exact global minimizer. This example is a rational variant of the earlier proxy benchmark, not its numerical data.

## 3. A self-abstracting escape using broad statistical memory

Store G=X^T X, h=X^T y, s=y^T y for the full available feature language, even when only two slots are executable. Memory.lean proves finite-sample SSE=s-2h^T w+w^T G w. This is sufficient for re-evaluating and jointly fitting every support in that language. It does not discover features outside that language.

In the proxy example the population Gram is positive definite: the four columns span the independent A,B,U,V directions. Joint conditional fitting across all four therefore identifies the unique zero-risk solution (1,1,0,0), rather than ranking proxies by marginal gain. Structural.lean proves uniqueness directly by the sum of squares. Temporarily expand the graph to four slots and follow w(t)=(t,t,(1-t)6/11,(1-t)4/11) for 0<=t<=1. Exact population risk is 2(1-t)^2/11, strictly below old risk at every t>0. At t=1 delete the zero proxy weights. This proves existence of a prediction-improving path and a concrete memory-based algorithm (full conditional fit, then remove zero-weight directions) within a supplied dictionary. Complexity temporarily increases; a complexity-penalized objective need not decrease along the path. Finite-sample fitting, independent confirmation, unknown nonlinear primitives and compact/sketched memory need further theory. No advantage over full regression, exhaustive search or features-first restart is claimed.

## 4. Next formal results

- General finite-dimensional Gram minimization/Schur complement and identifiability under nonorthogonal features.
- Probability of fog with independent scores (then correlated designs); actual budget-invariant greedy trace and risk bound.
- Statistical abstraction reduces dimensionality and can increase power; prove the projection risk identity, scalar propagation recurrence, then coupled graph thresholds.
- Define a discovery capacity with valid adaptive testing, private residuals and independent information. Prove when an abstraction strictly increases future discovery capacity rather than assume it.
- Compare self-reconstruction with full feature-first restart: current exact memory result establishes equivalence, not superiority.

## Build

From theory/: lake update; lake exe cache get; lake build. Toolchain and Mathlib pinned. The CI build is the authority for formal verification. No sorry or added axioms are intended. See the workflow result before describing proofs as machine-checked. Keep repository private.

## Extension: shared information and recursive fog escape

See [RECURSIVE_FOG.md](RECURSIVE_FOG.md) for a homogeneous-noise testing lower bound, anchor-based power separation, finite-horizon independent-query guarantee and deterministic coupled graph propagation. The preceding three modules passed CI at bf39d15. New Propagation.lean proofs have their own CI status; the Gaussian derivations remain analytical.

## Extension: recursively discovering invisible computations

[RECURSIVE_DISCOVERY.md](RECURSIVE_DISCOVERY.md) gives a Gaussian rectangular rank-one testing separation and a fixed-depth chain of unknown directions. Discovery.lean adds deterministic alignment and downstream population-risk certificates. The probability derivations are analytical; see CI for proof status.

## Extension: equal-dimensional collective abstraction

[COLLECTIVE_ABSTRACTION.md](COLLECTIVE_ABSTRACTION.md) derives a group-local testing lower bound and a constructive fixed-depth hierarchy with equal dimensions and no individually strong initial matrix. Collective.lean formalizes the deterministic alignment and scaling certificates; probability arguments remain analytical. Supplied group membership and all-data joint controls remain central limitations.

## Extension: interacting shared computations (optimisation strand)

[SHARED_COMPUTATION_TRAP.md](SHARED_COMPUTATION_TRAP.md) gives a nonzero, full-dimensional strict local minimum of a rank-one shared predictor and a paired sign rewrite that reduces the unchanged population objective. [SharedTrap.lean](SelfAbstraction/SharedTrap.lean) contains the deterministic certificates; check CI for compilation. This is distinct from statistical detectability and the earlier independent zero trap.

## Extension: anchor-preserving paths and supported particularisation

[ANCHOR_PATHS.md](ANCHOR_PATHS.md) derives a width-expansion path that preserves linear computational anchors and the convex objective chord for factorized predictors; [AnchorPaths.lean](SelfAbstraction/AnchorPaths.lean) contains algebraic certificates (see CI). The [anchor-path pilot](experiments/anchor_paths/README.md) shows why forced rank-one collapse is inappropriate when genuine intermediate structure is supported, and why independent confirmation is needed to prevent retaining noise. Exact anchors and the matrix family are supplied; joint rank-two learning is competitive on weaker partitions.

## Extension: conditional anchors and raw-input interaction discovery

[CONDITIONAL_ABSTRACTION.md](CONDITIONAL_ABSTRACTION.md) shows that genuine contextual distinctions can lie within shared feature spans; deleting those spans can erase signal. [CONDITIONAL_ANCHORS.md](CONDITIONAL_ANCHORS.md) links centered higher-order computations to anchor preservation and conditional least squares, with algebraic Lean certificates. The [raw-input interaction cascade experiments](experiments/interaction_cascade/README.md) compare sequential discovery, joint moments and direct joint least squares. The latter decisively wins on fresh seeds: staged discovery is not yet a superior complete learning algorithm. See CI for proof status.

## Learning spectrum: features-first, holistic and post-hoc abstraction

[LEARNING_SPECTRUM.md](LEARNING_SPECTRUM.md) treats self-abstraction as interleaved fitting and representational reconstruction between the two extremes, with post-hoc extraction as a limiting schedule. [PostHoc.lean](SelfAbstraction/PostHoc.lean) formalizes deterministic feature-span invariance and residual cross-moment reconstruction (see CI). The [learning-spectrum benchmark](experiments/learning_spectrum/README.md) shows that data-supported post-hoc repair and mid-training rewriting can match features-first plus joint fitting, but model-derived extraction alone cannot recover the missing features in this pilot. No general advantage over the two extremes is established.

## Evidence for an intermediate learning schedule: signal-induced masking

[SIGNAL_MASKING.md](SIGNAL_MASKING.md) gives an analytical variance calculation for weak feature evidence before and after independent nuisance fitting, and links it to the [masked-interactions benchmark](experiments/masked_interactions/README.md). With strong common signal, partial feature fitting followed by residual discovery and joint fitting beats tested one-pass features-first and restarted fixed-graph controls; lower masking is a negative control. No universal superiority or unique statistical mechanism claimed.

## Revisable guardrails and counterexamples

[REVERSIBLE_GUARDRAILS.md](REVERSIBLE_GUARDRAILS.md) describes counterexample-driven fragmentation, polishing, chipping, buffing and reassembly. The [guardrail edit experiment](experiments/guardrail_edits/README.md) tests conditional boundary revision and a corrupted reference, including negative controls and the failure of conservative editing in steep tails. Algebraic identities in BoundaryEdits.lean are subject to CI; a complete recursive architecture is not yet demonstrated.

## Recursive counterexample memory

[RECURSIVE_ICK.md](RECURSIVE_ICK.md) and the [multiround benchmark](experiments/recursive_ick/README.md) distinguish obsolete conditional evidence, dormant edits and permanent rejection. A permanent blacklist loses real distinctions; revalidation removes stale edits, while practical margins trade sensitivity for stability. Caching identical requests is not a statistical guarantee. EditLedger.lean contains elementary certificates; check CI.

## Sequence motif boundary revision

[Motif boundary pilot and fresh replication](experiments/motif_boundary_revision/REPLICATION.md): raw aligned sequence words, unknown motif identities and base-specific affinities, supplied gates. Reconsidering the old motif after discovery improves on frozen old motifs under overlap, but stronger broad joint fitting wins on fresh overlapping seeds. For separated motifs residual discovery is useful, with little benefit of editing the old shape. Independent predictive checks reject all no-second-motif expansions in these finite pilots. This is a restricted synthetic test, not real sequence-to-expression validation or evidence of universal superiority.
