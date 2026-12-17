# Counterexample-driven revisable guardrails ("ick")

Self-abstraction recursively generates constraints for subsequent learning. These constraints are statistically supported hypotheses, not immutable boundaries. Discovering a new feature should trigger conditional reassessment of existing features, even of the reference core. A reproducible contradiction can propose chipping away unsupported support, buffing by extending shared support, polishing shape or amplitude, fragmenting a general rule into conditional rules, or reassembling fragments with demonstrated equivalence. A single residual is not enough. Distinguish noise, omitted computations, wrong fitted coefficients, and genuinely wrong feature identities.

## Algebra and evidence

Let g denote an old feature and c a supported subfeature. If c is a subset indicator of g, a conditional correction beta*g + delta*c can be written as beta*(g-c) + (beta+delta)*c. The old model is recovered by delta=0. At delta=-beta, the particular part is removed; positive correction can strengthen it. For disjoint support, a new part can be tied to the old coefficient to extend the rule. These are exact reparameterizations; they alone do not improve prediction. Savings require supported tying, and discrete description cost must be charged. A freely fitted correction and fragment can be functionally identical.

For Y=a_g+b_g H+epsilon, E[Y|g]=a_g+b_g E[H|g]. Marginal contradictions can arise solely from variation in H prevalence, even if a_g and b_g are constant. Discovering H can therefore both expose genuine boundary errors and remove apparent errors. Test conditional effects and refit the old and new features together. When predictors overlap, use conditional Gram/covariance information, not destructive orthogonal projection alone.

If two scalar effects a,b occur with positive weights p,q, the squared-error cost of forcing a shared coefficient is p*q/(p+q)*(a-b)^2. The exact cross-multiplied variance identity in Lean avoids divisions. Reassembly must establish practical equivalence at useful predictive tolerance, not just fail to reject a difference. Conversely an underpowered test should leave a potential distinction unresolved in memory, not force contraction.

## Proposed recursive cycle

1. Discover a feature and its uncertainty; retain sufficient statistics or suitable broad evidence.
2. Fit its contribution jointly with existing features.
3. Re-evaluate the residual and conditional evidence on both sides of old feature boundaries and in their cores.
4. Generate competing local split, extension, removal, polish and merge proposals, including no change; use independently supported low-dimensional contrasts and penalize extra description length. Keep temporary expansion reversible.
5. Confirm on independent or otherwise valid adaptive evidence; only accept supported distinctions or practically equivalent ties. Refit and check prediction. Allocate error budgets over rounds (e.g. summable alpha_t) and across candidates; do not treat reused observations as fresh.
6. Retain the prior representation and rejected proposals with the evidence, conditioning context and uncertainty. Avoid oscillation on the same evidence; a newly discovered feature can change the conditioning and justify re-testing on fresh evidence. No permanent blacklist of hypotheses.

This is a proposed architecture, not a complete implemented multiround learner. A wrong reference core can cause systematic false challenges to true parts; multiple alternative cores and robust conditional contrasts are necessary. If no stable core can be identified, preserve alternatives instead of forcing an abstraction.

## Executed pilot

See [guardrail edits](experiments/guardrail_edits/README.md): 240 datasets, 2160 evaluations. At prevalence exponent 1.3 the editable learner detects all eight genuine changes on all 20 seeds, and beats frozen and outside-only additions. It is nearly identical in prediction to confirmed additive corrections, with modest coefficient tying. Marginal edits before conditioning on a new feature falsely challenge correct boundaries. A corrupted reference causes five false challenges per run; A-only reselection of the reference recovers all nine genuine changes under this condition. Steeper prevalence makes reference selection and conservative tests less reliable, and joint shrinkage outperforms editing there. No universal superiority. The core/variant/predicate language is supplied, so testing learned continuous or motif feature boundaries remains open.

The positive results are in the statistical/representation-selection strand; they do not prove a gradient-descent trap. The algebraic edit identities link to the optimisation strand by providing reversible equivalent starting representations. The new Lean module formalizes those identities, not the statistical calibration or a convergence guarantee.

## Multi-round follow-up

[RECURSIVE_ICK.md](RECURSIVE_ICK.md) tests the conditional memory and revision mechanism in a controlled Gaussian experiment. Keep old hypotheses in memory, but revalidate active corrections when the conditioning changes. A permanent blacklist can obstruct real discovery. A practical margin gives a no-conflicting-certificates result for a fixed estimand under simultaneous coverage, but may miss genuine weak effects.
