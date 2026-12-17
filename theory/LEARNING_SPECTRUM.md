# Learning spectrum and post-hoc abstraction

The two extremes are features-first (construct computational identities, then fit their contributions) and holistic climbing (jointly optimize parameters and computational identities). Self-abstraction occupies the intermediate regime: fitting, extraction, structural proposals, acceptance, and continued fitting can be interleaved. Post-hoc extraction is a limiting schedule, not a separate theory. Extraction frequency, permitted graph changes, statistical evidence sources and joint fitting budget are independent design axes, not one literal scalar parameter.

## Three forms of post-hoc work

1. **Extraction/interpretation:** identify computations encoded in a trained function or its internal features, possibly simplify or reparameterize them without changing predictions.
2. **Supervised reconstruction:** extract model-derived candidates, then select and refit with observations. It can improve generalization but it is no longer model-only distillation.
3. **Residual discovery and repair:** exploit observed discrepancies or preserved statistical evidence not represented in the active graph, propose additional/replacement computations, then jointly fit and optionally continue self-abstraction.

A model may encode more in its internal weights than in its final output, so output distillation and internal extraction should not be conflated. Also, a parameter-level extraction procedure can construct new directions from prior knowledge. No universal impossibility claim is made for all post-hoc algorithms.

## A restricted information-loss theorem

If an existing first-layer bank W annihilates v, every downstream function of Wx alone is invariant along x+t v. A change of downstream representation cannot introduce dependence on that direction without adding a new input feature. This is a deterministic constraint, not a statement that gradients or weights never encode extra information.

For x~N(0,I), an orthogonal projector P onto the row span of W, and target centered quadratic f_T=x^T T x-tr(T) with T symmetric, the best squared-error predictor measurable with respect to Px is E[f_T|Px]=x^T PTP x-tr(PTP). Independence of the two Gaussian components proves this by taking the conditional expectation. Its irreducible population excess error is 2||T-PTP||_F^2; no function of Px alone can do better. This follows from the Gaussian fourth moment and the L2 conditional expectation projection. It is not a bound for an extraction that accesses raw x and labels and introduces new directions, or for non-Gaussian inputs without additional conditions. If the learned span contains all true directions the bound is zero, even though the current model may still implement the wrong computations.

## Statistical memory can restore the missing search space

For a fixed broad dictionary Phi, retain G=Phi^T Phi and h=Phi^T y. For current coefficients b, the conditional residual cross moment is exactly Phi^T(y-Phi b)=h-Gb. This supports discovery after holistic training, including proposals outside the currently executable graph, without retaining every observation. It is not a claim that fixed low-order moments suffice for arbitrary nonlinear feature families or that the required memory is small. Discovery, candidate selection, and confirmation need their own error and data budgets.

[PostHoc.lean](SelfAbstraction/PostHoc.lean) contains finite deterministic invariance and residual cross-moment identities; the Gaussian risk bound remains analytical. CI determines verification status.

## Experimental result

[Learning spectrum pilot](experiments/learning_spectrum/README.md): 24 datasets and 312 evaluations, with known quadratic family and gates, unknown eight shared directions. Frozen features-first, holistic learning, interleaved rewriting, post-hoc model-derived extraction, and supervised residual repair compared at fixed final width. Main heterogeneous power-law case: excess risk .38341 holistic, .37417 post model-derived extraction, .15803 post residual proposal, .08168 post residual plus joint fitting, .08175 mid rewrite, .08168 features-first plus joint fitting. Switching to a balanced noise-aware objective without graph rewrite yields .11363; gap driven largely by one seed. Short features-first plus joint fit already reaches .08169. These are exploratory, not proof of self-abstraction superiority. With uniform prevalence, reweighting alone matches the rewrite. Reusing B for adaptive selection does not give independent confirmation. The post-hoc repair uses original-data proposals too, so no unique warm-start benefit demonstrated. Source and summary verified; full runs in conversation archive and reproducible.

## Next decisive comparison

Use an unknown or changing computational language and a trained model that has acquired some useful features but not others. Compare fixed architecture and long/restarted holistic fitting, full features-first from the original observations, post-hoc output-only distillation, internal feature extraction, residual discovery, and repeated evidence-supported rewrites. Keep evidence, final complexity and compute matched where possible; report preservation of established computations, novel feature recovery, IID prediction, memory and temporary workspace. Test when previously learned abstractions permit discoveries that a one-pass features-first search cannot make. Preserve independently supported particulars; a model should not be forced to collapse merely because a residual test is underpowered.

## Follow-up: a positive separation under signal-induced masking

[SIGNAL_MASKING.md](SIGNAL_MASKING.md) and [masked-interactions benchmark](experiments/masked_interactions/README.md) demonstrate a restricted case where intermediate fitting improves subsequent discovery: strong common computation, weak contextual computations, same final width and observations. Partial fitting + residual discovery + joint optimisation achieves excess risk .18588 versus .42279 broad features-first + joint optimisation and .78827 best-of-three balanced holistic. Fresh ablation separates the residual proposal from anchor initialization. Broad features-first is competitive under weak masking; no blanket claim or proof against all joint/constructive alternatives.
