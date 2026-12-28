# Recursive Uncertainty-Aware Scientific Discovery System

> Extension of the `adversarial-self-abstractor` architecture into a closed-loop, recursive, uncertainty-aware scientific discovery system.
>
> **Architecture Overview:**
> ![Recursive Uncertainty-Aware Scientific Discovery Architecture](docs/recursive_discovery_architecture.png)

---

## Design Review Notes (Clarity & Correctness Refinements)

Before implementation, the specification below was reviewed for statistical, algorithmic, and experimental correctness. Six operational invariants are made explicit so the implementation stays rigorous and free of leakage or false confidence:

1. **Joint vs. Conditional Reference Distributions:** When experimental inputs $X$ are sampled or controlled while outputs $Y$ are measured, the generative model factors as $P_M(X, Y) = P_M(X)\,P_M(Y \mid X)$. Comparing $(X_{\text{real}}, Y_{\text{real}})$ against $(X_{\text{real}}, \hat{Y} \sim P_M(Y \mid X_{\text{real}}))$ isolates conditional mechanism, variance, interaction, and tail errors; comparing $X_{\text{real}}$ against $\hat{X} \sim P_M(X)$ tests covariate/support fidelity. Experimental data is the primary reference distribution; neural generators are optional auxiliary instruments.
2. **Strict Data Hygiene Across Recursive Rounds:** All generative fits, discriminator trainings, and residual models use `train` only; discriminator significance tests, model-revision MDL gates, and competing-hypothesis posterior weights use `dev` (with multiplicity-adjusted selection margins and negative-control calibration); `confirmation` remains untouched until milestone evaluation.
3. **Calibrated Discriminator Invention & Negative Controls:** Every newly invented discriminator must pass both (a) a **negative-control calibration check** (`Real_A vs Real_B` must stay near chance) and (b) an **out-of-sample statistical significance test** on `dev` (bootstrap/permutation lower bound above chance) before claiming falsification. Successful discriminators are archived in a persistent **regression bank** and re-evaluated after every model revision to prevent regressions.
4. **Out-of-Fold (OOF) Residual Modeling:** Independent residual predictors must be trained and scored on **cross-fitted out-of-fold residuals** $r_i^{\text{oof}} = y_i - \hat{f}_M^{(-k)}(x_i)$ rather than in-sample residuals, eliminating training-fit shrinkage bias and giving an unbiased estimate of reproducibly predictable residual variance.
5. **Operational 4-Way Uncertainty Decomposition (Where Identifiable):**
   - *Aleatoric / measurement noise & intrinsic stochasticity* ($\sigma^2_{\text{ale}}(x)$): heteroscedastic conditional variance model, anchored against replicate noise $\sigma^2_{\text{meas}}$ when available (explicitly noting that unobserved latent confounders $U$ appear as excess heteroscedastic/homoscedastic variance above $\sigma^2_{\text{meas}}$ until measured or intervened upon).
   - *Parameter uncertainty* ($\sigma^2_{\text{param}}(x)$): within-structure posterior covariance $\Sigma_\theta$ (Bayesian/Laplace/bootstrap) propagated to predictions.
   - *Structural uncertainty* ($\sigma^2_{\text{struct}}(x)$): posterior-weighted variance across maintained **competing plausible hypotheses** $\{M_1, \dots, M_K\}$, $\operatorname{Var}_{M \sim P(M \mid D)}[\mu_M(x)]$.
   - *Extrapolation / OOD uncertainty* ($u_{\text{ood}}(x)$): distance/density outside the observed training support (Mahalanobis / $k$-NN distance), kept separate because low parametric variance far outside support does not imply reliability.
6. **Progress-per-Unit-Cost Controller with Identifiability Saturation Gate:** Compute-only actions are cheaper than new experiments, so naive utility/cost ratios would loop forever on existing data unless bounded by **expected gain saturation**. When existing-data actions yield negligible expected gain while structural uncertainty (competing hypotheses indistinguishable on `dev`) or unresolvable residual/extrapolation uncertainty remains high, the controller explicitly recognizes that computation on existing data cannot resolve the uncertainty and selects **Acquire additional experimental data**.

---

## Objective

Develop increasingly accurate, compact and human-interpretable generative models of experimental data. The system must autonomously improve its explanations, invent stronger methods of falsification, identify unexplained residual structure and determine what additional experimental data would most efficiently resolve outstanding uncertainties.

## 1. Interpretable Generative Model

Fit an interpretable generative model to experimental input data and generate synthetic output data. The model must support prediction, sampling, uncertainty estimation and mechanistic interpretation.

Allow the AI to invent, revise, combine, specialise and eliminate mathematical operators, features, interactions and mechanisms. Prefer compact explanations and prevent memorisation or trivial input copying.

## 2. Adversarial Falsification

Train an unrestricted end-to-end AI classifier to distinguish experimental input data from generated output data.

- If classification succeeds on independent data, identify the responsible statistical structure, formulate interpretable explanations, implement candidate improvements and validate them.
- If classification fails, the AI must attempt to invent, write and evaluate substantially different discriminator algorithms, architectures, representations, objective functions and statistical tests.
- Preserve successful historical discriminators as regression tests.
- Use experimental data as the ultimate reference distribution. Neural generators are optional auxiliary instruments.

Both the generator and discriminator architectures must remain open to revision.

## 3. Residual Analysis

Systematically analyse everything the interpretable model fails to explain, including:

- Signed prediction residuals, conditional bias, heteroscedasticity and uncertainty calibration.
- Differences between observed and generated distributions, including higher-order dependencies, rare events and distribution tails.
- Residual associations with known features, previously unrecognised features, combinations, spatial relationships and experimental conditions.
- Cases where independent black-box models consistently outperform the interpretable model.
- Cases where the interpretable model outperforms black-box models, revealing potentially useful structural priors.

Train independent models to predict residuals from available inputs using out-of-fold predictions. Determine how much residual variation is reproducibly predictable and attempt to translate predictable residual structure into explicit mechanisms.

Do not assume that apparently random residuals are irreducible noise. They may reflect insufficient data, missing measurements, inadequate representations or insufficient discriminator capabilities.

## 4. Uncertainty and Experimental Design

Quantify uncertainty in predictions, parameters, inferred mechanisms and model structure. Distinguish, wherever identifiable:

- Measurement noise and intrinsic stochasticity.
- Parameter uncertainty arising from limited observations.
- Structural uncertainty arising from competing explanations.
- Uncertainty arising from extrapolation into poorly sampled regions.

Maintain competing plausible hypotheses. Actively search for observations and interventions under which their predictions diverge.

Generate concrete recommendations for additional experimental data, including new observations, perturbations, combinations, controls, replicates and improved measurements.

For each proposed experiment, report:

- What remains unknown and why existing data cannot resolve it.
- Which competing hypotheses would be distinguished.
- What each hypothesis predicts.
- What measurements and approximate sample sizes are required.
- Expected information gain, reduction in predictive uncertainty or decision loss, and experimental cost.
- Which outcomes would falsify the preferred explanation.

Balance exploration of unknown mechanisms with precise estimation of known mechanisms. Include rare but consequential events even when their contribution to average prediction error is small.

Where possible, generate candidate experimental inputs directly from the generative model and optimise them for discriminatory power, information gain and diversity.

## 5. Recursive Decision Process

At each iteration determine which action is expected to produce the greatest scientific progress per unit cost:

1. Improve the interpretable model.
2. Improve or invent a discriminator.
3. Extract structure from unexplained residuals.
4. Acquire additional experimental data.
5. Simplify the existing model without losing predictive or explanatory power.

Recognise when further computation on existing data is unlikely to resolve an uncertainty. Explicitly report when new experimental information is required.

## 6. Validation

Use independent training, development and untouched confirmation data. Account for adaptive hypothesis selection, repeated testing, correlated observations and indirect leakage. Include negative controls, deliberately introduced deficiencies, uncertainty calibration tests and comparisons against simpler approaches.

Evaluate experimental recommendations prospectively against random sampling and standard active-learning baselines at matched experimental budgets.

Failure to discriminate does not establish model correctness. Accurate prediction does not establish mechanistic uniqueness. Agreement between models does not establish low uncertainty when they share assumptions or training data.

## 7. Initial Benchmark

Start with an inexpensive synthetic system containing concealed mechanisms, rare interactions, measurement noise, missing variables and initially underdetermined parameters.

Demonstrate complete cycles in which:

- A discriminator exposes an omitted mechanism.
- An existing discriminator fails and a newly invented discriminator succeeds.
- Residual analysis reveals previously unrecognised predictive structure.
- The system correctly identifies a question that cannot be resolved using existing data.
- The system proposes new experiments that distinguish competing explanations more efficiently than random sampling.
- Incorporating the new observations improves mechanism recovery and calibrated prediction.

Keep ground truth inaccessible to the discovery system and available only to the independent evaluator.

Preserve code, prompts, seeds, intermediate models, raw results, negative findings and computational costs. Prioritise empirical demonstration before theoretical expansion. Submit promising findings for independent adversarial evaluation and do not self-certify novelty or breakthrough status.

**The ultimate objective is a system that can explain what it knows, identify what it gets wrong, determine what it does not know, and design the experiments needed to find out.**

---

## Implementation Map (`adversarial_self_abstractor/discovery_engine/`)

| Module | Design Section | Core Capabilities |
|---|---|---|
| [`discovery_engine/generative_model.py`](discovery_engine/generative_model.py) | §1, §4 | Symbolic/mechanistic interpretable generative model $P_M(X, Y)$ with operator invention/revision/composition/pruning, heteroscedastic variance head, Laplace parameter covariance, anti-copying memorization audit, and persistent `HypothesisPool` with 4-way uncertainty decomposition. |
| [`discovery_engine/discriminator_arena.py`](discovery_engine/discriminator_arena.py) | §2 | Direct `Real vs Generated` conditional/joint discriminators with progressive **discriminator invention** (linear $\to$ raw MLP $\to$ residual-space GBDT/RF $\to$ pairwise-interaction & tail-focused $\to$ multi-scale kernel MMD / energy-distance & quantile tests), negative-control (`Real vs Real`) calibration, and persistent **historical discriminator regression suite**. |
| [`discovery_engine/residual_analyzer.py`](discovery_engine/residual_analyzer.py) | §3 | Cross-fitted **out-of-fold (OOF)** independent residual predictors (Ridge, RandomForest, HistGradientBoosting, MLP), conditional bias, heteroscedasticity test, PIT/Z calibration, tail & rare-event discrepancy diagnostics, `AI_wins` vs `G_wins` structural-prior audit, and replicate-noise-floor diagnosis (flagging missing variables vs irreducible noise). |
| [`discovery_engine/experimental_design.py`](discovery_engine/experimental_design.py) | §4, §6 | Competing-hypothesis divergence + generative input optimization (evolutionary/CEM optimization over $P_M(X)$ support & counterfactual interventions) for EIG, discriminatory power, rare-event coverage, and diversity; full structured `ExperimentDossier` reports; matched-budget baselines (`random`, `uncertainty_sampling`, `qbc_disagreement`, `coreset_diversity`, `proposed_eig_discovery`). |
| [`discovery_engine/controller.py`](discovery_engine/controller.py) | §5 | Recursive progress-per-unit-cost controller selecting dynamically among all 5 actions, with explicit identifiability-saturation detection, multiplicity-adjusted MDL gating, and full cost/provenance/intermediate-model logging. |
| [`discovery_engine/synthetic_benchmark.py`](discovery_engine/synthetic_benchmark.py) | §6, §7 | Strictly isolated `HiddenSyntheticOracle` + `IndependentEvaluator` (ground truth inaccessible to discovery system) containing concealed mechanisms, rare interactions, heteroscedastic + measurement noise, unobserved latent variable, and initially underdetermined collinear/regime parameters; runs all 6 cycles + negative controls + deliberate-deficiency checks + prospective active-learning baselines. |
