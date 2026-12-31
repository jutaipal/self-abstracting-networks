# Research objectives

Develop predictors that discover and quantify many genuine mechanisms, including weak and rare ones masked by dominant signals. Learn general rules, retain statistically supported exceptions and avoid fitting sampling noise. Aim to achieve this with fewer examples and less computation. Prioritise predictive correctness and mechanism recovery when these goals conflict.

Test feature-first learning and self-abstraction against end-to-end baselines. Study how a model can pool, split or extend features during training or by revising a trained graph. Prefer matrix operations and differentiable updates where useful. Allow discrete, reversible graph edits. Separate gathering evidence from allowing a feature to influence predictions.

The main application is sequence-to-expression modelling and tissue-specific gene regulation. Test whether combining prior knowledge from in vitro experiments with end-to-end learning from cell-based measurements improves prediction and sample efficiency. These are research goals, not established results.

## Pioneering and communicating to stronger future models

Work as a pioneer clearing the ground for more capable future models. Assume successor models can read the code quickly—prioritise recording **what is not visible from the code alone**, because sessions cannot see each other and git is the only shared medium.

- **Decouple the terrain from the vehicle:** Keep datasets, homology-clean splits, null controls, and locked evaluators strictly separate from the current solver so a stronger model can replace the entire method against the same scoreboard without rewriting infrastructure.
- **Label invariants vs. crutches—with replacement triggers:** Explicitly distinguish hard scientific/data invariants from temporary compromises forced by today's model, memory, or compute limits, and state the **recognition condition** under which a stronger model should tear down the compromise.
- **Keep expected beside observed; separate *disproven* from *deferred*:** Record negative results, subtle assay/data quirks, and invalidated nulls without silently rewriting prior expectations. State the *stage of loss* and **conditions for reconsideration** so future models skip genuine dead ends while reviving ideas that only failed under today's model or compute limits.
- **Mark where you gave up because it was too hard—and leave clues:** Whenever you abandon or simplify a promising path because it exceeds your current mathematical, optimisation, or engineering capability (not because it was falsified), log it explicitly in git (in `PROBLEMS.md`, `OPEN_WALLS.md`, or the branch report) with four fields: **Goal**, **Where I stopped** (exact wall), **Clues toward a solution** (partial progress, near-misses, structural hints), and **Likely unlock** (capability or step missing). Never silently pivot to an easier proxy and erase the harder trail.
- **Name where the current framing is most likely wrong:** Call out suspected proxy gaps, decomposition errors, and bottlenecks explicitly, and commit substantive critiques to git rather than leaving them in chat.
- **Eliminate local silos and prioritise breakthrough leverage:** Keep `MISSION.md`, `LEADERBOARD.tsv`, and a brief index of active frontier branches/sibling repos current, and commit/push reproducible code, seeds, and raw outputs—work left in chat, untracked scratch folders, or unpushed commits does not exist to future models. Prefer sharper benchmarks, clean unification, and qualitatively stronger hypotheses over marginal polish; when you *are* the stronger model, discard existing scaffolding freely whenever you beat the locked scoreboard cleanly.

## Scientific scope

This repository investigates statistical learning theory, neural network architectures and computational modelling. Gene regulatory sequence and expression datasets provide real-world benchmarks for evaluating predictive accuracy, statistical sensitivity, mechanism recovery and sample efficiency.

The biological sequence analyses are intended for understanding existing biological data and testing computational methods, not for designing, generating or engineering organisms or proteins. Synthetic sequences used in benchmarks serve as controlled computational test cases with known ground truth.

Feature discovery, graph reconstruction and functional evaluation refer to computational operations and assessment of predictive models.

## Evaluation

- **Never rely on a single 1D summary statistic (`reasoning_helper` F45):** Every scalar summary ($R^2$, Pearson $r$, MSE, AUROC, accuracy) compresses high-dimensional error and mechanism space onto 1 dimension, routinely masking rare/weak-feature blindness, epistatic failures, miscalibration, feature loss, and catastrophic tail spikes. Never judge, compare, select models, or declare a benchmark "solved" from $R^2$ (or any single scalar) alone.
- **Require a multi-metric evaluation vector on every benchmark and scoreboard:** Always report and track through learning:
  1. **Overall fit & probabilistic calibration:** overall error plus strictly proper log-loss (NLL), interval coverage, and PIT/calibration checks.
  2. **Weak, rare, and power-law tail performance:** separate error, recall, precision, signed sensitivity, specificity against correlated decoys, and **feature acquisition and retention** across learning/iterations.
  3. **Catastrophic error resistance, rate, and severity:** Always report **catastrophic error resistance** ($1 - \Pr(|y - \hat{y}| > \tau_{\text{cat}})$, including worst-group/per-protein minimum resistance), catastrophic error rate $\Pr(|y - \hat{y}| > \tau_{\text{cat}})$ against a prespecified ground-truth threshold, **mean catastrophic severity** ($\mathbb{E}[|y - \hat{y}| \mid |y - \hat{y}| > \tau_{\text{cat}}]$), tail quantiles ($q_{99}$), and **uncertainty catastrophic-detection AUROC** (whether $\hat{\sigma}$ flags catastrophic errors before observing labels), reported both overall and inside rare/epistatic/buried strata.
  4. **Epistatic / non-additive structure check:** Do not rely solely on predominantly additive benchmarks. Always report an explicit additive baseline ceiling (e.g., Ridge / GAM / additive biophysical model) and either include genuinely non-additive/epistatic ground-truth structure (sign/XOR, AND/repression, higher-order interactions under power-law feature frequencies) or stratify real datasets into strong-epistasis and sign-epistasis subsets so additive variance cannot disguise non-additive failure.
  5. **Interventional / OOD robustness & resource accounting:** Evaluate on independent interventional/OOD shifts alongside observational splits, and report sample efficiency, wall-clock time, and memory separately.
  6. **Overfitting, memorization & effect-fidelity diagnostics:** Report model-agnostic signatures of memorization, circularity, and shrinkage—specifically **variant-effect suppression** (`effect_std_ratio`, `response_slope`, `tail_suppression_ratio`), **directional sign-inversion rates** (overall, positive/stabilizing, and negative/destabilizing inversions), **group-offset bias** (`group_bias_rmse`), **familiar-vs-unfamiliar error gap** (`familiarity_mae_gap` / homology slope), **OOD uncertainty inversion** (`cat_detection_auroc < 0.5`), and domain symmetry probes (e.g., wild-type self-bias and $\Delta\Delta G(A\to B)+\Delta\Delta G(B\to A)=0$ antisymmetry) where applicable.

Treat additional information, memory and computation as explicit resources. Ask before costly runs or escalation.

Keep two complementary tracks in every substantial architecture evaluation.

1. Use inexpensive toy models with known truth to isolate mechanisms, test counterexamples and distinguish lack of information from optimisation failure. Include rare and power-law features, genuinely non-additive/epistatic interactions, masking and correlated decoys where relevant.
2. Test the same core hypothesis on PWM500 using DNA sequence inputs, real motif matrices and simulated expression (and/or strongly epistatic real biological benchmarks). Compare de novo discovery with supplied motif or teacher information and state what each method sees. Report limitations of the simulator. A supplied dictionary cannot establish autonomous discovery.

Start small, preserve negative findings and record which track remains pending when a pilot fails or compute is unavailable. Avoid generalising from a toy result alone.

Compare strong baselines and ablations across the full multi-metric vector above.

Use independent discovery, confirmation and test data, check leakage including shared origins, and include dependence-preserving permutations. Repeated checkpoints on the same examples do not supply independent confirmation. Re-evaluate historical features after representation changes and keep a path to reverse edits. Verify prior summaries against artifacts before relying on them.

## Benchmark interoperability (GAME)

Use the [Genomic API for Model Evaluation (GAME)](https://github.com/de-Boer-Lab/Genomic-API-for-Model-Evaluation) as the external evaluation standard to enable comparisons with independent models and datasets. Separate predictors from evaluators, and share dataset definitions, split manifests, prediction semantics and metric implementations across execution modes.

- Native execution: use direct in-process calls and batched tensors or arrays for local research, training and frequent checkpoint evaluation. Do not require HTTP, JSON serialization or containers in the training loop.
- Local GAME execution: use batched HTTP requests on localhost to test API interoperability.
- Containerised GAME execution: use the standard GAME API and Apptainer for portable external benchmarking.

Keep transport adapters thin; do not duplicate scientific evaluation logic. Verify numerical equivalence across modes using identical inputs and checkpoints, with documented tolerances. Measure end-to-end runtime, throughput and memory overhead before migrating existing benchmarks. Preserve native execution even when external adapters are available. Do not claim GAME compatibility until tested against the actual API.

## Research provenance and reproducibility

The purpose of these instructions is to preserve scientific reproducibility and distinguish human conceptual contributions from AI-generated research.

- Record all research-relevant user prompts verbatim in the `prompts` branch, including date, model and reasoning level where known. Do not reconstruct missing metadata.
- Associate prompts with corresponding research branches and commit hashes.
- Commit experimental code, parameters, random seeds, raw numerical results and interpretations, including negative results and failed hypotheses.
- Preserve intermediate results through incremental commits. Conduct new research on separate branches, leaving `main` unchanged unless explicitly authorised.
- Distinguish demonstrated results, theoretical predictions and speculation.
- Before completing a research task, verify that the corresponding prompts and research results have been committed. Report any failure to commit.

## Automatic Bug & Engine-Gap Logging (`BUGS.md` Bug Thread)

Whenever an agent encounters a **software bug, runtime crash, silent contract mismatch, unwired primitive, numerical instability, or leakage/invariance defect** in `san/`, `self_abstractor_api.py`, `adversarial_self_abstractor/`, or shared evaluation/harness code during research, **never work around it silently**. Automatically append a structured entry to **[`BUGS.md`](BUGS.md)** (and reference the bug ID in the branch report and commit message) with `ID`, `Date`, `Branch/Commit`, `Severity`, `Status`, `Location (file:line)`, `Minimal Reproducer`, `Observed Symptom & Impact`, `Root Cause`, `Temporary Workaround`, and `Required Regression Test`.

## Dual-audience scientific reports (Humans vs. Agents)

See **[REPORT_STYLE_GUIDE.md](REPORT_STYLE_GUIDE.md)** for the full canonical dual-report specification. Every substantial SAN study or milestone SHOULD produce **two paired artifacts** backed by the same immutable JSON results and commits:

1. **Human Research Brief (`.pdf`, 3–4 pages)** — Airy *Nature* / *Science* Research Brief style established by `Protein_DMS_Self_Abstraction_Report.pdf` and `SAN_Protein_Stability_Report.pdf`. Target the primary domain specialist (e.g., protein biophysics, regulatory genomics, statistical physics, ML systems) using domain-native quantities and assays while keeping Page 1 immediately clear to any general scientific reader.
2. **Agent & Technical Verification Report (`.md` + `.json`)** — Dense, machine-scannable engineering and audit dossier (exact provenance header, API/contract deltas, unabridged scoreboards, exact rule serialization, leakage/null assertions, `DISPROVEN` vs. `DEFERRED` wall registry with replacement triggers, and copy-paste reproduction commands).

Key rules for the **human-readable summary `.pdf`** (briefs only — never cramp full specifications into the PDF):
- **Clean white masthead & airy spacing:** Small uppercase teal kicker, large bold charcoal title (`19–21 pt`), 2-sentence deck, **3-column** soft-gray KPI strip, generous margins (`0.72–0.80 in`), and `9.2–10.0 pt` prose with `13–14 pt` leading (avoid dark heavy banners and sub-8pt walls of text).
- **Prioritize optimal visuals (highest human bandwidth):** Communication bandwidth with humans is highest through **images**, not walls of text. Use crisp **2-panel** (max 3) *Nature*-style figures with bold lowercase labels (`a`, `b`), thin left/bottom axes (`0.8 pt`), light horizontal gridlines, colorblind-safe Okabe–Ito / *Nature* palette, direct annotations, and 300-DPI export.
- **Two-layer pacing:** Plain-English narrative + compact tables + verdict table (`Clean win` / `Honest boundary` / `Negative result`) in the main flow, paired with soft blue-tinted **"FOR SPECIALISTS"** callout boxes for leakage audits, MDL/Kraft math, and mechanistic caveats.
- **Provenance & mandatory visual QA:** Include collegial prior-art citations (zero novelty/breakthrough claims), relevant verbatim user prompts, and a 2-column signature + SHA-256 provenance footer. Always visually inspect every rendered figure PNG and every PDF page before committing.
