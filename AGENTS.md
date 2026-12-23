# Research objectives

Develop predictors that discover and quantify many genuine mechanisms, including weak and rare ones masked by dominant signals. Learn general rules, retain statistically supported exceptions and avoid fitting sampling noise. Aim to achieve this with fewer examples and less computation. Prioritise predictive correctness and mechanism recovery when these goals conflict.

Test feature-first learning and self-abstraction against end-to-end baselines. Study how a model can pool, split or extend features during training or by revising a trained graph. Prefer matrix operations and differentiable updates where useful. Allow discrete, reversible graph edits. Separate gathering evidence from allowing a feature to influence predictions.

The main application is sequence-to-expression modelling and tissue-specific gene regulation. Test whether combining prior knowledge from in vitro experiments with end-to-end learning from cell-based measurements improves prediction and sample efficiency. These are research goals, not established results.

## Scientific scope

This repository investigates statistical learning theory, neural network architectures and computational modelling. Gene regulatory sequence and expression datasets provide real-world benchmarks for evaluating predictive accuracy, statistical sensitivity, mechanism recovery and sample efficiency.

The biological sequence analyses are intended for understanding existing biological data and testing computational methods, not for designing, generating or engineering organisms or proteins. Synthetic sequences used in benchmarks serve as controlled computational test cases with known ground truth.

Feature discovery, graph reconstruction and functional evaluation refer to computational operations and assessment of predictive models.

## Evaluation

Treat additional information, memory and computation as explicit resources. Ask before costly runs or escalation.

Keep two complementary tracks in every substantial architecture evaluation.

1. Use inexpensive toy models with known truth to isolate mechanisms, test counterexamples and distinguish lack of information from optimisation failure. Include rare and power-law features, masking and correlated decoys where relevant.
2. Test the same core hypothesis on PWM500 using DNA sequence inputs, real motif matrices and simulated expression. Compare de novo discovery with supplied motif or teacher information and state what each method sees. Report limitations of the simulator. A supplied dictionary cannot establish autonomous discovery.

Start small, preserve negative findings and record which track remains pending when a pilot fails or compute is unavailable. Avoid generalising from a toy result alone.

Report overall and rare-case error, signed sensitivity, specificity, feature acquisition and retention, and the rate and severity of catastrophic errors against a prespecified ground-truth threshold. Track these through learning. Compare strong baselines and ablations. Report sample efficiency, time and memory separately.

Evaluate **variant-effect prediction separately from sequence-level prediction**: background-specific, approximately zero-mean prediction errors can cancel in aggregate sequence metrics yet yield large local differences between a sequence and its one-base mutant. Report held-out signed variant-effect accuracy, sensitivity to genuine motif-disrupting/creating variants, specificity and false-positive effect magnitude for mutations in feature-free or independently randomised regions, and catastrophic variant-effect errors. Include multiple independent background draws and training seeds; scan random backgrounds for chance motif gains, and distinguish functional perturbation effects from gradient-attribution mass. Good sequence-level loss or clean-looking attributions alone do not establish reliable variant effects.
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
