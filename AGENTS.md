# Research provenance and reproducibility

The purpose of these instructions is to preserve scientific reproducibility and distinguish human conceptual contributions from AI-generated research.

- Record all research-relevant user prompts verbatim in the `prompts` branch, including date, model and reasoning level where known. Do not reconstruct missing metadata.
- Associate prompts with corresponding research branches and commit hashes.
- Commit experimental code, parameters, random seeds, raw numerical results and interpretations, including negative results and failed hypotheses.
- Preserve intermediate results through incremental commits. Conduct new research on separate branches, leaving `main` unchanged unless explicitly authorised.
- Distinguish demonstrated results, theoretical predictions and speculation.
- Before completing a research task, verify that the corresponding prompts and research results have been committed. Report any failure to commit.

## Predictor research priorities

The goal is a correct, robust predictor that discovers and retains weak and rare mechanisms despite dominant signals. Prefer matrix operations and differentiable, reversible changes. Separate gathering evidence from allowing a feature to influence predictions. Treat additional information, memory and computation as explicit resources. Predictive correctness and mechanism recovery take priority over speed or compression. Ask before costly runs or escalation.

Keep two complementary tracks in every substantial architecture evaluation.

1. Use inexpensive toy models with known truth to isolate mechanisms, test counterexamples and distinguish lack of information from optimisation failure. Include rare and power-law features, masking and correlated decoys where relevant.
2. Test the same core hypothesis on PWM500 using DNA sequence inputs, real motif matrices and simulated expression. Compare de novo discovery with supplied motif or teacher information and state what each method sees. Report limitations of the simulator. A supplied dictionary cannot establish autonomous discovery.

Start small, preserve negative findings and record which track remains pending when a pilot fails or compute is unavailable. Avoid generalising from a toy result alone.

Report overall and rare-case error, signed sensitivity, specificity, feature acquisition and retention, and the rate and severity of catastrophic errors against a prespecified ground-truth threshold. Track these through learning. Compare strong baselines and ablations. Report sample efficiency, time and memory separately.

Use independent discovery, confirmation and test data, check leakage including shared origins, and include dependence-preserving permutations. Repeated checkpoints on the same examples do not supply independent confirmation. Re-evaluate historical features after representation changes and keep a path to reverse edits. Verify prior summaries against artifacts before relying on them.
