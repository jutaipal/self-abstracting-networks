# Research provenance and reproducibility

The purpose of these instructions is to preserve scientific reproducibility and distinguish human conceptual contributions from AI-generated research.

- Record all research-relevant user prompts verbatim in the `prompts` branch, including date, model and reasoning level where known. Do not reconstruct missing metadata.
- Associate prompts with corresponding research branches and commit hashes.
- Commit experimental code, parameters, random seeds, raw numerical results and interpretations, including negative results and failed hypotheses.
- Preserve intermediate results through incremental commits. Conduct new research on separate branches, leaving `main` unchanged unless explicitly authorised.
- Distinguish demonstrated results, theoretical predictions and speculation.
- Before completing a research task, verify that the corresponding prompts and research results have been committed. Report any failure to commit.
