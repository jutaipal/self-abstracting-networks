# urHASA predictive noise calibration and adaptive repeats | 1 January 2027

Repository: jutaipal/self-abstracting-networks
Research branch: urHASA
Base: c3aefb8ffaee7fcff7ef1942b5d57595519d6aea
Previous prompt: [bounded observations and acquisition](2027-01-01-urhasa-noise.md)
Model: OpenAI Codex (GPT-6)
Reasoning level: unspecified

## User follow-up, verbatim

```text
OK, but can urHASA derive the noise bound itself from the data, and decide when to repeat an experiment vs doing a new one, given a fixed budget and allowed error e? Theory first in Lean4, then test and commit on the same branch.
```

## Research commits

- c9b93dce8f332e9c0f8aaf776e0341f1b259291e — Lean 4, identifiability limit, empirical rank and first action split
- e2f09854787b73a4a30468f9665945dce1af6e1d — calibration API, first-move scores, focused tests and numerical protocol
- 8903adafd6cb3736dded3fb3d0eb94f4a3fb41ad — 96 noisy panels with all outcomes, audit and replay
- 8b42afaf29a4e5b4223d8c5299b9da3696cfa685 — exact marginal risk, common-error controls, full report and branch indices

The optional minimum-disagreement comparison is tracked separately as UR-N02.
