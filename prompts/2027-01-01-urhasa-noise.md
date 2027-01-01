# urHASA with incomplete observations and adaptive experiment design | 1 January 2027

Repository: jutaipal/self-abstracting-networks
Research branch: urHASA
Base: e0cbb45e29595de68495887b20969043ce5cb7ad
Previous prompt: [common-language discovery](2027-01-01-urhasa-common-discovery.md)
Model: OpenAI Codex (GPT-6)
Reasoning level: unspecified

## User follow-up, verbatim

```text
OK, can you extend urHASA to incomplete and noisy data, and derive which experiments to do to maximise the common language given a fixed budget and allowed error e? Theory first in Lean4, then test and commit on the same branch.
```

## Research commits

- e74d860840a845b7875d598e1aa996972878e1b4 — Lean 4 observation model, robust coverage and optimal adaptive policy
- 0fcaf5a04c5b2b828a7cb060bac0a836dc414c65 — implementation, regression tests and pilot protocol
- 3e26a5982cd98253e6452f856231a98fb2b1040a — independent oracle, complete experiment traces, controls and numerical results
- a967c68cb57e6477624ccd043f3e7403d3379f17 — two-bit repetition proof, verification audit, report, replay and branch indices
