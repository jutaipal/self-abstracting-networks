# urHASA online noise inference and shared acquisition budget | 1 January 2027

Repository: jutaipal/self-abstracting-networks
Research branch: urHASA
Base: f8c91dd2ce80eb008292baffa1a98ddd8badf0c1
Previous prompt: [predictive calibration](2027-01-01-urhasa-calibration.md)
Model: OpenAI Codex (GPT-6)
Reasoning level: unspecified

## User follow-up, verbatim

```text
Yes, fix the baseline and rerun. Can urHASA derive the noise bound as it goes, without historical data, and decide how much of the same budget to spend on repeats vs new experiments given e? Lean4, test and commit on the same branch.
```

## Research commits

- b9aa6a27d7737687513a4c18c912626028969224 — UR-N02 repair and exact 90-row comparison
- d53732c397476273bc03ef406fdff4a273f771a4 — Lean 4 first-crossing risk, budget and optimal policy proofs
- 02674dac22ae263da439eb276d9c613303c094a8 — online binary API, unit tests and finite pilot protocol
- 42d175799ab58e704486f04da82251e2db466359 — independent oracle, policy replays and quota follow-up specification
- c382bda8364ac5ed7bc1ee545e7fc4badb5d0b62 — stronger fixed spending cap comparison, report and branch indices
