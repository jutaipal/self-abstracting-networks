# Forecast calibration and source attribution

1 January 2027 · OpenAI Codex (GPT-6) · Reasoning level unspecified

Research branch [rsgl-replicated-graph-injection](https://github.com/jutaipal/self-abstracting-networks/blob/c993f03906f0e11d850bb5ec1a73584c75f247de/benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/FORECAST.md) · [Previous prompts](2027-01-01-radiation-covariates.md)

## User request

```text
Yes, fix the reader and rerun. Can you also fix H-ASA so that it detects the 16 planted positives without increasing false positives, and test whether it can distinguish detector effects from source effects? Commit on the same branch.
```

## Follow-up clarification

Assistant question

```text
I found a separate issue in the older 2015 correlation simulation. Its synthetic controls center each hour across days, while the actual measurements are centered within days. May I align the simulation and rerun that diagnostic? The new H-ASA tests and measured correlations are unaffected.
```

User answer

```text
Yes, correct that simulation too
```

## Research commits in order

- [0990f5d1e4b32aef42368b9e4fffd2526d48de6b](https://github.com/jutaipal/self-abstracting-networks/commit/0990f5d1e4b32aef42368b9e4fffd2526d48de6b) Read eligible raw spectra, record six-source rerun and freeze gate and attribution checks
- [d9618cda5cfe88dee8233c216a618d15bd976891](https://github.com/jutaipal/self-abstracting-networks/commit/d9618cda5cfe88dee8233c216a618d15bd976891) Calibrate H-ASA forecasts against blocked loss and both response directions, audit 512 new nulls
- [334d830fdc64f5a05d069e2961d71e361943d806](https://github.com/jutaipal/self-abstracting-networks/commit/334d830fdc64f5a05d069e2961d71e361943d806) Prove and test when crossed assignments identify source and detector effects
- [aeb5762e45fad16428ce29b94f23b56bca07eab7](https://github.com/jutaipal/self-abstracting-networks/commit/aeb5762e45fad16428ce29b94f23b56bca07eab7) Center simulated hourly readings within each day and verify all measured correlations remain identical
- [c993f03906f0e11d850bb5ec1a73584c75f247de](https://github.com/jutaipal/self-abstracting-networks/commit/c993f03906f0e11d850bb5ec1a73584c75f247de) Report forecast calibration, weak-signal failures and fixed-pair ambiguity
