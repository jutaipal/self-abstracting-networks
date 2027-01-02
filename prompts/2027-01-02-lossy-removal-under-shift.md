# Lossy removal and distribution shift

2 January 2027. Codex, GPT-6. Reasoning level unavailable.
Research branch `optimal-wormhole-theory`. This reply approves the proof repair from [the earlier prompt](2027-01-02-joint-primitive-discovery-execution.md).

## User prompt verbatim

```text
Yes, fix the proof and rerun. Can you derive in Lean4 from training data alone when lossy removal is safe under distribution shift, given a fixed compute budget and allowed error e? Test on fresh real data and commit on the same branch.
```

## Research commits

- Case split and complete native Lean and Beijing replay `5f03e8d5ae899f735d375484f499827e29bac949`
- Pre-registration `e494bc0f94ca04a3354b9f3fee5948ce7f966ac8`
- Lean proof, driver and frozen choices `4a272e6fa3758e2e7782e79d927e10bcdb8cba24`
- Held-out results and controls `53b851115f0f44a1642975f9685b9c06103247e8`
- Prior failure replay, reproducibility and report `2ec20d2e5dcfe2ae0db17443425fa6cbd0bf76fd`
