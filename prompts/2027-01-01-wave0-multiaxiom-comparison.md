# Comparing reversible removal and multi-axiom MDL

1 January 2027. Codex, GPT-6. Reasoning level unavailable.
Research branch `optimal-wormhole-theory`. Prior discussion in [Wave 0 and primitive sieve](2027-01-01-wave0-instrument-primitive-sieve.md).
Comparator from `urHASA-primitive-sieve` at `a610fe019b8f160690f7d9ad932c3b54e1f0d81c`.

## Research commits

- Protocol and implementation pins `a1885e8f9014f86d35872007e5986bc2083c6f2e`
- Paired search and complete fixed-fit scores `f862c05897e12f50a9b33d863c1bce028a87bb66`
- Matched seed control, exact refits and Lean archive certificate `e9f3c3defacede7ea349de519a07e7ac85fd2a62`
- Approved matched-batch check, results and report `119d1b880426871366def57db1a1492ce03083e3`

## User prompt verbatim

```text
OK, try that, compare to the multiple axiom set MDL approach the other thread is trying
```

## Control correction

Assistant question

```text
The main comparison reproduced exactly. My extra zero-column control checked bitwise equality after changing the prediction batch size. Two CO runs differed by 2.2 × 10⁻¹⁶ with identical RMSE. Your coding instructions ask for approval before corrections. May I match the original batch size in this control and rerun it?
```

User reply verbatim

```text
Yes, fix the control and rerun
```
