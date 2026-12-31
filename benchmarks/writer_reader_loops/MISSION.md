# Mission: Debugging the Writer–Reader Loop (`Math ⇄ Graph` Iterated Dynamics, Noise Geometry, Finite Representations & Wolfram Confluence)

## Verbatim User Prompts (All Prompts on This Branch — Zero Abbreviation)

### Prompt 1 (`2026-12-31T14:45:08Z`)

```text
can you debug the writer and reader with loops. from math to graph and back? play with it for a while, changing models, say 2 hours, then fix if you find bugs. Identify parts that are lost and think if they are relevant, and how the math relates to the initial math in that space. Is there a pattern, does it help the writer. it is bit like the Wolfram thing. if a piece is missing, write that first. commit in the end, regardless of success (negatives are good also to record)
```

### Prompt 2 (`2026-12-31T15:15:20Z`)

```text
please go on
```

### Prompt 3 (`2026-12-31T15:42:21Z`)

```text
can you test with different types of noise, then go on with the theory
```

### Prompt 4 (`2026-12-31T15:47:58Z`)

```text
do we need systematic representation error allowance also? since the representations are not equivalent, or are they? I do not want infinites, like 0.333...
```

### Prompt 5 (`2026-12-31T16:20:42Z`)

```text
OK, record the prompts, do you do that always, verbatim? some prompts seem abbreviated in the records
```

## Complete Session Archive

See [VERBATIM_PROMPTS.md](VERBATIM_PROMPTS.md) for the full programmatic byte-for-byte verbatim archive of every prompt across the entire session.

## Branch & Provenance
- Branch: `writer-reader-math-graph-loops` (branched from `hypersphere-math-graph@d93e9c2f`; `main` and all earlier branches untouched).
- Scope: v1/v2 12-model × 8-hop loop debugger & Wolfram gauge confluence (`Writer_Reader_Loops_Report.pdf`), v3 blind Weak-Form + F47 straddling bisection + autonomous `(T² + Residual)` self-debugger + 4 OOD models (`Writer_Reader_V3_Report.pdf`), and v4 6-noise unified theory + zero-infinite finite representations (`dyadic_b*`, `farey_q*`) + systematic representation error allowance `ε_rep` (`Writer_Reader_Noise_Theory_Report.pdf`), backed by 71 Lean 4.16.0 theorems (`0 sorry`) and `36/36` passing pytest tests.
