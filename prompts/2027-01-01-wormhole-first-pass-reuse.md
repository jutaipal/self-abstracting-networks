# First-pass reuse and whole-block calibration

1 January 2027 · OpenAI Codex (GPT-6) · Reasoning level unavailable

Continuation of [deeper search](2027-01-01-wormhole-deeper-search.md). [Research report](https://github.com/jutaipal/self-abstracting-networks/blob/58434a909b552c0e6c7eb24e13ad014410fd0cc7/benchmarks/optimal_wormholes/REUSE.md) on `optimal-wormhole-theory` from `76ef75db9b21dfa07a1115c1d5dd361179c5b897`. No changes to main by this work.

- Evaluation protocol `9fdca4dbbbf579817d0f0eefbb31731401a74004`
- Joint residual summary and proof `128e001f955ee661c2afbaca4c6272e8170f5be9`
- Exhaustive costs, paired results and checks `89f742de54ffd118026aec267a0e6e18b335063d`
- Wave 0 with grouped Semantic Composer `9f6542002e82ff73e376e9b5900b3112b18d167a`
- Direct deployment proof, transfer bound and timings `de7202bc06508bc7c4471550ddfc054697efa944`
- Aligned and re-paired controls `c998325c167dfefa40c44172c45993bdda04d54b`
- Report and benchmark index `58434a909b552c0e6c7eb24e13ad014410fd0cc7`

## User prompts verbatim

```text
OK, can you use information already computed in the first pass to decide when to search deeper? Lean4, test against exhaustive search and see if you can keep all 5 recoveries and 161 wins without increasing mean cost. Commit on the same branch.
```

```text
look also into composable science, wave0 needs to respect that probably, ingest large chunks of data whole, then use the SC to calibrate
```

```text
taking single datapoints is futile, takes too long, see the theorems
```
