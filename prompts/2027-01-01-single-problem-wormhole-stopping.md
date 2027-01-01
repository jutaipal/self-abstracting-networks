# Single-problem stopping with paid learning

1 January 2027 · OpenAI Codex (GPT-6) · Reasoning level unavailable

Continuation of [paid abstraction search](2027-01-01-optimal-wormhole-stopping.md). [Report](https://github.com/jutaipal/self-abstracting-networks/blob/eecc003393f8081d0991aeecbce7617b19b07be1/benchmarks/optimal_wormholes/SINGLE.md) on `optimal-wormhole-theory` from `b3d48cc4c92c5f99212b508d35dda4ab0e338589`. Main unchanged.

- Approved policy export and round trip `90dc9dbb540a0d512a2b1063fdd24d093c2b5592`
- Protocol `8a828339fd0db944449110f7dfe8175f4478ed5d`
- Interval game and data bound `799c3b3af0464e6b737e5acf043a8728db83fc72`
- Paid controller and proof of regret `2ce1ab11d0da88acf327ba52b2e8d36439834de0`
- Lean runs, raw checkpoints and audit `4bffd537ca49f43cae05891a5e6c73ed6084b4ff`
- Independent exhaustive tests, controls and report `eecc003393f8081d0991aeecbce7617b19b07be1`

## User prompt verbatim

```text
Yes, fix the export. Can you now derive when to stop from the data of a single problem itself, without historical traces, including the cost of learning when to stop? Lean4, test against exhaustive search and commit on the same branch.
```
