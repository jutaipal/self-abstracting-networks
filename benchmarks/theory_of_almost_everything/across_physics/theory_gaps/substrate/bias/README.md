# Does microscopic time evolution determine the bias?

2 January 2027 · [Plan](PLAN.md) · [Lean](Dynamics.lean) · [All costs](orbits.csv) · [Earlier spatial invariance](../density/README.md)

**A fully specified dynamics can constrain the bias. Reversibility alone does not force eight spatial alternatives.** For a natural time update using the previous XOR rule, the only full-support stationary independent binary law is fair. Four spatial alternatives then beat eight. Allowing correlations, even that same time update admits different biases.

## Binary dynamics

Take a finite binary configuration with n bits. Give each zero weight u and each one weight v, both positive. Under an independent, identically distributed law, a configuration with j ones has probability proportional to u^(n−j) v^j. A permutation preserves this law exactly when every transition connects equal masses.

[The dichotomy theorem](Dynamics.lean) proves this condition holds iff the weights are equal or every step conserves the number of ones. A swap therefore allows any bias. If even one step changes the number of ones, only p = 1/2 survives in this family. The two-bit map (x,y) → (x XOR y,x) is invertible and changes the count. This treats the spatial rule as a candidate time step, an additional hypothesis. Stationarity is an invariant ensemble condition. It does not imply convergence to equilibrium from any initial state.

**Counterexample without independence.** The same pair map fixes 00 and cycles through the other three states. Weights (a,b,b,b) are stationary with marginal 2b/(a+3b). The relative weight of the two orbits remains free. All 24 reversible two-bit updates were checked numerically. Two preserve the count and 22 change it.

With fair independent labels every link word has two equally weighted preimages, distinguished by the starting label. The 256 link bits are themselves fair and independent. Under the [previous code](../eight/README.md), four-site blocks give 80 expected exceptions across the record and eight-site blocks give 93. Lean checks the exact expected prices of **380 versus 449 bits** by enumerating the minority counts for each block. Literal transmission costs 266 bits. No spatial rank is supplied by the time update.

## Can a unique stationary ensemble give eight?

Consider a reversible counter that visits all strings of 257 base-K digits by cyclic increment. The invariant probability is uniform over the single orbit. All digit strings occur once, so the digits at a uniform phase are independent and uniform. A detector marking m symbols per digit has bias p = m/K. Unlike choosing an initial bias, this derives one from the specified dynamics and observation rule. K counts local temporal symbols, with no identification between K and spatial branching. This counter is a finite mathematical countermodel with potentially long carries.

For one marked symbol, the [exact sweep](sweep.py) over K = 2 through 32 gives the following expected length minima within the block family.

| Temporal alphabet K | Preferred spatial alternatives |
| --- | ---: |
| 2–9 | 4 |
| 10–16 | 8 |
| 17–32 | 16 |

Hold K = 12 fixed. One marked symbol gives eight alternatives at 229.05 bits. Two marked symbols on the identical orbit give four at 308.89 bits. Both choices survive all three rank-label conventions. A code indexing the entire subset of one positions costs 173.19 and 233.40 bits respectively. Across all 62 settings no block winner beats both the literal and subset controls. These are expected static message lengths under shared decoders. They do not price a simulator of the source.

[Thirteen Lean declarations](proof.log) cover the binary theorem, counterexamples, fair-link price comparison, cyclic inverse, invariant weights and marked residue counts. Python tests every four-digit configuration for K = 2 through 8 and uses exact integer count distributions and rational comparisons for the 256-link sweep. Output lengths are rounded to six decimals. No sampling, astronomical enumeration or empirical physics data were needed.

**Goal** — Select a spatial rank from time evolution. **Where I stopped** — The stationary law can be unique while observable bias still depends on readout. **Clues toward a solution** — A conserved population leaves an initial-condition parameter. Distinct orbit weights can do the same. **Likely unlock** — A physically motivated observable fixed independently of the target rank. **Smallest discriminating experiment** — Freeze that observable, then test rank stability when the time update changes while its symmetries remain fixed.

Reproduce here with Lean 4.16.0 and Python 3.12.

```sh
nohup sh verify.sh > replay.log 2>&1
```

OpenAI Codex (GPT-6) · CPU only · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-bias.md)
