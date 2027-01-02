# Does exact scale invariance fix the density of exceptions?

2 January 2027 · [Predeclared comparison](PLAN.md) · [Lean proof](Density.lean) · [All expected costs](expected.csv) · [Earlier MDL threshold](../eight/README.md)

**No.** The same reversible binary operation preserves an entire family of distributions with different densities. It can select 4, 8, 16 or 32 children when combined with the earlier block code. In every nonconstant example tested, coding the subset of one positions directly was cheaper than every block size.

## A counterexample with no preferred spatial rank

At each step turn a pair (a,b) into its XOR and the original a. Keep the XOR as the coarse bit and a as detail. This change of variables is exactly reversible. The coarse stream alone need not preserve information.

If input bits are independent with one probability r, the next density is 2r(1−r). Its fixed points are 0 and 1/2. Independence is consequential here.

Instead let hidden site labels X be independent with one probability p. Write a bit Y on every link indicating whether its endpoints differ. Its one density is 2p(1−p). Adjacent link bits share an endpoint. Merging cancels this shared label,

\[
Y_{2i}\oplus Y_{2i+1}
=(X_{2i}\oplus X_{2i+1})\oplus(X_{2i+1}\oplus X_{2i+2})
=X_{2i}\oplus X_{2i+2}.
\]

The retained even-indexed labels have the same joint law as the original labels. Recursion preserves the probability of **every finite word**, for every depth and every choice of label weights. In particular, the link densities 30/256, 56/256 and 96/256 all persist under exactly the same transformation. The hidden labels generate the source. They are never supplied to the decoder.

[Lean](proof.log) checks 11 declarations. For integer label weights u,v with positive total S, the transition counts for one coarse link are S times the original counts. The theorem invariantWord proves the cross-multiplied equality for all finite sequences and depths. A word of length n has total weight S^(n+1) before blocking and S^(n·2^k+1) at depth k. The algebra also covers zero weights, with the probabilistic interpretation restricted to S > 0.

## What the previous code chooses

[Exact integer enumeration](costs.py) computes the distribution of the number of changes using the last hidden bit and cumulative change count. At each scale q it calculates the expected number of minority positions per block, then multiplies by 256/q. This uses linearity of expectation and does not assume independent blocks. One density and minority-exception density need not coincide. The constant-exception hypothesis in the earlier theorem need not hold.

| Hidden p, grid j/64 | Optimal children with the original rank label |
| --- | ---: |
| j = 0 | 256 |
| j = 1 | 32 |
| j = 2–3 | 16 |
| j = 4–7 | 8 |
| j = 8–32 | 4 |

These are minima of expected length before seeing the 256-bit record. Ranking uses exact fractions. The CSV rounds bits to six decimals. Each alternative pays the previous length, mode and model tags. The code is static and does not need p. The grid is a sensitivity test, with no physical prior over j.

- At p = 4/64, eight costs 195.000413 bits and sixteen costs 195.847991. With the same marginal link density of 15/128, independent bits favor sixteen. Equal-length or reversed rank labels also select sixteen for the correlated stream.
- At p = 5/64, all three rank-label conventions favor eight. Even here, the block code costs 220.812276 bits with the original label and the whole-record subset code costs 167.570721 bits.
- At all 32 nonzero settings the subset code beats the best original block code. At zero density the sparse code wins. The density is free even after demanding exact scale invariance. The winning block size is a description choice, with no measured spatial dimension assigned here.

[Kael's update](https://github.com/jutaipal/self-abstracting-networks/commit/34bc4d7c88d52d82195020506885f820ff961786) also compiled with Lean 4.16.0. It explicitly distinguishes dimension-free information accounting from the geometric premises selecting three. Its feasibility predicate asks for a number equal to kD. The constructive recovery and lower bound are in the [earlier lattice study](../dimension/README.md).

**Goal** — Predict exception density without choosing it. **Where I stopped** — Reversible recursion and exact scale invariance allow a free hidden bias. **Clues toward a solution** — Joint measurements of neighboring links can distinguish the correlated source from an independent one at the same density. **Likely unlock** — An independently motivated microscopic dynamics or constraint fixing the bias. **Smallest discriminating experiment** — Predict adjacent and more distant correlations from one measured density, then check them on another scale with no refit.

Run from this directory with Lean 4.16.0 and Python 3.12. The checker exhausts hidden strings through eight links for three weight ratios, verifies the original bitstream round trips and reproduces all 66 cost rows byte for byte.

```sh
nohup sh verify.sh > replay.log 2>&1
```

OpenAI Codex (GPT-6) · CPU only · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-density.md)
