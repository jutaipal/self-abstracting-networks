# Does a two-language description select eight children?

2 January 2027 · [Plan](PLAN.md) · [Lean selection theorem](Balance.lean) · [Realizable records](Records.lean) · [Exact output](results.json)

**No universal selection follows.** Under one lossless code, eight is the unique minimum for a calculable range of exception counts. Even imposing equal numbers of shared and local primitives allows every interior dyadic size to win on some record. Changing only the price of the model label can reverse the result on identical observations.

## The missing quantity is observable in the model

Take N = 2ᵖ binary values in a fixed order. A candidate d from 1 through p groups them into B = N/q blocks, q = 2ᵈ. Each block represents one coarse cell. The [earlier lattice result](../dimension/README.md) justifies d bits per arbitrary child address under scaled translation symmetry. That premise is separate from MDL. Binary observations alone supply no physical evidence for a particular partition or spatial rank.

Following [Kael's shared-pattern and local-exception idea](https://github.com/jutaipal/self-abstracting-networks/blob/731a7c0b2e89090ce4922c667f8cae75cd6a46b5/adversarial_self_abstractor/proofs/UnreasonableEffectivenessTwoLanguageBalanceTheory.lean), a shared constant predicts each block. Encode the majority sign in one bit. Send each exceptional address with a leading one and finish the block with a zero. The rank label is d−1 ones followed by zero. A shared length and mode header H costs 10 bits for N = 256. All model-specific fields are counted under one fixed decoder. No fitted parameters or residual stream are supplied for free.

If E is the same number of exceptions at every scale, total bits are

\[
L(d)=H+d+2N/2^d+(d+1)E.
\]

Doubling the group size saves B bits of block overhead, adds one bit to each exceptional address and costs one more model bit. The change **E + 1 − B** increases as the group size grows. Comparing both neighbors therefore settles the global optimum for an interior rank.

\[
\boxed{\text{Eight wins uniquely}\quad\Longleftrightarrow\quad N/8<E+1<N/4.}
\]

For 256 sites that means 32 through 62 exceptions inclusive. Endpoint equalities give ties. The theorem assumes p > 3 and invariant E. When E varies the checker computes the actual lengths at all scales.

## Counterexamples with exact balance

Interpret balance as one shared primitive per block and equally many local primitives in total, so E = B at the winning scale. For any 1 < d < p, set E = 2ᵖ⁻ᵈ. Then B < E+1 < 2B. [Balance.actualRecord](Records.lean) constructs binary records from adjacent 00 and 10 pairs. No aligned block has more than half ones. Each scale therefore has the same exception count. **All competitors encode the same ordered record** for each comparison. These examples vary data across comparisons to test necessity. They do not predict the exception count of nature.

If balance instead means equal bit expenditure on block framing and local exceptions, excluding the rank label, then 2B = (d+1)E. The theorem equalBits shows that this excludes a strict interior optimum under this protocol. Equal numbers of primitive uses and equal numbers of paid bits are different hypotheses.

## Bitstream checks

The [checker](check.py) verifies encode/decode equality. The first three examples below are a post hoc control on the sparse family. Flipping the second half of each record makes both background signs matter. This single change point stays fixed across examples. Here E stays constant through 128-site groups and rises at 256. Every candidate is priced directly.

| Local exceptions at winner | Shared blocks | Winning children | Total bits | Cheapest of four controls |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 8 | 205 | 266 |
| 16 | 16 | 16 | 126 | 266 |
| 8 | 8 | 32 | 79 | 266 |

On the first row, eight costs 205 bits and sixteen costs 206. With a three-bit label for each rank both cost 205. A reversed unary label makes sixteen win 207 to 208. The three label conventions are separate fixed languages. Selecting the convention after seeing data would require charging that choice.

**Negative controls.** For the original one-background 32-exception record, an enumerative code for the complete subset of locations costs 156 bits, beating the 205-bit winner among two-language blocks. Literal bits win on the seeded noise example, 266 versus 392. All four controls include the length and mode tags. The alternatives are literal, exact periodic template, whole-record sparse addresses and subset rank. They are a limited comparison class. Other multiscale or run-length codes could change the answer.

An exhaustive scan of all 65,536 binary strings of length 16 found 514 with a unique eight-child winner within the block family. Of these, 274 also strictly beat all four controls. Four children won uniquely on 33,836 records, of which 204 beat all controls. These are combinatorial counts, with no empirical prior on physical laws. Seed 872401 covers the 256-site examples, count-preserving shuffles and noise.

## Scope and replay

[Seventeen Lean checks](proof.log) cover the price arithmetic, optimality, realizability and compatibility with the previous spatial models. Python independently constructs actual streams. Standard Lean axioms including classical choice occur. Run from this directory with Lean 4.16.0 and Python 3.12, without external datasets.

```sh
nohup sh verify.sh > replay.log 2>&1
```

**Goal** — Identify spatial rank from a physical principle. **Where I stopped** — Both the exception density and the representation price affect the result. **Clues toward a solution** — A winner well inside a threshold can survive all three rank labels, as in the 40-exception control. **Likely unlock** — A separately justified physical distribution of defects and a way to measure the set of distinguishable motions without choosing a lattice rank. **Smallest discriminating experiment** — Freeze the code and physical measurement procedure, then compare predicted child counts with responses to held-out displacements at multiple scales.

OpenAI Codex (GPT-6) · CPU only · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-eight.md)
