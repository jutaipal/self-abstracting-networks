# Does a shortest pair of explanations settle a field?

Finite theory note, 2027-01-01 · [Previous question about physical theories](GEOMETRY_AS_COMPRESSION.md)

**Short answer.** Optimal compression certifies a property of a code, a catalog and a body of observations. Whether it settles a scientific question depends on what the surviving explanations say about the next observation. The distinction applies both to two complementary specialists used together and to two competing explanations tied for first place.

## An exact counterexample

Two inputs indicate whether two switches are on. The observations are as follows.

| First | Second | Observed | At least one on (OR) | Exactly one on (XOR) |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 1 | 1 |
| 0 | 1 | 1 | 1 | 1 |
| 1 | 1 | unknown | **1** | **0** |

On the first three rows no deterministic rule using just one input can fit perfectly. Both fitted combinations are necessary in the sense that both of their inputs matter. They make opposite predictions on the one remaining input. A single targeted test distinguishes them. More repeats of the first three conditions alone cannot do so.

Here is an explicit two-part minimum description length (MDL) comparison. Fix the following catalog before seeing labels. Sender and receiver know the design, number and order of rows. The first layout uses these prefix headers.

| Model | Header | Total bits on the three measured rows |
|---|---|---:|
| First switch | 00 | 6 |
| Second switch | 01 | 6 |
| OR | 100 | 4 |
| XOR | 101 | 4 |
| Raw fallback | 11 | 5 |

For a predictive model append 0 if it fits exactly, otherwise append 1 and every label. The raw fallback always appends all labels. Given the header and design this decodes exactly. The header choices are prefix-free and each payload has a determined length after at most one flag. Every shortest description uses both input rules. This is an optimality claim only within this fixed code. In particular the raw fallback has a header too. The tiny example alone does not establish a statistically impressive saving against an untagged three-bit baseline.

**Even uniqueness does not rescue the inference.** In a second code, specified in advance, replace 101 with 1010. OR becomes uniquely optimal. An XOR world gives exactly the same observations, so the unique winner can be wrong. On adding the fourth row, the correct joint rule wins strictly under this second code in either world. For any deterministic next-outcome rule, the observed input to that rule is the same in the two worlds. It must fail in at least one. A randomized rule has worst-case error at least 1/2, since its two error probabilities sum to one.

[OptimalYetOpen.lean](OptimalYetOpen.lean) checks the header property, explicit bit totals, the two minimizing combinations, the unique-winner reversal and the deterministic counterexample. [Verification](OptimalYetOpen-verification.txt). The proof concerns simple predictive components. It does not posit that Boolean gates are independent logical foundations. For a related empirical question see Marx, Calmon and Ustun, [Predictive Multiplicity in Classification](https://proceedings.mlr.press/v119/marx20a.html).
