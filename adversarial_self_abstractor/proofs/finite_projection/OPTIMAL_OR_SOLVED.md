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

On the first three rows no deterministic rule using just one input can fit perfectly. Each of the two fitted combinations needs both inputs. They make opposite predictions on the one remaining input. A single targeted test distinguishes them. More repeats of the first three conditions alone cannot do so.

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

## Exactly when two descriptions beat one

A separate question concerns using two specialists together. Fix tasks i with integer multiplicities w_i. Allow the same domain, error and data contract. Suppose the two residual or payload costs a_i and b_i are in bits, and assigning each task to the cheaper solver is permissible. Count the description of that assignment, the implementation of both solvers, any common structure and all translation costs in h. If assignments have different prices, h here is the actual bill for this particular assignment. Minimizing the full cost might then require a different assignment. The standalone installations cost c_A and c_B.

    J_A  = c_A + Σ w_i a_i
    J_B  = c_B + Σ w_i b_i
    J_AB = h   + Σ w_i min(a_i,b_i)

Define G_B = Σ w_i max(a_i−b_i,0), the savings from having B available alongside A. Define G_A symmetrically. Subtracting the costs gives the exact criterion

    J_AB < min(J_A,J_B)    iff    h < min(c_A+G_B, c_B+G_A).

When h = c_A+c_B+r, this says G_B > c_B+r and G_A > c_A+r. Both specialists must earn back their own price and the interface relative to the opposite solo baseline. This is a statement about improvements of any size. Neither specialist has to be incapable of solving the other's tasks. Beating the two components does not exclude a different single code or a three-part code. Compare the pair directly with every remaining rival in the declared menu. A nominally single interpreter can always simulate the pair if unrestricted. To count irreducible descriptions one must specify how that interpreter and all embedded modules are priced.

### An explicit finite regime

For a workload of n blocks consider four allowed codes with bit totals

    A alone or B alone   2 + 8n
    A and B together     8 + 3n
    Joint code U        32 + 2n

The pair is the strict winner exactly for **2 ≤ n < 24**. At 24 the pair ties U. For larger workloads U wins. Thus a lower per-block rate in U can coexist with an intermediate range over which buying two specialists is cheaper. These are illustrative coding prices. The example does not measure the cost of any physical theory.

A lossless implementation exists. Fix the block count as common information. Each block is an ordered pair of six-bit words. Give A, B, AB and U distinct two-bit tags. AB carries six additional setup bits and U thirty. Fix setup prices before the data. A codes the all-zero word with 0 and other words with 1 followed by six raw bits. B does the same with the all-one word. AB sends one routing bit per block to specify which of the two words is encoded by A and uses B for the other. U uses 00 and 01 for the two orders of the all-zero and all-one words, and 1 followed by the twelve raw bits otherwise. On blocks containing one word of each kind these codes attain the displayed prices. Shorter headers or a code exploiting the workload structure can change the winner. This construction exhibits a possible regime rather than inevitable optimality.

[DualEconomy.lean](DualEconomy.lean) proves the savings decomposition, the comparison with the component codes, the extra comparisons needed for a catalog and the integer range for the stated prices. [Verification](DualEconomy-verification.txt). The explicit codec is a paper witness. Fixing prices does not fix the work needed to discover the code. Charge execution separately or declare a conversion rate if including it in the score.

In the [earlier example of mathematical formulas and executable graphs](OBLIQUE_PROJECTIONS.md), a restricted mixed code wins for related reasons. For [the physical question](GEOMETRY_AS_COMPRESSION.md), nothing in this argument identifies our workload, missing rivals, empirical tolerances or necessary costs for gravity and quantum theory. Establishing an optimum for our universe remains open.
