# Do independent laws require two frames?

**Independent laws can work together inside one compatible frame.** Their interaction can increase the range of a search while leaving little or no advantage for a new primitive. [Protocol](PROTOCOL.md) · [Proof results](laws.json) · [Inequality results](finite.csv).

## Independent laws, one frame

Use associativity A and commutativity C for an otherwise arbitrary binary operation. Of the 16 multiplication tables on two elements, 6 satisfy both, 2 only A, 2 only C and 6 neither. Left projection and Boolean NOR witness the two directions of independence. A common model exists, for example constant zero. H-ASA's [fixed-route checker](https://github.com/jutaipal/self-abstracting-networks/blob/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/hasa/frame_consolidator.py) returned one frame for positive A and C requirements and two for A and its negation. The table enumeration establishes independence and compatibility. H-ASA was given the assumptions and checks their declared conflicts.

From a fully left-associated product of distinct variables, apply A as a rotation or C as an operand swap at any eligible position. Exhaustive breadth-first search gives the following numbers of reachable expressions, including the start.

| Leaves | A | C | Either alone | At most one switch in either order | Unrestricted |
|---|---:|---:|---:|---:|---:|
| 4 | 5 | 8 | 12 | 60 | 120 |
| 5 | 14 | 16 | 29 | 378 | 1,680 |

One combined theory can make all the same moves. These are counts of distinct syntax trees. The equivalence classes under the two laws together collapse to a single product for each fixed leaf set.

**Self-abstraction.** Keep one shortest proof per tree and learn the most frequent non-overlapping two-step instruction on four leaves. Edits are ordered by position, alternating swaps and rotations as in [laws.py](laws.py). The winning instruction was two rotations. Replaying all five-leaf proofs recovered every tree. The learned instruction saved 546 dispatches out of 9,538. The best cross-law pair from training saved 423. There was no reward for forcing the new instruction to mix laws.

Allow one flag bit, one byte per proof length and five bits for a definition chosen from 25 pairs. With three-bit instructions the winning edit reduces 42,055 bits to 40,422. Packing all original instructions as a single base-seven integer instead takes only 40,218 bits. The apparent compression reverses against this control. No global proof optimality or speed claim follows. The fixed BFS tie order influences patterns. The experiment is exhaustive within this setup and uses no seed.

## A finite Riemann-related example

[Lagarias (2002)](https://arxiv.org/abs/math/0008177) shows the equivalence of the Riemann hypothesis to a family of inequalities. Put $g(x)=x+e^x\log x$. We checked $\sigma(n)<g(H_n)$ for $2\le n\le100000$ with equality at one. Here $\sigma$ sums positive divisors and $H_n$ sums reciprocals.

Use the lower harmonic sum $h_n=\sum_{j=1}^n\lfloor S/j\rfloor/S$ with $S=10^{12}$. For $x\ge1$, $g$ increases and $g''(x)=e^x(\log x+2/x-1/x^2)>0$. A single verified anchor $m$ thus supplies

$$
g(H_n)\ge g(h_n)\ge g(h_m)+g'(h_m)(h_n-h_m),\qquad n\ge m.
$$

[The checker](finite.c) rounds down every positive fixed-point operation in the bounds. It sums the exponential series through degree 36 and the first 24 positive terms of $2\operatorname{atanh}((x-1)/(x+1))$ for the logarithm. Those truncations are lower bounds. A successful comparison proves that finite case. An unsuccessful reuse attempt calls for a fresh anchor. Every direct check succeeded.

| Strategy | Full boundary evaluations through 100,000 |
|---|---:|
| Direct | 99,999 |
| Only new divisor-sum records | 136 |
| Reuse a constant lower bound | 72 |
| Reuse the tangent lower bound | 22 |

All four methods still sieve divisor sums and visit every integer. The count excludes cheap comparisons and does not measure elapsed speed. The analytic argument is supplied, with no neural discovery. This example illustrates reusable reasoning in a different formulation of a problem. It leaves the infinite tail entirely open.

## Replay

From this directory use the standalone frame module from the linked revision, with Git blob `23749014d18cb3d4fbfdbe39807c621aeedb67b3`.

```bash
nohup python3 laws.py /path/to/frame_consolidator.py again.json
cmp laws.json again.json
nohup gcc -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all finite.c -o finite
nohup ./finite > again.csv
cmp finite.csv again.csv
```

Both files reproduced byte for byte. The next unresolved question is whether a learner can discover which checked lower bound to reuse, with its search and proof costs included. A small test would hide the useful inequalities among alternatives and evaluate on previously unseen ranges.
