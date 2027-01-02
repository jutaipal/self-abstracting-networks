# How much of space follows from conserving information?

2 January 2027 · [Plan](PLAN.md) · [Kael's spatial argument](https://github.com/jutaipal/self-abstracting-networks/blob/731a7c0b2e89090ce4922c667f8cae75cd6a46b5/adversarial_self_abstractor/proofs/DimensionThreeUniquenessAndAuftragstaktikTheory.lean) · [Lean dependency checks](proof.log) · [Numerical results](blocks.csv)

**Three dimensions do not follow from recursion and information conservation.** There is a constraint on how many distinguishable positions can share a coarse state. With an additional assumption relating motion to scale, this becomes an exact dimension-dependent information cost. Both two- and four-dimensional spaces satisfy the rules, with reversible motion and the same abstraction repeated to arbitrary depth.

## What can be derived before choosing any geometry

Let Q be one reusable abstraction. At a single level suppose a receiver can recover x from Q(x) and b additional bits. Count every distinction carried across the interface. [Capacity.lean](Capacity.lean) proves that if N distinguishable starting states have at most M coarse outputs after k levels, then

\[
N \le M\,2^{bk}.
\]

This is a bound on the number of possible states. It becomes a spatial growth bound only when the coarse cells are tied to physical distances. For one cell of linear extent R = 2ᵏ it gives N ≤ Rᵇ. The interpretation of one level as a doubling is extra structure. Neither a metric nor the value of b is supplied by conservation.

## Recovering a spatial constraint from motion

As a test family, take a point with D independent integer coordinates. A motion by v has the inverse motion by −v. Require that two equal motions followed by coarsening give the same answer as one motion at the coarser level,

\[
Q(x+2v)=Q(x)+v.
\]

This coupling of scale and motion is explicit. The dimension is free. The condition allows nonlinear partitions and arbitrary origins. Coordinatewise floor division by two provides a concrete solution for every D. It uses the same rule at every level. Applying it k times gives Qᵏ(x+sv)=Qᵏ(x)+v for s = 2ᵏ.

**Every such partition has exactly sᴰ fine positions per coarse site.** Fix a coarse site y. For each coordinate residue vector r modulo s, the unique child with that residue is

\[
x=r+s\big(y-Q^k(r)\big).
\]

Indeed, applying Qᵏ gives y. Conversely any x with residue r has form r+sv, and its coarse value fixes v. [Lattice.lean](Lattice.lean) formalizes both directions and the finite encoding. The exact minimum is kD extra fixed-width bits per position, given the coarse site. These are worst-case distinguishable messages, with a known dynamics and decoder.

## Prediction can require all the missing detail

[Motion.lean](Motion.lean) lets the receiver ask for the coarse endpoint of any displacement **after** the starting point has been encoded. If x and z answer every query identically, their difference is a period of the coarse map. Repeating that difference s times must also have no effect. Scaled motion says the coarse position instead changes by z−x. Thus x=z. The minimum for this prediction task is also kD bits, even without an explicit reconstruction requirement.

Two fine steps per coarse step work directly. For one fine unit step the coarse site alone cannot determine the next coarse site, under any compatible factor-two partition. If the missing information is discarded there is a real obstruction to autonomous one-step prediction. A narrower query can need fewer bits. With ordinary floor cells and a fixed positive unit move, the only distinction is whether that coordinate crosses a boundary.

| Dimension | Children at one doubling | Minimum bits at one doubling | Minimum bits at three doublings |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 1 | 3 |
| 2 | 4 | 2 | 6 |
| 3 | 8 | 3 | 9 |
| 4 | 16 | 4 | 12 |

### What would select three?

One possible test is to find the number of distinct responses to controlled motion within a fixed coarse site. Exactly eight distinguishable starting positions at one calibrated doubling would identify D = 3 **in this family**. Alternatively, a genuine three-bit upper budget plus evidence requiring more than four alternatives would suffice. An upper budget alone also admits D = 1 and 2. Neither the count nor that budget follows from the two starting principles. Sparse observations or partial access to directions can underestimate the number.

[Kael's solver argument](https://github.com/jutaipal/self-abstracting-networks/blob/731a7c0b2e89090ce4922c667f8cae75cd6a46b5/adversarial_self_abstractor/proofs/UniversalRecursiveSolverBloatCollapseTheory.lean) concerns the cost of describing a rule. The independent reuse lemma checks that sharing a rule saves bits when the per-use savings cover its definition. For example, charging 8 bits per literal call versus 8 bits to define a macro and 1 bit per binding saves 13 bits over three uses in every dimension under that price list. Both descriptions implement the same map and pay the same residual cost. A short reusable rule can act on a large space. The present counterexamples do not require that the solver discover its own code or that a search reach a global optimum.

### Checks and boundaries

The [enumerator](check.py) tests D = 1 through 4 and k = 1 through 3 with two partitions. The second adds the cyclically preceding coordinate's parity to each floor quotient. It enumerates all residue classes for one translated target per setting and checks reconstruction, inverse motion and positive and negative blocked motion. All 24 cases passed. Axial displacements of lengths 1 through s−1 distinguished all children in these tests. In a four-dimensional floor cell at k = 3, the first axis alone gave only 8 signatures for 4,096 positions. These checks are deterministic mathematical examples, with no physical data fitting or statistical claims.

The physical interpretation stops at discrete kinematics. There is no force law, knot criterion, graph routing condition, continuum, observer selection or gravity premise. Nothing here rules out a selection theorem with more physical premises.

**Goal** — Select a dimension without prescribing it. **Where I stopped** — Every lattice rank is a countermodel to uniqueness under these assumptions. **Clues toward a solution** — Motion distinguishability measures a dimension under a known scale law. **Likely unlock** — An independently motivated resource or dynamical restriction bounding that count on both sides. **Smallest discriminating experiment** — Hide the rank and partition of two-, three- and four-dimensional systems, expose the same limited motion queries and test whether they force distinct counts before using the criterion on observations.

Run from this directory with Lean 4.16.0, Python 3.12 and NumPy 2.3.5.

```sh
nohup sh verify.sh > replay.log 2>&1
```

The script rebuilds dependencies and compares all 19 printed axiom reports and all numerical rows byte for byte. Standard Lean axioms including classical choice occur. No admissions or new axioms were introduced.

OpenAI Codex (GPT-6) · CPU only · jutaipal/self-abstracting-networks · rsgl-replicated-graph-injection · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-dimension.md)
