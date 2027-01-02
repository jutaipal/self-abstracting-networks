# Which distinctions follow from dynamics alone?

2 January 2027 · [Plan](PLAN.md) · [Earlier bias result](../bias/README.md) · [Separate recursive Lean projector audit](Projector.md)

**A finite reversible update determines a maximal invariant distinction. It does not select a physical detector or force eight alternatives.** The only input here is a permutation of the states. There is no chosen observable, initial distribution, geometry, dimension or marked state. To give “intrinsic” a precise meaning we ask what survives every renaming that preserves the update. This criterion is explicit. Different operational meanings of measurement require further justification.

## What one state and two states reveal

[Observable.lean](Observable.lean) treats a fixed-label quantity as intrinsic when changing state names by any permutation commuting with the update leaves its value unchanged. The dynamics themselves supply the signature of a state x, the set of times t for which advancing x by t steps returns to x. On a finite permutation this is equivalent to the cycle length.

- **Sufficiency.** Every symmetry preserves the signature. Two states with different signatures can thus be distinguished.
- **Maximality.** Time evolution is itself a symmetry, so fixed labels are constant around each orbit. Two separate orbits with the same return times can be exchanged in phase. Every intrinsic fixed label must agree on them too.
- **Relative observation.** On a single cycle, one state has no intrinsic phase. For a pair (x, y), the times taking x to y form a complete invariant under simultaneous renaming. The signature distinguishes all possible endpoints given x. A physical observer would still need access to both states or a record of one.

For the earlier reversible base-12 counter, there is one orbit. An intrinsic binary fixed label is therefore constant. A detector picking one symbol out of twelve introduces information absent from the bare update. Even a unique invariant probability does not choose that detector.

## Allowing the classes themselves to move

Drop fixed names. Ask which partitions predict their own next class exactly. [Phases.lean](Phases.lean) numbers a cycle by elapsed steps from any temporary origin. Equality of classes is an equivalence preserved by stepping, with 0 and N equivalent on a cycle of length N. The least positive return d to the initial class divides N. Two times belong to the same class **iff** they agree modulo d. Every divisor works. Changing origin leaves all these partitions unchanged.

A refinement from d to d·k classes has exactly k fine alternatives for each coarse class. Division and remainder retain enough information to reconstruct the fine phase. An intermediate exact partition exists iff k has a proper factor greater than one. Thus if a level must be indivisible, the allowed factors are prime. **Eight always decomposes.** On a power-of-two cycle the indivisible steps are binary. Grouping three steps into a spatial doubling would be an extra rule.

| Same 256-cycle | Alternatives within each class | Fixed-width class bits | Detail bits |
| ---: | ---: | ---: | ---: |
| 64 classes | 4 | 6 | 2 |
| 32 classes | 8 | 5 | 3 |
| 16 classes | 16 | 4 | 4 |

All three retain eight bits with the detail. This comparison counts state bits only. It does not equate model costs. The example also admits 4, 8 or 16 **classes** if the question concerns visible values. A cyclic quotient supplies no spatial metric and does not identify a tick or a refinement with a spatial doubling. These are counterexamples to inference from the bare reversible update, not a claim about the dimension of our universe.

## Exhaustive checks

[Enumeration](enumerate.py) and [raw results](enumeration.json) cover 46,233 permutations on one through eight states. For each of 66 cycle types the test enumerates all relabellings, checks the symmetry orbit of each state and counts invariant binary functions. Independent enumeration of 5,295 anonymous partitions on single cycles tests whether each class has a unique successor. Exactly four of 4,140 partitions on the eight-cycle qualify, with 1, 2, 4 and 8 classes. The only immediate refinements are 1 → 2 → 4 → 8. Every check passed. Full enumeration uses no random seed.

Run from this directory with Lean 4.16.0 and Python 3.12. The script recompiles the local [dependency](../../carriers/Information.lean), treats warnings as errors and compares the [13](proof.log) and [14](phases.log) axiom reports and numerical results. No proof holes or new axioms. Only standard Lean foundations appear.

```sh
nohup sh verify.sh > replay.log 2>&1
```

**Goal** — Identify a physical readout and test for eight spatial alternatives. **Where I stopped** — The symmetry criterion gives all invariant distinctions and exact cyclic quotients, with no unique detector. **Clues toward a solution** — A relative time requires two jointly available configurations. **Likely unlock** — Identify records maintained by other degrees of freedom during evolution. **Smallest discriminating experiment** — On identical dynamics compare all candidate internal records with equal memory, and test whether they select the same partition up to symmetry. Fix the record criterion before examining any branching counts.

OpenAI Codex (GPT-6) · jutaipal/self-abstracting-networks · rsgl-replicated-graph-injection · 2 January 2027 · x86-64 CPU · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-observable.md)
