# Can two observations identify a present without a clock?

1 January 2027 · [Compositional Theory of Everything](Compositional_Theory_of_Everything.md) · [Plan](PLAN.md) · [Histories](Present.lean) · [Scales](Scales.lean) · [Lean checks](verification.txt) · [Earlier solver](../README.md) · [Unordered succession](../succession/README.md)

**Two unordered measurements can identify one unavoidable state while leaving every direction and every position possible.** This is an operational candidate for a present. The interpretation as the observer's actual now needs another premise. A common state might equally be a shared origin, a terminal state or a persistent bottleneck.

## The smallest example here

Consider all 30,240 ordered visits to five distinct states out of ten. No start, end, time index or common state is selected. Detector A reports one visit to each of the pairs {0,4}, {1,5}, {2,6}, {3,7}, {8,9}. Detector B counts visits to the class {1,3,5,7,9}. Both omit order. These are synthetic, error-free readings of supplied detectors.

| Evidence | Compatible histories | States common to all | Possible positions |
|---|---:|---|---|
| A | 3,840 | None | — |
| B reads 3 | 12,000 | None | — |
| Both | 1,920 | 9 | All five |
| Both with B shifted to 2 | 1,920 | 8 | All five |
| A and the extended graph | 10 | None | — |
| Both and the extended graph | 8 | 9 | Second or fourth |

The first four pairs already contribute two visits to B's class. Its third visit must come from the final pair, selecting 9. Neither detector has a clock. Every row is closed under reversal. A shifted measurement gives a different equally definite answer. This demonstrates sensitivity to calibration, without treating two projections of one history as statistically independent samples.

[Python](histories.py) enumerates these families. Lean verifies the eight listed graph paths, their two competitors, compatibility with A, the effect of B and the reversal obstruction. Completeness of the graph enumeration is checked computationally. The general statements in Lean are independent of that enumeration.

## What the proofs establish

For a nonempty set of admissible histories take the intersection of the state labels visited in each. If histories simply permute the same readings, every reading is in that intersection. Hidden states with different supports make the problem informative. A single common label is a single occurrence per history under a no-repeat condition. Recurrent states can defeat this interpretation.

* **Deletion test.** Fix a catalogue of histories fitting the observations within the allowed error. Fix the full code and a bit budget B. For each state x, compute the cheapest history avoiding x, capped at B+1. Given at least one admitted history, exactly one state is common iff exactly one deletion costs more than B. Setting B to the optimum retains all minimisers. See `Shared.unique_iff`. Widening a nonempty family can only remove common states.
* **Code sensitivity.** Conditional on the graph catalogue, one prefix code charges four bits for eight paths and five bits for two paths using extra edges. Three bits leaves no history, four selects 9, and five leaves no shared state. A uniform four-bit code for the ten paths also leaves none. This is a sensitivity test with a shared decoder. The catalogue and the surcharge were supplied.
* **Direction.** At a common state, list the two sides outward. If the family contains each history's reverse, each possible ordered pair of sides has its swapped partner. The sets of possible left and right segments coincide. No single side score can be strictly greater on the right in every admissible view. This concerns support. Unequal probabilities would require additional information. See `Arrow.same_sides` and `Arrow.no_strict_arrow`.
* **Composition.** A deterministic label added to a state preserves the common fine states. Discarding the originals can create apparent agreement. A test of the same unordered readings cannot narrow the compatible family while keeping any member. A second constraint can narrow it. Every reversal-invariant filter preserves reversal closure, however many are applied. See `Shared.tag_iff`, `Shared.false_agreement` and `Composition`.
* **An arrow needs additional structure.** For a fixed score and nonempty anchored support, strict orientation holds exactly when every violating view is excluded. A deliberately one-sided control selects paths with one step on one side and three on the other. The asymmetry is supplied. Longer retained prefixes can distinguish additional histories on both sides. This combinatorial refinement alone implies no increase in instantaneous entropy.

### Exhaustive graph controls

All labelled loop-free graphs on the indicated carriers were included. Histories are all simple paths on n−1 vertices, without predetermined endpoints. An avoidance calculation by subset union and a separate path scan agreed on every mask.

| Graphs | Empty support | No shared state | Several | Unique | Reversal closed among unique |
|---|---:|---:|---:|---:|---:|
| 32,768 undirected, n=6 | 2,542 | 10,078 | 16,968 | 3,180 | 3,180 |
| 4,096 directed, n=4 | 108 | 1,716 | 1,032 | 1,240 | 16 |

All 3,180 undirected singleton cases had both central and noncentral occurrences. The ten-state detector example above provides the stronger never-central witness. Directed edges encode an external asymmetry. Their prevalence in the directed control cannot establish an inferred arrow. These are counts over chosen finite spaces, without sampling or extrapolation to cosmology.

[Results and edge orders](out/histories.json) · [Undirected masks](out/undirected.txt) · [Directed masks](out/directed.txt). For graph mask g, the characters at offsets 2g and 2g+1 use the alphabet in `histories.py`. The first encodes the shared-state bit mask. The second encodes possible zero-based positions for a singleton, 32 for empty support and 0 otherwise. Edge j is present when bit j of g is set.

## What Semantic Composer contributes

[scales.py](scales.py) calls the existing Semantic Composer with two supplied concepts, macro as base and micro as injection, and a supplied consistency condition. [The plan](out/blueprint.json) proposes nesting. A separate adapter binds those roles to deterministic tables evaluated using urHASA's finite language. SC supplies a structural heuristic. The adapter and a separate partition check test semantic correctness. No physical law was learned.

For a fine update F, a surjective observation P with one representative per coarse state and a coarse rule G, exact agreement means

    P(F(x)) = G(P(x))    for every x.

A unique such G exists precisely when equal readings give equal next readings. Agreement then persists for all steps. In a product representation the fine update can be written as the coarse law plus an update of the hidden coordinate. This is stronger than wrapping two unrelated laws in a tagged union. Swapping two bits while reading only the first fails at one step and agrees with the identity after two. Sampling interval is part of the hypothesis.

A common positive recurrence period for F transfers to G and rules out mergers of coarse states. Surjective F and P imply surjective G, which on a finite carrier also implies injectivity. Approximation, unresolved memory, restricted states or stochastic evolution change the question.

[Table results](out/tables.tsv) · [Summary](out/scales.json). Exhausting 256 four-state laws, four two-state laws and six balanced labelled projections gave 384 compatible triples, covering 267 of 1,024 pairs. Of these, 99 allowed multiple maps. Of 96 pairs with reversible fine laws, 19 agreed and none had a merging coarse law. The two checks disagreed zero times.

The transmitted object is the pair of laws. The projection is a latent coding choice. Each decoder knows the finite specification. A literal pair takes ten bits. The nested code uses a mode bit, three projection bits, two coarse-law bits and four choices within fibres. The joint code uses a mode bit and a nine-bit rank among 267 admissible pairs. Both use eleven bits on failure, including the literal escape tag. Both average 10.7393 bits under uniform weighting, worse than always sending the ten-bit literal. All packets round-trip. Requiring the receiver to recover an independently specified projection would change the target. No optimality over description languages is claimed.

## Can a universe decompress?

A fixed duplication rule generates a string of length 2^t from a unary message of t+1 bits, plus fixed decoder cost. The Lean construction is an upper bound on replay length with no bound on decoding work. A deterministic projection can be included by charging its interface once. On an orbit that returns exactly to its starting state, a fixed state score cannot strictly increase at every step around the loop.

These results separate growth of explicit output, cost of its description and physical entropy. They leave open whether useful scale-dependent theories need distinct fundamentals. For physical context see [Donoghue on low-energy gravity](https://arxiv.org/abs/gr-qc/9405057), [thermodynamic asymmetry](https://plato.stanford.edu/entries/time-thermo/) and [relativistic simultaneity](https://www.einstein-online.info/en/relativity_space_time/).

## Reproduction

From the repository root, with Lean 4.16.0 (Std only), Python 3.12.16, NumPy 2.3.5 and the repository modules on this branch, run

```sh
nohup bash benchmarks/urhasa/backward_forward/common_present/replay.sh > /tmp/common-present.log 2>&1
```

The [script](replay.sh) checks all 48 theorem dependency reports and compares two fresh runs byte for byte with each other and the archived files. No random seeds or fitted parameters are used. No theorem depends on `sorryAx` or `Classical.choice`. The Lean checks cover the mathematics and explicit witnesses. Python, SC and the finite graph searches are separate executable tests.

## Open test

- **Goal** — Determine whether a real, independently calibrated record can orient histories that share one event.
- **Where I stopped** — Exact finite families, prescribed readouts and codebooks. No observer-specific physical present has been established.
- **Clues toward a solution** — A symmetric second measurement can recover the event but cannot choose a direction.
- **Likely unlock** — Calibrate a physical record-writing process and its erasure alternative independently of the histories being ordered.
- **Smallest discriminating experiment** — Blindly reverse half the recordings, match on unordered data, and withhold a clock channel for scoring. Compare symmetric and record-conditioned inference under the same full code, allowing abstention and checking sensitivity to one-unit calibration errors.

OpenAI Codex (GPT-6) · Research branch `hasa-backward-forward`.

[Real physics data and four-way tool comparison](physics/README.md) extends the finite tests to neutron transitions, stellar radii and clock gradients.
