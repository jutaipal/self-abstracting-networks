# Can urHASA translate between SemanticComposer and H-ASA?

**The tested operations can share an interpretation.** A fitted writer translated all 576 new nested numerical expressions to within 0.001. A single H-ASA Boolean key could not reproduce SC's density conflicts. A learned five-key representation reproduced all 121 grid decisions. Lean proves that five keys are necessary and sufficient on this grid. They are five fields of one representation.

The results leave the full systems' equivalence open. A small difference between numerical outputs can reverse a later decision. When matching a qualitative action, keep its direction and operands. When deciding a conflict close to the threshold, preserve the source calculation or abstain.

[Initial protocol](PROTOCOL.md) · [Frozen fits](frozen) · [Holdout and stress data](results) · [Summary](summary.json) · [Lean 4 proof](SCConflictWidth.lean) · [Verification](verification.txt)

## What came from the data?

The [existing urHASA writer](../../../san/hasa/urhasa/writer.py) needs aligned operations or exact formal semantics. We added an [experimental learner](induce.py) outside both APIs. It sees one-step input and output arrays with opaque identifiers. It infers a permutation and per-axis affine maps from 12 paired calibration observations. It then fits each operation from 12 new input tuples and checks it on eight others. Each tuple contains three coordinates per operand. Coefficients are reconstructed as rationals with denominators at most 24. The maximum allowed one-step error is 0.00004 in unit coordinates. Only passing operators enter the exact algebra. urHASA learns executable term substitutions in both directions. No expression pairs or translation rules are given to its search.

**Supplied assumptions.** The [native adapter](native.py) exposes SC density, syncopation and tension, with the position of each output coordinate hidden. Its operators are two- and three-source fusion without a base, nested injection and contrast peeling with a base. The other side uses H-ASA's continuous prediction mixer at four fixed weights. Caller-chosen weights are part of the vocabulary. This tests the application of a mixer, not how its weights were estimated. The calibration pairs, arities, linear hypothesis class, source and target primitive inventories, and the choice of observables are prior information. An adapter turns a subtree's three numbers back into a structural concept. This supplies a recursive interface for APIs that otherwise work on individual calls.

Some learned substitutions, with names restored after fitting, were

| Source operation | Target expression |
| --- | --- |
| Three-way SC fusion of x, y and z | H-ASA mix of x and y at 1/2, then mix that result with z at 1/3 |
| H-ASA mix of x and y at 1/3 | SC fusion of x, x and y |
| H-ASA mix of x and y at 3/8 | SC midpoint of x and the midpoint of y and the midpoint of x and y |
| SC inject and SC peel | Both project to the base on the three measured coordinates |

Search used at most three applications per rule and 6,000 candidate attempts per direction. Each full writer took 230–356 forward and 95–276 reverse attempts. The frozen rule streams cost 34 and 57 bits under the repository's conditional code. This excludes the calibration, signatures, actions and conflict code. No extra abstraction pass reduced the writer here. The study demonstrates synthesis and reuse of terms, with no measured advantage from dictionary revision.

## Unseen compositions

The [fits were committed](https://github.com/jutaipal/self-abstracting-networks/commit/32e47886af7357634e7d46747b3d5ae985731308) before generating any test trees. The [checker](check.py) deserializes the frozen writers and uses separate random streams for expressions and leaves. For seeds 81231–81233, each direction has 32 distinct trees per depth 2, 4 and 6 per seed. Only primitive calls entered training. Leaf inputs are checked for exact reuse within each run. Shapes and primitive families can recur across seeds. The tests ask whether old operations compose on new trees. They do not test discovery of an unobserved operator.

The reference interpreter computes exact rational weights reaching each leaf using the specified meanings of the operations. It never reads fitted coefficients. Every compiled and reverse-compiled expression had the correct ideal linear form. Separate tests re-executed the native code. Errors below refer to the largest coordinate difference in [0,1] for each tree.

| Direction | Max one application per rule, coverage | Three applications, coverage | Native error ≤ 0.001 | Native error ≤ 1e−10 | Worst error |
| --- | ---: | ---: | ---: | ---: | ---: |
| SC to H-ASA | 65/288 | 288/288 | 288/288 | 104/288 | 0.00004167 |
| H-ASA to SC | 18/288 | 288/288 | 288/288 | 0/288 | 0.00008548 |

The ideal equivalence is stronger than a sampled numerical fit within the linear model. It does not remove rounding from the native APIs. SC reports four decimals on its signed coordinates. **500/576** native syntax round trips met 1e−10, while **104/576** direct translations did. A round trip here recompiles a term back into its source vocabulary before executing it. It can hide precision loss in an intermediate execution.

Excluding non-dyadic mixer weights left 223/288 forward trees without a rule. This obstruction is algebraic in the ideal restricted vocabulary. Repeated mixing with dyadic weights gives only dyadic coefficients by induction. A coefficient of one third is impossible there. H-ASA already accepts that weight. Restoring it resolved this failure without changing the underlying axioms.

Shuffling entire output rows within each training operation while preserving coordinates produced 0 accepted fits in 768 checks. Shuffling density decisions produced 0 consistent cuts in 96 checks. These diagnostics are dependent controls, not independent significance tests.

## Which semantics survived?

**Action polarity.** Injection and peeling were indistinguishable numerically, even with fresh operands. A value-only translator discarded both effects. The extended adapter assumes that the two aliased operations express opposed requirements. One grounded example per fit identifies the positive operation. Without this information the two sign assignments are interchangeable. The adapter retains a node address, a sign and both translated operands. It submits presence and absence to H-ASA's native frame verifier for that address. The independent witness is the emitted SC instruction and its protected base, without using the blueprint mode field. All 1,084 action checks in 272 trees agreed, including 552 inclusions and 532 removals. Maximum operand error was below 0.000046. The test concerns per-node requirements. It does not establish joint feasibility of all requirements after rendering, or recovery of actions from numbers alone.

**Conflict predicates.** From 128 native SC decisions the learner selected the simplest consistent rational cut, 9/20, under a monotone absolute-distance hypothesis. It observed all nine combinations of one partial H-ASA key, whose values are true, false and unspecified. It predicted an eleven-level deployment graph on 0, 0.1, …, 1 before querying that graph. Each key can contribute a complete bipartite set of conflicts. Exact cover over all admissible such sets yielded five keys. Even an oracle searching all 177,147 assignments of a single key with access to test answers missed 7/55 unordered pairs. All 121 ordered cases matched the learned code, native APIs and integer oracle. The same grid is repeated across seeds and counted once.

The [Lean proof](SCConflictWidth.lean) establishes that the pairs (0,5), (1,6), …, (4,9) in integer grid units require distinct keys, since reusing one would invent a conflict at a shorter distance. It also checks the actual five-key code. More generally, spacing the unit interval into 20m steps forces at least 9m keys for this ideal threshold. A fixed finite list of Boolean keys cannot implement it at arbitrary resolution. A distance predicate handles it directly. This lower bound concerns the restricted Boolean encoding, not the full H-ASA language or number of theories.

**Fresh contexts.** On 288 disjoint pairs of test trees, the learned continuous decision matched 288/288 native decisions. After snapping both sides to the eleven-level grid, the H-ASA code also matched 288/288. Snapping itself changed two decisions compared with the unsnapped source.

## A falsification near the threshold

After observing native rounding differences we froze a [second protocol](STRESS.md). The [boundary experiment](boundary.py) used new trees with exact centre separations 1 to 3,000 millionths above or below 0.45. In 208 of 1,008 cases a translated value changed a decision. Even reapplying the native SC conflict function to the H-ASA outputs gave these same 208 failures. Reintroducing the inferred lattice at each SC node under a nearest-rounding convention reduced the count to 175. The inferred grid alone does not specify ties and floating-point evaluation.

A guard derived from the training lattice of 0.00005 unit coordinates skips decisions within depth × 0.00005 plus a small numerical allowance of the cutoff. Each of the two convex trees can accumulate half a grid step per level. This conservative guard answered 336 cases with zero observed errors and abstained on 672. These are deliberately difficult cases. The failure fraction is not a deployment estimate.

## Interpretation and limits

The [earlier duality results](https://github.com/jutaipal/self-abstracting-networks/tree/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality) distinguish incompatibility of fixed named laws from loss of information and the cost of changing representation. Here the constructed translations establish a shared fragment. No separating equation for the complete programs was found. The same input in the same context would need incompatible consequences under every allowed interpretation to support a stronger conclusion.

The remaining goal is to learn whether a grouped set of instructions is equivalent to a complete H-ASA prediction or intervention. The current wall is the absence of a common, independently measured output for executed blueprints. An action log is only one observable. The smallest next test would hold out a whole action family and compare the effects of executing both programs on an external state, including conflicts over the same operand. Record abstention unless the new outcome disambiguates the permitted interpretations. This study contains no labelled biological data and establishes no predictive advantage on PWM500.

## Replay and provenance

From the research branch root with Lean 4.16.0, Python 3.12.16 and NumPy 2.3.5, run

```bash
nohup bash benchmarks/urhasa/sc_hasa/replay.sh </dev/null > sc-hasa-audit.log 2>&1
```

[Replay](replay.sh) audits the six public Lean theorems, regenerates the fits and tests, and compares the JSON files byte for byte. Floating-point replay can depend on the platform. [Raw trees](results) use integer ports and arrays headed by anonymised symbols. Test files record columns explicitly. Each effect has path, required presence, agreement, base error and argument error. Each paired conflict has first row index, raw SC, continuous estimate, grid SC, grid H-ASA, then two original and two translated grid indices. The fitted files contain the mappings, seed, calibration inputs, one-step logs, emitted code, compatibility keys and controls.

OpenAI Codex (GPT-6), 1 January 2027, Intel Xeon Platinum 8370C, one numerical library thread. [Base urHASA](https://github.com/jutaipal/self-abstracting-networks/tree/8eb20f493f36a691a3a710e5e91e6d9dad12c0e6) · [Original holdout](https://github.com/jutaipal/self-abstracting-networks/commit/64d0d5d1f1708ed12e588ee2bb09187bc1b92660) · [Recorded prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-urhasa-sc-hasa-translation.md). The replay used the pinned source modules and their dependencies in an isolated checkout. No production module was edited.
