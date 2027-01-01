# Can an observer identify its native primitives?

1 January 2027 · [Plan](PLAN.md) · [Lean and replay log](proof.log) · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-native-cost.md) · [Earlier observer theory](../README.md)

**Timing can identify an operational distinction when implementations and clocks are constrained independently.** All three simulated machines implement the same transformations. An observer could distinguish their instruction sets when each issued a shortest sequence. A machine that could wait was able to reproduce the full observable record of a different machine. This leaves the underlying ontology open.

## Which observable could break the tie?

On a dial with four positions, F can advance by one, B can retreat by one, and FB can do either. A backward turn costs F three steps and FB one. A task specifies a separate turn on each of several independent dials. All four starting states must work. No cancellation or optimization across dials is allowed. Here a native axiom set means an available set of primitive instructions and their semantics. The target is the instruction set, conditional on the accounting model. The observer is supplied the alternatives. No physical theory or learned training prior is used.

The observer sees the net cost of **writing a shortest reference program minus executing the transformation**, in common units, plus a setup difference and bounded error. A tick is a simulated charge per written symbol or issued step. The two raw counters in the [test file](out/test.tsv) are for auditing. Only their noisy signed difference goes to the solver. Outputs alone agree. A clock reading becomes an additional observation, so the earlier [equivalence argument](../Universes.lean) still applies to the enlarged record.

### Known clock scale

[Capacity.lean](Capacity.lean) permits any known writing cost and unbounded signed setup and per-cell differences, shared across the batch. Let the integer error on each reading be at most r ticks. One reading always fails as an identification guarantee. With at most n dials per reading, **identification is possible exactly when n > 2r**. Two readings suffice. Compare n forward turns to n backward turns, removing the known writing costs. The ideal differences are +2n, −2n and zero, with error up to 2r on their difference. This is why equality fails.

The lower bound is stronger than a failure to find a pair. When n ≤ 2r, the proof constructs one answer function valid for both F and FB on every allowed workload. An adversary can repeat its answers to any adaptive policy. Independent stochastic errors with known laws could give a different conclusion.

### Unknown clock scale

[Clock.lean](Clock.lean) proves a general two-reading criterion for arbitrary worlds and labels. Let d(w) be the predicted difference of the two net costs before clock distortion. A common unknown positive integer gain, a common arbitrary offset and per-reading integer errors bounded by r are allowed. The smallest gain is one tick per unit. Include other implementation uncertainties as separate worlds with the same label.

A guaranteed decoder exists exactly when, for **each pair of worlds with different labels**, their two d values straddle zero (one may be zero) and their distance is strictly greater than 4r. With like signs an adversary can rescale to equality. With opposite signs the smallest gains give the closest predictions. If there is no lower clock resolution bound, this margin guarantee need not survive. The theorem concerns two readings of a signed cost on one clock, with no separately observed calibration signal.

[Minimum.lean](Minimum.lean) proves matching lower and upper bounds on the maximum number of dials per reading for the three machines. For a symmetric FB reference the minimum is 2r+1. A one-direction reference needs 3(2r+1). Even unequal sizes cannot beat the lower bound in this model. The constructed pairs have equal sizes, so a shared cost linear in the number of cells cancels too.

## Did urH-ASA design the test?

[Search](search.py) uses the unchanged [ExperimentalUrHASA](../../../../../san/hasa/urhasa/experiment.py) writer and exact one- or two-reading search. It receives the allowed actions and candidate costs, with nuisance rows, and no measured answers. The [independent executor](terrain.py) enumerates instruction strings and checks all initial positions. The [evaluation](evaluate.py) compares 968 executor and costing cases, including waiting controls. This tests design and identifiability given a model class. It does not discover candidate axioms from raw observations.

* **Planned test.** At r = 1 the calibrated search chose opposing equal batches, with either reference direction. Exactly one of 780 unordered pairs using up to three dials certified all labels. At the four-dial limit 34 of 7,260 pairs qualified. The planner maximized margin at four dials each way. Timing offsets from −8 to 8 were used in planning. The [independent enumeration](out/design.json) eliminates the unrestricted offset by differencing and allows a distinct slope in each world. For integer readings, each predicted contrast has radius 2r, and any compatible contrast admits an integer setup by intersection of the two setup intervals.
* **Boundary.** Of 324 [grid cases](out/grid.tsv) per size, 252 were ambiguous at one dial, 48 at two and zero at three or four. No true label was excluded. The grid covers all error pairs and two new offsets, with three slopes, three signatures and both references.
* **Blind records.** All 360 assignments across 120 simulated nuisance blocks were correct. Reversing the reference gave the same decisions on the same blocks. These are 360 cases, not 720 independent tests. Shuffling labels within each block of three gave a mean of 120.39 correct and a maximum of 156 over [999 shuffles](out/null.txt), one-sided empirical p = 0.001. This checks the synthetic association only. The design reused the same physical assumptions on both sides. Seeds 791671 and 791672.
* **Falsification.** When FB waited two extra ticks per backward turn, the restricted decoder falsely called F on [120/120 tests](out/challenge.tsv). Admitting this possibility led to 120/120 ambiguous answers and no certified design. The equation in `same_with_wait` holds on every allowed mixture. A timing gap cannot by itself exclude waiting, an emulator or a hidden accelerator.

### Exploratory clock follow-up

[Second search](uncalibrated.py) after the planned test. The engine builds pairs by appending one independent turn per side. We supply the equal-size constraint, quotient by permutations and allow either direction and half turns. It chooses one pair of readings, first minimizing maximum workload, then maximizing the guaranteed gap. For a nine-dial limit every contrast is even and at most 36 ticks in magnitude, so gains 1 through 18 include a collision for any two strictly same-sign values. All certificates are also checked directly against the unbounded-gain criterion.

| Writing reference | First workload | Second workload | F, B, FB contrasts | Minimum dials per reading |
|---|---|---|---|---:|
| F | 6 forward, 3 backward | 9 half turns | 0, −6, 6 | 9 |
| B | 3 forward, 6 backward | 9 half turns | −6, 0, 6 | 9 |
| FB | 3 forward | 3 backward | 6, −6, 0 | 3 |

The [selected tests](out/clock.json) matched both Lean bounds. All [486 grid checks](out/clock.tsv) passed at gains 1, 19 and 103, two drifts and every allowed error pair. A symmetric reference reduced experimental workload in this model. It need not have the shortest description.

## Occam and the resident language

For prediction on a particular observer, use the same available background for all candidates. A genuinely resident decoder may then shorten a message. For comparing explanations across observers, put each selectable interpreter or primitive dictionary, translation, model, parameters and residuals in a common decodable format. Charge reusable definitions once per archive. Hold fidelity and compute limits fixed. Execution ticks enter as a separate constraint or observation. Turning ticks into an arbitrary bit penalty would change the objective.

[Occam.lean](Occam.lean) proves the break-even calculation and a portability bound. If translations preserving the thing described cost at most c and d extra bits in the two directions, a strict lead exceeding c+d bits between shortest complete messages survives the change of language. The bound is sharp given only these two inequalities. Smaller leads may be real. They lack this guarantee. A common decoder remains a choice of reference.

[Actual messages](out/messages.json) encode the turns (forward, backward, half). [Codec](codes.py) writes a gamma-coded count and a two-bit dictionary mask. A resident decoder accepts a one-bit reuse marker or a one-bit escape and the mask. Each cell has a terminated step list with a direction bit per step only when required. All 5,440 tested messages round-tripped.

| Background | F bits | B bits | FB bits |
|---|---:|---:|---:|
| F resident | 13 | 15 | 17 |
| B resident | 15 | 13 | 17 |
| Common mask | 14 | 14 | 16 |

Direct two-bit literals cost just nine bits including the count in a separate format. A common selector between literal and dictionary formats adds one bit to both. Thus the ranking reversal identifies a dependence on background. It supplies no evidence that any of these grammars is the shortest physical theory.

## Reproduce

From this directory run `nohup sh verify.sh > replay.log 2>&1` with Lean 4.16.0, Python 3.12.16, NumPy 2.3.5 and the SAN dependencies available. The script imports [Attribution.lean](../attribution/Attribution.lean), checks the four new Lean files with warnings as errors, prints axiom dependencies and compares a fresh replay byte for byte against every archived output. The [plan](https://github.com/jutaipal/self-abstracting-networks/commit/6e3b386793e4027b29eec7edc848730c88043a2e) and [frozen search](https://github.com/jutaipal/self-abstracting-networks/commit/8df7549faa580e2d22d50b4dccd508fdd9cf2d94) preceded the blind test. The clock extension is exploratory.

## Open physical question

* **Goal** — identify intrinsic physical operations from inside a system.
* **Where I stopped** — no independent physical clock, reference writer, or lower bound on unavoidable execution cost has been established for quantum mechanics and gravity.
* **Clues toward a solution** — a richer implementation can match all visible timings, but could spend another measurable resource while waiting.
* **Likely unlock** — constrain both reference and implementation independently, including resource side channels and clock response. Seek a separation that survives all those admissible alternatives.
* **Smallest discriminating experiment** — after matching output and elapsed time, meter active steps independently on one backward turn. The waiting FB uses one active step and F uses three. If dummy steps count as active too, this witness fails. No claim about the universe follows from the simulator alone.
