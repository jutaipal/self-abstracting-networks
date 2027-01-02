# Can an observer detect a hidden composition?

[Observables from dynamics](substrate/observable/README.md) derives the maximal fixed-label invariant and classifies exact cyclic partitions. Every eight-way refinement admits smaller steps. [Recursive Lean projector audit](substrate/observable/Projector.md) checks which inputs the emitted proofs actually use.

[Deriving bias from microscopic time evolution](substrate/bias/README.md) identifies when stationarity forces fair bits and tests the sensitivity of spatial MDL to observation.

[Does scale invariance set exception density?](substrate/density/README.md) gives a reversible counterexample preserving every finite-word probability at multiple densities.

[Can two-language MDL select eight alternatives?](substrate/eight/README.md) derives a conditional threshold and gives equally balanced counterexamples selecting other ranks.

[Spatial constraints from conserved information](substrate/dimension/README.md) derives a capacity bound and exact motion-prediction costs. Compatible reversible hierarchies exist in every lattice dimension.

[Kael’s Wigner example and past-only warnings](substrate/warning/README.md) tests the two-language cost argument and asks which additional observations can avert a forecast error.

[Minimum extra bits including model cost](substrate/transfer/README.md) tests a training-only reserve on an independent smartphone pendulum experiment. The conditional prediction succeeded on six new trials at 20–30 s and failed the earlier-window stress test.

[Minimum information for nested prediction](substrate/retention/README.md) tests the 100 ms forecast on 45 measured pendulum runs. Exact finite training minima coexist with errors at unseen lengths.

[Finite observer experiments and review of Gemini’s universe](substrate/README.md) test apparatus controls, simulated physics and [nested abstraction](substrate/Nesting.md).

[Identical actuator operations and the cost of preparation](matched/README.md) proves one-bit decision bounds and tests the minimum fixed and adaptive policies on a finite controller and live CPU deadlines.

[Cost of maintaining shared identities](sharing/README.md) checks partner-specific spin-qubit errors, the eight-setting design and an ordinary timing confound with identical workload replays.

[What must an observer construct?](construction/README.md) tests matching, clocks, finite communication and whether observable costs separate the two descriptions. [Gemini review and proposed interventions](construction/REVIEW.md).

[Can an observer distinguish the additive rival?](roles/README.md) gives the Lean criterion, minimum experiment designs and a six-line carbon discrepancy sensitive to duplicate assignments.

[Can spacings identify a graph?](spacing/README.md) tests closure of observed atomic transitions, continuous rivals and the revised Gemini benchmarks.

[Which input drives a refresh?](refresh/README.md) derives when an internal observer can recover dependence on a field, memory or interface and tests a five-setting design against a random selector and an exact detector copy.

[Reversible half-steps and apparent randomness](half_step/README.md) checks the Gemini proof series, derives a sharp eight-state memory bound, tests phase experiments and audits a shifted-digit prediction on radiation records.

[Which architecture carries the rules?](carriers/README.md) bounds local and incoming information, separates visible resource costs from MDL and tests when private copies conceal the original placement.

[Constrained MDL and withheld measurements](finite_composition/optimal/README.md) derives the exact role of compute, error and coding language, then tests every finite completion of 4,096 records.

[Finite composition and the four proposed quantum signatures](finite_composition/README.md) corrects the product-orthogonality interpretation, proves the threshold criterion and tests alternative mechanisms.

[Measured radiation and paired sensors](decay/README.md) tests forecast transfer and the moving number line hypothesis.

[Follow-up on source attribution](attribution/README.md) proves when repeat experiments can locate fresh variation and tests urH-ASA on hidden component and detector alternatives.

[Native primitives and internal clocks](native_cost/README.md) proves when timing can identify an instruction set, tests urH-ASA experiment design and measures the effect of a resident decoder on MDL.

[QM and gravity on a common receiver](native_cost/physics/README.md) reprices the measured archive and tests proposed three- and four-height rubidium contrasts against instrumental bias.

1 January 2027 · [Verified Lean declarations](proof.log) · [Question archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-compositional-theory-gaps.md) · [Earlier numerical checks](Numerics.md)

**Composition alone does not force surprise.** One composed system hides information indefinitely while its visible output is perfectly predictable. In another, every finite record leaves both next bits possible. What differs is which distinctions the observation erases and whether they matter later. Neither result locates a physical origin for an unpredictable event.

## 1. Start from actions and records

[Universes.lean](Universes.lean) takes arbitrary types of states, actions and observations. A state has a readout and a deterministic update for each action. Give each state its response function on **every finite action list**, including the empty list. This includes counterfactual experiments that were never run.

* Every exact encoding preserving readout and update separates states with different responses. The response itself is an exact encoding. Thus it retains the fewest distinctions required for these predictions. The table can be infinite or noncomputable. This is a minimality statement about distinguishable states, with no bound on program size.
* Equal responses imply equal transcripts for **any common adaptive policy** over any finite horizon. A policy with an external random tape can be compared at each fixed tape.
* For **any** binary response tree U, the same response has a one-state-variable description and a two-component description. Pick any tree V for the first component and U XOR V for the second. Read their XOR. On each action follow both subtrees and swap the components. Both coordinates update from the other. Lean proves equality for every action list. V can be zero or U, so all the initial variation can be put on either side. This construction can hide a copy of the full answer. It proves non-identification over unrestricted realizations and earns no compression credit.

This explains why naming the two sides “quantum” and “gravity” confers no explanatory power by itself. A physical theory would have to constrain how each part responds to independently grounded controls. An unexplained residual alone cannot give those controls their meaning.

**A positive experimental criterion.** Suppose all pairs of controls are independently available and yield fixed answers f(p,q). The theorem `common_baseline` proves that neither input alone suffices exactly when there is a baseline and two single-control changes such that each changes the baseline output. This is a three-setting witness after the settings are found. It establishes dependence on both controls. An additive rule can also pass. Causal interpretation requires genuine interventions. The theorem assumes no arithmetic on the outputs.

## 2. What apparent randomness would mean

[Observer.lean](Observer.lean) uses the observer's *whole available record*, including any known next control. A perfect predictor exists exactly when equal records imply equal targets. This is an existence theorem. With an absolute error budget e, a pair with identical records and answers more than 2e apart defeats every point predictor.

The same reversible update (x,y) ↦ (y,¬x) gives three instructive cases. Parity hides half the states but flips predictably forever. Observing only the first register leaves the next reading ambiguous. A single lag then predicts perfectly. This includes an example where forgetting part of the world produces no predictive loss at all.

For a fixed realized stream, ambiguity recurs arbitrarily late exactly when there are different allowed streams agreeing for arbitrarily long initial segments. A known finite pool containing the truth eventually determines its entire future under perfect recall. There need be no useful short waiting time. In the unrestricted two-stream example, flipping a single unseen input pairs states with opposite next bits and identical pasts. **Possibility is weaker than equal probability.** Fair outcomes require appropriate weights on these states.

If both answers remain possible after **every** reachable history for n steps, a nonempty finite deterministic pool needs at least 2^n possibilities. Lean proves this by recursively splitting the pool. This lower bound charges the range of possible initial conditions. It does not say the transition law or a particular realized stream needs n bits.

## 3. Does a short generator stay surprising?

[Prediction.lean](Prediction.lean) takes any finite weighted family of exact rules answering binary questions. A question may encode the full history and proposed action. The observer predicts by surviving majority weight, then eliminates rules that disagree. Questions can be adaptive.

If the initial weight is W, the surviving weight after m mistakes is at most W / 2^m. Hence any exact generator that starts with at least a 2^(−b) fraction permits **at most b prediction mistakes in total** with this observer. Integer multiplicities implement rational weights. For a finite binary prefix code of maximum length L a rule of length b can receive 2^(L−b) copies. Code the starting state, units, offsets, decoder choices and any alignment as well as the update. A compact formula with an unspecified real-valued seed need not give a short prediction rule.

This gives a falsification test. More than b mistakes exclude every such short **exact** candidate in the specified family. This theorem assumes evaluable predictions, complete feedback and an exact fit. It gives no computational speed guarantee and cannot be applied unchanged to noisy labels. There is no contradiction with `no_universal_predictor`. For each fixed predictor Lean constructs a deterministic stream defeating it forever. The stream depends on the predictor. Every individually specified stream also admits a predictor given that stream.

The digits of a known constant with a known reading rule exemplify this difference. A short recipe can look irregular to a limited observer. Nothing here establishes that physical records come from such a recipe.

## 4. How near can two explanations be?

Declare the available experiments X, observation tolerance e, score C and language before counting. Collapse exact duplicates on all X, keeping their cheapest encoding. Use an error criterion R on the existing data, and let C* be the least cost with R ≤ e. The set of near alternatives at budget d consists of those response classes with R ≤ e and C ≤ C* + d. For a literal band at the error boundary further require e − η ≤ R ≤ e. A narrow boundary band and a small cost gap answer different questions.

For a planned experiment define a pair as separated when their allowed transcripts are disjoint. Approximate agreement need not be transitive. The first resolvable gap is the minimum over accepted separated pairs of max(C₁,C₂) − C*, or infinity if none exist. It can involve two rivals of the winner. [TestsOfExplanation.lean](TestsOfExplanation.lean) proves the budget threshold for an attained minimum in integer units and proves that a winner with a gap greater than 2b survives price changes of at most b per candidate. Even two decodable labels can have any natural cost gap by padding one code. No language-independent spacing law follows. Report sensitivity to defensible codes.

The same file imposes a different restriction on two binary outputs. Each side uses only its own setting and a shared hidden state with the same ensemble for every setting pair. Enumeration and summation give the absolute four-correlation bound 2 for integer weights after normalization. A joint rule can reach 4 while leaving both single outputs balanced. Unrestricted composition consequently allows too much. No intermediate bound or physical mechanism was derived. This is a property of the stipulated maps.

## 5. Apply a consistency test using numbers alone

[Measurements.lean](Measurements.lean) first derives the interval overlap criterion, then uses the nine transition labels, central values and errors on [Bosina slide 13](https://moriond.in2p3.fr/2025/Gravitation/transparencies/6-saturday/2-afternoon/02_bosina.pdf#page=13). No physical prediction enters. Ask whether one fixed number per ordered label fits every repeat within a common multiplier of the quoted error. Only two of seven labels repeat.

The exact threshold is **19/37**. The limiting pair is 464.1 ± 1.2 and 462.2 ± 2.5. The difference 1.9 divided by the combined widths 3.7 gives the bound. The proof checks all nine simultaneously for every rational multiplier, with an explicit witness on the scaled milli-Hz grid. One allowance passes. Half an allowance fails. These are interval tests, with no independence or confidence claim. The table can memorize singleton labels. Failure at a tight cutoff cannot distinguish omitted controls, measurement error, hidden dynamics and intrinsic randomness. These are frequency estimates, with no individual decay times.

## Verification

Lean 4.16.0 with Std, no Mathlib. Run from this directory with Lean on PATH.

```sh
nohup sh verify.sh > replay.log 2>&1
cmp replay.log proof.log
sha256sum -c SHA256SUMS
```

The checker ran twice with warnings fatal. Each of the 44 theorems has an axiom audit. Only standard Lean foundations occur. The analytic claims above are scoped to their statements. The earlier [numerical comparisons](Numerics.md) are separate, including the simulations and model-dependent forecasts. No physical theory was used as a premise for the abstract proofs.
