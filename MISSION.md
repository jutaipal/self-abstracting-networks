# Commander's Intent (*Auftragstaktik*)

> **Nothing is sacred except predictive performance.**
> Follow Helmuth von Moltke's principle of mission command (*Auftragstaktik*): this document specifies the **objective**, the **scoreboard**, and the **inviolable scientific constraints**. Every algorithm, representation, and prototype in this repository is expendable.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence, structure, and quantitative measurements rather than described retroactively through low-information verbal concepts.

Within this repository, that mission reduces to a concrete machine-learning and statistical-modelling target:
- **Beat strong end-to-end baselines** on out-of-sample sequence-to-expression prediction, 1-bp variant-effect prediction (VEP) calibration, rare/weak mechanism recovery, and sample efficiency.
- **Solve the prior-integration problem:** demonstrate architectures and training methods that genuinely combine high-information in vitro biophysical priors (such as TF–DNA binding energies and 3D steric geometry from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D)) with holistic cell-based measurements without rigidly handicapping the learner.

For the theoretical foundation behind wide predictive modelling versus narrow concept-extraction, see [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md).

### Theory and practice together
**Principled solutions push through the fog of war.** Pure theory without empirical testing drifts into over-abstraction; pure hacking without theory overfits the leaderboard and stalls on rare, masked, or out-of-distribution mechanisms. Combine mathematical and biophysical principles (identifiability, reachability, orthogonality, compressibility $k < X$) with ruthless empirical evaluation—keeping every principle that improves prediction and discarding any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current methods in this repository—including **self-abstraction, Hasse lattices, wake–sleep, wormholes, discrete graph rewrites, feature-first learning, and every existing prototype**—are **replaceable working hypotheses**, not requirements.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to discard, replace, or bypass** any current architecture, loss function, or structural edit rule if an alternative wins cleanly on the locked scoreboard.
- Do not preserve an elegant idea that loses on out-of-sample predictive accuracy, VEP calibration, or rare-mechanism recovery.
- Read [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) first as a **map of the terrain and known dead ends** (for example: naive Hasse traversal did not consistently beat random restarts; historical-median Jacobian sketches did not beat fixed factorisation), so you do not waste compute repeating failed paths.

---

## 3. Victory Criteria (The Scoreboard)

A method advances the mission only when it improves on [LEADERBOARD.tsv](LEADERBOARD.tsv) across matched data, priors, and budgets:

1. **Out-of-sample predictive accuracy:** Lower error / higher correlation on held-out, homology-clean sequences and unseen combinatorial contexts.
2. **1-bp Variant-Effect Prediction (VEP) & calibration:** Accurate local variant effects without flank clutter or aggregate-vs-local cancellation (GAME-compatible where applicable).
3. **Rare and weak mechanism recovery:** High signed sensitivity and specificity on long-tailed, rare, or masked mechanisms—not just dominant motifs.
4. **Sample and cycle efficiency:** Reach prespecified prediction and recovery targets with fewer examples, fewer experimental cycles, and quantified wall-clock / memory cost.

---

## 4. Inviolable Constraints (Rules of War, Not Tactics)

Everything about *how* you solve the problem is free. Only these scientific integrity constraints are fixed:

1. **Zero data leakage:** Strict independence between discovery, validation/selection, and test splits, including homology filtering on biological sequences. Never select hyperparameters or models on test outcomes.
2. **No proxy gaming:** Report overall error alongside rare-mechanism recall, 1-bp VEP calibration, catastrophic error rate, and matched baseline comparisons (strong ridge/sparse, tuned CNNs, and oracle controls). State explicitly what prior information each method sees.
3. **Full reproducibility and provenance:** Commit code, seeds, raw numerical outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of biological data.

## Research branch update · 1 January 2027

[Graph edits and weak-feature replication](benchmarks/replicated_injection/README.md) tests three separate objectives from [the original research brief](AGENTS.md). Can the learner find a weak feature, can it use it in a different context, and does doing so lower error per label? The eight-task discovery screen found effects that its admission rule discarded. A learned nonlinear graph edit transferred its sign-independent output. In the PWM500 simulation the supplied prior alone beat the guarded hybrid, and a shuffled-label CNN passed the bare rare-recovery test about as often as a trained CNN. See [the scoreboards and falsifiers](benchmarks/replicated_injection/README.md#evidence) before adopting a gate. These findings leave real-assay transfer, one-base variant calibration and the full-scale baselines open.

## Separate discovery, admission and storage · 1 January 2027

- [Fresh PWM500 admission](benchmarks/pwm500_admission/README.md) continues the [replication study](benchmarks/replicated_injection/README.md). The hybrid beat the former prior on 16/16 panels. An equally informed dictionary without the CNN matched it. No method earned a rare-recovery claim under a zero-effect reference and refitted controls. Keep the better prior as a comparator. Do not promote a raw rare hit count or a switch decision as evidence for a mechanism.
- [The Theory of Almost Everything](benchmarks/theory_of_almost_everything/across_physics/README.md) tests the same distinction in a different domain. A compact archive reconstructs all 11,580 target values, but its stored errors are unavailable for prediction. The frozen H-ASA director passed both gates on 5/17 tasks, tying a fixed formula specialist. [Spectroscopy](benchmarks/theory_of_almost_everything/README.md) supplies a separate conditional byte minimum and cycle witnesses under specified laws.
- Related implementations include [H-ASA and earlier galaxy measurements](https://github.com/jutaipal/self-abstracting-networks/tree/193c2b07de6fbcbedda903d23b53f975a0735b89), the [PWM500 simulator](https://github.com/jutaipal/self-abstracting-networks/tree/0f199658c02a44c2a135f702a1a972b6b2ae68e2/benchmarks/pwm500) and [motifteach](https://github.com/jutaipal/motifteach/tree/d4dc9fd383b280e982201e0a812b8587a4ba0515). These links pin the versions used in this branch.

## Test what a shared rule buys · 1 January 2027

[Quantum matter and gravity](benchmarks/theory_of_almost_everything/across_physics/expansion/README.md) extends the [cross-physics benchmark](benchmarks/theory_of_almost_everything/across_physics/README.md) to 42 tasks. The frozen H-ASA director passed 1/15 additions. A supplied orbital correction transferred to 9/13 withheld ions with members of the same family available. A polynomial fitted across other families passed on 3/13 when the whole family was withheld. One formula can encode several separate answers at the same cost. A useful next test would require it to predict a fifth family before seeing its measurements. The separate clock and neutron comparison found no unusual disagreement under the stated noise model.

## Separate the first question from the number of rules · 1 January 2027

[The first binary distinction](benchmarks/theory_of_almost_everything/original_split/README.md) gives a test for whether the retained information can answer the scientific question. If two inputs with the same representation require conflicting answers, another rule seeing only that representation cannot resolve the conflict. Preserve the missing information or seek a new measurement. The finite Lean study also prices dispatch and corrections. On the same observations the most economical number of local rules varies with tolerance, and a different coding language beats every tree at zero error. The [earlier finite projector study](https://github.com/jutaipal/self-abstracting-networks/blob/38862f1892ae13bd8088bf4d415f58c1aee10e39/adversarial_self_abstractor/proofs/finite_projection/FINITE_QUESTIONS.md) provides the related question hierarchy.

## Charge for combining theories · 1 January 2027

[Flat and strictly bounded descriptions](benchmarks/theory_of_almost_everything/original_split/flat/README.md) separate the amount of information required from the number of systems that carry it. For three-bit matching, all 64 outcomes are fixed. A one-bit price difference between joining rules internally and separating them changes the preferred count. A 12-bit individual cap and 20-bit total cap in the short-AND code force two entries. Use these as controls when testing whether a preferred count comes from the data, the allowed operations or the budget.

## Count independent predictions · 1 January 2027

On `rsgl-replicated-graph-injection`, [total length and continuous physical constants](benchmarks/theory_of_almost_everything/across_physics/total_mdl/README.md) compares all combinations of retained H-ASA proposals with no per-program budget. On 29 measurement tables the advantage over two programs falls from 35 bytes to one when a spectral series can vary its order. The independent laboratory comparison favours zero extra response corrections under Gaussian noise. The practical test for unification is whether one rule predicts another measurement more economically after all extra structure is paid for. Naming two components of one rule cannot by itself change their joint predictive information.

## Nested fields and the self · 1 January 2027

[Finite optimal counts, physical bit budgets and longitudinal tests](benchmarks/theory_of_almost_everything/across_physics/nested_fields/README.md) on `rsgl-replicated-graph-injection` examine sharing across levels. In the clinical example, one common update with individual state ties two separate rules under one code. Its order invariance is a negative control for claims about recovery. In sequence prediction the analogous test is to ask whether context needs its own rule or whether tracking state within a shared rule predicts equally well on new groups. That transfer remains untested.

## Precision and contradictory predictions · 1 January 2027

[Quantum clock test](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/README.md) and [phase intervention](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/CONFLICT.md) on `rsgl-replicated-graph-injection` check whether composition generalises across physical settings. Two representations that agree at every training endpoint predicted opposite outcomes under partial cancellation. Preserving the phase resolved this synthetic case. A source flag can mimic an intervention during training. Require an independently settable condition or a discriminating observation before treating a disagreement as explained.

## Generating discriminating experiments · 1 January 2027

[Opt-in H-ASA contradiction stage](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/discovery/README.md) on `rsgl-replicated-graph-injection` generates rival graph interventions from endpoint data. It identifies which recorded control or pair can resolve conflicting repetitions, then seeks settings where every surviving rule makes a different prediction. A successful query identifies a member of the library conditionally. The omitted-curvature counterexample shows why predictive confirmation outside the fitting and selection process matters.

## Revising a search language · 1 January 2027

[H-ASA revision and falsification](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/discovery/language/README.md) on `rsgl-replicated-graph-injection` learns a reusable gate production from separate calibration tasks. A fixed shallow language recovered the previous 20 errors at coarse precision but missed all nested mechanisms. Reuse matched full nested search with fewer candidate evaluations and created 18 demonstrable near-ties. Finer queries separated them. Keep falsification of an earlier explanation, unique recovery and predictive equivalence separate. Charge for higher precision and count independent seeds.

## Single-source physics and joint predictions · 1 January 2027

[Weak-field phase transfer and source superposition](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/README.md) on `rsgl-replicated-graph-injection` separates fitting a phase rule from justifying its action on two delocalized masses. Preserve the failed absolute atom-phase check. Conditional interference measurements constrain entanglement under a shared linear channel. Test the channel premise directly and compare matched geometries before assigning an interaction to gravity.

## Derive graph invariants before interpreting them · 1 January 2027

[Graph-first urHASA study](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/README.md) on `rsgl-replicated-graph-injection` recovers the space of reference-independent contrasts from graph actions. A transverse geometry exposes a linear term invisible on a line. Scalar readouts still leave scale ambiguous. With the main code, sharing the path formula alone ties the shortest full program. Require any cross-domain gain to beat this baseline after pricing the language and the calibrations.

## Distinguish prediction from a change of language · 1 January 2027

[Two-reading urHASA experiment](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/README.md) on `rsgl-replicated-graph-injection` resolved the four scalar fits only after adding a mechanical reference. Relative impulse reversal defeats every case. Arbitrary task splits and within-formula vocabularies preserve predictions. [Observer-only control](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/observer/README.md) detects memory in a scalar projection, yet a purely visible recurrence matches the hidden model exactly. Require an intervention on which the two accounts disagree before inferring the mechanism.

## Test the information cost of changing resolution · 1 January 2027

[Internal observer and kinetic gas](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/observer/intervention/README.md) on `rsgl-replicated-graph-injection` shows how a projection can leave a directional residual fully explained by particle dynamics. The finite three-bit transfer fails on independent Gaussian clouds. Test new observables before declaring a description sufficient. The action-aware recurrence survived all 3,280 short interventions.

## Check what the dynamics conserve · 1 January 2027

[Additive observables](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/observer/intervention/invariants/README.md) on `rsgl-replicated-graph-injection` recovered the same relative weights from linear and quadratic observables in eight synthetic mass systems. Require transfer to a held-out collision pair. The exact criterion failed with sensor noise. The normalizations disagreed for disconnected types. Preserve these limits before testing new instruments.

## Test additive structure against mixed particle terms · 1 January 2027

[Noisy urHASA search](benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/observer/intervention/invariants/noisy_mdl/README.md) on `rsgl-replicated-graph-injection` recovered additive momentum and energy and a forward collision program at 1% component noise in eight synthetic systems. The forward task needs geometric information. At 15% noise, energy failed the strict check across all eight systems. Vary the observation language and the price of requesting a direction next.

## Which hidden distinctions are necessary? · 1 January 2027

[Observer limits](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/README.md) on `rsgl-replicated-graph-injection` proves a lower bound of 2^n deterministic possibilities for full n-step binary ambiguity and an upper bound of b mistakes for weighted majority with an exact candidate of weight fraction at least 2^(−b). The same allowed action tree can have different decompositions. An independent intervention must ground a physical attribution. Nine measured frequencies pass a label-only consistency check at error multiplier 19/37. See the [separate numerical controls](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/Numerics.md).

## When can an internal observer locate fresh variation? · 1 January 2027

[Replay and attribution](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/attribution/README.md) on `rsgl-replicated-graph-injection` gives an exact condition on visible records and shows why hidden variation can move across an unobserved boundary. The four-setting design passed 576 simulated trials under the stated controls and failed on half when replay broke. Ground the actual copy points independently before assigning a physical cause.

## Can the observer find its own boundary? · 1 January 2027

[Anonymous replay controls](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/attribution/discovery/README.md) on `rsgl-replicated-graph-injection` uses repeated attempts to estimate reliability and recover an observable hierarchy. The highest-dose synthetic test recovered 96/96 trees with an effect floor. The fresh nested-or-disjoint test recovered 78/96 without that floor, abstaining on 18. A tiny hidden overlap fooled it. Independently vary retry dependence and check proposed disjointness next.

## Radiation forecasts and aligned sensor channels · 1 January 2027

[Chronological radiation checks](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/README.md) on `rsgl-replicated-graph-injection` found that fan state helped predict indoor radon activity in a secondary comparison. No tested digit alignment predicted later observations reliably. The stock H-ASA guard suppressed all planted positives. Test a separately monitored event stream and audit gate calibration before drawing physical conclusions.

[Six-source comparison](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/LAB.md) at the same site in 2015–16. Temperature helped predict measured C-14 counts in 5,671 later windows. C-14 and Ra-226 residuals missed the predeclared four-test threshold. Separate detector and source effects before interpreting the temperature gain.

## Forecast gate and crossed radiation assignments · 1 January 2027

[Raw reader, gate controls and identifiability](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/FORECAST.md) on `rsgl-replicated-graph-injection`. The conditional-mean policy detected 16/16 original positives and 126/128 fresh strong positives with zero new selections in 512 nulls. Weak effects often escaped. Fixed real pairings give equal source and detector predictions. Crossed synthetic assignments resolve strong differential responses under additive assumptions. Test calibrated, compatible instruments and unseen assignments before physical attribution.

## Real detector moves · 1 January 2027

[Temperature transfer on rsgl-replicated-graph-injection](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/README.md). The BYU laboratory wheels crossed specimens but the reported heating summaries admit either attribution. In IRON, H-ASA left all three eligible site–counter transfers unresolved. A site prediction succeeded on one of three further replacements. Real schedules gave limited sensitivity even to planted effects. Keep the C-14 question open until individual count logs span temperatures under crossed assignments.

## Sparse crossover sensitivity · 1 January 2027

[Conditional temperature contrasts](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/README.md) on `rsgl-replicated-graph-injection`. The former sign veto often rejected a small correction to noisy measurements. An opt-in three-edge H-ASA rule increased exact recovery on fresh seeds from 107/288 to 258/288 strong and from 10/288 to 156/288 weak, with 0/864 fresh null selections by either method. Real radon attribution is still unresolved. Test a repeated fourth edge and separate calendar effects before physical interpretation.

## Retaining sparse temperature contrasts · 1 January 2027

[ISCA sensitivity and real replay](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/refine/README.md) on `rsgl-replicated-graph-injection`. Balancing information within development splits and retaining supported chronological calls recovered all 30 historical misses from 15 paired seeds. The later ISCA challenge improved from 282 to 366 exact calls in 384 strong scenarios. Both rules produced the same one false alarm in 4,992 common controls. Persistent-noise and weak cases remain difficult. No real attribution passed.

## Weak effects, false alarms and the topological peeler · 1 January 2027

[Detector schedule experiments](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/weak/README.md) on `rsgl-replicated-graph-injection` now include the reversible topological peeler from `unified-self-abstractor-api`. On fresh weak scenarios the conditional slope test improved from 361 to 779 exact recoveries out of 960. All 960 strong cases were correct. Filtering removed the earlier simulated FRME false alarm and no new controls triggered. The peeler alone made 84/1,344 false calls. Its GALL2 station proposal improved short-term prediction but failed to establish attribution. All three real transfers remain unresolved. The limiting weak contrast is the ISCA same-counter site comparison.

## Time dependence in reversible peeling · 1 January 2027

[Serial and adaptive H-ASA peelers](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay/crossover/power/weak/adaptive/README.md) on `rsgl-replicated-graph-injection`. Both versions are optional. The original is unchanged. In a generic hidden-interaction challenge the adaptive peeler reduced false calls from 66 to 4 across 256 serial controls but lost some strong calls. On crossed assignments, H-ASA with the adaptive product test recovered 46 of the 181 prior weak misses. Of these, 40 needed an increased evidence allowance. Fresh single-record weak recovery rose from 776 to 809/960, with 960/960 strong calls and no false calls in 1,344 controls. The fixed union scored 810/960 weak. Adding 15 independent simulated measurements recovered all 181 prior misses and 183 of 184 new misses. All real crossings remain unresolved.

## Conditional interaction optimality · 1 January 2027

[Lean proofs and primitive selection audit](benchmarks/primitive_interactions/README.md) on `rsgl-replicated-graph-injection` examine the Wave 0 experiments on `optimal-wormhole-theory`. The original shared screen criterion has the unique minimum QHLF. Combining it with later screen measurements gives QHLFT regardless of missing results. Some SC fits require more input families for discovery than for frozen evaluation. H-ASA plus fixed and adaptive serial peelers maximizes exact weak recoveries under the recorded error constraints among 16 unions on all three panels, with a six-way tie on new simulations. The optimum need not generalize.

## Which costs reveal native operations? · 1 January 2027

[Internal clock and native primitives](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/native_cost/README.md) on `rsgl-replicated-graph-injection`. With bounded timing error and an unknown positive integer clock gain, a symmetric reference cuts the minimum workload from nine to three dials per reading in a four-symbol simulator. Lean proves the thresholds. urH-ASA found both designs. Permitting an implementation to wait defeated identification even with all permitted operations. Quote the decoder background for each MDL comparison and keep time and message length separate.

## Native-language costs in the physics archive · 1 January 2027

[Decoder audit and laboratory proposal](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/native_cost/physics/README.md) on `rsgl-replicated-graph-injection`. In 908 records the matched math and graph representations decode to the same programs. With 7,621 measured values, selecting among term codes gave two to four templates. The best shipped archive used four. urH-ASA found a rubidium phase comparison that cancels quadratic height bias under a stated measurement model. The predicted 97 mrad is prospective. No test separated equivalent encodings.

## What does a finite interface force? · 2 January 2027

[Finite composition, product correction and experiment search](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/finite_composition/README.md) on `rsgl-replicated-graph-injection`. A connected path between different readings must have a boundary. A threshold alone forces none of the four proposed quantum effects. Even positive product probes rule out a nonzero table orthogonal to every product. Integer rounding can create or hide a nonzero minor. The frozen urH-ASA contrasts recognized all 80 finite combinations, but every positive signature also had an observational twin. Require independent constraints on detectors, replay and locality before claiming an origin.

## Does compression force quantum signatures? · 2 January 2027

[Finite constrained MDL, proofs and active controls](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/finite_composition/optimal/README.md) on `rsgl-replicated-graph-injection`. A shortest responsive controller can have none of the four signatures. At the same budget and zero error on a different record, NAND forces all four, NOR forces none and sharing a literal table ties those two possibilities. Against all 65,536 finite completions, decisions made by price alone were at chance under equal weighting. The urH-ASA measurements resolved every operational signature. Require independent constraints on physical primitives, readout and locality before inferring a mechanism.

## Where are rules carried? · 2 January 2027

[Finite carriers and resource accounting](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/carriers/README.md) on `rsgl-replicated-graph-injection`. A w-bit shift needs w bits of combined local and incoming capacity for exact recovery across all constants. Two resource comparisons separate five classes of six controlled implementations. All visible probes leave an external service tied with a protected internal processor. A warmed private cache caused 640 false attributions in 768 challenges when omitted from the model. Establish access to storage, transfer and reset independently before attributing a rule to a particular carrier.

## Can hidden memory simulate reversible half-steps? · 2 January 2027

[Audit of the Gemini proofs, a finite memory bound and a detector test](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/half_step/README.md) on `rsgl-replicated-graph-injection`. In the specified two-gate experiment eight hidden states between measurements are necessary and sufficient given a fixed, reversible, bit-preserving phase operation. A detector can refresh hidden signs and match the amplitude readout on every finite adaptive history. Establish a bound on information flowing into the experiment before inferring an origin. A frozen shifted-digit search made both detector records longer on held-out data.

## Which input drives the refresh? · 2 January 2027

[Crossed settings and hidden information](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/refresh/README.md) on `rsgl-replicated-graph-injection`. The original gates miss effects carried only by parity. With independently calibrated commands and one extra reversible operation the full response law is recoverable. urH-ASA found one extra setting per projection that separated XOR from random switching on fresh trials. Even perfect recovery cannot locate an exchangeable private bit or exclude a detector copying a control. Test control routing independently before interpreting responses as evidence about gravity.

## Can scalar spacings certify a graph? · 2 January 2027

[Matched spacings and transition assignments](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/spacing/README.md) on `rsgl-replicated-graph-injection`. Preserve the exact edge multiset while changing only its incidence. A four-term identity learned on integer inputs won all 164 ranking comparisons on six further neutral species. On 134 comparable rectangles with uncertainty, 131 original assignments and zero nearby swaps fit all four intervals. The same identity holds on a continuous affine surface. Distinguish detection of a predictive relation from identification of a physical carrier. Use the pinned correction and independent holdouts before evaluating the older scalar detector or forecasting claims.

## 2 January 2027 — internal experiments on shared state values

[Finite observer theorem and real spectral tests](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/roles/README.md) on `rsgl-replicated-graph-injection`. A continuous additive rule can match every labelled graph reading. Reusing a middle state in two roles allows a three-line test of a specified role difference. Two equal-length paths test a difference between role changes while cancelling a common offset. Across eight further NIST spectra, 41/46 complete equal-path comparisons admitted shared state values at one quoted uncertainty per line and 46/46 at four. Whole-spectrum consistency is stricter. The separate-only carbon result at four depends on a repeated wavelength. Resolve the final J = 4 component near 4038.2 nm and verify the remaining loop independently before interpreting the discrepancy.

## 2 January 2027 — what does an observer have to construct?

[Finite communication, resource limits and shared references](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/construction/README.md) on `rsgl-replicated-graph-injection`. Distinguish predictive information, causal influence and information about the implementation. A change must cross every complete communication cut in the stated local model. On 66 spectral panels, matching saved bits for graph and continuous representations alike. Conditional delay savings on GW150914 depend on filtering and history controls. A visible time penalty can distinguish restricted implementations, but cost-preserving compilation defeats attribution. The [proposed crossed experiment](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/construction/REVIEW.md) varies address novelty and simultaneous load while swapping instrument paths.

## 2 January 2027 — controls for the cost of addressing

[Shared-label test and apparatus counterexample](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/sharing/README.md) on `rsgl-replicated-graph-injection`. Lean proves eight settings necessary and sufficient above a specified noise and nuisance gap. The urH-ASA designer recovers that comparison. In published spin-qubit data, partner changes affect some individual errors at fixed count. These observations do not provide the full crossing. An ordinary host generated large time interactions, including reversals when the assignments were repeated. Require scale controls, two independent calibration workloads and separate accounting of loading and execution. Next test preloaded versus newly transmitted correspondences using the same physical drive sequence.

## 2 January 2027 — information construction with identical downstream operations

[Matched actuator experiment](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/matched/README.md) on `rsgl-replicated-graph-injection`. With an independent completion bit, a stable baseline of 8–15 spare units and an extra charge of two, the exact minima are seven fixed or three adaptive probes. With a matched bypass and an uncertain two-unit fee they become nine or four. Target-only records cannot distinguish the preparations. On fresh CPU deadlines 80/96 adaptive decisions were correct. An unmatched fee and full padding break attribution. Count prepayment and require any proposed physical test to establish an independent, observable resource effect.

## 2 January 2027 — which abstractions predict the next state?

[Finite observer experiments](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/README.md) on rsgl-replicated-graph-injection and [review of nested compression](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/Nesting.md) from unified-self-abstractor-api. Require independently bounded apparatus effects before attributing a remote response. Test prediction after coarse-graining on microstates that share coarse labels. All 78 label assignments with matched margins have the same code length. A later observable needs a rule transferable across scales.

### Nested prediction on measured trajectories · 2 January 2027

[Predictive retention](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/retention/README.md) on rsgl-replicated-graph-injection certifies 8, 6 and 4 bits per two-angle training message given a shared decoder at 50, 100 and 200 mrad. All 18 new-length runs missed the finest tolerance at least once. Use new independent trajectories to test whether reserving a margin improves whole-run coverage at matched table and message costs.

### Paying for unseen trajectories · 2 January 2027

[Model and message costs](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/transfer/README.md) on rsgl-replicated-graph-injection. Lean rules out a universal training-only price and certifies 11/9/6 bits conditional on a 337 mm/s² forecast bound. Six new smartphone pendulum trials passed at 20–30 s. At 5–15 s none of the 66 frozen models could satisfy all tolerances. Test causal detection of envelope failures on new releases, charging extra sensors, model storage and abstentions.

### Warnings and observation costs · 2 January 2027

[Two-language audit and past-only warnings](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/warning/README.md) on rsgl-replicated-graph-injection. At e = 3 wrist sensor counts a selective reading saved 13,894 bits versus always updating at the cost of 59 more misses. Even per-step hindsight cannot satisfy all cases with the offered forecasts. Test added predictability from a different measured axis on unseen people.

### Spatial constraints · 2 January 2027

[Capacity and dimension](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/dimension/README.md) on rsgl-replicated-graph-injection. Exact prediction for every later displacement costs kD bits given a coarse site after k doublings on an integer lattice with D axes. Conservation and recursion admit every rank. Seek independent bounds on the number of distinguishable fine positions per coarse site.

### Pricing spatial alternatives · 2 January 2027

[Eight-child selection](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/eight/README.md) on rsgl-replicated-graph-injection. Equal counts of block patterns and local exceptions permit every interior rank. Test selection stability under predeclared model prices and an independently measured exception density.

### Exception density · 2 January 2027

[Exact scale invariance](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/density/README.md) on rsgl-replicated-graph-injection leaves a free microscopic bias even under one fixed reversible transformation. Require an independent prediction of correlations and compare costs with a whole-record subset code.

### Stationary bias · 2 January 2027

[Time updates and observed bias](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/bias/README.md) on rsgl-replicated-graph-injection. Changing the count of ones forces fairness among full-support independent identically distributed invariant binary laws under reversible updates. With a fixed 12-symbol orbit two readouts select different spatial group sizes. Test independently justified readouts.

[Observables from dynamics](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/observable/README.md) on rsgl-replicated-graph-injection. Return times characterize intrinsic fixed labels for finite reversible dynamics. On a single cycle relative lag distinguishes endpoints and every exact eight-way refinement factors. Look for internally stored references. The [recursive projector audit](benchmarks/theory_of_almost_everything/across_physics/theory_gaps/substrate/observable/Projector.md) found identical Lean proof bodies after removing learned graph wires.

[Weighted recursive GraphLan projection](benchmarks/oblique_discovery/projector_audit/README.md) on rsgl-replicated-graph-injection. Lean now compares the independently encoded fitted seam plan and exported model, including the optional polynomial residual. Eight valid models certified. Fourteen altered exports failed at the proof. Cross-language numerical agreement remains an experimental check.
