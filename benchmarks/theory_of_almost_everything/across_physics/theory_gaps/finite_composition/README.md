# Which quantum phenomena does composition force?

2 January 2027 · [Plan](PLAN.md) · [Lean checks and replay](proof.log) · [Questions](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-finite-composition.md)

**None of the four follows from composition alone.** A graded calculation coupled to a discrete readout can have a sharp boundary while remaining deterministic, path-additive, confined by a lock and locally explainable. Even the graded part can be continuous. One such example refutes necessity. It does not rule out stronger composition laws that predict quantum phenomena.

[Follow-up on constrained MDL](optimal/README.md) proves when the shortest programs agree, checks native language effects and derives the minimum extra measurements on finite controllers.

## Correction to the archived interpretation

The [original discussion](https://github.com/jutaipal/self-abstracting-networks/blob/bf377c0b217ee9a63774a9b4a8338e9e41236b05/docs/FULL_CHAT_ARCHIVE_2026_12_27_to_2027_01_02.md#L18524) relates four phenomena to the same interface. I replayed the three cited source files at that revision with warnings as errors. The following corrections apply to the interpretation. The archived dialogue and the original valid theorems remain intact.

* [The residual theorem](https://github.com/jutaipal/self-abstracting-networks/blob/6fdb924b699f8f909614d6cba91b9b6abd988341/adversarial_self_abstractor/proofs/AntiMonaLisaIndividualityAndWormholeTheory.lean#L151) assumes a nonzero residual orthogonal to a subtraction-closed group of predictors. All single products fail that closure requirement. Their linear span already includes every coordinate. Orthogonality to every product forces the zero residual.
* [The graph theorem](https://github.com/jutaipal/self-abstracting-networks/blob/6fdb924b699f8f909614d6cba91b9b6abd988341/adversarial_self_abstractor/proofs/AntiMonaLisaIndividualityAndWormholeTheory.lean#L247) bounds the length of an existing discrete path and proves an independent dot product is zero. There is no hypothesis linking the projected vector back to the destination. No probability of traversing a barrier is derived.
* [The amplification theorem](https://github.com/jutaipal/self-abstracting-networks/blob/42091539bbd692e2f0316a181a6cf08995f4eccf/adversarial_self_abstractor/proofs/TwoAxiomTraversalMDLTheory.lean#L232) chooses the boundary cost to be the background plus a requested margin plus one. It supplies neither a probability law nor an unavoidable singularity.
* [The atlas inequalities](https://github.com/jutaipal/self-abstracting-networks/blob/570f018a4520c225b46476cabc2b0975d6b76ab1/adversarial_self_abstractor/proofs/CompositionalAtlasCapstoneTheory.lean#L73) compare prices conditional on the translation and residual costs. They do not determine those costs for physics.

### What replaces the entanglement claim?

[Product.lean](Product.lean) proves that a finite integer array W has zero contraction against every product only if W is zero. Even restricting **each local probe entry to 1 or 2** suffices. Subtracting the response of the all-ones vector from a response with one entry raised isolates that coordinate. Doing this along both axes recovers every entry. No component of the probe has to vanish.

For a nonzero **pure coefficient table** with a specified division into two systems, the relevant question is whether it factors as a single product. For integer coefficients up to nonzero common scaling this happens exactly when every two-by-two minor vanishes. A nonzero pivot constructs the factors. No limiting argument or division by a possibly zero amplitude is needed. These are the precise scalar and purity assumptions of the Lean theorem.

A table of measured joint counts has a different interpretation. The positive matrix with rows (5,4) and (4,5) has determinant 9, yet is the sum of the outer squares of (1,2) and (2,1). [Mixture.lean](Mixture.lean) proves that every finite count table at a single setting has a classical mixture representation. Testing a shared local explanation across settings requires additional assumptions. A failure of factorization alone cannot certify entanglement from such counts.

## What really is necessary?

[Interface.lean](Interface.lean) proves two statements independent of the numerical language.

1. If a finite path reaches two different visible readings, at least one adjacent step changes the reading. A nonconstant decoder on disconnected components need have no accessible crossing.
2. With a faithful encoding of the visible states, a deterministic visible update exists **exactly when** every pair of hidden states sharing a reading continues to share it after each common action. Failure gives apparent ambiguity for that reading. Longer histories can still resolve it. Every possible finite record from a fresh-bit model is also possible with a predetermined tape, including adaptive controls. This is a support result. Matching probabilities requires matching weights on tapes.

[Counterworld.lean](Counterworld.lean) constructs a switch controlling a step on a graded coordinate. The thresholded coordinate feeds back to select the next route. Both directions have an observable effect. There are two accessible sectors and an unlock control. In the same model at every resolution, path counts add, locked paths stay in their sector, complete states have unique successors and independent preparations have product coefficients. Shared classical lists of local responses obey the binary Bell bound. The separate proof [Lift.lean](Lift.lean) embeds any deterministic controller using a graded two-wire swap and a discrete comparator. The fixed-control map preserves closeness at **every** tolerance for the product neighborhood. This works for integer levels or real levels with their usual metric. Swapping the reference levels vetoes the transition. The construction is a counterexample, with no claim of minimality or physical realism.

| Phenomenon | What the extra condition would have to supply |
|---|---|
| Superposition | A vector syntax can admit sums by definition. Physical coherence needs preparations and a readout sensitive to relative alternatives. [Sign.lean](Sign.lean) characterizes sign blindness. Adding ordinary signed signals before squaring also produces interference. |
| Tunnelling | A transmission law changing support relative to the stipulated classical dynamics, plus controls excluding other open channels and false detections. |
| Apparent randomness | Hidden states that the current reading merges but a future control separates. An intrinsic random law requires additional assumptions beyond the merged record. |
| Entanglement | A choice of subsystems, admissible states and measurement maps. Excluding a common local response ensemble requires the same preparation distribution across settings and absence of communication or selection bias. |

## What urH-ASA found

The [unchanged experiment writer](../../../../../san/hasa/urhasa/experiment.py) received controls and response families. [Design](design.py) lets it compose signed contrasts with coefficients −1, 0 or 1. It minimizes settings, then maximizes the worst-case gap. The sign convention fixes the first nonzero coefficient positive. No quantum formula is supplied or recovered. Measured outputs in this study are counts in synthetic finite populations, with no sampling uncertainty claim.

| Test | Selected contrast in setting order | Null and alternative per 32 trials | Strict error limit per reading |
|---|---|---|---:|
| Two paths | closed − left − right + both | 0 versus 8 | 1 |
| Locked sector | sham − launch | 0 versus −8 | 2 |
| Replay disagreements | ordinary − restore | 16 versus 0 | 4 |
| Agreement at two binary settings per party | 00 + 01 + 10 − 11 | [0,64] versus 80 | 2 |

The last contrast is the CHSH test in agreement counts. For each local response table its single-trial score is 0 or 2. Summing over a common ensemble preserves the bound. The alternative has agreements (28,28,28,4), balanced marginals and positive joint counts. It is a deliberately constructed nonlocal test case with no claim of quantum realizability. Communication of one setting bit reproduces the entire table. A Bell violation here excludes the specified local ensemble.

The other families permit common additive backgrounds. Path contributions and the common background each range from 0 to 8. The extra coincidence term is 8. The locked launch and sham have a common background from 0 to 8. A restored tape reuses its bit while a refreshed read gives 16 disagreements in 32. Both replay settings have the same additive measurement bias from 0 to 16. All ranges scale with population size.

* All-plus and single-setting baselines gave no certified comparisons. Enumerating all signed contrasts verified the optima. For **each** omitted setting a pair of differently labelled mechanisms matches every remaining raw reading, even at perfect precision. See [plans](out/plans.json) and [omission witnesses](out/omission.json). Repetition of already known exact counts cannot resolve these collisions.
* The [test generator](terrain.py) was separate from the frozen designer. The [evaluation](evaluate.py) recovered all 16 joint assignments at each of five new scales (2, 3, 5, 11 and 37), 80/80 in total. Adding one success and one failure to every binary count and applying bounded count errors left decisions unchanged. Among 999 matched whole-label shuffles within scale the maximum was 13/80, empirical p = 0.001. The repeated sizes share the same synthetic rules. This checks implementation and association only. [Raw decisions](out/blind.tsv) · [Null](out/null.txt) · [Summary](out/results.json)
* **Every positive signature also had a different mechanism with identical readings.** A coincidence-sensitive detector, launch-related background, inaccessible deterministic tape and a communicating pair matched 160/160 enabled cases. The design rejected every identical-profile comparison as unidentifiable. The observer is restricted to the supplied channels. The alternatives could be distinguished by independently validated extra controls.

## Zeros, resolution and infinities

* An exact zero at the lock comes from making sector membership invariant under every allowed locked step. Zero interference is a cancellation of additive counts including nonzero background. Neither comes from an infinite barrier. Adding a missed channel invalidates the lock argument.
* The finite threshold has one adjacent boundary on every tested chain. The visible jump is one bit regardless of the number of input bins. The normalized finite difference can grow with refinement because the distance unit shrinks. There is no infinite reading. A uniform starting point under the saturating tick crosses with probability 1/(2n+2), positive on every grid. Reflection on the same grid gives a closed visible update.
* The Bell contrast exceeds the local bound after adding f successes and f failures to all settings exactly when f < 8s at scale s. This corrects a first draft that omitted the background term on the local side. Strictly positive outcomes therefore preserve a violation over a finite range. Equality does not separate the intervals.
* [Quantization.lean](Quantization.lean) proves that truncating entries can create or hide a nonzero minor. The product with rows (4,6) and (6,9) becomes (2,3) and (3,4) after integer division by two. The nonproduct (4,4) and (4,5) becomes all twos. A one-count perturbation can break an exact product at any positive scale.
* [Exhaustive check](resolution.py) of 65,536 strictly positive integer tables per bin size. With width two, 220 true products were misclassified by the point test and 2,024 nonproducts were hidden. Comparing diagonal product intervals instead certified 54,016 departures with zero false certificates. The remaining 11,520 were undecided by that sufficient test. This is an algebraic audit of rounding, not a count-based entanglement witness. [All widths](out/resolution.json)

## Replay and research boundary

Lean 4.16.0 with warnings as errors, Python 3.12.16 and NumPy 2.3.5. Run `nohup sh verify.sh > replay.log 2>&1` in this directory with SAN dependencies installed. Set ORIGINALS to the absolute path of the other branch's `adversarial_self_abstractor/proofs` folder to replay the three historical files too. The archived [log](proof.log) includes them. The original proofs, inputs, seeds, correction to simplification steps and the new proof audit are recoverable from [original hashes](ORIGINALS.sha256), [input hashes](INPUTS.sha256), [plan commit](https://github.com/jutaipal/self-abstracting-networks/commit/915136aa69b548747ee7da5907406f01bd806884) and [frozen search](https://github.com/jutaipal/self-abstracting-networks/commit/e625c910ee2adc308b31cbb0a051d63e2d546e56). A positive-probe simplification needed explicit reduction of a true conditional. The boundary witness needed integer arithmetic. All checks were rerun after those draft corrections.

* **Goal** — find constraints on possible worlds that force an experimentally distinguishable signature.
* **Where I stopped** — the interface alone leaves both transition rules and permissible detectors unrestricted.
* **Clues toward a solution** — mutual exclusivity, lock preservation, access to hidden memory and setting independence are distinct constraints, each with a different test.
* **Likely unlock** — derive one of these constraints independently of the observations it is intended to explain.
* **Smallest discriminating experiment** — for the two-path example, calibrate the full readout on independently combined control signals before measuring the four shutter configurations. A joint-only detector term on the controls invalidates that interference interpretation.
