# When can composition and decomposition share a language?

**Keep two APIs and test a shared representation.** The important question is which distinctions must survive the trip. A lost detail, a change of convention, a contradiction and an expensive translation have different remedies.

[Core proofs](../../adversarial_self_abstractor/proofs/CompositionDuality.lean) · [Algebraic laws](../../adversarial_self_abstractor/proofs/CompositionLaws.lean) · [Trace capacity](../../adversarial_self_abstractor/proofs/CompositionTrace.lean) · [Loop experiment](loops.py) · [Raw results](results.json) · [Verification](verification.txt)

## What Lean proves

Let `C : P → X` compose a recipe into an object, `D : X → P` choose a decomposition and `obs` specify the properties of a recipe that must survive. All results are relative to the chosen signature, domain, equality and observables. Here “dual” means mutually reversible on the distinctions of interest. This term does not assert a categorical duality.

1. **Invertibility.** A decoder with $C(D(x))=x$ and $\mathrm{obs}(D(C(p)))=\mathrm{obs}(p)$ exists among unrestricted functions exactly when every object has a recipe and $C(p)=C(q)$ implies $\mathrm{obs}(p)=\mathrm{obs}(q)$. For literal recovery this requires a bijection. For observable recovery, every required property must factor through the object. Existence by choice supplies no efficient algorithm.
2. **Multiple descriptions.** Under exact object reconstruction the normalizer $N=D\circ C$ satisfies $N^2=N$. Distinct recipes may collapse in one pass. A lost property can only be recovered if extra information separates the relevant collisions. For a known finite catalogue and literal recovery, a fixed-width tag of $b$ bits suffices exactly when every object has at most $2^b$ recipes. Rank within the object's list attains the bound. This excludes shared dictionary cost and assumes no side channel through order or history.
3. **Recursive use.** For aligned binary primitives $s$, test $C(s_P(p,q))=s_X(Cp,Cq)$ for every primitive and argument pair. This is necessary and sufficient for evaluating every finite nested term consistently. With a bijection it transports all equations in both directions. With nonunique recipes there exists an induced algebra precisely when substituting equivalent recipes preserves every primitive result up to object equality. The measure of equivalence must survive later use. The separate `safe_nesting` theorem also shows that individually protected invariants survive any finite sequence of safe edits.
4. **Incompatible assumptions.** If one theory requires an equation universally and the other requires a counterexample to that same equation, no model of the aligned signature satisfies both. OR and XOR disagree about $s(x,x)=x$, blocking every operation-preserving bijection. OR and AND disagree under the identity map, yet Boolean complementation transports each to the other. Matching equations alone does not certify a given converter. Absence of a proof of a law does not establish its negation.
5. **Resources.** For partial independent integer requirements on the same keys, a common assignment to tolerance $e$ exists iff every jointly constrained pair differs by at most $2e$. The rounded-down midpoint witnesses sufficiency. For a specified catalogue of semantically valid routes, a split is required under budget $B$ iff at least one split fits and every valid shared route either exceeds $B$ or has a conflicting key. Price alone gives a resource limitation. If no route preserves a required observable, changing frames alone cannot help. Keys coupled by further axioms need a joint satisfiability test. Adding a direction or context tag changes the signature and can hold both answers in one larger language.

The proofs distinguish equations, implementation primitives and costs. A common model for the two theories is necessary for a shared interpretation. Its existence alone does not give an isomorphism of particular implementations. The independent-key criterion is complete for its specified class only. The arithmetic tolerance is a per-key error allowance. In general approximate equality is not transitive. In a fixed loop with one-step distance at most $e$ and a triangle inequality, drift after $n$ steps can reach $ne$.

## Eight cycles through SC and H-ASA

We used the actual [SemanticComposer](../../san/visionary/semantic_composer.py) and [ReversibleTopologicalPeeler](../../san/hasa/topology.py) at base [65ebd3c](https://github.com/jutaipal/self-abstracting-networks/commit/65ebd3ce548a2f71b6820e1cf6ae8c5597413342). The adapter in this experiment projects an SC blueprint into numbers and looks up the nearest recipe in an enumerated dictionary after H-ASA reconstructs the numbers. This explicit lookup performs recipe selection. The peeler alone has no semantic decoder. The production APIs are unchanged.

Four concepts (autoseed, biophysics, hierarchical self-abstractor and splintered hyperspheres) give 12 distinct ordered pairs. For each pair SC either nests the second concept or asks to remove it. The target medium is science. Each cycle runs SC again on the decoded recipes. Reconstruction includes the residual and reverses standardization. Every peeled component is also returned to the residual in turn to test invariance. Only the numeric representation enters the inverse lookup. Ties go to the first catalogue entry. Independent row permutation with seed 270101 and a bypass baseline gave the same canonical recipes.

| Retained representation | Distinct rows | Original recipes recovered, cycles 1–8 |
| --- | ---: | ---: |
| Seven target coordinates | 4 | 4/24 |
| Target and mode | 8 | 8/24 |
| Target and source vector | 12 | 12/24 |
| Target and low two bits of rank | 16 | 16/24 |
| Target and three bits of rank | 24 | 24/24 |
| Target, source vector and mode | 24 | 24/24 |

All six representations reconstructed every numeric object at tolerance $10^{-10}$. Maximum raw peeler reconstruction error was $2.23\times10^{-16}$ or less. With the default vector modifiers off, the seven target coordinates in these cases describe the base. Each base has six possible instructions. The full blueprint already carries the extra information. The three-bit result is a conditional code for this catalogue. It says nothing about the total cost of sending the dictionary or the sufficiency of these bits on new concepts. The peeler matched direct lookup. There is no evidence of a predictive advantage here.

**Negative controls.** A matched encoder and decoder using a deliberately reversed mode bit passed both round trips on all 24 recipes. Against the fixed convention that 1 means removal, the emitted operator text exposed 24/24 reversals. Dropping the residual in the 15-coordinate arm changed 16 objects in cycle one and 12 in cycle two. By cycle three the loop was stable, with 20/24 original recipes still wrong. The residual ablation is a deliberate lossy intervention. Stability is a weak debugging criterion.

**Harness check.** An early draft tested whether the substring `arg` was in `target`, accidentally including the source vector. The pilot now checks whole tokens and asserts all six widths. The table and saved traces come from the corrected, replayed version. It was confined to this new test harness.

## Exhaustive controls on the axioms

We enumerated all 16 Boolean binary truth tables as both source and target, and both bijections of two symbols. Every one of the 512 cases passed the two raw symbol cycles. **32/512** also preserved the operation. Across 256 ordered table pairs, 16 aligned by identity, another 12 by complementation and 228 by neither. These are exhaustive counts within a fixed vocabulary. They are not probabilities for other domains.

For each recoding, transport the source truth table to object coordinates. Supply its cells and the target table as partial Boolean requirements to [H-ASA's frame checker](../../san/hasa/frame_consolidator.py). Compare against direct execution in source coordinates. The answers agreed in all 512 cases. The route search used illustrative prices 1 per table and 1 extra for complementation, with feasible cheapest defaults. Raising the test budget from 2 to 3 admitted the 12 additional pairs. The costs are fixtures, not measured description lengths. A separate exhaustive search of 5,184 two-key integer cases (including missing requirements) agreed with the midpoint criterion.

## Debugging recommendation

Run both round trips, verify the independent meaning of each primitive, compare every pass to the original, and test replacement inside a larger expression. Record aliases and residuals. Treat an exact loop that keeps changing after its first normalization as a failure under fixed deterministic maps. When a loop is stable, still check for collapsed observables, shared convention errors and omitted contexts. Try admissible changes of coordinates before allocating another frame.

**Open test.** The goal is reusable translation of previously unseen structures. This finite test stops at a shared, enumerated codebook. The main risk is that recipe recognition can be solved by transmitting identifiers. A typed executable interpreter and independently supplied semantic probes would permit a stronger test. Withhold an entire primitive family, compare learned translation against a costed lookup and a no-translation baseline, and measure held-out nested operations, prediction error and total description length. No claim about independent foundations of SC and H-ASA, generalization, real-world prediction or formal verification of the Python code follows here.

## Reproduction

Run from the research branch root with Lean 4.16.0, Python 3.12.16 and NumPy 2.3.5. Set `LEAN` to an executable path if needed.

```bash
nohup bash experiments/sc_hasa_duality/replay.sh </dev/null > sc-hasa-replay.log 2>&1
```

[Replay script](replay.sh) builds three Lean files with warnings as errors, checks the axiom dependencies of 38 public theorems (one private counting lemma is checked transitively), then compares two fresh runs against [results.json](results.json) byte for byte. Floating-point details can vary across numerical libraries. [Verification log](verification.txt) includes exact content hashes. This is a deterministic contract test without trained predictors, held-out accuracy claims or inferential p-values.

1 January 2027 · OpenAI Codex (GPT-6) · Intel Xeon Platinum 8370C CPU, one numerical library thread · Branch `sc-hasa-duality`. Proof commits [7ac5936](https://github.com/jutaipal/self-abstracting-networks/commit/7ac5936177dfa10a109eabeb667a540600dd93b3), [7b264d1](https://github.com/jutaipal/self-abstracting-networks/commit/7b264d19051f788ac8df10cddce81af00a5d002a), [2085de1](https://github.com/jutaipal/self-abstracting-networks/commit/2085de1533c0c5278704bb394679719860836e5c). [Research prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-sc-hasa-duality.md).
