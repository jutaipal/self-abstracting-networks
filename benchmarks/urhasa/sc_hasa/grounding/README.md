# Can urHASA tell injection from peeling without an action label?

**Yes, given an observable effect with a stable meaning.** The experiment identifies which anonymous action sets a bit and which clears it. A sensor of unknown polarity leaves these meanings interchangeable. The current Semantic Composer (SC) emits instructions. It offers no independent measurement of a rendered result. We tested that distinction in two ways.

1. With SC alone, markers reveal a difference in how the plans handle **optional style invariants**. This distinguishes the two implementations under a convention about the more permissive action. On ordinary plans with those options disabled, the marker assay abstains.
2. With a small external **set executor**, urHASA chooses two initial states and learns both effects from the resulting sets. This needs no example labelled injection or peeling. The executor supplies an interpretation of the English directives and the sensor supplies a trusted notion of membership. These are the remaining assumptions.

[Results](summary.json) · [Replay log and hashes](verification.txt) · [Previous anchored study](../README.md) · [Prompt](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-urhasa-active-grounding.md)

## What was learned from an effect?

The [experiment designer](effect_fit.py) knows only that two opaque actions can independently change each of three bits according to its previous value. It admits every unary Boolean function at each site, including identity and toggling. Both actions could be identical. The 4⁶ = 4,096 candidate models have no action-name prior. The designer searches subsets of the eight initial states in increasing size. It chooses the first batch distinguishing every pair of models.

It chose the empty and full sets. Each is given to both actions, costing four SC calls per fit. For illustration, the [first frozen fit](effects.json) recorded the following three-bit sets.

| Initial state | Action 0 | Action 1 |
| --- | --- | --- |
| 000 | 001 | 000 |
| 111 | 111 | 110 |

The two distractors persist. The last bit always ends up present under action 0 and absent under action 1. A single initial state leaves 64 models consistent. Both observations together determine one model in each of 24 fits. The mirrored assignment reverses the roles. The urHASA writer compiled the six learned transitions into 34-bit programs using H-ASA's native frame predicate. Bit counts cover emitted code under the fixed signatures, excluding the experiment, executor, layout and library.

[execute.py](execute.py) applies the two specific SC directive templates by set union or difference. It sees an instruction and a set. Its caller knows the API dispatch. Neither action strings, directive text, known addresses nor the scorer reach the model fitter. Marker collection and this execution test are separate experiments. The second uses no optional style flags and no earlier fitted programs.

### Nested execution with no refitting

[Protocol](EXECUTION.md) · [Frozen programs](https://github.com/jutaipal/self-abstracting-networks/commit/ec3647fb2da09abbbd53d27ff8142be091b71222) · [Independent scorer](effect_test.py) · [Raw paths](executed.jsonl)

The scorer never imports the execution interpreter. It uses a different part of the SC output, the unmarked coherence checks, to determine required presence or exclusion. It tests each resulting state with H-ASA's frame verifier and direct bit equality. The separate checks share SC's generator, so they provide a software consistency test with no independent physical ground truth.

We tested 96 fresh tree syntaxes at depths 4 and 8, each with both label assignments, both actions and fusion. Children feed structural values to parents. The benchmark orders action effects in postorder, with fusion contributing context. It renames the single affected field to each requested key. Of 192 evaluated trees, 188 rewrote a key. Every tree starts from all eight sets. The 1,540 action occurrences yield 12,320 state comparisons.

| Method | Trees correct at every step | Trees with correct final state | Wrong intermediate or terminal states |
| --- | ---: | ---: | ---: |
| Learned | 192/192 | 192/192 | 0 |
| Always assign the positive role to ID 0 | 96/192 | 96/192 | 6,160 |
| Invert every action | 0/192 | 0/192 | 12,320 |
| Corrupt the first action only | 0/192 | 172/192 | 3,728 |

**Debug each write.** Later writes masked the first error on 89.6% of the trees. A correct endpoint does not certify the history. In separate instrument controls the learner recovered no change and toggling in 24/24 fits each. Inverting only the target readout reversed both learned meanings in 24/24 fits. Inverting all readouts also made both distractors appear to toggle. Without a trusted target sensor, the first of these faults cannot be detected within this model.

## What can the native plan reveal?

[Initial protocol](PROTOCOL.md) · [Generic planner](../../../../san/hasa/urhasa/interventions.py) · [Apparatus](apparatus.py) · [Frozen programs](frozen.json) · [First test](blind_test.py) · [Raw episodes](results)

Six input fields were permuted in each layout. For any chosen subset the apparatus placed the same fresh random marker in those fields, then read one bit per action indicating its occurrence in the locked invariants or operation rules. It never interpreted the surrounding words. The planner considered all 64 possible disjunctive response masks independently per action. It minimized the worst remaining number of candidate pairs, breaking ties by predicted disagreement and sparsity.

* Full identification took six paired interventions (12 calls). The optimal schedule coincided with a fixed singleton sweep on all 24 fits. No adaptive speed gain appeared. First unequal readings occurred on steps 1, 2 or 5. Of 1,536 random six-mask schedules, 1,142 found a split and none uniquely identified the full pair. These dependent schedules serve as controls.
* The response model passed all 1,536 paired mask checks. Markers differed on 288, numerical seven-component vectors on zero. Both modes mention the source motif, including in a removal instruction. Both retain the base invariant. The extra fields are the optional masterpiece and kintsugi invariants. Turning both off or blanking the sensor led to 24/24 abstentions in each control.
* The observed binary language used one shared and one differing channel. It yielded OR and first projection. urHASA compiled these into 19-bit programs using the H-ASA predicate that both inputs are false (NOR). The reverse translation of NOR failed in all fits. Composition of these monotone source operations stays monotone. This is a restriction of this particular vocabulary. Neither the results nor the proofs establish incompatible axioms for the two systems.

### One new query after calibration

[Protocol](TRANSFER.md) · [Design search](design.py) · [Frozen probes](designs.json) · [Transfer observations](transfer.json)

With the layout held fixed, the designer discarded the action ordering and searched the unused masks. It found a two-field probe whose possible answers under either ordering were disjoint even after any single field loss. After fresh anonymisation, one paired intervention identified 24/24 clean and 144/144 single-loss assignments. The first distinguishing singleton resolved 24/24 and 120/144 respectively. Both abstained on all 24 double losses. This tests robustness to loss, with no guarantee against deceptive readouts.

### Nested checks and misleading agreement

The frozen writer matched 2,304/2,304 marker evaluations on 576 fresh trees at depths 2, 4 and 6. Using ordinary unmarked directives as a separate witness, it matched all 3,950 node obligations, evenly divided between signs. Fixed IDs matched 1,975 nodes and global reversal matched zero. Global reversal nevertheless preserved every conflict verdict, and 428/576 complete truth tables still matched because both were unsatisfiable on three shared keys. This included every depth-6 tree.

A [separately specified follow-up](FALSIFICATION.md) assigned each action a unique key and used SC coherence checks as the witness. On 288 fresh trees at depths 3, 5 and 7 the [scorer](satisfiable.py) checked one satisfying assignment and every single-key perturbation (2,058 decisions, 1,770 actions). The learned mapping passed 288/288 trees, fixed ID 144, inversion zero and one wrong action zero. [Raw decisions](independent.jsonl) preserve these outcomes. These simultaneous obligations and the sequential write model above answer different questions.

## Formal boundary and remaining work

[Grounding.lean](Grounding.lean) proves that two fixed deterministic worlds are distinguishable by a finite adaptive experiment exactly when some query has different answers. It also treats conflict symmetry and singleton probes. [Effects.lean](Effects.lean) proves that a batch identifies all independent unary response models exactly when it covers both input values at every field. Two complementary states suffice and one fails with nonempty fields and actions. The bound is for full identification within that class. If two specific opposite constant writes are already guaranteed, one observation on the right field suffices. Cross-field interactions can invalidate the two-state result.

**Goal.** Ground actual changes in an independently observed output. **Where this stops.** SC emits a plan and the reference executor fixes its toy semantics. **Clue.** Optional fields can identify implementation choices even though the intended motif is mentioned by both. **Likely unlock.** Measure a controlled token before and after execution by a separate backend, blind its action names and hold out whole action families. Retire the style proxy as soon as this becomes available.

## Reproduction and raw formats

From the branch root use Python 3.12.16, NumPy 2.3.5 and Lean 4.16.0 on PATH, or set LEAN to its absolute executable path.

```bash
nohup bash benchmarks/urhasa/sc_hasa/grounding/replay.sh </dev/null > grounding-replay.log 2>&1
```

[Replay](replay.sh) stages only the pinned source modules in a temporary namespace, checks ten Lean theorems with warnings as errors, checks the axiom lists, regenerates the checkpoints and compares all results byte for byte. All comparisons passed. In each series, 12 seeded layouts (91031–91042) have paired label assignments, disjoint random streams for calibration and scoring, and repeated or related subtrees. Counts describe deterministic tests. They are unsuitable as independent statistical replicates. Calibration sees only primitive calls. Tree generation starts after freezing.

* Per-seed JSONL has two records. A tree stores depth, expression, marker triples (leaves, observed, predicted), events (anonymous ID, key, witness) and three method scores (correct nodes, perfect tree, source and translated truth masks, conflict match).
* Independent JSONL stores seed, mirror, depth, prefix expression, reference bits, predicted bits, motif count, conflict-bearing node count and the four truth strings in learned, fixed, inverted and single-error order. The positive state comes first.
* Execution JSONL stores seed, mirror, depth, prefix expression, postorder events and eight histories in ascending initial-state order. Each history gives reference, learned, fixed, inverted and first-error paths. Each digit encodes the three-bit state after a write. In prefix trees a period is a leaf, F is fusion and 0 and 1 are anonymous actions.
* Transfer trials store disabled mask and the observation and decision for each probe. Null denotes abstention. The independent audit is stored separately as the reference.

OpenAI Codex (GPT-6), 1 January 2027, Intel Xeon Platinum 8370C, single numerical library thread. Branch `urhasa-sc-hasa-translation`, starting at [fa3b003](https://github.com/jutaipal/self-abstracting-networks/commit/fa3b00324c97356b8d818b32acabd25fbdda19b4). The new planner is opt-in. Existing SC, H-ASA and urHASA defaults are unchanged.
