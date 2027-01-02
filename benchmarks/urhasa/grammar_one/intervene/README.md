# Discovering the intervention from anonymous controls

**Yes, within the supplied action space.** The search recovered two different ways to expose hidden changes. It also found a regime in which no available measurement could decide. A deliberately broken transfer assumption fooled it on every hidden change.

[Research brief](output/pdf/Finding_the_right_experiment.pdf) · [Protocol](PROTOCOL.md) · [Follow-up](FOLLOWUP.md) · [Prior paired study](../paired/README.md) · [Raw results](results/) · [Checksums](REPLAY.sha256)

2 January 2027 · Jussi Taipale and OpenAI Codex (GPT-6, reasoning setting unavailable). SAN urHASA-training-loop after cf55836. Protocol 46ca1f5, readers and discovery archive 400137e, policies locked 347c690, primary evaluation and new question 4292c40, reference policy frozen 90045f5, tests and data bf93cb75bc9d0805a8b21d8dd740b56c31690cb1. No changes to library APIs or defaults. Research question and authorship are preserved in the protocol.

## Information available to the learner

A target has four operations. Each row of its response table records whether a nested computation is permitted at baseline and after four individual controls. Its 20 bits are packed with bit 5i for the baseline and 5i+1+j for control j on operation i. The [earlier study](../exceptions/README.md) inferred 94 possible tables from incomplete three-operation evidence. The present planner uses that list, the sensor and control correspondence, and the hypothesis that the apparent table y is either unchanged or two bits away from an ordinary origin x. We reserve all two-bit changes that still look legal for evaluation.

The action interface exposes reset, three anonymous buttons and a display. Each button has 32 measured token transitions. Supplying these 96 transitions per interface is an explicit resource. There are no action sequences, names of effective manipulations, true groups, latent flags or indication of which instrument is in use. We designed the simulator and knew the alternatives. The search learns how to intervene, within a supplied physical interface and observation model.

1. **Read arithmetic.** [freeze.py](freeze.py) calls the established [SC and urH-ASA fit](../sharing/learn.py). Semantic Composer estimates coefficients on 1,536 samples per operation. The writer translates the terms and parses 80 calculations on 64 input triples. The fitted grammar supplies integer tests. The learned Boolean gate distinguishes ordinary and blocked outputs. The evaluator checks arithmetic against the simulator. Seeds 87101–87104 use 16 distinct normalized coefficient pairs absent from the preceding paired and exception runs. Only 87101 is used to learn interventions. Each of the three held-out arithmetic systems has its own locally fitted reader.
2. **Compose the buttons.** [discover.py](discover.py) uses the urH-ASA finite writer to synthesize every displayed state from a nullary reset and unary button operations. Encoding, decoding and independent breadth-first search verify all 32 shortest programs on each of four scrambled interfaces (87201–87204). Only 88–92 term evaluations were needed per interface. The result includes programs up to nine presses long. A single button cannot expose any hidden link.
3. **Learn their effects.** At reset we provide 42 anonymous cases per fold, two intact and 40 visibly inconsistent. Each has a unique ordinary explanation within one bit. For each sensor q, the four combinations of ordinary and apparent bit are represented. The policy tries programs, checking ordinary/apparent inputs 11, 00, 10 and 01, stopping at the first failure to return the ordinary value. Checking intact responses prevents selecting a program that merely forces a constant. Two folds keep every target's possible origins outside its calibration origins. Fold zero suffices for every ambiguous target. No hidden double occurs in discovery. Clean examples alone give identical responses in all three devices.
4. **Design the tests.** The unrestricted planner uses the full empirical table of outcomes by program, sensor and the two local bits. This conditional sufficiency assumption is supplied. Its validity on the matched devices is checked exhaustively on held-out integer ledgers, including all nonselected measurements. A cheaper search-only policy keeps the first witnessed program for one direction of each distinct difference mask. It does not consult the full audit. A separate exact search and calibration procedure supplies experiment selection around the existing urH-ASA writer and SC.

[device.py](device.py) defines the hidden apparatus. Rotations and a pulse flipping three adjacent lines control a five-line register. Four lines disable operations and the fifth is auxiliary. An unavailable receiver or control forces a blocked response. In the first device any reduced participation suspends the exception. In the second only the auxiliary switch with all operations present suspends it. In the third it persists. These choices are synthetic and deterministic.

## Discovery costs and Red Plenty

For each fold the initial 42 × 20 = 840 archive readings, transition observations and arithmetic fits are separate from the following costs. The table reports mean additional scalar calibration readings over four interface scramblings. The full audit uses 31 × 20 × 4 = 2,480 nonhome observations per fold per device. It is a distinct route for certification, separate from short search. The saved calibration cache contains extra simulator responses to allow replay.

| Search | Reduced participation | Auxiliary only | Persistent |
|---|---:|---:|---:|
| Random order, 64 permutations | 47.40 | 152.625 | 270 |
| Shortest program first | 50.50 | 164.50 | 270 |
| Pilot, Red Plenty off | 527.25 | 532.50 | 766 |
| Pilot, Red Plenty on | 527.25 | 520.00 | 766 |
| Pilot, pooled sensor frequency | 524.75 | 520.00 | 766 |
| Pilot, related sensors | 520.00 | 520.00 | 766 |

Each pilot costs 4 baseline sensors × 31 programs × 4 checks = 496 readings, included above. Off ranks by smoothed success frequency for the program length. On fits SAN's continuous Kantorovich mixer with whole-sensor exclusion and 0.35 weight on worst-group loss. Its secondary estimate pools success at the same state on other sensors. The related comparison averages the two endpoints' baseline results. With reduced participation, Red Plenty rejected transfer (grouped loss 0.344086 versus 0.282956). On the auxiliary device it accepted it fully (0 versus 0.029227). A simpler pooled rule matched the gain. The pilot was expensive relative to direct search. Random is a calibration cost control. All nonrandom policies using full programs were run on the held-out targets.

The short search tests one representative sensor per difference and can abstain if no witness is found. Its failure alone cannot certify impossibility. That conclusion uses the complete audit. One-button search used six readings and failed on every ambiguous target. The intact-only null, lookup indices, program codes, search traces and fitted weights are in [tests.py](tests.py), [programs.json](results/programs.json) and [search.json](results/search.json).

## Primary evaluation

The evaluator independently enumerates ordinary physical states and all two-bit changes, keeping 94 intact cases and the 144 concealed changes out of 17,860. It executes each composed sequence by a separate register implementation. All control choices see only requested integers. The three new arithmetic systems and four scrambled interfaces repeat these structural cases, so denominators are not multiplied by twelve.

| Response on hidden changes | Detected / 144 | False alarms / 94 | Abstain | Mean extra readings | Worst |
|---|---:|---:|---:|---:|---:|
| Reduced participation | 144 | 0 | 0 | 1.6134 | 6 |
| Auxiliary only | 144 | 0 | 0 | 1.6134 | 6 |
| Persistent throughout | 0 | 0 | 220 | 0 | 0 |
| Single errors respond, doubles persist | 0 | 0 | 0 | 2.0168 | 6 |

The last row is catastrophic false reassurance. All 144 hidden cases were called clean. On the persistent device 18 unchanged cases cannot have a hidden alternative, so abstention on the other 220 is appropriate. In the two successful rows mean cost on hidden changes alone was 1.6667. Detection costs start after the initial 20 readings. They are identical with and without the frozen Red Plenty prior under uniform enumeration. That prior changes 12 of 76 nontrivial orders. Its own weighted objective averaged over those 76 patterns drops from 1.5809 to 1.5472, which does not establish a real-world improvement.

**What was discovered.** On interface 87201 the writer found 2, 1, 2 for a test of the first pair. This took the third operation offline. For the alternative device it found 2, 0, 0, 2, 0, 2 and kept all four active. Across the original device's six candidate links the shortest useful sequences used two to four presses and disabled one or two operations. Reporting one reading as an experiment excludes the button presses. [evaluation.json](results/evaluation.json) reports both, with reset before each scalar.

**Permutation control.** [null.py](null.py) reassigned whole nonhome states jointly across sensors and cases 999 times per interface. The uniform-order policy's mean null balanced accuracy was 0.623–0.627 on the first device and 0.572–0.576 on the second. Including the identity gives tail fractions 0.001 and 0.022–0.031 respectively for a perfect score. In the second device one useful state can coincide by chance. These are descriptive randomization checks on four versions of the same instrument. They do not provide four independent confirmations.

## Exact bounds

For a set of possible worlds, depth is zero when all verdicts agree. Otherwise it is one plus the minimum over separating scalar requests of the maximum depth of either child. A fixed batch must separate every pair with different verdicts. [plan.py](plan.py) and [transfer.py](transfer.py) deduplicate identical or inverted response partitions. The [C++ solver](../sharing/exhaustive.cpp) exhausts adaptive splits and fixed subsets. Independent Python searches check that one fewer measurement is infeasible and optimize mean cost subject to the minimum worst case. The target's numerical output reveals only the single decoded bit because fallback is fixed per sensor.

For k possible hidden origins, their differences are disjoint reciprocal links. On the unchanged path a scalar can exclude at most one alternative. One measured direction for every candidate suffices on either solvable device. The minimum is therefore k. Among 94 apparent observations, 18 need zero, 24 need one, 42 need two, eight need three and two need six. If multiple readings under one setting count as a batch, exact set cover gives at most three settings for reduced participation and one for auxiliary control. A second check enumerates smaller batches directly from the held-out physical ledgers. These bounds have different units. The shortest individual programs need not minimize the number of distinct settings.

## Follow-up after the observed failure

Reuse the empirically calibrated response functions of the same interface while hiding which one applies. A reference with apparent code 33893 has just one ordinary explanation, 33825, within two errors. It is a visible double with a different origin from all ambiguous targets. The reference costs another 20 initial readings unless already available. Every follow-up on either sample counts toward depth.

| Library with k > 0 | Adaptive minimum | Fixed minimum | Worst adaptive | Mean off / on |
|---|---:|---:|---:|---:|
| Two solvable types, no reference | 2k | 2k | 12 | 2.9244 / 2.9244 |
| Two solvable types with reference | k + 1 | 2k | 7 | 2.4874 / 2.4874 |
| Also allow persistence, no reference | Impossible | Impossible | — | — |
| Also allow persistence, with reference | k + 2 | 2k + 2 | 8 | 2.6162 / 2.6162 |

The formulas summarize exhaustive checks for attained k values 1, 2, 3 and 6. The 18 cases with k zero always need zero. Means include them. For the last two rows a third label is required when the actual response regime leaves a changed and a clean origin indistinguishable. A binary answer is impossible in those cases. With the reference all 714 decisions across the three regimes were correct, including 220 abstentions and all 288 identifiable changes. A pre-existing reference saves five readings in the hardest two-regime case. Acquiring all 20 initial reference values solely for that target would cost more than the saving.

When all doubles persist the reference makes the policy abstain on each ambiguous case, preventing all 144 false negatives. With selective persistence only on legal-looking changes, the reference recovers and the target remains indistinguishable from a clean device. All 144 are again missed. The tests compare entire response arrays in this counterexample. No ordering of these measurements can break equal transcripts. [Transfer trees](results/transfer.json) · [Replay](results/recheck.json)

## Scope and reproducibility

- **Disproven here** — A successful intervention on a visible error always transfers to a hidden error. A useful ranking prior always repays its own data cost.
- **Goal** — Learn when the response transfers outside the observed calibration family.
- **Where I stopped** — The control vocabulary is finite and supplied. An intervention with identical observable outputs on two histories contains no evidence for choosing between them.
- **Clues toward a solution** — A matched reference separates ordinary persistence from a working manipulation. Selective persistence defeats that comparison.
- **Likely unlock** — Add an independent measurement of history, or a reversible perturbation with a separately checked effect. Evaluate on new mechanisms and noisy measurements. Neither an ANN nor a biological system was tested.

The stored result arrays use integer sensor values, or a lossless two-value dictionary per sensor in [targets.npz](results/targets.npz). Unpack each packed target with NumPy unpackbits along the last axis, count 20, then index the bank's sensor dictionary. The display order is token ID. Traces encode 20 × token + sensor, adding 640 for a reference. The follow-up reuses the primary test cases and is exploratory.

From a disposable checkout at the repository root with SAN dependencies, NumPy 2.3.5, Python 3.12.16 and a C++17 compiler. The PDF renderer additionally uses ReportLab and Liberation Sans.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd benchmarks/urhasa/grammar_one
nohup bash -eo pipefail -c '
bash intervene/replay.sh
python -m unittest -q verify_grammar branch.tests sharing.tests sharing.test_sampler incomplete.audit incomplete.test_implications incomplete.test_witness exceptions.tests paired.tests
(cd intervene && python brief.py)
cd ../../..
python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_urhasa_noisy.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py
' > /tmp/san-intervene.log 2>&1
```

Replay reproduced all 13 files exactly in 19.2 seconds with 122,484 KiB peak child RSS on this CPU environment. Eight new checks, 52 preceding benchmark tests and 44 SAN tests passed. The environment's AnyIO plugin issued a pytest deprecation warning.
