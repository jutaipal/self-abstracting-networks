# Can a learner infer the composition rules?

**Yes within a local tree model.** From anonymous input–output data, the learner recovered exactly the permitted three-call expressions in 14 of 16 synthetic worlds. The two remaining worlds admitted extra expressions. The first trial in a new task was a single integer answer. With no Red Plenty, it uniquely identified the target in 44.4% of random trials and 83.2% when the learner chose the input. Counting guesses among ties gave 59.8% and 90.9%. Red Plenty lowered these to 55.9% and 89.1%.

[Research brief](output/pdf/Learning_the_rules_of_composition.pdf) · [Protocol](PROTOCOL.md) · [Primary results](results/summary.json) · [Frozen grammar](results/fit.json) · [Calibration](results/calibration.json) · [Follow-up plan](FOLLOWUP.md) · [Original worlds](results/follow_original.json) · [Fresh worlds](results/follow_fresh.json) · [Lean](Grammar.lean) · [Earlier experiment](../compose_one/README.md)

## Provenance

1 January 2027. Jussi Taipale and OpenAI Codex, GPT-6, reasoning setting unavailable. SAN urHASA-training-loop, parent 681775e, H-ASA 0.5.0 and contract 0.1. New benchmark only. No public API, defaults or main changes. Synthetic inputs only, no paid services or GPU.

| Stage | Committed snapshot |
|---|---|
| Primary protocol | [4a51ab7](https://github.com/jutaipal/self-abstracting-networks/commit/4a51ab7758c0b86faf538265cb32bc2cf1e17631) |
| Fitted grammar before scoring | [522834e](https://github.com/jutaipal/self-abstracting-networks/commit/522834e354e87cb07539d649f2ebfb99ac94238d) |
| Frozen Red Plenty weights | [e508dae](https://github.com/jutaipal/self-abstracting-networks/commit/e508dae8ae1602b249d07c582febbdfcead94671) |
| First evaluation | [f349a2d](https://github.com/jutaipal/self-abstracting-networks/commit/f349a2d0cf758e0595ce6fef942f1b4363a51102) |
| Follow-up plan | [0549aa7](https://github.com/jutaipal/self-abstracting-networks/commit/0549aa7712e9c3e4035bc19f9722566716704cd4) |
| Replication and proofs | [3f279cd](https://github.com/jutaipal/self-abstracting-networks/commit/3f279cdd74c8589addd42ac35d5050f7e76d549d) |

## What the learner gets

The [simulator](data.py) draws four anonymous operations per bank. It makes two worlds from exactly the same operations with matching counts of every symbol and input variable in the short history. Different operator pairings and argument positions are legal. Every operation has two possible terminal variables for each argument and two possible child operations distributed between its arguments. Two operations per world can take a nested operand on both sides. The simulator alone knows these facts. The learner gets four separate two-input datasets of 1,536 continuous examples and 80 older three-input tasks per world, each represented by 64 integer input–output examples. There are no instruction strings, role labels or intermediate states.

This is **one-shot identification of an unseen composition after learning from many older tasks**. The learner has a tree representation, generic operator application, three input ports, at most three calls, a finite context model and noiseless integer-polynomial structure. It receives no production list or correct history length. Repeated variables, omitted variables, repeated calls and both tree shapes are possible. There is no test-time information identifying the right operands.

1. [Semantic Composer](../../../san/visionary/semantic_composer.py) fits primitive numerical features through the existing [source adapter](../compose_one/memory.py). Round supported weights to integers and require residual below 1e−8. Feed the old tasks' final values to [induce.py](induce.py). Fit a polynomial on 48 points, require full rank and check all 64 by exact integer replay. The polynomial is internal to the parser.
2. The [urH-ASA writer](../../../san/hasa/urhasa/writer.py) synthesises each old operation over the inferred sources using free polynomial generators. It searches by call count, tests exact equality, encodes and decodes its results. Budget 40,000 applications. No task required more than two calls. All 1,280 test-world history parses reproduced their functions. Only 1,250 recovered the original syntax. A shared random permutation of the 64 response rows within each world yielded zero valid parses.
3. The **new grammar induction step** converts the recovered trees into sequences of symbols with a path of enclosing operator and argument-position pairs. It tests all suffix lengths k from zero through the maximum observed path length. The start symbol has its own choices. Every other site can emit any symbol previously observed under the same suffix. This licenses recursion. A hypothesis that joint choices at sibling sites factorise is built into this representation.
4. The two-part score is k + 1 unary bits, one V-bit symbol mask per possible context, and the ceiling of the sum of log₂ set sizes over emitted symbols. V = 7. The number of masks is two for order zero and the sum of 8ʲ for j from zero to k otherwise. This is a conditional code for the parsed trees with fixed dataset size, alphabet, arities and canonical traversal. It does not price source learning, program search, choosing the language or transmitting numerical observations. All primary worlds selected k = 1. In 85106 world 0, orders 0, 1 and 2 cost 984, 670 and 1,049 bits. An isolated unit test with unrestricted terminal substitutions selected zero.
5. [Search](search.py) generates all 26,823 bounded programs via generic argument splits. Evaluations on a 35-point integer simplex identify the 35 coefficients through degree four. Exact integer replay is required after inversion. Equivalent programs contribute one compatible function. The grammar filters this space before any answer. No test answer changes a production. The [one-example entry point](one.py) abstains on ambiguity. It encodes, decodes and returns a callable for a singleton. The evaluator independently checks covered functions, including reuse under another operation, on 32 large-magnitude input triples.

The learner sees all legal one-call and two-call histories in the primary experiment. They often cover every local substitution. Reducing two-call demonstrations by half left mean top-one scores unchanged here. Dense coverage, the small alphabet and the local model limit the conclusion. This does not demonstrate discovery of arbitrary composition principles.

## One-shot results

Eight pairs of worlds, seeds 85105–85112. Each world holds out every three-call expression. Deduplicate by function within each world, retaining 4,516 distinct test functions. There were no exact overlaps between primary test worlds or with their shorter functions. Task identity is the complete polynomial, including values away from the observation. Every target was representable and passed callable replay. This measures expressibility separately from one-shot identification.

Eight independent question pools per world, 64 distinct triples each from [−5,5]³ sampled without replacement. Earlier tasks used inputs outside that cube. Each arm receives one answer per task per pool. The active policy selects a triple maximising the number of distinct possible outputs under the learned grammar before seeing any answer. Other arms receive the same chosen input. The comparison is paired and does not optimise the input separately for the competing arms. We average across distinct functions, then across pools, worlds and banks. There are 36,128 correlated trials per condition. The eight banks are the replication units.

| Method | Random exact | Chosen exact | One bit exact | Random Brier | Random loss, bits |
|---|---:|---:|---:|---:|---:|
| Previous two-call, read once | 0% | 0% | 0% | 1.982 | 39.86 |
| Historical lookup | 0% | 0% | 0% | 1.871 | 39.86 |
| Unrestricted, through three calls | 11.86% | 26.52% | 0.01% | .881 | 4.85 |
| Grammar from the paired world | 0.26% | 0.46% | 0% | 1.826 | 39.66 |
| Inferred grammar | 59.80% | 90.92% | 0.51% | .402 | 1.36 |
| Inferred + Red Plenty | 55.91% | 89.11% | 0% | .498 | 1.72 |
| Frequency alone | 55.91% | 89.11% | 0% | .550 | 2.11 |
| True local grammar supplied to evaluator | 61.41% | 91.70% | 0.55% | .386 | 1.29 |

“Exact” is top-one functional recovery with expected fractional tie credit. Zero eligible candidates receive zero credit. Log losses clamp probabilities at 1e−12. Brier scores include an abstention class. Unique recovery excludes every guess. The unrestricted arm uniquely identified 4.05% at random and 11.71% actively. The learned grammar gave 44.44% and 83.25% respectively, with no false singleton on in-family targets. One bit never identified a unique function. With the paired world's grammar, 12.52% of random trials falsely appeared unique. Permuting whole target trajectories reduced random exact recovery to 0.48% without Red Plenty and 0.44% with it.

The two initially overpermissive languages were both in bank 85105. Each added four local permissions. They admitted 1,042 and 779 three-call programs respectively, compared with 288 legal ones. No legal three-call program was missed. In a predeclared follow-up after primary scoring, reassigning equivalent parses to minimise the joint grammar score repaired one world. Exact recovery went from 14/16 to 15/16. [Replication](replicate.py) using new coefficient pairs on 85201–85208 recovered 16/16 with either parser. The larger coefficients can separate answers more easily. Cross-study differences are descriptive.

## Red Plenty and the effect of familiarity

The off arm gives equal weight to distinct compatible functions. The empirical prior multiplies conditional symbol frequencies and sums over equivalent expressions. [Red Plenty](../../../san/hasa/red_plenty.py) mixes the two distributions. Four disjoint banks (85101–85104) calibrate one weight per question type. Sixteen distinct short functions per world are held out with all aliases excluded from fitting. The calibration target is a one-hot function identity. The continuous mixer receives the exact two-dimensional residual Gram matrix in factored form, with 35% worst-bank weight. Direct grid evaluation verifies every optimum. Prior fractions were 0.75 at random, 0.875 actively and 0.20 with a binary answer. A positive mixture with the uniform distribution preserves the frequency ranking among compatible functions.

The primary paired on-minus-off difference was −3.89 percentage points, seven losses and one win. Two-sided exact sign randomisation p = 0.0234375 under bankwise exchangeability. Other comparisons are descriptive. Frequency was calibrated on short tasks. In a new three-call task, previously seen functions were distractors. Removing the old functions before the answer gave 63.27% off and 64.20% on at random. On fresh banks the original random comparison was 66.87% versus 63.51%. Removing old functions gave 69.61% for both. This diagnostic uses the fact that the target is new. It does not establish that exclusion helps when earlier functions can recur.

## What cannot be inferred

[Lean 4](Grammar.lean) checks five statements. With faithful parses, a shared local context and complete production coverage, collecting observed productions recovers the local language. A different grammar can reject every tree with two composite children at the root. It agrees on every tree with at most two calls and differs on a three-call witness. No decoder of only that short history can be correct for both grammars. The result is conditional and does not verify the implementation.

Of 480 primary functions represented by a fork, 464 had no equivalent legal chain. On these fork-only functions random accuracy was 58.65% off and 49.76% on, rising to 91.37% and 87.53% with active input choice. These predictions rely on the learned local rules combining independently. If the true language forbids forks, the same older evidence admits no way to justify all 464 extra functions. This is a counterexample to universal identification.

## Reproduction and audit

Python 3.12.16, NumPy 2.3.5, Lean 4.16.0. One CPU thread. Primary replay took 5.25 s to fit, 4.41 s to calibrate and 18.80 s to evaluate, with peak process RSS 181,916 KiB. All 36 primary files and both follow-up files replayed byte for byte. JSON files per world contain full rules, programs, scores and failed cases. NPZ arrays include targets, coefficients, input pools, chosen indices, answers, permutation and verification inputs. Calibration and inference files preserve the old observations and exact writer codes.

Run from a disposable checkout. The replay commands regenerate results. The example uses only the inferred grammar, source operations and one observation. It identifies u2(u3(z,y),u0(y,x)) and predicts 10 on the new input (1,2,3).

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py > /tmp/san-grammar-existing.log 2>&1
cd benchmarks/urhasa/grammar_one
nohup lean Grammar.lean > proof.log 2>&1
nohup python fit.py > fit.log 2>&1
nohup python calibrate.py > calibration.log 2>&1
nohup python evaluate.py > score.log 2>&1
nohup python replicate.py > follow.log 2>&1
nohup sha256sum -c results/PRIMARY_SHA256SUMS results/FOLLOW_SHA256SUMS > verify.log 2>&1
nohup python -m unittest -v verify_grammar > tests.log 2>&1
nohup python context_control.py > context.log 2>&1
nohup python one.py 85106 0 1 -2 5 -6 --red > example.log 2>&1
```

Seven local checks passed in each import order and 35 existing SAN tests passed. The repairs in [UR-GR-01 and UR-GR-02](../../../BUGS.md) preserve all 38 archived outputs byte for byte. The original PDF records the state before the repairs.

### Dense context control after repair

[Replay](context_control.py) on replication bank 85208 used its 64 original inputs. The first 48 rows have rank 35. The earlier four-level grid had rank 29. [All 36 one-call and all 900 one-or-two-call programs](results/context_control.json) were parsed with exact functional recovery. One call alone selected order zero and admitted no deeper program. With two calls the inferred order was two, even with the true trees supplied. It licensed only 5,184/25,920 possible three-call trees. All are forks. The depth cut in training made chains look forbidden. Encoding a truncated sample economically can give the wrong extrapolation even when every short program is observed.

## Future directions

* **Existing data, assumed utility.** Test nonsynthetic calculation logs with held-out operator families. Reject grammar transfer if a direct count table performs equally well on unseen shapes.
* **Acquisition, demonstrated only within this simulator.** Compare asking one question about a fork with a repetition of an old calculation when alternative grammars disagree about joint use.
* **Exploration, deferred at the representation boundary.** Learn restrictions between siblings and charge for their code. Require better held-out likelihood on grammars with such restrictions and no loss on the present controls.
* **Open problem.** A single deterministic parse can add false productions. Joint re-parsing repaired one failure. Test exact global optimisation on ambiguous banks before using the greedy result as a basis for larger graphs.

[One controlled experiment](branch/README.md) tests the independence assumption using unseen tree requests, mixed parent permissions and one-shot transfer.
