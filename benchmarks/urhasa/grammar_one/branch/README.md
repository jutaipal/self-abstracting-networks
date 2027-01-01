# Can one experiment discover whether substitutions combine freely?

**Sometimes.** The learner can request a specific calculation at an input it chooses. With one permission shared across the grammar it identified the rule in 31 of 32 simulated environments and 32 of 32 on replication. Checking ties in the old parses before choosing a request repaired the one error. With separate permissions for two parents, one answer never identifies the complete pair. A veto can still disprove global independence. If the experimenter cannot specify the calculation, the best achievable classification here falls to about 56%.

[Brief](output/pdf/One_experiment_for_two_branches.pdf) · [Opening study](../README.md) · [Protocol](PROTOCOL.md) · [Stress plan](STRESS.md) · [Guarded transfer](TRANSFER.md) · [All numerical results](results/)

1 January 2027. Jussi Taipale and OpenAI Codex, GPT-6, reasoning setting unavailable. SAN urHASA-training-loop from b9a07ec, H-ASA 0.5.0, contract 0.1. This is a new synthetic benchmark. No public API, defaults or main changes. No paid inference or GPU. A CPU run takes a few minutes with one BLAS thread. The analytic arguments below and the finite checks are separate from [the earlier Lean result](../Grammar.lean). [OneProbe.lean](OneProbe.lean) now proves six results, including exact separation with one observation and the two-site obstruction. Lean 4.16.0 checks both files.

## Chronology and boundary

| Stage | Immutable record |
|---|---|
| UR-GR-01 and UR-GR-02 repairs, all 38 earlier files identical | [0b5fa82](https://github.com/jutaipal/self-abstracting-networks/commit/0b5fa827cf3a925f638344388295f53b7d218968) |
| Protocol | [0222fd5](https://github.com/jutaipal/self-abstracting-networks/commit/0222fd551cd69aef236c413054685ffb20a80dfa) |
| Requests before scoring | [36a2bb0](https://github.com/jutaipal/self-abstracting-networks/commit/36a2bb041c8a44250df04664d390b76ef185465c) |
| Primary and replication scores including the mistaken request | [870e955](https://github.com/jutaipal/self-abstracting-networks/commit/870e955fd2dc1eef6a5d05d4f171dbdc9a3fb03a) |
| Follow-up plan and new diagonal coincidences | [aebaac4](https://github.com/jutaipal/self-abstracting-networks/commit/aebaac4db6269fdba700ad34d9fafbc323b4c12a) |
| Revised requests and stress responses | [3d084de](https://github.com/jutaipal/self-abstracting-networks/commit/3d084def2de6e3028190e640c02574ce8d82bb22) |
| Transfer plan | [80fef18](https://github.com/jutaipal/self-abstracting-networks/commit/80fef187bf22acf322c69302870c6fa91ef8527b) |

The common input–output data contain no examples of simultaneous nested operands. Each bank gives four anonymous operations with 1,536 observations each. Two local grammars per bank have 80 short tasks with 64 observations each. [SC](../../../../san/visionary/semantic_composer.py) and the [urH-ASA writer](../../../../san/hasa/urhasa/writer.py) learn operators and recover old trees, using the [original polynomial and context assumptions](../README.md) and [greedy parse revision](../replicate.py). A pair of simulators shares all these observations exactly. Only the three-call permission differs.

The [new planner](design.py) collects which tuples of child arities occurred at each operator. In one hypothesis each locally permitted argument can be substituted independently. In the other, the joint tuple of arities must also have occurred. The algorithm searches the disagreement between their bounded closures. It receives no fork indicator or simulator rules. Each request names a tree and a triple. The sensor returns its arithmetic value if permitted. If blocked it silently returns zero, the left child or the right child. These are known possible responses. Each is a separate trial. No learner receives all three. Prefer a function absent from the agreement set, then maximise the smallest numerical distance from the possible blocked values over 64 triples. There is no supervised task identifying the gate.

This is discovery **inside a supplied family**. Local substitution, joint arity constraints, three calls, exact integer arithmetic and access to interventions are assumptions. Other couplings could preserve all observed answers. Independence means closure under recombining legal branches. The open system can multiply branch values and therefore need not be additive.

## Results before the follow-up

Each number is averaged over both regimes, both local grammars and eight independent coefficient banks. The random calculation is integrated over every eligible request, every pool input and the three alternative sensors. Ambiguous and unsupported replies count as failures. The cohorts use distinct normalized operator pairs, with maximum coefficient magnitudes 11–13 and 14–16 respectively. Calibration is unchanged from the older study.

| Correct structural decisions | 85301–85308 | 85401–85408 |
|---|---:|---:|
| Repeat a known calculation | 0% | 0% |
| Random new request and input | 10.75% | 10.90% |
| First disagreement and first input | 86.46% | 100% |
| Chosen tree at random input | 94.79% | 96.71% |
| Chosen tree and input | 96.88% | 100% |
| Exchange answers between paired regimes | 3.13% | 0% |
| Exact language on untested expressions | 87.50% | 100% |

The prespecified paired gain over random requests was 86.12 percentage points. All eight primary bank differences were positive. Two-sided exact sign randomisation under exchangeability gave p = 0.0078125. Other contrasts are descriptive. Random requests were ambiguous 85.79% of the time, unsupported 3.24% and decisively wrong 0.22%. Most benefit came from choosing a disputed tree. No special advantage over a direct search of the same two closures is implied.

### How a spurious edge fooled the test

At 85305/0 the two operations 13x + 7y − xy and 8x + 12y − xy agree whenever x = y. The parser selected one explanation and licensed an extra edge. The question itself was illegal under both rules. A veto was misread as evidence of dependence. The naïve probe slightly reduced random one-shot accuracy from 75.56% to 75.44% and chosen accuracy from 98.45% to 98.19%. With Red Plenty the post-probe values were 72.51% and 97.77%. In the clean replication the original and guarded methods agreed.

The [follow-up](stress.py) intersects the productions over all shortest parses of each old function, then unions these necessary productions across observations. If a true parse is among the shortest, each retained production for that observation belongs to the true parse. Coverage is not guaranteed. This strategy repaired the primary error and kept all requests. On eight new banks 85501–85508 deliberately containing diagonal coincidences, correct decisions rose from 23/32 to 32/32 and exact remaining languages from 4/32 to 32/32. Both original groups also had 32/32 exact remaining languages after guarding. This is conditional on the local coverage and short parse assumptions.

## Two different one-shot questions

**One structural observation per environment, then one example per task.** A shared probe can be amortised across new tasks. No test example trains the planner. Each unknown task gets one integer output on a random or learner-chosen input, evaluated separately in four disjoint pools. The input chosen by the guarded free grammar maximises distinct outputs. All methods see the same inputs. Exclude all measured-function aliases, and exclude every previously observed function as a target. Older functions can be distractors. There are 8,656 and 8,688 function–regime pairs, with substantial overlap across regimes by construction. The bank is the replication unit.

| Guarded follow-up | Primary random | Primary chosen | Replica random | Replica chosen |
|---|---:|---:|---:|---:|
| Assume free, no structural answer | 75.66% | 98.47% | 74.10% | 98.79% |
| Use answer only at tested parent | 75.73% | 98.50% | 74.16% | 98.80% |
| Infer shared rule, Red Plenty off | 75.81% | 98.52% | 74.24% | 98.83% |
| Infer shared rule, Red Plenty on | 72.80% | 98.11% | 71.65% | 98.41% |
| Unique function, no guesses | 65.30% | 97.11% | 64.42% | 97.70% |
| Novelty supplied, off and on | 78.42% | 98.94% | 76.41% | 99.25% |

Top-one awards expected fractional credit among ties. The extra structural answer increased primary chosen accuracy by only 0.057 percentage points. Most functions are shared between regimes. These large integer outputs already make chosen inputs informative. Permuting whole target trajectories gave 0.38% on the primary chosen task. No false singleton remained after guarding in either cohort. Red Plenty mixes compatible function frequency with uniform mass using [fixed earlier calibration](../results/calibration.json), 75% frequency for random and 87.5% for active. The mixer never sees the gate answer in fitting. Random Brier score worsened from 0.242 to 0.299 and loss from 0.744 to 0.905 bits with Red Plenty. Prioritising familiar short functions hurt when all targets were new. Excluding old functions eliminated the ranking disadvantage. This exclusion is extra information. The structural request is the same with and without Red Plenty. A prior cannot change a disjoint response set.

**One number total from an unknown task.** No preliminary structural query. The learner selects an input by total variation between predicted answer distributions over novel functions. With probability one half choose each regime, then choose a distinct new function uniformly in that regime. If the restricted set of size m is a subset of the free set of size n, even observing the complete function lets a classifier do no better than

    1/2 × [(n − m)/n + 1] = 1 − m/(2n).

On the shared subset the restricted world has at least as much mass at every function. Elsewhere only the free world has mass. A scalar output partitions functions and cannot improve this bound. Both arms attained 55.58% primary and 55.56% replication. Only 5.58% and 5.56% of cases uniquely resolved the regime. Correct joint identification of regime and function reached 19.39% off and 19.40% on in the primary group. Only 1.01% were unique. Replication gave 22.93% and 22.93%, with 1.55% unique. Inputs were optimised for regime separation, so joint accuracy is not a theoretical limit.

## What one intervention can establish

For any two competing labels and one fixed request, exact classification is possible if and only if their feasible response sets are disjoint. Overlap forces a decoder to return the same answer in two incompatible worlds. Disjointness gives a decoder by membership. For example at 85301/0, u2(u3(y,x),u1(x,y)) at (5,−5,2) predicts 16,300 against {0,−120,140}. The measurement distinguishes both global rules. A single zero result in a system with an unmodelled failure mechanism would not have the same interpretation.

In [the guarded replay](transfer.py), native urH-ASA NoisyLanguage.plan receives a binary table per inferred gate. Previously seen arrangements are permitted, novel ones unknown. It chooses an unobserved entry by guaranteed translation coverage, with ties ordered by numerical separation. The raw numerical observation is converted to a bit only when the sensor alternatives separate. The shared model has two possible worlds before and one after. The per-parent model has four before and two after. On this three-call budget each disputed request touches one parent. Reversing the unmeasured permission leaves its response unchanged. Thus one veto disproves universal independence, one success cannot certify it, and two separated measurements suffice for the pair. The same reasoning applies to any fixed prior that gives both possibilities support.

There are 48 histories across the three studies. The forced global model recovered zero complete languages among 96 mixed environments. The conservative answer leaves the second site untested. The audit checked all 192 permission assignments across histories. This count includes paired counterfactuals. It does not suggest 192 independent replications.

## Reproduction

Run with the repository root on PYTHONPATH from benchmarks/urhasa/grammar_one, using the environment in the [earlier report](../README.md). Python 3.12.16, NumPy 2.3.5, one BLAS thread. Use a disposable checkout for regeneration. The JSON files include decisions, scores, group differences and raw metadata. Compressed arrays preserve fits, query pools, IDs, permutations and target answers. The stress study stores the short observations and the intervention outcomes. The files in all four manifests reproduced byte for byte.

```bash
nohup python -m branch.freeze > freeze.log 2>&1
nohup python -m branch.score > score.log 2>&1
nohup python -m branch.stress > stress.log 2>&1
nohup python -m branch.transfer > guarded.log 2>&1
nohup lean branch/OneProbe.lean > proof.log 2>&1
nohup sha256sum -c branch/{FROZEN,PRIMARY,STRESS,TRANSFER}.sha256 > replay.log 2>&1
nohup python -m branch.audit > audit.log 2>&1
nohup python -m branch.one_probe 85301 0 > request.log 2>&1
nohup python -m branch.one_probe 85301 0 --answer 16300 > conclusion.log 2>&1
```

[UR-BR-01](../../../../BUGS.md) is resolved. The parent ranking now preserves the priority of unaliased experiments before comparing margins. The frozen question and numerical input match on all 48 histories. All 192 counterfactual permission checks and all six audit tests passed. [Independent replay](audit.py) verifies target answers in all three cohorts. The two original transfer cohorts are byte-identical. The additional [stress transfer](results/stress_transfer.json) reached 73.93% without Red Plenty and 70.85% with it at random. Active selection reached 97.89% and 97.20%. Both new stress outputs repeated byte for byte. The historical PDF predates this repair.

## Open problems

* **Goal.** Infer dependence without a supplied sensor model. **Where this stops.** An unknown silent fallback could impersonate a legal computation. **Clue.** A measured veto can result from an invalid local substitution. **Likely next step.** Learn the fallback distribution from earlier interventions and withhold a distinct class of faults.
* **Goal.** Identify the correct sharing scale. **Where this stops.** A common gate and a separate gate for each parent are hypotheses. **Clue.** A second parent resolves every remaining pair in this short language. **Likely next step.** Test whether a single deeper request can cover several independent gates and encode their separate states in distinct outputs.
* **Scope.** Non-synthetic task logs and the separate biological prediction track remain untested. No conclusion follows about brains or general LLMs.

[Discovering shared rules](../sharing/README.md) extends this experiment to four eligible parents and checks the minimum adaptive schedule.
