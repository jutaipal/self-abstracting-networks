# Which operations share a composition rule?

**Four operations needed at most seven adaptive experiments, averaging six.** Nine experiments were necessary if all requests were selected before seeing any answers. A simple greedy procedure sometimes needed eight. These are exact results for a finite class of reversible switches. Without any constraint on the response profiles, the worst case is 20. Observing just the current state cannot establish which permissions will change together.

[Research brief](output/pdf/Which_operations_share_a_rule.pdf) · [Protocol](PROTOCOL.md) · [Follow-up plan](BLIND.md) · [Policies and certificates](results/policies.json) · [Transfer scores](results/summary.json) · [Earlier study](../branch/README.md)

1 January 2027 · Jussi Taipale and OpenAI Codex, GPT-6, reasoning setting unavailable · SAN urHASA-training-loop, parent 423c2b1 · H-ASA 0.5.0, contract 0.1. CPU only. Research harness only, no public API or default changes.

## Provenance

| Frozen step | Record |
|---|---|
| [UR-BR-01](../../../../BUGS.md) and [six Lean results](../branch/OneProbe.lean) | [0b46e02](https://github.com/jutaipal/self-abstracting-networks/commit/0b46e02613501f66fb30d835baac116e6513ba95) |
| Protocol | [3d8dcef](https://github.com/jutaipal/self-abstracting-networks/commit/3d8dcef8bdf4ad41cc048252c6151088143cedc9) |
| Source fits, grammar and requests | [bcd46ba](https://github.com/jutaipal/self-abstracting-networks/commit/bcd46ba420afec1e6122d47481a7b8bc37d9fa77) |
| Exact policies before scoring | [39cbff1](https://github.com/jutaipal/self-abstracting-networks/commit/39cbff12d97f4334b5a0c46046949c1e10f29b54) |
| Numerical responses, resets and controls | [526a435](https://github.com/jutaipal/self-abstracting-networks/commit/526a435a15c7bd6fa7b9bddc0bdae1b77defac94) |
| One-shot transfer with and without Red Plenty | [d42f760](https://github.com/jutaipal/self-abstracting-networks/commit/d42f760c32fa9def42cd4a5df6849c5b99fce750) |
| Additional test with switch semantics withheld | [84b88c8](https://github.com/jutaipal/self-abstracting-networks/commit/84b88c83050e35b7c41f744ac2801e24681ca514) |
| Learned panels before held-out check | [7c564a6](https://github.com/jutaipal/self-abstracting-networks/commit/7c564a62b2596417176332f9748550e1dbd1644b) |

The preceding repairs preserve all primary and replication outputs. The earlier parent-specific stress comparison now passes all 48 frozen request checks. On that separate stress cohort a chosen task input gave 97.89% off and 97.20% on. The old and newly completed proofs compile under Lean 4.16.0. The new minima below are verified computationally and by a finite recurrence. They are outside the scope of those Lean proofs.

## What is shared

Each operation can combine two inputs. The newly tested permission is simultaneous use of two nested operations. A rule is shared when the operations have identical permission profiles over a baseline and all four transient control settings. This definition addresses observable behaviour. Distinct physical mechanisms could have identical profiles.

In the first experiment the generator partitions four operations into unknown groups. Each group has an unknown binary permission. Switching operation i temporarily inverts the permission of its group. A single experiment selects an operation j, one diagnostic tree and input for j, and either no intervention or one switch i. Only one integer comes back. If the calculation is blocked the sensor returns zero or one of the two branch values. One such sensor is used at a time. No label, activation trace or group identity crosses the boundary. The switch model, finite arities, tree budget, stable recalibration of the arithmetic and possible blocked values are assumptions.

[Semantic Composer](../../../../san/visionary/semantic_composer.py) fits the anonymous arithmetic on 1,536 examples per source. The [urH-ASA writer](../../../../san/hasa/urhasa/writer.py) recovers short programs from 80 tasks with 64 input–output pairs each. Use the [previous context code](../README.md) and the [shortest-parse intersection](../branch/stress.py) to infer local rules. Compare independent substitution with the observed tuples of child arities. Every parent with disputed combinations gets a [numerical request](learn.py) maximizing the gap to blocked readings after preferring an unaliased function. All 64 requests separated the alternatives. These are 64 templates across 16 banks. The information cost counts every time a template is executed. The [urH-ASA finite planner](../../../../san/hasa/urhasa/noisy.py) selects and translates the unobserved permission entry. A new [decision algorithm](plan.py) chooses which calibrated operation and control to use next. The current library alone does not perform group discovery.

## Why seven experiments suffice and six cannot guarantee success

For each possible partition and setting form the vector of predicted binary responses. For the switch model these are the baseline bit of j, inverted precisely when i and j share a group. The four self-switch columns are complements of their own baselines, leaving 16 distinct questions. Fifteen partitions yield 94 worlds because a partition with k blocks has 2^k settings. The learner starts with them all. At any node S retain the worlds matching the transcript. Let L be the desired label, either the partition or the full world. Stop at zero cost when L is constant. Otherwise

    D(S) = 1 + min over informative q of max over feasible y of D({w in S with q(w) = y}).

Every successful policy must choose a first question and succeed in each nonempty child, giving the lower bound. Selecting the minimizing question and joining the optimal child policies realizes it. Each informative question strictly reduces the live set. The empty menu has infinite cost when the target remains ambiguous. This proves optimality by induction within the specified experiment menu. Queries with overlapping sensor outputs cannot improve the worst case over a separated binary request at the same site, provided the observed fallback carries no extra state information. The fixed zero fallback suffices for this lower bound.

| Operations | Joint worlds | Adaptive groups | Fixed groups | Adaptive groups + state | Fixed groups + state |
|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 2 | 2 | 3 | 3 |
| 3 | 22 | 4 | 5 | 5 | 6 |
| 4 | 94 | 7 | 9 | 7 | 9 |

[Independent C++ enumeration](exhaustive.cpp) visited 33,261 nonsingleton subsets and 338,320 informative splits for four operations. The Python depth-feasibility search confirmed infeasibility through six steps and chose the lowest total path length under the seven-step bound. Primary cost was 5, 6 or 7 reads for 24, 46 or 24 of the 94 worlds respectively. The joint-state objective averaged 6.638. For the fixed batch audit all 65,536 subsets were tested directly and independently checked via pairwise agreements. Exactly 272 batches of nine recover the partition. Only 72 recover the complete state. Greedy balance of live world counts used 6.532 on average and up to eight for the partition. These averages use uniform joint worlds.

### Numerical replay and counterexamples

[All 1,504 numerical trials](results/discovery.json) recovered the group in both adaptive objectives. The full-world policy also recovered all baseline bits. Replaying with either child fallback gave identical decisions. These are 94 repeated informational cases in 16 different arithmetic systems. Ordinary measurements of all four baselines leave between four and 15 possible partitions. Grouping equal current values succeeded in just 16/94 cases. Permuting whole trajectories within bank gave 10.24% exact. A faulty switch acting only locally gave 17.02% and can be indistinguishable from four singleton groups. The results depend on effective controls.

For example in bank 85601, case 26, all baseline permissions were off. The policy returned groups {A,C} and {B,D}. The observed integer sequence was 0, 0, 6065, −4150, 0, 0. Switching C activated A and switching D activated B. This is a six-step path selected without knowing the answer. A shorter retrospective certificate could exist for a particular world.

## Deriving the response family from data

[Retrospective experiment](archive.py). Use only the first three operations and their corresponding controls from archive 85601. Withhold that entire arithmetic bank from subsequent evaluation. The 94 archived full settings project to 22 distinct three-site panels. Remove identifiers, frequencies and labels. The learner receives the binary outcomes of the numerical reader, the assignment of controls to their own sites, and the assumption that every induced smaller panel must have appeared up to relabeling. It receives no switch law, partition count or transitivity relation. Equivalence is equality of entire observable rows.

[Blind enumeration](blind.py) starts with all 2^20 four-site Boolean tables. Requiring all one-site subpanels to have been observed leaves 65,536. Pairs leave 216. Triples leave 94, exactly the first model's response family. Removing each orbit of triples in turn left 66–85 tables and discarded true possibilities. The choice of this method followed the explicit-model results. A complete profile comparison could require 20 scalar tests without any model. In the all-equal case, changing any unchecked entry can change the partition. Reading every entry suffices.

[Held-out check](results/archive_check.json). The derived plan recovered all 94 cases on each of 15 remaining arithmetic banks and fresh bank 85804. Thus the same minimum and mean are obtained under this extrapolation. The historical panels are additional evidence. They comprise 94 × 12 = 1,128 projected entries, 264 after deduplicating panels, collected as part of 1,880 complete four-site audit entries on that bank. Seven is a per-new-system bound. The separate standalone three-site sampler stopped before producing data ([UR-SH-01](../../../../BUGS.md)). The successful induction used projections of a larger system. Structural settings are repeated exhaustively, so the held-out result tests transfer to new arithmetic and the missing fourth site within this particular family.

## Reset and one-shot learning

After learning groups we reset all k shared states independently. One measurement per group recovers every permission. With fewer than k binary responses two of the 2^k settings must share a transcript. Across equally weighted partitions this costs 37/15 = 2.47 measurements instead of four. The [refresh policy](policy.py) passed all 12,096 paired initial and reset cases. With the same budget spent on random distinct sites, all groups were covered in 60% of draws and the expected whole-state score allowing guesses was 80%. At equal measurement cost, stable groups and equal partition weighting, the initial six measurements pay back after four independent resets on average. Singletons alone yield no saving. Training and control costs are additional.

[Primary](results/primary.json) and [replication](results/replica.json). Coefficient pairs and exact test functions are disjoint across banks. The 5,028 different target functions include all unmeasured legal three-call functions after removing all historical functions and every diagnostic alias. Choose a random or informative triple in each of four disjoint pools of 64, separate from the structural pool and old training inputs. The informative choice maximizes distinct outputs under the original open grammar before any structural answer. Each attempt then gets one scalar. The setup arm uses the learned groups and the representative measurements. The strict arm has no structural answers. It uses the full local grammar. The masks and predicted numerical trajectories are identical across partitions with the same verified reset bits. Score each of the 16 settings once, then weight by assignments within each partition, partitions equally, then banks equally. Full access to current local permissions gives the same predictions as the learned setup because all bits were recovered.

| Information available | Primary random | Primary chosen | Replica random | Replica chosen |
|---|---:|---:|---:|---:|
| One answer total, off | 60.48% | 88.35% | 69.52% | 97.65% |
| One answer total, on | 55.76% | 85.50% | 66.63% | 97.19% |
| Setup + one answer, off | 61.08% | 88.86% | 69.80% | 97.84% |
| Setup + one answer, on | 56.21% | 85.99% | 66.84% | 97.32% |
| Unique after setup | 45.33% | 80.52% | 55.67% | 95.79% |
| Also told the task is new, both | 64.58% | 91.59% | 72.33% | 98.37% |

[Red Plenty](../../../../san/hasa/red_plenty.py) uses the earlier disjoint short-task calibration. It gives empirical frequency 75% weight at random and 87.5% when active. The question design is shared. Only posterior rankings differ. Scores use expected fractional credit for ties. The prespecified primary random comparison lost 4.87 percentage points with the prior in all eight banks (exact two-sided sign randomisation p = 0.0078125). Replication lost 2.96 points. In the primary random arm Brier loss rose from 0.389 to 0.497 and log loss from 1.24 to 1.63 bits. On chosen inputs the fraction of errors at confidence at least 90% rose from zero to 1.19% of trials. No false singleton occurred. Whole-trajectory permutation reduced primary random recovery to 0.30%. Telling the learner to exclude previously seen functions eliminated the ranking disadvantage. The extra novelty information is unavailable if older functions can recur.

## Reproduction and open problems

Run from benchmarks/urhasa/grammar_one after setting PYTHONPATH to the repository root. Python 3.12.16, NumPy 2.3.5 and g++ with C++17. Use a disposable checkout for regeneration. Pools, raw observations, operator codes, learned masks, response trajectories, permuted IDs, coefficients, policies, minimax counts and group scores are under [results](results/). Three manifests check all new outputs and the earlier calibration. Tests independently compare numerical responses with the simulator using a polynomial uniqueness grid.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup g++ -std=c++17 -O3 sharing/exhaustive.cpp -o /tmp/sharing-audit > build.log 2>&1
nohup python -m sharing.freeze > freeze.log 2>&1
nohup python -m sharing.plan /tmp/sharing-audit > plan.log 2>&1
nohup python -m sharing.assess > assess.log 2>&1
nohup python -m sharing.transfer > transfer.log 2>&1
nohup python -m sharing.archive /tmp/sharing-audit > archive.log 2>&1
nohup python -m sharing.check_blind archive > blind.log 2>&1
nohup sha256sum -c sharing/{FROZEN,SCORES,ARCHIVE}.sha256 > verify.log 2>&1
nohup python -m unittest -v sharing.tests branch.tests verify_grammar > tests.log 2>&1
```

* **Goal.** Discover sharing without exhaustive prior coverage. **Where this stops.** Missing histories delete viable worlds. **Clue.** Pairs alone retain 122 extra worlds. **Likely next step.** Treat absent triples as unknown and choose which to measure before imposing a hard exclusion.
* **Goal.** Generalise exact design beyond four sites. **Where this stops.** The verifier represents at most 127 joint worlds. **Clue.** Equivalent columns and relabelings can be merged. **Likely next step.** Prove bounds using symmetry reduction and report optimality gaps for larger systems.
* **Scope.** No empirical inference about LLM internals, connectomes or other biological systems follows from these ideal, noiseless controls. No genome or PWM benchmark was evaluated in this synthetic pilot.

### Standalone sampler repair

The [standalone three-site experiment](fit_blind.py) now runs. UR-SH-01 was repaired by separating the coordinate draw from expression evaluation. The 22 schedules independently generated on three operations give exactly the same 94 four-site profiles as the retrospective projection experiment. Both adaptive objectives passed on 17 banks, 1,598 numerical cases. The prior discussion records the original run. See the [incomplete-data study](../incomplete/README.md) for the follow-up.
