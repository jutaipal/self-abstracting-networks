# Learning sharing rules with no complete pairs

**In this synthetic system the learner predicted all 94 four-operation patterns with zero completely observed pairs.** This is a successful extrapolation. An unobserved bit can still overturn the inferred rule. Among five tests removing every occurrence of a pair type, four succeeded. Removing every mixed baseline cost 64 predictions.

[Three-page brief](output/pdf/Sharing_and_exceptions.pdf) · [Primary protocol](PROTOCOL.md) · [Exception protocol](FOLLOWUP.md) · [Exploratory screen](SCREEN.md) · [Data](results/) · [Previous experiment](../incomplete/README.md)

| Provenance | Record |
|---|---|
| Repository | jutaipal/self-abstracting-networks, urHASA-training-loop from fdd08c2. Benchmark code only, no library API or default changes |
| Date and attribution | 1 January 2027. Jussi Taipale and OpenAI Codex, GPT-6, reasoning setting unavailable |
| Repairs and protocol | 2b3bcbb and 4e7fe62 |
| Masked paths frozen before four-site scoring | eddc7ce |
| Scores and follow-up | 47deb0f |
| Exception designs, proofs and numerical fits frozen | 041743b |
| Fresh interventions and block allocation | f8c1960 |
| Screen, audit and [checksums](REPLAY.sha256) | f638706 |
| Execution | Single-threaded CPU pilot, Python 3.12.16, NumPy 2.3.5, C++17. No GPU or paid runs. No controlled timing or peak-memory measurements |

## Repairs and information boundary

[UR-IN-01 to UR-IN-03](../../../../BUGS.md) are resolved. The original in-memory scorer now uses lists at the reset boundary and preserves trial references. The restored proof audit reads the empirical fixed-batch result from its C++ certificate. Witness export uses native integers. The previous study replayed from the three-operation sampler through the saved and in-memory paths with identical scores, raw arrays and paired reset ledgers. The empirical and explicit switch models retain their existing file structures.

The source is the standalone archive from [sharing](../sharing/README.md). Semantic Composer fits the anonymous arithmetic on 1,536 samples per operator. The urH-ASA writer parses 60 short computations per three-site bank or 80 per four-site bank, with 64 input triples per computation. [The reader](../sharing/learn.py) turns one scalar into evidence about permission to combine two nested calls. One measurement queries one operation with no control or one temporary control. It returns one integer. The cost excludes learning arithmetic, finding the original 22 settings and resetting controls.

The new finite rule search and planners operate on these readings. The learner knows the operation/control correspondence, availability of a baseline, relabeling symmetry, and which comparisons to try. It never receives the switch equation, true groups, number of legal tables, or a list of allowed or forbidden pair patterns. The previous study means the investigators know the simulator family. The new tests concern evidence requirements in that family. They do not establish discovery without an inductive bias.

## Induction

[The masks](learn.py) reveal three baselines, one random self-control and two random cross-controls per setting. A complete pair would require both baselines, both self-controls and both cross-controls. The planner adds one cross-control per setting at each of four rounds, leaving two self-controls per setting unobserved. Thus even at 220 readings, the pair catalogue is empty if restricted to complete observations. Requiring membership in that catalogue would reject all candidates. Permitting arbitrary missing responses leaves 44 unobserved bits and 2^44 possible histories. Flipping any one individually invalidates the inferred self-effect condition. This is why a prediction cannot be interpreted as a certificate.

[The language](rules.py) contains nine facts D(i,j) indicating that control j changes operation i from baseline, and three pairwise baseline equalities E(i,j). Enumerate 804 implications from zero to two distinct positive premises to one other fact. Require at least one observed firing with the conclusion true and no witnessed counterexample under any simultaneous relabeling. Skip unknowns. Remove clauses with an already constant premise. Evaluate the resulting conjunction on every triple of every four-site table, independently of whether that triple appeared in training.

The final 282 clauses were identical across the 16 masks. [Exhaustive minimisation](explain.py) of nontrivial violation sets across all 4,096 possible triple tables gave 48 distinct sets after relabeling. There were zero sufficient subsets of sizes 1, 2 or 3 and 20 sufficient sets of size 4. Choosing a shortest-premise basis then using clause ID to break ties gave the following rules.

| Clause ID | Learned implication | Meaning |
|---|---|---|
| 0 | true → D(A,A) | Own control changes permission |
| 25 | D(A,B) → D(B,A) | Cross-effects are mutual |
| 31 | D(A,B) → E(A,B) | Linked baselines agree |
| 257 | D(A,B) and D(A,C) → D(B,C) | Two links force the third |

This is minimal in the tested implication language up to relabeling. The four conditions are sufficient for a partition with one baseline bit per group. The corresponding [22 triples and 94 four-operation tables](results/model.json) were verified against an independently enumerated generator.

## What to measure next

For each available cross-control, count how many currently accepted implications each possible answer could refute. Choose the highest expected count within a schedule. The off arm uses probability 1/2. The on arm uses [Red Plenty](../../../../san/hasa/red_plenty.py) to combine that value with a similarity estimate, calibrated on the initially visible data with whole-schedule exclusion and grouped weighting. The random arm uses a shared seeded random order, also used to break ties. The arms receive identical starting evidence. The prior only changes order.

| Readings | Guided off | Guided on | Random |
|---:|---:|---:|---:|
| 132 | 0/16 | 0/16 | 0/16 |
| 154 | 3/16 | 3/16 | 5/16 |
| 176 | 3/16 | 6/16 | 15/16 |
| 198 | 6/16 | 16/16 | 16/16 |
| 220 | 16/16 | 16/16 | 16/16 |
| Mean first permanently correct budget on these paths | 203.50 | 185.625 | 170.50 |

All scores require equality of the full predicted set. The last row is a retrospective diagnostic. It is unavailable as a stopping criterion without answers. The greedy approach favours falsifying existing rules and can neglect missing positive evidence. Costs, clause lists, per-step false exclusions, spurious predictions and readings for seeds 86201–86216 are in [locked paths](results/locked.json) and [scores](results/evaluation.json). Withholding all self-controls yielded 1,504 candidates. Independently permuting control identities within each setting gave zero exact recoveries across 16 masks.

**Missing behaviours.** Remove entire schedules with a specified pair type before fitting. The scorer alone sees those type labels. Four of five omissions still recovered all 94 settings. Removing the 12 schedules with any unequal baselines left ten and caused the learner to accept an unconditional equality. Only 30 settings remained. [Exhaustive retrospective repair](results/explanation.json) tried all 1,024 subsets of the ten accessible cells from each omitted schedule, for mask 86201. Six schedules could restore all 94 with at least five readings. The other six failed even with ten. No assumption of arbitrary access to the most useful schedule is justified.

**Allocation follow-ups.** The earlier 128-cell designs failed in all three directed and 48 random masks under the open learner. The 38 earlier lighter omissions all succeeded. [Paired draws](results/budget.json) at 128 with seeds 86501–86600 used identical candidate slots and a common random schedule order. Spreading measurements over schedules gave 0/100 exact. Filling ten slots per selected schedule before moving on gave 78/100. The latter never excluded a true setting but added 122 spurious ones in each failure.

[Two-stage screening](screen.py) was chosen subsequently. Read one baseline and both cross-effects on the same receiver for each setting, then complete one random representative per distinct three-bit signature to ten accessible cells. All eight signatures occurred. The 66 + 56 readings gave 275/300 exact (92, 94 and 89 per receiver across seeds 86601–86700). A shuffled control gave 2/300. With six further readings both guided arms reached 278/300 and random reached 281/300. The mixer changed the readings in 21 runs. All arms left every pair incomplete. [These results](results/screen.json) describe repeat masks on one archive. No p-values treating masks or relabelings as independent scientific replicates are warranted.

## Direct tests of four-operation exceptions

**A missing setting.** The [deletion planner](design.py) groups the fitted patterns by all simultaneous operation renamings. Every one of the 20 classes could be removed without changing the set of 22 panels at any triple. To test membership in a specified class on a presented setting, retain the live patterns S. Stop at depth zero when all have the same membership. Otherwise minimize one plus the maximum depth of the two nonempty answer subsets. Every policy must choose a first query, giving the lower bound by induction. Joining the minimizing child policies attains it. Constant and duplicated or complementary queries can be dropped only in this in-family problem.

[The C++ verifier](../sharing/exhaustive.cpp) found minima of 4, 5, 6 and 7 readings for 6, 10, 2 and 2 classes respectively. The Python bounded-depth solver independently rejected every smaller bound, then minimized weighted total cost within the depth bound. Fixed batches need 4–8. The all-linked witness in the previous study was a special case. No finite set of negative visits establishes impossibility when a setting can be arbitrarily rare. If independent visits have probability at least p of revealing the class, the chance of missing it over n visits is at most (1-p)^n. This extra frequency assumption is absent here.

At four sites the on policy weights legal settings by a product of cross-change probabilities conditional on baseline agreement. Red Plenty calibrated the prior on 22 three-site schedules, holding out whole schedules, with mixture weight 0.575. Off uses uniform weights. The [paired trees and proofs](results/deletions.json) give mean actual costs 2.989 off and 3.013 on over equally weighted types and ordinary settings. Under the fitted prior the corresponding means are 2.982 and 2.945. The prior does not improve worst-case depth.

**An unexpected response.** Now all 20 readings matter. Changing a single entry of any permitted pattern always yields an impermissible one. Therefore an algorithm certifying a permitted case must read every entry. Changing its last entry forces the same cost on some exceptional case. Reading 20 always suffices. For the cost of a proof after localisation, [exhaustive mask enumeration](certificates.cpp) tested subsets in increasing size. Of 1,048,576 Boolean patterns, 94 are permitted and 983,040, 65,320 and 122 have shortest contradictions of sizes 2, 3 and 4 respectively. The [independent audit](tests.py) checked every reported witness and ruled out all smaller ones.

[The adaptive test](anomaly.py) checks forced cells first, otherwise choosing the query expected to force the most subsequent cells. It stops when no legal completion remains. The optimal worst case is 20. Mean optimality is open. Both priors selected the same tree. Random uses 32 permutations per perturbation level. Mean detection costs below condition on leaving the family.

| Quartet-only changes | Outside / generated | Guided off | Guided on | Random | Shortest witnesses |
|---|---:|---:|---:|---:|---|
| None | 0 / 94 | 20 | 20 | 20 | No contradictions |
| One | 1,880 / 1,880 | 10.959 | 10.959 | 12.227 | 752 pairs, 1,128 triples of cells |
| Two | 17,716 / 17,860 | 7.516 | 7.516 | 9.606 | 11,280 pairs, 6,232 triples, 204 quadruples |

The 144 two-change aliases are undetectable as exceptions to the observable family. They are false negatives if the target is any physical alteration. The single-change 90th percentile was 19, with 49.47% detected by reading ten versus 39.53% at random. [Complete timings in reading units](results/anomalies.json) and [per-table certificates](results/certificates.npz) include aliases and costs. One physical change can have many other mechanisms. These counterfactuals toggle one or two response entries only when four sites are present.

[Fresh numerical check](numerical.py). Eight new arithmetic banks 86401–86408 have 32 distinct normalized coefficient pairs with maximum magnitudes 13–16. The [fitted tests](results/frozen.json) precede the intervention runs. For each cell we computed both possible integers with independent scalar arithmetic, decoded them with urH-ASA and checked all legal settings against direct simulator calls. Test paths use only requested readings. Each bank passed 1,880 membership cases per arm and reproduced all exception classifications and depths. See the [raw integer ledger](results/numerical.npz). Arithmetic replication checks the adapter. The same structural trials recur.

## Reproduction

Use a disposable checkout from the repository root. The complete rerun passed 45 benchmark and 35 SAN tests. All 13 current numerical files reproduced byte for byte.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd benchmarks/urhasa/grammar_one
nohup bash -eo pipefail -c '
python -m incomplete.checkpoints collect
python -m incomplete.checkpoints score
sha256sum -c incomplete/REPLAY.sha256
python -m incomplete.transfer score
python -m incomplete.witness
sha256sum -c incomplete/{REPLAY,REPAIRS}.sha256
bash exceptions/replay.sh
python -m unittest -q verify_grammar branch.tests sharing.tests sharing.test_sampler incomplete.audit incomplete.test_implications incomplete.test_witness exceptions.tests
cd ../../..
python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py
' > /tmp/sharing-exceptions.log 2>&1
```

**Goal.** Certify an economical rule on genuinely novel mechanisms. **Where this stops.** Rules and control identities are restricted. Invisible exceptions and unobserved counterexamples remain possible. **Clue.** The mixed-baseline omission and two-change aliases expose two different failures of identifiability. **Likely unlock.** Freeze the language on independent generators with noisy controls and add a second observation channel for aliases. There is no evidence here about connectome or LLM behaviour.
