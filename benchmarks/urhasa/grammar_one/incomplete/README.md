# Sharing rules from incomplete three-operation data

**Six more scalar measurements identified a compact rule in this synthetic family.** If operating A changes B and operating B changes C, then operating A also changes C. The learner tested this possibility alongside 332 other implications. In the original, more permissive lookup model, the corresponding guaranteed budget was ten. Both recovered exactly 94 possible four-operation profiles, given 128 strategically distributed measurements and an assumption about covered pairs. The six-reading analysis was exploratory.

[Research brief](output/pdf/Learning_from_incomplete_panels.pdf) · [Prespecified protocol](PROTOCOL.md) · [Control recovery plan](FOLLOWUP.md) · [Exploratory rule search](IMPLICATIONS.md) · [Earlier four-operation benchmark](../sharing/README.md) · [Machine-readable records](results/)

| Provenance | Value |
|---|---|
| Author and setting | Jussi Taipale and OpenAI Codex, GPT-6, reasoning setting unavailable. 1 January 2027 |
| Source | jutaipal/self-abstracting-networks, urHASA-training-loop from e0b7fc8. No public API or training defaults changed |
| Sampler and protocol | [c26eede](https://github.com/jutaipal/self-abstracting-networks/commit/c26eedeb0c3d15f2ac7041064b11b1b60c2d282f) and [2798464](https://github.com/jutaipal/self-abstracting-networks/commit/27984643852bb89e6f3e9020799495f39f96703f) |
| Masked inputs and both policies frozen before testing | 0a3638c and 3890853 |
| Scores, fit freeze, checkpointed transfer | 83df788, 9d8ef56 and 43c576a |
| Later implication search and checks | 743b82a, ea20d4f and 07b4f0c |
| CPU workflow | Python 3.12.16, NumPy 2.3.5, C++17. No GPU or paid external runs. Time and peak memory were not benchmarked |

## What is learned

[UR-SH-01](../../../../BUGS.md) was fixed by separating coordinate sampling from operation evaluation in [data.py](../data.py). At seed 85803, [the sampler](../sharing/panels.py) builds a genuine three-operation history. Each operation has 1,536 examples. Sixty short calculations have 64 input triples each, with rank 35 in the polynomial design. The 16 earlier four-operation histories and their fits reproduce byte for byte. [The full three-site rerun](../sharing/results/blind_check.json) passed 1,598/1,598 four-site settings on 17 banks, including the additional seed 85804.

[Semantic Composer and the urH-ASA writer](../induce.py) fit anonymous arithmetic sources and parse short computations. Disagreements in the inferred grammar determine which numerical tests to construct. [The reader](../sharing/learn.py) translates each resulting integer to a binary permission to combine two nested calls. For each of 22 anonymous settings, a complete panel has three operation rows and four columns (baseline and each of the three temporary controls). One experiment replays one missing scalar in the same setting. Calibration, construction of the original catalogue and the costs of physically realizing or resetting an intervention are outside this unit.

The new planner and rule search are benchmark code layered on those components. They receive a panel layout and a finite hypothesis language. They receive no group assignments, number of groups, switch equation or target profile list. The simulator can be queried for requested cells. The planner only receives visible cells. A zero and an unknown are distinct. Reconstructing every historical cell is unnecessary when different completions imply the same predictions.

## Starting data and full lookup

In each of three rotations we first measured 22 × 5 = 110 cells. These include all baselines and both other controls on a selected operation. For each distinct visible ordered signature of two baselines and one cross-response we completed a representative pair, costing 18 readings. The result has 128 visible and 136 hidden cells. This starting design is a heuristic. The stated minima apply **after** these 128 observations. Conditional on having seen every admissible two-operation pattern, each setting has one or two possible fillings and there are 14 independent binary choices. Relabelings are allowed. No assumption of distinct fillings is used.

[The full lookup](space.py) allows a four-site table if every three-site restriction occurs in the completed collection up to relabeling. A fully observed collection narrows 1,048,576 tables to 65,536 by singleton support, then 216 by pair support and 94 by triple support. The sparse starting data instead permit 64 different sets of four-site predictions. The target is agreement on the entire set.

For a set S of possible completions, write L(s) for the predicted set of tables. Stop when L is constant on S. Every successful policy must otherwise choose an informative question q and succeed for either reply b. This gives a lower bound attained by joining the two optimal child policies.

    D(S) = 0                                                 if L is constant
    D(S) = 1 + min_q max_b D({s in S with answer q(s) = b})  otherwise

[The C++ solver](minimum.cpp) visits partial assignments in ternary order. Every unresolved binary choice corresponds to one question, with alternate cells giving equivalent or complemented answers. A coordinate is necessary in a fixed batch exactly when flipping it can change L. Omitting it then confounds two completions. Reading all such coordinates suffices by flipping irrelevant coordinates one by one. At any single completion, all its individually decisive coordinates must also occur on its adaptive path. [The audit](audit.py) checks a matching lower-bound witness, all paths and the stopping condition in both trees for every one of the 48 initially feasible masks. It also solves a smaller case by an independent recursion. For seed 85913 the witness forces 11 readings while every fixed design needs 12. These are computational certificates within the specified scalar menu.

| Starting condition | Masks | Optimal fixed | Optimal adaptive worst | Observed off | Observed on | Greedy | Random order |
|---|---:|---:|---:|---:|---:|---:|---:|
| Directed 128 | 3 | 10 | 10 | 9.00 | 8.67 | 9.00 | 9.78 |
| 12 scattered gaps | 16 | 11.125 | 11.0625 | 9.0625 | 8.6875 | 9.00 | 10.82 |
| Entire schedule hidden | 22 | 12 | 12 | 12 | 12 | 12 | 11.64 |
| Random 128, feasible subset | 7 of 48 | 10 | 10 | 8.86 | 9.57 | 8.86 | 9.78 |

Cells are averages across overlapping masks. Each column of worst-case costs averages the per-mask maxima. Scattered and entire-schedule masks permit arbitrary binary fillings of 12 missing cells, with 252 visible and no pair constraint. [Raw observations, priors, steps and bounds](results/acquisition.json) show all 48 initially feasible cases reached the complete reference. The directed readings were 9, 10, 8 off and 9, 9, 8 on. Eight is the shortest certificate with hindsight in each. The 41 other random controls initially lacked adequate pair evidence. The planner refused those inputs. A [post-hoc repair](rescue.py) completed unrepresented visible signatures at the cheapest available representative, then restarted inference. All 41 recovered, with 10–18 further measurements including repair, means 12.83 off and 12.85 on. No minimum is claimed for repair.

[Red Plenty](../../../../san/hasa/red_plenty.py) breaks depth ties using a distribution over possible answers. The off arm weights assignments equally. The on arm cross-fits an exponential similarity prediction (scale 0.65, one fair pseudo-observation) against 1/2 on visible cells, excluding the whole target schedule and its permutations. The fitted continuous mixer uses the schedule as the grouping unit. The product of the resulting Bernoulli probabilities gives positive weight to every completion. Neither arm can discard a feasible answer. After one extra reading the exact top guess of the full prediction set was 0% in both sparse arms. With scattered gaps it rose from 3.78% to 25.0% (Brier 0.988 to 0.900). With a whole schedule hidden, both scored 81.82% yet neither could certify the result after one response. These are descriptive comparisons on a single catalogue.

## A shorter law, chosen after looking at the results

[The pilot](implications.py) represents the intervention response by nine indicators. Entry (i,j) records whether control j changes the baseline at i. It tests all 333 implications from zero, one or two distinct positive indicators to a different indicator. It takes the conjunction of all surviving clauses over all histories and all simultaneous permutations of sites. The extension to four allows every table satisfying the observed pairs and those clauses on every triple. This changes the target of identification. The choice of contrasts, positive implications, maximum premise count, and maximal extension were supplied. Equivalence and the permitted partitions were withheld.

The two possible theories have 159 and 183 surviving clauses. They admit 216 and 94 four-site tables. The 24 differences express the various orientations of a two-link chain forcing the third link. On the real simulator transcript, the stronger theory survived. [Enumeration of all 512 change matrices](test_implications.py) shows that the 183 clauses admit exactly the five equivalence relations on three labelled sites. In words, each operation changes itself, the cross-effect is mutual, and two adjacent links require the third. The pair evidence associates each group with one baseline permission.

For each mask, six unresolved coordinates affect this prediction. Exactly one of the 64 assignments gives the smaller set of 94. On that assignment any unread coordinate can be reversed to admit 216 profiles. This proves a lower bound of six. Both arms attain it, even with a preselected batch. For example, for rotation 1, read operation 0 under control 2 on zero-based schedules 1, 9, 13, 15, 19 and 20. The numerical responses in that order are 0, −21475, −125, −21475, −125 and −21475. See [the policies, truth tables, clauses and readings](results/implications.json). Both extensions yielded the same 94 tables byte for byte. Their common downstream evaluation is a single test. The reduced rule language needs fresh prospective confirmation.

## What cannot be established from triples

* [Removing pair coverage](results/challenge.json) permits a single unseen cell to change all six directed transcripts' compatible prediction sets from 94 to 118. The visible and requested values stay identical in each case.
* [Forbidding a single group of four](test_implications.py) removes two settings, leaving 92. Every triple still shows the same 22 possible panels. Even infinitely many repetitions of those triple supports cannot establish whether the excluded settings exist without an assumption on how often they occur.
* [Four readings suffice to witness the disputed group](test_witness.py) when it occurs. Read A at baseline and then separately under B, C and D. All three effects must change A. Among 16 distinct binary questions, exhaustive comparison to the other 92 cases found 0, 0, 0 and 64 separating subsets at sizes one through four for either disputed setting. This also excludes any shorter adaptive positive path. The check gave 16 positives and 736 negatives in the stored fresh observations, all correct. Negative observations alone cannot prove a ban on unobserved settings.

## Transfer to new arithmetic

Both policies in rotation 1 yielded the same [derived model](results/derived.json). A new system has 15 possible partitions and 94 partition/state combinations. Exact conditional group identification costs seven readings in the worst case (six on average over the 94), versus nine in a fixed batch and eight worst with greedy balance. The C++ enumeration checked 33,261 nontrivial subsets and 338,320 splits. Independent agreement enumeration found 272 successful fixed batches of size nine. This cost is separate from historical learning. After a reset, one further response per group is necessary and sufficient, averaging 2.47 over equally weighted partitions.

The [ledger](results/checkpoint.json) includes 752/752 correct group assignments and 6,048 correct reset vectors on eight fresh arithmetic banks, seeds 86101–86108, draw seed 86100. Structural cases repeat across banks. No baseline vector identifies a partition uniquely. Grouping by the baseline or a broken local-only control yielded 17.02% correct. Shuffling entire intervention trajectories within banks yielded 8.78%.

[Raw one-shot data](results/four_raw.npz) cover 2,472 distinct functions, excluding prior histories, probes and aliases. We checked the 32 normalized coefficient pairs against earlier bank draws, compared exact function signatures on a 35-point polynomial grid, checked disjoint functions among the eight banks and recomputed every scored answer directly. The same examples were used in both arms. The learner gets just one final result per target. Four disjoint pools of 64 inputs provide separate trials. Active selection maximizes distinct responses under the open grammar. Average over settings within partition, then partitions and banks. Tied top ranks get fractional credit. No function was missing or extra after excluding old tasks.

| [One-shot scores](results/four_summary.json) | Random off | Random on | Chosen off | Chosen on |
|---|---:|---:|---:|---:|
| No structural setup | 75.75% | 71.91% | 96.01% | 94.83% |
| After setup | 76.17% | 72.24% | 96.25% | 95.05% |
| Unique after setup | 64.06% | 64.06% | 92.85% | 92.85% |
| Also told it is new | 79.45% | 79.45% | 97.42% | 97.42% |
| Permuted trajectories | 0.32% | 0.28% | 0.33% | 0.33% |

Here Red Plenty separately controls ranking using the previously frozen [short-task calibration](../results/calibration.json). It hurt random-input performance by 3.94 percentage points, eight losses in eight banks, exact two-sided paired sign randomisation p = 0.0078125. Brier loss increased from 0.238 to 0.318 and log loss from 0.685 to 0.932 bits. Worst random bank accuracy fell from 64.22% to 60.29%. With selected inputs, errors at confidence at least 90% rose from zero to 0.75% of trials. No false singleton occurred. Supplying novelty eliminated the ranking penalty. [Per-bank results](results/four_rows.json) track every state and control. The slight gain from group setup was far smaller than the gain from choosing the input.

## Reproduction and open limits

Run from the repository root in a disposable checkout. The saved-file path is the verified workflow. [UR-IN-01 through UR-IN-03](../../../../BUGS.md) are resolved in the follow-up. The in-memory and saved-file routes now agree on all records, the empirical proof is checked directly, and both positive witness signatures round-trip through JSON. All data below reproduced byte for byte.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd benchmarks/urhasa/grammar_one
nohup bash -eo pipefail -c '
g++ -std=c++17 -O3 sharing/exhaustive.cpp -o /tmp/sharing-audit
g++ -std=c++17 -O3 incomplete/minimum.cpp -o /tmp/incomplete-min
python -m sharing.fit_blind /tmp/sharing-audit
python -m sharing.check_blind blind
python -m incomplete.prepare
python -m incomplete.plan /tmp/incomplete-min
python -m incomplete.score
python -m incomplete.rescue /tmp/incomplete-min
python -m incomplete.challenge
python -m incomplete.transfer fit /tmp/sharing-audit
python -m incomplete.checkpoints collect
python -m incomplete.checkpoints score
python -m incomplete.transfer score
python -m incomplete.witness
python -m incomplete.implications /tmp/incomplete-min
sha256sum -c sharing/{FROZEN,SCORES,ARCHIVE,STANDALONE}.sha256
sha256sum -c incomplete/{INPUTS,PLANS,TRANSFER,REPLAY,IMPLICATIONS,REPAIRS}.sha256
python -m unittest -q verify_grammar branch.tests sharing.tests sharing.test_sampler incomplete.audit incomplete.test_implications incomplete.test_witness
cd ../../..
python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py
' > /tmp/incomplete-share.log 2>&1
```

* **Disproven in this experiment.** Pair observations alone force all the groups. Red Plenty improves one-shot ranking on these new functions. Passive observations uniquely determine the groups.
* **Goal.** Learn the appropriate language and coverage assumption. **Where this stops.** The shorter representation was selected after seeing the first results, and a fourth-order exception remains undetectable in triples. **Clue.** A four-reading witness separates the disputed settings. **Likely unlock.** Freeze both languages before sampling systems with and without genuine exceptions and independently controllable settings.
* **Goal.** Minimize cost from arbitrary missing data. **Where this stops.** The severe setup and repair designs are heuristic, and the solver assumes at most two fills per panel with pair coverage, at most 16 binary questions before reduction and 14 in the C++ solver. **Clue.** A lower bound from decisive coordinates matched every initial certificate here. **Likely unlock.** Branch on incomplete pair support and use those bounds while planning setup jointly. This pilot addresses deterministic synthetic computations. It supplies no result on physical neural circuits, biological data or LLM internals.
