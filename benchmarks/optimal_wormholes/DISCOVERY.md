# Discovery and execution under one budget

**Search and execution can use different families. Deleting fitted terms to shorten the program failed the deployment test.** The primary joint rule passed screening in 10 of 12 new station and target combinations, confirmation in three, and both confirmation and the final error limit in zero. With identical searches, compiling the fitted terms intact passed both later checks in four, matching raw SC. We did not change any default.

[Prior comparison](PAIRED.md) · [Frozen protocol](LOAD_PROTOCOL.md) · [Comparators](LOAD_CONTROLS.md) · [Frozen decisions](load_results/locked.tsv) · [Full results](load_results/evaluation.tsv) · [Independent reload](load_results/recheck.txt)

## What the machine chooses

The mandatory raw SC fit uses eight channel means, internal week groups, at most six common terms, three gates and three dormant recoveries. A selector can then purchase up to two more SC fits. Every fit includes raw and an optional family mask. Each keeps a frozen intercept, coefficients, thresholds and port references. At execution, pick one fitted parent. Reindexing only its referenced families is exact. Further removal of a referenced family also removes every term depending on it. This second operation changes the fitted function and is evaluated separately.

| Bit | Optional family |
|---:|---|
| 1 | Squares |
| 2 | Positive half-spaces |
| 4 | Two iterations of x / (1 + abs(x)) |
| 8 | Whitened radius |
| 16 | Vector shrinkage using the fitted hyperoval |
| 32 | Reversible topological peeling and generators |

A data-dependent choice includes the purchased masks in order, the source mask for the winning fit and the smaller mask to execute. All six families come from the same [pinned Layer 1](https://github.com/jutaipal/self-abstracting-networks/tree/a610fe019b8f160690f7d9ad932c3b54e1f0d81c/san/hasa/urhasa) as the earlier comparison. The two languages share executable semantics. [Recipe code](paired_search.py) prices a prefix tree against a graph with explicit references and pays for the shorter. This study selects supplied primitives. Their implementation and the calibrated interpreter are shared assumptions.

### Terminal decision

For a discovery path with total spend C, keep only forms with execution mask R contained in the parent D, screen sum of squared errors at most E, and C + execution work at most B. Among these minimise

    L(tree or graph for R) + L(SC terms and coefficients) + L(Rice residuals)

with less work breaking ties. A fixed 72-bit intercept and term-count header is followed by three-bit operation tags, eight-bit indices and binary64 coefficients or thresholds. Residual quantisation is 0.1 µg/m³ with a four-bit Rice parameter. Prices are conditional on training inputs, column convention and the decoder. Stored JSON is an audit record. Its file size differs from this code. The fitted recipe and coefficients are replayed for every chosen program.

A mask costs 3 + distinct DAG nodes + 2 to the power of its family count. This reserves one unit each for dispatch, fit and decision, every recipe node and every allowed submask. Equivalent deletions still pay. A deployment batch reserves one plus the recipe node count and retained term count. Raw costs five to probe and all families cost 88. At most three probes are allowed. There is no refund after rejection. These are reproducible work units, not a time guarantee. SC fitting and topology have variable CPU costs. Common data ingestion, independent verification and evaluator work are outside the per-job machine. The budget covers one execution batch. A repeated-use budget would multiply execution work by its horizon.

### Discovery decision

The fixed-size policy stores three six-bit mask IDs. Zero means stop. After raw, try A if affordable. Signal whether the best feasible bill improved, including recovery from infeasibility. Spend the next probe on the mask chosen for that signal or stop. Repeats and failed reservations stop. Compute the best last action independently on each part of the development panel, then minimise their summed cost over A. This requires 2 × 64² branch comparisons per setting instead of a 64³ policy grid. The [independent brute-force scorer](load_train.py) enumerates all ordered triples, including redundant stops.

Abstention costs 2⁴⁰ plus spend. A feasible outcome costs 4,096 times its screen bits plus search and execution work. On six training jobs with fewer than a million bits per form and at most 128 work units each, this implements three priorities in order. Minimise abstentions, then aggregate feasible description length, then work. The same 18 policy bits apply to all rules. The setup bank uses 12 tasks × 64 masks = 768 SC fits and 19,692 declared probe units once, taking 9.78 process seconds for fitting here. Table construction and policy optimisation are additional setup work. This policy is learned across tasks and requires those earlier outcomes. It cannot guarantee the best unseen choice from a single new observation.

### Formal verification status

[Lean draft](load_results/lean/DiscoveryExecution.lean.txt) · [Compiler diagnostics and dependencies](load_results/lean/proof_audit.log) · [Policy evaluation](load_results/lean/original_training.log) · [Transfer evaluation](load_results/lean/original_test.log)

The full draft **does not build cleanly**. Lean 4.16 rejected `by_contra` in `retain_correct` at line 90. A correction is pending approval. The error concerns converting an available feasible witness into the complete feasibility and optimality statement. The separate declarations `retain_min`, `rule_optimal`, `run_safe` and `exact_training` elaborate independently with no dependency on the unfinished lemma. The last theorem proves empirical optimality for the given cost table, policy class and immediate signal. It assumes the evaluator supplies the correct offers. Floating-point fitting and deployment transfer are outside that theorem.

The interpreter evaluated the functions independently of that proof. Both invocations returned nonzero because of the diagnostic. The complete outputs above preserve the error. [All twelve rule choices and totals](load_results/rules.txt) match the [exhaustive grid](load_results/brute.txt). A separate [branch-wise Python implementation](load_independent.py) reproduced all 12 results across [3,145,728 ordered triples](load_results/dp.txt). [All 216 live outcomes](load_results/answers.txt), including abstentions, matched the frozen joint choices. These are computational checks. The proof gap remains.

The full numerical experiment was rerun from the source zip. All deterministic output tables matched byte for byte. To repeat the interpreted audit after the numerical replay, concatenate `DiscoveryExecution.lean.txt` with lines 2 onward from `LoadMain.lean.txt` in a scratch Lean file. Append `#eval main ["fresh_results/problem.txt"]` for calibration or `#eval main ["fresh_results/live.txt"]` for application. Invoke `nohup lean -DwarningAsError=true` on that file. The original diagnostics should be visible. The stand-alone transfer proof below checks cleanly.

### Limits on the error guarantee

[TransferBarrier.lean](TransferBarrier.lean) checks why a budget certificate and an empirical error certificate have different reach. Two worlds can have the identical observed screen, with retaining a particular primitive necessary in one and harmful in the other. Each is solvable separately, yet a deterministic screen-only rule must fail in one. If a valid external bound places later error at most r above observed error, robust feasibility over that entire interval is equivalent to observed error + r ≤ e. No such bound is inferred from this panel. The file also checks removing a redundant sibling purchase from a hindsight path. [Lean audit](load_results/transfer_check.txt)

### Learned rules

These rules were fitted before evaluating any new station. Relative caps use that job's raw screen RMSE. All masks are decimal. The branch columns apply after the first optional purchase. A zero in the first column stops after raw.

| Target | B | Error cap | First optional | No gain | Gain |
|---|---:|---|---:|---:|---:|
| PM2.5 | 48 or 128 | 30 µg/m³ | 0 | 0 | 0 |
| Ozone | 48 or 128 | 30 µg/m³ | 4 | 1 | 0 |
| PM2.5 | 48 or 128 | 1.05 × raw | 32 | 1 | 14 |
| Ozone | 48 or 128 | 1.05 × raw | 4 | 0 | 0 |
| PM2.5 | 48 or 128 | 0.95 × raw | 49 | 0 | 0 |
| Ozone | 48 | 0.95 × raw | 13 | 33 | 0 |
| Ozone | 128 | 0.95 × raw | 4 | 37 | 0 |

For PM2.5 at 0.95 × raw, mask 49 loads squares, shrinkage and topology. On three primary transfer jobs the fitted program used only topology beyond raw, mask 32. Refitting with mask 32 reproduced one of the three prediction functions. None cleared both later error checks. Keeping the original coefficients is important even if the search bank is discarded.

## New stations and later dates

We used [S. Chen, Beijing Multi-Site Air Quality, UCI 501](https://doi.org/10.24432/C5RK5G), CC BY 4.0, downloaded from [UCI](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data). Data were filtered and aggregated to daily means. The original Italian sensor study contributes no observations. [Data loader](load_blocks.py) · [Development manifest](load_results/development.tsv) · [Transfer manifest](load_results/transfer.tsv)

The six calibration sites are Aotizhongxin, Dingling, Guanyuan, Huairou, Shunyi and Wanliu. The new deployments are Changping, Dongsi, Gucheng, Nongzhanguan, Tiantan and Wanshouxigong. All selector training dates precede deployment dates. Each new station fits its own SC weights on an earlier local year. The rule transfers across stations, while the sensor calibration is local. No transfer labels trained the rule. All sites share regional weather and emissions. The two targets use each other's contemporaneous signal. This is same-day reconstruction after a complete block arrives, with correlated outcomes.

Each observation consumes a complete 24 × 8 block and at least 18 target measurements. Neither PM10 nor the target, station ID, calendar or missingness is a predictor. Geometry, covariance and normalisation use only fit inputs. The deployment stages had respectively 1,850/531/534/531 usable PM2.5 station-days and 1,731/485/521/538 ozone station-days for fit, screen, confirmation and test. Seven days separate each period. Integer error uses both targets and predictions rounded to 0.001 µg/m³. Relative caps are rescaled for each period's sample count. A rejected model's final score is diagnostic. Success requires passing screen, confirmation and test with the original error limit.

## What happened

Primary results use B = 128, e = 30 µg/m³ and seed 13007. Each row covers twelve jobs. Future bits sum the model and residual price across the same ten screen-qualified SC jobs for the first five rows. Large misses count test observations more than one fit standard deviation from prediction. The medians include all screen-qualified models, including rejections. Work is averaged over twelve decisions with execution reserved at screen.

| Method | Screen | Confirm | All three | Median test RMSE | Future bits | Large misses | Mean work |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint with term deletion | 10 | 3 | 0 | 23.18 | 11,842 | 23 | 15.25 |
| Same path, exact compilation only | 10 | 7 | 4 | 20.02 | 12,573 | 28 | 17.08 |
| Raw SC | 10 | 7 | 4 | 20.41 | 12,698 | 27 | 9.58 |
| Raw plus first two single families | 10 | 6 | 3 | 21.45 | 12,126 | 35 | 25.25 |
| Broad start and withdrawal | 10 | 4 | 2 | 28.07 | 11,279 | 84 | 124.67 |
| Raw ridge, outside SC budget | 12 | 9 | 4 | 24.53 | — | 51 | — |

The lossy path saved 928 program bits and 731 total future bits versus exact compilation on identical search paths. It sacrificed four accepted future successes. On the ten shared screens it beat raw test RMSE once, tied four times and lost five. Exact compilation won twice and tied eight times. The separate fixed, non-branching rule had the same primary joint outcomes with greater mean work, 19.25. Median cold search CPU was 12.9 ms for joint, 6.5 ms for raw SC and 104.3 ms for broad withdrawal. [CPU ledger](load_results/live_cpu.tsv)

The failure occurred at different stages. For ozone every lossy choice executed raw ports after deleting fitted iteration terms. All six failed confirmation, although all six diagnostic test RMSEs were below 30. Exact-only selection kept iteration on two jobs and chose the original raw fit on four. Four passed both later limits. For PM2.5, no development job met the primary screen limit at any mask, so the policy stopped at raw. On transfer four qualified, three passed confirmation, and none of those four met the test limit. A good result during one season was insufficient.

The same primary choices at B = 48 produced the same counts. On the second seed the joint rule achieved 2/12, exact compilation and raw achieved 4/12. No primary 28-day rotation cleared all three checks. Under the relative 1.05 setting one shifted job did clear them at each budget. The shifted raw comparator changes the relative bar and rotations preserve correlations. These checks do not establish an independent false-discovery rate.

At 0.95 times raw, joint screened 4/12 versus 6/12 for the hindsight mask oracle at either budget. No joint case met all three checks. At 1.05, joint matched the oracle's entire screen bill in 4/12. At the primary cap it matched 0/12. An oracle gets all fit outcomes for free and buys raw plus the single parent it wants. A third purchase cannot make that known parent cheaper. The oracle is a lower bound on screen cost. It too failed to transfer reliably. [Every comparator](load_results/summary.txt) · [Oracle fit bank](load_results/reference.tsv) · [Executable payloads](load_results/programs.tsv)

**Recommendation** — Retain exact compiled fits and their discovery provenance. A deletion that changes predictions is a new model and requires a separate transfer check. Do not use this lossy rule as the default.

**Goal** — Optimise useful compression under a deployment error limit. **Where I stopped** — The exact finite cost objective uses empirical screen error and a fixed three-probe grammar. Neither bounds previously unseen seasonal changes. **Clues toward a solution** — Ozone and PM2.5 failed in opposite periods. Preserving the fitted readout protected four ozone successes. **Likely unlock** — Price uncertainty in the difference between the full and deleted functions across distinct calibration periods. **Smallest discriminating experiment** — Freeze a rule that retains the full model whenever the loss bound for deletion crosses e. Evaluate on a different region with a full annual validation cycle and price any extra measurements.

## Numerical replay

Use Lean 4.16.0, Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. Set `SAN_PAIR_ROOT` to a separate absolute checkout of `a610fe019b8f160690f7d9ad932c3b54e1f0d81c`. Run from this directory. The numerical replay checks the 93 upstream SAN sources against [prior digests](paired.sha256), verifies the inner data archive and compares deterministic results. Timing files are machine-specific. Supply a local copy of the UCI outer zip instead of `--fetch` if available.

```bash
nohup bash load_numeric.sh --fetch fresh_results > fresh.log 2>&1
```

[Block ingestion](load_blocks.py) · [Forms](load_forms.py) · [Ordered policy grid](load_train.py) · [Paid decision](load_route.py) · [Lock transfer](load_panel.py) · [Evaluate](load_test.py) · [Audit](load_summary.py) · [Reload](load_recheck.py)

The explicit calibration table contains [all training quotes](load_results/train.tsv). The [cold decisions](load_results/locked.tsv) were committed before final evaluation. All 1,512 decisions including controls were checked against a separate exhaustive fit bank. The [program table](load_results/programs.tsv) contains 136 distinct payloads. Reloading the zip and rerunning the primary rule reproduced all twelve paths and all ten emitted prediction digests. This is an instrument pilot with a fixed language and two outcome channels, without genome or sequence-model validation.
