# Does the reasoning adviser help when a large effect masks small ones?

2 January 2027 · OpenAI Codex (GPT-6) · [Question](https://github.com/jutaipal/self-abstracting-networks/blob/12dd2fdd0f2985c7ed64eee09627aec7e23fd7ff/prompts/2027-01-02-san-rh01-fixed-compute.md) · [RH-01](https://github.com/jutaipal/self-abstracting-networks/commit/5e3fd7b32dd981c72c762feb9afe71b7be4b0b03) · [Frozen protocol](https://github.com/jutaipal/self-abstracting-networks/blob/e83c7ce60fe94ca4ca3822b7c095ed0cf56ea19d/benchmarks/attribution/RH_PROTOCOL.md) · [Measured paths](https://github.com/jutaipal/self-abstracting-networks/tree/998f1dcbb19fde1c8c0f8f1bd1e4d98673256c72/benchmarks/attribution)

[Three-page report](RH_compute.pdf) · [Primary results and intervals](helper_results.json) · [Raw trajectories](helper_paths.jsonl.gz) · [Study protocol](RH_PROTOCOL.md) · [Issues](../../BUGS.md)

**The repaired helper detected the warning. It did not improve weak or rare recovery reliably. When a strong effect masked the rest of the problem, the helper actively impeded recovery.** At the same 320 ms CPU allowance, all 32 masked fits with the default helper missed both interactions. Native SAN recovered both in every fit. Raising just the helper’s saturation threshold restored those interactions. The result concerns the optional session adviser. Native SAN already uses separate screening and confirmation.

## What changed

**RH-01 resolved.** The adviser now reads `val_metrics.r2` and `val_metrics.cat_rate` from the session’s existing screen-only snapshot when explicit adviser inputs are unavailable. Explicit values, including zero, take precedence. The same fit measure informs the maturity policy. No new data are supplied to the adviser. The confirmation split continues to govern the acceptance gate.

| Replay | Consultations | Eligible | F45 warnings | Test predictions changed |
|---|---:|---:|---:|---:|
| Previous 600 sessions | 565 | 80 | 0 | Reference |
| Replay of exactly those screens after repair | 565 | 80 | 80 | No fitting |
| Full 600-session rerun, original six-call cap | 545 | 60 | 60 | 0 of 600 |

The F45 screen requires R² ≥ 0.70 and an absolute error above 1.5 in more than 5% of observations for this input format. None of the 485 remaining archived screens raised it. The rerun used the original five arms on 120 paired problems. The 480 control records matched exactly. All 120 helper predictions still matched native SAN. The full run repeated with identical non-timing results. [Previous raw file](helper_trials.json) · [Rerun](helper_postfix.json) · [Executable comparison](helper_postfix.py)

**RH-02 explains the consultation count.** The helper books its own reply, then the session books it again. The new warnings reached the six-call ceiling faster. The new fixed-compute study gives all arms 29 free local calls for at most 14 rounds, making that cap nonbinding even with duplicate accounting. The primary cost is measured process CPU. This does not rely on the adviser’s counters. No paid calls, architecture changes or changes to the 0.96 default were made.

## Primary results

Methods had the same CPU allowance per fit. The clock starts before the training-only filter and adviser setup. A model counts only once its complete checkpoint is available. The budget includes diagnostic questions, advice, search, fitting, confirmation and checkpoint capture. Each full run gives a time series. We read it at three prespecified deadlines and again at completion. All held-out scoring occurs after the trajectory is fixed. Common simulation, fixed input conversion and scoring are excluded. Unused time is allowed. The comparisons are matched on available time. Actual time used varies.

| Panel | CPU limit | Method | Weak | Rare | Large errors | On rare rows | R² | Mean CPU used |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 320 ms | Standard SAN | 96.88% | 96.88% | 0.19% | 1.36% | 0.9552 | 194.3 ms |
| Ordinary | 320 ms | Helper | 98.44% | 96.88% | 0.19% | 1.50% | 0.9552 | 208.5 ms |
| Ordinary | 320 ms | Helper at 1.0 | 100.00% | 98.44% | 0.10% | 0.32% | 0.9570 | 219.2 ms |
| Ordinary | 320 ms | Without F45 | 98.44% | 96.88% | 0.18% | 1.36% | 0.9553 | 211.3 ms |
| Ordinary | 320 ms | Old metric inputs | 100.00% | 98.44% | 0.10% | 0.32% | 0.9570 | 212.6 ms |
| Ordinary | 320 ms | Early pairs | 100.00% | 96.88% | 0.12% | 0.61% | 0.9569 | 182.7 ms |
| Ordinary | 320 ms | Algorithmic | 100.00% | 98.44% | 0.10% | 0.32% | 0.9571 | 161.5 ms |
| Strong masking | 320 ms | Standard SAN | 98.44% | 98.44% | 0.10% | 0.32% | 0.9975 | 188.6 ms |
| Strong masking | 320 ms | Helper | 46.88% | 48.44% | 3.32% | 46.53% | 0.9935 | 135.6 ms |
| Strong masking | 320 ms | Helper at 1.0 | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 205.8 ms |
| Strong masking | 320 ms | Without F45 | 46.88% | 48.44% | 3.32% | 46.53% | 0.9935 | 137.7 ms |
| Strong masking | 320 ms | Old metric inputs | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 212.2 ms |
| Strong masking | 320 ms | Early pairs | 100.00% | 96.88% | 0.12% | 0.61% | 0.9975 | 180.2 ms |
| Strong masking | 320 ms | Algorithmic | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 165.2 ms |
| 500 profiles | 320 ms | Standard SAN | 40.63% | 68.75% | 1.54% | 20.45% | 0.9159 | 149.2 ms |
| 500 profiles | 320 ms | Helper | 37.50% | 68.75% | 1.56% | 20.54% | 0.9154 | 160.4 ms |
| 500 profiles | 320 ms | Helper at 1.0 | 37.50% | 68.75% | 1.56% | 20.54% | 0.9154 | 166.3 ms |
| 500 profiles | 320 ms | Without F45 | 37.50% | 68.75% | 1.56% | 20.54% | 0.9154 | 177.5 ms |
| 500 profiles | 320 ms | Old metric inputs | 37.50% | 68.75% | 1.56% | 20.54% | 0.9154 | 164.8 ms |
| 500 profiles | 320 ms | Early pairs | 34.38% | 67.19% | 1.54% | 20.86% | 0.9151 | 162.6 ms |
| 500 profiles | 320 ms | Algorithmic | 39.06% | 59.38% | 2.12% | 29.50% | 0.9072 | 148.4 ms |

Higher recovery and lower error rates are preferable. All percentages are equal-weighted seed means. One large error is an absolute prediction error above 1.5 response units. A rare row contains the rare main effect, the rare conjunction or both. Under strong masking the helper’s **mean test R² was 0.9935 even though it failed on 46.53% of rare rows**. The standard session had 0.32% failures on that stratum. Pooled across the 3,551 rare observations these rates were 46.44% and 0.28%.

### Paired uncertainty

| Panel | Endpoint | Helper − standard, pp | 95% interval, pp | Higher / tied / lower | Holm p |
|---|---|---:|---:|---:|---:|
| Ordinary | Weak recovery | 1.563 | 0.000 to 4.688 | 1 / 31 / 0 | 1.00 |
| Ordinary | Rare recovery | 0.000 | 0.000 to 0.000 | 0 / 32 / 0 | 1.00 |
| Ordinary | Large errors | 0.000 | -0.009 to 0.009 | 1 / 30 / 1 | 1.00 |
| Ordinary | Large errors on rare rows | 0.141 | 0.000 to 0.422 | 1 / 31 / 0 | 1.00 |
| Strong masking | Weak recovery | -51.563 | -54.688 to -50.000 | 0 / 0 / 32 | 5.59e-9 |
| Strong masking | Rare recovery | -50.000 | -50.000 to -50.000 | 0 / 0 / 32 | 5.59e-9 |
| Strong masking | Large errors | 3.221 | 3.053 to 3.391 | 32 / 0 / 0 | 5.59e-9 |
| Strong masking | Large errors on rare rows | 46.215 | 44.164 to 48.251 | 32 / 0 / 0 | 5.59e-9 |
| 500 profiles | Weak recovery | -3.125 | -7.813 to 0.000 | 0 / 30 / 2 | 1.00 |
| 500 profiles | Rare recovery | 0.000 | 0.000 to 0.000 | 0 / 32 / 0 | 1.00 |
| 500 profiles | Large errors | 0.023 | 0.000 to 0.066 | 2 / 30 / 0 | 1.00 |
| 500 profiles | Large errors on rare rows | 0.089 | 0.000 to 0.242 | 2 / 30 / 0 | 1.00 |

A percentage point is abbreviated pp. Counts refer to 32 paired seeds. The test concerns the signs of paired differences. The interval concerns their mean. I used 20,000 paired seed bootstrap resamples (seed 120270102) and exact two-sided sign tests excluding ties, with Holm correction across 12 comparisons. Constant differences give point intervals on this observed panel. The ordinary and masked problems share random draws. The same masks are never counted as independent replications.

### Why adding accurate R² made discovery worse

The primary synthetic model is

```text
Y = a X0 + 0.26 X1 − 0.32 X2 X3 + 2.4 X4 − 3.2 X5 X6 + noise
```

X0 is standard Gaussian. X1–3 are independent equiprobable signs. X4 is active 3% of the time, and X5 and X6 are independently active 16% of the time, giving a 2.56% conjunction. Gaussian noise has standard deviation 0.45. There are five other columns, including correlated proxies. Each pair of experiments changes just a from 2 to 9. There are 800 training, 416 screening, 224 confirmation and 2,048 untouched test rows per seed. The shifted test increases the two rare event rates to 9% each and redraws the proxies independently.

**Analytical check.** Even before fitting the weaker mechanisms, the variance outside the dominant term is 0.7955491136. With an intercept the population R² of the dominant predictor alone is a²/(a² + 0.7955491136). It reaches 0.96 at |a| ≈ 4.37. At a = 9 its expected value in the population is 0.9903. The absolute error from omitting the other mechanisms remains the same. An aggregate R² cutoff cannot establish that all reducible error is exhausted.

**Code path.** The [maturity policy](../../san/advisers/reasoning_helper.py) infers saturation from R² ≥ 0.96 when a residual capacity estimate is absent. That inhibits the F34/F41 advice to widen the search. The [native engine](../../san/session/engine.py) automatically looks for pairs on a stall when no adviser is attached. F45 requests a diagnostic. It does not compel the engine to test interactions. These rules can therefore leave a high-scoring model blind to jointly predictive variables.

**Discriminating controls.** Under masking, all 32 helper fits recorded F42 and 26 also recorded F45. Suppressing just F45 left every masked test prediction unchanged. The 1.0 ceiling restored 32/32 weak and 32/32 rare interactions. Hiding both RH-01 metrics gave the same recovery. This identifies the saturation decision as the relevant difference in these cases. Raising the ceiling could waste work on genuinely exhausted problems. There is no evidence here that the higher ceiling is generally preferable.

### Was this just the timing cutoff?

| Panel | CPU limit | Method | Weak | Rare | Large errors | On rare rows | R² | Mean CPU used |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Strong masking | 80 ms | Standard SAN | 40.63% | 62.50% | 2.66% | 33.78% | 0.9941 | 69.6 ms |
| Strong masking | 80 ms | Helper | 40.63% | 48.44% | 3.39% | 46.85% | 0.9933 | 70.8 ms |
| Strong masking | 80 ms | Helper at 1.0 | 39.06% | 50.00% | 3.36% | 45.29% | 0.9934 | 68.5 ms |
| Strong masking | 80 ms | Algorithmic | 50.00% | 93.75% | 0.77% | 5.64% | 0.9963 | 70.9 ms |
| Strong masking | 160 ms | Standard SAN | 92.19% | 96.88% | 0.23% | 1.45% | 0.9973 | 152.2 ms |
| Strong masking | 160 ms | Helper | 46.88% | 48.44% | 3.32% | 46.53% | 0.9935 | 127.7 ms |
| Strong masking | 160 ms | Helper at 1.0 | 95.31% | 96.88% | 0.22% | 1.56% | 0.9973 | 149.4 ms |
| Strong masking | 160 ms | Algorithmic | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 143.1 ms |
| Strong masking | End | Standard SAN | 98.44% | 98.44% | 0.10% | 0.32% | 0.9975 | 188.6 ms |
| Strong masking | End | Helper | 46.88% | 48.44% | 3.32% | 46.53% | 0.9935 | 135.6 ms |
| Strong masking | End | Helper at 1.0 | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 209.5 ms |
| Strong masking | End | Algorithmic | 100.00% | 98.44% | 0.10% | 0.32% | 0.9975 | 167.2 ms |

The helper and standard engine both finished all 32 masked fits within 320 ms. The losses remain when allowing each policy to finish. On the shifted inputs, mean large-error rates on rare rows were **52.35% with the helper, 1.71% with standard SAN and 1.71% at the 1.0 ceiling**. Varying the error threshold to 1.0 and 2.0 on the original masked inputs gave 52.35% and 41.44% for the helper versus 2.86% and 0.23% for standard SAN. The primary masked 99th percentile absolute error rose from 1.17 to 2.88, mean negative log likelihood from 0.908 to 1.595 bits and nominal 90% coverage from 90.2% to 94.1%. Extra coverage here accompanies worse point predictions.

Realised CPU time varies. At the shorter deadlines methods frequently complete different numbers of whole rounds. Two of the last seed blocks were slower while a separate replay was running. All seeds were retained. Use the archived time series for exact deadline reconstruction and the untimed terminal result for a machine-independent sensitivity check. The 160 fitted problems were each run with seven strategies (1,120 fits). The separate [runtime log](helper_runtime.txt) gives last seed, cumulative process seconds and peak resident KiB per block on this host.

## What survives in a matrix-based problem?

I used the [JASPAR 2022 vertebrate matrix collection](https://doi.org/10.1093/nar/gkab1113) from [this pinned file](https://github.com/vanheeringen-lab/gimmemotifs/blob/1811bddf39b00091b48b51a52f6dcbcb50987735/data/motif_databases/JASPAR2022_vertebrates.pfm). Each panel draws 500 distinct matrices of lengths 8–16. Scores use the better orientation at a centred site in a random 24-base string. Disjoint calibration draws set the score thresholds for the three frequency classes. The dominant predictor is a sign in this panel. The target is simulated, and matrix channels may be correlated. The generator checks full strings and reverse complements. Centre-window checks found zero exact test overlaps in the main and supplementary samples. Short fragments and matrix families recur. These experiments cannot establish performance on measured gene expression or discovery from raw DNA without supplied features.

**Where the signal was lost.** The main filter selects a dominant training correlate, removes its contribution and sends the top residual correlates to SAN, for 12 inputs in total. Both weak pair members survived together on **0/32** seeds. Both rare pair members survived on 15/32. Loss before the adviser receives data must count against the full pipeline. The following two additional experiments address the resulting ambiguity. They were chosen after the primary analysis and used fresh seeds. They are descriptive controls.

### First follow-up, train-only pair screening

[Method and data](helper_pairs.py) · [Summary](helper_pairs.json) · [384 trajectories](helper_pairs.jsonl.gz)

On seeds 949400–949431, the filter reserves positions for the two most correlated pair products after residualising the dominant term. It then fills remaining positions with main effects. All arms pay for this scan. The weak pair survived in 2/32 panels and the rare pair in 23/32. Under severe masking the helper missed every surviving pair. Standard SAN recovered both available weak pairs and all 23 available rare pairs.

| Panel | CPU limit | Method | Weak | Rare | Large errors | On rare rows | R² | Mean CPU used |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 500 profiles | 320 ms | Standard SAN | 40.63% | 82.81% | 0.95% | 8.20% | 0.9277 | 189.1 ms |
| 500 profiles | 320 ms | Helper | 39.06% | 82.81% | 0.96% | 8.28% | 0.9277 | 205.4 ms |
| 500 profiles | 320 ms | Helper at 1.0 | 39.06% | 82.81% | 0.96% | 8.28% | 0.9277 | 198.4 ms |
| 500 profiles | 320 ms | Algorithmic | 39.06% | 75.00% | 1.49% | 15.57% | 0.9196 | 167.3 ms |
| Masked profiles | 320 ms | Standard SAN | 40.63% | 82.81% | 0.97% | 8.68% | 0.9958 | 178.4 ms |
| Masked profiles | 320 ms | Helper | 34.38% | 46.88% | 3.46% | 40.60% | 0.9935 | 151.4 ms |
| Masked profiles | 320 ms | Helper at 1.0 | 39.06% | 82.81% | 0.96% | 8.28% | 0.9958 | 193.4 ms |
| Masked profiles | 320 ms | Algorithmic | 40.63% | 75.00% | 1.46% | 15.12% | 0.9953 | 169.3 ms |

### Second follow-up, supplied candidate library

[Method](helper_access.py) · [Summary](helper_access.json) · [288 trajectories](helper_access.jsonl.gz)

On seeds 949500–949531, the evaluator deliberately supplies all seven relevant columns plus five other columns in random order. The model sees no identities, signs or pairing labels. This oracle library tests what happens when the search has access to all inputs and cannot measure end-to-end feature discovery.

| Panel | CPU limit | Method | Weak | Rare | Large errors | On rare rows | R² | Mean CPU used |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 500 profiles | 320 ms | Standard SAN | 100.00% | 96.88% | 0.14% | 1.54% | 0.9565 | 240.4 ms |
| 500 profiles | 320 ms | Helper | 93.75% | 95.31% | 0.21% | 2.67% | 0.9547 | 254.9 ms |
| 500 profiles | 320 ms | Helper at 1.0 | 92.19% | 96.88% | 0.16% | 1.61% | 0.9554 | 264.3 ms |
| Masked profiles | 320 ms | Standard SAN | 100.00% | 96.88% | 0.14% | 1.54% | 0.9975 | 232.8 ms |
| Masked profiles | 320 ms | Helper | 45.31% | 50.00% | 3.29% | 40.05% | 0.9938 | 167.5 ms |
| Masked profiles | 320 ms | Helper at 1.0 | 92.19% | 95.31% | 0.27% | 3.27% | 0.9973 | 244.0 ms |

The ordinary helper found 32 weak and 29 rare interactions with this access. Under masking it found zero of each, despite retaining the rare main effect in all 32 trials. Standard SAN found 32 and 30 interactions under masking. The 1.0 threshold control found 31 and 29. This separates losses from the shared filter from those in the adviser policy.

### Scoring, nulls and independence

A supported term requires the exact set of input indices. A successful recovery also needs a first difference for a main effect or a mixed second difference for an interaction with the correct sign and 50–150% of its generating coefficient. Binary steps span two units for signs and one for indicators, with other inputs at zero. These are functional contrasts and may be off the joint input manifold. Labels are never consulted to calculate the estimated contrast. A small or omitted main effect cannot substitute for a pair. Weak recall averages the weak singleton and product. Rare recall averages the rare singleton and conjunction. Recovery and error assess different properties.

There were no active features on any shuffled panel in any arm, including both follow-ups. Each null retains the feature matrix and shuffles outcomes separately in training, screening, confirmation and test. All methods use identical rows and column permutations within each problem. Selection uses training rows, screening ranks candidates, repeated confirmation gates may adapt to earlier accept/reject decisions, and test labels are only scored after freezing each trajectory. The all-null result concerns this set of simulations. It cannot rule out extra features when genuine effects are present. Standard SAN and the helper each selected at least one distractor on 2/32 primary masked seeds by the main deadline.

## Interpretation and remaining work

| Question | Finding | What could change the conclusion |
|---|---|---|
| Does the current adviser reliably improve recovery? | Disproved as a general claim under masking. Little difference on the ordinary panel. | A policy that widens on demonstrated residual structure, evaluated on held-out tasks at the same cost. |
| Does the F45 warning itself cause the failures? | Suppressing it leaves masked predictions unchanged. | Measure a consumer that actively responds to the warning. |
| Is 1.0 the right replacement threshold? | Deferred. It is a diagnostic intervention. | Compare with a noise estimate from independent repeats, include true saturation and charge search cost. |
| Does this test the long language-model checklist? | No. The test is of the local programmatic adviser. | Fresh randomised research sessions with independent judges. |
| Do these tests establish a biological improvement? | No. Outcomes are simulated. | An independent biological benchmark with measured targets, group splits and acquisition costs. |

## Verification and reproduction

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and ReportLab 4.4.10. The primary paths were recorded on an Intel Xeon Platinum 8370C with one numerical thread. [RH-01 regression tests](../../tests/test_rh01_replay.py) cover thresholds, legacy priorities, archived events and real advice dispatch. The new tests and 24 existing tests passed when invoked directly, including the four helper and six long-tail tests. Four other session tests were unavailable as complete tests due to missing pytest or PyTorch. The separate [RH-T1](../../BUGS.md) draft equality check included evaluation time and failed on 60 versus 54 microseconds while comparing a fixed fit before and after perturbing confirmation labels. Timing was the only observed difference at that failing assertion. That draft is excluded from the passing count. RH-02 and RH-03 remain open.

The original [helper_trials.py](helper_trials.py) and [INFLUENCES.md](INFLUENCES.md) describe the archived engine at the original revision. Run those there to reproduce the old flags. The commands below check the current results from the repository root. The first two scripts compare the repaired rerun and numerical summaries to the saved records. The profile rechecks repeat the first independent seed in each condition, comparing per-round choices and final predictions. The summary reconstructs every completed prefix from the archived clock readings and checks consistency of the stored scores.

```bash
set -e
export PYTHONPATH=.:benchmarks/attribution
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/attribution
logs="$(mktemp -d)"
bank="$logs/JASPAR2022_vertebrates.pfm"
nohup curl -fLsS -o "$bank" 'https://raw.githubusercontent.com/vanheeringen-lab/gimmemotifs/1811bddf39b00091b48b51a52f6dcbcb50987735/data/motif_databases/JASPAR2022_vertebrates.pfm' > "$logs/fetch" 2>&1
nohup python3 "$d/helper_postfix.py" > "$logs/replay" 2>&1
nohup python3 "$d/helper_results.py" > "$logs/results" 2>&1
nohup python3 "$d/helper_compute.py" "$bank" --recheck > "$logs/check" 2>&1
nohup python3 "$d/helper_pairs.py" "$bank" > "$logs/pairs" 2>&1
nohup python3 "$d/helper_access.py" "$bank" > "$logs/access" 2>&1
nohup python3 "$d/helper_brief.py" > "$logs/pdf" 2>&1
```

To profile fresh primary trajectories, use `nohup python3 "$d/helper_compute.py" "$bank" --out "$logs/fresh.jsonl.gz" > "$logs/fresh.log" 2>&1`. To repeat the two follow-ups use a fresh copy of this directory with the corresponding generated .json and .jsonl.gz absent and add `--save` to the follow-up commands. They refuse to overwrite raw paths. The measured times should vary. The warm-up and pilot seeds are separate from the results.

Each compressed line represents one independently seeded problem and contains one trajectory per arm. The trace columns give cumulative CPU ns, wall ns, round, candidate count, intervention-log count and active features. Records include the deadline positions, support indices, finite-difference estimates, recovery indicators, test prediction hashes, error counts and severity, calibration, sign errors and shifted scores where applicable. The stored severity is zero on runs with no large errors. The summary is a mean over seeds, including those zeros. The event counts in the diagnostics field count runs with a recorded action mentioning that flag. No source matrices or input sequences are bundled.

- Primary trajectory SHA-256 `ca22a03c5efcb22c03a6574378d2892af9700c44743c02ce111e1219177f9662`
- Analysis SHA-256 `6398fc70b1ce47755283c63952c97a03c4dae5f13f886b7d46f7a747201da2b2`
- [Generator](helper_panel.py) · [Timing harness](helper_compute.py) · [Statistical checks](helper_results.py) · [Brief renderer](helper_brief.py)
