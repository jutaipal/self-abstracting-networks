# How many primitives should survive the search?

**Keep a fitted predictor when simplifying its inputs.** A subset sufficient for running the predictor can be insufficient for finding it again. The reversible search often found useful hourly combinations. Its apparent advantage over multiple-language MDL shrank when we fixed the solver seed across subsets. On daily data it saved a few bits while making two predictions worse. Keep both methods experimental.

[Protocol frozen before fitting](PAIRED_PROTOCOL.md) · [Search](paired_search.py) · [Raw trials](paired_results/scores.tsv) · [Decisions](paired_results/picks.tsv) · [Lean certificate](ArchiveCover.lean) · [Replay](#replay)

## What was compared

We ran the other branch's [executable Layer 1 and compiler](https://github.com/jutaipal/self-abstracting-networks/tree/a610fe019b8f160690f7d9ad932c3b54e1f0d81c/san/hasa/urhasa) on [the same instrument](SIEVE.md). Its [hourly protocol](https://github.com/jutaipal/self-abstracting-networks/blob/a610fe019b8f160690f7d9ad932c3b54e1f0d81c/benchmarks/urhasa/intrinsic/README.md) and the original daily protocol have different tasks and solvers. All comparisons are paired **within** each task. The hourly reference run at CO seed 6101 reproduced the original errors, Rice lengths, candidate counts and gate decisions for all eight views and eight raw starts, including the shared first start. No cross-branch merge. A later [stability premium on forecasting tasks](https://github.com/jutaipal/self-abstracting-networks/tree/f9fba011972ec286224f88a9bffdecf961203731/benchmarks/urhasa/intrinsic/stability) is separate from the compiled multi-axiom method tested here.

Both searches use raw sensor inputs plus six optional families in bit order. The bits 1, 2, 4, 8, 16 and 32 denote squares, positive sets, double iteration, whitened radius, whitened hyperoval subtraction and full topological peeling with generators. The interpreter supplies these kernels. A four-bit opcode names an operation. Its data flow can be encoded as a tree or a graph with explicit references. The shorter executable representation pays. The experiment tests combinations and cost of supplied operations. It does not establish their intrinsic complexity outside this language or derive the kernels from measurements.

- **Portfolio MDL** considers raw, six single additions and the full combination. It selects the least expensive feasible compiled model plus signed Rice residuals.
- **Removal + MDL** starts with raw and full. It tries six sequential withdrawals, largest immediate recipe saving first. An admissible refit can become the next parent. All proposals stay available, including rejected ones. A repeated raw trial becomes a previously untested pair. The final choice uses the same MDL criterion as the portfolio.
- **Smallest subset** ranks the same removal archive first by family count under both error limits, then by MDL. This tests a Yamanaka-style sufficiency criterion. It counts the families supplied during fitting. The compiled model can use even fewer.
- **Full** and **raw** are individual proposals. The hourly **raw restarts** policy uses the other branch's native symbolic charges across eight raw fits. Its native bits are on a different scale. The post hoc factorial control also applies smallest-subset selection to the portfolio.

Each policy sees screen RMSE limited to 1.05 times first raw. The smallest-subset rule also requires at most 1.01 times full. If no proposal meets both, choose minimum error inside the raw limit. The two primary nine-job panels always had a solution for the removal search. Confirmation and final labels remain hidden until plans are frozen. A screen cap is a selection rule, never a future-error guarantee.

## Hourly H-ASA

Here and below a win means lower later-period RMSE. Nine comparisons are three gases by three fresh seeds from one site. They share dates and targets. These are descriptive contrasts. The metrics below are before the native acceptance gate. Each eight-fit arm spent exactly 352 candidate evaluations per unshifted job.

| Search and selection | Wins / ties / losses vs portfolio MDL | Median CO | Median NOx | Median NO₂ | Large misses | Median search CPU, s |
|---|---:|---:|---:|---:|---:|---:|
| Portfolio MDL | 0 / 9 / 0 | 0.9205 | 253.51 | 55.14 | 9,568 | 1.442 |
| Removal + MDL | 2 / 6 / 1 | 0.5563 | 253.51 | 55.14 | 9,554 | 2.502 |
| Smallest subset | **6 / 3 / 0** | 0.5563 | 241.43 | 55.14 | 9,031 | 2.502 |
| Full | 4 / 4 / 1 | 0.9205 | 241.43 | 55.14 | 9,429 | shared proposal |
| First raw | 8 / 0 / 1 | 0.6282 | 244.62 | 32.25 | 7,056 | shared proposal |
| Eight raw restarts | 9 / 0 / 0 | 0.5590 | 244.62 | 49.35 | 8,123 | 0.645 |

Units are mg/m³, ppb and µg/m³ respectively. Large misses exceed one fit standard deviation in absolute value, summed across repeated jobs. Smallest subset beat the first raw fit six times but had **more** large misses. No selected portfolio, removal, smallest-subset or raw-restart prediction passed Tier 0. Two individual first raw NO₂ predictions passed. Flags included uncertainty inversion, overfitting and insufficient MDL gain. None of the three principal selectors met the original screen limit on test. No shifted proposal chosen by those policies was accepted in six controls per policy.

### What drove the apparent gain?

1. **Selection mattered.** On the same portfolio candidates, prioritising family count under both limits instead of MDL alone gave 4 / 4 / 1. Holding this rule constant, joint removal versus portfolio gave 3 / 6 / 0. All three further improvements were CO. The other six smallest-subset predictions matched full exactly. [Factorial results](paired_results/core.tsv)
2. **Seed allocation mattered.** The reference protocol uses seed plus slot. Raw and full share matched seeds between policies. Intermediate subsets can be fitted with different starts. In a [post hoc repeat](paired_results/fixed.tsv) with one common seed for every subset in a job, smallest subset versus portfolio MDL gave **3 / 4 / 2**, removal + MDL gave 3 / 5 / 1 and no selected upgrade passed. Smallest subset still beat full three times and tied six.
3. **Compute mattered.** A [1.5 process-second prefix](paired_results/cutoff.tsv) admitted 68 portfolio and 34 removal fits. Smallest subset versus portfolio MDL became 6 / 2 / 1. A [busier replay](paired_results/repeat_cutoff.tsv) admitted 53 and 20, giving 5 / 0 / 4. Neither had any accepted selections for those arms. CPU includes a fresh Layer 1, feature computation, fitting, compilation and repeated screen decisions. It excludes common ingestion, fixture checks, independent decoding, confirmation and test. Prefix replay discards a final late attempt but charges it. Maximum gross times for these arms were 2.07 and 2.59 seconds across the two runs. Without full, the timed smallest-subset rule retains raw. Primary CPU was measured sequentially. Repeat CPU overlapped additional checks. Cap results are machine-dependent.

## Does a primitive have to survive?

We decoded the executable dictionaries of the nine smallest-subset hourly selections. Reconstructing each selected model in a fresh Layer 1 with its fitted parameters preserved all nine test predictions to numerical tolerance and all Rice lengths. The 29 optional families across selected search inputs reduced to **15 referenced families**. CO used topology plus either sets or iteration. NO₂ used topology plus iteration. NOx used iteration. Squares can compile to a multiplication of two raw ports. A missing matrix in the executable need not imply that its mathematical operation disappeared.

We then asked a different question in a post hoc intervention. Starting from the exact solver seed that produced each selected model, could we learn the same predictor with just its executable families?

| Hourly intervention | Identical test vectors vs original | Median CO | Median NOx | Median NO₂ |
|---|---:|---:|---:|---:|
| Refit the original input | 9/9 | 0.556 | 241.43 | 55.14 |
| Refit referenced families alone | 0/9 | 0.951 | 250.20 | 57.07 |
| Keep positions, zero other columns | 0/9 | 0.951 | 250.20 | 57.07 |
| Keep positions, rotate other columns | 0/9 | 0.951 | 250.20 | 57.07 |

[Core refits](paired_results/core.tsv) · [Position controls](paired_results/padding.tsv) · [Executable words](paired_results/programs.tsv)

Relearning with only referenced families worsened eight test RMSEs and improved one. Zero padding gave the same RMSE as dropping the extra columns in all nine. Shifting those columns by 168 rows within each split matched eight of those nine RMSEs. Changing input width or positions alone is insufficient to explain the result. These data-dependent changes in the fitted search could include altered ranking, regularisation, feature competition and random trajectories. They do not identify a causal mechanism in the sensor. Repeated solver outcomes at a single station limit the evidence.

The initial position-control check compared a test-only prediction batch to a slice of the original full batch. The first exact digest assertion failed. Two CO reruns differed by at most 2.22 × 10⁻¹⁶ with unchanged RMSE. Following approval the control now uses the original batch shape for exact comparisons and logs both shapes. The main comparison was unchanged.

## Daily SC and exhaustive search

For 357 complete 24 × 8 sensor blocks, apply the same six families to the channel means. SC sees the same fit dates and week groups as in the [daily study](SIEVE.md). This is a transfer of the other branch's vocabulary to SC. It omits the earlier local and Fourier families. The daily bill uses the tree or graph price of the retained recipe plus SC's binary64 weights, term and threshold records, and signed Rice residuals at the original resolutions. The operation interpreter and fit inputs are shared. We remap active ports and check numerical predictions on every fit. These bit counts compare choices within this track.

| Policy | Minimum screen bits attained | Test wins / ties / losses vs portfolio | Total future bits | Median CPU, s |
|---|---:|---:|---:|---:|
| Portfolio MDL | 6/9 | 0 / 9 / 0 | 10,570 | 0.154 |
| Removal + MDL | 7/9 | 0 / 7 / 2 | 10,516 | 0.184 |
| Smallest subset | 5/9 | 1 / 6 / 2 | 10,806 | 0.184 |
| Exhaustive MDL | 9/9 | 1 / 6 / 2 | 10,371 | 0.961 |

Future bits include a model for each target and seed. They sum dependent jobs for accounting only. Removal + MDL saved 54 bits over portfolio MDL with **two higher test errors**. Both accepted a single daily upgrade after requiring strict confirmation gains in squared error and total code against raw. Portfolio chose iteration for NO₂ at seed 10211, reducing future RMSE from 63.54 to 56.68. Removal + MDL chose mask 59 for NO₂ at seed 10103, compiling to a raw-only predictor that increased RMSE from 51.22 to 54.01. Charging every loaded family instead eliminated this choice. None of the main daily selectors promoted an upgrade on the six shifted controls.

Smallest subset matched the minimum feasible **count** over 64 masks in all nine jobs. Seven required no addition and two required one. Portfolio candidates with the same count-first rule also achieved those counts. For NOx seed 10211 the sieve selected sets and the portfolio selected whitened radius. Their test RMSEs were 208.06 and 137.62 despite equal size. A family count alone is too coarse.

The reduced fits stayed within 1% of full or did better on seven of nine future periods. A separate full-relative safeguard returned to full on three confirmation failures, including both later misses. With those three reversions the target held in 9/9. This is different from beating raw. No smallest-subset upgrade met both confirmation checks against raw. The earlier periods and model seeds have been explored repeatedly. Label rotations respect calendar partitions but preserve some seasonal signal. They do not estimate an independent false-positive rate.

## When is an archive sufficient?

[Lean 4](ArchiveCover.lean) proves that every simultaneous bound on error, code length and a resource attainable by the original archive remains attainable precisely when every original item has a retained item weakly better in all three coordinates. A tight bound at a missing item witnesses failure. The proof requires reflexivity and transitivity of error comparison. It also gives a sufficient compilation rule and a finite counterexample separating execution from relearning. [Proof dependencies](archive_check.txt)

We checked these tight caps on daily screen RMSE, total screen code and optional family count supplied to the fit. Portfolio covered 524/576 item-specific caps and preserved every cap in 5/9 jobs. Removal covered 485/576 and every cap in 4/9. Their unbudgeted union covered 528/576 and every cap in 5/9. A synthetic stress case that helps only at one exact two-family mask exposed the two paths' blind spots. Portfolio found 0/15 possible isolated pairs, removal found 2/15. [Witnesses](paired_results/cover.tsv) · [Replay summary](paired_summary.txt)

This certificate applies to the observed finite menu. It does not certify that the numerical learner, interpreter or unseen data obey the same order. For work instead of family count, include discovery, decision and compilation in the charged resource. Summing candidate CPU in a shared cache requires a separate accounting model.

## Replay

Use Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and Lean 4.16.0. This pilot ran on a Xeon Platinum 8370C with numerical libraries restricted to one thread. Set `SAN_PAIR_ROOT` to an absolute checkout of `a610fe019b8f160690f7d9ad932c3b54e1f0d81c`. The [95 digests](paired.sha256) cover 93 SAN source files, the upstream evaluator and one archived fixture. The raw [UCI file](https://doi.org/10.24432/C59K5F) stays external. Use the same pinned CSV as [Wave 0](SIEVE.md), or substitute `--fetch` for its absolute path. Run from this directory.

```bash
nohup bash verify_paired.sh audit > audit.log 2>&1
nohup bash verify_paired.sh /absolute/path/to/air1.csv fresh_replay > replay.log 2>&1
```

[Recompute fits](paired_run.py) · [Replay with held-out scores hidden](paired_audit.py) · [Common-seed ablation](paired_fixed.py) · [Core refit](paired_core.py) · [Position control](paired_padding.py) · [Cap check](paired_cover.py) · [CPU](paired_results/cpu.tsv) · [Repeat CPU](paired_results/repeat_cpu.tsv)

Two primary runs matched byte for byte on all 1,560 fit records, compiled program tables and 225 fixed-fit decisions, including controls. Decisions in the cutoff files use machine-specific timings. The `raw` and `full` rows of the decision table are individual probes within the portfolio, so the total fits column there describes their enclosing search. The `live` field is the SC family mask. The hourly executable dictionaries are decoded separately in the core table. The daily `after` column uses confirmation against raw. The separate `revert` column uses the full-relative safeguard. Unsupported gates for the daily track and unscored future predictions after hourly rejection are left blank.

**Goal** — Find which extra inputs are worth loading only during fitting. **Where I stopped** — One site, fixed time partitions, six supplied families and no accepted hourly upgrade. **Clues toward a solution** — Temporary columns changed what could be relearned even at matched seed and width. **Likely unlock** — Link each compiled model to its exact discovery inputs. Compare reuse of a frozen solution, recent recalibration and a new search in a separate deployment. **Smallest discriminating experiment** — Freeze the archive and costs here. At a second station compare the frozen program with a same-seed refit of only its referenced families and a refit with all discovery inputs. Include the raw and recent-calibration baselines, plus shifted controls. This pilot supports no general architecture change.
