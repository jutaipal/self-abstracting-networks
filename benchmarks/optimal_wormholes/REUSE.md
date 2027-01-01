# Deciding on deeper search during the first pass

**The five recoveries and all 161 strict wins survive at the old assessment price.** The missing information was the range of shared residuals each observation allows. Keeping those ranges while fitting replaces a second scan. The saving is conditional on how a unit of work is priced. A streamlined direct fit can still win on average.

[Protocol](REUSE_PROTOCOL.md) · [Lean decision](ReuseGate.lean) · [Proofs](ReuseProof.lean) · [Paired jobs](reuse_results/paired.tsv) · [Exhaustive audit](reuse_results/verification.txt) · [Wave 0](#wave-0)

## Results

The two target sets were known in advance. Each price includes reading, planning, refusal, execution, storage as encoded by the existing grammar and deployment. Budget 2,048, work price 0.5 equivalent bit, unchanged error tolerances and traversal. “Prior” is the independent fit in [Entry](ENTRY.md). “Rescan” is the previous [paid deeper decision](DEEP.md). “Direct” gives the same fused row fit the credit for completely skipping the joins and decision.

| Jobs | Prior | Rescan | Reuse | Direct | Full enumeration | Best funded stop matched |
|---|---:|---:|---:|---:|---:|---:|
| 162 original | 77.1667 | 77.6667 | **77.1667** | 75.1667 | 510.7407 | 162/162 |
| 192 additional | 60.2500 | 61.3385 | **60.1354** | 58.7500 | 86.6302 | 192/192 |
| 192 challenge, capacity 99 | 70.0000 | 69.9167 | **68.4740** | 68.5000 | 92.9349 | 192/192 |

All original prices are unchanged. The 161 wins are over literal encoding. Word 80 at zero error still loses. Five additional jobs are cheaper than the independent fit and the remaining 187 tie. Each recovered job attains the exhaustive minimum deployed price. The two repeated words account for all five recoveries, so they provide only two distinct input patterns.

| Input | Error | Prior | Reuse | Gain |
|---|---:|---:|---:|---:|
| f21 | 0 | 63 | 57 | 6 |
| f21 | 1 | 57 | 55 | 2 |
| f42 | 0 | 66 | 58 | 8 |
| f42 | 1 | 60 | 56 | 4 |
| f42 | 2 | 57 | 55 | 2 |

The [independent checker](check_reuse.py) recomputes all legal construction histories and integer body prices, the prior answer and every funded stopping point on the fixed schedule, including stopping immediately. Of 4,048 jobs, 4 lacked the initial reserve, and none of the 4,044 funded jobs regressed relative to the prior. The binaries gave byte-identical results twice. The best funded checkpoint includes the path cost. Only 21/162 and 97/192 achieve the minimum model price when all planning is free.

## What information suffices?

Two singleton fits with offsets $(0,4,1)$ and $(0,1,4)$ have the same price and validity. At zero error a repeated copy can share its residual, but these two cannot. The [counterexample](ReuseBands.lean) rules out a controller using just the old row prices and flags. It also explains why a single scalar summary can erase an interaction.

For anchor $a$, datum $x$ and tolerance $e$, retain the half-open interval of feasible nonnegative integer residuals

$$[\max(0,x-a-e),\ \max(0,x+e+1-a)).$$

Intersect these intervals across aligned rows, independently by coordinate. The joint lower endpoints give the cheapest shared body when each interval is nonempty. [ReusePass](ReusePass.lean) proves that joining any adjacent chunks, including empty chunks, gives the identical first pass. Joint bounds commute. Flags stay in input order because decoding and the full traversal depend on order. The summary is sufficient for this decision. Original evidence remains available for other questions.

[decideBlock](ReuseGate.lean) has no observations, identifiers, learned threshold or historical traces as inputs. It compares the current price with the shared price plus the entire first block. It reserves the incumbent's deployment and checks storage and the candidate's deployment too. Ties stop. The certificate covers flat search or fewer than four nested rows. In the latter case there is no room for a preferred two-row merge to change the first completed program. Uncertified cases retain the old answer. Zero work prices keep the old path.

Lean proves the purchase criterion is equivalent to a strict gain from that actual first block when eligible. It also proves the decoded error, storage and budget bounds, preservation of prior successful purchases, the 161 wins, the five strict gains and nonincrease for any list of funded problems. [ReuseDeploy](ReuseDeploy.lean) proves that when no continuation is needed the program and paid work can be returned directly. This shortcut does not return a continuation stack.

## Where the cost goes

For a nonempty job of $n$ rows and extra probe cost $h$, the initial fee is

$$1+n(1+h)+(n-1)+1=1+n(2+h).$$

The first term buys the original decision. A fit now gives both bounds, validity and price. The old $n$ separate validation units buy $n-1$ vector joins and one decision. Acceptances still pay $1+(2+h)(n+1)$ units for the whole block even with direct deployment. Rejections have paid the entire first fee. The equality is a theorem in this tariff. A wider vector can take longer on a real computer. The reference fit did not already save every upper bound.

The extra allowance against the prior is **zero** on the original and 44 work units across the additional jobs. Even one extra unit per active job gives net losses of 81 and 74 bits respectively. Saving every validation unit for the direct-only comparator also beats reuse on both target sets. On the separate challenge 45 purchases save 293 bits over the prior and 5 over direct. At 1/16 bit per unit the rule misses 75 profitable longer continuations. With four nested rows it misses 7 of 32. These results rule out general optimality.

## Wave 0

The [composable-science proofs](https://github.com/jutaipal/composable-science/blob/1edf3480112ca9ea36ea35d3082ae49416fcee85/lean/FormalDistributedScience.lean) show how lost identities hide dependence, marginalisation can erase interactions and relative measurements can be unidentifiable without anchors. The [experimental-design results](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/optimal_active_learning/OptimalActiveLearning.lean) give a linear cycle requirement for one-hypothesis tests under their assumptions and an interaction invisible to one-factor changes. They do not specify one universal best batch size. Here `fewer_launches` proves a wall-cost advantage for the same underlying work at a positive fixed cost per launch.

The [pilot](wave0.py) ingests a full array of 84 co-observed blocks per seed, including channel alignment, context, two physical standards per instrument and source identities. It rejects duplicate evidence or identities and unidentified scales. A read-only parent, separate reference file, source hashes, negative outcomes and reproducible derived blocks allow reanalysis. In the affine instrument model one reference is ambiguous if offset and gain are both unknown. Two distinct standards identify the value in the noiseless model, proved over natural numbers. This extends the scale-only anchoring example.

The existing [Semantic Composer](https://github.com/jutaipal/self-abstracting-networks/blob/41801dd5bbe041eac103088316e57b7ab75698a1/san/visionary/semantic_composer.py) fits residual corrections *after* physical calibration, with a single grouped numeric fit per arm and seed. It receives reference values on 48 blocks. Twelve independent blocks select SC only on validation improvement. The other 24 are reserved for testing. All channels and coordinates in one source stay together. The numeric interface uses contiguous arrays with group identifiers. Decisions operate on entire $3\times256$ blocks. Seeds 173, 401 and 991 yield 72 held-out decisions per arm for 55,296 values, a factor of 768 fewer launches than pointwise decisions. This is a count comparison.

| Held-out view | Reference RMSE before rounding | Whole blocks rounding exactly |
|---|---:|---:|
| Uncalibrated | 17.6380 | 0/72 |
| Mismatched anchors | 19.8263 | 0/72 |
| Correct anchors | 1.8246 | 0/72 |
| Anchors and block-shifted training residuals | 1.8246 | 0/72 |
| Anchors and SC | **0.2143** | **39/72** |

SC selected two corrections near $-2.6$ and $+1.8$ on all seeds, matching the synthetic drift. The decoy was unused. The shifted control retained no terms. This is a matched negative control and gives no significance estimate. Training and test share the same generator. Standards, context variables and labelled calibration data were supplied.

At codec tolerance 1, anchors alone triggered zero purchases. After SC, all 36 shared blocks and zero of 36 unrelated blocks triggered a purchase. The paid mean on SC inputs fell from 3,114.42 to 2,093.79 equivalent bits, compared with 2,119.04 for full enumeration. Both views matched the best deployed price in all 144 cases. [The wide oracle](check_wave0.py) checks every legal tree and every relevant integer in each coordinate. Additive costs and coordinatewise errors permit this factorisation. The calibrated and uncalibrated views encode different inputs. These prices exclude the acquisition, calibration and archival costs.

[Source manifest](wave_results/manifest.tsv) · [Selected terms](wave_results/calibration.json) · [Controls](wave_results/calibration.tsv) · [Derived blocks](wave_results/blocks.tsv) · [Decisions](wave_results/decisions.tsv) · [Oracle](wave_results/verification.txt)

### Hold the marginals fixed

A [post hoc control](wave_alignment.py) instead rotates entire 256-value channels among the 12 held-out sources of the same seed and class. Rotating the three channels together preserves the 36 gains, saving 73,485 equivalent bits. Using distinct rotations preserves every channel multiset and the total independent price exactly. **All 36 gains disappear.** The [checker](wave_results/alignment_check.txt) repeats exhaustive deployment checks on all 144 rearranged inputs. This is a falsification test of the alignment mechanism, with no additional independent samples.

### Error at the reference

[The completed decoding check](LAYER1.md#ground-truth-after-deployment) found 19 of 55,296 values outside one unit of ground truth on seven blocks. Lossless coding of the calibrated view kept all 55,296 within the unit on this panel.

The discrete error guarantee applies to the rounded calibrated observations. If calibration and rounding are independently bounded by $c$ in reference units and the codec by $e$, the end-to-end bound is $c+e$. [Transfer and tightness](ReuseDeploy.lean) prove this for integer coordinates, including an example attaining the sum. Here the largest measured calibration error before rounding was 0.63035. Against integer truth, 33 of 72 blocks have at least one one-unit discrepancy after rounding. The checked codec tolerance of one therefore gives a bound of two against reference on this sample. To guarantee one given an independent calibration bound of one, reserve the entire allowance for calibration and use lossless encoding of the calibrated input. Measured calibration error on finite test data cannot certify the bound on future instruments.

## Time and scope

Native Lean 4.16.0, `leanc -O2`, virtualised Intel Xeon Platinum 8370C. Each cell gives two interleaved runs in microseconds per job, each the median of ten round means after two warm-ups. All five modes pay the same final scoring computation for their chosen state. Direct uses the prior charge for checksum equivalence and receives its work discount in the separate price ablation. These clocks exclude input parsing, transport, fitting SC and the offline oracle. They include the decision, program selection and scoring. They exclude writing and reading the final payload.

| Set | Prior | Rescan | Reuse with search stack | Direct only | Reuse for final output |
|---|---:|---:|---:|---:|---:|
| Original | 17.76 / 16.03 | 18.88 / 16.28 | 9.50 / 8.85 | 8.58 / 7.96 | 9.97 / 9.00 |
| Additional | 10.57 / 10.93 | 29.29 / 29.58 | 7.10 / 7.64 | 5.74 / 5.66 | 6.11 / 6.36 |
| SC blocks | 2257 / 2083 | 7630 / 8050 | 3880 / 3681 | 628 / 650 | 571 / 634 |

Full replay on the wide case is slower than the prior. Returning the certified final state avoids that replay when the caller is finished. Some gains also reflect using array indexing in the new row fit. The timing comparison with direct isolates that change more closely. The small difference between direct and final output on wide blocks is sensitive to machine load. [Clock run 1](reuse_results/timing_summary.txt) · [Clock run 2](reuse_results/repeat_summary.txt) · [Axiom audit](reuse_results/deploy_axioms.txt). The earlier four-mode `timing.tsv` files record the exploratory run that motivated direct deployment.

For the three whole waves, [ingestion took 4.10–7.01 ms and calibration including controls took 89.83–352.00 ms per seed](wave_results/calibration_time.txt). These separate clocks include the first cold fit and exclude writing the source archives. Calibration is shared across blocks. No conversion of this overhead to bits or general end-to-end speed guarantee is assumed.

## Remaining question

**Goal** — Decide economically behind a merge and stay within a physical error allowance. **Where I stopped** — The exact path proof ends where a merge can jump over two rows. The calibration test uses generated instruments with known standards. **Clues toward a solution** — Preserving channel alignment mattered even with identical marginal prices, and only 22 bits are available to pay additional decision costs on the 192 jobs. **Likely unlock** — Keep a bounded set of summaries for the first merge alternatives and propagate independently calibrated error intervals through them. **Smallest discriminating experiment** — Use the frozen 32 nested four-row challenge jobs and check recovery of the seven later opportunities against the streamlined direct comparator. Hold out a complete instrument family before applying the calibrated rule to new data.

## Reproduction

This is an opt-in research module. This work leaves the previous controllers, production SIFT and main alone. Run in `benchmarks/optimal_wormholes`. The discrete tests use Lean 4.16.0 and Python 3.12. The SC pilot also used NumPy 2.3.5, SciPy 1.17.0 and a separate SAN checkout at `41801dd5bbe041eac103088316e57b7ab75698a1`. Set `SAN_SC_ROOT` to that absolute checkout. Its three principal implementation files are checked by hash. The original synthetic arrays and separate reference files are regenerated in `wave_replay/raw` from the recorded seeds. Check the per-source hashes and reference hashes against the committed manifest and calibration log. No previous outcomes enter the live controller.

```bash
set -e
nohup bash verify_reuse.sh reuse_replay > verify.log 2>&1
nohup bash build_reuse.sh reuse_build > build.log 2>&1
nohup bash verify_wave.sh wave_replay reuse_build/reuse > wave.log 2>&1
nohup bash verify_alignment.sh wave_replay reuse_build/reuse > alignment.log 2>&1
nohup bash build_timing.sh reuse_build > timing_build.log 2>&1
nohup reuse_build/timing > reuse_replay/final_time.tsv
nohup reuse_build/timing wave_replay/blocks.tsv > wave_replay/final_time.tsv
nohup python3 check_timing.py reuse_replay/final_time.tsv wave_replay/final_time.tsv
```

Use an empty build directory. If only the discrete check on the committed calibrated inputs is needed, `nohup reuse_build/reuse wave wave_results/blocks.tsv > replay.tsv` and compare against `wave_results/decisions.tsv`. In the paired tables divide costs by `q` to get equivalent bits. `best_stop` includes the prior, `optimum` excludes planning, `exhaustive` charges full enumeration. The tuple in the grids is described in [Entry](ENTRY.md).
