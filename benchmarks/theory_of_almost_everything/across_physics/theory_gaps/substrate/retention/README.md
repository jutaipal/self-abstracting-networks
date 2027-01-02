# How much state must a nested predictor keep?

2 January 2027 · [Plan before fitting](PLAN.md) · [Prior closure test](../Nesting.md) · [Lean criterion](Retention.lean) · [Simultaneous minima and counterexample](Minimum.lean) · [All run scores](results/runs.csv)

**For the 10,746 training transitions, a single hierarchy achieves the exact minimum fixed widths of 8, 6 and 4 bits** for the next two-angle state at maximum errors of 50, 100 and 200 milliradians. New pendulum lengths break the strict error bounds. At 50 mrad the nested predictor passed 10,076 of 10,746 test steps and failed at least once in every run.

A transition starts from fresh measurements. The sender predicts a state 100 ms ahead and sends a single identifier. Each parent ID is a deterministic function of its child. The receiver gets only the chosen ID and shared tables. These bit counts describe each level separately, so the fine ID already determines both coarser IDs. They measure fixed-width messages given a trained encoder and decoder. A complete description also pays for sensing, history, code and tables. Recursive simulation from the ID alone remains open.

## What the minimum means

Let a key be the observations available to the sender. For each key and output coordinate, the allowed decoder values form the interval

\[
[\max y-e,\ \min y+e]
\]

over **all** training successors of the key. An empty interval rules out a guarantee even with unlimited bits. A group may share an ID exactly when the intervals intersect on every coordinate. The decoder can then take the largest lower endpoint in each coordinate. For a hierarchy require this test at each level and forbid splitting a child when moving to its parent. These are finite constraints on assignments and measured values.

Any collection of mutually incompatible keys requires at least that many distinct IDs. When the number of witnesses and the size of one feasible nested code round up to the same power of two, the message width is optimal. [Lean](Minimum.lean) proves the simultaneous result for any competing hierarchy with the prescribed edges. For scalar outputs, taking the earliest right endpoint and discarding all intervals it covers gives an independently optimal symbol count. For vectors the search is heuristic and a gap would leave an interval of possible widths.

**Nesting can cost an extra bit.** Take five deterministic successors 0, 3, 6, 7, 13. Tolerance 1 permits four fine IDs by grouping 6 and 7. Tolerance 3 permits two parent IDs, grouping 0, 3, 6 and grouping 7, 13. With only two parents, 6 and 7 must separate because of the two extreme values. Five fine IDs are then necessary, raising the fine width from 2 to 3 bits. Lean checks both constructions and the lower bound. The pendulum happens to permit all three individual width minima simultaneously.

The [11 checked statements](proof.log) include the impossibility of guaranteeing an unseen key from finite data alone. Two laws can agree on every observed key and differ by more than twice the tolerance elsewhere. A sufficient transfer condition is to reserve error r and independently establish that each future coordinate is within r of a training successor using the same ID. We have no such physical bound here. Lean verifies the general implications. [Independent numerical checks](audit.py) validate the measured witnesses, parent maps and assignments. The CSVs and Python execution are outside Lean.

## Measured results

| Target | e (mrad) | Incompatible keys | Constructed IDs | Minimum bits | Test steps within e | Whole test runs within e | Worst error (mrad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Next angle | 50 | 19 | 32 | 5 | 99.15% | 10/18 | 75 |
| Next angle | 100 | 10 | 16 | 4 | 99.98% | 16/18 | 102 |
| Next angle | 200 | 5 | 8 | 3 | 100% | 18/18 | 153 |
| Next and current angles | 50 | 129 | 216 | 8 | 93.77% | 0/18 | 90 |
| Next and current angles | 100 | 40 | 60 | 6 | 97.65% | 0/18 | 135 |
| Next and current angles | 200 | 13 | 16 | 4 | 99.17% | 2/18 | 232 |

All six training bounds held. For example, 129 mutually incompatible keys rule out 7 bits, while 216 labels fit in 8. The exact minimum number of vector symbols could lie anywhere between those counts. The widths certify the finite training set only. The two-angle target is an observable delay state defined as (next angle, current angle), scored by the larger absolute coordinate error. It omits unobserved mechanical variables.

**Where information is lost.** At 50 mrad, direct 8-bit binning of current and preceding angles missed 5,883 steps. The learned code missed 670. An uncompressed predictor with current angle available missed one (50.055 mrad), and constant-speed extrapolation missed 4,700. At 200 mrad unrestricted constant-speed extrapolation missed 11 versus 89 for the 4-bit predictor. Direct coding has the same message budget but fewer inputs and different storage requirements. The raw baselines do not face a bit constraint.

The [post hoc audit](results/audit.json) uses true responses solely to ask whether a better ID existed. At 50 mrad, 667 of the 670 misses had another suitable ID and three were outside every frozen cell. Across all three levels 680 steps missed at least one tolerance, yet only five had no path satisfying all three. This identifies limited margin at the selection step. It does not establish that a causal encoder can choose the right ID. Validation on fresh repeats at familiar lengths was harder, with 506/5,373 fine misses, including 20 above twice the tolerance, a maximum of 189 mrad and 77 with no suitable ID.

## What was learned and what was supplied

- The study uses [Xu et al., TMLR (2026)](https://openreview.net/forum?id=xvQYvYEGhj), [45 measured pendulum runs](https://github.com/EnzeXu/Damped_Pendulum_Dataset/tree/cbf82673641ecd65e902ad5c38a048387649a2a0/cleaned_data) and [recording hashes](inputs.sha256). The PASCO rotary sensor recorded five lengths and three damping configurations with three trials each. Keep every tenth sample starting at zero and round to integer mrad. Use length, current angle and two past angles. Exclude velocity, peak flags, time, damping and run identity. The horizon, delay representation, feature grammar and three tolerances were specified before fitting.
- Train on attempts 1 and 2 at 236, 426 and 607 mm. Hold out attempt 3 for validation. Test all attempts at 330 and 518 mm. Each file contributes 597 overlapping examples. Selection uses entire length folds within training. There was no validation tuning. Test lengths interpolate on one apparatus. No exact full key crosses into test, but ignoring length gives 189 exact history matches and 8,840 within 10 mrad in all lags. Treat the step fractions as descriptive.
- [ExperimentalUrHASA](../../../../../../san/hasa/urhasa/experiment.py) generates 15 causal readings. [Selection](experiment.py) compares 470 regressions containing current angle and up to three additional readings by worst held-length RMSE. The [winner](results/model.json) uses angles at t and t−200 ms, each directly and divided by measured length, plus a constant. [The new solver](codec.py) fits nested cells and chooses one fine ID by minimizing the largest predicted discrepancy relative to tolerance. Training-only exceptions use exact causal keys. The [audit](audit.py) independently replays the fixed terms and all decisions without generating probes on future batches.
- [All 16 raw input subsets](results/bounds.json) give a separate information check. For either target, at least 3, 2 and 2 of the four raw readings are needed for the respective training tolerances if arbitrary lookup is allowed. Current angle alone leaves 495 mrad ambiguity, current and previous angles 71, adding length 10. The fitted encoder can read all four fields. Input subset minima and message minima are distinct optimizations.
- The shared [model file](results/model.json) is 593 bytes. The [angle](results/angle.json) and [delay](results/delay.json) tables are 5,812 and 21,803 JSON bytes, or 2,638 and 9,610 numeric bytes with the 16-bit schema in the code. They include 243 and 789 exceptions. Removing the latter introduces 781 training misses at 50 mrad and changes no test predictions. This is a substantial memorization cost. The experiment does not establish optimal total description length.
- With seeds 872303–872341, circularly shift the future series separately inside each training file and repeat selection. Every shifted set has repeated-key contradictions requiring at least 300 mrad. Uncompressed test RMSE is 10.90 mrad versus 216–341 mrad for the 39 shifted fits. The rank is 1/40. Damping makes circular shifts nonexchangeable, so this is a diagnostic control. See [offsets and models](results/shifted.json), [overlap and null scores](results/controls.json) and [full metrics](results/metrics.csv).

## Reproduction

Use the pinned dataset checkout above. Run from this directory with Lean 4.16.0, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The script checks all hashes, rebuilds the Lean dependency in a temporary directory, compares axiom logs, reselects models, checks both certificates and compares all nine output files byte for byte.

```sh
nohup sh verify.sh /path/to/Damped_Pendulum_Dataset/cleaned_data > replay.log 2>&1
```

**Goal** — Guarantee all levels for unseen settings at fixed total cost. **Where I stopped** — Strict test bounds fail even after exact training certification. **Clues toward a solution** — Most missed histories admit some correct path, and several cells already use all available training tolerance. **Likely unlock** — Fit cells to leave a prediction margin per held-out training length, charging exceptions and any extra bits. **Smallest discriminating experiment** — Freeze both schemes using these data, then compare worst errors and complete runs on a new length with independent repeats. Keep the 45 current recordings as development data for that experiment.

OpenAI Codex (GPT-6) · jutaipal/self-abstracting-networks · rsgl-replicated-graph-injection · CPU only, Intel Xeon Platinum 8370C · [Request archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-retention.md)
