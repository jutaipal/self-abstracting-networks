# What changed when the graph could edit itself?

**On this retrospective pilot, the blind graph never installed an edit.** A calibrated Red Plenty blend improved forecasts on 9 of 11 series relative to that graph, tying the other two by median relative error. Against a similarly calibrated blend with persistence, the median improvement shrank to 0.20%. None of the three main methods shortened the conditional code relative to the cheapest conventional competitor. No SIFT equation passed the combined evidence screen.

[Design](../FIELD_PLAN.md) · [Initial results](initial.json) · [Post-hoc challenge](CONTROL_PLAN.md) · [Full scores and audit](summary.json) · [Fit and score hashes](blinding.json) · [Numerical packet](review.zip) · [Linux launcher](../README.md)

## Test and interpretation

The [earlier training experiment](https://github.com/jutaipal/self-abstracting-networks/tree/0bba98e02d6df2c205dac132d0d1d875520a0c2a/benchmarks/urhasa/loop) motivates the three nested methods. Extra ordinary training nearly closed the gap there, so it is an important control. The [one-example experiment](https://github.com/jutaipal/self-abstracting-networks/tree/86c66f609dfcb7be48e1aedef946e6b544a97f25/benchmarks/urhasa/compose_one) also suggests challenging the quality of the transferred information. This pilot adapts those operations to small NumPy graphs for continuous series. It does not reproduce the original neural architecture or demonstrate general symbolic grounding.

On the [existing panel](../pilot/NOTES.md), each method forecasts the last fifth of 11 historical series at horizons 1, 6 and 12. Initial weights and training rows match within each EKI condition. The loop spends extra CPU on edits and Red spends extra CPU on the external predictor and its calibration. This comparison matches gradient steps, with no claim of identical elapsed times. The 33 forecasts overlap. Conventional performance means the best test RMSE for that task among persistence, 24-lag ridge and seasonal repetition if applicable. Coding uses the minimum encoded length separately. Each median gain below takes the median over horizons for each series and then across series.

| Condition | Method | RMSE gain | Lower RMSE | Shorter code |
|---|---|---:|---:|---:|
| Blind | Ordinary | −2.92% | 12/33 | 0/33 |
| Blind | SC, H-ASA and urH-ASA | −2.92% | 12/33 | 0/33 |
| Blind | Loop plus Red Plenty | +1.78% | 22/33 | 0/33 |
| Hints | Ordinary | −2.92% | 10/33 | 0/33 |
| Hints | SC, H-ASA and urH-ASA | −2.92% | 10/33 | 0/33 |
| Hints | Loop plus Red Plenty | +0.70% | 22/33 | 0/33 |

* **Where editing stopped.** In the blind condition SC accepted two proposals at the injection stage. The final product guard installed none. Ordinary and loop tied in all 33 cases. With hints there was one installed edit, a loss, and 32 ties. A planted product at seed 10291 did trigger an edit and lower fitting error. This is a wiring check. It gives no estimate of generalisation. The rotated training control beat the conventional reference zero times in either lane.
* **What calibration added.** Blind Red beat the loop 27 times with three ties and three losses. Against a fixed half blend it won 29, tied once and lost three times. The two post-hoc controls hold the calibration algorithm fixed. Red beat shrinkage toward persistence 20/33 times and randomised lag labels 21/33 times. Across sources the paired median improvements were 3.67% over ordinary, 0.20% over shrinkage and 0.68% over shuffled lags. The latter controls weaken the case for a large transfer-specific benefit. One lag shuffle cannot estimate a null distribution.
* **Failure case.** At horizon 12 on gold prices, blind Red's RMSE was 115.7% above the best conventional forecast. Related time series, overlapping horizons, historical exposure, a single initialisation per task and possible calendar effects limit inference. Many of these outcomes are reused from prior exploration. No significance claim is made.
* **Blinding.** Removing all prior titles and redoing the entire fit in a separate cache left every blind plan, fitted record and score row byte-identical. Only three of 33 EKI-on records remained unchanged. This tests the implemented information path. Both conditions share the same catalogue rules and numeric source panel. The training scripts are trusted local code, without an OS sandbox between lanes.

## Verification and provenance

The branch is `sift-science-loop`. Plan `38f4e6306907edb769d6acb3a84143ca95baf870` preceded the first three-way run. Engine and initial results `e7ad95a96e507f8368a96347ba7daefcb741df16` preceded the two new controls. The extended code and advisory tests are at `5fd4c2f179ade31159456c6b7bb766941ff6cace`. All original scores survived the addition of controls. A second run of the extended code reproduced the complete score file byte for byte.

Python 3.12.16, NumPy 2.3.5, two logical CPUs per lane and a single math thread per fit. The final run used 29.5 and 37.0 fit CPU seconds for off and on with peak worker RSS 79.8 MiB. All 66 original SIFT model and residue pairs round-tripped. Graph methods are scored and charged separately. The graph costs are conditional on the shared decoder. The source dictionary, computation and paper search are outside this coding comparison.

The packet contains all plans, seeds, fits, cost logs, title snapshots, controls and per-task scores. SHA-256 `8c657347aebfe5a13a8168da266349ca805659147b7b0a1642420e826803afc3`. The CSV and residue files remain in temporary storage. Public pilot search titles came from the previous offline snapshots without the live 2018 cutoff. No live Crossref, GPU or OpenAI call was used in the replay. The optional adviser was tested with simulated replies on 29 catalogue records and nine diagnostics and never charged an account. See [BUG-SIFT-20270101-01](../../../BUGS.md) for the corrected test fixture and lock lifetime.

Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup python3 -W error::ResourceWarning benchmarks/sift/tests/test_field.py > sift-api-tests.log 2>&1
nohup python3 benchmarks/sift/tests/audit_field.py benchmarks/sift/field_pilot/review.zip > sift-audit.log 2>&1
```

For a numerical replay, populate a private temporary cache with the pinned CSVs and index listed in the packet's `evidence.json`. Extract only the `prior/` and `review/` directories of this packet into a new run directory. Use `SIFT_RUN="$RUN" bash benchmarks/sift/start.sh --offline --cache "$CACHE" --three-way --cpu-only --per-arm 2 --small`. Run the audit with `--cache "$CACHE"` to rederive plans without titles. To repeat the blinding experiment, use a fresh run directory and copy only the CSV files to another cache, omitting the snapshots.

**Goal.** Isolate the value of adding reusable operations during fitting. **Where this stopped.** The four-cell guard and the existing proposal mechanism rarely install an edit, and calibration supplies a competing explanation for the benefit of Red Plenty. **Clues.** A planted interaction passes and a simple shrinkage control closes much of the gap. **Likely unlock.** Freeze a new source panel before inspection, withhold entire source families, vary lag shuffles and initialisations, and compare all methods against matched shrinkage under a CPU ceiling. Report eligibility, translation, installation and out-of-sample improvement separately. Keep the API-scouted panel separately labelled because its selection already incorporates external knowledge.
