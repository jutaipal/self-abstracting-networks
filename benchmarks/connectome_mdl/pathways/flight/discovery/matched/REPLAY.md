# How much of a turn can we predict from visual input?

1 January 2027 · urHASA-connectome-mdl · OpenAI Codex · [Research brief](Flight-replay.pdf) · [Audit](audit.json)

> OK, fix both and rerun. Can you find recordings where visual or haltere input is perturbed independently of body motion, and use urH-ASA to derive the distributed flight controller and test it on held-out manoeuvres in all 6 DOF?

**Finding.** We recovered a small predictive correction to attempted yaw in independent replay. We tested all six body coordinates in a different free-flight experiment. No sensory-to-six-axis model has passed. The experiments were kept separate. No anatomical concentration, segmentation, prescribed feedback gains or controller equations entered the fits.

## What the recordings identify

* [Brembs and Heisenberg, Learn. Mem. (2000)](https://pubmed.ncbi.nlm.nih.gov/10753977/) describe the yoked paradigm. [Brembs’s raw archive](https://github.com/brembs/DFS_reproduction/tree/ea5ce88c2bdc3c38c726edc171b44fcc573ec8ba) has paired 1997 experiments. A tethered donor turned the arena through its torque. In designated training periods a second tethered fly saw a replay independent of its own yaw torque. Pattern and heat covaried. We used these eight two-minute periods only, 576,000 samples from 30 recipients at 20 Hz. No donor torque was used as a response or predictor.
* [Whitehead et al., Sci. Adv. (2022)](https://doi.org/10.1126/sciadv.abo7461) and the [Cornell archive](https://doi.org/10.7298/6jdx-1j29) supply three-dimensional free-flight trajectories during motor perturbation. [Source credit](WHITEHEAD-LICENSE.txt). These are motor activation and silencing trials. A separate magnetic-pulse series perturbs mechanics and sensory consequences together.
* [Rauscher and Fox (2024)](https://doi.org/10.5061/dryad.g1jwstqwj) directly perturb halteres in tethered flies. Download access was restricted during this search. No haltere trial was fitted. The [related study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338569/) documents the available responses. The [D. hydei benchmark](../README.md) is a separate species and does not supply the missing paired input.

## Replay analysis

[Decoder and first pass](replay.py) follow TLEARN-E.PAS. Each little-endian record carries two 1,201-element arrays. Index zero is unused. ReplayMode uses saved positions and acquires new torque. The code has a boundary repair function. Across replay periods 95.05% of stored positions and 0.14% of torque samples match the donor exactly. We use the recipient file for both signals. We reconstruct intended heat exposure from 4,096 angular bins, sector boundaries and the per-fly HEAT sign. The maximum absolute difference from the authors’ performance indices is 0.00617. The heat variable is a proxy for the commanded condition. There is no measurement of actual retinal motion, heat flux, or head orientation.

All 240 period traces are distinct. Connect two pairs if they share either recording date, then hold out one connected component, use the next for validation and train on the remainder. The five components have 12, 6, 5, 3 and 4 recipient flies. Repeated windows from a fly never cross a fold. At 20 Hz, use four samples at indices 4–7 of each second, plus position at 3 for the first wrapped increment. Predict the average torque at 8–10 in recorder counts. The full input includes torque, heat, signed rotation and sine and cosine of twice the angle, reflecting the twofold display symmetry. Sampling at one window per second is a design choice. No data-derived temporal filter was run across split boundaries.

The [adapter](model.py) uses the SAN urH-ASA search and writer in [synth.py](../synth.py). We supplied the measured channels, discrete history, available operations and validation rule. Every raw lag is linearly accessible. The nonlinear search includes up to two operations per expression from lag, difference, two-sample mean, absolute value, tanh and multiplication. It ranks residual directions after projecting out linear histories. Select 0, 2 or up to 6 terms and one of four ridge penalties on validation, preferring fewer terms within 0.5% of the best loss. Selected nonlinear programs are encoded, decoded and numerically checked. This limited search does not establish a globally minimal program or infer hardware.

**First pass** [scores](results/replay.json) · [models](results/replay_models.json.gz) · [forecasts](results/replay_predictions.csv.gz). The single joint model lost 6.48% in MSE against the torque and heat baseline, even though it beat synchronized within-period circular shifts of both sensory streams by 2.93% (999 draws, lower-tail fraction 0.001). Shifts preserve serial structure under a circular stationarity assumption. A model can depend on a real signal and still be worse than the simpler predictor.

**Exploratory alternative** [source](correction.py) · [scores](results/branch.json) · [models](results/branch_models.json.gz) · [corrections 1](results/branch_part1.csv.gz) · [corrections 2](results/branch_part2.csv.gz). After the first result, we chose an additive decomposition. With the original torque and heat model B frozen, fit a second model R to training residuals using only the four most recent signed scene increments d. Predict B + R(d). The architecture was supplied, the terms and coefficients were selected from recordings. Four of five selected a saturation and one stayed linear. Two independently trained folds retained tanh of the two-sample mean and a first difference of squared standardized increments in addition to all four linear lags. The selected time scales and forms vary across folds. No term is established as necessary biology.

The residual branch reduced first-window MSE by 1.34% against B. A purely linear visual correction saved 0.31%. Mirroring scene increments while preserving sector heat raised error, with the original direction saving 5.80% against its mirror. The advantage over B was 13.9% in 193 fast, inferred heat-off windows. This prompted a separate sample check.

**Frozen check** [source](late.py) · [scores](results/late.json) · [forecasts](results/late_predictions.csv.gz). Score indices 16–18 from samples 12–15 and the first position at 11 in each second. The two input and outcome windows are disjoint within a second. Animals and sessions recur between the two analyses. Each animal is still held out of its own training and validation. The heat-off subgroup requires 11 consecutive inferred heat-off samples through the last outcome. This is a retrospective stimulus subgroup. A fast turn requires a display step of at least 10° in 50 ms. The stricter subgroup requires exact donor positions throughout samples 11–18 and peak steps below 90°. Neither criterion uses future torque.

| Subset | Windows | MSE saved vs B | Conditional 95% interval | Groups improved |
|---|---:|---:|---:|---:|
| All | 28,800 | 1.61% | 0.41 to 2.24% | 4/5 |
| Heat off | 25,185 | 1.84% | 0.72 to 2.57% | 5/5 |
| Fast and heat off | 187 | 14.83% | −33.64 to 24.06% | 3/5 |
| Also passes trace check | 147 | 18.85% | −9.63 to 27.12% | 4/5 |

All-window MSE was 1.28% below the linear visual correction and 6.09% below the mirrored correction. Uncertainty uses 4,000 cluster bootstraps of the five connected blocks with fixed models. The alternative block sign test gave a one-sided fraction of 0.0655 overall. Few blocks, overlapping training sets, temporal dependence, model development after inspection and multiple subgroup comparisons restrict inference. The subgroup effect needs new animals. The first pass also reports recipient-date sensitivity summaries. They do not account for all donor-date connections.

## Six-coordinate transfer

[Code](six.py) · [metrics](results/six.json) · [models](results/six_models.json.gz) · [held-out endpoints](results/six_predictions.csv.gz). Each movie supplies a 3 × 6 prefix of displacements over 0–4, 4–8 and 8–12 ms. Forecast total changes from 12 ms to each of 18, 24 and 30 ms jointly. Use integrated velocity for XYZ changes, wrap angle differences in degrees and check that prefix plus future reproduces the corrected 30 ms displacement. Pitch, roll, yaw are reordered to roll, pitch, yaw from the source plotting code. World X and Y are lab axes. No during-stimulation wing profiles, fitted controller parameters or future observations enter the input. Archived processing can smooth across the forecast boundary. The secondary gap model stops inputs at 8 ms, still forecasting from 12 ms.

The 1,152 distinct prefixes cover 23 source/experiment sessions. Each intervention is held out in turn, with validation on whole training-side sessions. Animal-level identity across all movies cannot be assured. A constant-rate comparator extends the final four-millisecond increment. Both joint fits chose the linear model. At 18 ms ahead, each row gives RMSE in the indicated unit and percentage MSE saved by the joint model against constant rates. Intervals resample sessions.

| Coordinate | Constant rate | Joint | Single axis | MSE saved | 95% interval |
|---|---:|---:|---:|---:|---:|
| X mm | 0.550 | 0.522 | 0.307 | 10.0% | −36.5 to 41.1% |
| Y mm | 0.568 | 0.497 | 0.240 | 23.4% | −22.7 to 51.8% |
| Z mm | 0.357 | 0.311 | 0.168 | 24.1% | −3.2 to 47.2% |
| Roll ° | 15.82 | 15.01 | 14.70 | 9.9% | −4.9 to 28.9% |
| Pitch ° | 20.75 | 24.27 | 28.04 | −36.8% | −77.0 to −21.4% |
| Yaw ° | 14.89 | 17.05 | 17.44 | −31.2% | −41.5 to −20.4% |

The translation advantage reverses when silencing is held out. Pitch and yaw fail in both directions. The 4 ms gap sensitivity drops roll below constant rate as well. There is no transferable six-axis win.

## What remains unidentified

**Goal.** Recover a distributed feedback policy and a separately testable mechanical response. **Where we stopped.** The open-loop sensory replay has only yaw torque. The free-flight study lacks the independently varied sensory input. A sensory transfer to all six axes is unobserved. **Clue.** The [adult graph](../../README.md) yields a 12 × 3,185 linear transfer W with rank 12. For any scalar projection q of the 12 outputs, adding any source pattern in the null space of qᵀW preserves the readout. Even observing all 12 would leave a 3,173-dimensional kernel under this unrestricted linear model. The [numerical witness](results/ambiguity.json) uses an illustrative fixed q and two distinct dense source patterns. Their twelve motor responses differ, but their projections reproduce the same joint predictions to within 2.3 × 10⁻¹³. This tests ambiguity under the assumed map. The model has no measured neuronal source activities or physiological readout weights. **Likely unlock.** Pair independently commanded visual or haltere perturbations with measured wing, motor and six-axis responses in individual manoeuvres. Cross sensory interventions with a separate motor intervention. Require controller predictions on held-out stimuli and mechanics predictions invariant across sensory conditions at matched motor state. Keep every source eligible regardless of anatomical distance.

## Reproduction

Start with the environment, raw Cornell data and output directory in [README](README.md#reproduction). The original loop and magnetic control are independent of the following extension. Use a clean temporary directory. The file split keeps two smaller correction tables in git.

```bash
set -e
rev=ea5ce88c2bdc3c38c726edc171b44fcc573ec8ba
nohup curl -fsSL "https://codeload.github.com/brembs/DFS_reproduction/zip/$rev" -o "$work/dfs.zip"
echo "9b1fc6a02cb919b2389ce9bb2e53634c89636ceb53fad98979d5c3f6f92b60a6  $work/dfs.zip" | sha256sum -c -
nohup unzip -q "$work/dfs.zip" -d "$work"
dfs="$work/DFS_reproduction-$rev/data"
nohup python six.py "$work/dat" "$work/out"
nohup python replay.py "$dfs" "$work/out"
nohup python correction.py "$dfs" "$work/out"
nohup python pack_residuals.py "$work/out"
nohup python late.py "$dfs" "$work/out"
for f in results/{late*,six*,branch*,replay*,ambiguity.json}; do cmp "$f" "$work/out/$(basename "$f")"; done
nohup python brief_replay.py "$work/replay.pdf"
cmp Flight-replay.pdf "$work/replay.pdf"
```

All new scores, predictions and model files were regenerated byte-for-byte in the recorded environment. PDF hash prefix uses SHA-256 of replay, branch, late, six and ambiguity JSON bytes concatenated in that order. No external software from the historical archive was executed.
