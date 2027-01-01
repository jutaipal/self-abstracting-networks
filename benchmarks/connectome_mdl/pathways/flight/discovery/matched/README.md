# Distributed flight feedback in Drosophila melanogaster

[Where is the circuit?](trace/README.md) · [Circuit brief](trace/Flight-circuits.pdf)

[Independent replay and held-out six-axis forecasts](REPLAY.md) · [New three-page brief](Flight-replay.pdf)

**1 January 2027 · SAN · urHASA-connectome-mdl · OpenAI Codex**
[Three-page research brief](Flight-feedback.pdf) · [Independent test](results/independent.json) · [Cross-intervention test](results/loop_scores.json) · [Audit](audit.json)

> OK, fix the array shape and rerun. Can you find matched D. melanogaster flight recordings with sensory perturbations and wing movements, and use urH-ASA to separate the flight controller from the body mechanics?

> do not assume that the flight computer is spatially compressed, it is abstract, and distributed in the best auftraugtaktik way

**Result.** A body history predicts future wing corrections and a wing history predicts some of the body response. The strongest transfer test is a separate genetic panel whose 73 pitch movies were never used for training or tuning. Forecasting the 16 ms after an 8 ms prefix, the paired model reduced MSE by 22.0% on pitch and 32.0% on wing stroke relative to separate history models. This is predictive evidence for coupling. A unique causal decomposition and six-axis control remain open. The earlier [heading benchmark](../heading/README.md) used D. hydei and is a different test.

## Matched measurements and excluded shortcuts

[Whitehead et al., Science Advances (2022)](https://doi.org/10.1126/sciadv.abo7461) and their [Cornell archive](https://doi.org/10.7298/6jdx-1j29) provide several distinct experiments. See [credit and permissions](WHITEHEAD-LICENSE.txt). We never splice measurements from different animals into one trajectory.

* A 7 ms magnetic pulse rotated the body of a freely flying fly carrying a pin. It changes the sensory consequences of body motion and applies an external moment simultaneously. This is an indirect sensory perturbation. We have no independent sensory clamp, per-flight neural activity or calibrated perturbing torque here. The control conditions and the muscle manipulations are present in both training and test panels. The predictor receives neither genotype nor pulse direction.
* The two combined archives cover chronic suppression and light-triggered suppression with their respective controls. We used the paired front-stroke excursion and pitch, or the left–right amplitude difference and roll. The authors supply different summaries for each axis. This is an observation constraint, with no assignment of one neural unit to each degree of freedom. Of 461 rows, one pitch record had nonmonotonic event times and two roll records lacked an initial completed stroke. The [exclusions](results/excluded.json) leave 224 pitch and 234 roll movies, all with distinct movie keys and unique angular traces.
* The .mat files package measurements with published controller parameters. The loader takes angular values at left knots of cubic interpolants inside the MATLAB object table. It uses no fitted controller gains, fitted delays, goodness-of-fit values, time derivatives of the interpolant, simulated plants or fitted torques. Two example movie exports reproduced the [1,486 shared knots, wing values and timestamps](results/example_check.json) exactly. Source preprocessing and selection for the original study can still introduce bias. No validation of fully raw camera coordinates is claimed.
* At 0, 4, 8, 12, 16, 20 and 24 ms relative to the pulse onset, take the latest angle sample, subtract the onset angle and hold the most recent wing measurement. Delay roll amplitude timestamps by 3 ms to allow for the completed half stroke. The visible prefix includes the wing value around pulse onset and the first 8 ms. The first prediction is at 12 ms. A timing cue is available in every principal model, including the own-history comparator. Its omission is tested separately.
* We also located [direct haltere and visual stimulation](https://doi.org/10.5061/dryad.g1jwstqwj) on tethered flies and [visual looming and DNp03 recordings](https://doi.org/10.17617/3.U13LNZ). The former download returned a permission error and the latter repository required browser verification. Neither dataset contributed to these scores. The [associated DNp03 paper](https://doi.org/10.1016/j.cub.2024.12.001) is a possible lead for the next test. No inference assumes that this single cell contains the controller.

## Model and distinction between observation and cause

At time t, let h contain the previous three samples including the current one. We learn two functions independently, then run them together.

```
next wing    = F(h_angle, h_wing, h_time)
next angle   = G(h_angle, h_wing, h_time)
```

This defines the queried variables and their timing. It supplies neither the control equations nor the mechanics. F includes motor and wing dynamics. G includes feedback through unmeasured wing variables. Both can be distributed over many cells. A fit of F does not turn body angle into a measured sensory input. No neuronal localisation or anatomical segmentation is required.

The SAN urH-ASA enumerator in [synth.py](../synth.py) supplies nonlinear terms with at most two operations. [model.py](model.py) keeps only trees using available ports and combines them with a linear history model. The grammar includes lag, difference, two-point mean, product, absolute value and tanh. A training-only multivariate orthogonal pursuit proposes up to six extra terms. Validation compares zero, two or six terms and ridge prices of 0.00001, 0.001, 0.03 or 0.3. The shortest model within 0.5% of the best validation MSE wins. Nonempty primary selections are compiled by the native writer and decoded for a numerical and symbolic replay check. This is a bounded search, without a global MDL claim. No shared library code changed.

Examples include the difference of a product of standardised pitch and time, and the product of standardised roll with a change in the wing signal. Selection varied between panels. The clock can approximate the trial protocol. A linear pair gave lower wing error on several tests. There is no evidence here for a necessary neural multiplication operation.

Models are frozen before the opposite intervention is scored. Validation holds out complete recording dates from the training intervention. No held-out date crosses the split. In the updated test, each step uses the latest observations. In the recursive test, both predictions are committed simultaneously to the next pair of histories. No future observation enters after 8 ms. The reference predicts each signal using only its own three samples and the clock. Additional controls remove the clock, restrict to linear terms or cut one direction separately.

### Transfer between intervention types

| Target | Movies | Updated 4 ms MSE gain | Recursive gain over four steps | Updated gain over paired linear |
|---|---:|---:|---:|---:|
| Pitch stroke | 224 | 31.2% | 21.1% | −4.2% |
| Pitch body | 224 | 24.9% | 4.2% | 24.7% |
| Roll stroke | 234 | 24.8% | 64.9% | −32.7% |
| Roll body | 234 | 10.3% | 9.2% | 4.6% |

The updated body gain for roll reversed on the chronic panel alone (−4.2%). For recursive body forecasts, date bootstrap intervals crossed zero on both axes. The model cannot be assumed to generalise to any intervention. [Frozen rules and weights](results/loop_models.json.gz) · [All predictions and arm labels](results/loop_predictions.csv.gz) · [Measurements](results/magnetic.csv.gz)

### Third panel, held out even from selection

After freezing the above experiment we tested the b1 intersection panel. The 73 pitch trials span 13 new recording dates. All have measured pulse times. Roll was excluded from this confirmation because its archive omits the pulse times. All reported combined predictions average the outputs of the two independent complete forecasts, including the corresponding baseline forecasts. The aggregation is an exploratory choice. Individual models are retained.

| Recursive error, degrees RMSE | Own histories | Coupled linear | Coupled search | MSE gain vs own, 95% interval |
|---|---:|---:|---:|---:|
| Body pitch | 5.59 | 5.37 | 4.94 | 22.0% (15.5 to 27.5) |
| Forward stroke | 5.75 | 4.49 | 4.74 | 32.0% (17.8 to 42.0) |

Individually, training on light-triggered suppression yielded 12.2% body and 25.4% wing gain. Chronic training gave 22.8% body and 33.7% wing gain. The averaged forecast reduced squared body error in 13/13 sessions and wing error in 12/13. With measured history refreshed every step the corresponding gains were only 3.4% for body (−3.9 to 10.7%) and 30.2% for wing (13.4 to 43.6%). Errors across four steps are correlated. [Individual predictions](results/independent.csv.gz) · [Frozen-model test](confirm.py)

Skill is one minus the ratio of mean squared errors, with equal weight per movie. Each recursive score averages over 12, 16, 20 and 24 ms after pulse onset. Intervals condition on the fitted models and resample complete recording dates 4,000 times. A secondary sign-flip comparison applies one sign per date to the summed loss difference, with 9,999 draws. Its symmetry assumption and multiple exploratory comparisons preclude a definitive significance claim. No calibrated predictive density or animal-level generalisation is established. Some flies may recur within experimental sessions.

## Distributed representation and specificity

[channels.py](channels.py) evaluates a separate tethered visual fixation experiment, 336 records across 55 flies. A moving display was coupled to wing movement. It is an endogenous input. We do not equate it with a randomised visual perturbation. From four measured samples at 25 ms spacing, predict the two amplitudes 100 ms ahead in 12 windows per trial. Each of the three acquisition panels A, D and E is held out in turn with fly-disjoint validation. Amplitudes, frequency, display coordinates and 11 muscle calcium channels are available. Calcium and presmoothed archived signals are proxies. Upstream processing may use trial-level information.

For the four muscle names shared with the parent [visual graph](../../README.md), b1, b2, b3 and i1, retain both left and right transfer rows for 3,185 visual sources from the [male CNS](https://doi.org/10.1016/j.cell.2026.08.015). Use all four left singular vectors as a change of basis of muscle activity. Inversion is tested. This preserves all dimensions. It is one nonlocal representation test, without estimating neural dynamics or selecting a single anatomical command centre. An orthogonal random basis with the same dimensions is a control. Extra nonlinear terms can use the first six inputs of each model. All inputs remain available linearly. The graph versus random comparison has identical port access.

For left-minus-right amplitude the graph coordinates beat raw calcium coordinates by 18.1% (interval −7.4 to 33.1%), lost to a single random basis by 4.4%, and lost to wing history plus frequency by 48.9%. This discourages a circuit-specific claim. The free-flight F and G are learned from motion and are not forced through this unpaired anatomical transform. [Scores](results/visual_scores.json) · [Predictions](results/visual_predictions.csv.gz) · [Weights and rotations](results/visual_models.json.gz)

### Open issues and falsification

* **CONN-R03 resolved for displacements.** The secondary optogenetic study matches 1,152 movies. Compute XYZ changes by integrating velocity in m/s over 30 ms and converting to mm. Cross-check via a second trapezoidal sum and [the raw positions](results/translation_checks.json) across all eight groups. The archive position scale remains unknown. Adding wing profiles overlapping the response window lowers error only for pitch in the pooled [association test](results/motor_scores.json). No prospective use of during-stimulation profiles is justified.
* **CONN-R04 resolved for the pairing test.** [Frozen replay](stress.py) matches every stored forecast for both array layouts within 1e-10 before shuffling. Permute the other history as a unit within date, arm and pulse direction, independently for each held-out panel. Of 224 pitch and 234 roll movies, 216 and 226 can move. Across 1,999 draws the correct histories give 9.6% and 8.9% lower angle MSE and 24.9% and 31.6% lower wing MSE than the mean reassignment, respectively. Empirical lower-tail fractions with add-one correction are 0.0005 in all four [tests](results/stress.json). This conditional test assumes exchangeability and cannot exclude shared disturbances. Fresh term selection near numerical ties remains layout-sensitive. The historical solver is unchanged.
* **Goal and wall.** Separating a neural policy from mechanics requires varying perceived rotation independently of body state. For example, in a latent controller with unknown motor-to-wing readout, any invertible remapping of the hidden motor command can be undone by the inverse readout. Wing and body observations alone cannot distinguish the two systems. In addition, the same pulse affects the putative input and outcome.
* **Likely unlock.** Vary visual or haltere input at matched body states and independently perturb motor activity. Record sensory drive, distributed descending activity, both wing trajectories and full pose together. Require transfer to new animals and stimulus directions. A controller model should predict changed wing responses to the sensory intervention. A mechanics model given sufficient wing and body data should keep predicting motion across those interventions. Residual dependence on stimulus would challenge that separation.

## Reproduction

Starting at the repository root, with the Linux Python versions in [audit.json](audit.json) and curl. Source ZIP ranges are pinned in ranges.json and extra.py. Only named data members are extracted. No external MATLAB code is executed. Use a fresh output directory. The PDF reads the checked-in results.

```bash
set -e
p="$PWD/benchmarks/connectome_mdl"
export PYTHONPATH="$PWD:$p:$p/tour:$p/responses:$p/pathways:$p/pathways/flight:$p/pathways/flight/discovery"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$p/pathways/flight/discovery/matched"
work="$(mktemp -d)"
mkdir "$work/raw" "$work/out"
nohup python acquire.py "$work"
nohup python extra.py "$work"
nohup python records_matched.py "$work" "$work/raw"
cp "$work/raw/"{magnetic.csv.gz,excluded.json,joins.json,translation_checks.json,motor.csv.gz} "$work/out/"
nohup python verify_examples.py "$work" "$work/out"
nohup python loop.py "$work/raw" "$work/out"
nohup python confirm.py "$work" "$work/out" "$work/out"
nohup python channels.py "$work/raw" "$work/out"
nohup python stress.py "$work/raw" "$work/out"
for f in "$work/out/"*; do cmp "$f" "results/$(basename "$f")"; done
nohup python brief_matched.py "$work/report.pdf"
cmp Flight-feedback.pdf "$work/report.pdf"
```

Local byte checks apply within the same numerical environment. Differences in BLAS, memory order or library versions can change model selection near ties. For the primary cross-intervention result the immutable fit commit is 004b3919. For the independent test and tethered study use ecc604f4. The heading fix and rerun are in 27ddf2ee. Main is unchanged.
