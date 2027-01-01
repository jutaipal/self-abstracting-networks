# Can recorded motion identify the fly’s flight controller?

**1 January 2027** · SAN research branch `urHASA-connectome-mdl` · OpenAI Codex · [Three-page brief](Flight-recordings.pdf) · [Audit and hashes](results/audit.json)

> OK, can you now use urH-ASA to derive the closed-loop flight controller from the connectome and actual flight recordings, without supplying the control equations? Test whether it predicts held-out manoeuvres in all 6 degrees of freedom.

**The short forecast worked in part. Controller identification failed.** With only a 20 ms prefix, the fitted model improved 30 ms point estimates on five of six axes against constant motion. Only four of the six exploratory intervals excluded zero. Accuracy deteriorated over full manoeuvres. Removing the biological prior gave slightly smaller position and orientation errors. These experiments concern motion prediction. They give no evidence that the selected mathematical operations occur in particular neurons.

## What was observed

| Measurement | Use and limitation |
|---|---|
| [FlySuite flight archive](https://github.com/TuragaLab/FlySuite/tree/f2f2f11435c5f9f95ac2a73cad4e0bd84b06d8a7/data) | Measured free-flight centres of mass and quaternions in D. hydei. [Vaxenburg et al.](https://doi.org/10.1038/s41586-025-09029-4) resampled [evasions](https://doi.org/10.1126/science.1248955) and [spontaneous turns](https://doi.org/10.1242/jeb.114280) to 0.2 ms and reflected them. We used the reference records, excluding all reflected copies. There were no per-frame wing, neural or stimulus fields in this HDF5 trajectory group. |
| [Male CNS](https://doi.org/10.1016/j.cell.2026.08.015) and [study supplements](https://github.com/flyconnectome/2025malecns/tree/2cee740c1e6e558df46875d2ca8e46fb0d03d297/supplemental_data) | D. melanogaster. Positive maximum-flow graphs from three input classes to wing motor neurons. The parent [flight study](../README.md) supplies the Virtual Fly Brain IDs. Direction, weights and absence of recurrent edges in the flow subgraphs are modelling choices. This is a projection of the connectome, not a simulation of all synapses. |
| [Wing stimulation experiments](https://doi.org/10.1101/2023.05.31.542897) and [data](https://github.com/samcwhitehead/dorsal_vnc_analysis/tree/f42736bfb2857f2f42fa170b8fe74574ba367bcb) | Separate D. melanogaster tethered recordings. We used 115 accepted rows for six drivers and a control. Three drivers also target other cell types. These are bilateral perturbations and cannot give isolated left and right motor gains. |

[Episode manifest](results/episodes.json) · [Overlap audit](results/overlap.json) · [Folds](results/folds.json) · [Motor and channel map](results/prior.json)

* We verified position and sign-invariant orientation reflections for all 136 pairs. The 136 originals included a cross-labelled overlap between 062 and 209. We found 987 matching windows at a 0.0003 Euclidean tolerance across six consecutive 5 ms displacement and rotation magnitudes in cm and radians. We removed 209. No two retained clips shared an identical six-step displacement magnitude signature at five decimals on the scoring grid.
* The 135 retained records span 26.1488 s of stored samples, 92 evasions and 43 spontaneous turns. Individual identities are absent. Different clips may share a fly. Preprocessing and interpolation upstream of the archive may induce temporal dependence. The check detects near copies at the tested tolerance only.
* Each stratified fivefold split holds out 27 whole clips, uses the next fold of 27 for model selection and trains on the other 81. Every example is scored once out of fold. The transfer tests instead hold out every member of one class and select models on fold zero of the other class. Class labels never enter the predictor. All model centres, scales, features and response alignments come from training data. The velocity fields serve only to check coordinate conventions. We use no archived velocities, targets, future movements or movie lengths as features.

## What was learned

Four consecutive 5 ms translations and rotation vectors in instantaneous body coordinates, plus the latest direction of world vertical in the body, form the history. Each movement is a difference of consecutive poses. The inverse transform composes a new pose. These coordinate operations are supplied and tested for round-trip accuracy. The only observed input to the autonomous test is five poses up to 20 ms. From then on every step consumes its own predicted state. This recurrence represents the motion of the combined fly and environment. No sensory-error controller, muscle law, target trajectory, aerodynamic law or force equation was supplied.

1. [synth.py](synth.py) uses the repository's native urH-ASA writer search to enumerate 540 nonlinear trees with at most two operations. We supplied the grammar of delay, two-sample average, difference, product, absolute value and tanh. A separate weighted, multivariate orthogonal pursuit ranks the trees after linear history, breaking numerical ties by encoded length. Windows are weighted so each training flight has equal total weight.
2. Candidate sizes were 0, 6 and 16 extra terms. Validation favours the smaller count within 0.25% of minimum standardised one-step MSE. A ridge penalty is selected from 1e−7, 1e−5, 0.001, 0.03 and 0.3. The full fits selected 6, 16, 16, 6 and 16 terms and the weakest penalty every time. The decoded writer reproduced the selected expressions symbolically and numerically. Code lengths 106, 296, 279, 102 and 295 bits describe the selected expression programs only. Coefficients, grammar and routing incur additional costs. This was a bounded search with a length tie-break, without a full MDL optimality claim.
3. Four folds retained a product of previous yaw increment and present body-X displacement after standardisation. Three retained a difference of absolute pitch increments. No expression occurred in every fold. Removing products changed the 30 ms errors from 0.793 mm and 16.64° to 0.955 mm and 14.89°. Products helped translation in this comparison and hurt rotation. Kinematic coupling is a possible explanation. Expression selection alone cannot establish a neural multiplier.
4. We clip generated increments at six training standard deviations. The full model triggered clipping once by 30 ms and 63 times over entire forecasts. Long unobserved runs are unstable. All raw fits, codewords, coefficients, scalings, penalties and validation losses for the mixed split are in [increment_models.json.gz](results/increment_models.json.gz). The two class-transfer fits are in [transfer_models.json.gz](results/transfer_models.json.gz). No SAN library API changed.

### Exactly how much did the graph constrain the result?

From the three full flow DAGs, the backward solver propagates normalised outgoing flow fractions to the sinks. We retained left then right b2, b3, i1 and i2. Each sensory block has unit Frobenius norm. The concatenated matrix G has 8 rows and 5,870 columns from 3,185 visual, 1,570 mechanosensory and 1,115 mechanosensory-proprioceptive ports. These are input slots across separate flow problems, potentially overlapping cells. The visual rows agree with the preceding study.

For each driver we used changes in AMP, DEV_1 and DEV_2 on each side from the preceding 100 ms to the first 100 ms of stimulation. We averaged within line, then equally across lines per target, and subtracted the SS01062 control. The 6 × 8 matrix A assigns these changes to the corresponding side and normalises each row. The use of ipsilateral coefficients for bilateral stimulation is an explicit approximation. The six wing measurements and the six motion coordinates are different quantities.

The matrix M = AG supplies relative singular values g. Unmeasured inputs require an encoder, and training fits an output alignment B by predictable response energy. Ridge prices along the six aligned modes are λ/g². For coefficients C the code checks C = E Mᵀ D, reconstructing encoder E and decoder D using the SVD. **Only the gain spectrum constrains the prediction.** Many relabellings and rotations are therefore indistinguishable. This weak prior makes the shuffled-routing test conservative and limits what its failure tells us about fly physiology.

[identify.py](identify.py) gives a constructive non-identification example for this representation. G has rank 8 and A has rank 6. For each six-vector y, take x = M⁺y. For any nonzero n in the kernel of A, x′ = x + G⁺n has the same output and changes motor drive by n. For 64 random six-vectors the two reconstructions agreed with their targets within 4 × 10⁻¹⁴ while motor histories differed by 11.58 in Frobenius norm. These are unrestricted real-valued codes. The example establishes ambiguity in the fitted model, without assuming the alternative codes are physiologically realisable.

## Predictions, controls and uncertainty

**Autonomous 30 ms forecast.** Errors in mm use fixed archive axes. Attitude errors in degrees are components of the shortest rotation from recorded to predicted pose in the recorded body frame. They are not separate Euler angle differences. Constant motion continues the last world displacement and body rotation. Skill equals one minus the ratio of model to comparator mean squared error with one vote per clip. Positive is better. Confidence intervals use 4,000 paired clip bootstrap draws conditional on these predictions. They omit refitting variability, possible shared flies and multiplicity.

| Axis | Model RMSE | Constant RMSE | Skill | 95% interval | Train turns, test evasions | Train evasions, test turns |
|---|---:|---:|---:|---:|---:|---:|
| X | 0.51 | 0.85 | +64.1% | +49.3 to +75.3% | +67.4% | +57.6% |
| Y | 0.39 | 0.85 | +78.4% | +68.1 to +85.7% | +76.4% | +75.8% |
| Z | 0.46 | 0.52 | +19.3% | −10.0 to +39.3% | −9.9% | −4.3% |
| Roll | 9.39 | 13.48 | +51.4% | +13.0 to +69.6% | +62.8% | +31.1% |
| Pitch | 8.01 | 15.62 | +73.7% | +28.9 to +89.9% | +67.8% | +56.1% |
| Yaw | 11.16 | 9.93 | −26.2% | −83.5 to +11.3% | −402.8% | −22.8% |

The 30 ms Euclidean position and geodesic attitude RMSEs were 0.793 mm and 16.64° against constant motion at 1.306 mm and 22.89°. Linear history gave 0.901 mm and 15.56°. Without biological priors the same search reached 0.790 mm and 16.00°. The full model beat that search on only 59/135 position and 56/135 orientation forecasts. Independently shuffling inputs to each motor within each sensory class yielded 0.792 mm and 16.15°. Reassigning all four bilateral motor pairs to the wing profiles and refitting all 24 assignments ranked the anatomical map 22nd by mean six-axis skill, where first is best. The per-axis ranks were 11, 20, 16, 22, 22 and 22. This is a specificity diagnostic, without claiming biological exchangeability.

Illustrative post hoc thresholds of 2 mm or 30° were exceeded in 10/135 cases with the prior, 9/135 without it and 16/135 with constant motion. Full-model 99th percentiles were 2.31 mm and 47.49°. At each clip's end, 30–555 ms after observation with a median of 155 ms, errors grew to 24.33 mm and 83.84° against 24.46 mm and 103.0°. At the end, errors along Y and Z were larger than under constant motion. The models produce point forecasts. No predictive density, calibrated failure detector or animal-level uncertainty was validated.

**Separate one-step task.** Using the latest measured history at every origin, the 4,618 overlapping 5 ms windows gave 84.2%, 94.8%, 92.8%, 45.0%, 40.1% and 26.8% skill in body X, body Y, body Z, roll, pitch and yaw against repeating the last body increment. None of 1,999 random signs applied to the predicted change jointly across each clip matched the observed score on any axis. The corrected exceedance fraction was 0.0005 each. This conditional direction check assumes sign symmetry. It does not rerun selection, prove independent clips or test a neural mechanism. The strong short-term results do not survive on all axes in autonomous runs.

[Increment errors](results/increments.csv.gz) · [Increment summary](results/increment_scores.json) · [Pose errors](results/autonomous.csv.gz) · [Pose summary](results/autonomous.json) · [Trajectories](results/autonomous.npz) · [Transfer errors](results/transfers.csv.gz) · [Transfer ranks](results/transfer.json) · [Counterexample](results/identification.json)

The NPZ trajectory keys join the integer flight ID to full, constant, unguided, linear or shuffled. Each row stores predicted XYZ in cm and a quaternion in xyzw order from 25 ms onward at 5 ms intervals. The CSV files contain squared component errors, with the all horizon averaging within flight first. In autonomous.json, each method's gain is full versus that method. In transfer.json, each method's skill is relative to constant. The second evaluation independently reproduces the first 30 ms errors. The archive audit checks saved poses against the scores with a trace-based orientation distance.

## What remains open

* **Disproved for this representation.** The anatomical pairing was expected to outperform scrambled pairings and provide a six-axis gain. It failed both criteria. More pose-only examples cannot remove the explicit null space while the input and output maps stay unconstrained.
* **Deferred goal.** Identify stimulus-to-neuron-to-wing feedback separately from body mechanics. The wall is absent aligned measurements and independent perturbations. The surviving short-lag terms and strong transfer in X, Y, roll and pitch are clues for candidate predictors. They cannot locate a controller in a circuit.
* **Decisive next experiment.** Match initial pose histories and vary visual looming direction or an independently imposed rotation. Record synchronised stimulus, descending or motor activity, wing phase and pose in the same species with individual IDs. Compare held-out animal and perturbation predictions of neural responses, wing motion and then pose. The current pose-only model must give identical responses to identical histories. A successful controller must predict the different responses and survive targeted disruption of the proposed pathway.
* **Additional evaluator.** CONN-R02 in the repository bug log concerns an optional heading-relative rolling forecast. After approval, the updated [heading test](heading/README.md) ran twice with identical results. Primary results above use independent evaluators.

## Reproduction

The research commits are 03af9143 (inputs), 86acb14f (search and identifiability), 733f5a52 (pose replay) and b4943fdc (class transfer). The paired report adds integrity checks and tail metrics. Random seeds 270501–270506 cover partition, route shuffle, ambiguity example, signs, axis intervals and paired errors in that order. The audit lists exact Python dependencies. Use Linux with a C compiler, HDF5 shared library and Liberation Sans. Source downloads are verified by SHA-256. Use the repository root with the parent flight results present.

```bash
set -e
export PYTHONPATH="$PWD:$PWD/benchmarks/connectome_mdl:$PWD/benchmarks/connectome_mdl/tour:$PWD/benchmarks/connectome_mdl/responses:$PWD/benchmarks/connectome_mdl/pathways:$PWD/benchmarks/connectome_mdl/pathways/flight"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd benchmarks/connectome_mdl/pathways/flight/discovery
work="$(mktemp -d)"
mkdir "$work/out"
nohup python ../../adult_data.py "$work/adult"
nohup python fetch.py "$work/motion"
nohup gcc -O3 -fPIC -shared ../../dag.c -o dag.so
nohup python inputs.py "$work" "$work/out"
nohup python identify.py "$work/out"
nohup python splits.py "$work/out"
for tool in increments replay transfer audit
do
    nohup python "$tool.py" "$work" "$work/out"
done
diff -qr results "$work/out"
nohup python brief.py "$work/report.pdf" "$work/motion"
cmp Flight-recordings.pdf "$work/report.pdf"
```

The brief reads the frozen results. Byte checks apply to the same environment. Other numerical libraries may produce small floating-point differences or alternate SVD signs. Neither these data nor the fitted model establish end-to-end biological input-output equivalence.

[Matched flight follow-up](matched/README.md) uses separate D. melanogaster recordings of simultaneous wing and body movements, with independent transfer to a third experimental panel. Do not pool these outcomes with the earlier D. hydei task.
