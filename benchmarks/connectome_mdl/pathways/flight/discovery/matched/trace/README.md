# Where does the fly steer?

1 January 2027 · SAN · urHASA-connectome-mdl · OpenAI Codex · [Research brief](Flight-circuits.pdf) · [Data and digest manifest](audit.json)

> OK, can you use urH-ASA to derive the minimum set of perturbations and recordings needed to distinguish the alternative distributed flight controllers and identify all 6 DOF? Test first by hiding known observations.

> but have you now detached from connectome? where is the circuit is the mission

**Finding.** The wiring suggests two anatomically distinguishable branches. There is experimental evidence for a DNa10 contribution to descent. A DNp26 contribution to lateral control is a testable hypothesis. We have not located every operation of the flight controller. The four-path experiment, six-coordinate experiment and earlier arbitrary yaw witnesses describe different inverse problems.

## Anatomical search and hidden checks

We streamed 151,871,794 weighted connections in the [male CNS v0.9 release](https://github.com/flyconnectome/2025malecns/blob/2cee740c1e6e558df46875d2ca8e46fb0d03d297/README_RELEASE_BUCKET.md) from [Berg et al.](https://doi.org/10.1016/j.cell.2026.08.015). We retained 6,268,510 rows incident on the 1,314 descending cells or entering the twelve selected wing motor cells. The direct contact analysis uses raw counts. No distance, neighbourhood, or maximum-flow assumption is used. The selected visual and motor types and the direct-path restriction are priors. Interneurons, recurrent loops, electrical coupling and signs can change the functional result.

Start at LPT27 and LPT49 in the optic lobes. These cells were selected from [Erickson et al.](https://doi.org/10.1016/j.cub.2026.10.049), who established DNa10's role in descent. Withhold all motor contacts from selection. Rank descending neurons by the smaller of their two input totals. The two DNa10 cells rank first and second. They independently have the two highest descending contact counts to i2. Their total of 669 was attained by one of 862,641 pairs. This is a retrospective recovery of a literature-informed target. It is not a discovery p-value. Reversing the mask recovers both cells. The opposite-side identity checks in [robustness.json](results/robustness.json) also recover both DNa10 and DNp26 from LPT49 input alone but only one of two from LPT27 in each direction.

| Soma | Male CNS ID | LPT27 in | LPT49 in | b3 out L/R | i1 out L/R | i2 out L/R |
|---|---:|---:|---:|---:|---:|---:|
| DNa10 L | 523329 | 96 | 118 | 40/47 | 33/32 | 162/175 |
| DNa10 R | 10379 | 122 | 119 | 51/51 | 36/42 | 173/159 |
| DNp26 L | 10562 | 91 | 11 | 0/19 | 0/56 | 0/0 |
| DNp26 R | 515575 | 117 | 4 | 9/0 | 49/0 | 0/0 |

The smaller of total input from the two named types and total output to the twelve motor cells reaches 20 in these four cells, 5 in ten cells and 1 in 23 cells. LPT27 IDs L/R are 557838/11117 and LPT49 are 11299/11609. The separate [FAFB and MANC preparations](https://doi.org/10.22002/j5ncb-76c22) give 170 and 150 contacts from LPT27 and LPT49 to DNa10, and 215, 150 and 795 from DNa10 to b3, i1 and i2. Type annotations are cross-matched. Numeric IDs were never transferred between specimens. The strongest inputs to DNa10 include other visual types, including LLPC3. Absence of direct contacts in the table cannot exclude indirect control.

[Full survey](results/survey.csv) · [Other visual partners](results/visual_partners.csv) · [Motor laterality](results/laterality.csv) · [Cross-preparation counts](results/replication.json)

## Neural activity and motion

We processed the Caltech CSVs and read the [stimulus definitions](https://github.com/annieerickson/fly-altitude-circuit/tree/3a7bf128ee1b736455a156fa9461cf32b241fc67/figures). Our summary uses plateaus within 0.19 V for 2.5–3.5 s, excluding low flight signal (<0.14) from 0.5 s before to 1 s after and air puffs (>2) starting an extra second earlier. Average fluorescence during the plateau minus 0.5 s baseline, average LPT27 ROIs and weight each fly mean equally within a condition. We kept 2,002 of 3,324 events. LPT27 downward responses include just two flies. The vertical, pitch and yaw protocols differ in date, speed and visual presentation. Inputs and outputs come from different animals. Comparisons of condition profiles cannot establish synaptic causality, time delay or single-trial prediction.

Exhaust all 20 triples of shared visual conditions. For the affine response on the two recorded input means, at least three distinct conditions are needed to identify the offset and two slopes. Down, up and left yaw maximise the absolute determinant. This is a calibration choice using all presynaptic profiles. Hold out DNa10 and wing responses to pitch up, pitch down and right yaw. Partition DNa10 dates in chronological round-robin within protocol into three folds. Always test other dates and conditions. The raw synapse-weighted input uses 218 and 237 contacts followed by learned affine calibration. The [urH-ASA adapter](../model.py) selects expressions with disjoint date validation, using individual fly means on the three training conditions. Each of its three fits chose linear terms. Only three distinct inputs were available during fitting, which severely restricts nonlinear identification.

| Model | Neural RMSE, ΔF/F | Wing sum RMSE, archive units |
|---|---:|---:|
| Intercept | 0.707 | 7.795 |
| LPT27 only | 0.205 | 4.827 |
| LPT49 only | 0.180 | 5.648 |
| Two free slopes | 0.176 | 5.565 |
| Synapse-weighted | 0.166 | 5.458 |
| urH-ASA | 0.200 | 5.603 |

The unweighted two-slope fit beat most of the 720 common whole-profile permutations. Fractions as good were 2/720 for neural activity and 6/720 for wing sums. This is a diagnostic conditional on the chosen triple. It does not recalibrate the panel after permutation. A presynaptic cohort is reused across folds. There are three novel conditions, not nine independent experiments. The predicted sign of rightward yaw is wrong in the count model for both outcomes. DNp26 remains an untested explanation.

The free-flight check requires at least 200 ms before and 1 s after, ground speed and absolute vertical speed ≤2 m/s and available endpoints. The day-balanced light versus sham contrast was −9.73 and −8.96 cm on the two DNa10 days and −1.71 and −2.34 cm on empty-vector days. Difference −7.32 cm at 1 s across 988 eligible trajectories. The analogous pre-event contrast was +0.14 cm over 200 ms. Only four dates and unknown recurring animals limit inference. This repeats an established effect, separately from imaging.

[Recording means](results/fly_means.csv) · [Held-out predictions](results/blind.csv) · [Selection and permutations](results/hidden.json) · [Flight measurements](results/flight.json)

## A circuit intervention that can fail

Let A map left and right LPT27 and LPT49 to the four named DNs. Let B map those DNs to both b3, i1 and i2 pairs. Each entry is a contact count divided by total measured inputs at its destination. The candidate family is y = B diag(g) A x with four unknown gains. One command x and one measured output j give the row B[j,:] multiplied elementwise by A x. We use six drive options (four unilateral, two bilateral) and six scalar motor readouts. Equal input amplitudes are a convention. We normalise each of the four gain columns across the 36 possible readings before comparing smallest singular values. This affects stability rankings, not rank.

* **Minimum with known baseline.** Four independent scalar contrasts are necessary. Exhaustive rank tests reject all smaller panels. Left and right LPT27 separately with both b3 outputs achieve rank four. Among 225 two-by-two designs, 56 have full rank. A single bilateral LPT27 drive with bilateral i1 and i2 also suffices under the model. No single motor readout works across the full drive menu. Add a matched sham for unknown offsets.
* **Preferred test.** Stimulate the two LPT27 sides separately while recording left and right i1 and i2. Also measure DNa10 and DNp26 if feasible. Suppress each DN family separately and jointly during matched input. Persistent i2 responses with DNa10 suppressed or loss of the entire crossed i1 response with DNp26 intact would challenge a simple assignment. Include an LPT49 drive as an independent check. Estimate uncertainty across animals and test a different direction on new flies. A motor response need not follow the contact sign.
* **Simulation only.** Across three seeds and 1,536 hidden Gaussian gain vectors, 1% additive RMS noise gives 2.51% relative error on unmeasured entries for the two-by-two design and 0.63% for two-by-four. In a separate simulation adding independent multiplicative errors with log SD 0.10 raises those to 15.7% and 10.1%. Four gains are an assumption. Rank is not proof that four cells suffice.
* **Native urH-ASA check.** The public NoisyLanguage planner considered four binary response rules consistent with the neither and both conditions. Each single-family measurement reduces four possibilities to two and then one. This verifies the need for both single-family tests under this binary model. Thresholded contact examples are structural surrogates. A separate seven-family screen failed to separate all classes with simple binary motor thresholds of 5, 10, 20 or 30. The continuous rank calculations use explicit linear algebra, independently of the discrete planner.
* **Original two yaw witnesses.** For precisely the earlier hypothetical activity vectors with calibrated gain, tp1 left maximises separation. With free common scaling, b1 left and tp1 left maximise the spread of log response ratios. Their guaranteed relative-error tolerance is only 0.44%. At 0.5% no pair works, even the full panel cannot help under worst-case channel error. These vectors were mathematical counterexamples. Their muscle labels do not locate a biological controller.

[Wiring matrices and panels](results/interventions.json) · [Misspecification](results/robustness.json) · [Witnesses](results/witness.json)

## Identifying six degrees of freedom

**Goal.** A measured local map from six sensory perturbation directions to six body responses plus a separate test of motor mediation. **Where we stopped.** The paired circuit recordings lack full pose. Six independent descending output patterns need not yield six independent forces or moments. Free-flight lateral, roll and yaw effects cannot be inferred from a motor projection rank.

* For a local instantaneous affine map, six independent input contrasts plus a common baseline determine the six columns if every output is measured. Omit any one direction and the corresponding response column can change freely. The executable test constructs all six ambiguities. This is a rank requirement, not a count of animals or a guarantee for recurrent dynamics. Use matched forward, lateral, vertical and rotational cues at controlled visual depth. Measure actual retinal motion and haltere drive. Use independent temporal excitation spanning the lags of interest. Include opposite directions and held-out mixtures.
* For separating controller C and mechanics P, the product PC alone is invariant under an invertible hidden basis change. Measure the intermediate motor and wing states. An unconstrained linear plant on r independent command modes requires r independent motor contrasts for its full matrix. If r is 12, six alone leave a null space. Calibrating the plant in isolation requires blocking or measuring feedback over the interval. Closed-loop inference requires exogenous interventions, adequate instrument rank and checked dynamics.
* Among 924 six-site panels of nonzero direct profiles, the largest minimum singular value selects DNa10 R, DNa15 L, DNb01 L, DNg02 R, DNp03 L and DNp26 R. DNg02 is a population. Pruning small counts flips the DNg02 side. The other five choices persist. Compare each panel with its mirror. Measure the actual 6 × 6 transfer matrix across animals and compare its weakest direction with sham variability. A deficient instantaneous rank still allows control over time.
* **Real hidden six-axis check.** Use [Whitehead et al.](https://doi.org/10.1126/sciadv.abo7461) 1,152 movies in 23 sessions and withhold alternate b1 driver SS04528. Predict its 30 ms activation and silencing contrasts from MB258C, both relative to SS01062. Remove initial translational velocity × 30 ms and average per session. Pitch predictions +31.6° and −23.1° compare with +40.8° and −26.9°. Both yaw errors exceed a zero-effect prediction. Eight of twelve errors improve. Shared controls, two drivers and group means limit this transfer check. [All outcomes](results/motor_test.json). No claim of six-axis recovery.

## Reproduce

Run from the repository root with the numerical environment of the [parent audit](../audit.json). Allow about 1.6 GB for external inputs. The raw sources are pinned by checksum. The extra raw export direct.csv is a filtered record of the first six candidate families from the interrupted exploratory adapter. The definitive matrix for every descending neuron is survey.csv. All 23 outputs were checked byte-for-byte after the initial extraction and a second pass through downstream analyses. The PDF was checked visually and by byte comparison.

```bash
set -e
p="$PWD/benchmarks/connectome_mdl"
f="$p/pathways/flight"
m="$f/discovery/matched"
export PYTHONPATH="$PWD:$p:$p/tour:$p/responses:$p/pathways:$f:$f/discovery:$m"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$m/trace"
raw="$(mktemp -d)"
o="$(mktemp -d)"
nohup python acquire.py "$raw"
nohup python extract.py "$raw"
cp "$raw/scan.json" "$o/"
for job in measures hidden network interventions six_sites; do
  nohup python "$job.py" "$raw" "$o"
done
nohup python robustness.py "$o"
for f in "$o/"*; do cmp "$f" "results/$(basename "$f")"; done
nohup python brief.py "$raw/brief.pdf"
cmp Flight-circuits.pdf "$raw/brief.pdf"
```

### Update on 2 January 2027

The approved CONN-R05 and CONN-R06 corrections are in design.py and check.py. Original drafts remain in drafts/. With the environment above, run `nohup python check.py "$raw" "$o"` on the original 23 files, then `nohup python design.py "$raw" "$o"`. All 23 original digests match. The four column totals are 203, 223, 125 and 127. All 13 populated cells agree with a fresh pivot of the source rows. The additional design exports repeat byte for byte. The primary six-family training panels require two or three fixed queries and two adaptive queries. An independent minimax enumeration and every within-panel path agree. Opposite-side transfer can fail and one wide-bin panel cannot distinguish all families. These are supplied anatomical classes, distinct from physical axes.
