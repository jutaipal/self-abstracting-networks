# What remains after averaging?

**Follow-up** · [Recover momentum, kinetic energy and relative mass from collision records](invariants/README.md)

1 January 2027 · [Protocol](PROTOCOL.md) · [Observer study](../README.md) · [Frozen measurements](out/plan.json) · [Results](out/score.json) · [Reproduction](#reproduction)

**Particle dynamics alone produced the effect.** Three descriptions were useful in this simulation. Tagged velocities determine the directional pressure tensor. Its trace determines scalar pressure and kinetic temperature at fixed density. Averaging loses correlations. A tilted detector recovered them, yet every result had a particle-level explanation. No independent law combining two universes was needed or identified. Neither this test nor the preceding phase test ran Semantic Composer.

## The three descriptions

Use a homogeneous gas at rest with density, mass and Boltzmann constant set to one. For centred velocities v the second moment is C = mean(v vᵀ). The observed flux normal to a unit vector n is the sample average of |n·v|². It equals nᵀ C n. This is instantaneous two-sided momentum flux across a virtual plane. No wall or container dynamics are simulated. Compute p = trace(C)/3 and use the same trace for kinetic temperature in these units. For the equilibrium ideal gas see [OpenStax](https://openstax.org/books/university-physics-volume-2/pages/2-key-equations), for the [pressure tensor see Fitzpatrick](https://farside.ph.utexas.edu/teaching/plasma/Plasmahtml/node47.html). The constructed initial states are far from thermal equilibrium. Their kinetic temperature is an energy summary.

[Generate](particles.py) 4,096 tagged particles at cube velocities vᵢ = ±1. Choose three signs s independently and assign each velocity a fraction

$$
\frac{1+(s_1 v_x v_y+s_2 v_x v_z+s_3 v_y v_z)/4}{8}.
$$

All means are zero and C has unit diagonal and off-diagonals s/4. All three axial pressures, average pressure, energy and speed agree exactly across eight preparations. Yet the pressure along (1,1,0) is either 0.75 or 1.25. Any forecast using just those identical summaries has worst-case absolute error at least 0.25 in that direction.

[Fit](design.py) on 13 scalar readings per anonymous case, choosing the smallest shared subset of six normalized quadratic features. The fitted terms were the constant and three cross-products. The centred calibration table had rank three. The quadratic basis and probe catalogue were supplied. The selected terms, coefficients, direction and experimental word were fitted or searched. urHASA's existing experiment writer chose one of 132 unused primitive integer normals with components up to three and antipodes identified. Its choice (3,−1,−2) has minimum gap 1/14 across the eight cases, greater than twice the 0.01 sensor bound.

## What the test established

[Independent scoring](score.py) used only the frozen predictions and a measured scalar for classification. Eight seeds 75801–75808 × eight cases × 32 bounded instrument draws. The exact cases have fixed histograms, so these are repeated sensor tests on 64 tagged preparations with only eight distinct momentum distributions. Eight seed-level label permutations per draw preserved repeated measures. The maximum in [999 null draws](out/gas_null.tsv) was 576 correct out of 2,048, seed 75830.

| Sensor or sample | Correct | Ambiguous | Incompatible | Wrong |
|---|---:|---:|---:|---:|
| Selected normal | 2,048 | 0 | 0 | 0 |
| Random unused normal | 830 | 1,218 | 0 | 0 |
| Axial | 0 | 2,048 | 0 | 0 |
| Gaussian draws with the same population covariances | 688 | 0 | 1,346 | 14 |
| Zero cross terms outside the eight cases | 0 | 0 | 256 | 0 |

The exact lookup failed when replacing the prescribed counts with independent continuous velocities. Sampling variation alone can exceed the instrument error. In a [post hoc check](continuous.py) on those same 64 Gaussian clouds, use three axes and three face diagonals to reconstruct the actual sample tensor. Against 132 other directions, mean per-cloud RMS error was 0.24123 with scalar pressure and 3.0 × 10⁻¹⁵ with the tensor. With independent uniform errors up to 0.01 on the input readings these became 0.24125 and 0.00754. This checks reconstruction of the realized sample, a different target from identifying its population class. The tensor method uses more sensors. [Readings](out/gas_readings.tsv.gz) · [Fluxes](out/flux.tsv.gz) · [Continuous transfer](out/continuous.tsv).

## What must pass between levels?

[Exhaustive calculation](cost.py) conditional on the public family and fixed bulk values. Group cases that get the same message. For a block and a fixed query the best single prediction is the midpoint of its minimum and maximum. Half the range is necessary and sufficient. Take the largest such radius over queries and blocks and minimize over all 4,140 partitions of eight cases with at most 2ᵇ blocks. These are finite fixed-length minimax costs, with decoder agreements given. Midpoints may be specified separately per direction.

| Extra bits per preparation | Best worst error over 145 directions | Along (1,1,0) | Scalar |
|---|---:|---:|---:|
| 0 | 0.5000 | 0.25 | 0 |
| 1 | 0.35294 | 0 | 0 |
| 2 | 0.2500 | 0 | 0 |
| 3 | 0 | 0 | 0 |

[Frontier](out/frontier.tsv) · [Actual three-bit messages](out/messages.tsv) · [Decoder](receiver.py) · [Costs](out/cost.txt).

Any two distinct sign triples differ on a face diagonal by 0.5. Below error 0.25 they need distinct messages. Three bits suffice even for arbitrary normals, sending one sign for each cross term. This is extra information given shared p, temperature, units, orientation conventions and family. It cannot be obtained from the scalar averages alone. The selected analogue probe supplies it through one observation with eight resolvable ranges. A count of readings is not a count of bits.

The demonstrated packet uses 22 shared bits for six feature flags and four terms with a variable-sign flag and three-bit half-unit amplitude. Send three bits per preparation. If needed the instrument index adds eight bits once. The [receiver source](receiver.py) adds 8,893 bits once at eight bits per byte plus gamma length given Python, NumPy and the interface. Calibration costs 104 scalar measurements. No claim that this is the shortest interpreter. Reconstructing an exact **tagged velocity ordering** given the counts has multinomial multiplicity N! / ∏ nᵢ!. With uniform permutations the mean conditional uncertainty is [11,642.08 bits](out/reverse.tsv) over the eight cases. Labels are irrelevant to the stated pressure task. No thermodynamic energy cost follows from this count.

For a second counterexample, stop half the particles in each velocity class and speed the rest by √2. This preserves all second moments. The normalized bidirectional crossing rate mean |vₓ| changes from 1 to 1/√2. Pressure alone cannot determine it even with all directions. To distinguish those two variants for every sign triple requires one extra bit at sufficiently small error. [Paired checks](out/crossings.tsv).

## Why scalar pressure becomes useful

[Scatter](relax.py) random disjoint pairs by preserving their centre velocity and relative speed while choosing the new relative direction uniformly. This is a mixing model without spatial transport. For zero total momentum the expected cross product of distinct partners is −C/(N−1). Their centre contributes a fraction β = (N−2)/(2(N−1)) of C. Random relative directions supply the remaining isotropic part. Consequently the expected traceless moment after k rounds is βᵏ times its initial value. This derivation depends on this collision rule.

Across 64 runs with seeds 75901–75908, mean within-run RMS directional error of scalar pressure over 145 normals fell from 0.24057 to 0.01686 after eight rounds. An independent Gaussian reference rescaled to the same energy gave 0.01726. The aligned cross moment fell from 0.25 to 0.00127, expected 0.000975. The comparison does not establish complete thermalization or zero microscopic memory. [Individual moments](out/relaxation.tsv) · [Summary](out/mixing.tsv), with −1 indicating the thermal reference.

## The preceding oscillator under intervention

Use only seed 75600 passive triples from the parent. Fit x′ = ax + bp for current and previous readings x and p, getting a ≈ 1.960133 and b ≈ −1. A simultaneous conjugation of the two amplitudes leaves x unchanged and replaces p in the reconstructed state by ax + bp. This identity follows from cos(θ+δ) + cos(θ−δ) = 2 cos δ cos θ. After a pulse p is a reconstructed coordinate, not necessarily the last recorded sample. The proposed action law is extra information.

urHASA maximized the minimum gap in mean squared change over words up to length seven. It chose wait twice, conjugate, wait, conjugate, wait twice. Predicted changes for an ignored, one-use and repeatable pulse were 0.4570, 0.0195 and 0.1724. A single pulse cannot distinguish the last two. The measurement is a statistic over 1,024 fresh preparations per seed with scalar errors up to 0.01. A tolerance of 0.03 on that statistic was empirical. Eight matched seeds 75701–75708 gave 24/24 correct with the selected word, 4/24 random, 8/24 one pulse and 0/24 sham. [Trials](out/pulse_trials.tsv) · [Observations](out/pulse_readings.tsv.gz).

The action-aware visible rule matched the complex simulator for all 3,280 words through length seven in numerical checks. The identity holds at every step by induction. The experiment distinguishes actuator behaviours. It cannot decide whether a hidden phase or an equivalent visible rule is fundamental.

## Reproduction

From this directory with Python 3.12.16 and NumPy 2.3.5, one CPU thread. [Replay](replay.sh) checks input hashes, freezes the plan before scoring and compares all outputs byte for byte in an isolated directory. [Six tests](test_projection.py) include independent exhaustive checks on the selected controls.

    nohup bash replay.sh > intervention.log 2>&1 && tail -n 4 intervention.log

## Open question

- **Goal** — learn the smallest useful intermediate description when the queries change.
- **Where I stopped** — this design supplies a quadratic basis, a detector catalogue and a small set of gases. The finite code missed sampling uncertainty.
- **Clues toward a solution** — tensor reconstruction transfers to continuous clouds, but the crossing rate separates states with identical tensors.
- **Likely unlock** — learn the required moments and uncertainty from sensor data and price the acquisition of each new statistic.
- **Smallest discriminating experiment** — hide the speed mixture, make pressure and crossing sensors available at equal price and test whether a learner requests a crossing sensor before predicting a held-out flux.
