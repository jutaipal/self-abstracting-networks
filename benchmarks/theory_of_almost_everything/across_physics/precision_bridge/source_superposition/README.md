# What changes when the gravitational source can be in superposition?

[Reverse search from the graph](graph_origin/README.md) derives the phase invariant from local actions and measures how much compression is shared across tasks.

1 January 2027 · [Protocol](PROTOCOL.md) · [Phase search](out/law.json) · [Laboratory checks](out/observations.tsv) · [Conditional channel proof](CHANNEL.md) · [Experiment](out/experiment.tsv) · [Replay](#replay)

**A weak-field action transferred across simulations, but the single-source data leave a choice about how it acts on two quantum systems.** H-ASA recovered the known leading matter-wave phase within the supplied search space. The simplified apparatus model failed on two published atom measurements. An explicit family agrees on every ideal single-source control while giving different answers when both masses are delocalized. Requiring one fixed linear path-preserving quantum channel changes the inference. The [four-fringe calculation](CHANNEL.md) shows exactly how to test that assumption in this model.

This addresses a low-energy limit of the unification question. It supplies neither dynamics of the gravitational field nor a theory for strong curvature or high energies.

## Which computation is shared?

Start with the [previous clock test](../README.md) and the [prior contradiction experiments](../discovery/language/README.md). In the latter, H-ASA had to actively challenge a rule consistent with all previous answers. Here the first challenge is to distinguish agreement on a classical source from a unique continuation to a quantum source.

The [projector](../../../../../san/hasa/math_graph_projector.py) fitted the earlier **pure** tables in three seeds. In each it gave Q(x) = cos x for the signal and the positive fixed point for G(z)² = z for static clock rate. The [finite outer search](learn.py) uses Q twice to read the two quadratures and the derivative of G near unity to check the radial dependence. The clock input convention z = 1 − 2GM/(rc²) already encodes the inverse-distance geometry. The fitted graph does not derive Einstein's equations.

For the calibration data [generate](tables.py) a relative complex amplitude from two exact static Schwarzschild proper times at 78 decimal digits. Dimensionless compactness is 10⁻²² times the ratio of source mass to radius in reference units. The reference rest phase is 10²² rad. This scaling keeps the difference measurable in the simulation while avoiding binary64 subtraction at unity. The matter action −mc²τ and the conversion by ℏ are supplied. Search 540 possibilities comprising exponents 0, 1, 2 on each mass and time, radial inverse powers 1, 2, 3, 7, and five ways of combining the paths. The options are signed difference, sum, endpoint force trapezoid, midpoint force and absolute difference. Normalizations are fixed in reference units. Neither clock data nor the two measurements choose adjustable coefficients.

On **each** of eight seeds, the only survivor of 64 discovery and 32 selection queries predicted a phase difference, for fixed radii and the chosen orientation,

$$
\Delta\theta = \frac{G_\mathrm{N}mMt}{\hbar}\left(\frac1r-\frac1s\right).
$$

This is the first nonconstant term of the supplied action. It is conditional on a prescribed static field. The phase data alone already selected it in this grammar. The gravity graph supplied a consistency check. The [outer evaluation](out/transfer.tsv) used 1,024 fresh cases with longer times and more extreme distance ratios. The largest complex-amplitude error was 2.18 × 10⁻¹⁴. Dropping either mass factor or using the endpoint force approximation missed the 10⁻⁹ tolerance in every calibration run. No candidate passed in [792 permutations](out/permutation.tsv.gz) with the real and imaginary components kept paired and queries shuffled separately by seed and split. Repeated simulations share the same generator. [Raw data](out/calibration.tsv.gz) · [All candidate errors](out/search.tsv.gz) · [Outer predictions](out/predictions.tsv.gz).

## Experimental check with a localized source

[Overstreet et al., Science 375, 226–229 (2022)](https://doi.org/10.1126/science.abl7152) report two numerical beyond-midpoint contrasts in their article, read before the run. The contrast is the 52-recoil gradiometer phase less 52/8 times the sum of two 4-recoil reference gradiometer phases. The null of a zero excess misses both. The full model in the paper agrees with its data. **Our simplified reconstruction misses as well.**

| Source height parameter | Measured excess, mrad | Calculated, mrad | Measured minus calculated, mrad |
|---|---:|---:|---:|
| 4 cm | −125 ± 24 | −220.32 | +95.32 |
| 9 cm | −182 ± 28 | −277.27 | +95.27 |

This used [the two quoted values](measured.tsv). The [replication archive](https://doi.org/10.7910/DVN/O9IS7Y) and detailed apparatus supplement were not available for this analysis. The selected values are part of the same experiment. Treat their errors as quoted scales. The 3.97 and 3.40 standardized residuals omit model uncertainty. They measure the failure of our approximation and give no credible evidence of a breakdown of quantum mechanics or gravity.

[Implementation](matter.py) integrates the learned signed potential difference to first order on unperturbed paths following the [perturbative approach](https://arxiv.org/abs/2008.05609). It assumes pointlike samples on the ring axis and superposition of infinitesimal mass contributions. For a uniform annular sector the azimuth cancels after normalization. We integrate over radii 68–78 mm and height 30 mm with total mass 1.25 kg. Relative to the mirror pulse, the upper trajectory is Rx − gt²/2 − 26v|t|. The other is lower by 52v(T−|t|), where T = 0.82 s and v is the recoil velocity. Duplicate both 24 cm lower and center narrow probes on the large arms. Assume instantaneous pulses and a symmetric apex. Use [Rb-87 constants](https://www.xqp.physik.lmu.de/publications/files/theses_diplom/diplom_vrana.pdf), 780.24 nm, g = 9.81 m/s² and [CODATA constants](https://physics.nist.gov/cuu/pdf/JPCRD2022CODATA.pdf). The calculation omits full pulse sequences, wave packets and precise surveyed source and trajectory coordinates. [Independent verification](verify.py) integrates height analytically and time by Simpson quadrature, agreeing within 10⁻¹⁰ rad.

The [primary sensitivity grid](out/ring.tsv) varies mirror height by ±5 mm and center velocity by the equivalent of ±20 ms. The [post hoc timing scan](out/apex.tsv) preserves the actual peak height as the apex shifts. None of 56 timing offsets put both points within two quoted errors. Their difference is −57.00 mrad, compared with −56.95 predicted. Removing an unknown offset leaves one contrast with 36.9 mrad uncertainty **if independent**. A common offset is a diagnostic possibility only. We applied no correction.

The parent [four clocks and one neutron summary](../../expansion/studies.tsv) still pass individually. These are checks against their existing weak-field references, with errors combined in quadrature. The neutron value is already an inferred acceleration. The [seven nonempty group combinations](out/joint.tsv) test whether a single multiplicative scale on the references would put each point within twice its quoted error. The clock and neutron intervals overlap at one. Incorporating both atom points prevents a joint pass for this approximate apparatus. The scale comparison is descriptive, with neither shared confidence coverage nor a claim that atom phase is a measurement of universal redshift.

## What data are missing?

For two path qubits use the same kernel once per configuration. The four phases admit one independent linear combination invariant to local reference phases. The search returns Φ = θ₀₀ − θ₀₁ − θ₁₀ + θ₁₁ up to sign. Counting both test-body actions would double the pair energy. A coherent diagonal interaction predicts concurrence |sin(Φ/2)| for a balanced product input. An evolution in the mean fields of both bodies agrees whenever one path is fixed yet leaves the pair separable. This alternative is preparation dependent. A source-dephasing channel gives a separate linear counterexample if we have only probed one direction.

[Five explicit completions](out/completion.tsv) at the reference geometry preserve all four ideal conditional fringes. Coherent evolution gives 0.877 concurrence and mean-field evolution gives zero. That freedom disappears for perfect conditional fringes if all four preparations share a fixed path-preserving quantum channel. For imperfect responses, [the derivation](CHANNEL.md) shows how a mean signed fringe projection above **0.569923** excludes separability for that geometry and assumption. A separable channel achieves equality. The hypothetical noise budget yields a projected mean of at least 0.839405. None of the laboratory summaries supplies these four readings.

A direct falsification test compares the jointly measured observable H from the derivation against the mean of the four single-delocalization projections. The coherent model predicts equality. In the ideal reference case, the expectation-field model predicts 0.480 directly against an edge mean of 1. This checks a precise assumption about the joint evolution.

## Three settings to challenge an interaction

Motivated by the [two-mass proposal of Bose et al.](https://arxiv.org/abs/1707.06050), consider two equal 2.5 × 10⁻¹⁴ kg masses with stationary branches for the specified hold. Assume the same geometric scale factor s on both arm separation and center spacing. For a pure potential C/rᵖ the entangling phase scales as t/sᵖ. Keeping that quantity fixed makes the two predictions equal for **every** fixed C, even if the phase wraps. The inverse-distance prediction changes. The search [selects hold times and distances](design.py) by maximizing its worst measurement margin against a separable output and two nuisance laws. The hypotheses, homothetic family and error bounds are supplied. These are ideal model parameters and exclude splitting and recombination phases, gradients, isolation limits and coherence overhead.

| Setting | Centers, µm | Arms, µm | Hold, s | Predicted Φ, rad | Ideal W |
|---|---:|---:|---:|---:|---:|
| Reference | 990 | 550 | 6.0000 | −2.1405 | 1.755 |
| Equal cubic exposure | 450 | 250 | 0.5635 | −0.4422 | 0.439 |
| Equal seventh-power exposure | 612 | 340 | 0.2070 | −0.1195 | 0.119 |

Use [full-precision settings](out/experiment.tsv) for the matching claim. The witness W = ⟨YZ⟩ + ⟨ZY⟩ has magnitude at most 1 for separable states by Cauchy–Schwarz on each pair of Bloch vectors and convexity. In calibrated local axes W = −2a sin((Φ+e)/2). Assume phase error |e| ≤ 0.10 rad, independent local dephasing visibilities at least 0.85 and residual local rotations at most 0.15 rad. Thus a lies between A = 0.85 cos(0.15) and 1. A matched pair under its nuisance null must have |ΔW| ≤ 2(1−A)+0.20 = 0.51909. This uses the Lipschitz bound on W. Arbitrary stray phase, different strengths at different settings or substantial geometric mismatches void that guarantee.

With N independent ±1 readings on each of two correlators at each setting, use ε = √[4 ln(600)/N]. Hoeffding and a union bound cover the three W estimates simultaneously with at least 99% probability per fixed run. Require |Ŵ₀| > 1+ε and each matched difference > 0.51909+2ε. The [best design](out/plan.json) among 1,813 eligible reference choices has worst per-setting margin 0.15847. A margin exceeding 2ε suffices even after moving the sample estimates within the simultaneous error event. The resulting sufficient N is 4,076 per correlator per setting. At 4,096 this totals 24,576 readings, excluding other controls. At 512 there was no worst-case certificate.

[Finite counts](out/discrimination.tsv) use 128 draws on each of eight seeds, simulated independently at each budget with shared underlying imperfections across model comparisons. Each entry counts runs clearing **all three** criteria.

| Simulated interaction | 512 | 4,096 |
|---|---:|---:|
| Coherent inverse distance | 1,012 / 1,024 | 1,024 / 1,024 |
| Product evolution | 0 | 0 |
| Fixed inverse cube | 0 | 0 |
| Fixed inverse seventh power | 0 | 0 |
| Coherent with visibility reduced to 45% of baseline | 0 | 0 |
| Other inverse-distance interaction of identical strength | 1,013 | 1,024 |
| Cubic strength changing to imitate the signal | 1,012 | 1,024 |

The last two rows are exact mimics in expectation. An isolated entanglement witness also passed in 601 cubic and 604 seventh-power runs at 4,096, so the matched controls have a separate job. There is no identification of gravity against an interaction with the same geometry and strength. The probes do not cover mixtures or every classical theory. See [the locality and mediation caveat](https://doi.org/10.1103/r8ry-sp35). [Design scores](out/designs.tsv.gz) · [Noise draws](out/draws.tsv.gz) · [Density-matrix predictions](out/means.tsv.gz) · [All counts](out/counts.tsv.gz).

## Replay

From this directory use

~~~bash
nohup bash replay.sh > replay.log 2>&1 &
wait $!
tail -n 8 replay.log
~~~

Python 3.12.16, NumPy 2.3.5, mpmath 1.3.0, CPU, one BLAS thread. The [offline replay](replay.sh) took 6.8 s with peak child RSS 46,792 KiB here. [Input hashes](INPUTS.sha256) and [output hashes](OUTPUTS.sha256) verified. [Independent checks](out/verification.txt) cover held-out responses, the ring integral, analytic predictions, counts and the two-source completions. Changing builds may affect byte equality. The search, design and evaluation are separate scripts. No changes to the main library or biological benchmarks were needed.

**Goal** — decide which joint-state rule survives genuinely independent physical tests.

**Where I stopped** — the simplified atom geometry fails the absolute check. The proposed two-source visibilities, calibration and path stability have no experimental support in these data.

**Clues toward a solution** — the almost identical two atom residuals suggest checking the common reference and baseline first. The single-source agreement leaves nonlinear completions open.

**Likely unlock** — independently surveyed trajectories, actual pulse sequence and covariance of the source-on and reference phases. For the joint test, independently verify the shared channel premise, static phase calibration and stray-force limits.

**Smallest discriminating experiment** — first reanalyze the raw 52 and two 4 recoil channels separately at a third height without fitting the two existing residuals. In the two-mass thought experiment, compare the four edge projections with H measured on the balanced pair before trying to assign the interaction to gravity.
