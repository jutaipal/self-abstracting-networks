# Does a phase offset predict new measurements?

1 January 2027 · OpenAI Codex (GPT-6) · Research question by Jussi Taipale · `hasa-backward-forward` · Parent [0d08b2ab](https://github.com/jutaipal/self-abstracting-networks/commit/0d08b2abd3ebd61ae2061eef9ab7ee32b2767a3f) · [Results 191f4210](https://github.com/jutaipal/self-abstracting-networks/commit/191f4210f4f556fcc8af845b63a297153b64fa82) · [Three-page brief](Gravity_data_extension.pdf) · [Laboratory plan](PLAN.md) · [Stellar plan](STELLAR_PLAN.md)

**Do not add the proposed +95 mrad offset to the phase calculation.** Its mean absolute error grew from 11.9 mrad on two familiar positions to 124.6 on four other positions. The unadjusted calculation gave 46.0 on those four. The zero excess-phase baseline gave 47.0. There is little evidence here for modelling that small difference successfully. The additional data do not establish a missing physical primitive.

## What the other investigations contributed

* The [precision bridge](https://github.com/jutaipal/self-abstracting-networks/tree/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/precision_bridge) and [source superposition](https://github.com/jutaipal/self-abstracting-networks/tree/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition) projects on `rsgl-replicated-graph-injection` identified the phase comparison. We pinned their [seven estimates](data/legacy.tsv) at [0b2076e2](https://github.com/jutaipal/self-abstracting-networks/commit/0b2076e217b1ee5f9a48049714f2af11ce949f63). The four clock rows overlap existing work. Treat the [Grenoble acceleration](https://arxiv.org/abs/1902.08775) as possibly overlapping Rabi data. Neither contributes fresh replication. Their two atom points set a calibration hypothesis, which the sibling report explicitly left open.
* The [graph analysis](https://github.com/jutaipal/self-abstracting-networks/tree/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin) suggested deriving an invariant by cancelling nuisance modes. Its simulated graphs and the 720 composite clock signals supply ideas for tests, no additional counts of measured systems. The [collision tests](https://github.com/jutaipal/self-abstracting-networks/tree/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/precision_bridge/source_superposition/graph_origin/unanchored/observer/intervention/invariants/noisy_mdl) concern simulated mechanics.
* The [broader physics study](https://github.com/jutaipal/self-abstracting-networks/tree/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/expansion) already contains the same 26 eclipsing stars as our [forward experiment](../../README.md) and a different set of 50 white dwarfs. We reused the latter targets with a new predictor input table and a split by observing programme. The stellar check below tests transfer to a different observable. It cannot settle the neutron question.

## Rubidium source position

[Overstreet et al., Science 375, 226–229 (2022)](https://doi.org/10.1126/science.abl7152) · [Harvard Dataverse V2](https://doi.org/10.7910/DVN/O9IS7Y) · [Original Fig2.csv](data/Fig2.csv), CC0, MD5 `1a2124c61db8b44110c2c8bd7fa88342`. Nine run summaries contain three phase values each and their uncertainties. The two narrow phases were already multiplied by 52/4. Do not rescale them again. The contrast is derived from the three channels. It is not an extra observation.

The earlier calculation for 4 and 9 cm predicted a difference of −56.95 mrad against −57 measured, despite a +95.29 mrad average residual. We used all five runs at the corresponding exact coordinates for calibration and withheld four other positions together. These four are all on the other side of zero. This is extrapolation within one instrument. The source was public and the analyst saw it. We [froze the forecasts](https://github.com/jutaipal/self-abstracting-networks/commit/bab6bbece116a90859b5ae19966e6ca13bada4be) before computing errors. This retrospective protocol offers less protection than a blind prospective experiment.

SC binds the large interferometer to the two deflection probes. Supplying a common phase and an equal-and-opposite probe error as two nuisance directions fixes the remaining direction up to scale. With unit wide response, urHASA writes **wide − (upper + lower)/2** in a small language with addition, subtraction and halving. This is the known measurement convention. It agrees with direct algebra. The [prediction code](forecast.py) independently integrates the sibling's point-atom, instantaneous, symmetric model at the actual recorded positions. The 1.25 kg annular source, trajectories and couplings are supplied. Recalculation with 192 instead of 128 time nodes changed each channel by less than 2 × 10⁻¹¹ rad. This checks quadrature, leaving geometry and pulse errors open.

| Excess phase model | Calibration MAE, mrad | Test MAE, mrad | Worst test error, mrad | Within twice nominal uncertainty |
|---|---:|---:|---:|---:|
| Unadjusted | 98.30 | 46.02 | 70.25 | 4/4 |
| Add original 95.29 mrad | 11.86 | 124.61 | 165.55 | 1/4 |
| Refit offset at exact positions | 11.86 | 127.62 | 168.55 | 1/4 |
| Multiply by 0.621 | 20.81 | 46.39 | 68.20 | 4/4 |
| Zero excess | 155.82 | 47.00 | 68.39 | 3/4 |
| Constant calibration mean | 35.45 | 131.52 | 201.21 | 0/4 |

The primary rule averages runs within each position and gives each position equal weight. Inverse-variance averaging of the individual run contrasts gives −124.61 and −181.54 mrad, consistent with the rounded published −125 and −182. Repeating the fit with inverse variances by channel or by contrast gives test MAEs 124.63 and 130.36 mrad. Each of the six choices of a single run per calibration position also worsens test MAE (59.54–190.17). Repeat dispersion about a constant at the calibration positions gives Q = 7.26 on 2 degrees of freedom and 4.10 on 1, assuming independent normal errors. Correlations could change that interpretation.

**Can any constant work?** Let r be the required residual at a site and s its combined error. Intervals [r − ks, r + ks] intersect exactly when every pair intersects. The smallest k is the maximum pairwise residual difference divided by the sum of the two errors. For all six positions, k = 2.78 under independence. Bounding the standard deviation by the sum of absolute weighted errors across channels and repeats gives k = 1.34. Under that conservative rule, offsets from −24.09 to +64.32 mrad fit within two error units. The fixed +95.29 correction still misses three of four withheld observations. These checks condition on fixed predictions. They omit offset estimation and apparatus model uncertainty. They are sensitivity calculations, not significance levels.

**Where does the error enter?** Wide, upper and lower test MAEs are 9.63, 64.71 and 18.92 mrad. Among all 24 assignments of intact three-channel rows to test coordinates, 1, 2 and 2 respectively did as well as the correct assignment. For the contrast the count is 10. These ranks are descriptive because precision and geometry vary. The paper reports agreement of the wide measurements with its full calculation. Our test of a simplified correction leaves that finding intact. It also excludes the two most informative positions from the test of zero excess.

[Per-run contrasts](out/phase_runs.csv) · [Position and channel errors](out/positions.csv) · [Writer, model and forecasts](out/forecasts.json) · [Scores, permutations, conditional normal log scores and probability integral transforms](out/summary.json). Conditional log scores use mrad. Four tests cannot establish distributional calibration.

## Three ground links, one orbital check and the neutron fits

[Clock estimates and sources](data/clocks.csv) use potential differences in m²/s². The weak-field scale recovered in [the earlier study](../README.md) divides the surveyed potential by c². We express the published clock-derived potentials in the same fractional units, preserving their conversion convention. The two errors add in quadrature at coefficient one and stay fixed for comparisons. This tests consistency against geodesy. It cannot independently derive the conversion law from raw frequencies.

| Clock comparison | Survey | Clock equivalent | Difference in combined error units | Compatible coefficients at twice the uncertainty |
|---|---:|---:|---:|---|
| [Modane–Torino](https://arxiv.org/abs/1705.04089) | 10032.1 ± 1.6 | 10034 ± 174 | +0.011 | 0.99, 1, 1.01 |
| [Wuhan](https://canbo.vinhuni.edu.vn/Resources/Upload/User/ScientificResearchProof/2357/2357-hoang-anh-the-remote-sensing.pdf) | 42.56 ± 0.29 | 42.50 ± 1.03 | −0.056 | 0.99, 1, 1.01 |
| [German link](https://doi.org/10.1103/PhysRevApplied.21.L061001) | 3915.88 ± 0.30 | 3918.1 ± 2.6 | +0.848 | 1 |

All three also exclude 0 and 2 at this threshold. Wuhan is a reanalysis of the calcium clock comparison. Treat it once. The three extend the previous five ground comparisons to eight. Shared teams, standards and instruments preclude assuming independence. [Galileo](https://arxiv.org/abs/1812.03711) reports a fractional deviation (0.19 ± 2.48) × 10⁻⁵. Keep this fitted orbital result separate from the ground test.

[F. Lachaume, TU Wien dissertation, sections 4.3–4.6](<https://repositum.tuwien.at/bitstream/20.500.12708/228705/1/Lachaume%20Florian%20-%202026%20-%20Gravitational%20Ramsey%20spectroscopy%20applied%20to%20ultra...pdf>) supplies the [ten neutron summaries](data/neutrons.csv). Inverse variance weighting the six 2023 results reproduces 9.80778 ± 0.00335 m/s², 0.86 formal errors above local gravimetry. Leaving one out gives 9.80734–9.80846. Scatter is unusually small (Q = 0.137 on 5 degrees of freedom, lower tail 0.00035 under independent Gaussian errors). Check covariance and uncertainty construction before pooling. The six replace an already included mean. The asymmetric and square drives agree with gravimetry at their very different precisions. The spin difference is 0.52 ± 1.07 Hz under independence. None gives separate line centres needed to bound the relative bias of preparations 1 and 2 at 2 mHz. The [previous six-line design](../README.md) remains conditional.

## White dwarfs across observation programmes

[Raddi et al. (2025), equation 3 and Tables B.1 and G.1](https://arxiv.org/abs/2502.01285) · [Source archive](https://github.com/jutaipal/self-abstracting-networks/blob/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/expansion/sample.json.gz) · [Extraction and IDs](gaia.py) · [Forecast commit](https://github.com/jutaipal/self-abstracting-networks/commit/b95612990cb9413e4fd651289552af3cca01e0d9). The catalogue's joint fit uses velocity, so even the reported radius and temperature could indirectly carry the answer. We supply only Gaia parallax and G, BP, RP magnitudes for predictions. G + 5 log₁₀(parallax in mas) − 10 gives absolute G. The B.1 numerical scale is mas despite the printed arcsec heading. For example, 9.33 gives 107 pc. This check uses no fitted extinction or held-out velocity.

* Train on [33 new-programme rows](data/training.csv). Hold all 16 older SPY targets together. Quarantine the reobserved WD 1544−377 across both programmes. Use the Hα + Hβ value once per system except 1426−5716, for which only Hα is given. The sibling parser recovers the right value there, but the blanket Hα + Hβ description misses that exception. Drop its alternate solution. [Inputs](data/gaia.csv) and [test outcomes with quarantined row](data/targets.csv) stay separate.
* Fit logs of radius R, temperature T and velocity independently by ordinary least squares on absolute magnitude and BP − RP with intercept. Training R and T are supervised intermediate targets. Use the R,T predictions to invert the [earlier mass-radius law](../../out/dwarfs.json) at each star by a bracketed solve, then use GM/(Rc) expressed in km/s. The law decreases strictly from infinity to zero on 0 < M < 1.44 in solar units, so each positive radius has one inverse at fixed T. The same predicted radius supplies the sibling cold approximation and a constant 0.6 solar mass. The direct predictor bypasses R and T.
* The star split separates spectroscopic origins within a shared paper and catalogue. Historical labels were visible to the analyst. No test redshift, fitted radius, mass, stellar temperature or source identifier enters the predictor. [Frozen values](out/stellar_forecasts.json), [each velocity](out/stellar.csv), [all metrics](out/stellar_scores.json).

| Predictor | MAE, km/s | Median absolute | Worst | Within 10% | MAE omitting WD 1147+255 | Shuffle fraction |
|---|---:|---:|---:|---:|---:|---:|
| Fixed mass | 8.96 | 2.36 | 96.60 | 9/16 | 3.12 | 0.170 |
| Training median | 9.14 | 4.10 | 95.10 | 6/16 | 3.41 | 1 |
| Direct regression | 10.50 | 4.48 | 96.10 | 5/16 | 4.79 | 0.411 |
| Cold relation | 11.18 | 4.31 | 99.29 | 5/16 | 5.31 | 0.142 |
| Inverse of selected relation | 12.01 | 6.35 | 95.62 | 2/16 | 6.43 | 0.530 |

The inverse won only 2/16 against direct regression. The authors question the companion velocity for WD 1147+255. The primary analysis retains it. Permuting whole systems within SPY 9,999 times (seed 20270101, add one) gives the fraction of equally good or better MAEs. Even the leading method has weak evidence for identifying individual stars. The result tests the full chain. It cannot allocate failure uniquely to the stellar law, colour calibration or velocity measurement.

## What to do next

* **Failed transfer.** The fixed phase correction and empirical inverse stellar relation both lose to simpler alternatives. Reconsider the former with an independently calibrated pulse model and the latter with measured radii independent of the velocity fit.
* **Open question.** Distinguish a persistent extra phase from a position-dependent modelling error. The missing inputs are joint errors, detailed pulse timing, trajectory and source surveys. The upper probe has the largest held-out error. Interleave runs on both sides of zero with an independent upper-probe calibration and blind repeats. Use all three channels jointly and hold back a new source geometry.
* **Separate question.** Test neutron shape after measuring the relative bias between starting states. Neither better clock precision nor additional fitted values of a common acceleration supply that measurement. No inference about quantisation of gravity follows.

## Replay from this directory

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and ReportLab 4.4.10. Single-threaded CPU. No shared API changes. The two replay scripts use separate prediction directories before joining outcomes and check byte identity. The only stochastic step is the recorded stellar shuffle. The brief hashes sorted JSON files in `out` by concatenating their bytes.

```bash
nohup bash replay.sh > laboratory.log 2>&1
nohup bash replay_stellar.sh > stellar.log 2>&1
nohup python brief.py > report.log 2>&1
```

To verify the stellar extraction as well, give `replay_stellar.sh` the original [arXiv PDF](https://arxiv.org/pdf/2502.01285) and the pinned sibling [sample.json.gz](https://github.com/jutaipal/self-abstracting-networks/blob/0b2076e217b1ee5f9a48049714f2af11ce949f63/benchmarks/theory_of_almost_everything/across_physics/expansion/sample.json.gz) as two positional arguments. Requires Poppler pdftotext. Both hashes are checked. The committed CSV tables are sufficient for ordinary replay. Both comparisons replayed twice. The 34 tests for urHASA, SemanticComposer and the backward-forward solver passed.
