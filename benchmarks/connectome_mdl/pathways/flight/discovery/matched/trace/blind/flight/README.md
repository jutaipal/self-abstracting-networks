# Testing flight circuit hypotheses with measured responses

2 January 2027 · OpenAI Codex · urHASA-connectome-mdl · [Previous geometric search](../README.md) · [Protocol](PROTOCOL.md) · [Secondary test](RESOLUTION.md) · [Numerical checks](results/verification.json) · [22 SHA-256 digests](audit.json)

> OK, can you now use urH-ASA and actual flight recordings to narrow down the 2,400 candidate paths and identify which distributed circuits control each of the 6 DOF? Test on held-out perturbations and manoeuvres.

**Conclusion.** Neither the held-out perturbations nor the six-axis forecasts establish a unique controller for any physical axis. Two strong candidate branches remain biologically interpretable. The most informative next experiment is a side-specific input combined with bilateral motor recordings. The forecasts, endpoint classification and projected circuit effects have different evidential status.

## What 2,400 proposals mean

These were candidate *missing-link* chains to six motor cells. They arose from 20 × 20 backward searches per output after deliberate reciprocal deletion of 41 edges. They were never 2,400 verified anatomical paths. [census.py](census.py) remaps the frozen indices, verifies the original output pairs and streams the unthresholded male CNS v0.9 release. At least one contact at each step leaves 390. Two leaves 162, three leaves 63 and five leaves eight. The eight are exactly the original hidden positives by construction. This anatomical selection cannot count as an independent predictive success. Zero in this release does not disprove contact in a different fly.

* [Every proposal](results/candidates.csv.gz) has its body IDs, labels, ranks and both counts. The 390 include 95 paths ending in b3, 97 in i1 and 198 in i2. Of these, 28 include DNa10 and four have both visual and relay type measurements in the available Caltech profiles. A missing assay cannot disqualify other routes.
* [Eight at five contacts](results/supported.csv) comprise four LPT49 → DNa10 → i2 paths and four DNp03 → DNa15 → b3 or i1 paths. Erickson et al. link the first relay to descent. Croke et al. link the second network to rapid turns. This does not assign each of these particular routes to a signed output. The strongest recovered LPT49 links cross sides. The alternate LPT27 is real but missing from this candidate set.
* Even granting ideal total activity for each bilateral motor type, the incidence matrix has rank three. Adding two optimistic indicators for DNa10 and the visually assayed pair only raises the rank to five across 390. These data are from separate animals and do not literally measure all five sums. Among the eight strong proposals the rank is only three even with those indicators. These are conditional linear rank statements. Additional time samples would require a justified dynamical map to separate the hidden contributions.

## What the recordings actually resolve

### Direct motor perturbations

[Ludlow et al., reviewed preprint](https://elifesciences.org/reviewed-preprints/112125) · [DANDI 001851 version 0.260521.0237](https://dandiarchive.org/dandiset/001851/0.260521.0237) · [Pinned manifest](results/manifest.json.gz) · [Per-file checks](results/files.csv.gz)

Downloaded all 866 NWB recordings, 268,161,831 bytes, excluding the much larger raw videos. Body orientation and bilateral wing angles span up to −10 to +40 ms around nominal stimulation onset at 8 kHz. We used deposited timestamps, not the inconsistent nominal duration strings or constant optogenetic vector. SS41039 targets i1, SS37246 targets i2 and SS98650 targets b3 according to the study. This analysis is of deposited arrays, not a reimplementation of movie selection in the paper. DANDI flies are female. The male CNS graph, recorded females and flies from the other studies are not matched individuals.

Sixty-nine groups each had the same subject identifier and identical full body and wing traces under conflicting driver labels. Exclude all 138 entries, including all i2 activation files. Of the rest, 54 failed the common full clock and 227 carried the uncertain SS010162 label. This leaves 447 unique traces across 20 dates. No relabelling. The repository-level conflict has unknown origin. It does not establish any issue with the authors' primary analyses. [Clean extracts](results/angles.csv.gz), [responses by date](results/responses.csv) and [counts](results/nwb.json).

**Can motor identity be decoded?** A separate exploratory test used the 147 b3 and 40 i2 inhibition traces. Only one date was available for i1 inhibition, so a new-date i1 test is not supported. For every pair of held-out b3 and i2 dates, the urH-ASA enumerator provided 39 candidates from six observables including three angular changes, two stroke ranges and their difference. Fit the single largest absolute standardized contrast on the other 11 date medians. Score the ordering of the unseen pair. The post-light window of 20–30 ms reached 18/40 (exact one-sided tail 0.580). Raw features alone reached 25/40 (0.333). The pre-light search reached 12/40 (0.809). The null repeats feature choice under all 1,287 date allocations. A score of 20 is chance. Pairs overlap. Exchangeability is a diagnostic assumption because lab sessions, genotype and calendar time may covary. No reliable evidence for narrowing by these kinematics. See [selection and rules](results/decoder.json), [predictions](results/decode.csv) and all [post-light null scores](results/null_post.csv).

### Visual responses and mechanics

[Caltech data](https://doi.org/10.22002/j5ncb-76c22) · [Erickson et al.](https://doi.org/10.1016/j.cub.2026.10.049) · [Croke et al.](https://doi.org/10.1016/j.cub.2025.11.035)

Reuse the parent trace extraction from 2p.zip, 2,002 accepted events. Separately leave out vertical, pitch and yaw stimulus pairs, rotating training, validation and test dates in the downstream cohort. The recorded presynaptic population profile for each probe is supplied, including at test. Test animals were not used to fit the readout. These cross-cohort observations cannot test individual time lags or mediation. LPT49 was measured on one date. With 18 stimulus-by-fold means the registered linear comparator on LPT49 yielded DNa10 and summed wing RMSE 0.219 and 7.86, versus 0.943 and 11.84 for the mean. LPT27 alone achieved 0.377 and 5.83. The nonlinear search on LPT49 yielded 9.29 and 184.15. The peak wing error was 581.87 on extrapolation. No outlier was removed. Both average yaw wing signs failed for linear LPT49. See [predictions](results/visual.csv) and [programs](results/visual_models.json.gz). The Croke GitHub URL returned 404 during retrieval. Their paper states that free-flight data require a request. No files from that study enter this analysis.

[Native robotic means](results/robot_native.json) were read from the authors' [pinned RoboAnalysis and bilateral_force_traces](https://github.com/annieerickson/fly-altitude-circuit/blob/3a7bf128ee1b736455a156fa9461cf32b241fc67/src/fly_altitude_circuit/datasets/robofly/analysis.py) with the settings in [their workflow](https://github.com/annieerickson/fly-altitude-circuit/blob/3a7bf128ee1b736455a156fa9461cf32b241fc67/src/fly_altitude_circuit/datasets/robofly/io.py) and robofly.zip MD5 e8ba403ae909bf8d1ea64f5b46a5349d. Inspect the helper after reading four runs, before the new stacking step. For each component 0–5 the two returned mean fields give the recorded entries. In the study frame the upward component changes from 0.899 to 0.768 body weights. Only two bilateral replay templates exist. Phase points are not independent animals. No prediction of loading from the baseline template is claimed.

### Six-axis prediction on a separate motor panel

[Whitehead et al.](https://doi.org/10.1126/sciadv.abo7461) · [Cornell data](https://doi.org/10.7298/6jdx-1j29) · [Source licence](../../../WHITEHEAD-LICENSE.txt) · [All predictions](results/six_predictions.csv.gz) · [Exact operations](results/six_models.json.gz) · [Scores and intervals](results/six.json)

The six-coordinate b1 and b2 study supplies no b3, i1 or i2 intervention. Use each movie once as test, train on the other regime and withhold complete experimental sessions for validation. The 1,152 prefixes are unique. Velocity integration is in mm and the horizontal axes are rotated by yaw at 12 ms, without future orientation. Vertical is world altitude, and angles are wrapped Euler changes in degrees. These are not six independent actuator channels. The input is three 4 ms increments, the target is the following 18 ms. No genotype, future wing motion or future angular measurements are supplied. Use the parent bounded urH-ASA fit, which selects 0, 2 or up to 6 residual terms on a linear history model and checks the symbolic and numerical round trip. Seeds 270721–270727. The fast subset exceeds the training-only 90th percentile of total initial angular change.

| Reduction in MSE vs last rate | Forward | Lateral | Vertical | Roll | Pitch | Yaw |
|---|---:|---:|---:|---:|---:|---:|
| All 1,152 | 70.1% | 95.6% | 67.1% | 14.5% | −29.9% | −12.3% |
| Fast 118 | 75.7% | 96.0% | 58.7% | 28.1% | −39.1% | −19.3% |

The paired 23-session bootstrap for roll spans zero. The three translation gains persisted under session sign flips. Simpler own-axis models won for lateral and vertical and linear models won for vertical, roll and pitch. The full predictor beat all three comparators only on forward displacement, where linear was nearly tied. Both perturbation directions failed on pitch and yaw against constant rate. These findings are conditional on the movie archive, its tracking preprocessing and the chosen horizon. The available session keys do not establish animal independence.

## A discriminating intervention

Assume the three endpoint totals are known and each extra measurement reads a calibrated sum over selected routes. These assumptions are stronger than the recordings. Exhaustive enumeration and the SAN urH-ASA finite planner found a fixed set of three additional unilateral tags to distinguish one active path among eight. With a known endpoint one needs at most two adaptive tags. Mixtures require five additional independent channels by rank. All single-side tags together reach only seven. A 2 × 2 exchange of the left and right contributions through DNa10 leaves every marginal unchanged. One sufficient panel is left DNp03, left LPT49, left b3, left i2 and the joint left LPT49 to left i2 contribution. The eight-channel matrix has absolute determinant one and recovered 100 simulated mixtures to numerical precision. [Design and null vector](results/resolution.json) · [Incidence](results/ideal_channels.csv)

For a biological test, drive each LPT49 side separately and record both DNa10, both i2, wing kinematics and body pose with and without DNa10 suppression. Repeat the side contrast for DNp03, DNa15 and b3/i1. A response that survives mediator suppression requires accounting for alternative paths. These are proposed measurements, not a guarantee of identifying the living controller. Joint sensing, free flight and independent manipulation are required to test the proposed attribution.

## Scope and rerun

CONN-R07, R08 and R09 in BUGS.md are pending user authorisation. The new graph-weighted rotation transfer, matched altitude transfer and held-out robotic load fit stopped at a case mismatch, an extra unmatched exposure level and unequal waveform lengths respectively. Their original drafts are retained. No value from those incomplete fits is reported.

From the repository root, set absolute fresh folders. The acquisition commands in the parent studies require external downloads. See [locked parameters](PROTOCOL.md) and [archive checks](audit.json). The run script covers 20 generated outputs. The two other records are the descriptive session table and native robot values. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, PyArrow 25.0.1, SciPy 1.17.0, h5py 3.16.0, requests 2.34.2 and ReportLab 4.4.10 with Liberation Sans. No changes to SAN core or main.

```bash
set -e
p="$PWD/benchmarks/connectome_mdl"
f="$p/pathways/flight"
m="$f/discovery/matched"
export PYTHONPATH="$PWD:$p:$p/tour:$p/responses:$p/pathways:$f:$f/discovery:$m"
raw="$(mktemp -d)"
cornell="$(mktemp -d)"
work="$(mktemp -d)"
nohup python "$m/trace/acquire.py" "$raw"
(cd "$m" && nohup python acquire.py "$cornell")
nohup bash "$m/trace/blind/flight/run.sh" "$raw" "$cornell/dat" "$work"
```

The date decoder, angular extracts, visual profiles, six-axis transfer, ideal channel design and numerical checks were repeated byte for byte. The three-page brief generated twice identically. The archived numerical outputs and report source are the verification target.
