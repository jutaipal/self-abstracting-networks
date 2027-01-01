# Does the temperature response travel with a detector?

1 January 2027 · [Plan](PLAN.md) · [Instrument follow-up plan](FOLLOWUP.md) · [Prior C-14 study](../FORECAST.md) · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-crossed-real-detectors.md)

**[Why H-ASA missed planted effects](power/README.md)** — matched slope comparisons improved strong recovery on fresh simulations to 258/288. All three real moves remain unresolved.

**The original carbon-14 effect remains unattributed.** The public laboratory summaries I found admit both explanations exactly. In a separate field test, H-ASA left all three eligible radon detector moves unresolved. One location gave a promising prediction across a change of detector, which failed on the next replacement. The low sensitivity of the method on these schedules matters.

## Physical samples in the laboratory

The distinction is between a physical sample and a measurement channel. In the [original data](../LAB.md) every sample stays with one channel. Temperature helps forecast measured C-14 counts. Both labels yield the same predictions, even with more years on those assignments.

[Ware et al. (2015), sections II and IV](https://physics.byu.edu/docs/publication/2703) report a useful experiment at BYU. One wheel rotates five beta sources (Na-22, Cl-36, Co-60, Sr-90 and Cs-137) over four Geiger–Müller tubes. The other rotates five different specimens over two NaI detectors. Even the two Co-60 disks are physically different. [Bergeson et al. (2017)](https://doi.org/10.1016/j.physletb.2017.01.030) describe five-minute sampling and four hours per pair each day. I also checked [McKnight et al. (2018), pp. 113–119, reproduced in the appendix](https://physics.byu.edu/docs/thesis/1379), the BYU archive and public data repository searches. I could not locate the paired temperature and count logs. The long-term ratio figures average observations taken in a regulated chamber.

[Check on the published heating results](support.py) · [Output](support.json). For pair-specific temperature slopes aᵢ + bⱼ, the full five-by-four design could give eight independent coefficients and the five-by-two design six. The fixed-pressure heating comparisons report one number per wheel, +0.004%/°C for GM and −0.002%/°C for NaI. Within each wheel, assigning its number to all specimens and zero to all counters gives the same summary as assigning zero to all specimens and its number to all counters, for any averaging weights. These constructions demonstrate ambiguity. They supply no extra observations. There is no C-14 specimen in those wheels.

Even a complete crossing identifies relative differences only. Adding a constant to every sample coefficient and subtracting it from every detector coefficient leaves all predictions unchanged. See the [Lean proof](../Crossing.lean). Assigning a common response requires an independent calibration or a selective intervention.

## Natural detector moves

[Data](https://doi.org/10.6084/m9.figshare.27292554.v1) by Antonio Piersanti et al., IRON 2009–2021, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [data description](https://doi.org/10.1038/s41597-025-04735-0). [Input hashes](files.json) · [Loader](iron.py) · [Deployment inventory](assignments.tsv). The derived data below use local temperature and radon activity concentration in Bq/m³. A station supplies an evolving mixture of gas. Its temperature association may involve supply, transport, ventilation, humidity or calibration. A station cannot stand in for a sealed specimen when interpreting the physics.

The 62 stations provided 621,720 radon rows, 596,263 after timestamp handling. All 86 station–serial histories fell within recorded installation dates. Of 73 serials, nine visited multiple stations. Only three new assignments had both required prior histories and at least 120 eligible 24-hour differences on each of the three edges. That leaves 22,623 later changes but **three transfers**. A sensor change can coincide with a new season or calibration. At GALL2 and ISCA the thermometer traveled with the counter. The FRME history includes changes of thermometer.

[Two tests](transfer.py) · [Forecast scores, coefficients, loss contrasts and decisions](results.json)

1. **Unseen assignment.** Fit the change in log(1 + raw concentration) to the change in temperature through zero using each completed prior deployment separately. Use the previous instrument at the same location or the incoming instrument at its previous location. Predict the new pair without fitting on any of it. Compare against each other and a zero change. Concurrent temperature measures association. In a separate check, both temperature endpoints move back one sampling interval. A second check uses the archive's humidity-corrected field.
2. **Unchanged H-ASA assignment specialist.** Supply the location as the source index and the serial as the detector index. Compare the extra value of each family conditional on the other using the [forecast gate](../../../../../../san/hasa/forecast.py) and [assignment model](../../../../../../san/hasa/source_detector.py). Split each assignment chronologically into 40/15/15/30 percent fit, screen, confirmation and test, dropping differences that cross boundaries. This tests later performance on known pairs. The three observed edges give rank 3, the two predecessor edges alone rank 2. The unobserved fourth edge prevents a direct interaction check. The splits are within deployments, so training in one deployment may postdate a test block in another.

| New deployment | Changes | Site RMSE | Serial RMSE | Zero-change RMSE | H-ASA |
|---|---:|---:|---:|---:|---|
| FRME, H146 from PTRL | 17,716 | 0.2711 | 0.2674 | 0.2687 | Unresolved |
| GALL2, AERC-102180-B from SANB | 3,207 | 0.5149 | 0.5594 | 0.5431 | Unresolved |
| ISCA, AERC-102220-B from ECO | 1,700 | 0.5884 | 0.5794 | 0.5835 | Unresolved |

The transfer rule requires lower loss in both halves and both diagnostics below 0.05/6 against both alternatives, with lower RMSE retained for earlier temperature. It gave no winners. Diagnostics use all sign flips of 16 contiguous block totals and 4,095 random circular shifts within blocks. Serial dependence across blocks, asymmetric gains and nonstationarity can invalidate nominal p-values. H-ASA separately abstained in all three modes on each design. Its chosen model therefore had zero gain over the common slope. This is limited evidence about what can be resolved with the given data.

**GALL2 was the closest.** Its old counter gave −0.288 per °C, the incoming counter at SANB +0.066, and the incoming counter at GALL2 −0.253. The site forecast reduced RMSE by 7.96% versus the serial and 5.19% versus zero change. Paired block p-values were 0.00241 and 0.00854. The latter missed 0.00833. In an exploratory check restricted to shared calendar months (March–July), the site advantage over the serial remained 8.41% with p = 0.0152. At ISCA the numerical ranking reversed after restricting to November–December. This cannot control for differences between years.

## Testing the site prediction on replacement counters

[Follow-up](followup.py) · [Full results](followup.json). After seeing GALL2, I froze the two slopes measured by AERC-102180-B, one at each site. I then tested all eligible later instruments at those locations. The site prediction had to beat the opposite site's slope, their equal-weight mean and zero change in both halves, with both diagnostics below 0.05/9. The three replacement serials were unseen. The SANB replacement periods overlap the GALL2 calibration period, so the competing cross-site predictions are retrospective comparisons. Each site's own slope predates its replacement. These are correlated checks on selected sites.

| Site, new counter | Changes | Observed slope | Site RMSE | Zero-change RMSE | Result |
|---|---:|---:|---:|---:|---|
| SANB, AERC-102200-B | 3,926 | +0.203 | 0.9396 | 0.9568 | Passed |
| SANB, AERC-102269-B | 1,385 | +0.084 | 0.4331 | 0.4405 | Missed against zero change, block p = 0.0300 |
| GALL2, AERC-102277-B | 1,034 | −0.060 | 0.2637 | 0.2271 | Site transfer harmed prediction |

The first SANB replacement retained a positive association and improved RMSE by 1.79% against zero change, with block p = 0.000534 and shift p = 0.000244. The same pass pattern held under the two sensitivity checks. All three signs persisted. The amplitude at GALL2 shrank enough to make the frozen prediction worse than all three alternatives. Each replacement was observed at only one site, so the SANB success alone cannot isolate the instrument.

## What would H-ASA have detected?

[Controls](controls.py) · [Every trial](controls.tsv) · [Cross-checks](checks.json). Keep the real temperatures and assignments, replace the outcome with synthetic changes. Temperature is scaled by the training standard deviation. Add a common slope of 0.25, an equal-and-opposite contrast for each active family and independent standard Gaussian noise. Use 32 seeds per schedule, starting at 71800, 71900 and 72000 respectively, paired across conditions. No changes to H-ASA or its thresholds.

| Planted terms | Amplitude | Exact attributions | Partial | Abstentions |
|---|---:|---:|---:|---:|
| Common only | 0 | No false assignments | 0 | 96/96 |
| Site | 0.55 | 28 | 0 | 68 |
| Detector | 0.55 | 60 | 0 | 36 |
| Both | 0.55 | 13 | 62 | 21 |
| Site | 0.15 | 4 | 0 | 92 |
| Detector | 0.15 | 4 | 0 | 92 |
| Both | 0.15 | 1 | 6 | 89 |

There were no wrong-family calls in single-family trials. Every selected model improved on a common slope on the test tail. At ISCA, only 197 changes were available at the earlier location. H-ASA recovered 0/32 strong site-only contrasts versus 27/32 detector-only. Single-family selections also occurred frequently when *both* contributions were planted. Absence of a selection is weak evidence against an effect. These controls assume independent noise. They do not estimate the real false-positive rate under serially correlated environmental changes.

The checks replay the first seed in every condition, perturb test outcomes, exchange the two index families, reverse detector labels and remove the crossing. The last case always gives an unidentified design. The first reversal test used the original pair names for an unused breakdown, causing an empty-slice warning. Reindexing the breakdown and verifying individual gains removed it. All five original numerical files reproduced byte for byte with warnings treated as errors.

## What would resolve this?

- **Goal.** Separate differential source and counter temperature responses for the original C-14 measurement.
- **Where I stopped.** No public file I located combines that specimen, a compatible crossover and the required temperatures. The BYU summaries do not contain the pair-by-temperature contrasts. IRON changes the scientific target.
- **Clues toward a solution.** BYU recorded wheel positions, environmental measurements and counts. An export of its heating runs would test the method on sealed samples from other isotopes if each pair spans temperature levels.
- **Likely unlock.** Retain time, physical sample ID, counter ID, temperature, counts, live time, background, calibration and placement. Keep pressures, humidity and sensor identities. Independently measure the detector response to a reference.
- **Smallest discriminating experiment.** In an appropriately controlled laboratory, compare the same C-14 specimen and a reference on two compatible counters in repeated, randomized crossover blocks at multiple temperatures. Hold out entire repeat blocks. Check whether relative slopes track the sample or counter and whether the fourth pairing contradicts additivity. A source-linked count change could still reflect geometry or attenuation.

## Reproduce

Use Python 3.12, NumPy 2.3.5 and pandas 2.2.3. From this folder run `nohup bash replay.sh > replay.log 2>&1`. The [runner](replay.sh) uses the seven hash-pinned SAN dependencies in [sources.json](../sources.json) and the two branch modules. It verifies 124 input files, writes to a new directory and checks [all six output digests](CHECKSUMS). For offline use set `IRON` to the unzipped Figshare directory and `PINNED` to the folder containing the pinned san/ tree. Floating-point differences across systems can change output hashes. The extra calendar-month analysis is exploratory and leaves the frozen decisions unchanged.
