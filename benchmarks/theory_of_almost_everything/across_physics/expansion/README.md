# Can the demand for unification create an apparent gap?

[Quantum_Matter_and_Gravity.pdf](Quantum_Matter_and_Gravity.pdf) · [Protocol fixed before scoring](PROTOCOL.md) · [Previous 27 tasks](../README.md) · [Verification](results/verification.txt)

**Yes, if unification imposes a common parameter that cannot vary between regimes.** A single set of axioms can also permit different behaviour in different regimes. Counting the number of expressions cannot distinguish these cases.

Here is a finite way to see the difference. Suppose each of two domains has a predictor $f_i$ that meets its error limit. If the instrument or other observed input supplies a bit $d$ identifying the domain, the one expression

$$F(x,d)=(1-d)f_0(x)+d f_1(x)$$

reproduces every prediction. Extend either function by zero outside its domain if necessary. A format with a fixed decoder and two self-delimiting models needs only their lengths plus a fixed header. A learned routing rule or hidden domain labels would cost extra. Packaging the models together need not explain why either works.

There is a stronger test. Suppose the same observable at the same physical input must lie within $e_0$ of $y_0$ and within $e_1$ of $y_1$. A common value exists exactly when $|y_0-y_1|\le e_0+e_1$, by intersection of the two intervals. If that fails, having two rulebooks still leaves a physical question. Which value will the next measurement give? An instrument label is useful only to the extent that it predicts a genuine difference in observations. Independent measurement error can produce apparent conflicts too.

We tested three distinct things. The laboratory comparison asks how much disagreement the data permit. The spectra ask how many bytes are saved by sharing a rule within a family. The frozen H-ASA test asks how well rules predict before seeing the answers. All are conditional on supplied features and a fixed language. None compares all possible axiomatic systems.

## Quantum matter responding to gravity

The five [study summaries and units](studies.tsv) are separate from the 42-task archive. Each ratio $k$ divides a measured response by its local prediction. A common $k$ allows gravity itself to vary by site. The neutron state equation, clock redshift equation and instrument labels are given in advance. Thus the experiment tests a common relative calibration. The gravitational field is treated classically throughout.

| Study | Observed magnitude | Reference | Residual in standard errors |
|---|---:|---:|---:|
| [Cronenberg et al.](https://arxiv.org/abs/1902.08775), neutron acceleration in m/s² | 9.866 ± 0.042 ± 0.006 | 9.80507 ± 0.00002 | +1.436 |
| [Chou et al.](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=905055), shift in 10⁻¹⁷ | 4.1 ± 1.6 | 3.5983 | +0.314 |
| [Bothwell et al.](https://doi.org/10.1038/s41586-021-04349-7), gradient in 10⁻²⁰/mm | 9.8 ± 2.3 | 10.9 | −0.478 |
| [Zheng et al.](https://doi.org/10.1038/s41467-023-40629-8), gradient in 10⁻¹⁹/cm | 12.4 ± 0.7 ± 2.5 | 10.9 | +0.578 |
| [Takamoto et al.](https://doi.org/10.1038/s41566-020-0619-8), shift in 10⁻¹⁸ | 49,337.8 ± 4.3 | 49,337.1 ± 1.4 | +0.155 |

We use magnitudes with the reported height conventions. The 33 cm reference uses $g\Delta h/c^2$ with $g=9.80$ m/s². Add reported measurement and reference uncertainties in quadrature at $k=1$, then divide by the reference. Treat omitted reference errors as negligible. For Grenoble take the conservative statistical error. The ideal mirror predicts transition frequencies $(|a_j|-|a_1|)(m_ng^2\hbar^2/2)^{1/3}/h$ for Airy zeros $a_j$. This gives 462.927 and 647.104 Hz compared with 464.8 ± 1.3 and 649.8 ± 1.8 Hz. Both frequencies enter the published acceleration fit. Counting the fit once avoids using those transitions again.

The neutron estimate is 1.006214 ± 0.004327. Inverse-variance weighting gives 1.000014 ± 0.000092 for clocks, almost entirely determined by Tokyo. The contrast is 1.43 combined standard errors. There is only one neutron study, so any neutron-specific offset is confounded with its laboratory.

For a tolerance of $e$ standard errors per study, intervals $[k_i-e\sigma_i,k_i+e\sigma_i]$ intersect exactly when the greatest lower endpoint is no larger than the least upper one. Rearranging every pair gives the exact lower bound

$$e_{\min}=\max_{i,j}\frac{|k_i-k_j|}{\sigma_i+\sigma_j}.$$

This is 1.40313 for a common response, 0.57750 when split by probe and 1.43613 for the fixed prediction of unity. With a hard limit of one, separate responses (1.01, 1) fit in 12 bits, and so does one conditional rule. At 1.5 the original unadjusted predictions fit with the two-bit mode alone. [lab.py](lab.py) charges two mode bits, then a single bit for unity per adjustable parameter, otherwise a flag, three precision bits and a fixed-width index for $1+m10^{-p}$, $1\le p\le6$ and $|m|\le10^{p-1}$. [Results and exact packets](results/lab.json) include thresholds 1, 1.5, 2 and 3. These are model costs given the reference values, errors and decoder.

**Noise check.** In 100,000 independent Gaussian simulations under $k=1$ (seed 120701), the common interval failed at one standard error 77.88% of the time. Only separate responses worked in 9.83% of draws. The common minimum tolerance equalled or exceeded the observed one in 49.7% of draws. Injecting a 0.02 neutron offset led to 99.61% common failures at a limit of two, against 16.54% under the null. Simulations use the interval bound before parameter rounding. They assume independent Gaussian errors even for systematics. They give no evidence here that quantising gravity is necessary or that quantum gravity is solved.

## What improved when we added related data?

[collect.py](collect.py) reads the [NIST Atomic Spectra Database](https://doi.org/10.18434/T4W30F) queries in [sources.tsv](sources.tsv). Five spectra returned no observed lines and two fell below five groups after selection. For the 13 retained ions, use doublet states, median wavenumbers from measured vacuum wavelengths, and group fine-structure siblings and identical printed wavelengths together. No Ritz wavelengths or tabulated energies enter the fit. [sample.json.gz](sample.json.gz) retains wavelengths, available source identifiers, exclusions and stellar inputs. These are selected observations with supplied state identifications.

For 1,007 transitions we supplied a common form for the level value in inverse centimetres,

$$V(n,l)=109737\left(\frac{q^2}{n^2}+\frac{q c_{\min(l,3)}}{n^3}\right),$$

where $q$ is one plus the ion charge. The predicted edge is the lower level value minus the upper one. Share the coefficients across all ions, within groups with 0, 2, 10 or 18 inner electrons, or fit them separately per ion. [sharing.py](sharing.py) tries a zero predictor, the bare first term and prefixes of one to four orbital corrections. It weights ions equally in normalised squared error and stores binary32 coefficients. The cost includes a mode byte, a model byte per block, four bytes per fitted coefficient, and each ion's framed scale and compressed residuals. Direct values, ordinary differences and differences along a graph constructed from the inputs compete for residual coding. The grouping follows from the ion names and a supplied atomic-number table. The pooled search chose the bare term. We did not optimise all possible coefficient values for byte count.

| Target bytes including residuals | e = 0.03 | e = 0.10 | e = 0.30 |
|---|---:|---:|---:|
| One pooled model | 727 | 606 | 484 |
| Separate model for each ion | 604 | 463 | 297 |
| Model shared within each electron core | 552 | 408 | 272 |
| Single program selecting the corresponding model | 552 | 408 | 272 |
| One polynomial in inner electron count | 552 | 408 | 272 |

Here $e$ multiplies the discovery standard deviation for each ion. The archive must meet that absolute bound on **every** observation. The [packets](results/sharing.tsv) for the middle two family representations differ only in mode. A post-hoc [polynomial decoder](unified.py) uses the same four coefficient vectors with zero padding and exact rational cardinal weights for the four core counts $S$,

$$c(s)=\sum_{a\in S} c_a\prod_{b\in S,\ b\ne a}\frac{s-b}{a-b}.$$

At any measured core only its own vector survives. This single vector-valued cubic contains the same information. The [decoded values](results/polynomial.tsv) differed by at most $2.33\times 10^{-10}$ inverse centimetres due to floating-point summation. Code lengths are conditional on both decoders being available. The algebraic rewriting saves no bytes.

- **Adding related ions.** In [32 nested orders](results/ladder.tsv) (seeds 120800–120831), mean savings of family sharing over individual fits at 1, 2, 4, 8 and 13 ions were 0, 1.00, 7.44, 28.00 and 55 bytes. These orders overlap. Some individual prefixes lost bytes. In a secondary [999-draw control](results/random_groups.tsv) (seed 120993), the best size-matched random grouping cost 471 bytes and the median cost 585. Give each grouping free membership information. The ions differ in range and coverage, so this is a falsifier with limited exchangeability.
- **New ion from a known family.** Fit a fixed four-coefficient model on other ions, with no residual channel. The withheld ion's discovery scale is used only for evaluation. At normalised RMS ≤ 0.10 over the full withheld ion, [9/13 passed](results/transfer.tsv) with family sharing, 1/13 with a pooled fit and 2/13 with the bare term. Removing training lines with any reported line reference shared with the withheld ion and recomputing training scales still gave 9/13, median 0.0491. Missing reference identifiers and common measurement pipelines may conceal dependencies.
- **Unseen family.** In a post-hoc [withheld-core check](results/new_core.tsv), fit a quadratic through the three available families' coefficient vectors. Only 3/13 passed. This changes both available information and the interpolation problem. It tests one specific extrapolation strategy. It places no lower bound on other theories.

## The two stellar samples

[Parsons et al., Table 2](https://arxiv.org/abs/1706.05016) contributed 26 eclipsing white dwarfs in 25 systems. Keep both members of CSS 41177 together. [Raddi et al., Table G.1](https://arxiv.org/abs/2502.01285) contributed 50 photometric radii and temperatures with Hα+β gravitational velocity shifts. Keep the current WD 1544−377b row over its historical duplicate and omit the alternative 1426−5716a fit. Use the spectroscopic velocity shifts directly. Redshift-derived masses would leak the answer.

[stars.py](stars.py) inverts the [cold white-dwarf approximation, equation 4](https://arxiv.org/abs/astro-ph/0201309) in solar units, $R=0.0112\sqrt{u^{-1}-u}$ with $u=(M/1.433)^{2/3}$. Predict eclipse masses or $GM/(cR)$ in km/s and multiply by $\exp(b_0+b_1(T-15000)/10000)$. Fit log residuals on discovery stars only. [Test fractional RMS errors](results/stars.tsv) for cold, shared and separate fits were 24.7%, 13.7% and 15.1% for five eclipse stars and 15.5%, 14.0% and 13.1% for ten velocity shifts. The direction reversed.

A first shuffle (seed 120702) gave competitive results. In [999 further permutations](results/stars_control.tsv) (seed 121319), shuffle individual training targets within method, keep the binary intact and leave the physical prior and test data fixed. The resulting separate fits matched or bettered the original RMS with corrected frequencies 0.715 and 0.370 respectively. The shared fit gave 0.603 for both. Neither calibration earns a predictive claim. Temperature, atmosphere models, radius uncertainty, selection and within-study correlations limit this experiment. The mass-radius relation already incorporates both quantum statistics and gravity.

## Frozen H-ASA and full archive

[extend.py](extend.py) reconstructs the original two directors on their ten development tasks and checks their files byte for byte before scoring. No new tasks enter director training. The [split manifest](results/splits.tsv) uses seed 90311 and approximately 60/20/20 discovery, validation and test groups. The original algorithm has access to all input coordinates. Some measurement sources span groups. This evaluates conditional completion, with the stronger source exclusions above reported separately.

| Joint validation and test RMS passes on 15 new tasks | e = 0.03 | e = 0.10 | e = 0.30 |
|---|---:|---:|---:|
| Formula | 0 | 2 | 4 |
| Graph | 0 | 0 | 3 |
| Hybrid | 1 | 3 | 3 |
| Frozen H-ASA | 0 | 1 | 4 |
| Accuracy first | 1 | 4 | 6 |

The [prediction log](results/predictions.tsv) includes a group-sign refit for each task (seeds 127628–127642) with the real test targets preserved. All controls gave zero passes. One draw per task is a sanity check. At e = 0.10 the frozen director passed only B III and now has 6/32 passes including earlier evaluation tasks. The supplied orbital correction is a separate experiment. The frozen algorithm did not discover it.

For the 1,083 added measurements the [direct graph option](results/sizes.tsv) needed 912 bytes and the routed option with fallback needed 905. At e = 0.10 over all 42 tasks and 12,663 values, direct costs 4,562 bytes and [H-ASA with fallback](results/combined.bin) costs 4,305. Replacing 801 bytes for the new ions by 408 plus a version byte gives [unified.bin](results/unified.bin) at 3,913 bytes. All values decode within their individual limits. The [input archive](results/design.bin) adds 69,332 bytes in each case, making the final comparison 73,245 vs 73,894 bytes. The earlier, smaller 27-task archive totalled 3,400 target bytes. More observations increased total cost. Related observations made it worthwhile to share the correction.

All these costs exclude software, analyst time, instrument equations, physical constants and the search that produced the candidate library. For example, charging over 55 extra bytes for implementing the family rule relative to independent fits could reverse that comparison. We established neither a global shortest program nor an irreducible physical residual.

## Reproduction

Run inside this directory in a checkout of the branch. We used Python 3.12.16, NumPy 2.3.5, SciPy 1.17, pandas 2.2.3, one CPU thread and ReportLab 4.4.10 for the optional brief. The script fetches two pinned SAN files on first use, verifies their hashes and works in a temporary folder. The second command also checks [source hashes](INPUTS.sha256) and re-extracts the sample with curl and pdftotext. If a live source changes, prefer the archived snapshot to reproduce this version. Laboratory inputs are transcribed in studies.tsv in both runs. Binary equality can depend on library versions.

```bash
nohup bash replay.sh >check.log 2>&1
nohup bash replay.sh raw >raw.log 2>&1
nohup env PYTHONPATH="$PWD/..:$PWD/../..:$PWD/../../deps" python unified.py --decode >decoded.tsv 2>decode.log
nohup python report.py >pdf.log 2>&1
```

Both replays matched all stored results. [audit.py](audit.py) independently rescored 630 test rows, decoded the laboratory programs, checked 12 spectral streams against the wavelengths and refit the stellar calibration. [Results](results/verification.txt) preserve the negative controls. [Protocol](PROTOCOL.md) records the initial plan. The polynomial, leave-family-out test, random partitions and extended stellar permutation checks were added after the primary comparisons.

## Open question

- **Goal** — Determine whether one constrained physical rule can predict a new regime more economically than a collection of accurate local descriptions.
- **Where I stopped** — The laboratory comparison supplies both response laws. No observation here distinguishes theories of how the gravitational field itself behaves quantum mechanically. Unrestricted single programs can contain the specialists.
- **Clues toward a solution** — Family sharing saves bytes and transfers to related ions. Writing one cubic preserves that information but leaves the behaviour at other core counts undetermined.
- **Likely unlock** — Specify competing theories that make different predictions for the same new observable. Fix the costs of the decoder, domain information and permissible corrections before scoring. Replace the current polynomial when a physically constrained alternative predicts an excluded family without its fitted constants.
- **Smallest discriminating experiment** — Freeze the rival predictions and error model for an independently sourced fifth ion family before reading its wavelengths. For gravity, require a shared experiment in which the rival physical models predict detectably different outcomes. More precise estimates of the same calibration alone cannot guarantee that distinction.
