# What remains outside conventional summaries?

[Plan](../INSTRUMENT_PLAN.md) · [Source URLs and Git blobs](../instruments.json) · [Launch](../README.md) · [Numerical archive](instrument_pilot.zip)

The initial pass read 12 pinned measurement files. Native diagnostics are blind to benchmark targets. Both knowledge conditions share the same eligible time streams and seeds. The native scans and paired graph-training experiment answer separate questions. All results are exploratory.

## Native measurements

| Source | Material retained | Observation | Limitation |
|---|---|---|---|
| [Two proton NMR FIDs](https://github.com/smeerten/nmr_datafiles/tree/80e884825a8025894c28196920e5e01768f54a41/Bruker/Topspin/1D) | Complex samples, including the late trace | 13/74 and 6/41 weaker spectral peaks matched across disjoint halves | One acquisition per file. A stable artefact could also recur. |
| [Time-of-flight profile](https://github.com/cran/readBrukerFlexData/tree/7a7af5a83c64d56d0955a02a34df7d78eb81711d/inst/Examples) | 22,431 integer detector samples before peak picking | 46/53 weaker maxima survived interleaved resampling | Neighbouring samples are correlated. This tests sampling stability only. |
| [MassBank](https://github.com/MassBank/MassBank-data/tree/a35b0885ace0b48a497650695c31893d10a3b032) | Weak caffeine fragments in six published KWR and UFZ records | Three lower-intensity peaks from two KWR files each matched at least two UFZ files within 0.002 m/z | Already picked peak lists. The design was informed by seeing the lists. No inference about discarded raw ions. |
| [CMS dimuons](https://github.com/cms-opendata-education/cms-jupyter-materials-english/tree/fd23734a71b863d944d44f7dbe9c0d0261c5302b/Data) | Muon four-momenta and sidebands from 100,000 inclusive and 10,851 Z-selected records | Recomputed invariant mass modes were 3.09 GeV in both inclusive run groups and 90.75 and 91.25 GeV in the Z-selected groups | 6,030 event IDs occur in both files. They are not two independent replications. |
| [Kepler KIC 10666592](https://github.com/astropy/astropy-data/tree/2601fccf1c13e5ba7cd989dd4ecaee4be739c054/timeseries) | Original aperture flux, quality flags and sky background | Three early dips gave 2.20146 days and a positive held-out dip in the remaining 35% | One target. Background contrast was also nonzero. Quality and missingness excluded both photometry channels from the rolling forecast task. |

The signed complex NMR data use the vendor acquisition lengths and byte orders. The first 128 complex samples are withheld to avoid the initial receiver transient. The transform has no full phase, baseline or group-delay calibration. For the profile and NMR comparisons, weaker means below 10% of the strongest selected discovery peak. Peak overlap is compared with 255 circular shifts, which are descriptive controls with no guarantee of exchangeability. The planted 3.5% line was recovered. A noise-only trace with the same seed did not give a match at that bin. More seeds and physically independent scans are needed for error rates.

[CMS Open Data](https://opendata.cern.ch/record/545) supplies educational event selections. Runs alternate between two partitions in sorted run order. The reference Z mass is about [91.19 GeV](https://pdg.lbl.gov/). The inclusive spectrum retained additional sideband candidates. A smoothed histogram maximum and sideband contrast do not establish a particle or significance. The HAT-P-7 b reference period is approximately [2.204735 days](https://exoplanetarchive.ipac.caltech.edu/overview/HAT-P-7%20b). Benchmark answers are evaluated after the numerical candidate JSON is saved. The software authors knew the reference answers. Do not treat a matching peak as novel.

## Matched forecast benchmark

The pilot used three horizons, two workers per arm, a single panel of eight series and cached source records. Two real NMR channels passed the forecasting gate. The graph models used the first 8,192 in-phase samples after the guard, whereas the native checks retained the complex tail. Both EKI conditions had zero literature hints offline. All 24 paired comparisons tied. All 48 model and residue pairs decoded exactly. This pilot gives no estimate of the value of literature hints.

The external [M4 forecast targets](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca/Dataset/Test) are loaded after closing all eligible panel archives. Each selected equation predicts from the final known origin, without fitting on official targets. Score sMAPE on available registered horizons only. Average within series first and then over series. H1 and W1 at horizons 1, 6 and 12 yielded 3.78% for SIFT, 10.19% for persistence and 4.64% for the seasonal baseline. The latter repeats the prior 24-hour cycle for H1 and uses persistence for W1. This is a two-series partial-horizon check, far too small for a leaderboard claim.

## Availability and reproducibility

Plan and source pins were committed at `5be9de878ce33eaec7ae92c664a6fd53917a2ef6`. The engine is `e4f1ca07ea4ec8a5eeaedcf52498fa380d0ee5b4`. All 21 tests passed, including a missing URL, 404, timeout, then healthy input in the same queue. A missing API key did not stop the local run. An unavailable adviser left the numerical packet unchanged. A simulated CUDA failure reproduced CPU sign flips. This workspace had no CUDA device, so the end-to-end pilot used CPU fallback. The key prompt is optional, with a 30-second timeout. No account was charged for model calls.

To repeat the short comparison use the [launcher](../README.md) with `--instruments --gpu --hours 4 --per-arm 2 --small --panels 1`. For the cached replay add `--offline --cache "$CACHE"`, putting the source files under the exact names in the manifest. Include the hourly and weekly M4 training files as `m4-Hourly.csv` and `m4-Weekly.csv`, and the four survey files `forecast_taylor.csv`, `nab_nyc_taxi.csv`, `fpp3_melb_walkers.csv` and `quantreg_MelTemp.csv` from the [queue](../survey_pilot/queue.csv). Start without cached paper titles. The default live run uses the earlier wall-clock and resource controls. It can skip unavailable inputs, and its panel composition can differ.

The original input files stay in temporary storage. The archive includes the sealed native results, public benchmark scores, sampled forecast panel, model traces, checksums and disclosure of skipped inputs. Its SHA-256 is `0d76a358960c904db49c594a1269851e49eebb88701e7e2c2a44e1f15f4ba610`.
