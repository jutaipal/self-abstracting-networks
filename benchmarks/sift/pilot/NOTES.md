# SIFT pilot findings

**Demonstrated on historical time series.** Adding publication hints did not yield a consistent gain. Neither arm produced a finding that passed the joint predictive and compression screen. No claim of novelty.

[Summary](summary.json) · [Raw numerical packet](review.zip) · [Search strings](searches.json) · [Code and limits](../README.md)

## What ran

The two CPU queues used two logical CPUs each, with one thread per fit, on Python 3.12.16 and NumPy 2.3.5. The base was SAN `0bba98e02d6df2c205dac132d0d1d875520a0c2a`. The pre-run plan is `34020bbe392f6a6109522628661ee28c5888577f` and the numerical engine is `9b465b1ef698f42cf1aefdb9c0109322f1b543c9`. Pilot horizons were 1, 6 and 12 sampling steps. Per-task seeds are the first seven hex digits of SHA-256 of the common series and horizon key. Each arm had identical widths and steps. The catalogue had 3,648 entries. Five automatically selected series joined six pinned datasets. No records from the user's workstation were accessed.

The restricted executor used pinned GitHub file contents and public search title snapshots in an offline cache. [These are the actual pilot search strings](searches.json). The cache has the normalised Crossref topic keys required by the launcher. The exploratory prior searches were method-directed and had **no publication cutoff**. This pilot tests the local algorithm, not the live Crossref response or the value of genuinely prospective knowledge. The 12 separate review queries were issued after the first scores were frozen. The replay used the same immutable title snapshots. Live runs on Linux use the documented Crossref filters. Network accessibility, publication coverage and CUDA execution on the workstation are unverified.

## Outcomes

| Measure | EKI off | EKI on |
|---|---:|---:|
| Lower future error than other arm | 13 | 9 |
| Lower error than all three applicable conventional baselines | 18 | 18 |
| Lower conditional code length than best conventional baseline | 0 | 0 |
| Final nonlinear revisions retained | 0 | 1 |
| Memory improved the linear control | 20 | 10 |
| Memory worsened the linear control | 8 | 12 |
| Replay fit CPU seconds, including negative controls | 23.7 | 30.4 |
| Peak worker MiB | 79.4 | 79.4 |

There were 11 ties across 33 pairs and the median relative improvement was zero. Of 33 paired tasks, 30 received nonempty hints. The single retained nonlinear revision, for the ocean series at horizon 12, beat the strongest baseline in RMSE by about 12.95% and still cost 1,176 extra bits. Even the closest conditional compression result was 304 bits more expensive than the baseline. The result argues for measuring prediction and storage separately. Overlapping horizons, related domains and short series prevent treating 33 pairs as 33 independent replications.

The planted bilinear term was recovered and one shuffled control was rejected. The separate rotated controls and all unsuccessful proposals are retained. All 66 model–residue pairs decoded exactly. A deliberate termination of the orchestration process triggered the watchdog. A completed checkpoint retained its modification time. A fresh launcher replay gave byte-identical scores and paired comparisons. The resource checks also exercise simulated low RAM, low disk and quota exhaustion. A single negative control cannot establish a false discovery rate.

## Scope and next test

**Goal.** Persistent reusable structure that shortens future encodings and improves prediction. **Where this stopped.** The deployed equations did not pay for their coefficients on short holdouts. Equal numerical lags may have different physical meanings. **Clues.** The linear transfer comparison had both gains and losses. **Likely unlock.** Learn dimensionally compatible, reusable rules with amortised coding and charge the rule dictionary as well as each use. **Smallest discriminating experiment.** Freeze one dictionary on a source panel and test an independently acquired series with a matched shuffled dictionary, before any new selection. Do not recycle these test periods as confirmation.

This is a systems pilot. It does not evaluate PWM500, cross-domain biological transfer, semantic grounding, the urH-ASA writer or arbitrary scientific file formats. The retained residuals might still contain regularities. The feedback from residual inspection is a question for new data. It is not new evidence on the current data.

The ZIP SHA-256 is `2c10e1a1f5a28d57069cb61c4b5d8151cc931adf6609d4669375b446ec8b3b1a`. It contains metadata, fit traces and numerical results. Input CSVs and reversible residue streams remain in temporary storage. Recreate them from the pinned source files and the archived title snapshots if needed.
