# Do RNA and chromatin tell the same time?

2 January 2027. Extension of [the dose experiment](../single_cell_clock) at d6c7772. The **mouse neural series** is the completed study here. See [design before scoring](PLAN.md), [primary results](baseline/scores.json), [post hoc diagnostics](FOLLOWUP.md) and [student practical](Multiome-clock.pdf). SAN implementation files are unchanged. This benchmark calls the actual urH-ASA, Semantic Composer and H-ASA through the preceding study's Python adapter.

## Findings

The two readouts track collection time across samples. Their agreement within visits is weak. A rank-one linear translation leaves reproducible predictive structure, but the fraction of cell-to-cell variation predicted across assays is small.

| Held-out collection | RNA | ATAC | Equal average | Log depths | Training mean |
|---|---:|---:|---:|---:|---:|
| Sample MAE, days | .737 | .918 | .788 | 2.761 | 3.071 |
| Interior visits only | .292 | .586 | .418 | 2.625 | 2.190 |
| Mean individual MAE | 1.496 | 3.277 | 1.888 | 11.893 | 3.071 |
| Sample MAE at 1000 counts per assay | .626 | 1.138 | .855 | 3.870 | 3.071 |

For RNA, 15 of all 40,320 permutations of visit labels gave error at least as low as the actual ordering. Each label applies to the entire visit. This association can include batch. Day 10 was predicted at 7.15 days by RNA and 6.36 by ATAC. Averaging assays gave no improvement over RNA overall. The depth-only baseline is unconstrained and extrapolates wildly at the nucleus level.

| Within-visit target | One direction | Full ridge | Shuffled full | Full, extra technical control |
|---|---:|---:|---:|---:|
| ATAC given RNA | 2.24% | 3.43% | −1.50% | 2.12% |
| RNA given ATAC | 2.36% | 3.35% | −1.96% | 2.18% |

Values are the arithmetic mean of within-visit R² relative to zero residual, over eight equally weighted visits. Full beat rank one at every visit in both directions, including with stronger controls. At 1000 counts per assay, full-map performance was 4.75% and 4.76%. The stricter subset overlaps the original. The exploratory rank sweep flattened around 8–16 directions. Selecting an optimal rank would require independent data. A nonlinear scalar state could give a higher-rank linear map, so this does not prove a minimum number of biological variables.

The adjusted same-cell clock correlations average .054 versus −.016 in matched permutations (six positive visits, two negative, plus-one p=.005 over 199 shuffles). The strict panel averaged .147. Library depth can induce correlations and the conditional shuffle is approximate. ATAC was closer to its final state in all six interior visits. The mean gap varied from .082 to .329 depending on progress definition and filtering. There is no identified delay in hours and no direct evidence for causality.

## How it works

Source [GSE276058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE276058), de la Porte et al., mouse [GSM8490462](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8490462) and [GSM8490463](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8490463). The sample metadata map barcode suffixes 1–8 to 0, 8, 24, 48, 72, 96, 168 and 240 h. Single-cell multiome data, one joint library per visit. Original 302,719 × 81,059 matrix with 365,129,575 nonzero entries. Both assays come from the same column. [QC by library](neural.tsv) gives 61,717 nuclei above the inclusive 500 threshold and 41,008 at 1000. The source does not vary drug dose. Restrict conclusions to observational changes in this culture system.

* **stream.c and prepare.py** check matrix dimensions and column identities. Use all RNA or ATAC counts as denominators. Retain autosomal genes outside Rpl/Rps and sum peak counts by midpoint in fixed 100 kb autosomal bins. Bin IDs are nr + 3000 × (chromosome − 1) + floor(midpoint / 100000), nr=22667. RNA ID j is the zero-based jth feature row. Coordinates use the original mouse annotation. The released peaks were already called upstream. This potential use of held observations cannot be undone from the count matrix.
* **cache.py** retains the union of fold feature sets for speed. Selection ranks the variance of training-visit means of square roots of relative counts. Use 128 features per assay. The code verifies the panel against training rows and stores the original indices in NE0.json and NE1.json. Neither prediction direction selects features from its held visit.
* **fit.py and core.py** estimate separate linear readouts of time, weighted equally over visits. Centre by training mean, divide by training feature SD floored at 5% of median positive SD, use ridge 1% of weighted mean squared centroid norm. No clipping. Out-of-visit linear weights on the original time labels have zero at the held label. Reassigning the time labels is exact for this smoother. Endpoint progress uses first and final means alone as anchors. It is a separate description, with no time held out at the endpoints.
* **Within-visit maps** predict relative cell differences. Remove the intercept and linear and quadratic log depth within each library, separately per assay. Scale by pooled training RMS with a 10% median floor. With unit ridge, whiten the cross-covariance by the regularised source covariance and truncate its singular expansion for the reduced-rank reference. Each test nucleus is excluded from fitting the maps. The held source population defines its own centring and target measurements define centred labels at evaluation. This is a paired population exercise, not absolute imputation of an isolated cell.
* **score.py** reports mean error, residual scales, sign inversions, target-feature wins, 99th percentiles, rate and severity of errors exceeding 3 scaled units. Negative R² means worse than zero residual. Cell-clock correlation removes both assays' log depth trends. Shuffle within each visit and the intersection of depth quintiles in the two assays, seed 1129 + visit index. The clock null uses 199 shuffles. Map decoys use the first of those shuffles. No uncertainty model or clinical event label is asserted.
* **diagnostics.py** is exploratory. Add both depths and detected feature counts, squares and all pairwise products in each library. This sensitivity includes target quality information. The rank traces agree with direct predictions at ranks 1 and 128. In 24 independent synthetic panels per setting (29100–29123), mean out-of-sample R² is negative for independent noise. Rank 1 gives the highest average for planted rank 1 and rank 8 for planted rank 8.
* **nested.py and transfer.py** reserve one time, use four of seven remaining visits for the maps, then one each for SC, screening and H-ASA confirmation. Each of the last three contributes up to 256 nuclei, grouped by nucleus, subsampling seed 541, SC seed 4819. [The recorded graph and folds](follow/nested.json) show how urH-ASA translated and round-tripped the addition of a weighted correction. SC was given the full-minus-rank-one residual feature. The gate saw one confirmation library per rotation, so its scores are diagnostics. The gate suppressed every proposal on effect-size grounds. It fell back to rank one. SC had 14 improvements, 2 ties and no losses versus rank one. Mean R² over 16 correlated comparisons was 2.40% for rank one and gated, 3.37% for SC, 3.42% for the direct full model. This is a separate comparison from the seven-visit fits. The study supplied the operations and model family. No automatic biological grounding is claimed.

## Rebuild or replay

Use a Linux checkout of the urhasa-single-cell-clock branch from the repository root. Python 3.12, GCC, curl, gzip and coreutils, around 13 GB free scratch. The single study downloads about 1.39 GB. All computation is CPU. Use a new output path.

```bash
d=benchmarks/urhasa/multiome_clock
python3 -m venv .venv
source .venv/bin/activate
nohup python3 -m pip install -r "$d/requirements.txt" > install.log 2>&1
nohup bash "$d/neural.sh" neural-data trial </dev/null > run.log 2>&1 &
job=$!
wait "$job" && tail -n 1 run.log
```

For a prepared panel, run `nohup bash "$d/replay.sh" neural-data trial2 > replay.log 2>&1`. The replay reproduced both frozen prediction manifests, per-nucleus prediction hashes and all score files exactly on this worker. Platform changes can affect bit identity. Preserve discrepancies and compare numerical values before scientific interpretation. The binary forecasts are regenerated locally. Counts remain at GEO. See [original file checksums](sources.sha256) and [prediction hashes](neural-baseline.sha256).

## Open validation

**Goal** — test transfer without refitting the SC correction across studies. **Where the test stops** — the planned second dataset [GSE223041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223041) uses Mouse_ for day 2 but CDMI_ for days 4 and 6. The original strict prefix assertion in prepare.py stopped that separate pipeline. The exact day/replicate suffixes match GEO. That assertion is unchanged pending approval. The NE invocation uses the independent timed neural series only. **Clues** — an apparent ATAC lead changes with the measurement, and the shared residual survives stronger depth controls. **Likely unlock** — validate the mixed names explicitly, replay the seven replicate-labelled libraries and test a frozen correction on an independently reserved cohort. The neural data have now been examined. Use fresh data for confirmation. Consider replicated visits, held lineages and independently defined peaks to separate processing, mixture and molecular timing. Repeating the dose test will require varying dose and time together.
