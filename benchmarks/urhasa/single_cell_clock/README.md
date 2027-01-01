# Do dose and time share a biological clock?

**The tested shared product clock failed.** Holding out a concentration at both times, the clock increased RMSE by 0.02715 over dose alone (95% paired compound bootstrap 0.02203 to 0.03267). It lost on every one of 39 compounds. Time still carried information. Dose-dependent changes with time were reproducible in a subset. These results concern pseudobulk expression in this particular screen.

Read the [five-page student practical](Single-cell-clock.pdf) or inspect the [numerical report](verification.json). [Frozen hypotheses](PROTOCOL.md) preceded expression analysis and the [diagnostic plan](CHECKS.md) followed the primary results. SAN source modules were left unchanged. The study uses the native Python interfaces in a new benchmark. There is no external GAME or clinical validation claim.

## Run the experiment

From the root of the urhasa-single-cell-clock branch, on Linux with Python 3.12, bash and GNU coreutils, run in a fresh environment. To download just the relevant paths, a sparse clone can select san and benchmarks/urhasa/single_cell_clock. All inputs for the replay are in this checkout.

```bash
d=benchmarks/urhasa/single_cell_clock
python3 -m venv .venv
source .venv/bin/activate
nohup python3 -m pip install -r "$d/requirements.txt" > install.log 2>&1
nohup bash "$d/replay.sh" clock-run </dev/null > clock.log 2>&1 &
job=$!
wait "$job" && tail -n 1 clock.log
nohup python3 "$d/student.py" clock-run > example.txt 2>&1
cat example.txt
```

The final message should say all prediction hashes and result files match. The output directory must be new. The same-seed replay matched byte for byte here (Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, BLAS threads 1, about 48 seconds, 221 MiB peak RSS and 98 MiB scratch on this worker). Different BLAS or compression versions can change bytes. Inspect any discrepancy numerically before drawing conclusions. The original prediction hash manifest is immutable. The replay writes scores before checking those hashes so both sets can be compared.

Follow [one worked prediction](student-example.txt) after replay. Try adding --compound S1090 --gene HSP90AA1 --rep 2 --dose 1000 to student.py. Use a gene in that source panel. The union contains genes that may be unavailable in a given split. For example ACTB is absent from the pooled replicate 1 panel. The reader refuses missing or ambiguous names. Paper source is [LaTeX](Single-cell-clock.tex), build twice with pdfLaTeX.

## Study population and independent checks

[Srivatsan et al., Science 367 (2020) 45–51](https://doi.org/10.1126/science.aax6234) already studied whether HDAC inhibitors changed speed or magnitude. We used [sci-Plex 3, GEO GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378), part of GSE139944. We applied no MNN alignment or cell-cycle regression. The article reports 48 compounds for the follow-up. The released annotations supplied 47 distinct non-vehicle A549 treatment IDs with both visits, four doses and two replicate labels. No unavailable treatment was imputed.

The full 3,096,224,606-byte compressed matrix was streamed through aggregate.c. We checked all 799,317 annotated columns against barcode and sample, 110,983 genes including 58,347 human genes and 1,007,419,688 nonzero entries. All 756 aggregated all-species UMI totals matched metadata. The 752 treated blocks each represented one well. Vehicle wells were pooled within time and replicate (16 at 24 h and 4 at 72 h for each replicate). Of 113,735 treated cells in 47 compounds, 99,704 in 39 passed the primary complete-grid filter. 5,857 vehicle cells were used. At five cells per block 111,532 in 46 remained. This filter uses availability across all conditions and may select survivors.

To independently rebuild the aggregate panel from GEO, allow roughly 4 GB disk, GCC, gzip and curl. This is optional.

```bash
nohup bash "$d/rebuild.sh" clock-raw </dev/null > rebuild.log 2>&1 &
```

The rebuild enforces [source hashes](sources.sha256). The compact panel stores raw gene totals and counts of detecting cells for the 334-gene union and six permitted 256-gene index sets. Use the training panel only. Normalisation denominators include **all** human genes. The control-only RMS changes from 24 to 72 h were 0.538 and 0.453 with cosine 0.936 on the pooled rep1 panel. This large shared shift can reflect culture or processing. Matching controls helps, while dose-dependent batch effects could survive.

## What the programs actually did

* **urH-ASA** used UrHASA.fit on ARITHMETIC and POLAR with a 60,000 search budget and max_ops 5. We supplied the log transform, arithmetic expression x+b*u and speeds. The writer translated the expression and its inverse, checked exact formal identity and compared against the independently computed coordinate within 1e-14. It did not discover the clock family from biology. See [graphs and parameters](results/writer.json).
* **H-ASA** ran HASAOrchestrator with a new ShiftWorker for one cycle inside each training dose split. For each compound and gene, the predictor is zero-centred Gaussian kernel ridge regression. Dose distance is measured in decades divided by 0.85. The two-coordinate alternative adds a time distance of one. Ridge is 0.25. Within each source replicate, hide a second complete dose at both times to construct inner predictions. Among five rotating groups of compounds, two fit the correction, one selects b on inner errors and screens the correction, one feeds the confirmation gate and one receives outer predictions. Held compounds still use their own available dose profiles. This tests missing conditions for known compounds. Struct bits 4 and 10 searched candidates are gate settings, not a full code length for biology.
* **SC** used SemanticComposer.compose_numeric with compound groups, the selected clock as baseline and the difference between the two-coordinate and clock predictions as its one available feature. Of 40 overlapping choices, 39 chose b=0, one chose 0.25, 33 SC fits accepted internally and 32 passed screening. All proposals hit the H-ASA effect-suppression veto and one also failed the MDL check. On veto the adapter returns dose-only. The veto erased a small mean improvement. We kept the gate as shipped.
* **Evaluation** froze predictions for 28 outer splits per endpoint before scoring. Every fold excludes the entire held row, column or their union for all compounds. Targets and matched target vehicles come only from the opposite replicate. The source replicate for the held condition appears solely in the same-condition reference after freezing. Each direction is a separate fit. The two labels are experimental replicate labels and cannot support inference across donors. Neither time is used for speed learning when that time is withheld. The time-only and reverse-clock comparators provide controls.

## Predictions versus expectations

RMSE in log2(1 + 10,000 × gene UMIs / human UMIs) relative to vehicle. Positive differences favour dose alone. Intervals are percentile paired bootstraps of 39 compounds with both directions and all conditions kept together, conditional on trained models and common controls. These are descriptive across the compounds tested.

| Hidden block | Dose | Product | Two coordinates | Product minus dose, 95% interval | Product wins |
|---|---:|---:|---:|---|---:|
| Dose | .28061 | .30776 | .27809 | +.02715 [.02203, .03267] | 0 |
| Time | .30894 | .31028 | .28142 | +.00134 [−.00539, .00920] | 30 |
| 72 h | .30386 | .31245 | .27983 | +.00859 [.00076, .01788] | 19 |
| 24 h | .31394 | .30809 | .28299 | −.00585 [−.01295, .00108] | 36 |
| Both | .30240 | .31539 | .29395 | +.01300 [.00819, .01814] | 3 |

The product clock missed the 5% margin versus two coordinates on held doses (+10.67%). It also failed to improve on dose or zero (.30627) across held times. The large losses on S1085 and S1090 outweighed more frequent small improvements on time transfer. Dropping a single compound can reverse the pooled time comparison. The held-dose disadvantage persisted across all prelisted follow-up bandwidth and ridge checks, deletion of any one compound, interior doses only (.27448 vs .23209), relaxed filter (.36774 vs .33689) and detection fraction (.08878 vs .08281). The detection analysis uses the same cells and genes and is depth sensitive.

Held-dose RMSE for selected b, ungated SC and gated fallback was .28065, .27892 and .28061. A follow-up additive model f(d)+a(t−48)/48 using the sum of Gaussian dose and linear time kernels scored .28366. Dose-only and two coordinates were close. The separate-axis model improved on dose alone for only 19/39 drugs and suppressed variation (prediction SD / observation SD .498). It cannot establish two independent biological dimensions.

## Attempts at falsification

* **Dose correspondence.** Apply one random dose permutation per compound to the time-transfer comparison, shared across directions. The observed dose-only RMSE .30894 was below all 999 permutations (median .34399, plus-one p=.001). This tests correspondence, not the product law.
* **Shrinkage.** For a held time or joint split the training kernel is unchanged and the cross-kernel gains the factor exp(−1/2). The entire improvement for two axes there is shrinkage. After matching that factor, product and dose-only time RMSE are .28532 and .28142. No direction of time was learned.
* **Interaction, exploratory.** Compute 72 h minus 24 h within each dose and subtract the across-dose mean within replicate. The replicate cross-product averaged .00878 [.00197, .01770] in squared log units, positive for 23/39. A dose scramble in one replicate with paired times gave p=.001 (999 permutations). S1085 and S1090 account for 59% of the signed sum. Alignment of the time increment with a one-decade dose increment at 24 h was .00186 [−.00141, .00505]. This analysis uses all conditions. Shared dose-specific technical effects and related compounds limit inference.
* **Recovery.** Under the assumed GP model with noise variance .25, 100 independent synthetic panels per truth gave 1,955/2,000 correct unit and 1,854/2,000 correct zero inner selections. Within-panel selections overlap. This checks the selector before SC and the gate under matched assumptions.

## Files and metric definitions

The [primary scores](results/log20.tsv), [five-cell filter](results/log5.tsv), [detection](results/detection20.tsv) and accompanying raw TSV.GZ files use one row per compound, test condition, source and model in the raw files. The peak column is the largest absolute error over genes in a block. q99_abs in the primary tables is the 99th percentile of these block maxima. Code and traces retain zero, copy where possible, dose alone, each fixed speed, reverse, time alone, separate coordinates and same-condition reference.

[Supplementary diagnostics](results/effects.tsv) are post hoc. Probability scores use a shared Gaussian SD proxy equal to each compound's training RMS with a 0.05 floor. No uncertainty model was tuned. PIT deciles, NLL, 90% coverage, sign flips (strictly opposite signs), effect SD ratio, response slope of prediction on target, absolute 95th-quantile ratio, group bias RMS and gene-level error tails are included. Exploratory thresholds are absolute error >1 for catastrophic errors, target magnitude (0.05,0.2] for weak and >0.5 for strong. Severity is mean magnitude conditional on catastrophe. Resistance is one minus the rate. Worst group is the worst compound. AUROC counts tied scores at half credit. These thresholds carry no clinical interpretation. Gene expression differences are noisy measurements without mechanism labels.

## Open questions

**Goal** — determine whether there is a transferable latent biological clock. **Where the test stops** — two visits identify no freely learned time law under whole-time holdout. Pseudobulk misses changes in joint cell-state distributions. This does not measure minimum description length over all representation languages. **Clues** — interaction is concentrated, temporal errors asymmetric, and the separate-time residual helps slightly. **Likely unlock** — an independent dataset with three or more visits, repeated doses giving equal exposure, plate-level replication and compound-family holdouts. Precommit a comparison of speed, amplitude and mixture changes. Fit on two visits, hide another visit and entire doses, and reuse the synthetic controls under misspecification. Freeze the gate before independent confirmation.

The scripts separate data preparation, predictors, frozen outputs, scoring and supplemental diagnostics. The native adapter isolates imported SAN modules to avoid unrelated package initializers. All benchmark additions are scoped to this directory.
