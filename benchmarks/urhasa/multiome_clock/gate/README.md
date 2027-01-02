# When can H-ASA accept a correction with low predicted variation?

**Keep the native gate.** urH-ASA expressed the exact criterion for reducing squared error. A prospective test on a separate mouse dataset showed why that criterion alone is insufficient. The strongest apparent opportunity passed on both available training days and failed in every library of the unseen day. Scaling helped in a follow-up. It also admitted one extra matched-null example.

2 January 2027 · urhasa-single-cell-clock · [Machine-readable audit](summary.json) · [Original analysis](../README.md) · [Research brief](SC-corrections.pdf)

## What the metadata fix changed

The group prefix in [GSE223041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223041) differs by day. [The validator](../eb_ids.py) requires one exact ID from a fixed table for each of GSM6938498–GSM6938504. Day 2 has Mouse_ and days 4 and 6 have CDMI_. All seven passed, and 77 invalid combinations failed. Each individual HDF5 file contains both feature types with a shared column index. We count each paired barcode once within its library. The counts below use the individual matrices and our filtering. The GEO summary describes a smaller processed set. No equality with the authors' final analysis set is assumed.

[QC](embryoid.tsv) gives 15,514 input columns, 15,183 retained at 500 counts per assay and 13,947 at 1,000. NumPy warned about loss of HDF5 dtype metadata on export. [The audit](audit.py) recomputes both depths from all original columns and verifies all retained barcode bytes, their order and sample identity.

The original [two-cohort run](rerun/scores.json) used all other days to estimate maps. EB clock MAE was 2.312 days for RNA and 2.533 for ATAC against 2.000 for the training mean. Three time labels permit just six permutations. Within-library adjusted clock correlation averaged .338 against .022 for depth-matched shuffling. Full ridge improved over rank one at all days in both directions. Mean R² rose from 1.13% to 2.15% for RNA to ATAC, and from 1.47% to 3.12% for ATAC to RNA. The originally planned EB-to-neural SC transfer raised neural R² in both directions but H-ASA abstained. Neural outcomes were already known. The test below reverses the studies and reserves libraries for decisions.

## What was learned and what was supplied

Let b be the rank-one map, e = y − b its error and d the change suggested by Semantic Composer (SC). The supplied loss comparison is the decrease in squared error. Given addition, subtraction and multiplication, [urH-ASA](rule.py) found the equivalent term d × (e + (e − d)) in 655 attempts, 22 writer bits. An independent integer grid and direct floating-point loss comparisons check the result. [A second search](local.py) recovered multiplication from the paired contrast of squared losses. The loss, feature family, margins and vetoes are design choices. The writer did not infer them from cells.

For a positive multiplier a and a nonzero correction, define k = ⟨e,d⟩ / ‖d‖². Summing the learned term gives

$$
\|e\|^2-\|e-a d\|^2 = a\|d\|^2(2k-a).
$$

Thus acceptance reduces squared error exactly when **k > a/2 in the target**. A target lower bound L on k would certify any 0 < a < 2L. A confirmation estimate alone supplies no such bound under unknown shift. As a counterexample keep every observation before testing fixed and replace the test residual e by −e. The two gains sum to −2a²‖d‖². At least one is negative. The actual day-2 failure needed no sign reversal.

For an exception that preserves all native approvals, the increase in null approval probability is exactly the null probability of that exception on native rejections. If alternative data have support only where the null also has positive probability (more precisely, absolute continuity), any exception with positive power there incurs some null probability. A small error budget is achievable under assumptions. Unchanged false positives require a stronger certificate or abstention.

## Independent study, fixed rule

[Design](PROTOCOL.md) at 5008939b · [neural calibration](LOCAL.md) at 52d7626f · [decisions and prediction hashes](results/predictions.sha256) at 305a6a39 · [held scores](results/tasks.tsv) at 3478baf0.

* Use [GSE276058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE276058) mouse neural data to train SC on out-of-visit predictions in each direction, 256 nuclei per visit, grouped by visit. Input is the difference between full and rank-one ridge predictions. The learned SC functions transfer between studies. Estimate map coefficients separately in the recipient study.
* Reserve all EB libraries of day 2, 4 or 6 in turn. Use replicate 1 from each remaining day to select 128 features per assay and fit both maps. Screen on other libraries of the earlier training day, confirm on other libraries of the later day. No held day contributes to fitting or decisions. Each assay is centred within library after removing depth trends. This evaluates relative variation in a paired population. Test targets define the centred labels. It does not evaluate absolute imputation for a single isolated cell. Upstream peak definitions, processing and shared biological origins remain potential sources of dependence.
* [decide.py](decide.py) calls the native Tier0Gatekeeper on 256 nuclei per library, grouped by nucleus. The experimental exception needs suppression as the sole hard block and positive reported net MDL. Only a pre-existing negative-effect warning can accompany suppression, and its sign error rate must not rise on confirmation. Also veto overfit warnings, a >1% relative rise in the 99th percentile absolute error or a >0.001 absolute rise in errors above three scaled units. The exception is external. The MDL statistic belongs to the proposal and does not price this policy itself.
* Require positive screen and confirmation gains. The original neural calibration floor of 3.2% exceeded all 16 development gains. Keep that negative control. The second policy uses the largest standardised matched-null draw from 16 × 1,999 neural permutations, 4.10116, as a cutoff in both libraries or library groups. Both policies require a one-sided add-one confirmation p ≤ .05/6 from 3,999 draws.
* Match adjacent nuclei by the rank-one coordinate within library and joint depth quintiles. Independently swap their complete residuals. For a pair, the residual difference dotted with the correction difference, divided by total entries, gives a signed contribution to the centred gain. The exact randomisation SD is the norm of these contributions. The z score measures alignment. Multiplying a correction by a positive constant leaves that z score unchanged. This explains why it cannot protect against an excessive step.
* Under conditional exchangeability of the matched pairs, each primary rescue is contained in a level .05/6 event. The union bound gives at most .05 family-wise probability of any added rejection of a true alignment null across the six primary tests. Approximate matching and nuisance estimation can violate exchangeability. The bound concerns the confirmation pairing only. It says nothing about unseen-day harm, gene discovery or the later exploratory analysis.

## Results before changing amplitude

Average over libraries, then over the six direction-by-day comparisons. A harmful acceptance fails to lower the mean MSE in its held comparison. Gain is the average of per-library fractional decreases versus rank one. Full ridge and unguarded SC are always used for their respective rows.

| Rule | Used | Harmful | Mean R² | Relative MSE decrease |
|---|---:|---:|---:|---:|
| Rank one or native H-ASA | 0 | 0 | 1.320% | 0 |
| Drop suppression alone | 0 | 0 | 1.320% | 0 |
| Absolute gain floor | 0 | 0 | 1.320% | 0 |
| Local rule | 1 | 1 | 1.172% | −0.150% |
| Screen only | 2 | 1 | 1.201% | −0.121% |
| SC without a gate | 6 | 3 | 1.577% | +0.264% |
| Full ridge | 6 | 0 | 2.182% | +0.875% |

The local rule accepted ATAC to RNA for day 2. Screen and confirmation gains were 2.19% and 2.80% with p=.00025 on confirmation. Predicted spread on confirmation was only 26.6% of observed spread, up from 14.9% for the baseline. Error increased 0.87%, 1.09% and 0.74% in the held libraries. The average sign-error rate for strong negative outcomes rose 0.67 percentage points, q99 rose .0204 and the >3 error rate rose .044 percentage points. Repeating at 1,000 counts still admitted the harmful correction. Reversing screen and confirmation admitted none. See [per-library diagnostics](results/libraries.tsv), [per-feature scores](results/features.tsv) and [all variants](results/policies.tsv).

[Null controls](results/controls.json) use 999 allocations per comparison per family, with separate reference draws. Native and local each accepted 0/11,988. Four screens already failed, leaving 3,996 eligible draws. Matched swaps preserve pair means and therefore can preserve signal. The second family centres each pair at the baseline with random orientation. These simulations share screens, cells and reference distributions. They are not independent biological observations.

## Exploratory scale test

The [follow-up plan](AMPLITUDE.md) was fixed at 3eb7b3c2 **after** seeing the primary failure. Estimate k twice by fitting on one training day and predicting the other, swapping their roles. The panel and RMS scales are shared within the two training days. Set a to the smaller estimate clipped to [0,1]. This maximises the smaller of the two normalised gains 2ak − a² on that interval. No confirmation data choose a. Repeat with ranks 129–256 per modality, disjoint within a fold. Both panels use the same nuclei.

| Panel | Accepted | Harmful | Gated gain | Scaled SC alone | Half SC alone | Full ridge | Added null decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 3/6 | 0 | 0.358% | 0.771% | 0.998% | 0.875% | 0/11,988 |
| Next 128 | 4/6 | 0 | 0.134% | 0.309% | 0.342% | 0.060% | 1/11,988 |

The failed day-2 arm changed from a 0.900% MSE increase to a 0.920% decrease with a=.47955. Every accepted library comparison improved MSE, while six of the 17 showed a small rise in large errors. Simple halving was motivated by the failed primary arm. It beat the scaled gate on both panels. The gate missed useful corrections. [Scores](results/scale_tasks.tsv) and [details](results/scale_libraries.tsv) include rejected candidates.

The extra event was a matched swap on the second panel, RNA to ATAC with day 6 held out, zero-based draw 350, z=4.16495 and p=.00025. Native made zero approvals. None passed in the centred-null family. The matched event is a false alarm about within-pair alignment, not proof that all association in the shuffled data vanished. Its existence prevents claiming zero extra false positives. No further threshold was tuned.

**Goal.** Accept useful corrections while bounding new errors. **Where this stops.** The unscaled policy failed transfer. The scale rule is exploratory, with one additional matched-null approval. **Clue.** In day-2 RNA prediction the held optimum was .399–.431 even though both confirmation and screen favoured the full correction. **Next discriminating test.** Freeze the scale rule and simple half step against direct ridge in another independent multiome time course. Require a prespecified acceptable difference in false-positive rates, account for shared donors and libraries, and assess rare cell types and tails before changing defaults. Neither uncertainty calibration nor mechanistic identification is established by this point-prediction study.

## Replay

From the repository root use Python 3.12, GCC, curl, gzip, coreutils and a fresh working directory with about 18 GB free. The CPU scripts use one BLAS thread. Use the dependency pins in the parent directory.

```bash
d=benchmarks/urhasa/multiome_clock
nohup python3 -m pip install -r "$d/requirements.txt" > install.log 2>&1
nohup bash "$d/gate/run.sh" data-multiome rerun-gate > gate.log 2>&1 </dev/null &
job=$!
wait "$job" && tail -1 gate.log
```

For prepared data, append the argument `prepared` after the two directories. For previously generated outputs, use `verify`. The full run rebuilds source panels and checksums. The primary predictions, scores, decisions and scale outputs matched on two seeded runs here. The verification command checked both studies' frozen hashes, output tables and [raw null draws](results/draws.npz) plus [scale draws](results/scale_null.npz). Binary predictions regenerate locally. Changes in BLAS or library versions can affect identity. The PDF can be rebuilt with ReportLab 4.4.10 and `nohup python3 "$d/gate/brief.py" > brief.log 2>&1`.
