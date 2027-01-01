# Which Layer 1 features belong in Wave 0?

**Keep the original observation blocks. Offer SC simple views first, including group radii from the reversible peeler. Make the full topological analysis optional.** On this panel, deleting the coordinates the peeler left dormant damaged independent and joint signals. Most of the additional predictive value came from squares, trace peaks and the Fourier spectrum. The measured topological forms added little beyond the groups themselves.

[Protocol](LAYER1_PROTOCOL.md) · [Follow-up protocol](LAYER1_CONFIRM.md) · [Array adapter](layer1_fast.py) · [Separate confirmation](layer1_confirm.py) · [Lean proofs](Layer1Evidence.lean) · [Full numerical results](layer1_results/summary.tsv)

## First check the original task

[Wave 0](REUSE.md) previously used whole-source ingestion, two calibration anchors and grouped Semantic Composer (SC). It had no hyperoval stage. Here “hyperoval” means a covariance ellipsoid in telemetry space. Whiten with a regularised training covariance, then call SAN's `conformal_hypersphere_denoise` in `l2_ball` mode on separate blank controls. Offer the raw radius and positive excess above the resulting threshold alongside the original variables. No observation is discarded. The blanks have the same telemetry law and no imposed drift. This is a benchmark interpretation of the term. It makes no coverage claim about the shell.

On the original three-seed pilot, adding this view, adding group radii, or adding topology-directed features gave [identical rounded output on all 72 held-out blocks](layer1_results/original_check.txt). RMSE stayed at 0.214283 before rounding. Two linear context terms already explained the planted drift. Each method preserved the original 36 shared purchases and 36 rejections because the search inputs were identical.

### Ground truth after deployment

The [Lean exporter](WaveDecode.lean) uses the qualified `Entry.half` price and reads back real payloads before any reference comparison. The [checker](check_transfer.py) verifies the saved truth hashes and computes separate errors against the rounded measurements and the latent integer reference. Both runs gave identical decoded values.

| Codec tolerance | Mean equivalent bits | Shared purchases | Blocks with reference error above one | Values above one, of 55,296 | Largest reference error |
|---|---:|---:|---:|---:|---:|
| 1 | 2,093.79 | 36 | 7 | 19 | 2 |
| 0 | 3,243.96 | 18 | 0 | 0 | 1 |

A tolerance of one on calibrated data can spend the physical allowance twice. Here reserving the whole unit for calibration cost an additional 1,150.17 bits per block. At codec tolerance zero the controller also missed the best deployed model in 17 cases. The [error bound](ReuseDeploy.lean) is conditional on independent bounds for calibration and coding. Test data alone cannot certify a future instrument. [Decoded values](wave_results/decoded.tsv) · [Block errors](wave_results/transfer.tsv) · [Verification](wave_results/transfer_check.txt)

## Whole-block stress test

Use the same [SAN revision](https://github.com/jutaipal/self-abstracting-networks/tree/41801dd5bbe041eac103088316e57b7ab75698a1) as the earlier SC calibration. Its [reversible topological peeler](https://github.com/jutaipal/self-abstracting-networks/blob/41801dd5bbe041eac103088316e57b7ab75698a1/san/hasa/topology.py) uses linear and quadratic coupling and marginal shape to propose groups. Its optional homology analysis measures connected components and loops and proposes derived coordinates. The [discovery and verification theory](https://github.com/jutaipal/self-abstracting-networks/blob/41801dd5bbe041eac103088316e57b7ab75698a1/adversarial_self_abstractor/proofs/DiscoveryVerificationPeelerTheory.lean) motivates preserving dormant coordinates. The [Layer 1 examples](https://github.com/jutaipal/self-abstracting-networks/blob/41801dd5bbe041eac103088316e57b7ab75698a1/adversarial_self_abstractor/proofs/FirstPrinciplesLayer1Theory.lean) motivate testing both local and spectral features.

The new task estimates a common additive measurement offset per independent 3 × 256 acquisition. Each source has eight telemetry channels and a synchronous 256-sample trace. Every batch is processed whole. The raw comparator sees channel means and the trace mean and standard deviation. The local view adds peak absolute deviation and peak first difference. The spectral view adds the maximum non-DC Fourier magnitude and its ratio to spectral norm. Group radii use training-standardised coordinates. The full arm adds features generated from measured manifold shapes. The supplied transforms are inductive assumptions.

For each seed, split 480 complete acquisitions into 192 fit, 64 screen, 96 confirmation and 128 test sources. Preserve the same instruments, noise, labels for source identity and splits across nine counterfactual tasks. Feature fitting uses training inputs only. Tests change every post-fit input in one seed and check invariant training views. All 3,840 source IDs and telemetry digests were distinct. The measured reconstruction discrepancy on standardised training inputs was at most $4.45\times10^{-16}$. Treat seeds as replicates. Multiple effects on the same sources and repeated shuffles are paired diagnostics.

[Layer1Evidence.lean](Layer1Evidence.lean) proves that the sum and count of integer errors suffice to compare constant corrections under squared loss. They cannot bound the largest error. In whitened coordinates, (3,4) and (0,5) have identical total radius but different energy in the first group. The frequency example holds the sum and magnitudes fixed while changing ordering. These are information limits for the indicated summaries. They do not establish empirical model performance. [Five checked theorems](layer1_results/axioms.txt)

### Selection and ablation

SC gets the same fitting limits for all views. Select the lowest screen MSE among zero correction, raw SC and raw plus hyperoval. This is the incumbent. Allow one best additional screen candidate. It replaces the incumbent only with lower confirmation MSE and a one-sided exact paired sign tail at most 0.05. Independent verification uses whole acquisitions. Neither prices nor test targets enter selection.

| View or selector | RMS error of held-out offsets, seven signal tasks |
|---|---:|
| Raw summaries and SC | 0.78468 |
| Raw plus hyperoval | 0.73819 |
| Only dimensions kept by the peeler | 0.92230 |
| Kept dimensions plus topology features | 0.85548 |
| Preserve all raw features, add hyperoval and topology | 0.67339 |
| Incumbent selector | 0.73751 |
| Add squares, local and spectral views | 0.55305 |
| Also allow group radii with and without trace features | **0.52661** |
| Also allow full topology-directed features | 0.52572 |

The last row improved one of 56 paired task-seeds relative to group radii, tied 54 and lost one. The group policy improved six, tied 49 and lost one versus the simple policy. Local-event RMSE on the rare subset fell from 2.491 to 0.956. Restricting SC to kept dimensions raised RMSE from 0.416 to 0.823 for an unstructured linear cause and from 0.432 to 1.061 for an independent pair. A hard discard can throw away exactly the independent cause that a residual test needs.

[All results and case counts](layer1_results/check.txt) · [Feature and fit times](layer1_results/costs.tsv) · [Example raw predictions](layer1_results/1223_test.tsv) · [Selections](layer1_results/1223_choices.tsv) · [Source splits](layer1_results/1223_sources.tsv) · [Model terms](layer1_results/1223.json)

### Cost of the geometry

[Switching off homology](check_fast.py) reproduced the exact groups, decisions and held-out predictions of the group policy on all 72 seed-task pairs. On one shared CPU with single-thread BLAS, grouping alone took a median 7.52 ms per wave versus 415.15 ms for full peeling and topology-directed generation. The two timings include their respective derived features. The whole fast feature bank took 13.64 ms, plus a median 62.25 ms for SC fitting and selection per task. This is about 55× for the group calculation alone. Wave ingestion, transport, references and downstream encoding are outside these clocks. [Fast replay](layer1_results/fast.txt)

### Confirmation and false positives

No additional view was promoted on 16 noise or shuffled task-seeds or on 128 further permutations, but the incumbent still used a fitted correction on 14 of those 128. A fitted intercept alone can produce a correction. The first policy did not test the incumbent against zero.

The follow-up froze a stricter rule before using eight fresh seeds. Require a final reduction in MSE against zero and a one-sided sign tail at most 0.025. At most two prescreened candidates can reach this check. The union bound covers the two potential comparisons under the independent-source sign null. There is no guarantee of lower future mean loss, general familywise control across tasks, or a physical error bound.

| Fresh panel | Incumbent | Simple additions | With group radii | Also confirm against zero |
|---|---:|---:|---:|---:|
| All seven planted effects | 0.73976 | 0.53392 | **0.51831** | 0.53009 |
| Overall magnitude | 0.64107 | 0.64107 | 0.64107 | 0.70531 |
| Annulus thickness | 0.95642 | 0.51706 | 0.50116 | 0.50116 |
| Local transients | 1.03149 | 0.45777 | 0.45777 | 0.45777 |
| Periodic interference | 0.63617 | 0.45914 | 0.45914 | 0.45914 |
| Mixed interference | 0.84876 | 0.76219 | 0.69436 | 0.69436 |

The stricter rule improved 30, tied 25 and lost one versus the incumbent on 56 signal cases. It rejected one useful magnitude correction in seed 3761 (sign tail 0.02596). Of 128 fresh within-split permutations, 60 returned fitted intercepts before the extra check and zero after. Neither policy selected any feature term on these permutations. The eight noise and eight shifted-source controls also had zero retained corrections after the check. The repeated controls reuse the same underlying acquisitions and preserved means. Counts alone do not imply a low population error rate.

[Fresh summary](layer1_results/fresh_check.txt) · [Choices and errors](layer1_results/fresh.tsv) · [Held-out predictions](layer1_results/fresh_test.tsv) · [Original panel](layer1_results/original.tsv)

## Recommendation and limits

Use the group-only adapter as an optional route when intact telemetry and ordered traces are available. Preserve the original view throughout. The stricter check is appropriate when a gratuitous correction is costly. Keep full topology available for further investigation of persistent residuals. This pilot did not derive a rule for allocating computation to topology from those residuals. It leaves production SIFT and SAN defaults unchanged.

**Goal** — Learn when full topology repays its own cost. **Where I stopped** — This synthetic panel favours simple radial, transient and spectral features. It does not establish transfer to real instruments. **Clues toward a solution** — Grouping captured nearly the entire measured gain, and the additional transforms changed very few decisions. **Likely unlock** — A low-cost estimate of residual information beyond group radii. **Smallest discriminating experiment** — Hold out entire instrument families and test phase-dependent or separated clusters matched on radius, spectra and local peaks, with direction and topology offered at equal cost.

## Reproduction

Run inside `benchmarks/optimal_wormholes` with the [earlier environment](REUSE.md#reproduction) and `SAN_SC_ROOT` pointing to the separate, pinned SIFT checkout. No external dataset or GPU is needed. `layer1_results` contains the committed seed-indexed outputs. All comparisons were reproduced twice with identical numerical results other than timing.

```bash
set -e
nohup lean -DwarningAsError=true Layer1Evidence.lean > evidence.log 2>&1
nohup bash verify_layer1.sh layer1_run > layer1.log 2>&1
nohup bash verify_layer1_followup.sh layer1_run > followup.log 2>&1
nohup bash build_reuse.sh reuse_build > build.log 2>&1
nohup bash build_timing.sh reuse_build > timing.log 2>&1
nohup bash verify_wave.sh wave_replay reuse_build/reuse > wave.log 2>&1
nohup bash verify_transfer.sh reuse_build wave_replay > transfer.log 2>&1
```

Use a fresh build directory. The original waveform generator and reference hashes are retained. The discovery seeds are 1223, 1429, 1601, 1831, 2027, 2131, 2371 and 2557. The independent follow-up seeds are 3001, 3163, 3319, 3461, 3613, 3761, 3911 and 4057. The executable workflow is `layer1_fast.views` then `layer1_confirm.confirmed`. Pass the target offsets only for fit, screen and confirmation, in that order. The function returns corrections for the unlabelled tail plus audit information.
