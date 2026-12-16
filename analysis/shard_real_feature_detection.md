> **Scope correction (2026-12-16):** This GATA4 study is primarily a within-motif parameterization/weighting benchmark, not discovery of multiple independently generating TF-level features. Its numerical results are retained but do not test the main feature-first hypothesis. See [corrected feature-discovery protocol](shard_real_feature_protocol.md).

# Real-data feature discovery: GATA4 binding and breast cytology (2026-12-16)

## Question

Does independent feature detection followed by joint weighting improve generalization on actual measured data, as in the synthetic IID counterexamples? These are random held-out groups from the same processed datasets, not independent experiments or a demonstrated population-IID sample. The true generating features are unknown. Results evaluate prediction, not causal identity. The initial strict detector fails; block evidence recovers much of the performance, and explicit GATA-dependent flank features improve prediction. No robust superiority over tuned global regression or matched loss-based block selection is established.

## Data and reproduction

- [DNAffinity](https://github.com/Jalbiti/DNAffinity/blob/main/test_data/Gata4/Gata4_training.txt), Gata4_training.txt, source blob 84f6017c919ab1ef84fd4a226835ca1cbd24731e, processed 10-mer binding-affinity example associated with Barissi et al., NAR 2022, doi:10.1093/nar/gkac708. 5511 input rows; average identical oriented sequences, yielding 4954 valid distinct oriented sequences and 4935 reverse-complement groups. Retain supplied orientation in features; split groups so reverse complements do not cross. This is processed and aligned data, not raw uPBM or independent assay replication. Do not use the separate SELEX_test file as independent validation; previous work found substantial overlap.
- [MASS biopsy](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/MASS/biopsy.csv), nine recorded cytology attributes and binary benign/malignant label. 683 complete cases, 630 distinct IDs. Exclude missing/invalid values; keep shared IDs in same split. A statistical benchmark only, not a diagnostic tool.
- Each run randomly holds out 25% of unique groups; randomly choose requested remaining group count and split half discovery/half confirmation. All methods use identical groups. Test labels never used in fitting or tuning. Repeated splits overlap, hence not independent biological replication. No data copied into repo. Download the two source files to local paths, then run:

    node experiments/shard_real_feature_detection.js Gata4_training.txt biopsy.csv 4 > results/shard_real_feature_detection.tsv
    node experiments/shard_real_feature_blocks.js Gata4_training.txt biopsy.csv 4 > results/shard_real_feature_blocks.tsv
    node experiments/shard_gata4_gate_ablation.js Gata4_training.txt biopsy.csv 12 > results/shard_gata4_gate_ablation.tsv

Third script requires second file as CLI argument for shared interface but uses only GATA4. All scripts dependency-free Node.js. 160+232+216=608 evaluations, not independent replicates. Seeds 0–3, 4–7, 8–19 respectively. GATA4 training groups 600 or 2400 total; cytology 240 or 400. Actual row counts reported per run.

## Common fitting and limitations

GATA4 bank: 3 binary orthogonal nucleotide contrasts per position (30), 9 products for each of 17 position pairs separated by 1 or 2 bases (153); 183 coefficients total. Contrasts are orthogonal under a uniform independent sequence distribution, not necessarily under the measured sample distribution. Cytology: standardized raw ordinal attributes, squares, pair products (54). Standardize using discovery means/scales (scale floor .05), center target by discovery mean and scale. Intercept fixed to discovery target mean in standardized coordinates; no separate pooled intercept correction. Same transform for every model and split. Unclipped squared prediction loss on measured values, R2 relative to test mean, Pearson. Cytology also records clipped Brier and threshold accuracy, but no calibrated logistic or clinical comparator. MSE for continuous linear predictions is primary. Ridge/coordinate-descent L1 grids selected by independent confirmation SSE; final pooled refit. Greedy forward selection uses exact Schur-complement residual gain (up to 80 terms) and validation selects prefix, approximate ridge numerical fits. No exhaustive full-dictionary optimum. Feature detectors estimate preliminary partial coefficients or local contrast directions on original observations, replicate, then choose support and jointly fit pooled weights. Partial ridge z-like scores use homoscedastic covariance estimates; shrinkage bias and correlated columns make their nominal significance heuristic, not calibrated feature tests. Thresholds fixed within pilots, but modifications motivated by earlier results. No learned neural representations. No genuine mechanism recall metric because true feature catalogue unknown.

## Pilot 1: replicated partial coefficient selection

Full-dictionary ridge with penalty .02*n computes provisional partial coefficients on discovery and confirmation separately. Strict threshold abs(z)>3 and same-sign confirmation z>2; loose >2 and >1. Group tests sum squared standardized partial slopes and signed replication direction, ignoring within-group covariance, thus only heuristics. Joint fit of accepted features uses .01*n ridge. Greedy matched uses loose detector coefficient count, not identical shrinkage/selection rules. Four repeated splits.

Mean measured test MSE:
| Dataset / train groups | Feature strict | Feature loose | Greedy CV | LASSO | Ridge | Main effects |
|---|---:|---:|---:|---:|---:|---:|
| GATA4 600 | .009069 | .008828 | .007840 | .007369 | .006641 | .006882 |
| GATA4 2400 | .009049 | .008448 | .006505 | .006187 | .006137 | .006673 |
| Cytology 240 | .094955 | .050689 | .039943 | .034415 | .032566 | .037589 |
| Cytology 400 | .161935 | .060891 | .037519 | .031966 | .031404 | .037245 |

Strict detection typically retains very few terms. On GATA4 2400 loose retains 8.25/183 terms, R2 .0662, vs ridge .3208. On cytology 400 loose retains 4/54, R2 .7255 vs ridge .8591. Full-dictionary partial coefficients are weak/unstable in correlated real feature space; requiring replicated significance of each coefficient is too conservative. This is a negative result, not evidence of absence of real mechanisms.

## Pilot 2: feature families and known GATA core gate

Four fresh splits. GATA4 extended bank: exact GATA at supplied positions 4–7 (1-based), binary indicator plus products with three nucleotide contrasts at each of six flanking positions (19 additional terms; total 202). Gate supplied to all full-bank competitors, not discovered. All methods use same labels. Local block score obtains direction from ridge regression within each predeclared group on original discovery data, confirms direction on original confirmation data. Group significance thresholds use overall response SD and approximate scores, not a calibrated test, and cannot distinguish proxy groups. Select groups without sequential subtraction, tune common ridge penalty then jointly refit. Global blocks matched selects same number of blocks ranked by raw training marginal SSE gain (not same exact coefficient count). Adaptive ridge penalizes strongly replicated groups .2x, moderately replicated .5x, others 1x; tunes common penalty with confirmation. All coefficients remain eligible, so not a sparse detector. Confirmation used for both evidence and regularization; final test untouched.

GATA4 mean test MSE:
| Method | 600 | 2400 |
|---|---:|---:|
| Main effects | .006689 | .006429 |
| Main + supplied gate/flanks, 49 terms | .005817 | .005625 |
| Greedy CV | .006463 | .005791 |
| LASSO | .005931 | .005491 |
| Ridge | .005870 | .005530 |
| Local replicated blocks | .006177 | .005706 |
| Local replicated blocks loose | .006138 | .005653 |
| Global blocks matched | .006105 | .005675 |
| Local evidence adaptive ridge | .005818 | .005488 |

At 2400, local loose blocks retain mean 121.75 coefficients vs matched global blocks 133.75; very similar prediction. Adaptive ridge is only marginally better than ordinary ridge/LASSO, all 202 coefficients retained. Cytology local blocks select nearly all 54 coefficients (strongly correlated measurements); performance essentially equals ordinary ridge, not useful decomposition. These results motivate soft provisional evidence, not claim of causal feature recovery.

## Pilot 3: supplied hard gate ablation and matched block selection

12 fresh repeated splits. Only 49 GATA4 terms: 30 main contrasts, one exact core indicator and 18 core-gated flank contrasts. All six flank blocks have 3 contrasts. Tune regularization for every support by identical confirmation grid. Replicated partial gate contrasts from full-bank ridge .005*n, compare discovery vector norm and confirmation signed direction; strict >2.5/>1.5, loose >1.5/>.75. All main and core terms kept, gated groups selected before pooled weights. Matched global ranks groups by marginal SSE gain relative to main+core baseline; same group count, exactly same coefficient count and final tuning. Exhaustive compares all 64 subsets of gate blocks with four ridge strengths by confirmation loss; final pooled fit. Soft uses penalties .25/.5/2 on strong/moderate/other gated blocks, shared ridge strength selected from confirmation; all blocks kept. All approximate scores, no calibrated inferential claim. Mean test MSE overall / core-on:

| Method | 600 overall | 600 core-on | 2400 overall | 2400 core-on |
|---|---:|---:|---:|---:|
| Ungated main | .006878 | .009218 | .006610 | .008460 |
| Core indicator | .006322 | .008407 | .006073 | .007910 |
| All gated flanks | .006048 | .007567 | .005688 | .006776 |
| Strict evidence | .006171 | .007965 | .005700 | .006816 |
| Strict loss matched | .006155 | .007889 | .005702 | .006825 |
| Loose evidence | .006052 | .007614 | .005690 | .006797 |
| Loose loss matched | .006055 | .007573 | .005694 | .006809 |
| Exhaustive blocks | .006030 | .007628 | .005695 | .006801 |
| Soft evidence | .006019 | .007431 | .005688 | .006751 |

Mean test R2 increases from .2631 ungated to .3658 full gate at 2400; gate-on MSE falls ~19.9%. At 600 loose evidence retains 3.083 of 6 blocks (40.25 total coefficients) and virtually matches full 49-term gated model. At 2400 strict retains 3.583 blocks and virtually matches full. Matched loss selection is equally good within this pilot; no feature-aware win claim. Soft evidence beats all-gated ridge in 8/12 splits at 600, 5/12 at 2400, mean differences tiny. Explicit gate is useful; the presence of a GATA sequence is not a demonstrated biochemical on/off switch and other sequences can bind. The core is supplied based on existing biological knowledge, so not autonomous gate discovery.

## Next experiment

The ideal real benchmark should have independently varying contexts, known perturbations/replicate assays, and held-out combinations: e.g. TF abundance and motifs with matched cell-state measurements or a factorial sequence library with paired TF conditions. Identify primitive/interaction candidates from original count contrasts or joint replicated low-dimensional group evidence, preserve provisional and dormant candidates, jointly weight; evaluate both same-distribution held-out sequences and independent assay/context transfer. Use learned nonlinear features and strong CNN/kernel/structured regression controls. Estimate noise and conditional evidence with proper covariance; avoid a priori fixed significance thresholds for highly collinear parameterizations. Current real tests demonstrate that naive hard filtering is inadequate, and that explicit gate-conditioned reuse is useful, not that feature-aware climbing generally outperforms global optimization.
