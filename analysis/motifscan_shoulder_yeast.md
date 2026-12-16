# Current motifscan on measured yeast promoters: experimental shoulders

Two successful real GitHub Actions runs built the pinned actual C source 23e4fc8192a292f8a25c2bdb7f64f1abb25a84cb, patched only the Python seed-selection hook, ran the local rectangle test and verified the uploaded data SHA256. Direct write to motifscan was denied by integration (403); motifscan/main unchanged. Patch and benchmark on this research branch.
- Initial (one split, top40, lengths5..7, extension2, PWM only): https://github.com/jutaipal/self-abstracting-networks/actions/runs/49765032395
- Expanded (three original grouped splits, top100/sign, lengths5..8, extension4, PWM+ADM discovery): https://github.com/jutaipal/self-abstracting-networks/actions/runs/49765603480
- Raw per-split results in results/motifscan_shoulder_expanded.json; accepted variant/ADM seed lists in results/motifscan_shoulder_catalogue_labels.txt. Full numerical matrices and evidence in run artifacts. No raw data redistributed.

## Methods

Current motifscan find_seeds length_rule both, count_threshold8, shard extension, single unmoved refinement, z=3 and motif_z=3; existing column-aware deduplication, default family grouping. No reference motif matching, no SVG. Discovery high/low 35% each of composition-adjusted measured response, separate discovery and confirmation groups, positive and negative separately. This is **not** continuous expression-weighted counting; dichotomization may discard weak signals. The baseline uses discovery only for motif identification; extra shoulders use independent confirmation. No test data used to discover motifs or choose weights. Same group split as earlier yeast pilot; reverse complements kept together. Joint ridge weights fit after catalogue freeze, validation grid [1,10,100,500,2000]; final pooled refit. PWM affinity = sum per-position maximum over both orientations of normalized exp2(log odds minus best score), uniform background and .001 pseudocount. Family aggregation = max of whole-sequence affinities within existing motifscan family; exploratory and may incorrectly merge distinct specificities. ADM affinity uses adjacent transition probabilities, dynamic-programming maximum, both orientations. ADM-only and PWM+ADMs flagged as better are separately evaluated; no ADM flagged better in this run. These are scoring/model choices, not full thermodynamic CRM. Count-scaled kmer ridge matched earlier control, k=3..7 canonical counts scaled 2^((k-3)/2), composition standardized, validation-selected ridge. Real observations are held-out from same processed assay, not independent biological replication.

Shoulder test: original C all_kmers table, keep local maxima; propose ungapped same-length double substitutions at nonadjacent positions with positive excess all four corners, screened against E11-E10*E01/E00. Recompute sequence-clustered rate covariance in independent discovery/confirmation, Holm over shortlisted rectangles. Asymptotic conditional-null statistic, not calibrated distinct-feature FDR. No subtraction of fitted motif contributions. Restricted to near-parent rectangles, misses gapped/shifted and low-count shoulders. A violation can be a non-product specificity, strand mixture or nonlinear response, not a distinct mechanism. Extra candidates go through unchanged motifscan extension/dedup and can be rejected. Original baseline seeds retained before downstream filtering.

## Numerical results

Initial split0:
| Method | Accepted variants | Test R2 | MSE |
|---|---:|---:|---:|
| Actual motifscan | 20 | .638614 | 6.751430 |
| Actual motifscan + shoulders | 21 | .638762 | 6.748667 |
Family max aggregation gives 3 groups and R2 .583354/.580789. This grouping conflates Reb1 TTACCCG with CGCG patterns in split0 and is not a distinct biological feature count. One extra activating GGAAA/TTTCC candidate near TTCCG replicated (z=4.199,2.934), retained as new variant. Ablation of exact extracted TTACCCG PWM, retuning and refitting remaining weights on same training data (locally reproduced the exact runner prediction from downloaded matrices): overall MSE 6.75143 -> 7.03486; 25 exact-core carriers MSE 14.64167 -> 28.53856. Removing GGAAA from shoulder model exactly reproduces baseline prediction; MSE among 333 exact GGAAA/TTTCC carriers 5.64419 with vs 5.63621 without. No evidence the new shoulder is distinct or materially useful in this pilot.

Expanded means across three splits:
| Method | Variant/aggregate columns | Test R2 | Test MSE |
|---|---:|---:|---:|
| Count ridge | 10952 | .655441 | 6.488861 |
| Localmax PWM variants | 20.33 | .568878 | 8.112985 |
| Shoulder PWM variants | 20.67 | .575084 | 7.997054 |
| Localmax family max | 4 | .521649 | 9.004774 |
| Shoulder family max | 4 | .524691 | 8.947941 |
| Localmax ADM only | 8.67 | .422008 | 10.883743 |
| Shoulder ADM only | 8.67 | .422008 | 10.883743 |
PWM plus better ADM equals PWM-only because no better ADM accepted.

Split0 R2 .587270 -> .605886; split1 .509836 unchanged; split2 .609529 unchanged. One replicated shoulder each split: activating GGAAA (parent TTCCG), activating ACCCG (parent GCGCG), repressing ACTCA (parent TGGGG). Only GGAAA appears as an additional accepted PWM in catalogue; other two not retained. In split0, retuned alpha changed 10->100, so cannot attribute full gain exclusively to independent feature identity. Larger seed bank/longer extensions produced lower prediction accuracy than the small initial pilot (not a matched split-average small-bank comparison; split0 .639 vs .587). Many gapped CG and TAG variants and long A-rich seeds dominate accepted catalogue. Rare Reb1 recovered in split0 and split2; missed in expanded split1, which shows a real feature discovery failure. Do not infer all gapped motifs are false. The actual current motifscan is weaker than count ridge on this particular small mixed-regulator expression dataset and shoulder augmentation does not fix it.

## Interpretation and next steps

This is an actual integrated C benchmark, not the earlier Python family approximation. The main failure is still obtaining a complete catalogue of distinct generating mechanisms in a multi-TF expression setting. Counting all local maxima by global excess and allowing gapped variants to occupy the peak budget can crowd out rare ungapped specificities. Longer shard extensions can retain an overly particular sequence when expression sampling differs from single-TF enrichment. These are hypotheses to test, not proven causal explanations. The current shoulder test only adds provisional hypotheses to one limited near-parent conditional-null class. Need continuous signed sequence-level contrast counts (with proper sampling covariance), separate ungapped versus gapped proposal budgets, and calibrated comparisons of distinct specificities vs variants of one PWM/ADM, using independent motif perturbations/reference specificity after catalogue freeze. A known yeast TF motif catalogue as oracle feature bank would help diagnose discovery versus weight-model limits. Larger random-promoter dataset needed for rare multi-base patterns. Avoid treating current loose family labels as true features; test geometry and evidence independently of predictive contribution. Current numerical result does not demonstrate feature-first superiority or general shoulder performance.
