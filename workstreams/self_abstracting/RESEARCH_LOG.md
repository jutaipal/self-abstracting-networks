# Cumulative research log: recursive self-abstraction
Principal objective: establish whether recursive abstraction of learned low-dimensional features increases statistical sensitivity and enables discovery of additional genuine mechanisms. Compression and old-task prediction are secondary; preserve supported private computations and unresolved evidence. Repository private.

## Workflow (2026-12-16)
Commit each meaningful stage separately. Before execution, state hypothesis, fixed seeds and budgets, primary metrics and controls. Save executable source, raw per-run/per-task results, summaries and environment/reproduction instructions. Record interrupted runs and excluded pilots explicitly; never infer missing rows. After execution, report numerical results, interpretation, limitations and whether evidence supports the hypothesis. Distinguish demonstrated, analytical, and conjectural claims. Use independent discovery/confirmation, and independent test data. Prefer paired fresh-seed comparisons; do not use test data for decisions. Do not treat non-significance as equivalence. Charge memory, routing and search complexity where relevant. Do not make novelty claims for standard statistical machinery.

## R001 — trained graph rewrite (completed, recovered)
Sources: [protocol and source](experiments/graph_rewrite_transfer/README.md), [summary](experiments/graph_rewrite_transfer/summary.tsv). Frozen research snapshot f5041fc37f0863fdea9b40a0fe49d64f61d3ada3. Six shared and four unrelated datasets, 158 evaluations, seeds 31300–31305. Initial graph 24 -> 12 units, 792 -> 408 trainable scalars, old risk .079661 -> .040939. New excess risk rewrite .721686 vs unshared 1.822820, joint-from-scratch 1.437940, raw pooled 1.032786, oracle .713429. Shared 12/12, unrelated no forced merges. Interrupted batch completed separately; two pilots excluded. Demonstrated graph replacement and transfer, not superiority over strong joint learning. Exact executed source and aggregate/selected results committed earlier; full raw rows not in repo snapshot (prior conversation archives, not recovered here).

## R002 — matched feature bank controls (completed, recovered)
[Protocol](experiments/graph_rewrite_transfer/README.md), [summary](experiments/graph_rewrite_transfer/replication_summary.tsv), [paired](experiments/graph_rewrite_transfer/replication_paired_selected.tsv). Four seeds 31400–31403. Rewrite .523250, extract-only .523012, direct feature construction .522125, joint .808150, local 1.454113, oracle .517950. All three shared banks recover 12/12. Negative result: graph editing itself provides no distinctive later-learning advantage when equivalent computations are accessible. Extract-only/direct construction use rewrite-selected threshold, a privileged hyperparameter. Full per-gate data not present in repo. Do not manufacture them.

## R003 — two actual recursive rewrites (completed, recovered)
[Protocol/source](experiments/recursive_graph/README.md), [summary](experiments/recursive_graph/summary.tsv), [paired](experiments/recursive_graph/paired_selected.tsv). Six shared/four unrelated seeds 31600–31605, 96 evaluations. Both layers 24 -> 12 learned units; old test MSE .454904 -> .438664 and .273579 -> .267950. Stage-3 feature dictionary 324 -> 90. Future weighted noiseless risk first-layer polynomial 1.323322, kernel .935227, all unmerged .236641, all rewritten .329094, shared rewrite+fallback .286705, extract-only+fallback .287064. All unmerged wins test MSE over all rewritten in 5/6; both recover 12/12 shared. Unrelated second layer refuses to merge; both .553820. Negative result for compression alone as driver of future sensitivity. Starting graph not proven memorizing or local minimum; supplied activations/gates/layers, predictive recovery criterion. Full raw rows not committed; executable source, selected paired and aggregate results exist.

## T001 — mathematical foundations (separate branch)
[formal-fog-theory](https://github.com/jutaipal/self-abstracting-networks/tree/04fc0d139a482a1584265fd9b217cb25c4018037/theory): deterministic statistical fog, structural local trap, sufficient moments, graph interpolation, propagation; analytical Gaussian testing and collective-abstraction bounds with supplied sharing structures. These are not proofs of superiority over joint learning; use the branch CI for formal verification status. Do not extend supplied hierarchies merely because tractable.

## Next stage R004
Reversible abstraction: test compact learned bank + dormant residual directions selected by conditional evidence. Compare compact only, unmerged all, residual reopening, random same-size residuals, and extract-only where relevant. Primary: later IID detection/recovery and excess risk under equal evidence, with explicit null and private controls. Save raw rows/source before further experimentation. Aim to retain discovery capacity while removing sampling-noise distinctions, not merely optimize compression.

## R005 — feature-first graphical embedding (completed pilot)
[Protocol/source](experiments/feature_space_embedding/README.md), [local numerical results](experiments/feature_space_embedding/results_local.tsv), [catalogue](experiments/feature_space_embedding/catalogue_selected.json). One synthetic seed, two nulls, one sklearn digits split. Five planted modules recovered partially (32/40 variables, rarest 2/8, no extras), 200 -> 5 scores. t-SNE macro retrieval AP .533355 raw -> .744467 feature-first; rarest .060789 -> .239473; raw full rarest .399003. Digits negative: raw t-SNE .854640 AP vs module .771831; 13 modules from 41 pixels. Zero groups in both pure nulls. Demonstrated pilot only, no recursive discovery yet; R004 remains proposed. First exploratory timed-out plot excluded. Exact source and selected local results committed; full raw local outputs in conversation archive; CI rerun to preserve complete coordinates and metrics. Next: recursive seed expansion with independent validation of added members, then fresh seeds and relevant biological data.

## R006 — recursive expansion of feature seeds (completed exploratory test)
[Protocol and derivation](experiments/feature_space_embedding/EXPANSION.md), [source](experiments/feature_space_embedding/expand.py), [all local per-seed metrics](experiments/feature_space_embedding/expansion_results_local.tsv). Four signal seeds, two nulls, 18 evaluations. Pair cliques / aggregate / matched single-anchor expansion: 31.25 / 36 / 35.5 true coordinates of 40, 0 / 0 / .25 false. Rarest module 2,2,0,0 -> 8,8,0,0; single 6,8,0,0. Full feature-space rare retrieval AP .1244 -> .4321, single .3917. Aggregate-specific gain only one seed for true recovery, one avoided false coordinate; most gain explained by seed expansion itself. No rare discovery without an initial seed. Same discovery/confirmation sizes; final controls exploratory. Two nulls no features, not a calibration study. Algebraic covariance explanation for increased sensitivity in a latent binary model; no general guarantee. Source and per-seed metrics committed, full data generation and reproduction workflow committed; local full records in downloadable archive. Next: fresh seeds, all-single-anchor comparator, overlapping real biological feature modules and interpretable layout. R004 still not run.

## R007 — probabilistic feature geometry (completed)
[Protocol](experiments/feature_space_embedding/R007_PROTOCOL.md), [findings](experiments/feature_space_embedding/R007_RESULTS.md), [all generated outputs](experiments/feature_space_embedding/r007), [summary](experiments/feature_space_embedding/R007_summary.tsv). Precommitted c4a93cf, raw outputs committed 978c695. Four fresh synthetic seeds, two pure nulls, new digits split. Mean macro AP raw t-SNE .510383, selected .727669, pair .752950, expanded .805663, posterior .807946, balanced .852504; rare AP .066466 to .492038. Rarest group completely recovered in two of four, absent in other two (one confirmed pair core lost by expansion). Digits negative: raw .895239, balanced .602613, selected .904730. Zero groups in both nulls. Practical synthetic improvement, not unique recursive gain; no universal geometry. Preserve cores and residuals, test real biological features, UMAP comparator and independent replicate splits. Full coordinates, metrics, catalogues and plots saved in repo.

## R008 — paired PBMC scRNA/scATAC feature maps (protocol)
[Precommitted protocol and source](experiments/single_cell_feature_map). Independent modality analyses on public paired multiome counts; depth-stratified association discovery, confirmed cores plus aggregate and single-anchor expansion, UMAP vs standard PCA/LSI. Labels held out for evaluation. Execution status to be recorded separately; no results yet.

## R009 — motif-first Sahu sequence maps (protocol)
[Protocol and source](experiments/sahu_sequence_map). Exact local files absent from motifscan checkout, original public archive identified. Pinned motifscan discovery and independent confirmation, held-out motif/k-mer UMAP, synthetic smoke test and separate archive inventory. No biological results yet.

## R008 — completed biological results
[Interpretation and full data links](experiments/single_cell_feature_map/RESULTS.md). Negative result: conventional RNA PCA/UMAP macro AP .8446 vs aggregate .5480; ATAC LSI/UMAP .7294 vs aggregate .2352. Rare AP .7388 vs .3515, .5766 vs .1026 respectively. Hybrid .7237/.5892; no improvement over baseline. Aggregate vs single-anchor similar, both poor in ATAC. 115 RNA and 42 ATAC cores. All outputs committed. Single donor, transferred labels, binary depth-stratified scores and candidate prevalence filtering limit biological interpretation. Preserve this negative result.

## R009a — synthetic motif-map smoke test (completed)
[Interpretation](experiments/sahu_sequence_map/SMOKE_RESULTS.md), [complete outputs](experiments/sahu_sequence_map/smoke). Actual motifscan, 9000/class, five proposals three confirmed. 5mer UMAP macro planted AP .2091 vs balanced motif UMAP .4140; rare .0195 vs .6545. Two candidate PWMs had zero hits due to strict > tied score threshold, so revise inclusive cutoff in separate stage. No Sahu results yet. Gapped matrix may be redundant; not proof of distinct motif identity.

## R009b — inclusive PWM confirmation completed
[Outputs](experiments/sahu_sequence_map/smoke_inclusive). Five matrices confirmed; balanced motif UMAP macro .6145, rare .5103; full .6629/.6650. Same seed cutoff sensitivity, not replication. Adding the missing features improves macro AP but lowers rare 2D AP.

## R010 — recursively discover motif spacing grammar (protocol)
[Protocol and source](experiments/sahu_sequence_map/GRAMMAR_PROTOCOL.md). Fixed previously learned PWMs, new activity data, exact consensus and exact-gap controls, independent conditional testing and pooled gap windows, matched no-grammar control. Save all inputs and outputs separately. No results yet.

## R010 — motif-spacing grammar (completed)
[Interpretation](experiments/sahu_sequence_map/GRAMMAR_RESULTS.md), [summary](experiments/sahu_sequence_map/GRAMMAR_summary.tsv), [full data and plots](experiments/sahu_sequence_map/grammar_r010). Three fresh signal seeds and one no-grammar control. Both true windows and all six component gaps confirmed in every signal seed in both banks. PWM excess MSE 0.2565 baseline -> 0.1593 pooled windows, 0.1612 exact gaps; exact consensus windows 0.1521 (better than PWM). Seed9200 UMAP rule AP .240/.098 -> .851/.733. No-grammar control PWM two spurious windows, exact zero. Many redundant contrasts; no evidence of unique PWM abstraction gain or additional sensitivity over single gaps at this signal strength. Need weak-rule sweep, conditional null and deduplication. Sahu archive failed 504/timeout halfway; no real Sahu sequences analyzed. All input arrays, tests and figures preserved.

## R011 — exact Sahu autoseed example (protocol)
[Protocol](experiments/sahu_sequence_map/SAHU_PROTOCOL.md), [source](experiments/sahu_sequence_map/paired_sahu.py). Exact public files found and read, 50,787 matched 80bp promoter/shuffled pairs. All row pairs match mononucleotide composition. Paired split and paired confirmation, raw/motif UMAP plus signal-only maps. No biological output yet.

## R011 — exact Sahu biological sequence maps (completed)
[Interpretation](experiments/sahu_sequence_map/SAHU_RESULTS.md), [complete outputs](experiments/sahu_sequence_map/sahu_r011). 15k/5k/2k matched promoter/shuffled pairs; all 19 PWMs confirmed, redundant variants present. Held-out signal-neighbor AP .619854 raw 5mer UMAP vs .679355 motif UMAP; full motif .694228; balanced UMAP .670103. Promoter-only small cluster 100/2000 enriched in p53-like CATG-N6-CATG and related motifs; raw kmer small ETS group 101/2000. Demonstrated biological sequence discrimination, not activity prediction, causal grammar or validated subtypes. All raw outputs preserved. Next conditional composite spacing test.

## R012 — conditional Sahu spacing (protocol)
[Precommitted protocol](experiments/sahu_sequence_map/SAHU_GRAMMAR_PROTOCOL.md), [source](experiments/sahu_sequence_map/sahu_grammar.py). Paired conditional motif enrichment, nuisance controls including composition, held-out pair prediction, exploratory due to reused R011 confirmation. Not activity synergy. No results yet.

## R013 — reversible motif score geometry (completed exploratory)
[Protocol](experiments/sahu_sequence_map/REDUNDANCY_PROTOCOL.md), [results](experiments/sahu_sequence_map/REDUNDANCY_RESULTS.md), [source](experiments/sahu_sequence_map/redundancy.py). Frozen R011, grouping on discovery. 19->17 group means retains pair logloss .53189; 15 means .53752, adding all residuals restores .53189 (rank 19; not total compression). Neighbor AP .69423 -> .69778 at 17, .68850 at 15, .69557 with half-scale residual. No UMAP locally, no novel replication or sensitivity claim. Source reproduces full correlations.

## R012 — conditional Sahu spacing completed (underpowered)
[Interpretation](experiments/sahu_sequence_map/SAHU_GRAMMAR_RESULTS.md), [all raw outputs](experiments/sahu_sequence_map/sahu_r012). First run failed RC composition assertion, corrected 5ab5d9e; retry 50051538834 success. 1056 candidates per nuisance bank; 8 meet 20 discordant discovery pairs, ZERO meet 20 confirmation (max 10). One shortlisted broad p53-like pair, only 5 confirmation discordants, no eligible confirmation, zero accepted. Not evidence of no grammar. All-candidate ridge worsens pair logloss .52335->.54285 (motif) and .50070->.50466 (motif+composition); no new map augmentation. Reused R011 catalogue confirmation; exploratory. Next soft motif affinity, pooling and genuinely unused matched pairs, not lower cutoff after looking. No transcriptional activity measurements.

## R014 — soft spacing discovery, 19 December 2026

[Protocol](experiments/sahu_sequence_map/SOFT_PROTOCOL.md) e164bba. Of 1,056 contrasts, 1,014 have at least 50 effective discovery pairs. Median support 347.3. Top 12 overall, exact and broad [frozen](experiments/sahu_sequence_map/sahu_r014/locked.json) on 15,000 prior discovery pairs. Two strongest features are self pairs with 10 bp between starts. Discovery rankings are selected and cannot establish enrichment. New confirmation n=11,000, evaluation n=11,455, excluding the old first 25,000 pairs and overlap with the 6,085-pair pilot.

### R014 confirmation

5/12 pass directional Holm .05 on 11,000 pairs. Four also pass the shared-sign maximum diagnostic (95th quantile 2.61124). GGGCATGT and GACATGT self and mixed features form a correlated family. The weaker TACGTCAT self feature is borderline (Holm .04572, maxT .06019). All 12 effective supports exceed 50. [All outcomes](experiments/sahu_sequence_map/sahu_r014/confirmation.tsv). Three unit checks pass. Locked evaluation unchanged.

Exploratory R015 follow-up, specified after confirmation and before evaluating: on exactly the same splits and with identical unspaced nuisance model compare the five confirmed soft windows to their binary R012 versions, nearby displaced soft windows (+1 and −1 bp separately), and two family features obtained by averaging discovery-RMS-scaled columns {610,899,658} and {341,389}. Also drop each family in turn. Use the same ridge and paired loss CIs, rescale family means to unit discovery RMS. These contrasts are descriptive and the shortlist favours soft features. Evaluate whether five detections can be represented with two coordinates and whether precise offsets matter.

### R014 evaluation

[Prediction](experiments/sahu_sequence_map/sahu_r014/prediction.tsv) on 11,455 held-out matched pairs. Baseline logloss .52018, unspaced .51115, overall .50865. Primary improvement .00250 (paired 95% CI .00053–.00447), accuracy .73819 to .74003. Confirmed five .50847, exact and broad shortlists .50886 and .50888 respectively. Conditional on this fit and sample, weak spacing improves prediction beyond co-occurrence. One mixed window has a negative fixed-weight deletion cost. No evidence for five separate mechanisms or measured activity.

## R015 — matched controls and family compression

[Controls](experiments/sahu_sequence_map/sahu_r014/controls.tsv) specified in 53f1f7e. Five soft windows improve logloss .002679 vs .000050 for hard, −.000117 for one bp shorter gaps, .000622 for one bp longer. Averaging into two family coordinates retains 81.6% of the five-window gain, losing .000493 (nominal paired CI .000104 to .000882). The first family dominates. Same evaluation sample and soft-selected offsets, descriptive only. The [binary support](experiments/sahu_sequence_map/sahu_r014/hard_support.tsv) of 0–8 discordances per feature makes normal intervals unreliable for the hard gain.

### R014–15 reproduction

[Results and figure](experiments/sahu_sequence_map/SOFT_RESULTS.md). Three checks passed, including explicit site enumeration and strand invariance. Clean rerun reproduced all seven numerical files byte for byte. Primary model gains 21 correct rankings on 11,455 held-out pairs.

## R016 — selective residuals, 19 December 2026

[Protocol](experiments/sahu_sequence_map/RESIDUAL_PROTOCOL.md). Use discovery-only cross-validation for residual selection conditional on the fixed R015 catalogue. Among 3,000 records labelled unused in R011, 2,663 remain after excluding pilot overlaps. Evaluate those separately from the known R015 panel. Parent 61d17b9.

### R016 discovery-only selection

Batched solver for the ten prespecified subspaces, seed 9160, chooses AC (three active spacing coefficients). Mean CV pair losses .502283 pooled, .502123 selected, .502070 for the unconstrained CV winner AC+DE and .502191 for five separate coefficients. AC+DE and AC differ by .000054, below one paired SE of .000096. The selection heuristic is sensitive to folds. No evaluation panel used here.

### R016 results

[Predictions](experiments/sahu_sequence_map/sahu_r016/prediction.tsv) and [paired intervals](experiments/sahu_sequence_map/sahu_r016/comparisons.tsv). One contrast AC restores 88.3% of the original R015 loss on the previously analysed 11,455 pairs. On 2,663 unused pairs pooling wins numerically, .486349 vs selected .486431 and full .486630. Primary gain −.000082 (95% CI −.000739 to +.000575). No confirmed benefit over pooling. Three of ten fold assignments chose AC and seven pooled. Discovery-only pooled null maximum p=.086. Keep the residual reversible but its extra predictive value remains uncertain.

### R016 verification

[Findings and reproduction](experiments/sahu_sequence_map/RESIDUAL_RESULTS.md). Seven tests passed. Batched and separate L-BFGS fits selected the same AC contrast. Maximum evaluation loss discrepancy 2.31e−8, maximum absolute reconstruction error 6.22e−15. Three active plus two dormant coordinates preserve five inputs. There is no demonstrated storage saving or robust gain over the two means on fresh pairs.

## R017 — power and shrinkage, 20 December 2026

[Protocol](experiments/sahu_sequence_map/POWER_PROTOCOL.md), [planning calculations](experiments/sahu_sequence_map/sahu_r017/planning.tsv). For a gain of .00045947, projected two-sided power on 2,663 independent pairs is 27.9–28.1%. Estimated pairs needed for 80% power range from 10,977 to 11,112 depending on variance source. Halving the assumed effect quadruples the required sample size. Assumes a stable gain and independent pairs. This does not establish the true effect.

### R017 similarity screen

[Initial audit](experiments/sahu_sequence_map/sahu_r017/similarity.tsv) found no exact cross-panel matches. Seven reserve and 42 earlier evaluation pairs have an 80-mer within eight substitutions on either strand of discovery or R014 confirmation. One pair also links the two evaluation panels. Follow-up sensitivity will additionally exclude matches to the original R011 confirmation records, and for reserve to earlier evaluation. Inspect both directions between evaluation panels. Unchanged weights, no model retuning. Same study and offset homology remain concerns.

### R017 sensitivity to sequence overlap

[Expanded audit](experiments/sahu_sequence_map/sahu_r017/filtered_contrasts.tsv) includes original R011 confirmation and the opposite panel. Removed 10 reserve and 47 earlier evaluation pairs. AC gain −.000079 vs −.000082 before exclusion, earlier gain .000454 vs .000459. Exact and near matches under this metric do not explain the discrepancy. The first R017 normal-equation projection failed the cross-product tolerance (2.11e−6 vs 1e−6) before simulation. Proceed with weighted least squares and the original tolerance.

### R017 pilot

Direct weighted least squares retained 137 of 178 directions and passed the unchanged 1e−6 cross-product tolerance with 6.47e−12 or less. Four tests passed. 32 simulated training replicates per condition, 256 fixed-model draws. [Pilot](experiments/sahu_sequence_map/sahu_r017/pilot) suggested shrinkage can beat the hard gate at fitted strength. On the actual reserve panel no active update beat pooling. Proceed with frozen simulation settings. Pilot uses the same seed and is included in the larger run.

### R017 results

[Fixed-model draws](experiments/sahu_sequence_map/sahu_r017/power.tsv): under the locked selected logit, the 2,663-pair panel favoured pooling 30.75% of the time. Positive interval 7.39%, either-sided 8.01%, equal-risk rejection 4.71%. [Shrinkage simulation](experiments/sahu_sequence_map/sahu_r017/shrinkage.tsv): half step improved expected log loss by .000156 at fitted strength, hard gate .000077. Under pure pooling the hard gate activated in 5.47%. Strong effects favoured near-full updates. [Real panels](experiments/sahu_sequence_map/sahu_r017/retrospective.tsv): no active update improved the reserve point estimate. These are conditional simulations and retrospective sensitivity analyses, with no new empirical validation.

### R017 verification

[Results, equations and runner](experiments/sahu_sequence_map/POWER_RESULTS.md). Four tests passed. Same-seed replay reproduced all ten numerical archives and four summary/metadata files byte for byte. Linux CPU wrapper with local inputs and feature cache matched the pilot and audit. The selected model itself implies a smaller expected gain than the earlier observed comparison, hence substantially lower projected power. No additional real holdout was used.

## R018 — differentiable abstraction, 21 December 2026

[Derivation and pilot protocol](experiments/r018/PROTOCOL.md). Separate general fit, orthonormal residual coordinates and feature-specific conditional scores. Learn a shared response across contexts and preserve each feature’s private component. Test whether recursive evidence weighting improves confirmed weak recovery and independent excess risk over one pass and conventional learning. Synthetic only, no use of the Sahu reserve.

### R018 implementation

[Matrix model](experiments/r018/matrix.py), [experiment](experiments/r018/study.py), [runner](experiments/r018/run.py). Three checks passed, including dual scores vs separate regressions, exact reopening, direct self-exclusion, directional derivatives through the full fit and same-seed numerical replay. NumPy CPU path tested. Optional tensor backend untested here. Pilot in progress. Exploratory time-to-solution criterion is at least two confirmed weak, zero false and excess MSE at most .035. Timing covers standalone fitting and ranking, excluding independent confirmation and test scoring.

### R018 pilot

[Raw evaluations](experiments/r018/pilot/raw.tsv), [means](experiments/r018/pilot/summary.tsv), [paired differences](experiments/r018/pilot/paired.tsv), [cost](experiments/r018/pilot/cost.tsv). Seeds 18000–18015. Shared weak recoveries of four and risk were .938/.02691 recursive, 1.063/.02766 once, .313/.03186 group lasso, 1.313/.04743 reduced rank and 1.625/.04621 merge alone. Merge lost both private mechanisms on average. Revision improved alignment but did not demonstrate added weak discoveries over one pass. Under competing structure recursive fell to .188/.04040 against group lasso .375/.03423. Recursive family errors 1/16 null and 0/16 permuted. No calibration claim. Checkpoints reproducible locally.

### R018b protocol

[Second direction](experiments/r018/SECOND.md). A dominant competing family can hide another group in the residual. Use a smooth orthogonal initialisation and power iteration in that complement. Freeze fresh seeds 18100–18123 and compare against matched two-axis and conventional controls. Prediction and independent confirmation remain separate endpoints.

### R018b implementation

[Complement model](experiments/r018/second.py) and [audit](experiments/r018/audit.py). Four tests passed, including reconstruction and complex-step vs finite-difference derivatives for both models. Competing seed 18000 reproduced 31 arrays exactly. Supplementary [null audit](experiments/r018/pilot/null_signs.tsv) averaged 7.28% family error for the first recursive model across 16 null designs and all context sign flips. Flips share the same underlying scores, so these are 16 independent units. Check on fresh seeds. Optional PyTorch check supplied but not executed.

### R018b fresh results

[Raw results](experiments/r018/fresh/raw.tsv), [paired](experiments/r018/fresh/paired.tsv), [summary](experiments/r018/fresh/summary.tsv), [cost](experiments/r018/fresh/cost.tsv), [sign flips](experiments/r018/fresh/null_signs.tsv). On competing profiles, confirmed weak count .125 → .750 and excess MSE .03966 → .02368 after learning a second axis. One-pass two-axis .708/.02400, rank-two reduced-rank regression .667/.03416. Small incremental differences in sensitivity vs both. Unrelated profiles favour group lasso. No biological claims. Competing seed 18100 reproduced all 43 numerical arrays. Two-axis revision had 0/24 pure null and 2/24 permuted runs with false calls. Conditional sign-flip family error 3.37% across 24 pure-null seeds.

### R018 interpretation and replication

[Full report and Linux CPU runner](experiments/r018/README.md). Additional residual direction improved weak discovery on 10/24 fresh competing seeds with 14 ties and improved prediction on all 24. Reweighting vs one pass with two directions improved weak recovery on just one seed, with 23 ties. Rank-two regression found more total mechanisms. No unique recursive sensitivity advantage established over matched two-dimensional controls. Unrelated directions remain a failure case. Seed 17995 excluded from research outcomes exercised 256/512/1024 and resume, with five identical tables. The larger sample-size sweep was prepared but not run. No additional Sahu analysis.

## R019 — orthogonal predictive contributions, 21 December 2026

[Derivation and protocol](experiments/r018/R019_PROTOCOL.md). Whiten additive predictions across levels in the Fisher metric, maintaining an inverse and a singularity-safe augmented representation. Check the invariance of reconstruction and separately test whether an evidence-dependent filter improves sensitivity or prediction beyond diagonal shrinkage.

### R019 implementation

[Predictive frame](experiments/r018/predictive.py) and [tests](experiments/r018/test_predictive.py). Four tests passed including exact weighted orthogonality, duplicate predictors with ridge, repeated-eigenvalue derivatives and PyTorch gradcheck. The original R018b PyTorch gradcheck also passed here. [Pilot code](experiments/r018/r019.py) leaves all R018 files unchanged.

### R019 results

[Report and usage](experiments/r018/R019_RESULTS.md). 320 paired evaluations, 16 fresh synthetic seeds, identical replay. Held-out reconstruction error ≤5.33e−15. With ridge 1e−8 peak orthonormality defect .00894 in prediction space and ≤5.27e−10 after augmentation. Relative to R018b the full filter added one weak interaction in competing runs and lost one in shared runs. Mean excess MSE increased slightly in all signal conditions, despite improving over diagonal shrinkage. No consistent discovery gain. Leave the filter optional.

### R018 Linux replication — 21 December 2026

[Workstation report and raw outputs](experiments/r018/workstation/RESULTS.md). All 21,120 fits returned, 128 fresh seeds at each of 256/512/1024. Second residual axis improved competing prediction, but rank-two regression recovered more weak mechanisms and met the joint target more frequently (101/128 vs 97/128). Two-axis recurrence provided little beyond one pass. Permuted false family rates exceeded nominal calibration. No additional Sahu computation. Archive checkpoints remain in the uploaded archive; per-fit tables and metadata committed.
