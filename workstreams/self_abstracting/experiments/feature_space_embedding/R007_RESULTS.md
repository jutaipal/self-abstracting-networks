# R007 — probabilistic feature geometry: completed results

[Precommitted protocol](R007_PROTOCOL.md), [source](probabilistic_map.py), [complete results](r007/metrics.tsv), [catalogues and membership tests](r007/catalogues.json), [coordinates](r007/coordinates.tsv), [synthetic figure](r007/synthetic.png), [digits figure](r007/digits.png), [environment](r007/environment.txt). Source commit c4a93cf; generated data commit 978c695. GitHub Actions run 50039766324 succeeded. Four new synthetic seeds 6210–6213, two pure nulls, one new digits split. All completed; 60 method/dataset evaluations plus two null catalogues. No UMAP run.

## Demonstrated findings

raw_full 0.736217 / 0.281616 / 0.951014 / 0.894207
means_full 0.870669 / 0.491047 / 0.840367 / 0.780856
posterior_full 0.853394 / 0.479629 / 0.745901 / 0.715365
balanced_full 0.864179 / 0.490975 / 0.723098 / 0.695214
raw_PCA 0.435512 / 0.030905 / 0.530690 / 0.539043
raw_tSNE 0.510383 / 0.066466 / 0.895239 / 0.853904
selected_tSNE 0.727669 / 0.281784 / 0.904730 / 0.901763
pair_tSNE 0.752950 / 0.337925 / 0.850585 / 0.831234
expanded_tSNE 0.805663 / 0.363391 / 0.738698 / 0.710327
posterior_tSNE 0.807946 / 0.346928 / 0.655878 / 0.659950
balanced_tSNE 0.852504 / 0.492038 / 0.602613 / 0.602015
balanced_PCA 0.803885 / 0.331842 / 0.452674 / 0.496222

Columns above: synthetic macro AP / rarest mechanism AP / digits macro AP / digits neighbor majority accuracy. See R007_summary.tsv for tabular data. Synthetic balanced posterior t-SNE improves macro AP over raw t-SNE in all four seeds (.9400,.9356,.7528,.7816 vs .5000,.4887,.4696,.5832). Expanded mean t-SNE also improves all four. Balanced posterior outperforms expanded mean t-SNE in all four, but posterior without balancing is mixed; the full mean-score space has higher macro AP than full posterior or balanced posterior space. Balanced 2D macro AP .8525 remains below full mean scores .8707, as expected from lossy display. Rare AP .4920 vs raw .0665, highly heterogeneous: .9208,1,.0216,.0258. Expanded groups contain 40,40,32,32 of 40 true variables, no extras; best overlap by mechanism [8,8,8,8,8] for first two, [8,8,8,8,0] for last two. Pair-cliques found 2 rare members in third seed but expansion lost that seed; preserve an evidence ledger rather than replacing confirmed cores with failed expanded groups. Overlapping groups/duplicate abstractions (7,5,4,5 groups rather than exactly five) not solved. Both pure nulls returned zero groups. No calibration guarantee from two nulls.

Digits: raw t-SNE .8952, selected-variable .9047, pair-clique .8506, expanded mean .7387, posterior .6559, balanced .6026. Thus balancing and compression harm this real-data control. The mixture model fits independent Bernoulli classes, not digit strokes; discovered modules may be correlated fragments, not reusable meaningful features. No comparison to raw grayscale digits, optimized UMAP, or stronger feature learning. A positive synthetic result does not establish practical biological superiority. Single-anchor control from R006 explains most expansion gain; R007 does not repeat it, so do not ascribe the new improvement uniquely to recursive abstraction. No formal significance claim from four seeds. Labels only used for color and evaluation, not feature discovery or embedding.

## Mathematical interpretation

Let f_j(x) be the posterior activity probability from the module model, not a calibrated causal label. Use squared feature distance sum_j w_j(f_j(x)-f_j(y))^2. For IID x,y the expected contribution of j is 2 w_j Var(f_j). Equalizing this term suggests inverse variance weights, bounded here by a 3-fold coordinate scale (9-fold squared distance weight). This defines a geometry for equal emphasis on supported features, not a universal optimum. Correlated/duplicated modules can overcount evidence; posterior uncertainty and original residual features should be retained. Independent confirmation validates specified coordinate-association nulls, not correctness of the mixture probabilities. t-SNE is unchanged; the methodological contribution is learning the geometry prior to visualization. An explicit feature-anchored linear/biplot layout with recorded projection loss could make axes interpretable, but is not evaluated here.

## Next practical step

Preserve confirmed cores when expansion fails; distinguish redundant vs genuine overlapping modules and compare residual retention. Test real biological data with independently annotated motifs or gene programs, donor/replicate-separated discovery and evaluation. Compare raw and standard feature-selected UMAP/t-SNE, NMF/PCA, and feature-first embeddings; evaluate rare mechanism AP, trustworthiness relative to full feature space, reproducibility and explicit feature attribution. Use external annotations only for evaluation in the unsupervised test. Distinguish supervised expression-associated motif maps from unsupervised embeddings. No novelty or universal performance claim.
