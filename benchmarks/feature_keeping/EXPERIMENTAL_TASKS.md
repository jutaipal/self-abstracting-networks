# Experimental prediction tasks

Experimental prediction is the ultimate objective. Simple synthetic and feature-kept tasks have known ground truth; raw experimental tasks do not have complete mechanistic ground truth.

## EXP-SAHU — raw human regulatory activity
Use original quantitative sequence/activity pairs from Sahu et al. (2022), DOI 10.1038/s41588-021-01009-4, data archive https://doi.org/10.5281/zenodo.5101420 and GEO GSE180158. Preserve assay, cell context, replicate and library identifiers. Verify sequence-to-label mapping and assay-specific target definition before training. The autoseed signal and shuffled sequence files used in the feature-kept pilot are not a substitute for measured quantitative labels; shuffled controls are not measured inactive sequences.

## EXP-DREAM — raw yeast promoter expression
Use original measured sequence/expression pairs from https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022. Start with the demo file for parser and execution checks, then use the full challenge data and official evaluation splits/metrics where available. Preserve measured labels, sequence orientation and promoter context. Do not use test labels for model selection.

## Shared protocol
- Compare random CNN, PWM initialisation, motifteach, fixed PWM ridge, analytical graph surgery and recursive self-abstraction, with matched prior information and reported compute.
- Report Pearson, Spearman, R², MSE, absolute-error 99th percentile and worst 1% mean absolute error. Stratify errors by measured expression and independently defined rare/common motif carriers; report sample sizes. These are predictive strata, not mechanistic ground truth.
- Report prediction sensitivity/specificity only for predefined measured endpoints with justified thresholds. Retention of independently measured perturbation effects may be evaluated if available; otherwise report checkpoint prediction stability separately from true mechanism retention.
- Use exact/RC deduplication, sequence-similarity and shared-library/replicate leakage audits; group related observations before splitting. Report official challenge evaluation separately from stricter independent splits.
- Fit preprocessing, motif discovery and hyperparameters on training/validation only. Preserve raw predictions, split manifests, seeds, code versions and timings. Use dependence-preserving label permutation controls.
- Pair with feature-kept and simple synthetic tasks to measure mechanism recovery, specificity, retention and catastrophic failure against known ground truth.

Status: task specifications registered. Quantitative Sahu input retrieval, DREAM full-data ingestion, leakage audits and executable model adapters remain to be implemented and validated. No experimental performance claimed.
