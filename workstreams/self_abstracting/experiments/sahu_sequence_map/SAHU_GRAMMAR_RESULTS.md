# R012 — conditional Sahu spacing: completed, underpowered

[Protocol](SAHU_GRAMMAR_PROTOCOL.md), [source](sahu_grammar.py), [all outputs](sahu_r012), [successful retry](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50051538834). Source 35834af, original run 50051130248 failed composition assertion; correction 5ab5d9e recognizes RC-equivalent composition; retry succeeded. Same R011 matched pairs and catalogue, not fresh independent replication.

## Hypothesis and outcomes

Test whether thresholded motif-pair distance features carry residual promoter/shuffle information after accounting for motif scores, motif counts and unspaced pair presence. Second nuisance bank includes di/tri composition. 11 ungapped parent matrices, 66 unordered pairs including self pairs, 16 spacing predicates per pair, 1,056 candidates in each nuisance bank (2,112 reported tests).

**The confirmation step was underpowered by design.** Only 8 candidates reached the minimum of 20 discordant discovery pairs. None reached 20 discordant confirmation pairs; maximum discovery discordance 34, confirmation maximum 10. In either nuisance bank only one candidate (GGGCATGT/GACATGT, gaps 0–20) reached discovery p<.01 (28 discordant discovery pairs, p=.008123 or .006406). Only 5 discordant confirmation pairs, ineligible, assigned p=1 by the minimum-support rule. No candidate accepted, not a meaningful demonstration of absence of grammar. Retain all candidates and support counts. Do not equate p=1 for ineligible tests with negative evidence. With binary motif thresholds calibrated at roughly the upper 1% of background sequence maxima, a pair of qualifying nonoverlapping sites is sparse. These tests are exploratory, including reuse of R011 confirmation in motif catalogue construction; no calibrated FWER or causal interpretation.

| Nuisance model | Added spacing features | Evaluation pair logloss | Pair accuracy |
|---|---:|---:|---:|
| Motif | 0 | .523345 | .7305 |
| Motif | 1056 (ridge) | .542854 | .7310 |
| Motif + di/tri counts | 0 | .500701 | .7590 |
| Motif + di/tri counts | 1056 (ridge) | .504663 | .7585 |

No confirmed features, so no grammar augmentation map generated. The unchanged unweighted 19-score UMAP AP .679355 vs kmer UMAP .619854 is not new replication. Fixed ridge C=1, no optimization; all-candidate addition worsens logloss, not proof that every grammar feature is useless. Sequence membership versus own shuffle, no measured transcription activities; even successful conditional enrichment would not establish transcriptional synergy.

## Next targeted test

Preserve rare motif evidence as continuous affinity scores rather than hard 99th-percentile hits. Discover a small family of soft pair features using the old discovery pairs, compare coarse spacing windows with single-gap and unspaced soft features conditional on continuous motif scores and sequence composition. Test on genuinely unused autoseed pair rows, preserving RC grouping and composition; fix the chosen hypotheses before new confirmation. Report effective sample support, null calibration, matched prediction and feature attribution. No outcome-driven relaxation of current confirmation threshold. The failure of all hard-threshold candidates to reach adequate confirmation support makes this a direct test of the principal sensitivity hypothesis, rather than a claim of biological absence.
