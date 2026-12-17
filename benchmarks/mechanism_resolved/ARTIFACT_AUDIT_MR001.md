# MR001 downloaded artifact audit

The actual artifact ZIP was downloaded and parsed locally. Counts and metrics below are calculated from the full JSON, not extrapolated from workflow summary. 48 identities x 8 models; 20–52 valid clean perturbation pairs per identity. Natural train carrier range 58–3030; rank bins are nominal insertion ranks, not strictly ordered by observed carrier count (incidental sequence matches and correlated motifs can alter support). Exact source and artifact linked in RESULTS_MR001.md.

| Method | active identities selected | active effects >=50% of true signed magnitude | mean absolute bias across 40 active effects | RMS predicted effect on 8 null controls |
|---|---:|---:|---:|---:|
| motifscan exact seed | 30 | 30 | 0.875566 | 0.073286 |
| motifscan PWM | 30 | 5 | 2.097773 | 0.923842 |
| recursive motifscan | 18 | 17 | 1.718898 | 0.368069 |
| oracle | 40 | 40 | 0.139452 | 0.172382 |
| CNN | N/A | 5 | 2.396728 | 0.706518 |
| wake/sleep | N/A | 5 | 2.399693 | 0.703116 |
| ordinary continued CNN | N/A | 5 | 2.348636 | 0.729401 |
| motifteach | N/A | 5 | 2.348799 | 0.728823 |

Identity recovery applies to explicit seed banks only. One-pass bank returned 32 distinct canonical words (30 active, no planted null); iterative bank 64 (18 active, no planted null). Unplanted seed identities are not necessarily independently false mechanisms; overlapping/shifted proxies possible. Not calibrated FDR. The oracle includes the eight known nulls and estimates their weights. Threshold effect recovery is descriptive, not a calibrated significance test; overestimation counts as recovered.

CNN validation MSE was still decreasing (15.3153 at first epoch, 11.3633 at epoch 20, 11.2079 after continuation), so convergence is NOT established. This is an early-training result, not proof that a CNN cannot eventually recover the features. A stronger reverse-complement-invariant model and substantially longer training are required. The low-rank/sparse kernel rewrite only changes the second convolution, not feature discovery in the first layer. The recursive growth failure is confounded by asymmetric candidate order and bank size, and cannot falsify recursive abstraction.

[Observed support scorecard](MR001_observed_support.tsv) sorts 40 active motifs by actual number of training carriers and bins into four equal groups of 10. Most rare group 58–82 carriers, one-pass motifscan effect recovery .5679, CNN .0255, oracle .9489; within 50% of the true signed effect: 6/10, 0/10, 10/10 respectively. Macro clean pair skill averages 1 - MSE / beta^2 for each active motif; 1 perfect, 0 zero-effect predictor, negative worse. Ranking by carriers is still an imperfect proxy for conditional information because of collinearity, as shown by the correlated incidental matches.
