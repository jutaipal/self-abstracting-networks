# MR002 follow-up: conditional growth, contraction, and confirmation

17 Dec 2026. Six seeds 41001–41006: original three + three fresh. Independently executed NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 on CPU. Exact MR001 generator copied into mr002_revision.py (local name mr003.py, SHA256 2404000e4271cd91d692e330b9f48c3aa2acc76bbe7eb6dd206cf8bd072b4d26), confirmation script mr002_confirm.py (local confirm.py with import from mr003, SHA256 f604fed961dec6c20870fd5a23fc06be497c0354938b01b8cb3972330f2cce60). Distinct names used because concurrent thread created MR003–MR005. Reproduce with python mr002_revision.py 41001 41002 41003 41004 41005 41006 and python mr002_confirm.py same seed arguments. First batch timed out after five completed seeds; sixth rerun separately, no missing outcomes. Full 114 method-seed evaluations and 5472 mechanism rows available in conversation download mr003_results.zip; rounded per-seed summary preserved below, not full raw JSON in Git.

Same MR001 data and counterfactual metrics (training 6000, validation 1500, test 2000; 64 interventions per mechanism); first 4500 for proposal, remaining 1500 for independent confirmation. Ridge alpha 1,5,20,80 selected by validation; fit on all 6000. One-pass exact marginal ranking; MR002 recursive exact (four batches); greedy four per step; conditional four per step (ridge-adjusted candidate variance denominator via conditional Gram matrix; heuristic score, not a calibrated test); temporary expansion by 16 then prune by fitted coefficient times centered support SD. Budgets 32/48/64. Confirm: 64-bank from four residual steps; conditional OLS on independent 1500, Holm alpha .05 or .2, keep accepted identities, refit all 6000. Relative tests assume correctly specified bank, independent Gaussian errors; omitted effects may bias coefficients. Adaptive budget: validation chooses nested prefix length 32/40/44/48/56/64 of the same 64-bank and ridge alpha; no test labels used. No equivalence test or actual motif-family pooling, no full neural rewrite. Motifscan C and CNN not rerun here. Original three seeds reproduce published MR002 exact baseline and oracle to printed precision. No compute matching; exact generator favours exact representation.

Mean over all six seeds, IID excess / active identities / final size / rarest-bin signed effect recovery / null clean-pair MSE:
| Method | IID | Active | Size | Tail | Null MSE |
|---|---:|---:|---:|---:|---:|
| onepass 32 | 3.45839 | 16 | 32 | .10214 | .00246 |
| recursive 32 | .97994 | 30.667 | 32 | .45129 | .00008 |
| greedy4 32 | .80933 | 32 | 32 | .51169 | 0 |
| conditional4 32 | .80811 | 32 | 32 | .52974 | 0 |
| expand-prune 32 | .77525 | 32 | 32 | .49770 | 0 |
| onepass 48 | 2.26268 | 22.5 | 48 | .28102 | .00497 |
| recursive 48 | .05296 | 39.833 | 48 | .96444 | .00467 |
| greedy4 48 | .07821 | 40 | 48 | .95034 | .01694 |
| conditional4 48 | .07805 | 40 | 48 | .95058 | .01764 |
| expand-prune 48 | .07811 | 40 | 48 | .95008 | .01244 |
| onepass 64 | 1.37881 | 28.5 | 64 | .47808 | .00633 |
| recursive 64 | .11478 | 40 | 64 | .93315 | .03084 |
| greedy4 64 | .14844 | 40 | 64 | .93269 | .04403 |
| conditional4 64 | .14454 | 40 | 64 | .93285 | .04379 |
| expand-prune 64 | .15038 | 40 | 64 | .93122 | .04643 |
| oracle | .03826 | 40 | 48 | .96634 | .04139 |
| confirm .05 | .04672 | 39.833 | 39.833 | .95187 | 0 |
| confirm .2 | .04672 | 39.833 | 39.833 | .95187 | 0 |
| adaptive budget | .04368 | 40 | 49.333 | .96573 | .00318 |

Adaptive budget sizes 44,56,56,44,48,48; all 40 active motifs recovered on all 6 seeds. Confirmation retains all 40 in 5/6 and 39 in seed 41005; no selected inactive or unrelated words, zero clean null response (in this exact additive setup). This seed's excess risk .131657 vs adaptive .035239. Adaptive is better than fixed64 in 6/6; mean best choice on this limited set, not universal. On 32 budget expand-prune better in aggregate IID, conditional4 better in tail; at 48/64 slower finer search often overfits more. Adaptive and confirmation no family generalisation needed for exact unrelated random words. Do not overstate novelty: these are classical conditional forward selection, ridge, validation and holdout inference. Next use MR004 PWM/context/interactions, where pooling is genuinely useful, and preserve unconfirmed evidence rather than erase it. Compare against same fixed motifs plus free features, with separate model and per-mechanism metrics.
