# R010 — conditional motif-spacing grammar: completed

Protocol/source c60ccec, generated data c623f5e, workflow [50044665298](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50044665298) succeeded. [Protocol](GRAMMAR_PROTOCOL.md), [source](grammar.py), [raw results, sequence arrays, candidate tests and maps](grammar_r010), [summary](GRAMMAR_summary.tsv). Three fresh signal datasets, one no-grammar control, 40 method-dataset evaluations. No Sahu sequences used.

## Hypothesis and results

Reuse the previously learned motifscan primitives to discover spacing-dependent activity beyond monomer and unspaced pair effects. Both planted windows, ETS/AP1 3–5 bp and rare Ebox/Ebox 7–9 bp, were confirmed in all three signal seeds in both the PWM and exact-consensus banks; all six corresponding exact gaps also passed in all three seeds. The true pooled window was the most significant discovery candidate within its respective pair in each PWM signal seed. Pooled windows have substantially smaller nominal p-values than single gaps, but this high-power setting does not establish a discovery advantage over single-gap testing. Mean results:

| bank | method | mean selected | excess MSE | rule1 AP | rule2 AP |
|---|---|---:|---:|---:|---:|
| PWM | monomers | 0.00 | 0.256513 | 0.190062 | 0.152540 |
| PWM | confirmed_single | 7.67 | 0.161193 | 0.774831 | 0.756635 |
| PWM | confirmed_windows | 10.33 | 0.159336 | 0.791283 | 0.760446 |
| PWM | confirmed_all | 18.00 | 0.160224 | 0.793873 | 0.766404 |
| PWM | all_ridge | 300.00 | 0.163499 | 0.786814 | 0.759632 |
| exact | monomers | 0.00 | 0.231892 | 0.188941 | 0.216568 |
| exact | confirmed_single | 8.67 | 0.153006 | 0.780193 | 0.754746 |
| exact | confirmed_windows | 13.67 | 0.152086 | 0.787396 | 0.759837 |
| exact | confirmed_all | 22.33 | 0.152916 | 0.791958 | 0.756822 |
| exact | all_ridge | 300.00 | 0.156490 | 0.791281 | 0.763246 |

Excess MSE against the noiseless simulated target; baseline termed monomers in TSV actually includes GC, motif counts and unspaced pair indicators. In seed 9200, PWM monomer geometry UMAP rule1/rule2 AP .240463/.097636 vs confirmed composite grammar .851031/.733251. This is a label-informed feature discovery followed by label-free layout, not unsupervised inference of regulatory activity. All 300 candidates ridge also substantially improves prediction, so unique advantage of evidence filtering is small here. Exact-consensus control yields lower risk than PWM in all three matched signal runs for all methods. No demonstrated PWM abstraction advantage; previous PWMs are learned largely from exact words.

## Interpret with caution

Overlapping intervals are redundant hypotheses, not multiple distinct mechanisms. Negative coefficients at gaps outside the true positive window reflect conditional comparisons against the average activity of the unspaced pair, not evidence for a new repressive interaction. The extra gapped-motif/AP1 window in seeds 9201 and 9202 may be a proxy for the ETS/AP1 interaction. In the no-grammar control PWM accepted two windows (GCCACCTG/CACGTG gaps 6–8 and 8–10), exact accepted none. The response has main effects of planted sites, which observed imperfect motif counts and pair covariates do not fully capture. Thus this control exposes either model misspecification or statistical false positives; cannot attribute to a genuine grammar mechanism. The full candidate bank yields high spacing-label retrieval even in the no-grammar control because it encodes spacing irrespective of function. A useful geometry alone is NOT functional evidence. No causal inference or empirical FWER claim from one control. The residualized coefficient test is approximate; tiny carrier sets, model errors, and correlated hypotheses matter. Need group-level comparison of alternative spacing shapes with held-out validation, uncertainty in site calls, nulls that preserve main effects, and matched raw word/gapped kmer and neural controls. Need a lower-signal sample-size/amplitude sweep to test genuine increased statistical sensitivity rather than strong-rule recovery. No complete recursive abstraction cycle demonstrated.

## Biological dataset status

Sahu public archive inventory workflow 50042767921 failed (HTTP 504 then curl timeout after 600 seconds with 1,734,850,484 of 3,485,949,111 bytes). Exact local files absent in motifscan public main. Archive not inventoried or analyzed. Do not equate any synthetic result with Sahu biology. The published paper reports largely additive activities with weak grammar; the next real-data test must be capable of returning no interaction. Paper DOI 10.1038/s41588-021-01009-4; random enhancer GSE180153; separate motif grammar library GSE180151. Local signal/input files or a complete archive are needed for the requested exact sequence benchmark.
