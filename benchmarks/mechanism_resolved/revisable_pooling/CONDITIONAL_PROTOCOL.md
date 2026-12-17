# Conditional motif-boundary revision (pilot protocol)

Fresh seed 42005 of unchanged MR004 generator (retest.py).
D4500, C1500, V1500, T2000. Learn supported96 bank on D only.
Propose member subsets and observed single-mismatch extensions
near each family, min discovery support 3, with duplicates and
existing channels excluded. Keep parent bank and add corrections.
Compare frozen, marginal residual proposal and conditional ridge
gain proposal, same shortlist16, C prediction selection, max12
additions, fixed discovery ridge5, minimum C MSE gain .001.
Conditional gain accounts for existing main/previous correction
columns and their ridge penalty via Schur complement. Both
methods jointly refit after each accepted edit. Also dense joint
ridge with all correction candidates, a conventional soft control.
All select final ridge alpha from 1,5,20,80 on V after fitting D+C.
Test IID truth error, quartile intervention skill, pair skill
(no explicit pair channels here), null intervention error and
channel count. This is additive boundary particularisation,
not true graph replacement or TF pair rescue. Fresh seed pilot,
not a multi-seed confirmatory comparison. No significance claim
for adaptively C-selected edits. C and V not used for final test.
No matched compute, compare actual feature counts. Strong negative
results should be preserved. Then move to measured expression data.
