# Conditional boundary revision: MR004 seed 42005

Protocol 5ab30fa, source cf88714, local executed source Git blob
edbbd8a12615e7916a3073c8e517890e70031281 matches repository.
Unchanged MR004 generator and held-out interventions. One fresh
seed. 4216 deduplicated candidate corrections, 96 parent groups.
C used repeatedly to choose among 16 candidates per round,
not a confirmation p-value. V selects final ridge, T independent.
No true motif identities used in discovery.

| Method | IID excess MSE | Skill quartiles | Null intervention MSE | Channels |
|---|---:|---|---:|---:|
| Frozen supported | 1.200212 | .772704,.541534,.371763,.239859 | .428968 |96|
| Marginal revision |1.216851|.772620,.533727,.367411,.238194|.425239|103|
| Conditional revision |1.227711|.764244,.532891,.371635,.232556|.428749|108|
| All corrections ridge |1.330350|.750685,.513738,.370021,.235232|.413012|4312|

All methods lack explicit pair channels; pair skill approximately zero
for first three (numerical precision) and -.00454 for all corrections.
Marginal selected 7 corrections; conditional selected all 12.
Validation MSE 5.032975,5.031935,5.070851,5.109337 respectively.
Final ridge alpha 5,5,5,20. Conditional score is the exact discovery
penalized objective decrease (two context coefficients, Schur
complement) for the supplied candidate additions, and each C prediction
includes the refit of existing coefficients. It is not an independent
statistical significance test. More precise discovery optimization
does not prevent overfitting the enormous candidate language; repeated
C selection can reward noise. Also the correction language has mainly
unions of exact variants, not continuous PWM likelihood, and no
conditional pair rescue. More edits are not intrinsically beneficial.
The pilot gives no support for this particular local revision on
this dataset. Preserve the supported pooled baseline as control.
Full result (including traces and bank) archived in conversation
as conditional_42005.json; key summary above. Next: real
measured-expression pilot and better structured proposal language,
not tuning these same test observations.
