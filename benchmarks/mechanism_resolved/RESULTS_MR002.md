# MR002 — balanced residual discovery
[Completed workflow 50124285908](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50124285908); original seed 41001 and independent seeds 41002,41003. Mean IID excess MSE, mean signed effect recovery in nominal rank bins, mean active identities recovered (out of 40).
| Method | IID MSE | 1–12 | 13–24 | 25–36 | 37–48 | Identities |
|---|---:|---:|---:|---:|---:|---:|
| Onepass motifscan 32 | .977838 | .995079 | .837581 | .692824 | .648696 | 31.667 |
| Recursive motifscan 32 | .736074 | 1.006594 | .913086 | .763376 | .533485 | 32 |
| Onepass motifscan 64 | .689876 | .995353 | .901443 | .847512 | .769779 | 35.333 |
| Recursive motifscan 64 | .128846 | .997715 | .985766 | .954426 | .930558 | 40 |
| Onepass exact score 32 | 3.458704 | .788361 | .435976 | .227928 | .032519 | 15 |
| Recursive exact score 32 | .977370 | 1.008043 | .910595 | .662820 | .432533 | 30 |
| Onepass exact score 64 | 1.421536 | .963444 | .810445 | .483846 | .490964 | 27.667 |
| Recursive exact score 64 | .102809 | .999660 | .987454 | .956372 | .934043 | 40 |
| Oracle | .032012 | 1.009097 | 1.005873 | .985775 | .966217 | 40 |
The corrected recursive 64-bank recovers all 40 identities on each seed; exact residual score is slightly better than motifscan. This is evidence for conditional residual pursuit, not unique evidence for self-abstraction. At budget 32 the motifscan tail actually deteriorates relative to one pass. No calibrated discovery FDR, exact additive synthetic problem, same-data residual fit, only two fresh seeds. Results preserved from verified CI logs.
