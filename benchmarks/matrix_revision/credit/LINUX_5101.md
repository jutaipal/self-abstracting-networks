# Linux predictive-credit evaluation

20 December 2026. Frozen design in SEARCH.md; 49,140 fits, 39 conditions, 21 arms, 60 paired seeds 5101–5160. Uploaded credit_results.zip passed ZIP integrity check; every case/arm has 60 rows. Archive SHA256: e0f61fa331211e9c8b24b78074f3cde6640a2a1fa8179ce39ef9f663e73cc013.

## Results

| Case | Clean MSE soft_gate → warm | Net skill soft_gate → warm | Hidden-only skill soft_gate → warm |
|---|---|---|---|
| Common 48:1 | .004864 → .000800 | .884521 → .992484 | .977409 → .992597 |
| Rare 48:1 | .003695 → .001215 | .686182 → .955721 | .955077 → .959079 |
| Rare 120:1, n=1024 | .012359 → .016232 | .122036 → .551538 | .904707 → .551777 |
| Rare 120:1, n=256 | .065507 → .050542 | -4.825206 → -.325795 | .654108 → .083205 |

Rare 48:1 clean error decreases 67.1%; 98.5% of net skill improvement is attributable to reduced decoy responses rather than improved hidden-only skill. Noisy R² .999382 → .999417. Mean fit time .019690 → .066774 s. Frozen first penalty (warm_once) achieves MSE .001240 and net skill .952075; recursion provides only a small additional gain. At the 120:1 edge warm_once is better than warm on both MSE (.015579) and net skill (.639476). Permuted-label warm test R² is -.014455 and -.014379 in the two controls.

## Interpretation and limitations

Predictive deletion improves prediction and decoy suppression under moderate masking, but can erase genuine weak features under severe masking. High aggregate R² is not evidence of mechanism recovery. Synthetic supplied detector bank, not sequence-level biological validation. Dense matrix solves increase compute cost; no evidence yet of scalable compute advantage. Conditional deletion is exact for a fixed ridge readout, not independent validation of the full learning path.

Next hypothesis: separate permission to explore (detector motion) from permission to contribute (readout shrinkage), preserving candidate mobility while suppressing unsupported predictions. Test against frozen penalties and fixed candidate motion, with fresh seeds and permutation controls. This is a proposal, not a demonstrated result.

Raw archive retained by user; this commit records the verified summary, not the raw archive. No model code changed.
