# Structural seed retention

Synthetic pilot independently rerun with identical output. 100 seeds per condition; 16 inputs, 120 pairs, 560 triples; 12 retained seeds, 8 rounds of 24 unique triple tests, 6 unrestricted per round when sufficient eligible candidates. Pair-to-triple eligibility uses incidence matrix product S U^T == 2. Prior favors within-group pairs in four groups of four. Retention bonus 0.25, prior bonus 0.35. Independent discovery and confirmation samples of 512 each; signed parity effects 0.55, Gaussian noise, both standardized scores exceed 3.5 with matching sign.

Mean true discoveries (out of four), false discoveries, tested:
```
aligned uniform [1.22 0 192]
aligned prior [2.60 0 192]
aligned wrong [0.46 0 192]
unaligned uniform [1.46 0 192]
unaligned prior [1.51 0 192]
unaligned wrong [1.48 0 192]
null uniform [0 0 192]
null prior [0 0 192]
null wrong [0 0 192]
```
Synthetic modular prior, not connectome-derived. Prior alignment is deliberately planted; no claim of biological transfer. Unaligned triples may still contain a favored pair. Next: mixed aligned and anti-aligned mechanisms, adaptive prior and matched budget, then real motif-derived priors. Structural priors allocate exploration, never predictive weight.
