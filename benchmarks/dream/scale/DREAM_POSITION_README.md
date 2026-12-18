# DREAM: motif positions, occupancy, and free residual filters (2026-12-18)

User prompt: "we need to add motif positioning relative to TSS to the model, and free filters probably also"

This extends the 300k/20k/20k experiment from `dream_scale.py`, using its already-fitted 50-motif effective PWM export `dream_residual_leashed_model.json`. Official private evaluation uses `dream_leaderboard.py`; no new motif discovery or alpha/leash tuning was performed. Training, feature normalization, ridge penalties and free filter checkpoint selection use the original train/validation sets only. The designed test has been consulted across exploratory models, so it is not a pristine independent confirmation set.

## Positional reference

GEO GSE254493 (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254493) gives an 89 nt proximal scaffold extending to the theoretical TSS. Its 80 nt random insert is therefore approximately -169 through -90 in coordinates relative to that nominal boundary (not each construct's empirically measured TSS). This matches prior 80-mer trimming; binding sites spanning the constant flanks are not included. Use motif centre, not start, and align reverse-complement hits to the same forward-coordinate frame. Five triangular basis functions spanning the variable region have knots at -169, -149.25, -129.5, -109.75, -90. Smooth position weights form a partition of unity at all legal sites.

For motif m, strand s, and site centred at p, use activation a=expm1(clip(log-odds,0,5)) as in earlier model. For each strand and basis h_j, features are sum_p h_j(p)*a and max_p h_j(p)*a, plus the original global both-strand max; explicitly test strand totals and the two positional pooling alternatives. A ridge readout uses the same 84 short-k-mer columns. This is low-dimensional position-dependent regulation rather than a separate parameter at every nucleotide. Frozen effective PFM shape includes the previous alpha plus leash; its optimal shape may change under the new positional model. Test joint tuning next.

The free branch adds 24 fully trainable unconstrained convolution kernels of 11 bp with shared reverse-complement scanning and same five position knots. ReLU site activations, smooth average and maximum by position and orientation; scalar linear residual readout. Start with zero readout, train only the free branch (1,561 parameters) on errors of the best fixed positional model selected by validation MSE. Freeze its PFM catalogue and expression readout. No interactions between fixed and free filters in this first control. This isolates unexplained sequence-level features from the representation already discovered.

## Reproduce

Using the preceding experiment's sample, official indices/ground truth and model export:

```bash
OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 python dream_position.py --sample scaled.npz --model dream_residual_leashed_model.json --official official --cache pos_cache.npy --out dream_position_results.json --epochs 4 --nfree 24 --width 11 --batch 2048 --threads 6
python test_dream_position.py
```
CPU tested. Cache has 411,103 rows × 1,234 float32 columns (~2 GB), includes all original 340,000 random and 71,103 designed promoters, no target values. Reuse only for exactly the same sequence input and effective PFM bank. The numerical test verifies valid-window alignment for each orientation, basis partition, original global max equivalence, sum decomposition, and finite free-filter gradient. No third-party raw sequence data redistributed. 

## Fixed-PWM ablation

| Variant | Validation MSE | Random holdout Pearson r² | Official private Pearson score | SNV r² | Motif tiling r² |
|---|---:|---:|---:|---:|---:|
| Previous 50 PWM alpha+leash | 3.3771 | .3946 | .3540 | .257 | .322 |
| 1–5mer ridge | 3.2832 | .4113 | .3279 | .225 | .420 |
| Refit global max | 3.3493 | .3994 | .3582 | .259 | .330 |
| Global max + strand sums | 3.3000 | .4086 | .3702 | .260 | .379 |
| Global max + position-dependent max | 3.2897 | .4092 | .3716 | .260 | .393 |
| Global max + position-dependent sum | 3.2722 | .4133 | .3740 | .261 | .404 |
| Global max + position-dependent sum and max | **3.2668** | **.4143** | **.3759** | .257 | **.440** |

The selected positional readout uses 1,134 columns, ridge alpha 100. Occupancy and position independently help on validation, despite fixed PWM shapes. Motif tiling improves from .322 to .440, now beating ridge's .420; SNV prediction barely changes. The fixed model is still far behind the .82 winner. The extra parameters are linear and represent explicit, smooth functions of position; not a free dense network. To assess physical interpretability, inspect fitted positional reading coefficients by motif and strand (correlated PWM bank means individual coefficients may not be causal or uniquely estimated).
