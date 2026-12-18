# DREAM random promoter challenge: small pilot (2026-12-18)

Prompt context: "OK, go on. Then figure out the DREAM" following IBIS benchmarking.

Dataset and scoring: https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022 (commit `f7b2e197f673319aaae3ef460b7f9980f74304af`); https://doi.org/10.1038/s41587-024-02414-w ; https://zenodo.org/records/10633252 . The original challenge trained on 6,739,258 random yeast promoters and 71,103 designed test sequences, including variants and motif perturbations.

## Pilot protocol

Install NumPy, SciPy, scikit-learn, and motifscan source `1ded5c05cb67aeb6e8d52a2a4b469fe06807fc3b`. Download `data/demo_train.txt` from the official GitHub repo (blob `7a9a0981a10c42b876984debea82bed8eaa6b904`, SHA256 `277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede`). `demo_val.txt` has the identical blob and bytes, so cannot be an independent holdout. Do not use it as validation.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python dream_pilot.py /path/to/demo_train.txt --out dream_pilot.json`

Only 110 nt constructs with the exact fixed flanks and unambiguous 80 nt variable regions are retained (5,197). Group exact sequence / reverse complements before 60:20:20 train-validation-test splitting (3,117/1,040/1,040; seed 1729). Ridge regularization selected by validation MSE. Feature-first motif discovery is on training high-vs-low and low-vs-high quartiles only, then fit a ridge model on strand-specific max binding, log-sum occupancy and 3 window maxima per motif plus mononucleotide composition. Experimental baselines are ridge all-k-mer counts 1–3 and 1–5. These are pilot scores, not official challenge scores, and one split only. The full model has not been run.

| Model | Features | held-out Pearson r² | Spearman rho |
|---|---:|---:|---:|
| Mono | 4 | .1401 | .3809 |
| 1–3-mers | 84 | .3666 | .6205 |
| 1–5-mers | 1364 | .3071 | .5669 |
| Nine PWM features + mono | 94 | .1893 | .4466 |

A compact but naive high-vs-low feature-first model is weaker than short k-mer regression. This is an honest baseline. Next direction: explicitly learn short features first, then use support-weighted residual motif discovery, protecting rare lower-dimensional effects while retaining the general model. Evaluate with full official training data, untouched designed test set, official weighted Pearson/Spearman and per-mechanism scores (particularly SNV pairs and motif perturbations); compare model size, number of persistent features, parameter count and data efficiency against published Prix Fixe/Camformer baselines. Avoid using official designed test sequences for development or tuning.
