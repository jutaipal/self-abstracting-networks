# Search-Floor + Finite-TF-Reservoir, Pure Discrete `C=10`, and Adjustable Nucleosome Competition

Seven verbatim research-relevant prompts from an Antigravity session on 2026-12-24–25 (`16:54–01:52 UTC`; raw timestamps `-08:00` where recorded). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 7 |
| Recorded timestamps | 6 |
| Marked fragments | 0 |
| Research branch | `vep-footprint-baselines` (`3d131af`, `bb03fd4`, `34e0051`) |
| Base | `vep-footprint-baselines` (`08924dc`) |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

1. Implemented `SearchFloorReservoirC10Net` (exact zero occupancy below learned nonspecific search floor $\tau_{\text{ns}, k}$, finite TF copy-number reservoir $\sum p \le N_k$, `C=10` 3D steric competition, unlabeled background quantile calibration, and optional STE binary mode) and `PureDiscreteC10Model` (hard search-floor cutoff, integer TF molecule budgets, discrete greedy `C=10` steric exclusion + opposite-groove co-binding, and closed-form ridge/logistic readout) in `benchmarks/vep_game/search_floor_models.py` (`3d131af`).
2. Verified all mathematical invariants and exact `0.0` Native == live localhost GAME HTTP equivalence in `benchmarks/vep_game/test_search_floor_models.py`, and benchmarked all regimes across `vep_3d_cooccupancy_unseen_pairs`, `feature_kept_sahu_soft_pwm`, `exp_sahu_signal_vs_shuffle`, and `exp_dream_demo` (`3d131af`).
3. Added `NucleosomeCompetitionField` (`use_nucleosome=True` in `SearchFloorReservoirC10Net`) with RC-symmetric GC/poly(dA:dT)/10.5-bp rotational phasing specificity, low-weight zero-anchored adjustable concentration scale $\alpha_{\text{nuc}}$ (default `0.02`), per-TF pioneer sensitivity, and exact Mirny (2010) collaborative eviction; verified physics and ran controlled A/B benchmarks across `vep_nuc_collaborative`, `vep_3d_cooccupancy`, `exp_sahu_signal_vs_shuffle`, and `exp_dream_demo` (`bb03fd4`).
4. Added constant 100-bp DNA flanks (`280 bp` total) for full 147-bp nucleosome masking (`nuc_half_window=73`), separated calibrated chemical potential `mu_nuc` from coupling gate `alpha_nuc`, and ran full-dataset 3-way (`no_nuc` vs `flat_nuc` vs `spec_nuc`) audits on all 30,000 Sahu human STARR-seq sequences and all 5,197 intact DREAM yeast promoters (`34e0051`).
