# Search-Floor + Finite-TF-Reservoir and Pure Discrete `C=10` Occupancy Models

Three verbatim research-relevant prompts from an Antigravity session on 2026-12-24 (`16:54–16:55 UTC`; raw timestamps `-08:00` where recorded). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 3 |
| Recorded timestamps | 2 |
| Marked fragments | 0 |
| Research branch | `vep-footprint-baselines` (`3d131af`) |
| Base | `vep-footprint-baselines` (`08924dc`) |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

1. Implemented `SearchFloorReservoirC10Net` (exact zero occupancy below learned nonspecific search floor $\tau_{\text{ns}, k}$, finite TF copy-number reservoir $\sum p \le N_k$, `C=10` 3D steric competition, unlabeled background quantile calibration, and optional STE binary mode) and `PureDiscreteC10Model` (hard search-floor cutoff, integer TF molecule budgets, discrete greedy `C=10` steric exclusion + opposite-groove co-binding, and closed-form ridge/logistic readout) in `benchmarks/vep_game/search_floor_models.py`.
2. Verified all mathematical invariants and exact `0.0` Native == live localhost GAME HTTP equivalence in `benchmarks/vep_game/test_search_floor_models.py`.
3. Benchmarked all regimes head-to-head across `vep_3d_cooccupancy_unseen_pairs`, `feature_kept_sahu_soft_pwm`, `exp_sahu_signal_vs_shuffle`, and `exp_dream_demo` (`benchmarks/vep_game/run_search_floor_benchmark.py`, `SEARCH_FLOOR_DISCRETE_RESULTS.md`, `search_floor_benchmark_results.json`, `search_floor_benchmark.log`), preserving both positive and negative results.
