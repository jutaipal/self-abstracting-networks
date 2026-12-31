# Mission — Functional Hypersphere Subtraction (`benchmarks/functional_hypersphere`)

**Ultimate Objective:** Remove sampling noise from trained predictive models (including heterogeneous neural networks) by identifying reproducible functional structure in $L^2(\mu)$ and reconstructing a compact, explicit, executable computational graph around it — achieving better generalization, lower computational cost, and higher interpretability than parent models and ensembles.

**Decisive Question:** Does noise-corrected functional graph reconstruction provide genuine value **beyond simply averaging independent models (`Ensemble_Disjoint` & `Ensemble_FullData`)** at matched data and compute budgets?

## Inviolable Scientific Constraints
1. **Strict split isolation:** Parent replicas train strictly on disjoint partitions of `X_disc` (with internal early-stopping slice only); confirmation Kraft–MDL gating uses `X_cf`; function-space FHS uses independent unlabeled probes `X_probe`; all reported accuracy, OOD, rare-stratum, catastrophic-error, and calibration metrics are computed strictly on untouched `X_test_id` and `X_test_ood`.
2. **Matched budgets & strong baselines:** Compare against `Single_MLP`, `Single_MLP_Reg`, `Pruned_MLP`, `Ensemble_Disjoint` (matched total data), `Ensemble_FullData` (bootstrap full-data ensemble ceiling), `Distilled_MLP`, `SingleModel_FHS`, `FHS_Spectral` (operator ablation), `FHS_Graph_Crystal`, and `FHS_Graph_BiDir`.
3. **Full F45 evaluation vector:** Report ID/OOD RMSE, rare-stratum RMSE, catastrophic error %, $q_{99}$, proper Gaussian NLL (bits/sample), 95% coverage, active-variable recovery (Precision/Recall/F1/FP), parameter count, inference FLOPs/sample, and structural MDL bits.
4. **Honest falsification:** Explicitly include and preserve regimes designed to break FHS (`S1_PureNoise`, `S2a_Confounder_SameEnv`, `S8_DenseUnstructured`) alongside regimes where FHS is hypothesized to win (`S2b_Confounder_CrossEnv`, `S3_RareMasked`, `S4_XOR_Complementary`, `S5_CrossArchitecture`, `S6_NestedIntrinsicDim`, `S7_CollinearCollective`).
