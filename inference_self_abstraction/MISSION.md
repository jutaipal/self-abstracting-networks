# Research Mission — Inference-Time Self-Abstraction (`inference-time-self-abstraction`)

> **Nothing is sacred except predictive performance, calibrated uncertainty, and honest scientific falsification.**
> Following [`AGENTS.md`](../AGENTS.md) and [`MISSION.md`](../MISSION.md), all prototypes in this branch are expendable working hypotheses evaluated on locked multi-metric scoreboards.

---

## 1. Objective

Extend the `self-abstracting-networks` + `autoseed` paradigm from **offline training-time abstraction** to **online inference-time self-abstraction (ITSA)**: systems that execute inside a cheap compressed abstraction $Z = \phi(X)$ until an encountered inference collision (concrete invariant contradiction, signed `Autoseed-Anomaly` / negative shoulder, dormant ick hit, or collective prequential surprise) exposes that the abstraction collapsed a genuine distinction—triggering reversible, anchor-preserving local de-abstraction and MDL-guarded episode consolidation.

This is explicitly distinct from offline synthetic counterexample generation (already well covered in `adversarial-self-abstractor` and `adversarial-self-extraction`).

---

## 2. Locked Multi-Metric Evaluation Protocol (`AGENTS.md` F45)

Every benchmark in this branch must report the full multi-metric vector (never a single scalar):
1. **Overall predictive & probabilistic calibration:** RMSE, $R^2$, strictly proper NLL (bits/sample), 90% PI coverage, PIT calibration error.
2. **Rare / epistatic / shifted stratum performance:** rare-stratum RMSE, structural recovery, false-edit count, and **anchor drift** on uncollided inputs (catastrophic forgetting audit).
3. **Catastrophic error rate & tail:** $\Pr(|y - \hat{y}| > \tau_{\text{cat}})$ and $q_{99}$ error.
4. **Explicit baselines & ablations:** additive ceiling (`Additive_Ridge` / `Static_Additive`), static compressed/library model, continuous `TTT` (online SGD/LMS), uncalibrated `Greedy_N1_ITSA`, one-way `ITSA_ExpandOnly`, bidirectional `ITSA_Full`, and `Oracle`.
5. **Pure-null FWER control:** 50–200 independent stationary/permuted null episodes verifying false-revision FWER $\le 5\%$ and zero drift under pure noise.

---

## 3. Decoupling Terrain from Vehicle

- **Terrain (invariants, locked splits, null controls):**
  - `proofs/InferenceSelfAbstraction.lean` — 24 compiler-verified Lean 4.37.1 theorems setting exact impossibility bounds, compute–risk thresholds, anchor-preservation identities, and noise walls.
  - `benchmark_synthetic_itsa.py` — 4 controlled regimes (Zero-Label CEGAR, Signed Autoseed-Anomaly, Online Prequential Epistatic Shift, 200-Null Stationary FWER).
  - `benchmark_real_itsa.py` — strictly causal online streams on real human `GRB2-SH3` double mutants (62,189 unseen doubles + `2VWF.pdb` 3D contact audit), real `Domainome 1.0` unseen human domains (`PF00046` & `PF00096`), and real public-domain Mozart & Haydn string quartet movements (125 Discovery vs. 124 Untouched Confirmation + 200 stationary nulls).
- **Vehicle (replaceable solver):**
  - `itsa_engine.py` — 3-timescale collision-gated anchor-preserving ITSA engine (`SignedAutoseedAnomalyDetector`, `InferenceTimeSelfAbstractor`). Replace freely whenever a stronger method beats the locked multi-metric scoreboard cleanly.
