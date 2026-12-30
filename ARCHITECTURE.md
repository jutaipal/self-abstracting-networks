# Self-Abstracting Networks (SAN) Architecture (`SAN_CONTRACT_VERSION = "0.1"`)

> **Mission:** Scientific interoperability, replaceability, and future development freedom across the entire SAN research programme. The core contracts are designed to remain useful **even if every current self-abstraction algorithm is eventually superseded**.

---

## 1. Layered Overview

```text
Layer 0: san.core      (stdlib + NumPy ONLY — zero Torch, SciPy, NetworkX, or Autoseed)
         ├── Core protocols: Predictor (pure), Generator (pure), OnlineLearner (causal), Learner
         ├── Optional capabilities: HasRules, HasUncertainty, HasDescriptionLength, Reversible,
         │                          FeatureProposer, JointModel
         └── Value types: Prediction, UncertaintyEstimate, ResidualPacket, DescriptionLength,
                          CostReport, Provenance, Rule, RevisionRecord, RevisionHistory,
                          AbstractionReport, StructurePrior

Layer 1: san.guards    (optional canonical statistical & MDL guards; stdlib + NumPy)
         ├── kraft.py       : kraft_selection_bits, kraft_warp_margin_bits, effective_candidate_rank,
         │                    kraft_residual_selection_bits, CoveringNetKraftGate
         ├── shift.py       : UniversalVilleSwitch, UniversalVilleShiftGate, ReversePageCUSUM,
         │                    ZeroLabelCollisionRouter
         ├── phase.py       : SpectralRLCTPhaseSwitch (Gram X^T X), estimate_spectral_deff
         │                    (centered covariance Ridge DoF), crystal_fluid_mdl_gate
         ├── hypersphere.py : conformal_hypersphere_denoise, hypersphere_denoise_1edit,
         │                    PerLayerAutoAbstractionGate, measure_positional_coupling
         └── THEORY_PROVENANCE registry separating formally proved Lean 4 theorems from
             tested Python numerical implementations & empirical applicability boundaries.

Layer 2: Independently Usable Specialists (lazy-loaded; zero forced cross-imports)
         ├── san.asa        : Consolidated Adversarial Self-Abstractor (merges ASA + ASE)
         │                    ├── GenerativeASA & FeatureKeeperASA (mode="generative")
         │                    ├── PredictiveASA (mode="predictive", alias "discriminative")
         │                    └── JointASA (shared JointModel contract + legacy "hybrid" fallback)
         ├── san.itsa       : Inference-Time Self-Abstraction (wraps ANY san.core.Predictor)
         │                    ├── DynamicReversibleITSA (flat O(1) reverse CUSUM + Version Space)
         │                    ├── HierarchicalTriPermissionITSA (tri-permission + orthogonal pairs + EIG)
         │                    ├── InferenceTimeSelfAbstractor (ITSAEngine), SignedAutoseedAnomalyDetector
         │                    └── LogitContrastSteerer (frozen LLM/diffusion token logit steering)
         ├── san.autoseed   : Thin optional bridge to independently installable `autoseed_graph`
         │                    ├── LayerCakeAbstractor (Predictor + Learner + HasRules)
         │                    └── AutoseedMotifProposer (FeatureProposer for kmer_nd & fastmotifs)
         ├── san.advisers   : Optional common Adviser protocol (stdlib + NumPy; optional optuna/ortools)
         │                    ├── AlgorithmicAdviser, OptunaStrategyAdviser (ask/tell), CPSATCombinatorialAdviser
         │                    ├── ReasoningHelperAdviser (jutaipal/reasoning_helper F03-F47 audits + MaturityPolicy)
         │                    ├── LLMAdviser (MockLLMProvider + pure-stdlib OpenAICompatibleHTTPProvider)
         │                    └── HumanAdviser (async suspend/resume JSON exchange), CompositeAdviser
         ├── san.session    : Optional persistent, steerable multi-round SANSession (pure JSON; zero pickle)
         │                    └── step/run, ask/tell, formulate_questions, pause/resume, checkpoint/rollback,
         │                        anti-adaptive val_screen/val_confirm cumulative Kraft gating
         ├── san.visionary  : Optional stall-triggered sparse beyond-horizon escape solver (stdlib + NumPy)
         │                    ├── PriorEffortField (sell-out KDE gradient, spiked-PC unmasking, realizable
         │                    │   road-less-travelled weights, negative-PMI holes, F46 sparse bulge, H_prior)
         │                    ├── VisionaryEscapeSolver (R >= R_min > H_curr, sparse s in {1,2,3}, vMF vague
         │                    │   cone + minimax Warp-11 jumper, R <- 2R basin-escape escalation, Kraft Destructor)
         │                    ├── run_advice_deviation_ladder (light lazy_on_stall 4-stage anti-slop ladder:
         │                    │   follow -> perturbed -> orthogonal+reverse -> out_of_advice Warp 11)
         │                    └── VisionaryAdviser, AdviceDeviationAdviser, VisionaryDirectionProposer
         └── san.eval       : Paradigm-neutral evaluation
                              ├── evaluate_predictor_f45 & evaluate_generator
                              ├── evaluate_online_causal (enforces predict_one before observe/revise)
                              └── GamePredictorAdapter (thin native + GAME JSON equivalence bridge)

Layer 3: Backward-Compatibility Shims (zero breakage; bit-for-bit default invariance)
         └── self_abstractor_api.py | self_abstractor_theory_primitives.py
             adversarial_self_extraction | adversarial_self_abstractor
```

---

## 2. Design Principles

1. **Minimalism & Future Freedom (`san.core`):**
   - Structural subtyping (`typing.Protocol`) — **no learner is forced to inherit from any SAN base class**.
   - Explicit rules (`HasRules`), uncertainty decomposition (`HasUncertainty`), MDL accounting (`HasDescriptionLength`), and checkpoints (`Reversible`) are **optional capabilities**, so continuous neural networks, kernel methods, probabilistic programs, and novel future architectures participate with minimal friction.
2. **Strict Causal Separation:**
   - `Predictor.predict(X)` and `OnlineLearner.predict_one(x)` are strictly pure (no label access, no persistent state mutation).
   - `san.eval.evaluate_online_causal` structurally enforces `predict_one(x_t)` → `observe(x_t, y_t)` → `revise()`, preventing future-information leakage.
3. **Consolidated ASA (Retiring ASE as a Parallel Paradigm):**
   - Original prompts (`adversarial_self_abstractor/PROMPTS.md` Prompts 1–8 and `adversarial_self_extraction/PROMPTS.md` Prompt 1) confirm ASA and ASE originated from the same objective and evolved complementary generative and predictive capabilities.
   - Consolidated under `san.asa` (`GenerativeASA`, `PredictiveASA`, `JointASA`) while preserving `adversarial_self_extraction`, `self_abstractor_api.py`, `mode="discriminative"`, and `mode="hybrid"` as 100% backward-compatible shims.
4. **Independently Installable `autoseed_graph`:**
   - `jutaipal/autoseed_graph` remains an independent repo and pip package (`numpy` + `networkx` + optional C/OpenMP `fastmotifs`) with zero dependency on `san` or PyTorch.
   - `san.autoseed` loads `autoseed_graph` lazily (standard import → `SAN_AUTOSEED_GRAPH_PATH` env var → optional relative sibling checkout) with zero hardcoded machine/user paths, raising `OptionalDependencyError` cleanly when absent.

---

## 3. Mathematical Primitive Reconciliation Audit

Before consolidating primitives into `san.guards`, divergent implementations were audited for mathematical equivalence:

| Primitive Pair | Equivalence Verdict | Resolution in `san.guards` |
| :--- | :--- | :--- |
| `UniversalVilleSwitch` (`55d20b6`) vs. `UniversalVilleShiftGate` (`62ce3aa`) | **Equivalent** (`K=2` specialization, verified `< 1e-12` bits) | Unified on `UniversalVilleSwitch` (added `update_log2_lr`); `UniversalVilleShiftGate` is a thin verified wrapper. |
| `conformal_hypersphere_denoise` (`55d20b6`) vs. `compress_feature_hypersphere` (`62ce3aa`) | **Equivalent** (same conformal soft-threshold / L2-ball formula) | Unified in `san.guards.hypersphere`; `compress_feature_hypersphere` aliases `conformal_hypersphere_denoise`. Kept count-space `hypersphere_denoise_1edit` separate. Explicit warning against blind use on correlated continuous Ridge weights. |
| `SpectralRLCTPhaseSwitch` (`55d20b6`) vs. `estimate_spectral_deff` (`62ce3aa`) | **NOT equivalent!** (`X^T X` uncentered Gram log-det `d_eff` vs. `X_c^T X_c / N` centered covariance Ridge trace DoF) | **Kept explicitly separate** with exact formulas and assumptions documented in `san.guards.phase` and `THEORY_PROVENANCE`. |
| `crystal_fluid_mdl_gate` (val blend, 5-bit header) vs. `fit_1bit_crystal_fluid_hybrid` (causal Ridge Rissanen) | **NOT equivalent!** (different statistical models) | **Kept explicitly separate**: post-hoc blend gate in `san.guards.phase`; causal Ridge residual hybrid in `adversarial_self_extraction/core/fluid_hybrid.py`. |

Every guard's formal verification status vs. tested numerical implementation is inspectable at runtime via `san.guards.THEORY_PROVENANCE`.

---

## 4. Cross-Branch Coordination Contracts

This branch (`unified-self-abstractor-api`) does **not** take ownership of ongoing domain or theoretical research on sibling branches:

| Specialist Branch | Owned Artifacts | Interface Contract with `san` |
| :--- | :--- | :--- |
| `inference-time-self-abstraction` (`e1d3d0d`) | Lean 4 proofs (101 theorems), ITSA benchmarks & new dynamic/hierarchical algorithms | `inference_self_abstraction/{itsa_engine,dynamic_reversible_itsa,hierarchical_tri_permission_itsa}.py` runtime snapshot synced cleanly; `san.itsa.{DynamicReversibleITSA,HierarchicalTriPermissionITSA}` wrap any `san.core.Predictor`. |
| `adversarial-self-abstractor` (`71a8911`, `2eeebb6`) | DNA/Protein 3D MD/voxel distillation (`protein_dms/`), Kraft+BCE+Fluid router | Reconciled `proposer_router.py` (Kraft + native Bernoulli-BCE + Fluid + Feature-Keeper); 3D protein physics pipelines remain independent consumers of `san.core` / `san.eval`. |
| `adversarial-self-extraction` (`d5384c0`) | Synthetic/Omniglot/Music generative benchmarks & Phase-6 hybrid | Reconciled Phase-6 `fluid_hybrid.py`, `replace_swap`, `kraft_meff`, shifted returns into `san.asa.GenerativeASA` while preserving `adversarial_self_extraction` shim. |
| `jutaipal/autoseed_graph` (`main@6fb7906`) | Standalone C/OpenMP `fastmotifs`, `kmer_nd`, `layer_cake`, `hierarchical_pwm` | Zero SAN dependency; consumed via lazy optional `san.autoseed` bridge. |
| `flagship` / `vep-game-benchmarks` | 160–173 TF StatMech / LegNet / EvoFlow DNA models | Implement `san.core.Predictor` to use `san.eval.evaluate_predictor_f45`, `san.eval.GamePredictorAdapter`, or `san.itsa.DynamicReversibleITSA`. |

---

## 5. Distinct Research Tracks & Unresolved Problems

1. **Joint ASA Research Track (intentionally separated from engineering consolidation):**
   - `san.asa.JointASA` and `san.core.JointModel` establish the minimal engineering contract for co-improving a single shared generative+predictive model under a reversible joint MDL+Kraft gate.
   - Designing and scientifically validating general-purpose shared `JointModel` architectures (e.g., coupling causal sequence EBMs / Feature-Keepers with predictive sequence-to-expression heads on real genomic/music/protein benchmarks, and tuning $\lambda_{\text{pred}}$ without generative-vs-predictive interference) remains an **open scientific research track**, not a claimed solved method.
2. **Continuous & Correlated Weight Denoising:**
   - As verified in the Option B human K562 consolidation audit, `conformal_hypersphere_denoise` helps discrete count/excess shells (`Hypersphere-ADM`) but can hurt correlated continuous Ridge weights if applied without a Val-MDL gate. Correlated-design hypersphere denoising remains open.
3. **Syncing Future Upstream Changes:**
   - Because `inference_self_abstraction/{itsa_engine,dynamic_reversible_itsa}.py` and `adversarial_self_abstractor/proposer_router.py` were reconciled from sibling branches, future upstream updates should either sync through `san.core` contracts or be merged explicitly before `main` consolidation.
4. **Independent Review Required Before `main` Merge:**
   - All changes live strictly on `unified-self-abstractor-api`; `main` has not been modified. Submit `ARCHITECTURE.md`, `san/`, `SAN_SESSION_VALIDATION_REPORT.md`, and `tests/` for independent review prior to any consolidation into `main`.
5. **Interactive Multi-Round Session & Adviser Infrastructure (`san.session` + `san.advisers`):**
   - `SANSession` owns persistent multi-round orchestration, cumulative search accounting, anti-adaptive `val_screen`/`val_confirm` splitting, safe declarative advice validation (`validate_advice_safety`), checkpoint/rollback, and JSON-only persistence (`save`/`load`).
   - Specialist adviser algorithms (domain-specific LLM prompt policies, specialized CP-SAT formulations, or advanced Bayesian optimizers) belong in separate research threads implementing the common `san.advisers.Adviser` protocol. See [`SAN_SESSION_VALIDATION_REPORT.md`](SAN_SESSION_VALIDATION_REPORT.md).
