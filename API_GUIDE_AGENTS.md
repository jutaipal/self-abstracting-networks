# Self-Abstractor API Contract — For AI Agents

This document is the exact machine-actionable specification for calling, extending, composing, and testing the SAN architecture (`san/`) and the backward-compatible legacy facade (`self_abstractor_api.py`). See [ARCHITECTURE.md](ARCHITECTURE.md) for cross-branch contracts and theory-vs-implementation provenance, and [REPORT_STYLE_GUIDE.md](REPORT_STYLE_GUIDE.md) for the mandatory dual-audience reporting contract (Human *Nature*/*Science* Brief PDF + Agent Verification Markdown/JSON). Follow `AGENTS.md` (multi-metric evaluation, zero leakage, preserve negative findings) alongside these contracts.

---

## 1. Entry Points & Imports

- **SAN Core Protocols & Value Types (NumPy-only, zero Torch/Autoseed):**
  - `from san.core import SAN_CONTRACT_VERSION, Predictor, Generator, OnlineLearner, Learner, FeatureProposer, JointModel, HasRules, HasUncertainty, HasDescriptionLength, Reversible, capabilities_of`
  - `from san.core import Prediction, UncertaintyEstimate, ResidualPacket, DescriptionLength, CostReport, Provenance, Rule, CandidateProposal, RevisionRecord, RevisionHistory, AbstractionReport, StructurePrior`
- **Canonical Optional Guards (`san.guards`, NumPy-only, with `THEORY_PROVENANCE`):**
  - `from san.guards import THEORY_PROVENANCE, kraft_selection_bits, kraft_warp_margin_bits, effective_candidate_rank, kraft_residual_selection_bits, CoveringNetKraftGate`
  - `from san.guards import UniversalVilleSwitch, UniversalVilleShiftGate, ReversePageCUSUM, ZeroLabelCollisionRouter`
  - `from san.guards import SpectralRLCTPhaseSwitch, estimate_spectral_deff, crystal_fluid_mdl_gate`
  - `from san.guards import conformal_hypersphere_denoise, compress_feature_hypersphere, hypersphere_denoise_1edit, PerLayerAutoAbstractionGate, measure_positional_coupling`
  - **NOTE:** `SpectralRLCTPhaseSwitch` (uncentered `X^T X` Gram log-det) and `estimate_spectral_deff` (centered `X_c^T X_c / N` Ridge trace DoF) are mathematically distinct — check `THEORY_PROVENANCE` before choosing.
- **Independently Usable Specialists:**
  - Consolidated ASA: `from san.asa import GenerativeASA, FeatureKeeperASA, PredictiveASA, JointASA, JointASAConfig`
  - Inference-Time SA: `from san.itsa import DynamicReversibleITSA, HierarchicalTriPermissionITSA, discover_correlated_pair_groups, select_next_query_eig, OrthogonalPairGroup, HierarchicalDormantTree, InferenceTimeSelfAbstractor, SignedAutoseedAnomalyDetector, LearnedComputeAllocator, LogitContrastSteerer`
  - Optional Autoseed Graph Bridge: `from san.autoseed import LayerCakeAbstractor, AutoseedMotifProposer, is_autoseed_graph_available, load_autoseed_graph`
  - Evaluation & GAME: `from san.eval import evaluate_predictor_f45, evaluate_generator, evaluate_online_causal, GamePredictorAdapter`
  - Common Adviser Protocol & Optional Adapters (zero heavy deps by default; `optuna`/`ortools` optional): `from san.advisers import Adviser, Advice, AdviceAction, Question, AdviserBudget, AdviserCapabilities, AlgorithmicAdviser, OptunaStrategyAdviser, CPSATCombinatorialAdviser, ReasoningHelperAdviser, ReasoningAudit, MaturityPolicy, assess_maturity_policy, FAILURE_MODE_CATALOG, load_reasoning_helper_docs, LLMAdviser, MockLLMProvider, OpenAICompatibleHTTPProvider, HumanAdviser, CompositeAdviser, validate_advice_safety`
  - Persistent Steerable Multi-Round Session (pure JSON persistence, zero pickle): `from san.session import SANSession, SessionBudget, FeatureSpec, InterventionRecord, RoundReport, make_feature_spec`
  - Stall-Triggered Visionary Escape, Manifold Controls & Advice Deviation (pure stdlib + NumPy, zero Torch/SciPy): `from san.visionary import PriorEffortField, VisionaryEscapeSolver, VisionaryDestructor, VisionaryDirectionProposer, VisionaryJump, EscapeReport, SubtractiveVisionOperator, StereotypicVisionOperator, NestedMacroInvariantOperator, VALID_VISION_MODES, SigmaInvControlProjector, ControlProjectionResult, OrthogonalCraftAxisOperator, run_advice_deviation_ladder, DeviationReport, VisionaryAdviser, AdviceDeviationAdviser, VALID_DEVIATION_MODES, bessel_ratio_vmf, optimal_vmf_kappa, sample_vmf_sphere, sample_beyond_horizon_radius`
  - MDL-Gated Online Node Registry, Bit Attribution & Dudkin–Ershov Hierarchy Selector (pure stdlib + NumPy, zero Torch/SciPy): `from san.hasa import DualAutoseedNodeRegistry, OnlineNodeIngestionDecision, BitAttributionCertificate, HierarchyMDLSelection, dudkin_ershov_hierarchy_mdl_select`
  - **Certified Numeric Residual Injector (`SAN`, pure NumPy, `san.core.Predictor` + `HasRules`):** `from san.hasa import CertifiedResidualInjector, inject_certified_residual` — wraps `LongTailPWMStabilizer`; `predict(X, base_pred=...) -> san.core.Prediction`; reports `has_formal_guarantee=True`, `guarantee_tier="lean_mdl_fwer_pfer"`, scale-invariant `base_orth_cosine`, `explain_terms()`, `get_rules()`, and `to_hasa_pillar()`.
  - **Cross-Domain Semantic Composer (`SC`, pure stdlib + NumPy, strictly decoupled — `import san.visionary` MUST NOT import `san.hasa`):** `from san.visionary import SemanticComposer, StructuralConcept, CompositionBlueprint, ConflictResolution` — `compose(instruction=..., base=..., inject=..., target_medium=..., mode=..., context_gate=..., llm_fn=...) -> CompositionBlueprint` (`has_formal_guarantee=False`, `guarantee_tier="structural_heuristic_no_fwer"`, 7D domain-neutral structural vector, supports `nested_inject`, `orthogonal_fuse`, and `contrast_peel`; lazy bridge `compose_numeric(X, y, ...)` raises `ValueError` if either `X` or `y` is `None`).

### Quick Selector & 3-Line Contracts (`SAN` vs. `SC`)

| Use Case | Entry Point | Return Type | `has_formal_guarantee` |
|---|---|---|---|
| Numeric residual / long-tail feature / prior injection on `(X, y)` | `san.hasa.inject_certified_residual(X, y, ...)` | `CertifiedResidualInjector` (`Predictor` → `Prediction`) | `True` (`lean_mdl_fwer_pfer`) |
| Full multi-cycle symbolic + EKI orchestration | `san.hasa.HASAOrchestrator` | `HASARunReport` | `True` (`Tier0Gatekeeper` Kraft MDL) |
| Cross-domain semantic / structural composition (no numeric `y`) | `san.visionary.SemanticComposer().compose(...)` | `CompositionBlueprint` | `False` (`structural_heuristic_no_fwer`) |

```python
# Certified Numeric Injector (SAN)
from san.hasa import inject_certified_residual
inj = inject_certified_residual(X_tr, y_tr, base_pred=base_tr, fp_tolerance=0.05)
pred = inj.predict(X_te, base_pred=base_te)  # san.core.Prediction; inj.get_rules()

# Cross-Domain Semantic Composer (SC)
from san.visionary import SemanticComposer
bp = SemanticComposer().compose("Peel baroque shred from Yngwie")  # mode == "contrast_peel"
```
- **Adding a New Learning Algorithm (Zero Inheritance Required):**
  - Implement `predict(X) -> np.ndarray | Prediction` (`Predictor`) for offline models, or `predict_one(x)` / `observe(x, y)` / `revise()` / `start_episode()` (`OnlineLearner`) for online models, or `propose(data, residuals, current_rules)` (`FeatureProposer`) to plug into ASA.
  - Rules, uncertainty decompositions, MDL accounting, and checkpointing are strictly optional; never fabricate dummy rules for continuous architectures.
- **Backward-Compatible Legacy Facade (100% preserved):**
  - `from self_abstractor_api import run_self_abstractor, StructurePrior, PRIOR_PRESETS, UnifiedAbstractionResult`
  - Canonical mode aliases `"predictive"` (→ `"discriminative"`) and `"joint"` (→ `"hybrid"` sequential fallback) are accepted alongside all legacy modes.
- **Companion `autoseed_graph@main` hooks (`v0.1.8+`):** `layer_cake` (`null_mode="model_score"`, `layer_cake_fit_binary|multiclass|gaussian`, `confounder_cols`, `backtrack=True`, `propose_representations=True`, `predict`/`predict_logits(..., include_confounders=True|False)`, `hypersphere_compress=True`, `crystal_fluid_mdl_gate`) and `hierarchical_pwm.fit_hierarchical_pwm(..., mode="pwm"|"kmer", subtract=True|False)`.
- **Legacy Direct Engines (preserved as shims):** `from adversarial_self_extraction import AdversarialSelfExtractor, ASEConfig, StructurePrior` and `from adversarial_self_abstractor.unified_fqw_abstractor import UnifiedFQWSelfAbstractor`.

---

## 2. Exact Mode Dispatch Matrix

| `mode` | Required Arguments | Underlying Engine | Outputs in `UnifiedAbstractionResult` |
|---|---|---|---|
| `"generative"` | `adapter`, `train_samples`, `val_samples` *(or `train_samples` alone when `null_strategy="feature_keeper"`)* | `AdversarialSelfExtractor` *(or `CausalFeatureKeeper` / `MaxEntFeatureKeeper`)* | `backend_result: ASEResult` (or Feature-Keeper dict + optional `rebuilt_samples`), `rules: List[Rule]`, `summary_metrics` (`val_nll_bits`, `val_mdl_bits`, `stop_reason`, plus `entropy_bits`/`rebuilt_fidelity`/`verbatim_copy_rate`/`individuality_surprisal` when `rebuild_samples > 0`) |
| `"discriminative"` | `f_ai`, `X_train`, `y_train`, `X_val`, `y_val` | `UnifiedFQWSelfAbstractor` | `backend_result: {"engine", "fit_output"}`, `rules: List[Rule]`, `summary_metrics` (`n_operators`, `val_r2`, `val_mdl_bits`, `geometry_profile`) |
| `"hybrid"` | Union of `"generative"` + `"discriminative"` | Both engines sequentially | Combined `rules`, nested `summary_metrics["generative" | "discriminative"]` |
| `"combined"` | `adapter`, `train_samples`, `val_samples` (+ optional `adversary_levels=(0,1,2)`, optional `f_ai`+`X/y`) | `AdversarialSelfExtractor` w/ `EnsembleDiscriminator` (+ optional `UnifiedFQWSelfAbstractor`) | `summary_metrics["per_adversary_auc"]` (per-critic AUC breakdown), `rules`, `warp_events` |
| `"inference"` | `target_samples`, `draft_generator`, `cal_prompts` | `_run_inference_mode` | `backend_result: InferenceAbstractionArtifact`, `rules: List[Rule]`, `summary_metrics` (`rounds_executed`, `n_token_min`, `n_motif_min`, `n_motif_max`, `final_zero_count_rate`) |
| `"auto"` | Any valid subset above | Auto-dispatched deterministically | Same as resolved mode (`result.mode` records resolved string) |

### Callback Contract for `mode="inference"`
- `draft_generator(cal_prompts: Sequence[Any], artifact: Optional[InferenceAbstractionArtifact]) -> Sequence[Any]`
  - Round 1 receives `artifact=None` (unsteered or base-steered probe).
  - Round $r \ge 2$ receives the updated `InferenceAbstractionArtifact` from round $r-1$.
  - **MUST strip prompt prefixes** before returning generated spans (or pass a `tokenize_fn` that strips them) so calibration prompt words are never mistaken for generator slop.
  - **MUST keep `cal_prompts` strictly disjoint** from evaluation/test prompts.

---

## 3. `StructurePrior` JSON Schema & Semantics

All fields are optional (`null` = `"auto"`, strict no-op):

```json
{
  "expected_complexity_ratio": "low | medium | high | float in (0, 1] | null",
  "topology": "1d_seq | 2d_grid | 3d_spatiotemporal | graph | null",
  "causality_mode": "causal | bidirectional | anchored | null",
  "locality_radius": "int >= 1 | null",
  "n_scales": "int >= 1 | null",
  "scale_factors": "[int, ...] | null",
  "segmentation": "fixed | delimiter | surprisal_peaks | null",
  "invariances": "['translation', 'rc', 'entity_renaming', 'transposition', 'rotation'] | null",
  "polarity_prior": "max | min | two_sided | null",
  "preferred_rule_kinds": "['ngram', 'exception', ...] | null",
  "periodicity": "float > 0 | null",
  "memory_slots": "int >= 1 | null",
  "memory_decay": "persistent | decay_on_use | adaptive | null",
  "intrinsic_dimensionality": "int >= 1 (effective dimension / latent rank d_eff) | null",
  "noise_level": "float in [0.0, 1.0] (expected irreducible noise floor / 1 - R^2_ceil) | null",
  "interaction_order": "int >= 1 (1=additive, 2=pairwise epistasis, 3+=higher-order) | null",
  "sparsity": "float in (0.0, 1.0] (expected active-mechanism fraction) | null",
  "feature_tail_exponent": "float > 0 (power-law tail exponent alpha; <=2.0 heavy rare tail) | null",
  "regime_heterogeneity": "stationary | mixture | nonstationary | null",
  "confounder_structure": "none | composition | dinucleotide | length | batch | null  [wired in Feature-Keeper Q_0]",
  "measurement_link": "linear | log | boltzmann | binary | null",
  "prior_mode": "soft | strict",
  "prior_strength": 1.0
}
```

**Wiring Transparency Contract (`PRIOR_FIELD_STATUS`):**
- Every run with a non-empty `prior` automatically emits `res.summary_metrics["prior_wiring_audit"] = {"wired": [...], "unwired": [...]}` (and `python3 -m self_abstractor_api --show-prior-status` prints the full matrix).
- Fields marked `declared_for_future` (such as `topology`, `n_scales`, `segmentation`) are strictly validated and serialized now so schemas remain stable, while transparently reporting that they do not yet mutate solver internals in that mode.
- `confounder_structure` (`"composition"` / `"dinucleotide"` / `"none"`) is directly wired into `CausalFeatureKeeper.fit(..., init_confounder=...)` under `null_strategy="feature_keeper"` (pre-seeding protected lag-1 transitions into $Q_0$ for `"dinucleotide"`).
- Optional Feature-Keeper & Layer-Cake kwargs on `run_self_abstractor(...)` (strictly no-op under defaults):
  - `warp_gate: "fixed" | "kraft"` (default `"fixed"`, `warp_kraft_alpha=0.05`): Law-2 zero-val-peeking warp guard running internal warp recruitment on train-only CV and gating $K_{\text{out}} \in \{1, 2\}$ endpoints via `kraft_warp_margin_bits`.
  - `gate_mode: "fixed" | "kraft" | "kraft_meff"` (default `"fixed"`, `kraft_alpha=0.05`): per-cycle anytime Telescoping Kraft (`"kraft"`) or non-double-counting participation-ratio effective-rank Kraft (`"kraft_meff"`, Phase 6 / Wall 5).
  - `null_strategy: "auto" | "static" | "feature_keeper"` (default `"auto"`).
  - `feature_keeper_alpha: float = 0.05` (internal `n_null=39`, telescoping Kraft round tax $\log_2(\ell(\ell+1))$).
  - `crystal_fluid_gate: bool = False` (1-bit Val-MDL switch + 4-bit quantized $\alpha$, 5-bit header).
  - `rebuild_samples: int = 0` (draws $x' \sim Q_{L^*}$ and logs `entropy_bits`, `rebuilt_fidelity`, `verbatim_copy_rate`, `individuality_surprisal`).
  - `hypersphere_denoise: bool = False` (Val-MDL-gated conformal hypersphere noise-push-out compression on extracted Feature-Keeper weights).
- In `adversarial_self_abstractor/proposer_router.py`, `run_mixed_self_abstraction(...)` accepts optional `"feature_keeper"` schedule tier (`run_feature_keeper_round`), `null_strategy="feature_keeper"`, and `feature_keeper_alpha=0.05`.
- In `adversarial_self_abstractor/cli.py`, `_apply_cli_prior_and_ping_pong()` wires `--mode`, `--stage`, `--warp`, `--warp-type`, `--warp-gate`, `--gate-mode`, `--prior`, `--ping-pong`, `--null-strategy`, `--feature-keeper-alpha`, `--crystal-fluid-gate`, `--hypersphere-denoise`, and `--rebuild-samples`, printing explicit `[cli-audit]` notices for any field unsupported by the DNA/DMS CLI backend.

Available presets (`PRIOR_PRESETS`): `blind_default`, `rule_governed_1d`, `literary_prose`, `metered_verse`, `genomic_regulatory`, `inference_online_cal`.

---

## 3B. Search-Control Parameters (`stage`, `warp` & `warp_type`)

Separate **data expectations** (`StructurePrior`) from **search-phase control** (`stage`, `warp`, `warp_type`):

- `stage`: `"auto" | "bootstrap" | "mid_search" | "polish" | "escape"` (alias `"warp"` → `"escape"`).
- `warp`: `"auto"` or integer `0..11` (validated strictly; `bool`, `<0`, `>11` raise `ValueError`).
- `warp_type`: `"jump"` *(alias `"tunnel"`, default)* | `"landscape"` *(alias `"homotopy"`)* | `"both"`.
  - **Type 1 — `warp_type="jump"` (move through the undisturbed landscape):**
    - `0..10`: widens 2-step `pair_emerge` (`pair_pool` 4 → 12) + cross-polarity `MAX+MIN` jumps; strictly MDL-monotone.
    - `11`: explicit opt-in destructive basin shattering (`warp11_shatter`, evicts up to 50% of entrenched error-correlated rules) + 1-cycle uphill MDL tunneling (`18.0b`) + top-16 proactive compound jumps; always snapshots `pre_warp_checkpoint`.
  - **Type 2 — `warp_type="landscape"` (homotopy deformation of the objective landscape):**
    - Deforms the search objective to $F_{\lambda,\beta}(M) = \lambda L(M) + N_{\text{val}} \sum_i q_\beta(i) [-\log_2 P_M(x_i)]$, where $\lambda \in [0.10, 0.65]$ flattens compositional MDL barriers and $q_\beta(i) \propto \exp(\beta \cdot \text{clip}(|r_i|/\sigma_r, 0, 3))$ tilts the empirical measure onto high-residual / rare / epistatic tails.
    - Recruits up to `landscape_recruit_k` (`2..5`) rules downhill in $F_{\lambda,\beta}$, then **adiabatically unwarps** ($\beta \to 0$ natural-frequency refit on unwarped `train_samples`, $\lambda \to 1.0$ downward Sleep compression on unwarped `val_samples`), and accepts **STRICTLY on unwarped held-out predictive MDL** (`op="warp_landscape_homotopy"`).
  - **Combined — `warp_type="both"`:** activates both mechanisms (still judged strictly on unwarped held-out predictive power).
  - **Sacred Predictive Invariant:** `stage="auto", warp="auto", warp_type="jump"` is a strict bit-for-bit no-op. Warping is **strictly a search-time tool, NEVER an evaluation metric**—agents MUST judge every excursion on unwarped held-out predictive power (proper NLL, calibration, rare/tail & epistatic strata) and roll back to `res.pre_warp_checkpoint` whenever unwarped predictive power does not improve.

---

## 4. Hard Invariants Agents MUST Preserve

1. **Bit-for-bit default invariance (`prior=None, ping_pong="auto"`):**
   - Never alter RNG consumption, candidate ordering, or MDL thresholds when `prior is None` (or `StructurePrior().is_empty()`) and `ping_pong == "auto"`.
   - Verify with `pytest test_unified_self_abstractor_api.py -k default_invariance`.
2. **MDL Gate Supremacy:**
   - `StructurePrior` may ONLY adjust search budgets and soft proposal ordering (`rank_proposals_with_prior`). It MUST NEVER bypass `evaluate_proposal_mdl_gate` or force acceptance of a rule that fails held-out Two-Part MDL.
3. **Soft Fallback on Stall (`prior_mode="soft"`):**
   - Whenever a cycle accepts `0` edits while `disc.val_auc > disc_stop_auc_thresh`, `PriorController.relax_on_stall` halves `active_strength` (`-> 0.0`) and logs the event to `prior_relaxation_events`. Do not silence or skip this event.
4. **Small-$N$ Ping-Pong Guard (`mode="inference"`):**
   - When `len(cal_prompts) < 30`, default `ping_pong="auto"` executes at most `1` calibration bounce. Do NOT increase this default without proving held-out non-overfitting on `N >= 30` disjoint calibration prompts.
5. **Multi-Metric Reporting (per `AGENTS.md`):**
   - Never report a single scalar metric (e.g., `TgtProb` or `R^2` alone). Always report the full vector: held-out NLL/MDL or fluency surprisal, `MIN-Viol%` / tail error, diversity (`Dist-2`) or calibration (`disc_neg_ctrl_auc`), `prior_relaxation_events`, and wall-clock time.

---

## 5. Decision Protocol for Autonomous Agents

1. **Check available data & goal first:**
   - Unlabeled $X$ + need interpretable density/sampler → `mode="generative"`.
   - Supervised $(X, Y)$ or frozen $f_{\text{AI}}$ + need mechanistic features/operators → `mode="discriminative"`.
   - Frozen generative foundation model (LLM / diffusion) → `mode="inference"`, `ping_pong=1` (`polish_steps=2` if bidirectional diffusion).
2. **Choose `prior` conservatively:**
   - Unknown domain → `prior=None` (blind default).
   - Known structural class (e.g., DNA with RC symmetry, metered verse with fixed rhyme period) → pass matching `StructurePrior(..., prior_mode="soft")`.
   - Always run a `prior=None` control alongside any guided run when benchmarking speedup or mechanism recovery!
3. **Handle `prior_relaxation_events` automatically:**
   - If `res.prior_relaxation_events` is non-empty, record the mismatch explicitly in your experiment log (do NOT hide it); inspect which assumption conflicted with the critic's residual.

---

## 6. Verification Commands

```bash
# 1. Inspect presets, schema & warp scale
python3 -m self_abstractor_api --list-presets
python3 -m self_abstractor_api --show-prior literary_prose
python3 -m self_abstractor_api --show-warp-scale

# 2. Run SAN architecture, session/adviser, interoperability, and new-algorithm plugin tests
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -v tests/test_san_architecture.py tests/test_san_session_and_advisers.py

# 2b. Run matched-budget multi-round adviser validation benchmark (5 seeds + null/security audit)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/validate_san_session_advisers.py

# 3. Run unified API + bit-for-bit default invariance + fallback tests
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -v test_unified_self_abstractor_api.py

# 4. Verify all reconciled specialist suites (ASE, ASA Kraft/BCE/Fluid, Feature-Keeper, ITSA) remain 100% green
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -v adversarial_self_extraction/tests/ adversarial_self_abstractor/test_kraft_fluid_router.py adversarial_self_abstractor/test_feature_keeper.py inference_self_abstraction/test_itsa.py

# 5. Verify external H-ASA (`san.hasa`) + Parallel EKI theorems (Lean 4 + Python)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -v tests/test_hasa_and_parallel_eki.py
export PATH="$HOME/.elan/bin:$PATH" && lean adversarial_self_abstractor/proofs/ParallelEKITheory.lean
```

---

## 9. External `H-ASA` Layer (`san.hasa`) — Strictly Outside Inner ASA

`san.hasa` (**Hierarchical Adversarial Self-Abstractor**) keeps hierarchical orchestration **strictly external** to the inner ASA self-abstraction loop (`san.session.SANSession` and `san.asa.*` never import `san.hasa`):

| Tier | Component | Responsibility |
|---|---|---|
| **Tier 0** | `MissionSpec`, `Tier0Gatekeeper` | *Auftragstaktik* intent, untouched `val_confirm` + locked test vaults, immutable Kraft MDL + `detect_overfitting_and_memorization()` gates. |
| **Tier 1** | `StrategicMetaAuditor` | `reasoning_helper` (`assess_maturity_policy`, F03–F47) + Overfit Detector + `r_BB` routing (`r_BB >= 5% -> 2A`, `r_BB < 3.5% -> 2B Parallel EKI`, symmetry/overfit flags -> `2C`, stall -> `2D`, `>=2` orthogonal pillars -> Tier 3). |
| **Tier 2** | `SymbolicASAWorker` (`2A`), `ParallelEKIScoutWorker` (`2B`), `SymmetryReformulatorWorker` (`2C`), `VisionaryRedTeamWorker` (`2D`) | Autonomous tactical specialists; `2B` operationalizes `ParallelEKITheory.lean` Theorems 1–7 (`check_parallel_eki_orthogonality`, F31 echo pruning, convex & contrast-ridge fusion). |
| **Tier 3** | `CrystalFluidConsolidator` | Bidirectional Crystal $\leftrightarrow$ Fluid consolidation (Fluid point accuracy + Crystal compact laws & physical variance $\sigma$), gated back through Tier 0. |
