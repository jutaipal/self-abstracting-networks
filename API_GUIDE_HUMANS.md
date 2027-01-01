# Self-Abstractor API Guide — For Humans

> **New SAN-level architecture (`san/`):** See [ARCHITECTURE.md](ARCHITECTURE.md) for the general protocol-first SAN architecture (`san.core`, `san.guards`, `san.asa`, `san.itsa`, `san.autoseed`, `san.eval`). The legacy unified facade ([self_abstractor_api.py](self_abstractor_api.py)) remains 100% backward-compatible and bit-for-bit invariant under defaults.
>
> **Reporting style standard:** See [REPORT_STYLE_GUIDE.md](REPORT_STYLE_GUIDE.md) for SAN's dual-audience standard (airy 3–4 page *Nature*/*Science*-style Human Research Brief PDFs + exhaustive Agent Technical Verification Reports).

---

## 0. Choosing a SAN Specialist (`san/`)

| Need | Specialist Import | Notes |
| :--- | :--- | :--- |
| **Generative ASA** (formerly ASE) — discover interpretable $P_M(X)$ | `from san.asa import GenerativeASA, FeatureKeeperASA` | Supports Phase-6 `kraft_meff`, `replace_swap`, `CrystalFluidHybridModel`, and external `FeatureProposer`s. |
| **Predictive ASA** — distill $P(Y \mid X)$ / $f_{\text{AI}}(X)$ | `from san.asa import PredictiveASA` | Reconciled Kraft + native Bernoulli-BCE + Fluid switch + Feature-Keeper + FQW-JTH + EKI. |
| **Joint ASA** — co-improve a shared `JointModel` | `from san.asa import JointASA` | Shared-model contract (`JointModel`); legacy sequential `hybrid` preserved via `JointASA.run_hybrid_sequential(...)`. |
| **Inference-Time Self-Abstraction** — wrap ANY predictor online | `from san.itsa import DynamicReversibleITSA, HierarchicalTriPermissionITSA, LogitContrastSteerer` | Strict causal `predict_one(x)` before `observe(x, y)` / `revise()`; works on ASA, Layer-Cake, CNNs, or custom learners (`DynamicReversibleITSA` = flat peer; `HierarchicalTriPermissionITSA` = tri-permission + orthogonal pairs + EIG). |
| **Autoseed Graph / Layer-Cake** (optional standalone package) | `from san.autoseed import LayerCakeAbstractor, AutoseedMotifProposer` | Lazy optional import of `jutaipal/autoseed_graph` (zero hard dependency); supports `v0.1.8` `confounder_cols`, `propose_representations=True`, and `predict(..., include_confounders=True|False)`. |
| **Evaluation & GAME** — F45, causal online, GAME transport | `from san.eval import evaluate_predictor_f45, evaluate_online_causal, GamePredictorAdapter` | Works on ANY `Predictor`, `Generator`, or `OnlineLearner` with zero boilerplate. |
| **Interactive Multi-Round Session & Advisers** — persistent steerable discovery | `from san.session import SANSession, SessionBudget` · `from san.advisers import AlgorithmicAdviser, OptunaStrategyAdviser, CPSATCombinatorialAdviser, ReasoningHelperAdviser, LLMAdviser, MockLLMProvider, HumanAdviser, CompositeAdviser` | Optional persistent sessions (`step`/`run`/`ask`/`tell`/`pause`/`save`/`load`/`rollback`) with independent `val_confirm` Kraft gating, `reasoning_helper` F03–F47 + 2D `MaturityPolicy` audits, zero arbitrary code execution, `$0.00` default cost guard, and async human JSON suspension. |
| **Stall-Triggered Visionary Escape, $\Sigma^{-1}$ Controls & Craft Axis** — clear blocks beyond horizon, whiten multi-axis controls & test advice | `from san.visionary import PriorEffortField, VisionaryEscapeSolver, VisionaryDestructor, SubtractiveVisionOperator, StereotypicVisionOperator, NestedMacroInvariantOperator, SigmaInvControlProjector, OrthogonalCraftAxisOperator, run_advice_deviation_ladder, VisionaryAdviser, AdviceDeviationAdviser` | Pure stdlib + NumPy: 4 geometric visionary modes (`expansive`, `subtractive`, `stereotypic`, `nested`), $\Sigma^{-1}$ orthogonal multi-control projection with continuous `RELAX` dial, orthogonal micro-craft (`LIVE!/HAND-MADE!`) axis with zero primary drift, and `lazy_on_stall` 4-stage Advice-Deviation Ladder. |
| **MDL-Gated Online Node Codec & Hierarchy Selector** — reversible lifelong nodes, bit attribution & Dudkin–Ershov stopping | `from san.hasa import DualAutoseedNodeRegistry, dudkin_ershov_hierarchy_mdl_select, BitAttributionCertificate` | Pure stdlib + NumPy: 3-level Dual Autoseed Codec with split-half OOS MDL novelty gate (`ΔL_MDL < 0`, zero false node bloat, `rollback_node`), exact leave-one-source-out bit attribution (`Δb(S)`), and parameter-free Dudkin–Ershov / MDL hierarchical stopping selector (`K=1..N` + nested `K_macro → K_micro`). |
| **Certified Numeric Feature & Prior Injector (`SAN`)** — inject sparse long-tail features/priors into any `(X, y)` model with formal guarantees | `from san.hasa import CertifiedResidualInjector, inject_certified_residual` | Pure NumPy (`san.core.Predictor` + `HasRules`, returns `san.core.Prediction`): 4-stage alpha-spending/PFER `fp_tolerance` dial, `groups=` domain-safe confirm, scale-invariant affine-orthogonal residual (`|cos(f_base, Δf)| ≈ 0`), monotone Two-Part Holdout MDL, and zero-damage noise rejection (`has_formal_guarantee=True`). |
| **Cross-Domain Semantic Composer (`SC`)** — orthogonal nested / fused / peeled composition across arbitrary concepts & media | `from san.visionary import SemanticComposer` | Pure stdlib + NumPy (zero `san.hasa` import): parses natural-language directives (`nested_inject`, `orthogonal_fuse`, `contrast_peel`), computes 7D domain-neutral orthogonality, resolves axis clashes by macro/micro nesting, and emits executable prompts + GIGO checks (`has_formal_guarantee=False`). |

### Which One Should I Use? (SAN vs. SC Quick Decision Table)

| Task | Use | Guarantee |
| :--- | :--- | :--- |
| **Inject candidate features or *in vitro* priors into a numeric `(X, y)` model** (DNA PWMs, protein DMS, finance) | `san.hasa.CertifiedResidualInjector` / `inject_certified_residual` | **`has_formal_guarantee = True`** (Lean-verified 4-stage PFER/FWER + Holdout MDL + zero-damage gate) |
| **Run a full multi-cycle symbolic + EKI discovery mission** | `san.hasa.HASAOrchestrator` + `san.session.SANSession` | **`has_formal_guarantee = True`** (`Tier0Gatekeeper` + Kraft/Ville MDL) |
| **Compose cross-domain styles, media, or conceptual directives** (*"Inject Yngwie into Moore guitar solo, nested"*, *"Combine drum and bass with pointillism for poetry"*) | `san.visionary.SemanticComposer` | **`has_formal_guarantee = False`** (structural orthogonality + conflict nesting + GIGO checklist; no numeric `y`) |

### 3-Line Quickstarts: Certified Numeric Injector (`SAN`) & Semantic Composer (`SC`)
```python
# 1. Certified Numeric Feature / Prior Injector (returns `san.core.Prediction`, zero Torch!)
from san.hasa import inject_certified_residual

inj = inject_certified_residual(X_tr, y_tr, base_pred=base_tr, groups=domains, fp_tolerance=0.05)
pred = inj.predict(X_te, base_pred=base_te)   # pred.mean, pred.uncertainty; inj.explain_terms(), inj.get_rules()

# 2. Cross-Domain Semantic Composer (standalone `san.visionary`, zero `san.hasa` import!)
from san.visionary import SemanticComposer

bp = SemanticComposer().compose("Combine drum and bass with pointillism for poetry")
print(bp.has_formal_guarantee, bp.orthogonality_score, bp.structured_prompt)
```

### Minimal Composition Example (Any Algorithm + ITSA + Causal Eval)
```python
from san.autoseed import LayerCakeAbstractor
from san.itsa import DynamicReversibleITSA
from san.eval import evaluate_online_causal, evaluate_predictor_f45

base = LayerCakeAbstractor(task="gaussian", max_layers=3).fit(X_tr, y_tr, X_val=X_va, y_val=y_va).model
f45 = evaluate_predictor_f45(base, X_va, y_va)

# Wrap ANY predictor (Layer-Cake, PredictiveASA, PyTorch CNN, or your own class) with ITSA:
itsa = DynamicReversibleITSA(base_predictor=base, base_sigma=0.35, n_features=X_tr.shape[1])
causal_report = evaluate_online_causal(itsa, episodes=[(X_ep, y_ep)], base_predictor=base)
```

### Minimal Interactive / Persistent Multi-Round Session Example (`san.session` + `san.advisers`)
```python
from san.advisers import AdviserBudget, CompositeAdviser, CPSATCombinatorialAdviser, HumanAdviser, LLMAdviser, MockLLMProvider, OptunaStrategyAdviser
from san.session import SANSession, SessionBudget

# 1. Autonomous + Solver + Mock-LLM advised session under strict budget ($0.00 default cap!)
adviser = CompositeAdviser([
    OptunaStrategyAdviser(seed=42),
    CPSATCombinatorialAdviser(max_select=2, max_total_bits=24.0),
    LLMAdviser(MockLLMProvider(mode="helpful")),
])
sess = SANSession(
    X_train, y_train, X_val, y_val,
    adviser=adviser,
    budget=SessionBudget(max_rounds=6, max_total_candidates=140, adviser_budget=AdviserBudget(max_calls=12, max_cost_usd=0.0)),
    seed=42,
)
reports = sess.run()
test_f45 = sess.evaluate_test(X_test, y_test)  # untouched test set; never seen by advisers!

# 2. Pause, save pure JSON, reload later (or suspend asynchronously via HumanAdviser(exchange_dir=...))
ckpt_id = sess.checkpoint("before_experiment")
sess.pause("review")
sess.save("runs/my_session.json")
restored = SANSession.load("runs/my_session.json", X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, adviser=adviser)
restored.resume()
restored.step()  # exact deterministic continuation!
```

---

## 1. Legacy Unified Facade (`self_abstractor_api.py`) — Which Mode Should I Use?

```text
What do you have?
 ├─ Unlabeled data X (want an interpretable sampler / density model / steering rules)
 │    └──► mode="generative"      (AdversarialSelfExtractor: Real vs. G_t + Two-Part MDL)
 │
 ├─ Supervised (X, Y) or a black-box neural predictor f_AI(X) (no P(X) sampler needed)
 │    └──► mode="discriminative"  (UnifiedFQWSelfAbstractor: Wake-Sleep functional gradients)
 │
 ├─ Both unlabeled P(X) AND supervised P(Y|X)
 │    └──► mode="hybrid"          (runs both and merges rules + audit metrics)
 │
 ├─ Need MULTIPLE distinct adversaries in parallel (Local CNN + Dilated ResNet + Linear/Global)
 │    └──► mode="combined"        (multi-adversary EnsembleDiscriminator weighted by excess AUC;
 │                                 also fuses with discriminative FQW if f_ai + y_train are given!)
 │
 └─ A frozen LLM or Block-Diffusion generator you want to steer/fix WITHOUT training
      └──► mode="inference"       (Inference-Time Self-Abstractor: MIN/MAX token & motif steering)
```

Leave `mode="auto"` (the default) and the API infers the right mode from your arguments.

---

## 2. Quickstart Examples

### A. Default Run (Zero Priors — Exact Blind Behavior)
```python
from self_abstractor_api import run_self_abstractor

# 1. Generative (explicit interpretable sampler G_t)
res = run_self_abstractor(
    adapter=my_domain_adapter,
    train_samples=train_x,
    val_samples=val_x,
)
print(res.to_summary_dict())

# 2. Discriminative (no P(X) generator — distills black-box f_AI)
res = run_self_abstractor(
    f_ai=my_blackbox_model,
    X_train=X_tr, y_train=y_tr,
    X_val=X_va, y_val=y_va,
)
```

### B. Guided Run with a Soft `StructurePrior` (Faster When Right, Self-Healing When Wrong)
```python
from self_abstractor_api import StructurePrior, run_self_abstractor

prior = StructurePrior(
    expected_complexity_ratio="low",   # or float in (0, 1], e.g. 0.05
    topology="1d_seq",
    causality_mode="bidirectional",
    locality_radius=16,
    invariances=("translation", "rc"),
    polarity_prior="two_sided",        # mine both MAX attractors & MIN forbidden vetoes
    periodicity=10.5,                  # e.g. 10.5 bp DNA, 12.0 syllables ballad
    prior_mode="soft",                 # auto-relaxes back to default if critic stalls!
)

res = run_self_abstractor(
    mode="generative",
    prior=prior,                       # or preset string: "genomic_regulatory", "literary_prose", "metered_verse"
    ping_pong="auto",                  # MDL-gated closed-loop cycles
    adapter=my_adapter,
    train_samples=train_x,
    val_samples=val_x,
)
print("Prior relaxation events:", res.prior_relaxation_events)
```

### C. Inference-Time Steering for Frozen LLMs / Diffusion Models (Zero Training)
```python
from self_abstractor_api import run_self_abstractor

res = run_self_abstractor(
    mode="inference",
    prior="literary_prose",            # or "metered_verse" / "inference_online_cal"
    ping_pong=1,                       # recommended: 1 calibration bounce (avoids small-N overfit)
    polish_steps=2,                    # optional in-place remask/polish for diffusion models
    target_samples=human_author_passages,
    draft_generator=my_llm_or_diffusion_sampler,   # fn(prompts, artifact) -> drafts
    cal_prompts=disjoint_calibration_prompts,      # MUST be disjoint from test prompts!
)
artifact = res.backend_result
bias = artifact.score_token_bias(candidate_token, left_context=recent_tokens)
```

### D. CLI Usage (All Existing Flags Preserved)
```bash
# Inspect built-in presets, JSON schema, and the 0..11 warp scale
python -m self_abstractor_api --list-presets
python -m self_abstractor_api --show-prior genomic_regulatory
python -m self_abstractor_api --show-warp-scale

# Multi-phase Python pattern (Bootstrap -> Homotopy Landscape Warp -> Desperate Warp 11 -> Polish)
# 1. Fast cold start:       run_self_abstractor(..., stage="bootstrap", warp=0)
# 2. Deform the landscape:  run_self_abstractor(..., stage="escape", warp=8, warp_type="landscape")
# 3. Desperate shatter:     run_self_abstractor(..., initial_model=stuck_m, stage="escape", warp=11, warp_type="both")
#    (Always check unwarped held-out predictive power vs res.pre_warp_checkpoint!)
# 4. Final tightening:      run_self_abstractor(..., initial_model=good_m, stage="polish", warp=2)

# Existing DNA/Protein CLI (unchanged default) + optional guidance flags
python -m adversarial_self_abstractor run \
    --dataset my_data.fa --task binding --out runs/my_run \
    --mode generative --stage mid_search --warp 4 --prior genomic_regulatory --prior-mode soft --ping-pong auto
```

---

## 3. Parameter Cheat Sheet

| Parameter | Values | Default | Practical Guidance |
|---|---|---|---|
| `mode` | `"auto"`, `"generative"`, `"discriminative"`, `"hybrid"`, `"combined"`, `"inference"` | `"auto"` | `"combined"` runs multiple adversary architectures in parallel (`adversary_levels=(0, 1, 2)`) so no single critic's blind spot hides a mechanism. |
| `stage` | `"auto"`, `"bootstrap"`, `"mid_search"`, `"polish"`, `"escape"` *(alias: `"warp"`)* | `"auto"` | Lifecycle phase: `"bootstrap"` for fast cold start from $M_0$, `"mid_search"` for masked/epistatic rules, `"polish"` for late compression/trimming, `"escape"` when stuck behind a barrier. |
| `warp` | `"auto"`, `0..10` *(monotone)*, **`11`** *(destructive!)* | `"auto"` | Wormhole escape intensity (`0` = pure 1-step greedy; `1..10` = strictly unwarped-MDL-monotone; **`11`** = destructive shatter / extreme homotopy; `pre_warp_checkpoint` always saved). |
| `warp_type` | `"jump"` *(alias: `"tunnel"`)*, `"landscape"` *(alias: `"homotopy"`)*, `"both"` | `"jump"` | **Two warp mechanisms:** `"jump"` moves *through* the undisturbed landscape via wide compound `pair_emerge` (and at `warp=11`, destructive rule eviction + uphill tunneling). `"landscape"` **deforms the objective landscape itself** ($F_{\lambda,\beta}(M) = \lambda L(M) + \mathbb{E}_{q_\beta}[\text{NLL}]$ with critic-tilted data weights $q_\beta$) so rare/compositional barriers slide downhill, then **adiabatically unwarps** ($\beta \to 0, \lambda \to 1$) + Sleep-compresses and accepts **strictly on unwarped held-out predictive power**. |
| `warp_gate` | `"fixed"`, `"kraft"` | `"fixed"` | **Law-2 Zero-Val-Peeking Warp Guard:** `"kraft"` runs the entire warp search on train-only internal CV (`0` validation peeks) and gates only $K_{\text{out}} \in \{1, 2\}$ crystallized endpoints on unwarped `val` via $\tau = \log_2(2 K_{\text{out}} k(k+1)/\alpha)$ (`warp_kraft_alpha=0.05`), giving `0%` null FWER independent of internal warp search size. |
| `gate_mode` | `"fixed"`, `"kraft"`, `"kraft_meff"` | `"fixed"` | **Anytime Telescoping Kraft Guard (Phase 6 / Wall 5):** `"kraft"` enforces union telescoping Kraft across cycles; `"kraft_meff"` uses participation-ratio effective rank $M_{\text{eff}} = (\operatorname{tr} G)^2 / \|G\|_F^2$ without double-counting structural bits (`kraft_alpha=0.05`). |
| `prior` | `None`, `StructurePrior`, preset name, JSON path, `dict` | `None` | `None` = bit-for-bit untouched default. Includes theoretical fields: `intrinsic_dimensionality`, `noise_level`, `interaction_order`, `sparsity`, `feature_tail_exponent`, `regime_heterogeneity`, `confounder_structure` (`"composition"` / `"dinucleotide"` wired into Feature-Keeper $Q_0$), `measurement_link`. Run `python -m self_abstractor_api --show-prior-status` to inspect exact wiring status. |
| `null_strategy` | `"auto"`, `"static"`, `"feature_keeper"` | `"auto"` | `"auto"` preserves exact bit-for-bit legacy defaults. `"feature_keeper"` activates the evolving MaxEnt Feature-Keeper null $Q_{\ell-1}$: exact $O(N)$ adapter-free generative peeling (`CausalFeatureKeeper` for 1D sequences, `MaxEntFeatureKeeper` for binary $\{0,1\}^d$), or Tier-0.5 conformal residual screening (`FeatureKeeperProposerBridge`) in `mode="discriminative"` / `proposer_router.py`. |
| `feature_keeper_alpha` | float in `(0, 1)` | `0.05` | Finite-sample conformal FWER level for Feature-Keeper null screening (internal `n_null=39`, telescoping Kraft round tax $\log_2(\ell(\ell+1))$). |
| `crystal_fluid_gate` | `False`, `True` | `False` | Opt-in 1-bit Val-MDL Crystal+Fluid switch (5-bit header: 1-bit switch + 4-bit quantized blend $\alpha$ via `autoseed_graph.crystal_fluid_mdl_gate` for binary or exact Gaussian Val-MDL analog for regression). |
| `rebuild_samples` | integer $\ge 0$ | `0` | When $> 0$ under `null_strategy="feature_keeper"`, draws brand-new synthetic samples $x' \sim Q_{L^*}$ and logs `entropy_bits`, `rebuilt_fidelity`, `verbatim_copy_rate`, and `individuality_surprisal` into `summary_metrics`. |
| `hypersphere_denoise` | `False`, `True` | `False` | **Conformal Hypersphere Noise-Push-Out (Lean 4 Part 9):** Val-MDL-gated conformal soft-thresholding (`compress_feature_hypersphere`) that pushes sub-noise rule/PWM coordinates to exact `0.0` (zeroes 22%–83% of noise while lifting held-out predictive power). |

### Cross-Thread Reusable Utilities (Also Exported from `self_abstractor_api`)
- **`ZeroLabelCollisionRouter`** *(Law 3 + Wall 4)*: Zero-label inference-time router combining symmetric clash $S_{\text{clash}} = 2\min(C_+, C_-)$, unsupervised Autoseed crater surprise, and predictive entropy with conformal clean-calibration thresholds.
- **`UniversalVilleShiftGate`** *(Wall 2)*: Exact anytime-valid mixture Ville e-process $M_t^{\text{univ}} = \frac{1}{2}M_t^{K\text{-regime}} + \frac{1}{2}M_t^{\text{causal-TTT}}$ ($\mathbb{E}_{H_0}[M_t] \equiv 1$, zero time-union penalty, $\le \alpha$ null FWER).
- **`PerLayerAutoAbstractionGate` & `measure_positional_coupling`** *(Auto-Abstraction Gate)*: Per-layer Two-Part MDL + column-permutation independence test choosing `Exact` vs `PWM` vs `Dyadic` with lossless raw-token pass-through.
- **`hypersphere_denoise_1edit` & `compress_feature_hypersphere`** *(Conformal Hypersphere)*: Count-space & weight-space conformal noise-push-out compressors (paired with `autoseed_graph`'s `fit_hierarchical_pwm(..., mode="pwm"|"kmer", subtract=True|False)` and `layer_cake` `null_mode="model_score"`).
- **`estimate_spectral_deff`** *(Wall 6)*: Exact anisotropic spectral effective dimension $d_{\text{eff}}$ and log-det complexity $\frac{1}{2}\sum_j \log_2(1 + \tau^2\lambda_j/\sigma^2)$ for accurate Fluid-vs-Crystal phase diagnosis.
| `expected_complexity_ratio` ($\rho$) | `"low"` (`0.03`), `"medium"` (`0.12`), `"high"` (`0.30`), or float `(0, 1]` | `None` | Expected ratio $L(M^*) / L(D)$. Low $\rho$ enables aggressive compression & fast stops; high $\rho$ guards against noise/small-$N$ overfitting. |
| `polarity_prior` | `"max"`, `"min"`, `"two_sided"` | `None` | `"two_sided"` is safest; `"min"` prioritizes forbidden transitions/vetoes (strong for diffusion & strict syntax). |
| `prior_mode` | `"soft"`, `"strict"` | `"soft"` | Keep `"soft"` in real work: if the critic still beats chance on a stalled cycle, `prior_strength` decays `× 0.5 → 0.0` (falling back to blind default). Use `"strict"` only for controlled ablations. |
| `ping_pong` | `"auto"`, `0` (one-shot), integer $k \ge 1$ | `"auto"` | Offline discovery: keep `"auto"` (multi-cycle MDL-gated). Inference-time with small calibration ($N < 30$): **`1` bounce is the sweet spot** (2+ bounces often overfit small prompt sets). `0` = fast one-shot baseline. |
| `polish_steps` | integer $\ge 0$ | `0` | Within-sample remask-and-polish steps for bidirectional diffusion seams (e.g., `2` for infilling or pre-rhyme seams; `0` for causal AR). |

---

## 4. Empirical Rules of Thumb (From Our Benchmarks)

1. **Always check `prior_relaxation_events`:** if your prior triggered relaxation, your domain has structure outside your assumptions (e.g., unexpected periodicity, non-additive epistasis, or broken symmetry).
2. **Never calibrate on test prompts in `mode="inference"`:** keep `cal_prompts` strictly disjoint from evaluation prompts, and tokenize at raw BPE/symbol level so non-alphabetic artifacts (`*`, `**`, `1.`, `Conclusion:`) are caught automatically.
3. **AR vs. Block Diffusion at inference time:** use autoregressive LLMs for standard left-to-right prose; use block diffusion + `causality_mode="anchored"` + `polish_steps=2` when you need **bidirectional infilling, pinned end-rhymes/meter, or in-place editing**.

---

## 5. External `H-ASA` (`san.hasa`) — Hierarchical Orchestration Outside Inner ASA

When a single tabular self-abstraction loop hits a **representation ceiling** (residual critic $r_{\text{BB}} < 3.5\%$ while error remains high) or triggers an **Overfit / Symmetry Detector** flag, wrap inner `SANSession` inside the external **`H-ASA`** orchestrator (`san.hasa`) instead of modifying the inner loop:

```python
from san.hasa import (
    ExternalEKIPillar, HASAOrchestrator, MissionSpec,
    ParallelEKIScoutWorker, SymbolicASAWorker,
)
from san.session import SANSession

mission = MissionSpec(
    mission_name="ZeroShot_Stability",
    objective="Minimize unseen-protein MAE with zero overfit/symmetry flags.",
    require_zero_self_bias=True,
    require_antisymmetry=True,
)
orch = HASAOrchestrator(
    mission,
    X_train=X_tr, y_train=y_tr,
    X_screen=X_sc, y_screen=y_sc,
    X_confirm=X_cf, y_confirm=y_cf,
    asa_worker=SymbolicASAWorker(SANSession(X_tr, y_tr, X_sc, y_sc)),
    parallel_eki_worker=ParallelEKIScoutWorker([ExternalEKIPillar("3D_Pillar", fn_3d), ExternalEKIPillar("PLM_Pillar", fn_plm)]),
)
report = orch.run()
vault = orch.evaluate_locked_vault("HeldOut_Test", X_test, y_test)
```

- **Why "H-ASA" with a hyphen?** The **H-** (Hierarchical *Auftragstaktik* + `reasoning_helper` meta-auditor + Parallel EKI scout + immutable Tier 0 Kraft/Overfit gates) lives **strictly outside** the inner **ASA** self-abstraction loop, operationalizing the compiler-verified regime boundary in `adversarial_self_abstractor/proofs/ParallelEKITheory.lean`.
