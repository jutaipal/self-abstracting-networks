# Prompts — `unified-self-abstractor-api` (General SAN Architecture, ASA/ASE Consolidation & Specialist Interoperability)

- **Date:** 2026-12-30
- **Model / Reasoning:** Gemini (High reasoning)
- **Associated branch & commits:**
  - `unified-self-abstractor-api`:
    - `eca82d5` (Merge `origin/unified-self-abstractor-api@55d20b6` with local `62ce3aa`)
    - `ef29788` (Reconcile ASE Phase 6 `d5384c0`, ASA Kraft/BCE/Fluid `71a8911`, and ITSA runtime `c78a22a1`; 52/52 tests green)
    - `e7e96ad` (Add minimal `san.core` protocols/types, canonical `san.guards` with `THEORY_PROVENANCE`, and `pyproject.toml`)
    - `45abc54` (Add `san.asa`, `san.itsa`, `san.autoseed`, `san.eval` specialists, invert `priors` dep, and add interoperability + unfamiliar new-algorithm plugin tests)
    - `ba2e946` (Document `ARCHITECTURE.md`, cross-branch contracts, theory provenance, and Joint ASA research track)
    - `e3c532b` (Address independent architectural review findings: `LayerCakeAbstractor` column order, `AutoseedMotifProposer` keys, `UniversalVilleSwitch` anytime latching, `san.core` minimalism, lazy imports, and rollback parity; 58/58 tests green)
    - `380fc07` (Sync `inference-time-self-abstraction@e1d3d0d`, 101 Lean 4 theorems, 8 ITSA tests; expose `HierarchicalTriPermissionITSA`, `discover_correlated_pair_groups`, `select_next_query_eig` under `san.itsa`)
    - `d224ce1` (Add `autoseed_graph` v0.1.8 parity to `san.autoseed.LayerCakeAbstractor`; 62/62 tests green)
  - `main`: `dcd387a` (minimal 1-line `README.md` index update linking `ARCHITECTURE.md` and `san/` on `unified-self-abstractor-api`; code merge still awaits independent review)
  - `jutaipal/autoseed_graph@main`: `60fd90d` (Release `v0.1.8`: Layer-Cake API parity across binary, Gaussian, and multiclass; 47/47 pytest + `check_dyadic.py` green)

## Verbatim Prompts

1. `2026-12-30T00:33:20Z`
> Continue developing the unified API in jutaipal/self-abstracting-networks.
>
> **Mission**
>
> Establish a coherent, extensible software architecture for the entire Self-Abstracting Networks (SAN) research programme. Make it easy for humans and future AI agents to develop, replace, combine and objectively compare learning algorithms.
>
> **Consolidate ASA and ASE**
>
> Review their original prompts and histories. Adversarial Self-Extractor (ASE) and Adversarial Self-Abstractor (ASA) originated from essentially the same objective and subsequently developed complementary capabilities.
>
> Consolidate them under Adversarial Self-Abstractor (ASA), supporting:
>
> - Generative abstraction — discover interpretable models that generate observations indistinguishable from real data.
> - Predictive abstraction — discover interpretable mechanisms capturing the predictive capabilities of end-to-end models.
> - Joint abstraction — use both adversarial processes to improve a common interpretable model.
>
> Preserve useful algorithms from both branches. Investigate divergent implementations, reconcile improvements and avoid silently losing capabilities. Retire redundant terminology while maintaining backward compatibility.
>
> **SAN architecture**
>
> The current unified API appears predominantly ASA-oriented. Develop a genuinely general SAN-level API with independently usable specialist interfaces for ASA, inference-time self-abstraction, Autoseed Graph/Layer Cake, and other self-abstracting approaches where appropriate.
>
> Keep Autoseed Graph independently installable. Enable composition across methods without unnecessary dependencies or forcing fundamentally different algorithms into an unsuitable common abstraction.
>
> Consider common representations for features, rules, uncertainty, residuals, computational cost, description length, provenance and reversible model revisions. Separate prediction from observation and learning to prevent future-information leakage.
>
> Inference-time self-abstraction should be available across architectures wherever applicable.
>
> **Success criteria**
>
> - A new learning approach can be introduced and benchmarked with minimal integration effort.
> - Existing approaches can be combined without rewriting their internals.
> - Specialist capabilities remain accessible.
> - Existing results remain reproducible, and behavioural changes are explicitly documented.
> - Human and AI users can understand the architecture and select appropriate methods easily.
>
> Audit existing code and branches before deciding how to proceed. Prefer simplicity, scientific correctness and maintainability. Avoid premature generalisation and excessive engineering.
>
> The architecture and implementation are yours to determine. Develop incrementally, test actual interoperability, document unresolved problems and commit on the research branch. Do not modify main yet.
>
> Coordinate with the other active research branches through documented interfaces. Submit the resulting architecture for independent review before proposing consolidation into main.
>
> Before implementation, audit the existing branches and present your proposed architecture, including what should be shared, what should remain independent, what should be consolidated or retired, and why. Identify competing architectural alternatives, their trade-offs and the principal risks. Include a simple architecture diagram and example user-facing API calls. Prioritise minimalism and reversibility. You may perform read-only investigations and baseline tests immediately. Await architectural review before restructuring the code.

2. `2026-12-30T00:42:20Z`
> Option C approved. Proceed autonomously on the research branch, subject to the following clarification of intent.
>
> The primary objective is scientific interoperability, replaceability and future development freedom. The API must remain useful even if every current self-abstraction algorithm is eventually superseded.
>
> Keep the shared core as small as practical. Explicit rules, particular uncertainty decompositions, MDL methods and mathematical guards should be optional capabilities wherever possible. Preserve the ability to develop fundamentally different continuous, discrete and hybrid architectures.
>
> Separate engineering consolidation from scientific innovation. Accommodate genuine Joint ASA, but treat its development and validation as a distinct research track. Preserve existing hybrid behaviour and experimental reproducibility.
>
> Reconcile divergent implementations carefully. Consolidate mathematical primitives only after establishing equivalence of their assumptions and behaviour. Distinguish formally verified mathematics from tested implementations.
>
> Coordinate with the specialist threads through explicit contracts. Avoid unnecessarily duplicating or taking ownership of their ongoing algorithm development.
>
> Demonstrate that an unfamiliar new learning algorithm can be added, composed and independently evaluated with minimal effort.
>
> You have freedom to determine implementation details and sequencing. Commit incrementally, preserve capabilities and submit the resulting architecture for independent review before merging into main.

3. `2026-12-30T01:12:06Z`
> OK, go ahead

4. `2026-12-30T01:31:08Z`
> edit main where relavant, but minimally

5. `2026-12-30T01:33:51Z`
> OK, can you provide short report of what you did

6. `2026-12-30T01:47:36Z`
> OK, another thread suggests that
> What Is Not Yet in unified-self-abstractor-api
> Our brand-new Turn 23 work (inference-time-self-abstraction@e1d3d0d):
> hierarchical_tri_permission_itsa.py (HierarchicalTriPermissionITSA, OrthogonalPairGroup, discover_correlated_pair_groups, HierarchicalDormantTree, select_next_query_eig) is not yet exposed under san.itsa.
> ARCHITECTURE.md and san/itsa/dynamic.py still cite the c78a22a1 / 87 Lean 4 theorem snapshot rather than e1d3d0d / 101 Lean 4 theorems (and inference_self_abstraction/test_itsa.py on the API branch has the prior 5 tests vs our 8).
> Not yet merged to main: san/ lives strictly on unified-self-abstractor-api (intentionally held for independent review before merging to main, per ARCHITECTURE.md).
> By design, not bundled: meta-self-abstractor (A7/A8 FQW) and flagship DNA models remain separate consumers of san.core/san.eval rather than inside san/.
>
> Would you like me to wrap and expose HierarchicalTriPermissionITSA (plus discover_correlated_pair_groups and select_next_query_eig) in san.itsa on unified-self-abstractor-api — or leave san.itsa as-is until the hierarchical Simpson's cancellation / active-EIG boundaries are refined?
>
> and another (check if current)
>
> Consolidate API parity across layer_cake_fit_binary, layer_cake_fit_gaussian, and layer_cake_fit_multiclass in jutaipal/autoseed_graph (autoseed_graph/layer_cake.py, autoseed_graph/__init__.py, tests/test_layer_cake.py, README.md) and prepare a clean v0.1.8 bump. Please do not edit autoseed_graph/hierarchical_pwm.py or benchmarks/ (another thread is working on real DNA PWM + Level-3 composition there).
>
> Specific items:
>
> Add confounder_cols parity to layer_cake_fit_gaussian (both forward and backtrack=True / propose_representations=True): lock protected confounders into Layer 0 with near-zero L2 (1e-4 floor so they absorb single-class/domain confounding cleanly), never evict them during backward drop-one or hypersphere compression, return confounder_ids and discovered_ids, and expose predict(F_new, include_confounders=True|False) matching layer_cake_fit_binary.
> Add propose_representations=True parity to layer_cake_fit_binary (unsupervised Marchenko-Pastur spiked-PC basis + unified spectral residual-Hessian calibrated by exact joint union-max permutation and gated by Val/LOO MDL, matching Gaussian layer_cake_fit_gaussian), keeping allow_interactions=True backward-compatible.
> Keep all FWER/audit invariants green: verify pure-null FWER on binary + Gaussian for backtrack=True, propose_representations=True, and soft_floor=True (both holdout and small-
> 𝑁
> N LOO), plus multi-group consolidation.
> Run the full test suite (pytest -q tests/ and tests/check_dyadic.py), bump __version__ to "0.1.8" in autoseed_graph/__init__.py and pyproject.toml, update CHANGES.md / README.md, and commit + push to main.

7. `2026-12-30T01:49:01Z`
> do both please, give appendix report to Astra with the changes
