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
  - `main`: `dcd387a` (minimal 1-line `README.md` index update linking `ARCHITECTURE.md` and `san/` on `unified-self-abstractor-api`; code merge still awaits independent review)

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
