# Mission: Whiten the Black Box and Leave It Empty

> **Objective (outcome-driven autonomy):** Distill every genuine biological mechanism out of end-to-end black-box neural models into an explicit, interpretable, biophysically based generative and predictive model—until the black box has **nothing left to predict** and **cannot tell generated output from real input**.
>
> **Nothing in the current biophysical model or constructor is sacred.** Stronger future models are explicitly authorized—and expected—to invent and code new biophysical mechanisms, replace any current heuristic, and discard anything that fails on the locked scoreboard.

---

## 1. The Two Emptiness Criteria (Target Metrics)

### Before declaring a critic exhausted

Treat **no detectable discrepancy** as a statement about a named critic, visible inputs, training budget, effects tested and held-out precision. A weak adversary can miss a real difference. Agreement between two models can reflect a shared blind spot. Disagreement can reflect optimisation or misspecification even when the data suffice.

The [pinned arena](https://github.com/jutaipal/self-abstracting-networks/blob/80e9eff14cd094f3c84531201a34a902ba720426/adversarial_self_abstractor/discovery_engine/discriminator_arena.py#L599-L608) enumerates explicit residual triples in the first six columns. Other terms still see the remaining columns. Its [invention procedure](https://github.com/jutaipal/self-abstracting-networks/blob/80e9eff14cd094f3c84531201a34a902ba720426/adversarial_self_abstractor/discovery_engine/discriminator_arena.py#L665-L690) traverses a finite catalogue. In a [synthetic paired audit](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/critics/README.md), moving the same triple to columns 7–12 cut that critic's mean test AUROC from .671 to .500. The raw MLP also struggled on the positive control. Individual results do not evaluate the whole loop.

| Observation during training | Next comparison |
|---|---|
| A known discrepancy goes undetected | Check calibration, pair/group splits, training time, width and seeds. Report sensitivity by effect and subgroup. |
| A reordered, joint or dormant feature reveals a residual | Challenge the old mask or catalogue. Keep a full-input path. Allow probationary calculations before changing the generator. |
| A larger critic alone finds a stable discrepancy | Test a smaller critic taught that direction. Measure whether extra capacity is still needed after discovery. |
| Critics disagree | Compare on new groups and vary the representation. Check for a common failure before attributing it to limited data. |
| Two explanations provably agree on every accessible observation | State what additional observation or assumption would separate them. If no such proof exists, leave the cause open. |

Use development groups to choose a route. Measure incremental detection on the cases earlier critics missed, including rare strata. Orthogonalise against existing predictions when useful and retain joint interactions. Confirm a proposed generator edit on fresh groups, pay for multiple attempts, recheck older failures and keep the final test sealed. For a practical equivalence claim set an effect tolerance in advance and require the uncertainty bound to exclude larger effects in each relevant stratum.

These are diagnostic recommendations. The live solver is unchanged. See [restricted discriminators](https://proceedings.mlr.press/v70/arora17a.html), [multiple projections](https://arxiv.org/abs/1705.07831) and [derivation and references](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/critics/THEORY.md).

Report both generative and predictive criteria on strictly held-out, homology-clean test splits. Interpret them relative to the tested adversaries and their measured power.

1. **Generative Emptiness ($P(X)$ — TF Binding & Sequence Grammar):**
   - `Real vs G_bio` critic AUROC $\to 0.50$ (both dilated CNN critic $D_{\text{AI}}$ and 6-mer critic $D_{\text{kmer}}$), closing both:
     - **Gap 1** (`Real vs keep_features(Real)`): missing motifs, dinucleotides (ADM), flanks, or background structure (GC heterogeneity, position-specific core-promoter profiles).
     - **Gap 2** (`keep_features(Real) vs G_bio`): missing co-occurrence, pairwise spacing, 4-way orientation, anchor/TSS positioning, overlaps, or affinity spectra.
   - `G_E2E vs G_bio` AUROC $\to 0.50$ (the neural DNA language model $G_{\text{E2E}}$ generates the counterfactual feed to the constructor without leaking the held-out real test split).

2. **Predictive Emptiness ($P(Y \mid X)$ — Sequence to Expression / Activity):**
   - **Residual Black-Box Hunter $r_{\text{BB}}(X) \to Y - f_{\text{bio}}(X)$:**
     - Regression: $R^2_{\text{test}}(Y - f_{\text{bio}}(X),\; r_{\text{BB}}(X)) \to 0.00$ (`blackbox_var_fraction_remaining` $\to 0$).
     - Binary activity: $\Delta\text{AUROC} = \text{AUROC}(\text{logit}(f_{\text{bio}}) + r_{\text{BB}}) - \text{AUROC}(f_{\text{bio}}) \to 0.00$.
   - **Continuous AI-Advantage Residual Targeting (never discrete-only):** Always inspect *which data points the AI classifies or predicts strictly better than the biophysical model* using a **continuous per-example advantage weight** $w_{\text{adv}}(x_i) = \operatorname{softplus}((\ell(y_i, f_{\text{bio}}(x_i)) - \ell(y_i, f_{\text{AI}}(x_i))) / \tau)$ (or continuous critic log-odds margin for $P(X)$). This automatically suppresses noisy points where *both* models fail and concentrates feature extraction onto genuine missing mechanisms. Extract features **continuously** (advantage-weighted soft PWMs/ADMs, continuous energy/shape fields, smooth spacing kernels, low-rank SVD/differentiable updates) rather than relying solely on hard binary cutoffs or discrete k-mer counts.
   - **1-bp Variant-Effect Prediction (VEP):** matches or beats end-to-end baselines with low neutral-flank false-positive clutter.

3. **When You Hit a Data Wall (Not a Model Wall) — Optimal Experimental Design:**
   - Use **two diverse black boxes** ($f_{\text{BB1}}, f_{\text{BB2}}$) plus $f_{\text{bio}}$ and `genint-syntax`'s Bayesian posterior variance (`post_var`) to triage:
     - $f_{\text{BB1}} \approx f_{\text{BB2}} \neq f_{\text{bio}}$ $\leadsto$ **`EXTRACTION_TARGET`** as a hypothesis. Verify that the common prediction improves held-out residuals and survives an alternative feature view.
     - $f_{\text{BB1}} \neq f_{\text{BB2}}$ or high `post_var` $\leadsto$ **`EXPERIMENT_TARGET`** as a hypothesis. Test training and representation limits first. Prioritise new observations when rival explanations make distinct predictions there.

4. **Expanded Target for Optimal Compression & Recursive Uncertainty-Aware Discovery (see [`GENERAL_LEARNING_PRINCIPLE.md`](GENERAL_LEARNING_PRINCIPLE.md) & [`RECURSIVE_DISCOVERY_DESIGN.md`](RECURSIVE_DISCOVERY_DESIGN.md)):**
   - Emptying the black box alone is necessary but **not sufficient** to guarantee an optimally compressed predictive model (it lacks explicit $L(M)$ compression pressure, can stop prematurely when black boxes are blind in sample-starved or rare-feature regimes, and tests IID mean/AUROC rather than full probabilistic and interventional sufficiency).
   - Toward a general optimally compressing learner/predictor (built on established MDL, prequential coding, causal invariance, library learning, and Bayesian EIG—no novelty claims):
     1. **Score total description length $L(\mathcal{L}) + L(M \mid \mathcal{L}) + L_{\text{obs+int}}(D \mid M)$** and run a **downward compression/refactoring pass** (merge, factor, prune, abstract into a soft reusable library $\mathcal{L}$) after extraction passes.
     2. **Check the experimental noise floor & keep direct data-residual discovery active:** never treat `r_BB = 0` as finished while held-out error remains above the replicate noise floor (diagnose an *adversary blindness wall* and escalate the adversary or search raw data residuals directly).
     3. **Gate on full probabilistic log-loss (NLL) + interventional/OOD invariance** (1-bp VEP, unseen combinatorial orders, shifted contexts), permit bounded multi-step expand-rewrite-contract moves across reachability traps, and select wide follow-up libraries via **Batch Expected Information Gain (EIG)**.

---

## 2. Scientific Discovery Principle: First-Principles First, Collegial Attribution After

- **Derive from first principles and data—do not start with a literature search for modeling recipes:** Starting from published pipelines anchors the search on existing conventions, specialist heuristics, and field blind spots. When booting a new domain (e.g., protein DMS, RNA splicing, chromatin), derive mechanisms directly from physics, statistical mechanics, symmetry, and the empirical residuals exposed by `D_AI` and `r_BB`.
- **Boot new domains with a compact hypothesis portfolio (Portfolio $\to$ Falsify $\to$ Compose):** Rather than committing to one pre-chosen model or building a permanent weighted black-box ensemble, start by proposing 3–5 mechanistically distinct, interpretable biophysical hypotheses. Audit all of them against the same locked `D_AI` and `r_BB` scoreboard, discard hypotheses that fail to reduce the black-box residual, and compose only the surviving orthogonal mechanisms into a single clean white-box model. Disagreement between rival surviving biophysical hypotheses also identifies high-leverage "strong inference" experiments.
- **Collegial prior-art rule (post-discovery):** Good science is collegial. *After* an independently derived mechanism or mathematical form earns its place on the locked scoreboard, check prior literature and **explicitly cite prior art** in the report whenever your independent derivation arrives at or overlaps a known concept—clearly stating what is shared and what differs. (Use published datasets, experimental benchmarks, and physical structures freely for evaluation, while keeping hypothesis generation independent.)

---

## 3. Fixed Evaluation Protocol vs. Replaceable Solver

**Fixed Evaluation Protocol (never weaken or leak):**
- Canonical reverse-complement homology-clean train / val / test splits (`cli.py:_canonical_split`).
- Uniform reservoir sampling over full FASTA/TSV files (prevents alphabetical-sort prefix leakage).
- Train-only motif discovery (`autoseed`), train-only `G_E2E` / `f_BB1` / `f_BB2`, and locked test evaluation.
- Every iteration preserved as an immutable snapshot (`iter_00.json`, `iter_01.json`, ...) and logged in [`WHITENING_SCOREBOARD.tsv`](WHITENING_SCOREBOARD.tsv). Never overwrite or delete earlier iterations if a new mechanism regresses.
- Reversible validation gating: accept a biophysical code/model change **only** if validation critic AUROC moves toward `0.50` or validation residual black-box error drops.

**Replaceable Solver (freely rewrite and extend):**
- The default 8 switches in [`constructor.py`](constructor.py) are only a starting scaffold.
- Any agent/model running this mission is authorized to **write new biophysical code** (new motif/ADM/ADMC2 representations, 3D steric/helical/nucleosome exclusions from `TFin3D`, cooperative clusters, DNA shape, order-2 position-specific or GC-mixture backgrounds, grand-canonical partition-function expression readouts) directly into `adversarial_self_abstractor/` (keeping any proposed `motifscan` patches backed up in `motifscan_patches/`).
- **Three-Tier Modular Proposer Architecture (`SIMPLE` vs. `FQW-JTH` vs. `EKI` vs. `MIXED`, in `proposer_router.py`):** Keep zero-prior structural discovery strictly separated from prior-knowledge injection so provenance is always auditable, and alternate rounds across tiers on one shared reversible MDL gate:
  1. **`SIMPLE` (Tier 0 — Fast Peel):** Instant 0th/1st-order background & composition peel before heavier tiers run.
  2. **`FQW-JTH` (Tier 1 — Zero-Prior Discovery, `fqw_engine.py` + `abstraction_discovery.py`):** Finite Quotiented Wolfram over behaviorally inequivalent operator skeletons (`128 -> 38` standard; `192 -> Q` expanded with multi-filter competition & local adjacent-pair couplings) guided by the black box's local Jacobian $\nabla_x f_{\text{AI}}$ and cross-position Hessian $\nabla_x^2 f_{\text{AI}}$, with compute presets `fqw_tier = "fast" | "standard" | "expanded"` and wall-clock guards `max_round_seconds`.
  3. **`EKI` (Tier 2 — Existing Knowledge Injector, `eki.py`):** Soft, revisable prior interface where either a **Human** (`EKI:human`) or an **LLM** (`EKI:llm`) injects structured hypotheses (`EKIPrior`: soft-anchored PWMs, 3D contact pairs, skeleton hints, or custom PyTorch modules). Every `EKI` injection is gated by the same reversible MDL scoreboard (invalid priors are rejected cleanly; valid priors win with soft delta revision).
  4. **`MIXED` 3-Scale Stack (Recommended):** Run interleaved rounds across all three complexity scales — **Scale 1** (`simple`, `fqw_jth`, `eki`), **Scale 2** (`hierarchical_fqw`: Level-2 FQW + coarse pairwise composition on pooled Level-1 averages, plus `autoseed_graph`-style Huddinge-1 edit-graph local-maxima deduplication in `hierarchical_fqw.py`), and **Scale 3** (`algo_eki`: algorithm-mined `EKI:algo_library` in `algo_library_eki.py` — Grand-Canonical `Order1Factor`, double-centered `Order2Factor(lag)`, `SpectralFFTPeriodicModule`, `HierarchicalPairwiseContactModule`, and exact 1D `SemiMarkov1DStatMech`) — with **Latent-Energy Composition** inside discovered Boltzmann sigmoid envelopes, continuous `w_adv(x_i)` residual peeling, and downward MDL compression.
- If you hit a genuine capability or mathematical wall, stop and log **Goal / Where I stopped / Clues / Likely unlock** in `README.md` or `OPEN_WALLS.md` (per repo `AGENTS.md`).
