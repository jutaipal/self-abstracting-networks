# Open Walls & Unresolved Frontiers — Adversarial Self-Extraction

Following repository guidelines (`AGENTS.md`), every remaining failure, wall, or simplified proxy is recorded explicitly with four fields: **Goal**, **Where I stopped**, **Clues toward a solution**, and **Likely unlock**.

---

## Wall 1: Omniglot Image-Only Generative Fidelity Gap (`0.952` vs Renderer Ceiling `0.598`)

- **Goal:** Drive fresh 2D CNN/ResNet/Transformer discriminator AUROC on Omniglot generated characters down toward the renderer fidelity ceiling (`~0.60`), while keeping programs strictly interpretable and image-only during discovery.
- **Where I stopped:** On held-out evaluation alphabets, `D_ASE_DrawingProgram` beat all baselines (`maxAUC = 0.952 ± 0.007` vs `0.956` BPL, `0.963` Autoseed2D, `1.000` PixelMix, `1.000` ConvVAE at 36× shorter MDL), and recovered 6 interpretable stroke/junction/clutter rules. However, a huge gap remains between `0.952` and the `0.598` renderer ceiling (`Real vs Render(parsed_real)`). Our follow-up hypothesis (6B: normalizing stroke coordinates before rasterizing to avoid bitmap-zoom thickening) was **falsified** (`0.952 -> 0.986`, ceiling `0.598 -> 1.000`) because removing the matched downsampling pass broke the grayscale anti-aliasing spectrum match.
- **Clues toward a solution:**
  1. Visual inspection of Figure 2 (`fig2_omniglot_handwriting.png` Panel d) shows real Omniglot strokes contain **compound multi-inflection sub-strokes** (S-curves, hooked stems, serifed arches, loop-plus-tail strokes) that single quadratic Béziers cannot express without breaking into unnatural multi-stroke fragments.
  2. Real characters obey **character-level global spatial priors** (aspect ratio, balanced left/right & top/bottom center-of-mass, non-degenerate bounding box, consistent stroke-length scaling relative to character height) that our current 10-shape / 8-relation discrete grammar only weakly constrains.
  3. Because pixel residual bits (`~450 bits/img`) dwarf program prior bits (`~25 bits/img`), top-down MAP re-scoring across `A`, `C`, and `D` yielded nearly identical hidden human stroke recovery (`1.07 MAE, 2.25px Chamfer, 0.598 order concordance`)—the learned grammar did not yet reshape bottom-up stroke segmentation.
- **Likely unlock:** Upgrade the primitive vocabulary from single quadratic Béziers to **differentiable compositional splines (2–3 chained cubic/motor sub-strokes with learned motor-velocity curvature)** plus **amortized/MCMC image-to-program inference** (e.g., neural recognition network trained purely on self-generated `(program, render)` wake-sleep pairs—zero human strokes!) so top-down generative grammar rules actively compete against bottom-up skeleton heuristics during parsing.

---

## Wall 2: Residual Music Gap Between Interpretable ASE (`0.855–0.874`) and Causal Transformer (`0.734–0.746`)

- **Goal:** Close the remaining `~2.5 bits/phrase` held-out NLL gap and `~0.11` fresh `maxAUC` gap between interpretable hierarchical ASE (`~400–650 bits`, `16–30 rules`) and the 570k-bit Causal Transformer on Mozart & Haydn string quartets, while keeping rules compact and musicologically transparent.
- **Where I stopped:** Extending ASE from 8 to 16 cycles (Follow-Up 6C) reduced Haydn fresh neural AUROC all the way to **`0.644`** (Seed 601) and Mozart to **`0.686`** (Seed 603) while keeping 8-phrase composer identity persistence at **`0.851–0.933`**. However, fresh tabular GBDT/RF `maxAUC` remained around `0.86–0.87` and held-out NLL plateaued around `111.5–112.5b` (vs Transformer `108.9–109.6b`).
- **Clues toward a solution:**
  1. The current music token stream compresses 4-voice quartets into a single 16-symbol Vln1-plus-vertical-tension stream, omitting **explicit tonal key/scale-degree tracking (I–IV–V–I harmonic state)**, **independent cello bass-line counterpoint**, and **explicit 4-bar / 8-bar antecedent–consequent phrase-boundary grammar**.
  2. Our sequence rule miner caps contiguous motifs at `k <= 3` and searches flat lags rather than **hierarchical motif-over-motif grammars** (e.g., Sequitur/CFG phrase-chunk abstraction where a discovered 4-note motive becomes a single Level-2 non-terminal symbol that repeats transposed or inverted!).
- **Likely unlock:** Introduce a **two-level hierarchical grammar (Level-1 interval-harmony motives → Level-2 tonal-key & 4-bar phrase non-terminals)** plus **explicit 2-voice (Vln1 + Cello) counterpoint coupling rules** inside the same `CausalRuleGenerativeModel`, and let ASE mine Level-2 phrase productions directly from dilated/attention discriminator residuals.

---

## Wall 3: Rare-Exception Seed Variance on 2D Cellular Automata (`2/3` Seeds Exact From Scratch)

- **Goal:** Achieve `100%` seed-consistent recovery of both base CA rules and rare 2-row-back exceptions from scratch (`rules=0`) on `cellular_automaton`.
- **Where I stopped:** In Exp 1A (omitted-mechanism proof), ASE recovered the rare 2-row-back CA exception on `3/3` seeds (`100%`). In Exp 1B (from scratch, `rules=0`), `2/3` seeds achieved exact `F1 = 1.00, rare = 1.00, maxAUC = 0.526`, while 1 seed (`201`) halted before discovering the rare exception (`maxAUC = 0.82`, bringing 3-seed mean to `0.621 ± 0.141`).
- **Clues toward a solution:** In the missed seed, `ca_110_to_1` emerged in Cycle 2 with a slightly suppressed weight (due to the unmodeled exception pulling its empirical probability toward `0.5`), and `detect_bimodal_rules()` only inspected the top-3 highest-scoring rules per cycle (`bimodal[:3]`), missing `ca_110_to_1` before `max_cycles = 8` ran out.
- **Likely unlock:** Raise the bimodal-fragmentation inspection budget (`bimodal[:6]`) and compute **per-rule residual variance on active sites** (not just sample-level `logits_real[active]`), directly utilizing the 2D CNN's localized pixel attribution `site_attr_pos[r, c]` at the exact `(r, c)` cells where the base CA rule triggers!

---

## Wall 4: True Adversary-Blindness Escalation Benchmark & Non-Causal Global Potentials

- **Goal:** (a) Empirically verify a clean separation where `D_locked_D0` suffers true adversary blindness (`AUC = 0.50`) and `D_escalate` breaks it; (b) extend the core generative model beyond causal factorizations to handle **undirected / global-constraint EBMs** cleanly without losing exact MDL.
- **Where I stopped:** In Follow-Up 6A-2, our `D0_MLP` operated on full flattened 128D sequences (`init_AUC = 0.977`), so it was already non-linear and non-local—meaning `D0_MLP` did not suffer blindness on lag-7/period-8. Also, for non-causal global constraints (e.g. exact 2D image symmetry or undirected Ising/connectome graphs), causal autoregressive factorization forces an arbitrary ordering.
- **Clues toward a solution:** For (a), include a strictly **unigram/linear bag-of-tokens critic** at Level 0 and test a **pure XOR / parity-at-lag-8** world where every marginal and bigram is exactly uniform (`AUC = 0.500` for Level 0 and `k=3` CNN, `AUC > 0.95` for Transformer/Pairwise). For (b), combine our exact causal rule proposal distribution $q_M(x)$ with **Annealed Importance Sampling (AIS) / exact SNIS** to price non-causal global energy potentials $E_{\text{global}}(x)$ with certified confidence intervals on $\log Z(\theta)$.
- **Likely unlock:** Adding a Level-0 strictly linear critic to the escalation ladder + a general SNIS/AIS partition-function estimator in `core/` so both causal and undirected interpretable generative models share exact Two-Part MDL gating.
