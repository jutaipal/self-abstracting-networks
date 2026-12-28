# Runbook: Running the Adversarial Self-Abstractor on Dataset `[X]`

When prompted with **"run the adversarial-self-abstractor for `[X]`"**, follow this exact protocol. Read [`MISSION.md`](MISSION.md) first.

---

## Step 0 — Booting a New Domain (First-Principles Portfolio, No Literature-Recipe Anchoring)

If `[X]` is in a **new domain** (e.g., protein DMS, RNA splicing, chromatin accessibility) where no domain adapter exists yet:
1. **Do not start by copying published modeling pipelines**—derive a small, diverse portfolio of **3–5 mechanistically distinct biophysical hypotheses** directly from first principles (thermodynamics, symmetry, physical structure, sequence statistics) and adapt the data/alphabet/split layer cleanly (e.g., 20-AA without RC + mutational-order/position-block splits for protein DMS).
2. Evaluate every hypothesis in the portfolio against the same locked `D_AI` / `r_BB` scoreboard.
3. **Falsify and compose:** Discard weak hypotheses and merge only surviving orthogonal mechanisms into a single interpretable white-box model before entering iterative refinement.

---

## Step 1 — Run the Locked Evaluation Baseline + 1st Autonomous Iteration

Pick the task mode matching `[X]` and run from the `self-abstracting-networks` repo root (always write to a **new** `--out` directory so earlier runs/iterations are never overwritten):

- **Unlabeled sequences / TF binding ($P(X)$):**
  ```bash
  python3 -m adversarial_self_abstractor run \
      --dataset <PATH_TO_FASTA_OR_SEQ> \
      --task binding \
      --out adversarial_self_abstractor/runs/<run_name> \
      --max-iter 2 [--stranded --anchor 40]
  ```
- **Binary enhancer/promoter activity ($P(X)$ + Active vs. Input $P(Y \mid X)$):**
  ```bash
  python3 -m adversarial_self_abstractor run \
      --dataset <ACTIVE_FASTA_OR_SEQ> \
      --background <INPUT_FASTA_OR_SEQ> \
      --task activity \
      --out adversarial_self_abstractor/runs/<run_name> \
      --max-iter 2
  ```
- **Quantitative sequence-to-expression ($P(X)$ + continuous $P(Y \mid X)$):**
  ```bash
  python3 -m adversarial_self_abstractor run \
      --dataset <SEQ_SCORE_TSV> \
      --task expression \
      --out adversarial_self_abstractor/runs/<run_name> \
      --max-iter 2 [--stranded --anchor <TSS_POS>]
  ```

This automatically:
1. Locks canonical-RC 60/20/20 splits using uniform reservoir sampling.
2. Runs train-only `autoseed` + full-motif-norm deduplication.
3. Trains `G_E2E` (generating the E2E feed) + `f_BB1`/`f_BB2` (if labeled).
4. Audits all 5 generative gaps + the **Residual Black-Box Hunter** ($r_{\text{BB}} \to Y - f_{\text{bio}}$).
5. Saves `iter_00.json`, `iter_01.json`, ..., `summary.json` and appends to [`WHITENING_SCOREBOARD.tsv`](WHITENING_SCOREBOARD.tsv).

---

## Step 2 — Inspect What Remains Inside the Black Box

Read `iter_XX.json` and `summary.json`:
1. **Is `Gap 1` (`Real vs keep_features`) $\gg 0.55$?**
   - Check `syntax_test.pos_max_diff` (position-specific core-promoter / adapter base profile $\to$ order-1/order-2 position-specific background).
   - Check `syntax_test.gc_ks` (per-sequence GC heterogeneity $\to$ GC-stratified Mixture-of-Markov).
   - Check `audit.gap1_real_vs_keepfeat.top_pos_6mers` and `D_AI` `gradient * input` attributions on `G_E2E` feed $\to$ missing rare motifs, composite dimers, or ADM dinucleotide couplings.
2. **Is `Gap 2` (`keep_features vs G_bio`) $\gg 0.55$?**
   - Check pairwise spacing/orientation JS, co-occurrence MAE, affinity KS, negative-$d$ overlaps, or higher-order (3+ site) clustering / 3D steric clashes (`TFin3D` `.pfmc2`/`.admc2`).
3. **Is `residual_hunter` still non-empty (`residual_test_r2 > 0.03` or `residual_delta_auroc > 0.015`)?**
   - Compute the **continuous per-example AI-advantage weight** $w_{\text{adv}}(x_i) = \operatorname{softplus}((\ell(y_i, f_{\text{bio}}(x_i)) - \ell(y_i, f_{\text{AI}}(x_i))) / \tau)$ on the **train split** to pinpoint the exact data points where the AI outperforms `f_bio` (filtering out measurement-noise outliers where both fail!).
   - Extract features **continuously** from those advantage-weighted examples (soft `w_adv`-weighted attribution PWMs/ADMs, continuous spacing/shape/contact-energy fields, low-rank differentiable residual factorizations — not just hard discrete thresholds or discrete k-mer buckets).

---

## Step 3 — Choose & Alternate Proposer Tiers (`SIMPLE` / `FQW-JTH` / `EKI` / `MIXED`)

Keep **zero-prior discovery (`FQW-JTH`)** cleanly separated from **existing-knowledge injection (`EKI`, Human or LLM)** via [`proposer_router.py`](proposer_router.py), [`fqw_engine.py`](fqw_engine.py), and [`eki.py`](eki.py):
1. **Default (`MIXED`):** Alternate rounds `("simple", "fqw_jth", "eki", "fqw_jth")` with continuous `w_adv(x_i)` residual peeling between rounds and downward MDL compression at the end. Always preserve per-term provenance (`SIMPLE`, `FQW-JTH:*`, `EKI:human`, `EKI:llm`).
2. **If a task is slow or very large:** Start with `simple` and `fqw_tier="fast"` + `max_round_seconds=<budget>` (subsampled Hessian triage, fewer restarts/steps) before deciding whether to run `standard` or `expanded`.
3. **If `simple` + `standard` `FQW-JTH` + `EKI` still leave a non-empty black box:** Escalate to `fqw_tier="expanded"` (`192` syntactic skeletons including multi-filter lateral Boltzmann competition `local_multi` and adjacent-pair coupling `local_adm`, quotiented automatically), or code a new biophysical mechanism cleanly in `adversarial_self_abstractor/` (keep `motifscan` clean; store any proposed `motifscan` patches in `motifscan_patches/`).
4. Gate every edit **reversibly on validation splits / MDL** (`val` critic AUROC toward `0.50`, or `val` MDL bits strictly down). Keep previous iteration snapshots untouched; commit only reproducible improvements (and log honest negative results if an idea fails).

---

## Step 4 — Stop & Emit Optimal Experiments

Stop when either:
- The black box is empty (`Real vs Bio` $\approx$ `E2E_ceil` $\approx 0.50$, `Gap 2` $\approx 0.50$, and `residual_hunter` $\approx 0$), **OR**
- Remaining errors are dominated by **epistemic / data uncertainty** (`|f_BB1 - f_BB2|` high or `biophys_post_var` high).

Report:
1. Updated [`WHITENING_SCOREBOARD.tsv`](WHITENING_SCOREBOARD.tsv) progression.
2. Extracted interpretable mechanisms & weights (motifs, ADMs, Ising $J_{AB}$, spacing/orientation potentials, TSS anchors, 3D sterics, or domain-specific physical parameters).
3. **Post-discovery prior-art check (collegial rule):** After independent discovery and verification on the locked scoreboard, check prior literature for any independently rediscovered mechanisms or mathematical forms and cite prior art collegially in the report (noting shared principles and differences).
4. Top ranked **Optimal Experiment Recommendations** (including both black-box epistemic disagreement `|f_BB1 - f_BB2|` and rival-biophysical-hypothesis strong-inference probes, plus concrete oligo/mutant libraries).
5. Any remaining open walls logged with **Goal / Where I stopped / Clues / Likely unlock**.
6. **PDF Research Briefs (when requested):** Follow the repo-wide standard in [`../AGENTS.md`](../AGENTS.md) — a **3–4 page PDF** with generous whitespace and no dense prose, layered so a general reader grasps the core story while the style, visuals, and conventions remain **familiar to experts in the target domain** (exact new discoveries and caveats in tables/"For Specialists" boxes), with *Nature*-style figures (`a`, `b` bold lowercase panel labels, thin open axes, colorblind-safe muted palette), collegial prior-art citations, relevant verbatim user prompts, and a signature block. Visually verify every rendered page before committing.
