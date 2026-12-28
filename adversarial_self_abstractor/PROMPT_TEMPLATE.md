# Reusable Prompt Template (`adversarial-self-abstractor`)

Copy and paste the prompt below to any AI model, replacing `[X]` with the target dataset or experiment (e.g., `Sahu 80-bp STARR-seq`, `GP5d 170-bp enhancers`, `K562 ATAC peaks`, `DREAM yeast promoters`, or a local file path):

```text
Run the adversarial-self-abstractor for [X] on branch `adversarial-self-abstractor` in `self-abstracting-networks`.

Read `adversarial_self_abstractor/MISSION.md`, `adversarial_self_abstractor/RUNBOOK.md`, and `AGENTS.md` first.

Objective (outcome-driven autonomy):
Whiten the black box and leave it empty. Distill every genuine biological mechanism out of end-to-end neural models (`G_E2E` generating the counterfactual feed, `D_AI`/`D_kmer` critics, and `f_BB1`/`f_BB2` + Residual Black-Box Hunter `r_BB`) into an explicit, interpretable, biophysically based generative and predictive model (`G_bio`, `f_bio`) until:
  1. Neither `D_AI` nor `D_kmer` can distinguish real or `G_E2E` sequences from `G_bio` (AUROC -> 0.50; close both Gap 1 and Gap 2), AND
  2. For labeled data, the Residual Black-Box Hunter `r_BB(X) -> Y - f_bio(X)` has nothing left to predict (`residual_test_r2 -> 0` / `residual_delta_auroc -> 0`), with strong 1-bp VEP calibration and low neutral-flank clutter.

Fixed evaluation constraints (do not weaken or bypass):
- Strict zero data leakage: canonical-RC homology-clean splits, uniform reservoir sampling (never prefix-slice FASTAs), train-only motif discovery and model fitting, locked test evaluation.
- Preserve every older run and iteration (`iter_00.json`, `iter_01.json`, ...) in a new `runs/<name>/` directory—never overwrite prior iterations if an idea goes off track.
- Gate every biophysical upgrade reversibly on validation splits only.
- Keep `motifscan` untouched on `main`; store standalone upgrades and patches inside `adversarial_self_abstractor/` (and `motifscan_patches/`).
- Scope: computational sequence and regulatory modeling benchmarks only.

Full autonomy over the solver (nothing in the current biophysical code is sacred):
- **First-principles independent discovery (collegial rule):** Derive biophysical hypotheses directly from physics, statistical mechanics, symmetry, and empirical residuals rather than starting with a literature search for modeling recipes (which can bias direction). When booting a new domain (e.g., protein DMS), start with a compact portfolio of 3–5 mechanistically distinct biophysical hypotheses, audit all against `D_AI` and `r_BB`, falsify weak ones, and compose only surviving orthogonal mechanisms into a single clean interpretable model. *After* discovery and verification, check prior art and collegially cite published work whenever an independently derived mechanism matches or overlaps known science.
- Start by running `python3 -m adversarial_self_abstractor run --dataset [X] ...` (or building a clean domain adapter if `[X]` is a new modality) to establish locked baselines and initial automatic constructor steps.
- Do NOT stop at the built-in constructor switches if the black box is still non-empty. Separate zero-prior brute-force discovery (**`FQW-JTH`** via `fqw_engine.py`, with compute presets `fqw_tier="fast"|"standard"|"expanded"` and wall-clock guards `max_round_seconds`) from soft Existing Knowledge Injection (**`EKI`** via `eki.py`, where either an LLM or a Human injects soft, revisable `EKIPrior` hypotheses), and run **`MIXED`** interleaved rounds (`simple -> fqw_jth -> eki -> fqw_jth -> compress` in `proposer_router.py`) weighted continuously by $w_{\text{adv}}(x_i) = \operatorname{softplus}((\ell(y_i, f_{\text{bio}}(x_i)) - \ell(y_i, f_{\text{AI}}(x_i)))/\tau)$ with full per-term provenance and reversible MDL gating.
- Where two diverse black boxes (`f_BB1`, `f_BB2`) disagree, competing biophysical hypotheses disagree (strong inference), or biophysical posterior variance (`post_var`) is high, use generative design to recommend concrete, ranked follow-up assay libraries (MPRA / STARR-seq / CAP-SELEX / fiber-SELEX / targeted DMS mutants) that maximally reduce uncertainty for both models.
- Log all results to `WHITENING_SCOREBOARD.tsv`, log any unsolved walls with Goal / Where I stopped / Clues / Likely unlock, and commit reproducible code + raw JSON outputs on `adversarial-self-abstractor`.
```
