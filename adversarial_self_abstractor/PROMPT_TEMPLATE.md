# Reusable Prompt Template (`adversarial-self-abstractor`)

Copy and paste the prompt below to any AI model, replacing `[X]` with the target dataset or experiment (e.g., `Sahu 80-bp STARR-seq`, `GP5d 170-bp enhancers`, `K562 ATAC peaks`, `DREAM yeast promoters`, or a local file path):

```text
Run the adversarial-self-abstractor for [X] on branch `adversarial-self-abstractor` in `self-abstracting-networks`.

Read `adversarial_self_abstractor/MISSION.md`, `adversarial_self_abstractor/RUNBOOK.md`, and `AGENTS.md` first.

Objective (mission-oriented / Auftragstaktik):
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
- Start by running `python3 -m adversarial_self_abstractor run --dataset [X] ...` to establish locked baselines and initial automatic constructor steps.
- Do NOT stop at the built-in constructor switches if the black box is still non-empty. Inspect critic attributions, `Gap 1` vs `Gap 2`, and `r_BB` residual attributions, and write new biophysical mechanisms directly in code (e.g., new motifs, ADM/ADMC2 dinucleotides, `TFin3D` `.pfmc2` 3D sterics/overlaps, TSS/anchor rules, higher-order or GC-mixture backgrounds, cooperative clusters, or new thermodynamic readouts) until the black box is empty or you hit a genuine data wall.
- Where two diverse black boxes (`f_BB1`, `f_BB2`) disagree or biophysical posterior variance (`post_var`) is high, use generative design to recommend concrete, ranked follow-up computational/benchmark assay libraries (MPRA / STARR-seq / CAP-SELEX / fiber-SELEX sweeps) that maximally reduce uncertainty for both models.
- Log all results to `WHITENING_SCOREBOARD.tsv`, log any unsolved walls with Goal / Where I stopped / Clues / Likely unlock, and commit reproducible code + raw JSON outputs on `adversarial-self-abstractor`.
```
