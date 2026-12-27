# Open Walls & Diagnostic Handoffs (`pilot/adapter-v3-160tf-snv-vep`)

## Wall 1: Joint 3-Cell Differential `Δ(K562 - HepG2)` Regression with 160-TF `JointConditionalStatMechV3MPRA`

- **Goal:** Beat the locked `flagship` Joint 3-cell conditional differential champion (`JointConditionalStatMechMPRA`, `M=48` de novo, `Δ(K562 - HepG2) r = +0.6591`) by upgrading the joint conditional model to the `160`-TF Tier 1–4 raw $\Delta\Delta G$ + `1KX5` + `.admc2` atlas (`JointConditionalStatMechV3MPRA`).
- **Where I stopped:** Single-cell accuracy inside the joint `160`-TF model improved cleanly (`HepG2 r = 0.78273` vs `flagship` joint `0.77369`; `K562 r = 0.81117` vs `flagship` joint pure `0.80800`), **but** held-out `Δ(K562 - HepG2)` on the `767` shared fold-10 enhancers scored `r = +0.58252` (trailing `flagship` `+0.6591`).
- **Clues toward a solution:**
  1. Inspecting learned `cell_tf_expr[K562] - cell_tf_expr[HepG2]` showed `HNF4A` (a canonical HepG2 hepatocyte activator) receiving `+0.772` K562-enriched chemical potential!
  2. Because `JointConditionalStatMechV3MPRA` has BOTH per-cell chemical potentials `cell_tf_expr[c, m]` AND independent unconstrained per-cell linear readouts `cell_readout[c]`, the sign of `(mu_m(c), w_m(c))` is bilinearly non-identifiable: the optimizer can raise `mu_HNF4A` in K562 and assign a negative readout weight in `cell_readout[K562]`, cancelling out cleanly on single-cell MSE while corrupting cross-cell differential generalization!
  3. Furthermore, training purely on single-cell MSE provides zero explicit gradient on paired `Δ(K562 - HepG2)` shared sequences during training.
- **Likely unlock:** Replace unconstrained per-cell `cell_readout` on the `160` known-TF `occ_sum` / `log_occ` channels with a **shared cell-invariant TF intrinsic transactivation vector `v_m`** (so cell-type specificity MUST flow exclusively through `cell_tf_expr[c, m]`), plus an explicit paired differential MSE term on training sequences present in multiple cell lines (`folds 1..8` only).
- **Smallest discriminating experiment:** Train `JointConditionalStatMechV3MPRA` on `seed=42` (`12 ep`, `~16 min` GPU) with ONLY 1 architectural change — sharing `v_m` across cells on the `160` known-TF occupancy channels — and evaluate held-out fold-10 `Δ(K562 - HepG2) r` (`767` shared pairs) and verify whether `HNF4A` flips to strongly HepG2-enriched (`dmu < -0.5`) while `GATA1`/`TAL1` become strongly K562-enriched (`dmu > +0.5`).

---

## Wall 2: `p_null.var()` Variance Collapse in Naive Full-Output Cycle-0 Null Silence (Resolved by Stem-Only Cycle-0)

- **Goal:** Suppress non-motif flank clutter on 1-bp SNV VEP by applying Cycle-0 Null Silence regularization during lentiMPRA training.
- **Where I stopped (and resolved):** Penalizing `0.05 * (p_null.var() + 0.25 * F.relu(s_null)^2)` on shuffled 200-bp DNA boosted HepG2 Kircher SNV VEP (`+0.4436` pooled) and crushed K562 clutter (`0.2967`), **but** collapsed raw lentiMPRA calibration (`HepG2 R² = 0.4640`, `K562 R² = 0.5684`).
- **Clues toward a solution:** On Fiber-seq (`fiberseq_ddg_160tf_admc2_cycle0_c96`), penalizing ONLY `0.02 * F.relu(s_null)^2` (silencing de novo motif stem activations on shuffled DNA without touching final output variance) gave zero calibration loss and beat flagship on `acc50`, `VEP`, and `strong VEP`.
- **Likely unlock:** Switch lentiMPRA Cycle-0 to stem-only `0.02 * F.relu(s_null)^2` (`160tf_cycle0_stem`).
- **Smallest discriminating experiment (EXECUTED & CONFIRMED):** Ran `160tf_cycle0_stem` across `seeds 42, 43, 44` on HepG2 and K562 — completely eliminated `R²` collapse while sweeping `14/14` metrics over pure `HumanLegNet` (`HepG2 R² = 0.5934`, `Kircher exact_r = +0.4460` `[+0.0498, 3/3]`, `clutter -8.1% [3/3]`; `K562 R² = 0.6559 [3/3]`, `Kircher exact_r = +0.5602`).
