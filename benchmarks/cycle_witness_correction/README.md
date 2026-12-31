# Cycle-Witness Self-Correction for Self-Abstracting Networks (SAN)

Built on `finite-hasa-certificates@79d9bd4d` (`FiniteHASA.pdf` & `FiniteHASA.lean`) on isolated research branch `cycle-witness-self-correction` (`main` untouched).

## Overview

Develops and empirically validates SAN's ability to **recognize when its own abstractions are wrong, determine why, and autonomously correct them** — extending Astra's finite difference-constraint cycle-witness theorems (`79d9bd4d`) to:
- **Reversible feature splitting and certified safe forgetting (merging)**,
- **Layer-Cake representation invention** (autonomously lifting scalar state potentials or 1-channel graph rules when unmerged cycles / $\mathbb{Z}_2$ odd-cycle holonomy prove no refinement can work),
- **Active data acquisition** (minimal spanning bridges across disconnected components & targeted cycle queries for multi-world ambiguity),
- **Red Plenty joint quadratic pricing** (catching both destructive interference and constructive dark-valley synergy),
- **Cross-domain SAN meta-learning from previous failures** (learning symbolic failure-correction laws from difference-potential failures and transferring to unseen computational graphs with FiniteHASA Theorem-4 1-shot target auditing).

## Headline Results

1. **Machine-Verified Lean 4 Extensions (`proofs/CycleWitnessGeneralization.lean`, Lean 4.16.0, `-DwarningAsError=true`, 0 `sorry`, standard axioms only):**
   - 11 verified theorems across 6 pillars: `witness_persists_without_junction_split`, `unmerged_cycle_blocks_every_refinement`, `safe_merge_preserves_accuracy`, `comp_graph_fiber_obstruction`, `fiber_witness_forces_split`, `z2_odd_cycle_no_scalar_potential`, `disconnected_component_arbitrary_shift`, `single_bridge_bounds_disagreement`, `red_plenty_joint_quadratic`, `red_plenty_destructive_interference`, and `red_plenty_constructive_synergy`.
   - Polynomial-time $O(k|E|)$ `karp_max_cycle_mean` matches all **450/450** of Astra's exact finite checks in `finite_hasa/check_finite.py`.

2. **Track I — Astra's Next Discriminating Experiment (6 Regimes × 5 Fresh Seeds `[7070, 18071, 22072, 31415, 27182]`):**
   - `CycleWitness_SAN` matches `Oracle_Exhaustive_Tiny` **exactly on all 6 regimes** with **0/30 false splits**:
     - `R1_wrong_merge_distractor`: **0.0103** RMSE (0 false splits) vs `Residual_Only` `1.5021` (5/5 false splits) & `Random_Edit` `1.5021` (5/5 false splits).
     - `R2_missing_links_disconnected`: **0.0026** RMSE (2 bridge queries) vs `Residual_Only` `9.6026` & `Random_Edit` `5.7968`.
     - `R3a_multiworld_triangle_ambig`: **0.3467** RMSE (exact 1-query info-theoretic oracle) vs `Residual_Only` `1.0673`.
     - `R3b_nonpotential_curl_repr`: **0.0002** RMSE (Layer-Cake context invention) vs `Residual_Only` `2.5960`.
     - `R4a_safe_forgetting_compress`: **0.0052** RMSE with **62.5% MDL reduction** (`36.0b -> 13.5b`) vs `Residual_Only` `0.0092` (`36.0b`).
     - `R4b_high_noise_counterexample`: **0.1425** RMSE (**0/5 false splits**) vs `CycleWitness_NaiveZeroTol` `0.1968` (**5/5 false splits**) & `Residual_Only` `0.2142` (**5/5 false splits**).

3. **Track II — Generalization to Computational Graphs (`CG1–CG6` × 5 Fresh Seeds):**
   - `CG1_aliased_mask_split` (Fiber obstruction → reversible split): **0.0013** RMSE vs `Residual_Only` `1.0272` (5 false edits).
   - `CG2_safe_mask_forgetting` (Zero fiber obstruction → safe merge): **0.0368** RMSE (`18.0b`) vs `Residual_Only` `0.0522` (`28.0b`).
   - `CG3_g11_oddcycle_holonomy` (Real G11 wall; $\mathbb{Z}_2$ holonomy → Layer-Cake 2-channel invention): **0.0000 ± 0.0000** vs `Residual_Only` `1.0237`.
   - `CG4_g9_constant_n_equiv` (Real G9 constant-$N$; rival preservation + 1 size-bridge query): **0.0030 ± 0.0015** vs `Residual_Only` `1.2536`.
   - `CG5_red_plenty_joint_edits` (Overlapping rules: destructive interference + dark-valley synergy): **0.0000 ± 0.0000** (0 false edits) vs `Residual_Only` `1.2283` (10 false edits).
   - `CG6_null_noise_control` (Real G10 noise): **0/5 false edits** vs `Residual_Only` **5/5 false edits**.

4. **Track III — Cross-Domain SAN Meta-Learning from Previous Failures (Track I → Track II):**
   - Trained strictly on Track I difference-potential failure episodes (`n=30`, 100% in-domain):
     - **Zero-shot cross-domain transfer** to Track II computational graphs: **25/30 (83.3%)** vs `Residual_Only` **3/30 (10.0%)** and `Majority` **16.7%**. The 5 missed episodes (`CG1`) exposed a genuine spurious Track-I correlate (`I(wide_interval_excess>0)` tying with `+0.98*I(has_glued_junction>0) - 0.97*I(noise_dominated>0)`).
     - **With FiniteHASA Theorem-4 1-shot paired target audit** preserving tied rival meta-laws: **29/29 (100.0%)** on the remaining unseen computational-graph episodes.

## Reproducibility

Run `bash benchmarks/cycle_witness_correction/replay.sh` to verify Lean 4 proofs + axiom audit, Astra's `check_finite.py`, all 15 pytest unit tests, Track I/II/III experiments, and PDF generation.
