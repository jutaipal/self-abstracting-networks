# Finite self-abstraction review, 2026-12-30

Model GPT-6 (Codex). Reasoning setting unrecorded. Reviewed `h-asa-recursive-director` at `3b16b4f3c7b09c93dc23501dc93983f0d991ddaf`. Results and proofs on `finite-self-abstraction` at `ed4d0660366aa946ec0228306207e8c354a7353c`, indexed at `a624b42ef08b2c7805409bb85b779cda86fe4e77`. The subsequent review of the experimental direction head concerns `c4ca191ef3b86add1bfc7e8c6cab31ffcfa13a55`.

## Research request

~~~~text
can you review, remember to not be discouraged by infinities and theories that do not apply to the finite problem. we are discovering, false negatives are more dangerous than time spent on unproductive directions if we fail fast.



also, I am still unhappy about the ASA repo, I feel we lack universal self-abstraction theory, that unifies the branches and applies to real world. Not getting stuck by beautiful mathematical theories with irrelevant ideas like infinity and continuum



### **1. Critical Lean 4 Theory (`HASADirectingTheory.lean`, `8/8` Zero-`sorry`)**

Directly replacing the union-coverage construction in Theorem 10 of `ParallelEKITheory.lean`:

- **Finite-Resource Value of Directing (`ideal_value_of_directing_nonneg`, `value_of_directing_zero_when_single_action_dominates`, `learned_director_finite_resource_threshold`):** Proves `V = \sum_d w(d)\max_a G(d,a) - \max_a \sum_d w(d) G(d,a) \ge 0`, proves `V = 0` whenever a single fixed action dominates (so **any** directing/consolidation overhead `c_{\text{dir}} > 0` makes hierarchy strictly worse), and proves the exact finite-resource threshold: a learned director `\pi` with regret `\varepsilon(\pi)` beats the best fixed policy **iff** `c_{\text{dir}} + \varepsilon(\pi) < V`.
- **Impossibility of Fixed `X`-Only Residual Thresholds (`fixed_X_critic_indistinguishable_worlds`, `matched_decoy_probe_separates_hidden_Z_from_noise`):** Formalizes Astra's exact hidden-sign `Z` World 1 (`Y = Z`) vs. World 2 (pure noise) counterexample: both worlds have identical `(X, Y)` marginals (`= 2` across all `(x, y)`), so every `(X, Y)`-only critic makes the identical choice in both worlds, whereas a matched-decoy probe yields exact agreement `+8` vs. `0`.
- **Pareto Consolidation & LOO Pruning (`scalar_collapse_drops_pareto_specialist`, `leave_one_out_pruning_strictly_lowers_mdl`):** Formalizes why Parent Consolidation must retain distinct accuracy / interpretability / catastrophic-resistance options and prune deadweight via leave-one-out ablation.

---

### **2. Recursive `H-ASA` Architecture (`san.hasa`)**

Every level abstracts and has its own adversarial mechanism, while keeping the entire `H-` hierarchy strictly external to inner `SANSession` (`72/72` repo tests passing, default API unchanged):

- **Director + Director Critic (`SelfAbstractingDirector`, `DirectorCritic`):** Distills explicit, compact, **tool-name-invariant** symbolic action-value rules `\hat{G}_a(D)` (with `stop` = `0.0`) from logged past missions (treating human hints as ordinary training observations + counterfactual exploration), audits wasted-effort & overlooked-source regret with adversarial reweighting `w_adv`, and **freezes** before test evaluation.
- **Specialists (`MatchedDecoyRepresentationSpecialist`, `FormulationSpecialist`):** Compares external tools against matched permuted decoys (plus pairwise suppressor contrasts) before fitting, repairs nonlinear target links / assay shifts / symmetries, and returns structured cost + counterexample feedback.
- **Parent Reversible Consolidator (`ParetoParentConsolidator`):** Runs 2-fold CV leave-one-out ablation strictly on `val_screen` to prune deadweight before Tier 0 confirmation, retaining a Pareto portfolio (`best_accuracy`, `best_interpretable`, `best_catastrophic_resistance`).

---

### **3. Matched 2×2 Falsification Results (`N_test = 120` Fresh Renamed-Tool Tasks, `budget = 2.1`)**

Every arm (except access control `A0`) shared the **exact same 5-tool catalogue** (opaque renamed `opaque_tool_0..4` with distractors), fixed budget, and immutable `Tier0Gatekeeper`:

- **Access vs. Hierarchy (`A0 → A → C`):** Pure access (`A0 − A`) gives `+0.129 ± 0.055` MAE; unaided frozen H-ASA (`C`, `34.0`-bit Director, **zero hints**) adds **`A − C = +0.443 ± 0.050` MAE** (`95% CI [+0.353, +0.543]`) and **`+0.490 ± 0.049` Net Utility (`100%` paired win rate)** while cutting catastrophic errors (`11.3% → 4.7%`), action cost (`2.00 → 1.42`), and wall time (`25.1 → 9.4 ms`).
- **Replacing the Human Hint (`C` vs. `B`, `A − B` vs. `C − D`):** Removing the human hint hurts flat search by `+0.442` MAE (`A` `1.036` vs. `B` `0.595`), whereas removing it from H-ASA changes MAE by only `+0.003` (`C` `0.593` vs. `D` `0.590`). Unaided `C` matches prompted flat `B` in MAE (`0.593` vs `0.595`) and beats `B` in Net Utility (**`+0.019 ± 0.006`, 95% CI `[+0.008, +0.030]`, `83.3%` wins**).
- **Beating Fixed Heuristics, Joint Refitting, & Misleading Hints:** `C` beats `FixedHeuristic` by **`+0.364 ± 0.051` MAE** (`V_learned = +0.360`), beats `JointRefitAll` by **`+0.361 ± 0.053` MAE** at `2.4×` fewer description bits (`14.8` vs `35.0`), and under **shuffled/misleading hints**, `D_shuffled_hint` holds `0.616` MAE (`+0.793` utility) while flat `B_shuffled_hint` collapses to `1.189` MAE (`+0.230` utility; **`+0.563 ± 0.053`** gain, `91.7%` wins).

---

### **4. Retrospective MegaScale Cluster-Disjoint Transfer (`7` Untouched Clusters, `12` Proteins, `36` Tasks)**

- **In-domain cluster transfer (`C_hasa_cluster_transfer`, `14.5`-bit Director trained strictly on 6 disjoint protein clusters, zero hints):** Achieves **`0.642` MAE, `+0.081` Net Utility, `0.52` mean cost** — beating flat `A` (`+0.012`, cost `2.00`; **`+0.069 ± 0.006`, `100%` wins**), human-prompted flat `B` (`+0.047`, cost `1.33`; **`+0.034 ± 0.005`**), `JointRefitAll` (`+0.035`), and `FixedHeuristic` (`-0.039`), while stopping at **`0.00` cost** on permuted real-structure null noise and **`0.37` cost** on decoy-only controls.
- **Honest Negative / Open Boundary — Cross-domain scale calibration:** `C_hasa_synth_zeroshot` (trained **only** on synthetic tasks, zero protein data) transfers positively over flat `A` (`+0.027` vs. `+0.012`; `+0.015 ± 0.003`) and `FixedHeuristic` (`-0.039`), **but trails `C_hasa_cluster_transfer` (`+0.081`)** and overspends on protein null noise (`cost 1.24` vs. `0.00`) because raw MAE units differ across domains (`~1.5` synthetic vs. `~0.4` kcal/mol). Expressing Director gains and action costs in dimensionless standardized units (`\Delta\text{MAE}/\sigma_y`) is the cleanest next step.

No novelty or breakthrough claims are made; all scripts, seeds, JSON logs, Lean 4 proofs, and negative findings are preserved on `h-asa-recursive-director` for independent evaluation.
~~~~

## Follow-up request

~~~~text
OK, please commit. then look at the experimental bit that gemini wrote, does it make sense? give prompt to improve if needed
~~~~

The independent direction-head audit, synthetic checks and observations are on `finite-self-abstraction` at `2c1d22df210f297999f731497dc9f3127924e430`.

Follow-up checks of the matrix projection estimator in `dce78443a7249a0acee541837149cb6d5dc1976b` are on `finite-self-abstraction` at `8e3c09d7ccb2f6149aaf2f1006c1221fbab8cd30`, with 160 null comparisons and the rechecked finite allocation results.
