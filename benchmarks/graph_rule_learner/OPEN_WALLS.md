# Open Walls & Deferred Paths (`learn-graph-writing-rules`)

Recorded per `AGENTS.md` so successor models do not inherit current limitations as scientific conclusions.

---

## Wall 1: Non-Monotone / Oscillating Recursion ($\mathbb{Z}_2$ Parity on `T13_wall_even_hop_parity`)

- **Goal:** Autonomously discover exact arbitrary-depth alternating parity (nodes at even shortest-path distance from seed) across arbitrary trees and graphs.
- **Where I stopped:** SAN discovered the exact depth-0 and depth-2 terms (`1 + sum(shell(M1(seed, eq_seed)) * eq_seed)`) and halted cleanly at OOD RMSE `2.8205` (still beating MPNN GNN `4.10–4.31`, behind L1 BFS `1.93`).
- **Clues toward a solution:** Monotone single-channel `FixPoint` operators on $[0, 1]^{|V|}$ (Knaster–Tarski) cannot oscillate modulo 2. Even-distance reachability *is* a monotone Knaster–Tarski fixed point over a **2-channel coupled state** `(visited_even, visited_odd)`:
  - `even_{t+1} = even_t | (nbr_any(odd_t) & mask & ~visited_t)`
  - `odd_{t+1}  = odd_t  | (nbr_any(even_t) & mask & ~visited_t)`
  Notice that monotonicity holds on the *pair* `(even, odd)` even though the scalar projection `even - odd` oscillates!
- **Likely unlock:** Extend `Expr` / `MacroDef` / `FixPoint` from single-channel `NodeField` ($|V|$) to small multi-channel tuple states ($|V| \times c$, $c \in \{2, 3\}$) with tuple-wise Tarski monotonicity certification.
- **Smallest discriminating experiment:** Add 2-channel `TupleFixPoint` and test whether SAN discovers coupled `(even, odd)` recursion from 2-step alternating unrollings on `T13_wall_even_hop_parity` without supplying parity primitives (target: OOD RMSE `2.82 -> 0.00`).

---

## Wall 2: Linear Meta-Policy vs. Analytical Alignment (`L3_Full` vs. `L3_MacrosOnly`)

- **Goal:** Learn a cross-problem graph-writing *control policy* that strictly outperforms analytical partial-correlation ranking at matched search budgets (`b = 1, 2, 3, 6`).
- **Where I stopped:** Transferring the self-abstracted `MacroLibrary` (`L3_MacrosOnly`) gave massive gains (`9/10` solved in `1.3` refits at `b=1`, `10/10` in `7.8` refits at `b=6`), while adding the 3-term linear Layer Cake meta-ranker (`L3_Full`) tied at `b >= 6` (thanks to Red Plenty attenuation) and *hurt* on `T9` at `b = 1..3` (`7.77` vs. `0.0206` RMSE).
- **Clues toward a solution:** Once a reusable macro enters the library, testing it is a 1-step linear projection onto residual $r$, where squared orthogonal partial correlation is already Bayes-optimal. Linear 1-step descriptor reweighting only adds bias when a new task requires an uncached multi-step chain (`T9`) or unseen structural edit (`T11`).
- **Likely unlock:** Learn a **compositional sequence / lookahead policy** (predicting 2-step value of an intermediate node-field edit *before* readout wiring, or conditioning macro selection on Neural Pioneer gradient embeddings) rather than a linear 1-step ranker.
- **Smallest discriminating experiment:** Construct a multi-step deceptive-tangent benchmark where every 1-step atomic readout has zero residual correlation (e.g., XOR / 2-hop interaction / alternating filter), and test whether a learned 2-step compositional policy beats greedy 1-step alignment at matched `b=3` budget.

---

## Wall 3: Real-World Messy Chemical Graphs & OOD Over-Extrapolation (`T14_wall_esol_molecules`)

- **Goal:** Beat conventional GNN baselines on real Delaney ESOL molecular solubility strictly from raw molecular graphs (`smiles_to_graph`), with safe OOD size extrapolation (top 20% largest molecules).
- **Where I stopped:** `L2_Scratch` reached `1.66–1.71` OOD RMSE (matching `MPNN_GNN_3L/6L` at `1.68/1.67` and beating `san-primitives-lens-compose`'s `3.59`), whereas `L3_Full` degraded to `2.22` OOD RMSE because transferred `Fix[M2]` continuous diffusion over-extrapolated linearly with molecule size.
- **Clues toward a solution:** Real molecular solubility depends on *local functional group motifs* (polar surface area, aromatic rings, H-bond donors/acceptors, ring count $E - V + C$), not just global damped averages. Moreover, `Fix[M2]` with `sum(...)` scales unboundedly with molecule size $|V|$ when the true target (`log S`) scales sublinearly/negatively with hydrophobic carbon count.
- **Likely unlock:** (a) Add a **size-shift OOD variance/extrapolation leash** on continuous `FixPoint` readouts (checking `val_confirm` largest-graph stratum), and (b) allow SAN to discover **motif-count / local cycle subgraphs** (e.g. diagonal of $A^3$, $A^5$, $A^6$ or local neighborhood degree patterns) rather than only seed-rooted walks.
- **Smallest discriminating experiment:** Add atomic `self_return_k` / local 2-hop triangle indicator and a size-stratified validation leash on `T14_wall_esol_molecules`, measuring whether `L3` beats both `L2` (`1.66`) and `MPNN_GNN_6L` (`1.67`) on top-20% size OOD without chemical descriptor engineering.

---

## Wall 4: Unseen Regime-Switch Sensitivity (`T11_regime_switch_ctx`)

- **Goal:** Reliably solve multi-regime graph tasks (`ctx=0` local vs. `ctx=1` recursive) at every evaluation budget (`b=1, 6, 12`) without negative transfer from single-regime source curricula.
- **Where I stopped:** `L3_Full` solved `T11` to `0.0000` RMSE at `b=1` (`kraft_tax = 7.64` bits) and `L2_Scratch` solved it to `0.0000` at `b=6`, but both stalled at `b=12` (`kraft_tax = 11.2` bits on `n_val_confirm = 50`, only 25 graphs per context) and `L3_Full` stalled at `b=6` because `hop_depth_norm = +0.139` demoted 0-hop `context_split`.
- **Clues toward a solution:** `context_split` is a *structural diagnostic critic* (1 candidate total), not a large combinatorially searched pool; taxing it with the full multiplicity penalty of 12+ graph candidates under-powers detection on small confirmation sets.
- **Likely unlock:** Separate Kraft multiplicity accounting by structural tier (1 dedicated budget slot & 1-bit Kraft tax for the single KN regime-split diagnostic) + include multi-regime tasks in the source curriculum.
- **Smallest discriminating experiment:** Give `context_split` a dedicated tier-1 Kraft budget (`log2(2/alpha)` independent of graph-search `k_try`) and verify `0.0000` RMSE on `T11` across `b=1, 6, 12` while preserving `0/1` false discoveries on `T12` null noise.
