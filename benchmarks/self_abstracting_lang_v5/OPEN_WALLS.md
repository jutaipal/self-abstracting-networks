# Open Walls & Next Frontiers (`self-abstracting-lang-v5`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation.

---

### Wall 1 — Ionization-State, Formal-Charge & Electronic-Subgraph Primitives for Medicinal-Chemistry Drug Properties (`Lipophilicity logD`)
- **What fails:** While `LangV5_Crystal_Only` (pure symbolic APSP + ratio graph language) strongly outperforms the matched 2-layer MPNN on both Delaney ESOL (`R² = 0.794` vs `0.757`, `Cat = 9.02%` vs `11.72%`) and FreeSolv (`R² = 0.742` vs `0.431`, `Cat = 12.69%` vs `34.03%`), on ChEMBL Lipophilicity (`4,198` drug-like molecules, `2,408` Murcko scaffolds, experimental octanol/water $\log D$ at pH 7.4) pure neutral-atom Crystal saturates at `R² = 0.182` (`RMSE = 1.119`), and `LangV5_Crystal_Plus_MDL_Fluid` (`R² = 0.548`, `RMSE = 0.830`, `Cat = 13.00%`) slightly trails end-to-end `Pure_MPNN_GNN_Matched` (`R² = 0.576`, `RMSE = 0.805`, `Cat = 13.07%`).
- **Where it fails:** Drug-like medicinal chemistry compounds containing ionizable basic amines, carboxylic acids, sulfonamides, and complex heterocycles whose pH-7.4 distribution ($\log D$) is governed by protonation state ($pK_a$), formal charge, and 3-to-4-hop conjugated inductive/resonance patterns absent from neutral 6-channel local atom features.
- **Root cause:** The current molecular atom IR encodes only 6 neutral local channels (`mass`, `is_O/N`, `is_hal/S/P`, `is_aromatic`, `total_Hs`, `is_in_ring`) and 1–2-hop symbolic aggregations; it neither distinguishes acidic/basic nitrogen-oxygen local environments (e.g., carbonyl-bonded `O=C-OH` vs aliphatic amine vs amide) nor allows the Fluid MPNN to jointly fine-tune Crystal weights when residual variance dominates (`>75%`).
- **Plausible next test:** Add elementary local valence/hybridization/formal-charge atom channels (`formal_charge`, `hybridization_sp2_sp3`, `is_carbonyl_O`, `is_basic_N` — still strictly local atom/1-hop bond-order properties, zero tabular descriptors!) plus a **Jointly-Trained Crystal-Residual Bypass** (where Two-Part MDL chooses among `{Crystal_Only, Crystal + FrozenResidual_Fluid, Pure_Fluid_With_Crystal_Injection}` on `val_confirm`), and re-evaluate on Lipophilicity, BACE, and BBBP under Murcko splits.
- **Expected payoff:** Tests whether richer elementary chemical atom typing lifts symbolic Crystal coverage on pH-dependent drug properties and guarantees `Crystal + MDL Fluid` never underperforms end-to-end MPNN in large-N high-complexity regimes.

---

### Wall 2 — True Grammar-Synthesized Multi-Register Continuous `FIXPOINT` Discovery (`k >= 2` Coupled Nonlinear PDEs)
- **What fails:** `certified_fixpoint_v5.py` achieves `100.0%` solve (`0.033` NRMSE) and `100.0%` unstable-AST pruning via GPU Jacobian JVP power iteration (`||J_F||_2 < 0.985`), but currently searches over a pre-enumerated 1-register continuous loop grammar (`dirichlet_pin`, `damped_linear`, `nonlinear_tanh`, `nonlinear_quad`) rather than recursively evolving arbitrary `k`-register nonlinear loop bodies `(u_t, v_t)` from elementary AST mutations (e.g., coupled Gray–Scott or FitzHugh–Nagumo nonlinear oscillators).
- **Where it fails:** Coupled multi-field nonlinear PDEs where steady states depend on cross-register products (`u * v^2`) or spatially varying graph edge conductances (`W_NBR_SUM(u)`).
- **Root cause:** Extending GPU JVP power iteration from 1-register (`V`) to `k`-register (`k*V`) coupled tangent vectors is straightforward, but naive unconstrained AST mutation over `k >= 2` registers explodes combinatorially unless guided by residual-gradient saliency on the unrolled fixed point.
- **Plausible next test:** Implement implicit-differentiation / adjoint-gradient AST mutation search for 2-register coupled nonlinear `FIXPOINT(body_u, body_v)` gated by block-Jacobian JVP power iteration (`||J_{F_u, F_v}||_2 < 0.985`) on GPU.
- **Expected payoff:** Unifies continuous 1-register and multi-register nonlinear loop discovery into a single contractivity-certified compiler without fixed candidate enumerations.

---

### Wall 3 — Low-Sample Routing Regret in Rare Sub-Domains of Heterogeneous Lifelong Online Streams
- **What fails:** In the 60-task heterogeneous polymorphic stream (`Wall 3`), `PolymorphicOnlineLangV5` achieves `0.0%` false discovery rate across all three null types (`0/36`), `100.0%` on real molecular tasks, `86.7%` on unweighted node tasks, and outperforms `Static_Uniform_Router` by `+11.1 percentage points` on `node_weighted_pde` (`51.1%` vs `40.0%`) with `F_setup = 0`, yet leaves ~49% of `node_weighted_pde` episodes unsolved when `node_weighted_pde` appears only 15 times per 60-task stream.
- **Where it fails:** Early-to-mid stream episodes in sub-domains with high arm heterogeneity (e.g., `Weighted_BellmanFord` requires `WEIGHTED_FIXPOINT_V4` while `Dirichlet_Harmonic` requires `CERTIFIED_AST_FIXPOINT_V5`) where a 10-dimensional LinUCB model has only ~5 pulls per arm.
- **Root cause:** `10-dim` context vectors over-parameterize a 15-episode sub-domain relative to low-dimensional structural signatures (`has_weights`, `has_pin_mask`, `homophily`), slowing early arm specialization.
- **Plausible next test:** Replace flat 10-dim LinUCB with a low-rank / L2-shrunk 4-dim structural signature + warm cross-arm capability sharing (e.g., escalating cheap-to-certified arms within the same episode when `val_confirm` R² < 0.25 under a unified anytime budget).
- **Expected payoff:** Raises rare-subdomain online solve rates from `~51%` toward `>90%` while preserving `F_setup = 0` and `0.0%` anytime Kraft-MDL null FD.
