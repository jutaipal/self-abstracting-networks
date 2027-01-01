# Open Walls & Next Frontiers (`self-abstracting-lang-v4`)

Every unresolved wall below is recorded in standard 5-field format for independent evaluation.

---

### Wall 1 — Variable-Length / Unbounded Multi-Channel Continuous PDE Discovery (`k > 2` Fields & Non-Linear Reaction Terms)
- **What fails:** `COUPLED_PDE_LOOP` currently solves linear 2-register screened reaction-diffusion equilibria `(u_t, v_t)` with a fixed screening factor `gamma = 0.80` and discrete coupling grid `beta in {0.30, 0.55, 0.80}` on a single source channel. Nonlinear coupled PDEs (e.g., Gray–Scott / FitzHugh–Nagumo reaction terms `u*v^2`, `u^3`) or 3+ coupled fields cannot yet be synthesized automatically from elementary AST bodies inside `FIXPOINT`.
- **Where it fails:** Any graph PDE whose steady state depends on cubic/quadratic cross-register feedback or unscreened zero-mode boundary conditions (Dirichlet boundary pinning rather than uniform screening).
- **Root cause:** Generalizing `FIXPOINT` from fixed template families (`monotone_bool`, `damped_linear`, `min_plus_relax`, `weighted_min_plus`, `coupled_2reg_pde`) to arbitrary compiler-synthesized continuous multi-register transition bodies requires automatic contraction-certificate verification (spectral radius / Lipschitz bound checking on GPU) so unstable candidate loops are pruned before diverging.
- **Plausible next test:** Synthesize arbitrary 1- and 2-register continuous loop bodies via AST beam search gated by a fast power-iteration Jacobian norm check (`||J_F||_2 < 0.98`) on GPU, testing recovery of Dirichlet harmonic interpolation and nonlinear Fisher–KPP steady states.
- **Expected payoff:** Replaces the last remaining template-dispatched iterative loop families with a single unified, contractivity-certified `FIXPOINT(body_ast)` compiler primitive.

---

### Wall 2 — Non-Additive / Higher-Order Ring-Topology & Stereochemical Motifs in Real Molecular Graphs
- **What fails:** On Delaney ESOL (1,128 real molecules, 277 Bemis–Murcko scaffolds), `LangV4_Crystal_Only` achieves `RMSE = 1.011`, `R² = 0.750`, `Spearman = 0.878` in `58.5 ms` (beating the matched 2-layer MPNN's `RMSE = 1.027`, `R² = 0.733`, `Spearman = 0.844`), yet exhibits a slightly higher catastrophic outlier rate (`13.64%` vs `12.06%` for Pure MPNN) and trails `LangV4_Crystal_Plus_MDL_Fluid` (`RMSE = 0.934`, `R² = 0.787`, `Cat = 11.84%`). Additionally, on 2 of 5 scaffold splits (Seeds 42 and 44), the conservative Two-Part MDL gate declined the Fluid MPNN residual (`fluid_accepted = False`), leaving residual nonlinear variance untapped on those two splits.
- **Where it fails:** Large polycyclic/steroid/pesticide scaffolds (e.g., Dieldrin, Estradiol, PCBs) where solubility depends nonlinearly on fused-ring surface area, intramolecular hydrogen bonding, and exact cycle sizes (`5-` vs `6-` vs `7-`membered rings) that 2-hop local message passing cannot distinguish.
- **Root cause:** Current molecular IR uses only 6 local atom channels + 1- and 2-hop `NBR_*`/`W_NBR_SUM` ops and linear ridge combination of pooled molecule terms (`SUM`/`MEAN`/`MAX`), without explicit cycle-basis / shortest-path-distance features or nonlinear outer ratios (e.g. `SUM(polar) / SUM(mass)`).
- **Plausible next test:** Add `DIV_SAFE` ratio compositions on pooled graph reductions plus exact ring-size / shortest-path-distance matrix ops (`FIXPOINT_WEIGHTED_MINPLUS` all-pairs molecular topological distance!) and evaluate on additional MoleculeNet endpoints (FreeSolv, Lipophilicity, BACE) under strict Bemis–Murcko scaffold splits.
- **Expected payoff:** Tests whether closing the Crystal-to-Fluid gap via discovered topological distance & ratio primitives improves interpretability and outlier safety across diverse real chemistry datasets without precomputed RDKit descriptors.

---

### Wall 3 — Multi-Domain Lifelong Online Transfer Across Heterogeneously Typed Graphs (Node-Level + Weighted + Molecular Graph-Level Streams)
- **What fails:** `LifelongOnlineLangV4` currently operates within a homogeneous node-level unweighted task stream (`M1..M8`), while Frontiers 1/3 (weighted & coupled-PDE node graphs) and Frontier 4 (graph-level molecular solubility) run through dedicated entry points. A single lifelong online agent has not yet been evaluated on a mixed stream combining unweighted node tasks, positive-weight routing tasks, and variable-size real molecular graph-level regression tasks.
- **Where it fails:** Context-vector construction (`x_ctx`) in `LifelongOnlineLangV4` assumes uniform fixed-size node-level targets `y: (Ng, V)` rather than polymorphism across node-level `(Ng, V)` and graph-level `(Ng,)` targets with optional edge weights `W`.
- **Root cause:** Task polymorphism requires a unified typed graph-task descriptor (`target_granularity in {node, graph}`, `has_edge_weights`, `has_variable_size_mask`) and dialect-scoped arm availability inside the online bandit.
- **Plausible next test:** Build a 60-task heterogeneous lifelong stream interleaving node-level `M1..M8`, weighted Bellman–Ford, coupled 2-reg PDE, and real molecular graph-level tasks under a single `F_setup = 0` anytime Kraft-MDL agent.
- **Expected payoff:** Demonstrates a single domain-polymorphic self-abstracting graph language operating end-to-end across synthetic algorithmic, PDE, and real scientific graph tasks with zero manual routing.
