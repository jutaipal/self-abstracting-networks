# Open Walls & Next Frontiers (`self-abstracting-lang-v6`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation.

---

### Wall 1 — Differentiable Continuous Parameter Refinement Inside Block-Jacobian Certified Multi-Register `FIXPOINT`
- **What fails:** `multi_reg_fixpoint_v6.py` achieves `100.0%` solve (`0.058` mean NRMSE, `100%` unstable distractor pruning, `0.0%` null FD) on Gray–Scott cubic (`0.109`), FitzHugh–Nagumo (`0.033`), and weighted coupled PDEs (`0.033`), but relies on discrete reaction-coefficient candidates inside its Round-2 AST mutation grammar rather than optimizing continuous coupling/reaction rates via gradient descent on `train`.
- **Where it fails:** Coupled nonlinear graph PDEs whose true reaction or diffusion parameters lie far off the discrete mutation grid (e.g., arbitrary continuous rates `c_react in [0.05, 0.80]`), causing residual mismatch (`~0.10` NRMSE) even when the exact symbolic AST topology is identified.
- **Root cause:** Discrete AST mutation finds symbolic structure cleanly, whereas continuous scalar parameters inside recurrent graph fixed points require implicit differentiation (or truncated unrolled backprop on `train`) paired with a barrier constraint keeping the Block-JVP spectral radius `rho(J) < 0.985` during optimization.
- **Plausible next test:** Add a 20-step GPU projected-Adam continuous parameter refiner (`theta_rxn`) inside `synthesize_coupled_ast_fixpoint_gpu` with a live Block-JVP spectral-radius projection (`rho < 0.985`) and test on off-grid continuous Gray–Scott and FitzHugh–Nagumo rates.
- **Expected payoff:** Recovers arbitrary off-grid continuous multi-register nonlinear PDEs down to the observational noise floor while preserving exact contractivity certification.

---

### Wall 2 — Real-World Scientific Graph Classification (BACE, BBBP, ClinTox) & 3D / Protein-Contact Graphs
- **What fails:** All real-world scientific graph validations in LangV4–LangV6 (`5,968` molecules across ESOL, FreeSolv, Lipophilicity) have focused on continuous regression endpoints (`logS`, `ΔG_hyd`, `logD`) on 2D covalent graphs. Real scientific graph classification (imbalanced binary medicinal chemistry endpoints like BACE-1 inhibition or BBBP permeability) and larger 3D spatial protein-contact graphs (`V = 100–300` residues) remain untested.
- **Where it fails:** Binary classification requires Bernoulli/logistic NLL Kraft-MDL (`-sum(y log p + (1-y) log(1-p))`) and class-balanced AUROC/AUPRC + Brier/ECE calibration instead of Gaussian MSE NLL; larger protein graphs require sparse edge-list message passing (`edge_index`) instead of dense `(B, V, V)` adjacency tensors.
- **Root cause:** Current `WeightedGraphSplit` uses dense padded `(Ng, V, V)` tensors (ideal for `V <= 80` small molecules, quadratic memory for `V >= 250` proteins) and Gaussian residual NLL inside `discover_molecular_crystal_lang_v6`.
- **Plausible next test:** Implement Logistic/Bernoulli Kraft-MDL Crystal discovery + 3-Way MDL Hybrid on MoleculeNet BACE (`1,513` mols) and BBBP (`2,039` mols) under Murcko scaffold splits (evaluating AUROC, AUPRC, Brier, and shuffled-label Null FD), plus sparse CSR/edge-index GPU ops for `V = 200+` graphs.
- **Expected payoff:** Extends the self-abstracting graph language cleanly to binary scientific discovery and macromolecular graph scales.

---

### Wall 3 — Cross-Episode Library Promotion & Adaptive Arm Pruning in Polymorphic Online Streams
- **What fails:** `PolymorphicOnlineLangV6` raised rare weighted/PDE online solve rate from `40.0%` (static) / `51.1%` (V5) to `73.3%` and overall 60-task solve to `86.7%` (`0.0%` FD across all 36 nulls, `F_setup = 0`), yet still left `26.7%` of weighted/PDE episodes unsolved because `n_tries` was capped at 2 (`FAST_NODE_BEAM` could consume pull 1 and escalate to the wrong specialized arm on pull 2) and discovered symbolic expressions were not promoted into a persistent cross-episode library across domains.
- **Where it fails:** Early-stream episodes where a low-power fallback arm (`FAST_NODE_BEAM`) hasn't yet been pruned on weighted/pinned contexts, or repeated tasks from related chemical/PDE families that currently rediscover primitives from scratch each episode.
- **Root cause:** Escalation was capped at `n_tries <= 2` and cross-episode symbolic macro-promotion is not yet wired across polymorphic domains.
- **Plausible next test:** Enable adaptive dominated-arm elimination + `n_tries <= 3` cascade (`+log2(3)` Kraft bits) + persistent reversible macro-promotion across episodes inside `PolymorphicOnlineLangV7`, tracking both solve rate (`>92%`) and cumulative GPU compute savings over 100-task streams.
- **Expected payoff:** Closes the remaining rare-subdomain regret gap while turning multi-episode polymorphic streams into true lifelong library accumulation with `F_setup = 0` and `0.0%` FD.
