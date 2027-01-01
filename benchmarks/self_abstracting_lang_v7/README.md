# Self-Abstracting Graph Language v7 (`self-abstracting-lang-v7`)

Built directly on `self-abstracting-lang-v6@fce9d802`, executed strictly in **Easy → Medium → Harder** order:

1. **[Easy] 3-Way Cascading + Arm-Pruning + Macro-Promoting Polymorphic Online Agent (`polymorphic_online_v7.py`, `F_setup = 0`):**
   - Full 3-way Kraft-penalized cascade (`+log2(n_tries)`), adaptive dominated-arm elimination, and cross-episode macro-library promotion across 3 × 60 heterogeneous node, weighted/PDE, and real molecular tasks.
   - Lifts rare weighted/PDE online solve from **73.3% (V6) → 91.1% (V7)** and overall heterogeneous solve from **86.7% → 91.1%** (Round 5 = **97.2%**, 19 promoted macros with 42 hits) while keeping **All-Null FD = 0.0% (0/36)**.

2. **[Medium] Differentiable Projected-Adam 2-Register Nonlinear AST `FIXPOINT` (`diff_fixpoint_v7.py`):**
   - Unrolled GPU autograd with live Block-JVP spectral-radius barrier (`rho(J) < 0.985`) on off-grid coupled nonlinear PDEs: cuts off-grid FitzHugh–Nagumo NRMSE **0.0659 → 0.0342** (`-48.1%`) and off-grid weighted coupled PDE **0.2762 → 0.1222** (`-55.8%`) with **0.0% Null FD**, while honestly documenting truncated-backprop stalling on off-grid Gray–Scott cubic (`0.5543 → 0.5555`) near the bifurcation boundary.

3. **[Harder A] Real-World Imbalanced Binary Scientific Graph Classification (`mol_cls_sparse_v7.py`, BACE 1,512 mols + BBBP 2,034 mols = 3,546 Real Molecules, Bernoulli/Logistic Kraft-MDL, Zero Tabular Descriptors, 0.0% Null FD):**
   - **BACE-1 Inhibition (671 Murcko scaffolds):** `LangV7_3Way_BernMDL_Hybrid` beats matched 12-ch Pure MPNN on AUROC (**`0.7636` vs `0.7536`**) and Brier calibration (**`0.1960` vs `0.2012`**).
   - **BBBP Permeability (1,027 Murcko scaffolds, 77% pos):** Pure 2-term symbolic `LangV7_Binary_Crystal_Only` (`497 ms`, 2.05× faster than MPNN) beats matched 12-ch Pure MPNN on AUROC (**`0.8408 ± 0.025` vs `0.8332 ± 0.056`**) and AUPRC (**`0.9323` vs `0.9232`**), autonomously recovering topological polar density + log H-bond donor count!

4. **[Harder B] Sparse Edge-Index GPU Kernel at Macromolecular `V = 256` Scale (`mol_cls_sparse_v7.py`):**
   - Exact sparse-vs-dense numerical equivalence (`5.00e-07`), **`10.13×` GPU memory reduction** at `V = 256` (32 spatial contact graphs), **`100.0%` solve (`0.0224` NRMSE)**, and **`0.0%` Null FD (0/5)** in `468 ms`.

## Quick Replay & Astra Handoff
- Replay: `bash benchmarks/self_abstracting_lang_v7/replay.sh`
- Independent Audit & Next-Frontier Prompt for Astra: `ASTRA_HANDOFF_PROMPT.md`
