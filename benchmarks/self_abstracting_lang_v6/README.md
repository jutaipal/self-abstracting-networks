# Self-Abstracting Graph Language v6 (`self-abstracting-lang-v6`)

Built directly on `self-abstracting-lang-v5@0b4b35ca`, `self-abstracting-lang-v6` addresses all three open walls documented in `self-abstracting-lang-v5/OPEN_WALLS.md`:

1. **Wall 1 — 12-Channel Local Electronic/Ionization Molecular IR + 3-Way Total-MDL Selector (`mol_lang_v6.py`, 5,968 Real Molecules, 100% Fair 12-Ch Comparison, 0.0% Null FD):**
   - Strictly raw SMILES graphs (ZERO tabular descriptors!) upgraded from 6 neutral channels to 12 local electronic/hybridization/ionization channels (`sp3_C`, `basic_amine_N`, `acidic/carbonyl_O`, `protic_H_donor`, `S/P`, `|formal_charge|`) + GPU APSP topological distances. `Pure_MPNN_GNN_12ch_Matched` receives the exact same 12 local inputs.
   - **ChEMBL Lipophilicity (4,198 drugs, 2,408 Murcko scaffolds, pH 7.4 $\log D$):**
     - Pure symbolic Crystal jumps **2.52× in $R^2$** (`0.1824 → 0.4595`, RMSE `1.1190 → 0.9072`, Cat `28.50% → 17.97%`), autonomously discovering `-COOH` (`LOG1P_ABS(SUM(MUL(x8, x9)))`) and protonated basic-amine density (`DIV_SAFE(SUM(MUL(x7, x9)), SUM(x0)+1)`).
     - **`LangV6_3Way_MDL_Hybrid`** beats matched 12-ch Pure MPNN on **every metric** (`MAE 0.5752 vs 0.5858`, `RMSE 0.7439 vs 0.7480`, `R² 0.6374 vs 0.6342`, `ρ 0.7856 vs 0.7805`, **`Cat 9.85% vs 11.07%`**).
   - **Delaney ESOL (1,128 mols, 277 Murcko scaffolds):** **`LangV6_3Way_MDL_Hybrid`** beats matched 12-ch Pure MPNN across every metric (`RMSE 0.8331 vs 0.9263`, `R² 0.8256 vs 0.7872`, `ρ 0.9034 vs 0.8681`, `Cat 7.21% vs 9.92%`).
   - **FreeSolv / SAMPL (642 mols, 69 Murcko scaffolds):** 12-ch Pure MPNN overfits severely (`R² 0.1797`, `Cat 42.09%`), while `LangV6_Crystal_12ch_Only` reaches **`R² 0.7525`** (`Cat 11.94%`) and **`LangV6_3Way_MDL_Hybrid`** achieves **`RMSE 1.4330`, `R² 0.7583`, `ρ 0.8508`, `Cat 11.34%`** (selecting `Crystal_Only` 4/5 times).
   - **Shuffled-Label Real-Molecule Null FD:** **`0.0%` (`0/15`)** across all 3 datasets.

2. **Wall 2 — Block-Jacobian Certified 2-Register Nonlinear AST `FIXPOINT(body_u, body_v)` Synthesis (`multi_reg_fixpoint_v6.py`):**
   - Geometric-mean Block-JVP spectral-radius estimator over `[v_u; v_v] ∈ R^(2V)` certifies non-normal 2-register nonlinear PDEs while pruning **100.0%** of unstable/oscillatory/cubic-blowup distractors before unrolling.
   - Raises size-shifted (16 → 34 nodes) solve rate on Gray–Scott cubic (`u·v²`), FitzHugh–Nagumo (`TANH(u) - v`), and edge-weighted coupled PDEs from **50.0% → 100.0%** (mean non-null NRMSE **0.618 → 0.058**, **0.0%** null FD).

3. **Wall 3 — Low-Rank 4-Dim Signature + Kraft-Penalized Anytime Escalation in Polymorphic Online Streams (`polymorphic_online_v6.py`, `F_setup = 0`):**
   - Compresses rare-subdomain context to 4-dim + adds within-episode escalation with exact `+log2(2)` Kraft multiplicity bit.
   - Lifts rare weighted/PDE online solve from **40.0%** (static) / **51.1%** (V5) → **73.3%**, overall 3×60-task heterogeneous solve from **78.3% / 81.1% → 86.7%** (peaking at **94.5%** in R4), with **0.0% FD (0/36)** across all three null types!

## Quick Replay
```bash
bash benchmarks/self_abstracting_lang_v6/replay.sh
```
