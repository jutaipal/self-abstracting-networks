# Learning the Graph-Writing Rules Themselves

**Branch:** `learn-graph-writing-rules` (descended from `generative-graph-writer@3b4c2262`)  
**Companion human-readable brief:** [SAN_Graph_Writing_Rules_Report.pdf](SAN_Graph_Writing_Rules_Report.pdf)  
**Machine-readable scoreboard:** [LEADERBOARD.tsv](LEADERBOARD.tsv) · **Open walls & handoff:** [OPEN_WALLS.md](OPEN_WALLS.md)

## 1. Scientific Objective & Levels of Achievement

Starting strictly from elementary single-hop graph operations (**no BFS, no connected-component primitive, no closure operator, and no hand-crafted Go query list**), we test whether SAN can learn to construct parameterized computational graphs (with trainable parameters on a leash), compress repeated computational subgraphs into certified recursive rules, preserve competing explanations, actively synthesize informative probe graphs, and transfer learned graph-writing procedures across unfamiliar graph sizes, topologies, and problem families.

We strictly separate three levels of achievement:
1. **Level 1 (Selecting supplied graph primitives):** Hand-coded BFS/component features (as in `san-primitives-lens-compose`, commit `019edf7c`) fed to Ridge/SAN. Reported explicitly as a ceiling/diagnostic, *not* autonomous discovery.
2. **Level 2 (Discovering new compositions & reusable subgraphs from scratch):** Discovering multi-hop expansions from atomic single-hop operations, detecting isomorphic repetition in the constructed DAG, compressing into a reusable `MacroDef`, certifying Knaster–Tarski or Banach fixed-point admissibility, preserving observationally tied rivals, and synthesizing active disambiguating queries.
3. **Level 3 (Transferring learned graph-writing rules to unfamiliar problems):** Consolidating discovered subgraphs (`MacroLibrary`) and learning a sparse meta-policy via pinned Layer Cake (`autoseed_graph/layer_cake.py`, `sha256: 8324b1312192...`) plus Red Plenty Kantorovich online prior mixing ($\alpha^* = V/(V+B)$), freezing them, and testing transfer across 14 held-out tasks spanning larger sizes, unfamiliar topologies, counterexamples where recursion is wrong, noisy continuous equilibria, regime switches, null noise, and hard walls.

---

## 2. What Was Supplied vs. What Was Genuinely Learned

### Strictly Supplied (Domain-Independent Substrate)
- **Graph IR (`graph_ir.py`):** Sparse CSR graph batching over arbitrary sizes/topologies; atomic leaves (`seed`, `ones`, `eq_seed`, `neq_seed`, `eq_state(c)`, `node_feat(j)`); single-hop local propagation (`nbr_any`, `nbr_sum`, `nbr_mean`, `nbr_max`); local elementwise ops (`mul`, `or`, `and_not`, `not`, `sub`, `damp_mix(src, prop; gamma)` with leashed continuous $\gamma \in [0.02, 0.96]$); scalar reductions (`sum`, `mean`, `max`, `at_seed`); and L2-leashed linear readout heads.
- **Generic Self-Abstraction & Verification Machinery:** Syntactic DAG repetition detector (`detect_repeated_endomorphisms`), Plotkin anti-unification (`anti_unify`), Knaster–Tarski / Banach convergence certification (`certify_fixpoint_admissibility`), scale-invariant orthogonal swap alignment (`dv = b_new - proj_{b_old}(b_new)`), Kraft–MDL confirmation gating on untouched `val_confirm`, lazy-PyTorch `GraphNeuralPioneer` residual critic (strictly on `val_screen`), generic evolutionary graph query synthesizer (`active_query.py`), pinned Layer Cake, and Red Plenty Kantorovich mixing (`meta_policy.py`).

### Strictly Withheld from Discovery Arms
- Zero BFS, zero connected-component flood-fill, zero `closure` primitive, zero `walk_boundary_state_0`, zero hand-coded horizontal-line Go query pool, and zero task/family names.

### Genuinely Learned from Scratch on Source Curriculum (6 train + 3 dev tasks, $N \le 25$)
1. **3-Macro Reusable Subgraph Library (`L_lib = 44.0 bits`):**
   - `M1($0, $1) = or($0, mul(nbr_any($0), $1))` — certified **Knaster–Tarski lattice** (`fixpoint=True`, 9 source uses).
   - `M2($0, $1) = damp_mix($1, nbr_mean($0); gamma)` — certified **Banach contraction** (`fixpoint=True`, recovered leashed $\hat{\gamma} = 0.5991$ vs. true $0.6000$ under $\sigma = 0.02$ noise).
   - `M3($0) = nbr_mean($0)` — certified **Banach contraction** (`fixpoint=True`, 7 source uses).
   - Meanwhile, on `T9_er25_3step_walk`, SAN detected repeated `nbr_sum($0)` and **mathematically certified recursion INADMISSIBLE** (`mode='none'`).
2. **Sparse Layer Cake Meta-Policy (3 terms; 0 terms on within-step permuted null control):**
   - `corr_sq: +0.3396`, `hop_depth_norm: +0.1389`, `is_swap_upgrade: -0.2750`.
   - Permuted null control (`permute_tasks=True`): `{}` (0 terms selected).
3. **Strict Two-Part MDL Compression:**
   - Source curriculum (9 tasks): `368.0` atomic bits $\to$ `44.0` (library) + `219.5` (programs) = `263.5` bits (**1.40× compression**).
   - Held-out transfer suite (14 tasks): `572.0` atomic bits $\to$ `44.0` (library) + `310.9` (programs) = `354.9` bits (**1.61× compression**).

---

## 3. Initial Discriminating Test: Go 5A Liberties & Capped-2 Counterexample

Using the exact pinned Go 5A split from commit `019edf7c` (1,800 train / 900 val / 900 ID on $k \le 3$ stones; 900 OOD on 4–18 stone snakes; plus 300 unseen 7×7 and 300 unseen 9×9 free-seed boards):

| Arm (Go 5A True Liberties) | Evals | Ambig / Rivals | Rec? | 5×5 OOD RMSE (Wrong/900) | 7×7 Free RMSE | 9×9 Free RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `SAN L2 + Active Q=1 (free seed)` | 20 | Yes (4) -> 1 | Yes | **0.00000 (0/900)** | **0.00000** | **0.00000** |
| `SAN L2 + Active Q=1 (center only)` | 20 | Yes (4) -> 2* | Yes | **0.00000 (0/900)** | 0.00000* | 0.00000* |
| `SAN L2 Passive (No Query)` | 20 | Yes (4) | No | 0.99107 (420/900) | 2.42418 | 3.32014 |
| `Greedy Atomic (no compress/rec)` | 20 | No | No | 0.99107 (420/900) | 2.42418 | 3.32014 |
| `BFS Grammar (matched budget)` | 10 | No | No | 2.30847 (900/900) | 2.92918 | 3.75821 |
| `MPNN GNN (3-layer, PyTorch)` | 120 ep | n/a | n/a | 1.22043 (900/900) | 4.35645 | 9.49315 |
| `MPNN GNN (6-layer, PyTorch)` | 120 ep | n/a | n/a | 1.12045 (899/900) | 5.23267 | 11.85357 |

*\*Under center-seed-only queries, SAN synthesized a 7-stone center snake (`seed=12`) separating bounded (5.0) vs. recursive (8.0), honestly leaving `2/4` survivors (`Fix[M1]` and `Fix[M1]*deg/4`) because seed degree is constant on center-only boards. Under free-seed queries, SAN synthesized a 5-stone boundary snake (`seed=3`, degree 3) predicting `{6.0, 10.0, 4.5, 7.5}` and separating all 4 in 1 query.*

On the **Go-Capped-2 Counterexample** (identical $k \le 3$ training boards, true target = exact 2-hop capped boundary where recursion is **wrong**):
- **`SAN L2 + Active Q=1 (free seed)`** synthesized the exact same `seed=3` 5-stone query, observed oracle `6.0`, **falsified recursion**, and achieved **0.00000 RMSE (0/900 wrong)** on 5×5 OOD, 7×7, and 9×9!
- **`Always-Closure`** failed catastrophically: **0.99107 RMSE (420/900 wrong)** on 5×5 OOD, **2.424** on 7×7, **3.320** on 9×9.

---

## 4. Held-Out Level-3 Transfer Across 14 Unfamiliar Tasks

Summary across core structural/continuous transfer tasks `T1–T10` (sizes 7×7/9×9, Barabási–Albert scale-free, Watts–Strogatz small-world, random trees with novel attribute composition, 6-neighbor hex lattice, 3 recursion-wrong counterexamples, and unseen-damping noisy PPR $\gamma=0.72$), plus `T11` (regime switch), `T12` (pure noise null), `T13` ($\mathbb{Z}_2$ parity wall), and `T14` (real Delaney ESOL molecules):

| Arm | Solved T1–T10 (`b1 / b6 / b12`) | Mean Evals (`b1 / b6 / b12`) | Mean OOD RMSE T1–T10 (`b1 / b6 / b12`) | Null FD (`T12`) | `T11` Regime | `T13` Parity | `T14` ESOL |
|---|---|---|---|---:|---:|---:|---:|
| **`L3_MacrosOnly_Active`** | **9 / 10 / 10** | **1.3 / 7.8 / 15.6** | **0.0206 / 0.0002 / 0.0002** | **0** | 3.83 / 4.61 / 4.61 | 2.82 | 2.86 / 2.22 / 2.22 |
| **`L3_Full_Active`** | **9 / 10 / 10** | **1.3 / 7.8 / 15.6** | 7.7714 / **0.0002 / 0.0002** | **0** | **0.00** / 4.61 / 4.61 | 2.82 | 1.77 / 2.22 / 2.22 |
| `L3_Permuted_Active` | 9 / 10 / 10 | 1.3 / 7.8 / 15.6 | 0.0206 / 0.0002 / 0.0002 | 0 | 3.83 / 4.61 / 4.61 | 2.82 | 2.86 / 2.22 / 2.22 |
| `L3_Full_NoQuery` | 8 / 9 / 9 | 1.3 / 7.8 / 15.6 | 8.4898 / 0.7187 / 0.7187 | 0 | 0.00 / 4.61 / 4.61 | 2.82 | 1.77 / 2.22 / 2.22 |
| `L3_Full_RandomQuery` | 6 / 7 / 7 | 1.3 / 7.8 / 15.6 | 9.2396 / 1.4685 / 1.4685 | 0 | 0.00 / 4.61 / 4.61 | 2.82 | 1.77 / 2.22 / 2.22 |
| `L2_Scratch_Active` | 7 / 8 / 8 | 2.0 / 12.0 / 26.4 | 1.7134 / 0.8456 / 0.8636 | 0 | 3.83 / **0.00** / 3.83 | 2.82 | 2.23 / **1.66** / 1.71 |
| `Greedy_Atomic` | 2 / 3 / 3 | 2.0 / 12.0 / 26.4 | 4.9315 / 4.0637 / 4.0817 | 0 | 3.83 / 1.11 / 3.83 | 2.82 | 2.23 / 1.66 / 1.71 |
| `BFS_Grammar` | 0 / 0 / 0 | 1.0 / 7.2 / 13.2 | 16.37 / 16.14 / 13.34 | 0 | 3.83 / 3.83 / 3.83 | 4.51 | 2.48 / 2.52 / 2.52 |
| `Always_Depth2` (`b12`) | — / — / 3 | — / — / 16.0 | — / — / 4.0637 | — | 1.11 | 2.82 | 2.42 |
| `Always_Closure` (`b12`) | — / — / 9 | — / — / 10.4 | — / — / 0.7187 | — | 4.61 | 2.82 | 2.22 |
| `L1_Ceiling_BFS` (Ridge) | — / — / 1* | n/a | — / — / 10.0809 | — | 3.78 | **1.93** | 1.78 |
| `MPNN_GNN_3L` / `6L` | — / — / 0 | 100 ep | — / — / 7.81 / 7.76 | — | 1.64 / 1.73 | 4.10 / 4.31 | **1.68 / 1.67** |

### Key Mechanistic Findings (Including Negative Results)
1. **What transferred decisively (Level 3):** The **self-abstracted `MacroLibrary` + certified `FixPoint` grammar** cut search refits by 35–41% and unlocked tasks that scratch `L2` failed at every budget: hub-dominated scale-free BA percolation (`T3`: `0.0000` vs. `8.25` for L2 and `12.89` for GNN3) and unseen-damping noisy Watts–Strogatz PPR (`T10`: `0.0024` RMSE recovering $\hat{\gamma}=0.7198$ vs. `0.386` for L2 and `1.44` for GNN3). At `b=1` refit/round, `L3_MacrosOnly` solved **9/10 tasks in 1.3 refits**!
2. **What did NOT beat analytical alignment (Honest Negative Ablation):** Once reusable macros compress multi-hop operators into single steps, linear Layer Cake reweighting of edit descriptors (`L3_Full`) did **not** beat analytical scale-invariant orthogonal partial correlation (`L3_MacrosOnly`), and even caused negative transfer at `b=1..3` on `T9` (`7.77` vs. `0.0206`) until Red Plenty Kantorovich mixing ($\alpha^* \to 0.00\text{–}0.18$) attenuated the prior at $b \ge 6$.
3. **Active vs. Random Queries (10 Seeds):** Active synthesis achieved **100% recursion accuracy (0.0000 RMSE)** on `T1`, `T3`, and `T7`, vs. **0%** random accuracy on `T1` (7×7 Go), **70%** on `T3` (BA hubs), and **0%** passive NoQuery accuracy on `T7` (BA 2-hop).
4. **Collinear Level-1 Ceiling Paradox:** Even supplying exact BFS closure alongside 2-hop BFS features to RidgeCV fails on OOD (`RMSE 3.18–5.52`) because the two are 100% collinear on $k \le 3$ training boards—confirming that supplied primitives do not solve identifiability without active disambiguation.
5. **Retained Walls (`OPEN_WALLS.md`):** (i) `T13` even-hop $\mathbb{Z}_2$ parity (`2.82` RMSE: monotone Tarski `or` cannot oscillate mod 2); (ii) `T14` real Delaney ESOL molecules (`MPNN_GNN_6L = 1.67` and `L2_Scratch = 1.66` beat `L3_Full = 2.22`, showing negative transfer from continuous fixed-point over-extrapolation on large OOD molecules); (iii) `T11` regime-switch sensitivity to Kraft threshold on small `n_cf=50` confirmation splits.

---

## 5. Mathematical Formalisation

- **Fixed-Point Admissibility Theorem:** An endomorphism $F: \mathbb{R}^{|V|} \to \mathbb{R}^{|V|}$ extracted from repeated subgraphs $F^{(k)}(h_0)$ is certified admissible for `FixPoint` iff either:
  1. *Knaster–Tarski Lattice:* $h_0 \in [0,1]^{|V|}$ and $F(h) \in [h, \mathbf{1}]$ (monotone inflationary on bounded finite lattice $\implies$ exact convergence in $\le |V|$ steps), or
  2. *Banach Contraction:* empirical step-difference contraction $\sup_{t} \|\Delta h_{t+1}\|_\infty / \|\Delta h_t\|_\infty < 0.97$ with bounded norm (e.g., $F(h) = (1-\gamma)e_0 + \gamma D^{-1}A h$ with leashed $\gamma \in (0, 0.96)$ $\implies$ geometric convergence to $(I - \gamma D^{-1}A)^{-1}(1-\gamma)e_0$).
- **Scale-Invariant Swap Alignment:** Replacing branch $b_{\text{old}}$ with $b_{\text{new}}$ yields residual correlation maximized along the orthogonal projection $\tilde{v} = b_{\text{new}} - \frac{\langle b_{\text{new}}, b_{\text{old}}\rangle}{\|b_{\text{old}}\|^2} b_{\text{old}}$, removing scale-mismatch penalties when upgrading across hop depths.

---

## 6. Reproduction

```bash
bash benchmarks/graph_rule_learner/replay.sh
```

Verified on 2026-12-31 (32-core x86-64 Linux, 156 GiB RAM, NVIDIA RTX 3060, Python 3.12, NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.8.0+cu128, RDKit 2026.09.3). All 7 invariant unit tests pass in <2 s; full Go pilot + 14-task 3-budget benchmark + 10-seed query evaluation completes in ~4 minutes.
