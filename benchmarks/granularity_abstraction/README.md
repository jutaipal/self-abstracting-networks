# Learning the Granularity of Abstraction Across Dark Intermediates

**Branch:** `learn-abstraction-granularity` (descended from `learn-graph-writing-rules@9cdeaa3f`)  
**Human-readable 4-page brief:** [SAN_Granularity_Abstraction_Report.pdf](SAN_Granularity_Abstraction_Report.pdf)  
**Scoreboard:** [LEADERBOARD.tsv](LEADERBOARD.tsv) · **Open walls:** [OPEN_WALLS.md](OPEN_WALLS.md)

**Research direction.** [Graph writing as programming in a learned language](GRAPH_PROGRAM_SYNTHESIS.md) explores GPU batching, reusable subgraphs and tests that distinguish competing programs.

## 1. Scientific Question

Can SAN:
1. Discover **repeated compositions of multiple elementary operations** strictly from 1-operation atomic steps (**zero pre-bundled `expand`, `shell`, `bridge`, `laplacian`, `parity`, `bfs`, or `closure` templates**), even when **intermediate stages have little or zero predictive value** ("dark valleys")?
2. **Learn the granularity of abstraction itself**—automatically finding the natural multi-op block size $g^*$ per mechanism via two-part MDL + dark-valley utility, outperforming both under-abstracted fine granularity ($g=1$) and over-abstracted whole-program memorization ($g=\text{whole}$)?

---

## 2. Architecture & Mechanisms

- **Zero-Pre-Bundled Elementary IR ([ir.py](ir.py)):** Single-hop local graph ops (`nbr_any`, `nbr_mean`, `nbr_sum`, `nbr_max`), local elementwise ops (`mul`, `or`, `and_not`, `sub`, `not`, leashed `damp_mix`), scalar reductions (`sum`, `mean`, `max`, `at_seed`), and generic 2-channel pair support (`pair`, `fst`, `snd`) with generalized scalar & product-lattice Knaster–Tarski / Banach fixed-point certification (blocking collapsing filters like Laplacian $L^k \to 0$).
- **4-Signal Dark-Valley Search ([dark_valley_search.py](dark_valley_search.py)):**
  1. Behavioral-equivalence quotienting on a 16-graph training probe batch (collapsing algebraic duplicates & dead fields).
  2. Type-balanced 50/50 binary/continuous beam (so continuous smoothing never starves discrete multi-hop dark valleys).
  3. Second-moment heteroskedastic residual alignment $|\text{corr}(\text{sum}(u), r^2)|$ + lazy-PyTorch 2-layer MPNN Neural Pioneer node saliency $|\partial f_{\text{pioneer}} / \partial x_v|$ (trained strictly on `train` + `val_screen`, with a low-signal honesty brake).
  4. Intra-problem self-composition: whenever Round $t$ constructs a multi-op block $h_1 = B(h_0)$ from an earlier field $h_0$, Round $t+1$ automatically includes $B(h_1)$, letting arbitrary-granularity blocks ($g=2, 3, 5, \dots$) iterate and trigger repetition detection.
- **Granularity Learner ([granularity_learner.py](granularity_learner.py)):** Extracts candidate subgraphs across all granularities $g \in \{2, \dots, 10\}$ (repeated endomorphisms, dark-valley bridges, Plotkin anti-unifications) and selects the library optimizing exact Two-Part MDL ($L_{\text{def}}(\mathcal{L}) + \sum_i L(T_i \mid \mathcal{L})$) plus dark-valley/recursion utility, alongside reversible IAD macro disaggregation.

---

## 3. Source Curriculum Discovery (Pure 1-Op Atoms, Zero Pre-Bundling)

Across 6 small-graph source tasks ($N \le 25$, `enable_pair_states=False`, **zero parity tasks in source**):
- **`S1_go_5x5_raw` ($g=3$):** Discovered a *shorter-than-human* fixed-point formulation `M1 = nbr_any(or($1, mul($0, $2)))` (`tarski_lattice`, 1 dark intermediate `min_ic=0.000`, active Q=1) $\to$ **0.00000 OOD RMSE**.
- **`S2_bridge_121_src` ($g=5$):** Crossed 2 zero-feature dark mediators (`min_ic=0.052`) to discover `M2 = or($0, mul(nbr_any(mul(nbr_any($0), $1)), $2))` (`tarski_lattice`, active Q=1) $\to$ **0.00000 OOD RMSE**.
- **`S3_laplacian_L2_src` ($g=2$):** Under giant common-mode shift $c_g \sim \mathcal{N}(0, 20^2)$ (`min_ic=0.150`), discovered `M4 = sub($0, nbr_mean($0))` repeated twice, **mathematically certified non-recursive** (`fixpoint=False`) $\to$ **0.00000 OOD RMSE**.
- **`S4_ppr_fp_src` ($g=2$):** Discovered Banach contraction `M5 = damp_mix($1, nbr_mean($0); gamma)` ($\hat{\gamma}=0.6053$ vs. $0.6000$, OOD RMSE `0.00799`).
- **`S6_go_5x5_capped2` ($g=3$):** Falsified recursion via 1 active query $\to$ **0.00000 OOD RMSE**.
- **Retained source negative (`S5_grid5_comp_size`):** Scratch 1-op search got trapped in a continuous `nbr_mean` local optimum (`4.94` OOD RMSE) — logged honestly in [OPEN_WALLS.md](OPEN_WALLS.md).

### Granularity Spectrum on Source Corpus (Two-Part MDL)

| Granularity Cap | Macros (mean $g$) | $L_{\text{lib}}$ (bits) | $L_{\text{code}}$ (bits) | Total Two-Part MDL | Compression Ratio | Dark Bridges |
|---|---:|---:|---:|---:|---:|---:|
| `g <= 1` (Fine) | 0 (1.0) | 0.0 | 333.6 | 333.6 | 1.20× | 0 |
| `g <= 2` | 3 (2.0) | 45.9 | 278.9 | 324.8 | 1.23× | 1 |
| `g <= 3` | 4 (2.2) | 70.9 | 238.7 | **309.5** | **1.29×** | 2 |
| `g <= 5` (Learned) | 5 (2.8) | 104.2 | 207.7 | **312.0** | **1.28×** | **3** |
| `WHOLE` (Coarse) | 6 (8.0) | 258.5 | 201.5 | 460.1 | **0.87×** (worse!) | 0 |

---

## 4. Held-Out Transfer Across 12 Unfamiliar Tasks & Granularity Spectrum Curve

### Phase 3: U-Shaped Granularity Spectrum on Held-Out Core Tasks (`G1–G9`)

| Granularity Policy | Macros | Solved (`G1–G9`) | Mean OOD RMSE | Mean Refits | Transfer Two-Part MDL | Compression |
|---|---:|---:|---:|---:|---:|---:|
| `g = 1` (Too Fine) | 0 | 3 / 9 | 2.2448 | 17.8 | 250 → 193 b | 1.29× |
| `g <= 2` | 3 | 3 / 9 | 2.6849 | 15.1 | 375 → 284 b | 1.32× |
| `g <= 3` | 4 | 5 / 9 | 0.8605 | 13.3 | 325 → 257 b | 1.27× |
| **`g <= 5` (SAN Learned)** | **5** | **9 / 9** | **0.0002** | **9.8** | **438 → 311 b** | **1.41×** |
| `WHOLE` (Too Coarse) | 6 | 4 / 9 | 0.8751 | 16.0 | 721 → 725 b | **0.99×** |

### Phase 2: Full Cross-Arm Comparison (Including Negative Results & Walls)

| Arm | Solved (`G1–G9`) | Rec. Acc. | Mean Evals | Mean OOD (`G1–G9`) | `G10` Null FD | `G11` Triangles (Wall) | `G12` 3-Hop `g=7` (Wall) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SAN_Learned_Gran_IAD`** | **9 / 9** | **9 / 9** | 13.3 | **0.0002** | **0** | 1.5225 (*PairDiag: **0.0000***) | 1.6793 |
| `SAN_Learned_NoSplit` | **9 / 9** | **9 / 9** | 12.2 | **0.0002** | **0** | 1.5225 | 1.6793 |
| `SAN_Learned_NoQuery` | 8 / 9 | 8 / 9 | 13.3 | 0.6910 | 0 | 1.5225 | 1.6793 |
| `Fixed_Fine_g1_DarkL4` | 4 / 9 | 4 / 9 | 22.2 | 1.4655 | 0 | 0.9895 | 1.4995 |
| `Fixed_Fine_g1_Greedy` | 0 / 9 | 3 / 9 | 15.6 | 3.7480 | 0 | 1.6025 | 1.6793 |
| `Fixed_Coarse_Whole` | 2 / 9 | 3 / 9 | 20.0 | 2.0613 | 0 | 1.5404 | 1.6793 |
| `MPNN_GNN_3L` / `6L` | 0 / 9 | n/a | 100 ep | 2.68 / 2.74 | — | 2.59 / 2.53 | **1.33 / 1.36** |

Highlights:
- **Cross-family dark-valley transfer:** The $g=5$ macro `M2` discovered on ER `1-2-1` Bridge transferred directly to **Tree $\mathbb{Z}_2$ Even-Hop Weighted Parity (`G1`, 0.0000 RMSE)** and **Bipartite $\mathbb{Z}_2$ Parity Count (`G2`, 0.0000 RMSE)** by binding `($1=eq_seed, $2=eq_seed)` — with zero parity tasks in source!
- **Recursion-wrong counterexamples:** `G4` BA Capped-1 Bridge (`0.0000` RMSE, `rec=0`), `G6` Hex Biharmonic $L^2$ (`0.0000`, `rec=0`), and `G7` BA Single-Order $L^1$ (`0.0000`, `rec=0`).
- **Pure-noise honesty:** `G10_null_noise_dark` accepted **0 edits** (`const`) even under multi-op dark-valley beam search.
- **Two retained hard walls:** `G11` non-bipartite ER graphs with triangles (`1.52` scalar $g \le 5$ vs. `0.0000` 2-channel `PairDiag` diagnostic) and `G12` 3-hop double-dark `1-2-3-1` (`g=7` exceeds both $L=3$ and learned $g \le 5$; MPNN GNN 3L wins `1.33` vs. `1.68`).

---

## 5. Reproduction

```bash
bash benchmarks/granularity_abstraction/replay.sh
```
