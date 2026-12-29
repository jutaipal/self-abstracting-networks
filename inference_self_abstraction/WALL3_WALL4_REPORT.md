# Closing Walls 3 & 4: 3-State Mechanistic PDB Identifiability & Zero-Label Collision Routing

This report documents two orthogonal extensions of **Inference-Time Self-Abstraction (ITSA)** on real biological and sequential data (`inference-time-self-abstraction`):
1. **Wall 3 (`benchmark_wall3_3state_pdb_itsa.py`):** Testing whether promoting a **3-state coupled folding+binding thermodynamic abstraction** ($U \rightleftharpoons F \rightleftharpoons FB$) strictly causally during online double-mutant inference flips residual sparse pairs from non-contact binding-hub artifacts into true `< 8 Å` 3D PDB structural contacts — and blindly discovers crystallographic ligand-binding interfaces — with **ZERO PDB supervision**.
2. **Wall 4 (`benchmark_wall4_zero_label_routing.py`):** Testing **strictly zero-label inference-time collision routing** (detecting abstraction failures BEFORE observing $y_t$ via Signed `Autoseed-Anomaly` craters, regulator clash / symmetry violations, and lightweight Crystal epistemic disagreement) across **Real-JASPAR2024 Epistatic `PWM500`**, **Real Human `K562 lentiMPRA` (Fold 10)**, and **Real Public-Domain Mozart & Haydn String Quartets**.

![Walls 3 & 4 Summary Figure](figures/wall3_wall4_mechanistic_and_zerolabel.png)

---

## 1. Wall 3 — 3-State Global Physics → Blind 3D PDB Contacts (`ZERO` PDB Labels)
Trained additive single-mutant baseline strictly on single mutants; streamed unseen real double mutants causally (predict $t$ BEFORE observing $y_t$); evaluated discovered non-adjacent pairs (`|p1 - p2| >= 6`) blindly against experimental PDB crystal structures (`2VWF.pdb`, `1BE9.pdb`, `2QMT.pdb` / `1FCC.pdb`):

| Protein (PDB, Doubles) | Method | Causal $R^2$ | Rare Epist. RMSE | Cat Err % | Top-20 `< 8 Å` Precision | Fold Enrich. | Fisher $p$ | Blind Ligand Interface AUROC (`< 6 Å`) | Permuted Null FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRB2-SH3** (`2VWF`, 62,189) | `Static_Additive` | -0.0076 | 1.714 | 59.4% | — | — | — | — | — |
| **GRB2-SH3** (`2VWF`, 62,189) | `ITSA_2State_Pairs` | 0.8387 | 0.708 | 5.8% | 15.0% (mean) / 10.0% (var) | 0.54× / 0.36× | 0.945 | — | — |
| **GRB2-SH3** (`2VWF`, 62,189) | `ITSA_2State_Plus_HubPeel` | 0.8513 | 0.621 | 5.0% | 30.0% (mean) / 25.0% (var) | 1.09× / 0.91× | 0.489 | — | — |
| **GRB2-SH3** (`2VWF`, 62,189) | **`ITSA_3State_Mechanistic`** | **0.8560** | **0.591** | **4.8%** | **50.0% (mean)** / 35.0% (var) | **1.81×** | **0.0267** | **0.683** (Chain B) | **0** |
| **PDZ3** (`1BE9`, 5,010) | `Static_Additive` | 0.0113 | 1.822 | 54.5% | — | — | — | — | — |
| **PDZ3** (`1BE9`, 5,010) | `ITSA_2State_Pairs` | **0.7264** | 0.917 | **12.9%** | 25.0% (var) | 1.35× | 0.304 | — | — |
| **PDZ3** (`1BE9`, 5,010) | `ITSA_2State_Plus_HubPeel` | 0.7010 | **0.905** | 14.6% | 35.0% (var) | 1.90× | 0.060 | — | — |
| **PDZ3** (`1BE9`, 5,010) | **`ITSA_3State_Mechanistic`** | 0.7044 | 0.923 | 14.2% | **55.0% (var)** | **2.98×** | **2.6e-4** | **0.585** (`1.86×` Prec@K, Chain B) | **0** |
| **GB1** (`2QMT`/`1FCC`, 60,000) | `Static_Additive` | 0.5300 | 1.401 | 30.2% | — | — | — | — | — |
| **GB1** (`2QMT`/`1FCC`, 60,000) | `ITSA_2State_Pairs` | 0.9276 | 0.558 | 3.2% | **75.0% (var)** | **2.98×** | **3.4e-6** | — | — |
| **GB1** (`2QMT`/`1FCC`, 60,000) | `ITSA_2State_Plus_HubPeel` | 0.9380 | 0.508 | 2.4% | 65.0% (var) | 2.58× | 1.7e-4 | — | — |
| **GB1** (`2QMT`/`1FCC`, 60,000) | **`ITSA_3State_Mechanistic`** | **0.9435** | **0.443** | **2.3%** | **65.0% (var)** | **2.58×** | **1.7e-4** | **0.629** (IgG-Fc Chain A) | **0** |

- **Key Mechanistic Takeaway:** On both strongly binding-coupled assays (`GRB2-SH3` and `PDZ3`), 2-state Boltzmann ITSA failed blind PDB contact enrichment (`p = 0.945` and `p = 0.304`), whereas upgrading the global operator to exact **3-state coupled folding+binding** flipped blind Top-20 `< 8 Å` contact recovery to **`50.0%` (`3.3×` jump, `p = 0.0267`) on GRB2-SH3** and **`55.0%` (`2.98×`, `p = 2.6e-4`) on PDZ3**, cut rare-epistasis RMSE by `16–21%` on `GRB2`/`GB1`, blindly recovered crystallographic ligand interfaces (`AUROC = 0.683 / 0.629 / 0.585`), and achieved **`0/3` false pairs (`0%` FWER)** on centered residual-permuted nulls!
- **Honest boundary:** At smaller stream length (`PDZ3`, `5,010` doubles), the richer 3-state site operator trades `-0.022` early causal $R^2$ (`0.704` vs `0.726`) for the `2.2×` jump in mechanistic 3D PDB contact recovery (`25% → 55%`).

---

## 2. Wall 4 — Zero-Label Inference-Time Collision Routing & Selective De-Abstraction
Every routing score is computed **strictly from $x$ and Tier-0 Crystal internals BEFORE observing $y_t$**:

| Domain (Tier-0 → Tier-1 Compute Ratio) | Metric | `Random` | `Magnitude` / `Entropy` | `Epistemic` / `Crater` | **`ZeroLabel_ITSA`** | `Oracle` Upper Bound |
|---|---|---:|---:|---:|---:|---:|
| **Real `K562 lentiMPRA`** (Fold 10, `93.7×` params) | `AURC_R2` | 0.2826 | 0.2814 | 0.2886 | **0.2955** | 0.4346 |
| **Real `K562 lentiMPRA`** | `@20%` Test $R^2$ / `cat%` | 0.2539 / 8.1% | 0.2508 / 8.1% | 0.2529 / 8.2% | **0.2664 / 7.9%** | 0.4574 / 5.1% |
| **Real `Mozart & Haydn`** (18.5k tokens, `172.7×` params) | `AURC_bpe` (↓) | 3.3211 | 3.3192 | 3.3137 | **3.3117** | 3.1120 |
| **Real `Mozart & Haydn`** | `@30%` Gain Captured | 30.9% | 34.4% | 48.7% | **48.9%** | — |
| **Epistatic `PWM500`** (628 real JASPAR, `71.6%` epist.) | Epistatic Detection AUROC | 0.5000 | 0.5333 | 0.4979 | **0.6120** | 1.0000 |
| **Epistatic `PWM500`** | `@20%` / `@30%` Rare RMSE | 1.415 / 1.417 | 1.395 / 1.388 | 1.420 / 1.401 | **1.372 / 1.322** | 1.202 / 1.180 |
| **Epistatic `PWM500`** | `AURC_R2` | 0.4024 | **0.4170** | 0.4002 | 0.4092 | 0.5121 |

- **Key Zero-Label Takeaway:** `ZeroLabel_ITSA_CollisionRouter` beats **every zero-label baseline** on real human `K562` enhancers (`AURC 0.2955`), real Mozart & Haydn quartets (`48.9%` of full 43.7k-param GRU gain at `30%` compute — **`1.58×` Random, `1.42×` Entropy**, driven by Signed `Autoseed` Context-Craters!), and Epistatic `PWM500` epistatic detection (`AUROC = 0.612` vs `0.533` Magnitude) & rare-switch RMSE (`1.322` at `30%` budget, already beating the 100%-budget heavy model's `1.331`!), with calibrated `5.2%` clean-null FPR.
- **Honest boundary:** On `PWM500` overall `AURC_R2`, naive `|f_crystal|` magnitude (`0.4170`) slightly edges pure structural collision (`0.4092`) because steric repression concentrates on high-magnitude activator enhancers; combining magnitude with structural collision would cover both, while pure structural collision already dominates rare-switch and epistatic detection.
