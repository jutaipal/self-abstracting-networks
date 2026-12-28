# Meta-Self-Abstractor (`meta-self-abstractor`)

Turning the `adversarial-self-abstractor` discovery loop (`Portfolio -> Falsify -> Residual-Audit -> Compose -> Compress`) onto `self-abstracting-networks` itself to discover **minimal-loop self-abstracting networks** across four co-equal axes:
1. **Predictive & Probabilistic Fidelity** (calibrated Gaussian NLL and $R^2$),
2. **Interventional & Rare-Mechanism Fidelity** (`rare_r`, `rare_rec`, `snv_r`, `clutter`, exception repair `exc_rec`, null rejection `null_leak`, unseen protein double mutants),
3. **Model Compression $L(M)$** (active effective parameters `effP` and two-part MDL bits/sample),
4. **Loop Compression $L(\mathcal{A}) = (K_{\text{loop}}, S_{\text{outer}}, N_{\text{aux}})$** — compressing the learning loop itself to the smallest number of primitives, outer passes, and auxiliary neural networks.

All components are established prior art; no mathematical novelty claims are made. Full raw JSON outputs are stored in [`runs/round1_portfolio.json`](runs/round1_portfolio.json), [`runs/round2_and_real.json`](runs/round2_and_real.json), [`runs/round3_append_peel.json`](runs/round3_append_peel.json), and [`SCOREBOARD.tsv`](SCOREBOARD.tsv).

---

## Key Results (Confound-Free 8-Thread CPU Timing)

### Track M2 — Minimal-Damage Feature Injection (3 seeds: 6 accurate + 2 corrupted + 2 null priors + 6 hidden rare motifs)

| Model | $R^2$ | NLL | MDL (bits/s) | Rare Rec | Exc Repair | SNV $r$ | Clutter | `effP` | $L(\text{loop})$ | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `B0_E2E_CNN` (naive prior concat) | 0.8459 | 1.136 | 56.03 | 0.94 | 1.00 | 0.578 | 0.174 | 27,194 | `(0, 1, 0)` | 32.3s |
| `A4_Mini_Adversarial_Loop` (heavy outer loop) | 0.8503 | 1.094 | 2.13 | 0.56 | 0.83 | 0.684 | 0.146 | 274 | `(5, 3, 2)` | 54.2s |
| **`A3_Orthogonal_Anchor_Inject`** | **0.9317** | **0.713** | 2.13 | **1.00** | **1.00** | **0.841** | 0.162 | 547 | **`(2, 1, 0)`** | **5.7s** |
| **`A5_ablate_1peel`** *(Boltzmann comp + delta anchor + 1 in-pass peel)* | **0.9252** | **0.769** | **1.57** | **1.00** | **1.00** | **0.775** | **0.157** | **231** | **`(2, 1, 0)`** | **14.0s** |
| `A5_ablate_0peel` (no peel) | 0.8413 | 1.150 | 2.21 | 0.44 | 0.67 | 0.689 | 0.159 | 274 | `(1, 1, 0)` | 14.0s |
| `A5_ablate_no_comp` (no Boltzmann competition) | 0.8255 | 1.192 | 2.47 | 0.39 | 0.83 | 0.657 | 0.141 | 374 | `(1, 1, 0)` | 22.0s |

**Breakthrough:** Compressing `A4`'s 3-round, 2-auxiliary-CNN adversarial loop down to **one network, one pass, zero auxiliary CNNs (`L(loop)=(2,1,0)`)** via **L2-anchored prior delta revision + local lateral Boltzmann competition + 1 single stop-gradient residual peel** (`A5_ablate_1peel` / `A3`) beat both `B0_E2E_CNN` (`+0.086 R²`, `+0.263 SNV r`) and heavyweight `A4` (`+0.081 R²`) at **`3.9–9.5×` faster runtime** and **`35×` lower MDL than `B0`**.

---

### Track M1 — Abstract from Within (Zero Priors, 3 seeds: 16 Zipf PWMs incl. 6 rare + correlated GC decoys)

| Model | $R^2$ | NLL | MDL (bits/s) | Rare $r$ | Rare Rec | SNV $r$ | Clutter | `effP` | $L(\text{loop})$ | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `B0_E2E_CNN` | 0.7848 | 1.302 | 55.29 | 0.982 | 1.00 | 0.484 | 0.194 | 26,706 | `(0, 1, 0)` | 31.5s |
| `A1_Internal_MDL_Gate` | 0.6774 | 1.504 | 2.79 | 0.730 | 0.33 | 0.423 | 0.159 | 310 | `(1, 1, 0)` | 9.0s |
| `A5_ablate_0peel` *(1-prim Boltzmann comp + init seed)* | 0.8184 | 1.219 | 2.28 | 0.945 | 0.72 | 0.586 | 0.170 | 260 | **`(1, 1, 0)`** | **7.0s** |
| `A5_ablate_no_comp` *(proves Boltzmann competition!)* | 0.6681 | 1.514 | 2.62 | 0.643 | 0.22 | 0.415 | 0.158 | 217 | `(1, 1, 0)` | 7.1s |
| `A6_AppendPeel_Hybrid` *(best single-pass $R^2$)* | 0.8283 | 1.187 | 3.44 | 0.870 | 0.44 | 0.633 | **0.147** | 862 | `(3, 1, 0)` | 26.0s |
| **`A4_Mini_Adversarial_Loop`** *(heavy outer loop)* | **0.8709** | **1.044** | **2.11** | **0.988** | **1.00** | **0.689** | 0.175 | 303 | `(5, 3, 2)` | 51.0s |

**Sharp finding:** Local lateral Boltzmann competition (`exp_l / (1 + sum exp_l)`) is worth **`+0.150 R²`** on its own (`0.8184` vs `0.6681`), letting even a `7.0s` 1-primitive single-pass model beat `B0_E2E_CNN` (`0.8184` vs `0.7848`) at `24×` lower MDL. However, **under zero-prior strong masking, heavyweight `A4` (`0.8709, rare_rec=1.00`) still beat all single-pass minimal loops** (see Open Wall below).

---

### Track M3 (Real DNA: DREAM Yeast $N=8\text{k}$) & Track M4 (LOCKED COLD Cross-Modality Protein DMS: Human GRB2-SH3 Unseen Doubles)

| Model | M3 Yeast $R^2$ | M3 MDL (b) | M3 Time | M4 Cold Protein $R^2$ ($r$) | M4 MDL (b) | M4 Time |
|---|---:|---:|---:|---:|---:|---:|
| `B0_E2E_CNN` | **0.3433** | 28.32 | 20.1s | **0.6082** (`0.7814`) | 55.74 | 20.1s |
| **`A1_Internal_MDL_Gate`** `(1,1,0)` | **0.3317** | 1.86 | 9.1s | 0.5848 (`0.7659`) | 4.90 | 6.2s |
| `A3_Orthogonal_Anchor_Inject` `(2,1,0)` | 0.2973 | 1.94 | 8.4s | `-0.0140` (`0.0000`, **collapsed**) | 2.01 | 6.5s |
| `A4_Mini_Adversarial_Loop` `(5,3,2)` | 0.3088 | 1.92 | 44.0s | *(not run on M4)* | — | — |
| **`A5_Unified_MinLoop_SAN`** `(2,1,0)` | 0.3091 | **1.84** | **8.5s** | **0.5957** (`0.7729`) | **1.51** | **6.0s** |

- **Real DNA (`M3`):** The **1-primitive internal loop `A1_Internal_MDL_Gate`** (`9.1s`) beat heavyweight `A4` (`44s`, `0.3317` vs `0.3088`) and came within `0.012 R²` of 2-layer `B0_E2E_CNN` (`0.3433`) at **`15×` lower MDL** and **`237×` fewer active parameters**.
- **Cold Cross-Modality Transfer (`M4`):** Run completely cold on 20-AA protein sequences, **`A5_Unified_MinLoop_SAN`** reached `r = 0.7729` (within `0.0085` $r$ of `B0_E2E_CNN`'s `0.7814`) at **`37×` lower MDL** (`1.51b` vs `55.74b`) and **`3.3×` faster runtime** (`6.0s` vs `20.1s`), while `A3` collapsed cold (`-0.014`) due to hard sigmoid saturation.

---

## Honest Falsifications (Discarded Ideas)

1. **Prevalence-normalized L1 (`|w| * rms^0.65`):** Falsified on both M1 (`0.8070` vs `0.8228` uniform L1) and M2 (`0.8948` vs `0.9022`). Dropped — simpler uniform L1 wins *and* lowers $L(\mathcal{A})$.
2. **Mid-pass wiping of plastic slots (`A5` 2-peel vs 1-peel/0-peel):** Resetting unconverged slots erased partially learned rare motifs (`M1`: `0peel 0.72 > 2peel 0.50` rare recall; `M2`: `1peel 0.9252 > 2peel 0.8948`).
3. **Dormant-slot hard pruning (`A6_AppendPeel_WhiteBox`):** Deactivating slots with `eff_k < 0.012` mid-training killed convergence on continuous protein deltas (`M4: R² = -0.013`).
4. **Heavily MDL-gated tacked-on CNN (`A6_AppendPeel_Hybrid`):** Failed to close the `+0.012` real-yeast gap (`0.2947` vs `A1: 0.3317`) while doubling runtime.

---

## Meta-Round 4 Breakthrough: Cracking Wall 1 & Wall 2 (`models_a7.py`, `runs/round4_walls.json`, `runs/round4_cold_domainome_m5.json`)

Combining **multi-scale Boltzmann competition (`W ∈ {1, 3, 8}`)** + **non-destructive balanced `+/-` 1-mismatch degenerate residual birth** (0 aux CNNs, 1 continuous pass, `L(loop) <= (2, 1, 0)`) + **optional L1-sparse positional field (when `rc_equivariant=False`)** cracked **both** Wall 1 and Wall 2 simultaneously — and exposed a clean **Wall 3** on an untouched cold cross-homolog protein test (`M5`):

| Track | `B0_E2E_CNN` (`L=(0,1,0)`) | `A4_Mini_Adversarial` (`L=(5,3,2)`) | **`A7` Minimal-Loop Winner (`L <= (2,1,0)`, `N_aux=0`)** | Gain vs `B0` / `A4` |
|---|---|---|---|---|
| **M1** (Zero-prior Zipf DNA, 3 seeds) | `R²=0.7848`, NLL `1.302`, SNV `0.484`, `55.3b` (`31.5s`) | `R²=0.8709`, NLL `1.044`, SNV `0.689`, `2.11b` (`51.0s`) | **`A7_DegenPeel_2peel`**: **`R²=0.8929`**, NLL **`0.937`**, SNV **`0.727`**, clut **`0.163`**, **`2.10b`** (`12.5s`) | **`+0.108` vs `B0`, `+0.022` vs `A4` (`4.1×` faster, `0` aux CNNs!)** |
| **M2** (Minimal-damage inject, 3 seeds) | `R²=0.8459`, NLL `1.136`, SNV `0.578`, `56.0b` (`32.3s`) | `R²=0.8503`, NLL `1.094`, SNV `0.684`, `2.13b` (`54.2s`) | **`A7_DegenPeel_1peel`**: **`R²=0.9316`**, NLL **`0.728`**, rare **`1.00`**, exc **`1.00`**, SNV **`0.813`**, **`1.79b`** (`12.0s`) | **`+0.086` vs `B0`, `+0.081` vs `A4` (`4.5×` faster)** |
| **M3** (Real DREAM Yeast $N=8\text{k}$, 2 seeds) | `R²=0.3433`, `r=0.5869`, NLL `1.202`, `28.3b` (`20.1s`) | `R²=0.3088`, `r=0.5563`, NLL `1.227`, `1.92b` (`44.0s`) | **`A7_DegenPeel_1peel_pos`**: **`R²=0.3507`**, **`r=0.5925`**, NLL **`1.197`**, **`2.02b`** (`296` params, `10.3s`) | **Beats `B0` (`+0.0074 R²`, `14×` lower MDL, `90×` fewer params) & `A4` (`+0.042 R²`)** |
| **M4** (Real Protein GRB2-SH3, post-R2 check) | `R²=0.6082`, `r=0.7814`, NLL `0.916`, `55.7b` (`20.1s`) | *(not run)* | **`A7_MultiScale_1Prim_pos`**: **`R²=0.7962`**, **`r=0.8927`**, NLL **`0.589`**, **`1.22b`** (`242` params, `9.4s`) *(even `nopos`: `R²=0.6296` beats `B0`!)* | **`+0.188 R²` vs `B0`, `46×` lower MDL (`148×` fewer params)** |
| **M5 (UNTOUCHED COLD)** Real Domainome `PF00046` (6 unseen human homeodomains, `5,842` variants) | **`R²=0.5118`**, **`r=0.7322`**, NLL **`1.091`**, `21.4b` (`42.1s`) | *(not run)* | `A7_MultiScale_1Prim_pos`: `R²=0.4384`, `r=0.6682`, NLL `1.163`, **`1.95b`** (`637` params, `44.1s`) | **Honest cold negative on $R^2$ (`-0.073` vs `B0`, `11×` lower MDL) $\implies$ Wall 3!** |

### Discriminating Ablation Highlights (Round 4)
- **Balanced `+/-` 1-mismatch degenerate residual seeding vs. 1-pass in-graph input-gradient seeding:** `A7_DegenPeel_2peel` beat `A7_InGraphGrad_2peel` cleanly on **both** M1 (`0.8929` vs `0.8471`) and M2 (`0.9294` vs `0.8752`) with zero extra backprop.
- **Multi-scale `W ∈ {1, 3, 8}` alone (without positional field) already beat `B0_E2E_CNN` on GRB2-SH3 (`M4`: `0.6296` vs `0.6082`, `25×` lower MDL).**

---

## Remaining Open Wall (per `AGENTS.md`)

### Wall 3 — Cross-Background Conditional Epistasis on Unseen Homologs (`M5 Cold Domainome PF00046`)
- **Goal:** Match or beat `B0_E2E_CNN` (`R² = 0.5118, r = 0.7322`) on completely unseen human homeodomain homologs (`M5`) while keeping `MDL < 3 bits/sample` and `L(loop) <= (2, 1, 0)`.
- **Where I stopped:** `A7_MultiScale_1Prim_pos` achieved `R² = 0.4384, r = 0.6682, MDL = 1.95b` (`-0.073 R²` below `B0`).
- **Clues toward a solution:** Unlike M4 (single fixed WT background), M5 changes the WT background sequence across 29 homologs. `A7`'s additive `pos_w` cannot represent **multiplicative background-conditioned mutation effects** (`delta_aa_i * local_WT_context_i`), and `0.002 * |pos_w|` L1 penalty over `50 × 56` weights over-shrunk the dense universal single-mutation table across 19 domains.
- **Likely unlock:** Factorize `pos_w` into a **universal hierarchical residue-physics + position-embedding bilinear interaction** `(WT_context_i^T M delta_aa_i)` (2-layer compositional abstraction inside the same single-pass network, zero extra loop stages).
- **Smallest discriminating experiment:** Replace flat L1 `pos_w` with low-rank `(WT_context_i, delta_aa_i)` bilinear modulation inside `A7_MultiScale_1Prim` on M5 (`2 seeds, ~60s`).
