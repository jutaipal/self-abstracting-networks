# Adversarial Self-Abstractor — Protein Domain DMS (`protein_dms/`)

First-principles biophysical **Portfolio $\to$ Falsify $\to$ Compose $\to$ Whiten** framework for Deep Mutational Scanning (DMS) of protein domains (20-amino-acid alphabet, no reverse complement).

## Modules

- [`encoding.py`](encoding.py): 20-AA encoding, universal physical descriptors (`AA_PROPS`: hydropathy, charge, volume, polarity, aromaticity), mutant code parser (`A12V:K27E`), standard ProteinGym/DMS CSV/TSV loader (`load_dms_table`), PDB $C_\beta$ distance-map parser (`load_pdb_distance_matrix`), and zero-leakage mutational-order splitting (`split_dms_mutational_order`: WT + 85% singles + fraction of doubles in train; 15% singles + fraction of doubles in val; unseen doubles + **all** triples/higher-order mutants in held-out test).
- [`models_e2e.py`](models_e2e.py):
  - `ProteinDilatedCNN` (`f_BB1`): 1D dilated residual CNN over full-length 20-AA + physical features.
  - `ProteinAttentionNet` (`f_BB2`): WT-delta mutation-set Transformer (`[CLS]` + mutated residue tokens) capturing arbitrary long-range 3D epistasis without $1/L$ background dilution.
  - `train_protein_residual_hunter` (`r_BB`): Residual Black-Box Hunter $r_{\text{BB}}(X) \to Y - f_{\text{bio}}(X)$ measuring remaining unexplained signal, plus train-only residual pair localization (`detect_residual_epistatic_pairs`).
- [`models_biophys.py`](models_biophys.py): First-principles equilibrium statistical-mechanics hypothesis portfolio with hierarchical physical-property + residue-specific parameterization ($\Delta\Delta G_i(a) = w_i^\top \Delta\phi(a) + \delta_i(a)$ and $\Delta\Delta\Delta G_{ij}(a,b) = \Delta\phi_i(a)^\top M_{ij} \Delta\phi_j(b) + u_{ij}(a)^\top v_{ij}(b)$):
  - `H1_additive`: Additive single-site free energy.
  - `H2_two_state_boltzmann`: Two-state folding equilibrium ($U \rightleftharpoons F$).
  - `H3_three_state_fold_bind`: Three-state coupled folding + binding equilibrium ($U \rightleftharpoons F \rightleftharpoons FB$).
  - `H4_additive_3d_contacts`: Additive + 3D-contact-regularized pairwise couplings.
  - `H5_composed`: Composed surviving thermodynamic backbone + sparse specific pairwise free-energy couplings on residual-flagged residue pairs.
- [`loop.py`](loop.py): `run_portfolio_and_whitening` (validation-gated composition loop) and `advise_protein_dms_experiments` (Dual-Disagreement Strong-Inference DMS advisor combining `|f_BB1 - f_BB2|`, `|f_H2 - f_H4|`, `|f_E2E - f_bio|`, and observation-count uncertainty).
- [`run_synthetic_dms.py`](run_synthetic_dms.py): Track 1 synthetic 56-aa globular domain benchmark (3-state folding + binding + 5 hidden long-range tertiary 3D-contact couplings) + simulated active DMS experiment cycle.
- [`test_protein_dms.py`](test_protein_dms.py): Fast unit tests (`2/2` passing).

---

## Track 1 Results: 56-aa Globular Protein Domain ([`../runs/protein_dms_track1_v2/protein_dms_track1_summary.json`](../runs/protein_dms_track1_v2/protein_dms_track1_summary.json))

Locked zero-leakage mutational-order split (`train = 2,345`, `val = 800`, `test = 1,920` comprising `1,120` unseen doubles and `800` unseen triples). Ground truth has 3-state coupled folding+binding plus 5 hidden long-range 3D-contact couplings (`|j - i| >= 17`, $d_{ij} \le 4.7\text{ \AA}$): `(11, 33), (13, 30), (12, 30), (23, 38), (23, 39)`.

| Model | Val MSE | Test $r$ | Test $R^2$ | Unseen Doubles $r$ | Unseen Triples $r$ | Residual Hunter $r_{\text{BB}}$ Var Left |
|---|---:|---:|---:|---:|---:|---:|
| `f_BB1` (Dilated CNN) | — | 0.9039 | 0.8150 | 0.9286 | 0.8742 | — |
| `f_BB2` (Mutation-Set Transformer) | — | 0.9040 | 0.8104 | 0.9180 | 0.8918 | — |
| Black-Box Ensemble (`f_BB1 + f_BB2`) | — | 0.9185 | 0.8428 | 0.9344 | 0.9001 | — |
| `H1_additive` | 0.29216 | 0.8730 | 0.7282 | 0.8887 | 0.8587 | — |
| `H2_two_state_boltzmann` | 0.17583 | 0.9152 | 0.8313 | 0.9256 | 0.9027 | 0.0114 |
| `H3_three_state_fold_bind` | 0.12975 | 0.9318 | 0.8624 | 0.9450 | 0.9157 | 0.0014 |
| `H4_additive_3d_contacts` | 0.33199 | 0.8787 | 0.6906 | 0.8938 | 0.8627 | 0.0017 |
| **`H5_composed` (3-state + 5 flagged pairs)** | **0.07418** | **0.9632** | **0.9264** | **0.9725** | **0.9523** | **0.0001** |

- **Ablation insight (v1 [`protein_dms_track1`](../runs/protein_dms_track1/protein_dms_track1_summary.json) vs v2):** Replacing flat `(L, 20)` lookup tables (which defaulted unseen single substitutions in validation to `0.0`) with our hierarchical physical-property + residue-specific decomposition slashed `H3` validation MSE by nearly 2× (`0.2457 -> 0.1298`) and boosted `H5_composed` test $r$ from `0.9339` to **`0.9632`** (**+0.059 over both black boxes**, **+0.061–0.078 on unseen triple-mutant extrapolation**).
- **Hidden contact discovery:** Top 3 residual-ranked pairs in Round 1 were all true hidden long-range tertiary contacts: `(23, 39)`, `(12, 30)`, and `(11, 33)` (with `(12, 30)` and `(23, 39)` having the largest learned coupling norms `258.3` and `93.1`).
- **Residual Black-Box Hunter whitened:** `bio_only_test_r = 0.9632` vs `bio_plus_residual_test_r = 0.9632` (`blackbox_var_fraction_remaining = 0.0001`).

### Active Protein DMS Design Cycle (Undersampled: Singles + 250 Doubles $\to$ `+350`)

| Library Addition (`+350` doubles) | Biophysical Test $r$ ($\Delta$) | `f_BB2` Transformer Test $r$ ($\Delta$) | `f_BB1` CNN Test $r$ ($\Delta$) |
|---|---:|---:|---:|
| Base undersampled (`singles + 250 doubles`) | 0.9154 | 0.8710 | 0.8233 |
| `+350` Random doubles | 0.9151 (`-0.0003`) | 0.8928 (`+0.0218`) | 0.8761 (`+0.0528`) |
| **`+350` Strong-Inference + Dual-Disagreement designed** | **0.9358 (`+0.0203`)** | **0.9094 (`+0.0384`, 1.8×)** | **0.8849 (`+0.0616`)** |

---

## Track 2A Real Combinatorial DMS: Human GRB2 C-SH3 ([`../runs/protein_dms_grb2_sh3_v2/grb2_sh3_summary.json`](../runs/protein_dms_grb2_sh3_v2/grb2_sh3_summary.json))

Real ProteinGym v1.3 / Faure et al. `GRB2_HUMAN_Faure_2021.csv` (`L = 56`, residues 159–214) paired with crystal structure `2VWF.pdb` (`train = 5,279` [879 singles + 4,400 doubles], `val = 1,355`, `test = 2,400` unseen doubles). Full visual research brief: **[`Protein_DMS_Self_Abstraction_Report.pdf`](Protein_DMS_Self_Abstraction_Report.pdf)**.

| Model (Round 2: direct `r_BB`-extracted epistasis + sparse 3-state) | Val MSE | Unseen Doubles Test $r$ | Test $R^2$ | `r_BB` Residual $R^2$ | `r_BB` Var Left |
|---|---:|---:|---:|---:|---:|
| `f_BB1` (Dilated CNN) | — | 0.9000 | 0.8062 | — | — |
| `f_BB2` (Mutation-Set Transformer) | — | 0.9133 | 0.8275 | — | — |
| `H1_additive` | 0.06729 | 0.8324 | 0.6803 | 0.3193 | 0.1026 |
| `H2_two_state_boltzmann` | 0.04524 | 0.9001 | 0.8023 | 0.0841 | 0.0237 |
| `H3_three_state_fold_bind` (sparse `ddG_b`) | 0.04398 | 0.9067 | 0.8143 | 0.0459 | 0.0157 |
| `H4_additive_3d_contacts` | 0.07285 | 0.8047 | 0.6111 | 0.1464 | 0.0574 |
| **`H5_composed` (3-state + 8 `r_BB` pairs)** | **0.04049** | **0.9095** | **0.8212** | **0.0255** | **0.0100** |

- **10.3× residual black-box reduction** (`var_left`: `0.1026 -> 0.0100`, `r_BB` $R^2$: `0.3193 -> 0.0255`), beating `f_BB1` CNN (`0.9000`) and within `0.0038` of `f_BB2` Transformer (`0.9133`).
- **7/7 top `r_BB`-extracted couplings are genuine direct 3D contacts in `2VWF.pdb`:** `Y160–I183` (`6.83 Å`), `L175–G203` (`3.88 Å`), `V161–W194` (`7.47 Å`), `A163–F177` (`4.87 Å`), `W194–R207` (`5.13 Å`), `A163–R179` (`5.31 Å`), `A163–G180` (`4.76 Å`).
- **100% Real-Data Active DMS Design fixed (Round 1 $\to$ Round 2):** Weighting strong-inference disagreement by folding-transition Fisher sensitivity $4\hat{p}(1-\hat{p})$ + greedy pair diversity flipped `+600` real experimental doubles from `0.65×` random (Round 1 naive `|H2 - H4|` dead-floor trap: `+0.0062`) to **`2.28×` random (`+0.0330` vs `+0.0145`, reaching `r = 0.9001` with 1,000 doubles — matching `H2` trained on 4,400 doubles, a 4.4× experimental data-efficiency gain!)**.

### Round 3 Empirical Test of [`../GENERAL_LEARNING_PRINCIPLE.md`](../GENERAL_LEARNING_PRINCIPLE.md) ([`../runs/protein_dms_round3_general_principle/round3_general_principle_summary.json`](../runs/protein_dms_round3_general_principle/round3_general_principle_summary.json))

- **Downward MDL Compression & Refactoring (§2.1, §2.5):** Pruning redundant pairs and weak site deviations (`|delta| < 0.08`) + masked fine-tuning saved **`+4,571.8` MDL bits** (`k_eff: 3,040 -> 2,256`), dropped val MSE `0.04042 -> 0.03481`, improved held-out heteroscedastic NLL `-0.3760 -> -0.4401 bits/sample` (exact `95.42%` $2\sigma$ calibration), and pushed unseen double-mutant Pearson $r$ to **`0.9143` — surpassing BOTH `f_BB1` CNN (`0.9014`) and `f_BB2` Transformer (`0.9133`)** with escalated `r_BB_esc` down to **`0.36%`** remaining variance.
- **Exact Submodular Laplace Batch EIG (§2.7):** Achieved `243.4` vs `94.9` random parameter EIG bits (`2.56×`) and **`+0.0316`** real-data biophysical gain (`2.18×` random, NLL `-0.267` vs `-0.187`) with zero hand-crafted Fisher or diversity heuristics while preserving black-box Transformer gains (`+0.0228` vs `+0.0237` random).
- **Replicate Noise-Floor Calibration + Escalated `r_BB_esc` on Domainome 1.0 `PF00046` (§2.2):** Exact replicate `sigma^2 = 0.04279` sets Bayes ceiling $R^2 = 0.6641$ vs `H1`'s `0.5420` (`12.2%` biological gap above noise); `r_BB_esc` caught `3.39%` misspecification on `H6` immediately yet stayed at `0.0%` on `H1`, cleanly diagnosing a cross-homolog domain-shift wall.

---

## Track 2B Real Multi-Homolog DMS: Domainome 1.0 Human Homeodomains (`PF00046`, [`../runs/protein_dms_domainome_pf00046_v2/domainome_pf00046_summary.json`](../runs/protein_dms_domainome_pf00046_v2/domainome_pf00046_summary.json))

Real **Domainome 1.0** (Beltran et al., Zenodo `14356805`) — `28,565` stability variants across `29` gaplessly aligned `56`-aa human TF homeodomains + `1ENH.pdb`, evaluated with a strict **whole-domain zero-leakage split** (`19` train / `4` val / `6` completely unseen human homeodomains, `5,842` test variants):

| Model | Val MSE | Unseen-Domain Test $r$ | Mean Per-Domain $r$ (6 unseen) | `r_BB` Var Left |
|---|---:|---:|---:|---:|
| `f_BB1` (Cross-Homolog Dilated CNN) | — | 0.7197 | 0.7452 | — |
| `f_BB2` (Cross-Homolog Transformer) | — | 0.7365 | 0.7624 | — |
| Black-Box Ensemble (`f_BB1 + f_BB2`) | — | 0.7462 | 0.7712 | — |
| **`H1_additive` (universal AA-physics + site $\Delta\Delta G$)** | **0.07696** | **0.7431** | **0.7627** | **0.0000** |
| `H2_boltzmann` (additive $\Delta G_{\text{wt}}$ across homologs) | 0.10236 | 0.6213 | 0.6508 | 0.1092 |
| `H3_three_state` | 0.10171 | 0.6235 | 0.6538 | 0.1222 |
| `H4_add_contacts` (`1ENH.pdb` contacts) | 0.08117 | 0.7272 | 0.7527 | 0.0000 |

- **Regime contrast proved automatically by the portfolio:** Whereas combinatorial double mutants inside one domain (`GRB2-SH3`) required Boltzmann folding (`H2`/`H5`) to slash `r_BB` variance by 6.7×, single-mutant normalized stability across evolved human homeodomains (`Domainome 1.0 PF00046`) was autonomously won by **`H1_additive`** (`0.7431`, beating both CNN `0.7197` and Transformer `0.7365` on 6 unseen human proteins with `r_BB` `var_left = 0.0000`), independently reflecting evolutionary stability compensation + per-domain normalization in Domainome 1.0.

---

## Quick Usage

```bash
# Run unit tests
pytest -q adversarial_self_abstractor/protein_dms/test_protein_dms.py

# Run Track 1 synthetic 56-aa globular domain benchmark + active DMS design cycle
python3 adversarial_self_abstractor/protein_dms/run_synthetic_dms.py adversarial_self_abstractor/runs/protein_dms_track1_custom

# Run Track 2A real GRB2-SH3 combinatorial DMS + real-data active design
python3 adversarial_self_abstractor/protein_dms/run_real_grb2_sh3.py /path/to/dms_data

# Run Track 2B real Domainome 1.0 PF00046 unseen-human-homeodomain benchmark
python3 adversarial_self_abstractor/protein_dms/run_real_domainome.py /path/to/dms_data
```

---

## Collegial Prior-Art Attribution

Per our **First-Principles Independent Discovery + Collegial Citation Rule**, the hypothesis portfolio (`H1`–`H5`) and hierarchical physical-property decomposition were derived directly from equilibrium statistical mechanics and residual diagnostics without adapting published codebases. Once validated, we collegially acknowledge closely related foundational work in protein biophysics and mutational scanning:

- **Cross-homolog domain stability atlas & additivity:** Beltran, Jiang, Blanchard, Martyn, Faure & Lehner (Domainome 1.0), *Nature* (2025) / Zenodo `14356805`.
- **Global epistasis / latent thermodynamic nonlinearities:** Otwinowski, McCandlish & Plotkin, *PNAS* (2018); Tareen et al. (MAVE-NN), *Genome Biology* (2022).
- **Multi-state folding & binding equilibrium models of DMS:** Faure et al. (MoCHI / GRB2-SH3), *Nature* (2022); Domingo et al., *Nature* (2018); Olson, Wu & Sun, *Current Biology* (2014) (GB1 double-mutant landscape).
- **Direct 3D-contact pairwise residue couplings (Potts / DCA / epistatic contact inference):** Marks et al., *PLoS ONE* (2011); Hopf et al. (EVmutation), *Nature Biotechnology* (2017); Schmiedel & Lehner, *Nature Genetics* (2019).
- **Model-guided experimental design for protein mutagenesis:** Biswas et al., *Nature Methods* (2021); Freschlin, Fahlberg & Romero, *Curr. Opin. Biotechnol.* (2022).
