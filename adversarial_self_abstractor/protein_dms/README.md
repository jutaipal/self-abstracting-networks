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

## Quick Usage

```bash
# Run unit tests
pytest -q adversarial_self_abstractor/protein_dms/test_protein_dms.py

# Run Track 1 synthetic 56-aa globular domain benchmark + active DMS design cycle
python3 adversarial_self_abstractor/protein_dms/run_synthetic_dms.py adversarial_self_abstractor/runs/protein_dms_track1_custom
```

For real DMS tables (ProteinGym CSV/TSV + optional PDB structure), load with `load_dms_table(csv_path)` and `load_pdb_distance_matrix(pdb_path)`, split with `split_dms_mutational_order(...)`, and run `run_portfolio_and_whitening(...)`.

---

## Collegial Prior-Art Attribution

Per our **First-Principles Independent Discovery + Collegial Citation Rule**, the hypothesis portfolio (`H1`–`H5`) and hierarchical physical-property decomposition were derived directly from equilibrium statistical mechanics and residual diagnostics without adapting published codebases. Once validated, we collegially acknowledge closely related foundational work in protein biophysics and mutational scanning:

- **Global epistasis / latent thermodynamic nonlinearities:** Otwinowski, McCandlish & Plotkin, *PNAS* (2018); Tareen et al. (MAVE-NN), *Genome Biology* (2022).
- **Multi-state folding & binding equilibrium models of DMS:** Faure et al. (MoCHI), *Nature* (2022); Domingo et al., *Nature* (2018); Olson, Wu & Sun, *Current Biology* (2014) (GB1 double-mutant landscape).
- **Direct 3D-contact pairwise residue couplings (Potts / DCA / epistatic contact inference):** Marks et al., *PLoS ONE* (2011); Hopf et al. (EVmutation), *Nature Biotechnology* (2017); Schmiedel & Lehner, *Nature Genetics* (2019).
- **Model-guided experimental design for protein mutagenesis:** Biswas et al., *Nature Methods* (2021); Freschlin, Fahlberg & Romero, *Curr. Opin. Biotechnol.* (2022).
