# TFin3D C=10 Differentiable Footprint Co-Occupancy Evaluation (`vep_game`)

Evaluates the PyTorch `C = 10` 3D-footprint Boltzmann co-occupancy layer ([`footprint_layer.py`](footprint_layer.py), ported from `jutaipal/TFin3D` `pfmc2-boltzmann-pytorch` `ba27f5a`) through our unified four-cell Native + GAME evaluator across three benchmarks ([`run_footprint_benchmark.py`](run_footprint_benchmark.py)).

## 1. Synthetic DNA 3D Co-Occupancy VEP (`vep_3d_cooccupancy_unseen_pairs`)

80-bp DNA sequences embedded with 8 real human TF PFMs from `TFin3D` `atlas_v03_compact.json` (`6` major-groove + `2` minor-groove), strictly holding out 10 unseen TF pairs for test + 1-bp causal & chance-gain-filtered neutral SNVs. Occupancy-gated Boltzmann competition (`w_comp = sigmoid(a) * exp(a)`, `raw_kappa = -1.5`):

| Model | Params | Fit (s) | Seq $r$ | Seq $R^2$ | SNV $r$ | SNV slope $\beta$ | Neutral SNV RMS | Null/Causal SNV Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `additive_pwm` | 33 | 1.2 | 0.843 | 0.705 | 0.925 | 0.675 | 0.0243 | 0.0020 |
| `overlap_1d_boltzmann` | 34 | 2.8 | 0.880 | 0.769 | 0.954 | 0.712 | 0.0250 | 0.0020 |
| `unconstrained_cnn` | 5,817 | 3.4 | 0.893 | 0.797 | 0.956 | **0.965** | 0.0218 | **0.0008** |
| **`tfin3d_c10_frozen`** | **41** | 10.1 | **0.909** | **0.820** | **0.974** | 0.750 | **0.0215** | 0.0014 |
| **`tfin3d_c10_anchored`** | 625 | 11.3 | **0.910** | **0.820** | **0.974** | 0.750 | **0.0215** | 0.0014 |

*(Ungated `raw_kappa = 1.0` run in `footprint_benchmark_v1_ungated.log` achieved even higher `tfin3d_c10_frozen` Seq $R^2 = 0.849$ and `SNV_r = 0.966`, vs. `0.793` for 1D overlap and `0.797` for the 5,817-param CNN.)*
- **Native == live localhost GAME HTTP equivalence:** `max_pred_diff = 0.0`, `max_metric_diff = 0.0`.

## 2. Real Experimental Sahu (`exp_sahu_signal_vs_shuffle`, 48 fixed Tier-1 human TF PFMs, 2,000 seqs)

| Model | Params | AUROC | AUPRC | `dinuc_full` $\Delta$AUROC |
|---|---:|---:|---:|---:|
| `additive_pwm` | 193 | 0.6867 | 0.6963 | -0.2427 |
| **`overlap_1d_boltzmann`** | 194 | **0.6880** | **0.6999** | -0.2472 |
| `tfin3d_c10_frozen` | 201 | 0.6747 | 0.6885 | -0.2083 |
| `tfin3d_c10_anchored` | 3,705 | 0.6747 | 0.6885 | -0.2083 |
| `unconstrained_cnn` | 34,657 | 0.7900 | 0.7953 | **-0.1012** (still 0.689 after full dinuc shuffle!) |

- **Honest negative finding on raw Sahu:** Occupancy gating improved both 1D (`0.6704 -> 0.6880`) and 3D `C=10` (`0.6677 -> 0.6747`) over the ungated run (`footprint_benchmark_v1_ungated.log`), and `overlap_1d_boltzmann` slightly edged `additive_pwm`, but 3D `C=10` still trailed `additive_pwm` by `-0.012` AUROC on this single-seed 48-TF signal-vs-shuffle subset.
- **Diagnostic catch from our redraw scorecard:** `unconstrained_cnn` retains `0.689 AUROC` even after full dinucleotide shuffling (`dinuc_dAUROC = -0.101`), showing most of its apparent lead over fixed PFMs is dinucleotide/composition shortcutting rather than motif grammar.

## 3. Real Experimental DREAM Demo (`exp_dream_demo`, measured yeast expression, 32 learned filters, no PDB prior)

| Model | Params | Fit (s) | Seq $r$ | Seq $R^2$ |
|---|---:|---:|---:|---:|
| `additive_pwm` | 1,537 | 13.5 | 0.557 | 0.305 |
| `overlap_1d_boltzmann` | 1,538 | 37.2 | **0.559** | 0.306 |
| **`c10_denovo_boltzmann`** | 3,881 | 138.0 | 0.556 | **0.308** |
| `unconstrained_cnn` | 24,529 | 32.7 | 0.500 | 0.180 |

- **Honest reading:** On real yeast promoter demo data (32 de novo filters, single seed), occupancy-gated `c10_denovo_boltzmann` (`R² = 0.308`) and `overlap_1d_boltzmann` (`0.306`) match/edge `additive_pwm` (`0.305`) and strongly avoid the severe overfitting of `unconstrained_cnn` (`0.180`), but show no large gain yet at this small demo scale (`5,197` sequences, 1 seed). Multi-seed runs on full quantitative Sahu (all 159 motifs) and full DREAM (with official measured SNV pairs!) are required before drawing claims on experimental data.
