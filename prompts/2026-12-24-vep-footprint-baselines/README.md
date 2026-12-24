# TFin3D C=10 Differentiable Footprint Co-Occupancy Baselines

Three verbatim research-relevant prompts (plus clarifying answers) from an Antigravity session on 2026-12-24 (09:05–16:01 UTC; raw timestamps `-08:00`). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 4 |
| Recorded timestamps | 4 |
| Marked fragments | 0 |
| Research branches | `jutaipal/TFin3D` `pfmc2-boltzmann-pytorch` (`ba27f5a`); `jutaipal/self-abstracting-networks` `vep-footprint-baselines` (`08924dc`) |
| Bases | `TFin3D` `pfmc2-footprint` (`277b988`); `self-abstracting-networks` `vep-game-benchmarks` (`35e0b63`) |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

1. Reviewed `TFin3D` `pfmc2-footprint` (`fe18222` & `277b988`), implemented PyTorch `C = 10` Boltzmann steric partition normalization + prior-anchored L2 regularization + compact 159-motif atlas export (`TFin3D` commit `ba27f5a`), and re-ran the 8-TF unseen-pair pilot.
2. Bridged the compact `TFin3D` `C = 10` footprints into `benchmarks/vep_game/` (`self-abstracting-networks` commit `08924dc`), comparing `additive_pwm`, `overlap_1d_boltzmann`, `tfin3d_c10_frozen`, `tfin3d_c10_anchored`, and `unconstrained_cnn` across DNA-level 3D co-occupancy VEP (with 1-bp SNVs + GAME HTTP equivalence), real Sahu signal-vs-shuffle, and real DREAM demo (preserving both positive and negative findings and ungated vs. occupancy-gated ablations).
