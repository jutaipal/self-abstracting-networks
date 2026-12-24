# Twin-replica feedback, Matrix Hasse Cover, and Track 2 `PWM500 v2` (`recurrent-abstraction`)

Six verbatim user prompts from an Antigravity session on 2026-12-23 (19:56–23:50 UTC; raw metadata timestamps `-08:00`). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 6 |
| Recorded timestamps | 6 |
| Marked fragments | 0 |
| Research branch | `recurrent-abstraction` |
| Base | `main` at `de80cde431746abb20ec38475cdeb855c151ae24` |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

Reviewed progress across the repository branches, designed the minimal matrix-based `TwinFeedbackNet` combining parallel twin replicas on disjoint data halves, exact fast VarPro readout with multivariate residual whitening, zero-grounded cross-replica gating, shared/private RRR decomposition, full-rank excess-covariance residual feedback, Huber-robust ridge, and reversible two-level Matrix Hasse Cover; executed two 12-seed fresh paired Track 1 sweeps (v1: 636 fits across 6 scenarios; v2: 768 fits across 8 scenarios including rare TF-family Hasse benchmarks); then merged `vep-game-benchmarks` and ported `twin_v2_2h_hasse` to Track 2 DNA sequences (`PWM500 v2` + live Native/GAME HTTP equivalence + audited 14-fit CPU smoke preflight + resumable RTX 3060 GPU launcher).

| Commit | Content |
|---|---|
| `76b3940` | Track 1 v1 `TwinFeedbackNet` prototype, matched baselines, ablations, unit tests, 12-seed paired results (`raw.tsv`, `summary.tsv`, `paired.tsv`), and `README.md` |
| `98b4183` | Track 1 v2 Huber-robust ridge, disjoint $K$-fold check, reversible two-level Matrix Hasse Cover, rare-family scenarios (`family_hasse_low_n`, `family_hasse_perm`), and blind 12-seed confirmatory results (`results_v2/`) |
| `deaaff4` | Merge `vep-game-benchmarks` (`PWM500 v2` + 4-cell VEP/GAME evaluator) into `recurrent-abstraction` for Track 2 |
| `8ce78de` | Track 2 `TwinHasseSeqNet`, shared `matrix_ops.py`, imperfect partial prior bank, 6/6 unit + live Native/GAME HTTP equivalence tests (`max_diff = 0.0`), audited 14-fit CPU `smoke` preflight + resume verification, `README.md`, and resumable RTX 3060 `launch.sh` |

RTX 3060 GPU `pilot` and `full` runs for Track 2 remain pending on the workstation.
