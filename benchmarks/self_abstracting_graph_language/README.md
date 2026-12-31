# Self-Abstracting Recursive Graph Programming Language (GPU + Hypersphere Subtraction)

Implementation and controlled empirical evaluation of a **recursively self-abstracting, strictly reversible graph programming language** in which any discovered computational graph (`GraphProgram`) can be promoted into a first-class reusable primitive (`GraphPrimitive`, Level 0 $\to$ 1 $\to$ 2 $\to$ 3...), executed in parallel on CUDA GPUs, and gated by **Exact Graph Hypersphere Subtraction** and untouched `val_confirm` Two-Part Kraft–MDL.

## Components
- [`graph_lang.py`](graph_lang.py): Typed DAG IR (`GraphProgram`, `GraphNode`), recursive `GraphPrimitive` promotion (`promote`, `demote`, `inline_expand`, `checkpoint`, `rollback`), algebraic redundancy filtering, cut-subgraph extraction, and bottom-up structural rewriting.
- [`gpu_executor.py`](gpu_executor.py): Global common-subexpression elimination + topological wave-batched PyTorch CUDA execution (**7,985 subroutines/sec on RTX 3060, 20.7× speedup over CPU**) and batched **Exact Graph Hypersphere Subtraction** (`hypersphere_score_batch_gpu`).
- [`hasa_lang_learner.py`](hasa_lang_learner.py): Coupled `LanguageLearner` (cross-task Two-Part MDL subgraph promotion across preserved Top-$K$ alternative solutions) + `SearchPolicyLearner` (conditional policy $\pi_\theta(\text{op} \mid \psi)$) + `HASAGraphProgramSolver`.
- [`tasks.py`](tasks.py): 2-stage training curriculum (`T1`–`T6`) + 6 genuinely unseen transfer, scale-shift, negative-control, pure-null, and alien boundary tasks (`U1`–`U6`, $V = 48\text{--}64$).
- [`run_language_benchmark.py`](run_language_benchmark.py) & [`test_self_abstracting_graph_language.py`](test_self_abstracting_graph_language.py).
- Visual brief: [`Self_Abstracting_Graph_Language_Report.pdf`](Self_Abstracting_Graph_Language_Report.pdf) · Raw tables: [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv), [`results/benchmark_results.json`](results/benchmark_results.json).

## Controlled Factorial Results (5 Seeds, NVIDIA RTX 3060 CUDA)

| Unseen Task | Fixed 1× | Fixed 6× Compute | Fixed + Learned Search | Learned Lang (Uniform) | **HASA Full (Lang+Search)** | OOD/Test Cat% (F6× $\to$ Full) | Full Evals / MaxL | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `U1_unseen_4hop_go_reach` (7×7) | 0.807 | 0.741 | 0.802 | **0.200** | **0.200** ($R^2=0.97$) | 20.7% $\to$ **0.0%** | **256** / L2 | **Clean win (24× fewer evals, 4× RMSE)** |
| `U2_unseen_damped_biharmonic` ($V=64$) | 0.575 | 0.358 | 0.630 | 0.264 | **0.252** ($R^2=0.99$) | 2.2% $\to$ **0.2%** | 1024 / L2 | **Clean win (#1 of 6 arms)** |
| `U3_unseen_masked_wave_cross` | 0.830 | **0.755** | 0.897 | 0.794 | 0.810 ($R^2=0.38$) | 13.1% $\to$ 12.9% | 1024 / L1.6 | **Wall (see OPEN_WALLS.md)** |
| `U4_unseen_pointwise_nonrec` (Neg. Ctrl) | 0.204 | 0.223 | 0.204 | 0.204 | **0.204** ($R^2=0.99$) | 0.0% $\to$ **0.0%** | 768 / **L0** | **Clean win (0 graph recursion)** |
| `U5_pure_noise_null` | 1.004 | 1.004 | 1.004 | 1.004 | **1.004** (0 terms) | 4.8% $\to$ 4.8% | 1024 / L0 | **Clean win (100% HS stripped, 0% FD)** |
| `U6_unseen_alien_max_spread` | 1.561 | 1.576 | **1.536** | 1.626 | 1.626 ($R^2=0.01$) | 42.4% $\to$ 46.9% | 1024 / L0 | **Honest boundary (+4% vocab tax)** |

- **Exact Reversibility:** Across all 5 seeds, `max|eval(P_top) - eval(inline_expand(P_top))| == 0.00e+00` and `max|eval(P_top) - eval(demote(P_top))| == 0.00e+00`.
- **Graph Hypersphere Subtraction:** Strips **100.0%** of pure-noise GPU candidates on `U5` and **50.7%–98.6%** of noisy candidates across `U1`–`U6` before `val_screen` ridge fitting (vs. `0.1%` in `Abl_NoHypersphere_1x`).

## Reproducibility

```bash
bash benchmarks/self_abstracting_graph_language/replay.sh
```
