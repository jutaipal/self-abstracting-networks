# Mission Prompt — Functional Hypersphere Subtraction

- **Date (UTC):** 2026-12-31
- **Model / Reasoning Level:** Antigravity Agent (exact model ID / reasoning tier: unknown / not exposed in environment)
- **Research Branch:** `functional-hypersphere-subtraction` (branched from `origin/bidirectional-neural-hasa` @ `bdf8dd64`)
- **Research Commits:**
  - `5efe345` — Add Functional Hypersphere Subtraction core package (`san/fhs/`), `THEORY.md`, and 12/12 unit tests (`tests/test_fhs.py`)
  - `fefc0a6` — Apply Theorem 4b anisotropic noise ellipsoid, axis-periodic & split-half rare Autoseed, and SVD conditioning (13/13 unit tests)
  - `6fb7afc` — Add 9-regime falsification suite (450 runs, 5 seeds), Exps 2–4, 300-DPI figures, visually verified 4-page PDF brief, and `OPEN_WALLS.md` (`benchmarks/functional_hypersphere/`)
- **Verification:** `20/20` tests passing (`pytest tests/test_san_architecture.py tests/test_fhs.py -q`), zero-torch lazy import verified for `san` and `san.fhs`, `450` matched-budget benchmark runs (`9` regimes × `10` arms × `5` seeds) + Exps 2–4, visually verified 4-page PDF brief.

## Verbatim User Prompt

> # Mission — Functional Hypersphere Subtraction
>
> Develop a general method for removing sampling noise from trained predictive models, including neural networks, by identifying reproducible functional structure and reconstructing the computational graph around it.
>
> The ultimate objective is a model that generalises better, requires less computation and exposes more interpretable mechanisms than its parent model.
>
> ## 1. Develop the mathematical foundation
>
> Generalise SAN hypersphere subtraction from feature vectors to functions, representations, computational subgraphs and entire networks.
>
> For independently estimated functional contributions g₁ and g₂ evaluated on common independent inputs, investigate the identity
>
> (||g₁||² + ||g₂||²)/2 − ||g₁ − g₂||²/2 = ⟨g₁,g₂⟩.
>
> Under appropriate independence assumptions, this estimates reproducible squared mean contribution.
>
> Extend this to multiple replicas, correlated features, anisotropic noise, unequal sample sizes, interactions and adaptive selection.
>
> Distinguish sampling noise, optimisation noise, systematic bias and genuine alternative solutions. Investigate what can be recovered from a single trained model when independent retraining is unavailable.
>
> ## 2. Discover reproducible computational structure
>
> Compare independently trained networks in function space. Allow equivalent mechanisms to have different neurons, weights, depth and topology.
>
> Investigate Autoseed discovery of reproducible functional patterns, Layer Cake residual decomposition and HASA-directed abstraction at multiple levels.
>
> Allow combinations of individually irreproducible components to be reproducible collectively.
>
> ## 3. Reconstruct the graph
>
> Use the graph-writing research to construct alternative computational graphs implementing the reproducible mechanisms.
>
> Permit simplification, merging, splitting, replacement and invention of reusable primitives. Preserve uncertain mechanisms in reversible dormant storage or a neural residual.
>
> Investigate bidirectional feature injection between interpretable and neural components.
>
> ## 4. Attempt falsification
>
> Start with inexpensive synthetic problems with known generative structure, including:
>
> - Pure noise and reproducible confounders.
> - Rare mechanisms masked by dominant features.
> - XOR and complementary interactions.
> - Different architectures implementing equivalent functions.
> - Nested objects of different intrinsic dimensionality.
>
> Independently vary training samples and initialisation seeds. Compare against ordinary retraining, regularisation, pruning, ensembling and knowledge distillation at matched resource budgets.
>
> Measure untouched predictive performance, mechanism recovery, catastrophic errors, description length, computational cost and calibration.
>
> The decisive question is whether noise-corrected reconstruction provides value beyond simply averaging independent models.
>
> ## 5. Longer-term objective
>
> Develop a recursive process in which SAN learns to distinguish reproducible structure from sampling artefacts in its own abstractions, including its graph-writing rules and director.
>
> Explore whether this permits progressively better models as data and computation increase.
>
> Review relevant prior work, particularly noise-corrected representational similarity, cross-validated distances, model alignment, network merging, stability selection and distillation.
>
> Work independently. Choose the most promising mathematical and experimental approach. Prioritise rapid exploration, preserve negative results and avoid premature rejection of weak mechanisms.
>
> Use a separate research branch. Record prompts verbatim, commit reproducible intermediate results and leave main unchanged. Do not claim novelty or breakthroughs. Submit promising findings for independent evaluation.

## Follow-up Prompts (Closed-Loop Iterative FHS)

- **Follow-up Commit:** `7b9a30d` — Add closed-loop `IterativeFHSLoop` (`san/fhs/loop.py`), Section 6b echo-chamber vs peeling theory (`san/fhs/THEORY.md`), `14/14` unit tests, and 3-seed noisy-data closed-loop benchmark (`benchmarks/functional_hypersphere/run_closed_loop_experiment.py`, `results/closed_loop_results.json`).

> can it be done?

> OK, but can you train on noisy data, use the method and self-abstract to improve? can it be looped that way?

## Follow-up Prompt (Adaptive Random-Noise Primitives)

- **Date:** 2026-12-31
- **Model / Reasoning Level:** unknown
- **Research Branch:** `functional-hypersphere-subtraction`
- **Follow-up Commit:** `d1303302b6b3100bf73eb5ac8d99672ce64a84d4` (`d130330`) — Add adaptive random-noise primitives (`san/fhs/noise_primitives.py`), precision-weighted FHS gradient & candidate operators, `IterativeFHSLoop(noise_primitive="auto")`, Section 6c (`san/fhs/THEORY.md`), `17/17` unit tests, and 5-noise-character + 5-null-control 3-seed benchmark (`benchmarks/functional_hypersphere/run_noise_primitives_experiment.py`, `results/noise_primitives_results.json`).

> OK, can you use different noise primitives and solve (not systematic error per se, as that is signal), just random noise with different characters

## Follow-up Prompt (Composable Compound Noise & Track 2 Biological / Real-Assay Validation)

- **Date:** 2026-12-31
- **Model / Reasoning Level:** unknown
- **Research Branch:** `functional-hypersphere-subtraction`
- **Follow-up Commit:** `69fc5224fecd2c2bae9e2809b36edae22f4fdc34` (`69fc522`) — Add composable `compound_hetero_t` noise primitive (precision-whitened redescending Student-$t$), closed-loop noise refinement after Round-0 peeling, `18/18` unit tests, Track 1 compound & Negative-Binomial sequencing-count benchmark (`run_compound_noise_experiment.py`), mandatory Track 2 validation on 120-bp epistatic DNA PWM + real experimental Delaney ESOL solubility (`run_track2_bio_experiment.py`), and Wall 6 handoff in `OPEN_WALLS.md`.

> OK, go on please

## Follow-up Prompts (Coherent Language Assessment & FHS x SGL Joint Frontier Synthesis)

- **Date:** 2026-12-31
- **Model / Reasoning Level:** unknown
- **Research Branch:** `fhs-sgl-synthesis` (integrating `functional-hypersphere-subtraction` @ `69fc522` + `self-abstracting-graph-language` @ `b9e65e5`, audited alongside `sgl-recursion-cost-pilot` @ `e27a8c9`)
- **Follow-up Commit:** `3b2265a` — Synthesize FHS x SGL: solve SGL Wall 2 (`U6` alien domain `1.677 -> 0.204` via Reversible Language Fallback), SGL Wall 1 (`U3` zero-marginal dark valley `0.724 -> 0.197` via Graph-Level Split-Half Cross-Replica FHS Bilinear Scoring), Stage 3 adaptive random-noise primitives in SGL (`U2_Heteroscedastic_10x` `0.760 -> 0.342`, `U1_Impulsive_Outliers` `0.199`, `0` FP on clean & outlier nulls), and FHS Wall 6 (`DNA_MPRA_Compound_Noise` `RareE5 3.392 -> 0.667`, `OOD 1.313 -> 0.592`, `Cat% 15.13% -> 2.93%`, `0` decoys, `0` FP on `DNA_MPRA_Compound_NULL` via `cross_split_consistent_burst_gate`); add `JOINT_FRONTIER_HANDOFF.md` leaving hardest walls cleanly for stronger future models; `31/31` tests pass + zero-torch import check.

> OK, is there now coherent language that works? what are the limits?

> OK, work together with the other thread to improve, solve easy stuff first, then harder, and leave hardest to stronger models of the future if needed

## Follow-up Prompt (FHS Wall 4 Rotated 3D Tensor CP-FHS & SGL Wall 3 GPU-Leashed Continuous Parameters)

- **Date:** 2026-12-31
- **Model / Reasoning Level:** unknown
- **Research Branch:** `fhs-sgl-synthesis`
- **Follow-up Commit:** `c3bfbe3` — Break FHS Wall 4 (`S6_NestedIntrinsicDim`: `fhs_tensor3_cp_subspace` + `fhs_stein_data_subspaces` with exact closed-form `SO(3)` Givens alignment recovering all 3 rotated nested modes on 3/3 seeds, `FHS_Crystal_Tensor3CP` `ID 1.565 -> 0.975` / `OOD 3.107 -> 1.691` at 115 FLOPs, `IterativeFHSLoop_Tensor3CP` `ID 0.805 / OOD 1.480`, `FHS_BiDir_Tensor3CP` `ID 0.698 / OOD 1.311 / OOD Cat 43.7% -> 12.9%`, `0.00` nodes on `S1_PureNoise`) and SGL Wall 3 (`U7_unseen_bootstrap_percolation`, $\theta^* = 1.5$: GPU-leashed continuous parameters inside promoted macros via `with_leashed_param`, `fit_leashed_step_programs_gpu`, and continuous-parameter MDL bit tax cutting RMSE `0.7830 -> 0.1977` / `Cat 26.1% -> 0.0%` on 3/3 seeds with `0.00` terms & `0` leashed proposals on `U5` clean & outlier nulls); `33/33` tests pass + zero-torch import check.

> please go on

## Follow-up Prompt (Remaining Wall A VarPro Riemannian Refinement & Stage 8 De Novo Raw-DNA Discovery)

- **Date:** 2027-01-01 (UTC)
- **Model / Reasoning Level:** unknown
- **Research Branch:** `fhs-sgl-synthesis`
- **Follow-up Commit:** `ea24538` — Solve Remaining Wall A (`S6_NestedIntrinsicDim`: pure-NumPy/SciPy `FHSGraph.refine_continuous_subspaces` Golub–Pereyra VarPro with QR Stiefel retraction + reversible `tanh -> sin` upgrade gated on untouched `X_cf`, cutting `FHS_Crystal_Tensor3CP` to `ID 0.2476` [7.59× vs Ensemble, beating `<0.25` target with ZERO neural residual] / `OOD 0.3517` [10.16×] / `OOD Cat 0.28%` [158× drop] in `3.00` nodes at `115` FLOPs, with `0.00` nodes on `S1_PureNoise`) and Stage 8 (`RawDNA_MPRA_Compound_Noise`: zero-torch `san/fhs/sequence.py` de novo raw 120-bp ACGT motif discovery vs. 4-replica 1D-CNN ensembles, cutting OOD RMSE `1.8078 -> 0.7434` [2.43×], `RareE5 3.7341 -> 0.9457` [3.95×], `OOD Cat 34.60% -> 5.47%` [6.33×] at 313× less FLOPs, recovering `14.0/15` true TF motifs with `0.00` decoys, `0.00` active nodes on `RawDNA_PlantedMotifs_NULL`, and `0.0` motifs / `0.00` active nodes on `RawDNA_RandomACGT_NULL`); `35/35` unit tests pass + zero-torch import check.

> please continue to develop this

## Follow-up Prompt (Autonomous 2h–4h Cross-Thread Unified Zero-Torch `san.lang` Synthesis Marathon)

- **Date:** 2027-01-01 (UTC; 03:56–05:57 UTC)
- **Model / Reasoning Level:** unknown
- **Research Branch:** `fhs-sgl-synthesis` (read-only cross-thread sync with `origin/rsgl-v05-theory-and-real-graphs` @ `ffd200b`, `origin/rsgl-v06-se3-protein-and-belief-dag` @ `11f6662`, `origin/self-abstracting-lang-v4` @ `4d0e91a`, `origin/self-abstracting-lang-v5` @ `0b4b35c`)
- **Verified Commits:**
  - `742df13` — Pillar 1 & 2: Unified zero-torch IR (`san/lang/ir.py`: contractivity-certified 1- & 2-reg nonlinear Newton-IFT `FIXPOINT` + 3-param vector leashes, 51.8×–117.4× RMSE drop, 9.7× under spikes, 0/10 null FD) & reconvergent-fanout Boolean DAG BP (`san/lang/dag_logic.py`: exact 4-NAND/8-NAND XOR, depth-119 `R²=0.953`, `Cat 17.8%->0.11%`, 0/5 null FD).
  - `0b7a194` — Pillars 3, 6, 7: Real ESOL TopoCycle Crystal (`san/lang/molecular.py`), 100% Church–Rosser confluent E-Graph compiler (`san/lang/egraph.py`: -66.1% MDL bits, -66.7% FLOPs), & Robust FHS VC-EB (`san/lang/multitask_eb.py`: rescues Gaussian VC-EB 0% to 60–100% under spikes/10× hetero/compound at 0.0% FWER).
  - `c8cb37c` — Pillars 4, 5, 8, 9: De novo continuous variable-length DNA PWMs (`san/fhs/sequence.py`), polymorphic 180-task lifelong stream (`san/lang/lifelong_director.py`), matrix-free `O(K|E|)` Chebyshev-Bessel + deflated Lanczos spectral scaling (`san/lang/spectral.py`: 27.2× faster at `V=2,000`, `V=10,000` in 577 ms, 8-attack falsification battery), & SE(3) protein biophysics (`san/lang/se3_geom.py`: `SO(3)xR³` err `9.51e-12`, `WT->WT=0.0000`, unseen-domain `R²=+0.9995`, frozen cross-assay Boltzmann transfer `R²=+0.9891`, 0/5 null FD).
  - `c8da928` — Complete synthesis resolution & dual-audience reporting: P10 zero-template grammar-evolved `k=2` coupled nonlinear AST `FIXPOINT` (`san/lang/coupled_ast_fixpoint.py`: `R²=0.990–0.999`, `50/50` unstable pruned, `0/10` null FD); P2B cycle guard & ISCAS-85 `.bench` parser; P3B/3C/W6 3/3 real MoleculeNet sweep (5,970 real molecules, zero RDKit, 5 distinct Bemis-Murcko splits each: pure-symbolic pH-7.4 Electronic Crystal v2/v3 beats 16-ch MPNN on Lipophilicity `0.8861` vs `0.9193` [0 NN, 102× faster] & FreeSolv `1.8384` vs `1.9380`; W6 nested untouched `val_confirm` Fluid gating sweeps 3/3: ESOL `0.7945` [`R²=+0.8504`], FreeSolv `1.4404` [`R²=+0.7495`, 2.45× lower Cat%], Lipophilicity `0.8603` [`R²=+0.5098`], `0/40` shuffled-label null FD); P4B unified DNA confirmation MDL selector (`0/6` null FD); P5B 4-dim structural-signature + VoI one-shot template lifelong router (`88.2%` solve, `53.7%` fast reuse, `4.57×` matched wall speedup / `5.81×` fewer ridge solves, `+0.021` ESOL `R²`, `0/36` null FD); 3 visually QA'd 300-DPI figures, 4-page Research Brief PDF (`benchmarks/unified_language/Unified_Self_Abstracting_Language_Report.pdf`), `TECHNICAL_REPORT.md`, and updated `JOINT_FRONTIER_HANDOFF.md`. Total matched null controls: `0 / 159 (0.0%)` FD; `49/49` pytest passing; strict zero-torch core (`70` public symbols).

> OK, continue to work on the language with the other threads autonomously, branch predict if needed, min 2 h  max 4h
