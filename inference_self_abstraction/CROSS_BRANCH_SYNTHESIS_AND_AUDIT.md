# Cross-Branch Consolidation & Formal Theory Audit (2026-12-30)

This audit maps the verified theoretical and empirical achievements across the active `self-abstracting-networks` branches as of 2026-12-30, identifying what has been consolidated into `unified-self-abstractor-api@55d20b6` and highlighting honest boundaries.

---

## 1. Machine-Checked Lean 4 Proof Inventory (~140+ Theorems, Zero `sorry`)

| Branch | Lean File(s) | Theorems | Core Results Formalized |
| :--- | :--- | :---: | :--- |
| `inference-time-self-abstraction@7a2b1a2` | `InferenceSelfAbstraction.lean` (24), `PingPongAndFluidCrystal.lean` (18), `WormholeFluidAndRoleTheory.lean` (16), `RegimeAndSingularPhaseTheory.lean` (17 incl. helper) | **75** | Anytime telescoping-Kraft ping-pong guard; 4-way controller; isotropic + spectral $d_{\mathrm{eff}}$ + singular Watanabe RLCT Fluid-vs-Crystal phase boundary; Laws 1–3 (Transient Fluid Wormhole, Zero-Val-Peeking Warp Kraft, Role-Ambiguity Gauge & $S_{\mathrm{clash}}$); Universal Ville E-Process 3-way crossover; Correlated Covering-Net Kraft. |
| `music-kolmogorov-wormhole@e890128` | `WormholeTheory.lean` (Parts 1–9) | **34** | $PH_0$ sublevel-set barriers, pricing walls, Hierarchical Layer-Cake Abstraction, Per-Layer Auto-Abstraction Gate, and **Conformal Hypersphere Noise-Push-Out** (`-DwarningAsError=true`). |
| `autoseed-math-lean4@0a23466` | Positive & Negative Autoseed proofs | **31** | Mathematical foundations of signed positive/negative Autoseed feature discovery. |
| `particular-algorithm-objective@5343db1` | Four-return counterexample & hierarchy | — | Correspondence ambiguity & conditional residual hierarchy tests. |

---

## 2. Consolidated Reusable API Surface (`unified-self-abstractor-api@55d20b6`)

All 16 unit tests in `test_unified_self_abstractor_api.py` pass, preserving **100% bit-for-bit default invariance** (`test_bit_for_bit_default_invariance`):
- **`warp_gate="kraft"` & `kraft_warp_margin_bits`** (Law 2): opt-in zero-val-peeking landscape-homotopy warp & Warp-11 rollback guard.
- **`ZeroLabelCollisionRouter`** (Wall 4 + Law 3): exact symmetric clash $S_{\mathrm{clash}} = 2\min(C_+, C_-)$, unsupervised SignedAutoseed craters, conformal clean-null calibration.
- **`conformal_hypersphere_denoise`** (`music-kolmogorov-wormhole` Part 9): conformal soft-thresholded hypersphere noise-push-out (`l1_soft` / `l2_ball`, intended for count/excess matrices).
- **`UniversalVilleSwitch`** (Wall 2): exact anytime Ville mixture-martingale e-process (`hard_ville_triggered` & `bayes_shift_weight`, discrete + Gaussian).
- **`SpectralRLCTPhaseSwitch`** (Wall 6): spectral effective-dimension $d_{\mathrm{eff}}$ + singular Watanabe RLCT Fluid-vs-Crystal phase selector.
- **`CoveringNetKraftGate`** (Wall 5): correlated $\epsilon$-covering-net Kraft threshold sharpening.

---

## 3. Cross-Branch Empirical Highlights & Honest Scope Map

| Domain / Track | Branch | Key Verified Result | Honest Boundary / Limitation |
| :--- | :--- | :--- | :--- |
| **Flagship Human Regulatory DNA + CAGI5 VEP (supplied 160–173 TFs)** | `flagship@3a72d37`, `pilot/foundation-c176-173tf@1031cdf` | Fiber-seq ModDrop `BCE=0.33634, bp_r=0.7245`; CAGI5 `15.3k` cross-chrom $p=3.6\times 10^{-21}$; 3-cell conditional $\mu$ `WTC11_N250 R²=+0.2428` (`+39%` vs pure LegNet); GAME diff `0.00e+00`. | Requires curated 64–173 TF PFMC2 biophysical priors (`TFin3D`). |
| **De Novo Human K562 lentiMPRA + CAGI5 (`15.3k` SNVs, ZERO known PWMs)** | `inference-time-self-abstraction` (Option B) | `FluidWormhole_PureCrystal` (`2,594` params, `28.3×` < CNN) beats 73k `Blackbox_DilatedCNN` on zero-shot **K562 CAGI5 `r=0.2789 vs 0.2167` ($p=8.57\times 10^{-10}$, $\rho=0.2238 vs 0.1753$)** AND **HepG2 CAGI5 `r=0.2356 vs 0.1868`**, cuts neutral flank clutter `-19.4%`, `0/5` permuted-null FWER. | Trails 73k CNN slightly on 200-bp aggregate $R^2$ (`0.4253 vs 0.4515`); blind `l1_soft` Hypersphere shrinkage hurts correlated continuous Ridge weights; K562-only motifs lack HepG2-specific TFs (`HNF4A`/`FOXA`) for online cross-cell lift. |
| **Real Protein 3-State DMS + Blind 3D PDB Contacts** | `inference-time-self-abstraction` (Wall 3) | 3-state folding+binding ITSA flips blind Top-20 `< 8 Å` PDB contact precision `15%→50%` (`GRB2-SH3`, $p=0.027$), `25%→55%` (`PDZ3`, $p=2.6\times 10^{-4}$), `65%` (`GB1`, $p=1.7\times 10^{-4}$), `0/3` null FP. | At small $N$ (`PDZ3`, 5k doubles), trades `-0.022` early causal $R^2$ for `2.2×` contact precision. |
| **Real Domainome Paralogs & Mozart/Haydn Quartets** | `inference-time-self-abstraction` (Wall 2) | Universal Ville E-Process cuts null FWER `9.0%→1.0%` (`0.0000` null drift vs TTT `-0.0095`/`+0.0200b`), beats TTT on `rare_RMSE` (`1.307 vs 1.308` PF00046; `1.435 vs 1.444` PF00096). | Short ~60-bar movements hit the irreducible Shannon-Ville horizon $\tau/D_{\mathrm{KL}} \approx 54\text{--}115$ bars. |
| **Epistatic `PWM500` & Symbolic `3-XOR + 4-AND` + Dyck-2 AST** | `inference-time-self-abstraction` | Raw-DNA `PWM500` PureCrystal beats 40.9k CNN (`0.333/0.346 vs 0.316`, `86×` smaller); `3-XOR + 4-AND` exact `3/3` recovery at `4` params (`4,960×` < MLP, `R²=0.9755 vs 0.9696`); Dyck-2 AST $p_{T0}$-gated zero-label router cuts `Err@30%` `13.0%→8.8%`. | On K562 where Tier-0 Crystal already hits `94%` of CNN $R^2$, zero-label collision routing ties `Magnitude_Only`. |
| **Music & Creative Layer-Cake / Hypersphere-ADM** | `signed-recursive-autoseed@215a4ad`, `visionary-creativity@2b24d34` | Count-space `Hypersphere-ADM` zeroes `83.2%` noise and boosts music Top-1 `+4.9%` (`AUC 0.737`); `layer_cake v0.1.7` benchmarked across 68 blind ratings. | Conformal hypersphere push-out requires discrete count/excess null shells (confirmed by our negative continuous-Ridge ablation). |
| **Adversarial Self-Abstractor & Extraction** | `adversarial-self-abstractor@71a8911`, `adversarial-self-extraction@e7bd2dc` | Native Bernoulli-BCE Kraft router (`10/10` pytest, `K562 R²=0.377 vs 0.340` CNN, `GP5d AUC=0.562`); ASE `gate_mode="kraft"` (`3/3` pytest). | Low-GC `GP5d` OOD sits below the exact `12.6b` Kraft detectability floor (`7.4b` signal). |
