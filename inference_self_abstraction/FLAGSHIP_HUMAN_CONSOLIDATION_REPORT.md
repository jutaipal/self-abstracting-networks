# Flagship Real Human Genomics Consolidation Report (Option B)

**Branch:** `inference-time-self-abstraction` (paired with `unified-self-abstractor-api@55d20b6`)  
**Date:** 2026-12-30  
**Artifacts:**
- Consolidated primitives module: `unified-self-abstractor-api@55d20b6:self_abstractor_theory_primitives.py` (`16/16` unit tests passing including `test_bit_for_bit_default_invariance`)
- Benchmark script: [`benchmark_flagship_human_consolidation.py`](benchmark_flagship_human_consolidation.py)
- Raw JSON results: [`runs/flagship_human_consolidation/flagship_human_consolidation_results.json`](runs/flagship_human_consolidation/flagship_human_consolidation_results.json)
- Visually verified 300-DPI figure: [`figures/flagship_human_consolidation.png`](figures/flagship_human_consolidation.png) ([PDF](figures/flagship_human_consolidation.pdf))

---

## 1. Executive Summary

We consolidated the Lean-4-verified primitives across `inference-time-self-abstraction` (75 theorems) and `music-kolmogorov-wormhole` (34 theorems) into `unified-self-abstractor-api@55d20b6` and immediately pressure-tested the combined stack **de novo (ZERO known PWMs!)** on real human regulatory DNA (`MISSION.md`'s flagship biological target):
- **Real Human `K562 lentiMPRA`** (official chromosome folds 1–8 train `24,000`, fold 9 val `4,000`, fold 10 held-out test `6,000`; 200-bp cores),
- **Real Human `Kircher 2019 / CAGI5` Saturation Mutagenesis VEP** (**ALL 15,341 ref-verified SNVs**: `7,150` K562 + `8,191` HepG2, zero-shot 1-bp $\widehat{\Delta y}$),
- **1-bp Neutral Random-Flank Clutter Audit** (`1,000` random-background SNV pairs),
- **Real Human `K562 → HepG2` Cross-Cell Online ITSA** (`4,000` held-out HepG2 fold-10 enhancers + `4,000` K562 stationary-null stream).

![Flagship Real Human Consolidation Benchmark](figures/flagship_human_consolidation.png)

---

## 2. Headline Results & Honest Boundaries

### Part A — Real Human `K562 lentiMPRA` (Fold 10) + `CAGI5` K562 (`7,150` SNVs) + Neutral Flank Clutter

| Model (Zero Known PWMs) | K562 Fold-10 $R^2$ ($r$) | CAGI5 K562 Pearson $r$ | CAGI5 K562 Spearman $\rho$ | Norm. Neutral Clutter ($\downarrow$) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Additive_4mer_Ceiling` | `0.1931` (`0.4397`) | `0.1402` | `0.1271` | `0.1798` | `138` |
| `Blackbox_DilatedCNN` | **`0.4515`** (`0.6804`) | `0.2167` | `0.1753` | `0.1671` | `73,345` |
| **`FluidWormhole_PureCrystal`** | **`0.4253`** (`0.6523`) | **`0.2789`** | **`0.2238`** | **`0.1347`** | **`2,594` (`28.3×` < CNN)** |
| `FluidWormhole_HyperspherePWM` | `0.3950` (`0.6286`) | `0.2682` | `0.2073` | `0.1544` | `2,374` |
| `FluidWormhole_BlindShrink_Ablation` | `0.3104` (`0.5667`) | `0.1891` | `0.1348` | `0.1593` | `1,881` |
| `FluidWormhole_CrystalPlusTail` | `0.4255` (`0.6531`) | `0.2781` | `0.2241` | `0.1336` | `18,755` |

- **Landmark VEP & Clutter Win (De Novo, Zero Known PWMs):** Crystallizing through a train-only Fluid Wormhole and **dropping the neural weights completely** into `FluidWormhole_PureCrystal` (`2,594` params, `28.3×` smaller than `Blackbox_DilatedCNN`) retains **`94.2%`** of the 73k CNN's 200-bp sequence $R^2$ (`0.4253 vs 0.4515`, `+0.2322` over the `Additive_4mer_Ceiling`) while **crushing `Blackbox_DilatedCNN` on zero-shot real human `CAGI5` K562 1-bp SNV VEP**:
  - **Pearson $r$: `0.2789` vs `0.2167` ($\Delta r = +0.0622$, paired bootstrap $p = 8.57 \times 10^{-10}$; `+0.1387` over Additive, $p = 1.76 \times 10^{-34}$)**,
  - **Spearman $\rho$: `0.2238` vs `0.1753` (`+27.7%` relative rank-VEP gain)**,
  - **Neutral Flank Clutter: `0.1347` vs `0.1671` (`-19.4%` cleaner 1-bp SNV predictions)**,
  - **Strict 5× Label-Permuted Real K562 Null Control:** **`0.0%` FWER (`0/5` false acceptances)**.
- **Zero-Shot Cross-Cell `CAGI5` HepG2 VEP (`8,191` Real Human SNVs):** The exact same `2,594`-param K562-trained `FluidWormhole_PureCrystal` achieves **`r = 0.2356`** on all 8,191 unseen HepG2 SNVs vs **`0.1868`** for `Blackbox_DilatedCNN` (**`+0.0488 r`, `+26.1%` relative VEP gain**!).

### Honest Boundaries & Negative Findings Preserved (`AGENTS.md`)

1. **Domain Scope of Conformal Hypersphere Noise-Push-Out (`conformal_hypersphere_denoise`):**
   - Proved in `music-kolmogorov-wormhole` (Part 9) for **discrete count-space excess matrices** with an explicit null shell. Applying `l1_soft` shrinkage heuristically to gradient-trained continuous conv PWM weights (`FluidWormhole_HyperspherePWM`: `R²=0.3950, CAGI5 r=0.2682`, still beating CNN `0.2167`) or blindly to correlated Ridge weights without refitting (`FluidWormhole_BlindShrink_Ablation`: `R²=0.3104, CAGI5 r=0.1891`) degraded performance relative to un-shrunk `FluidWormhole_PureCrystal`. **Design rule:** apply Conformal Hypersphere strictly in count/excess space (before continuous fitting), never as post-hoc unrefitted shrinkage on correlated Ridge weights.
2. **Cross-Cell `K562 → HepG2` Online ITSA (`UniversalVilleSwitch`, Part B):**
   - **Null safety verified:** On the 4,000-sequence stationary `K562` stream, `Continuous_TTT` degraded $R^2$ (`0.4292 → 0.4224`, `-0.0068`), whereas **`UniversalVille_Hard` & `UniversalVille_BayesSwitch` had `0` false triggers and exact `0.0000` degradation (`R² = 0.4292`)**.
   - **Cross-cell limit:** On held-out `HepG2` (`4,000` sequences), `UniversalVille_Hard` detected the cell-type shift at $t = 83$ and beat `Continuous_TTT` (`0.2234 vs 0.2195`, late `0.2246 vs 0.2179`), **but** online reweighting of 32 frozen K562-discovered motifs could not surpass `Static_K562` (`0.2265`) because liver-specific TFs (`HNF4A`, `HNF1A`, `FOXA`) are absent from a K562-only de novo vocabulary—directly confirming `flagship`'s `practice4_human_3cell_conditional_mu` finding that cross-cell adaptation requires a shared multi-cell TF alphabet.
3. **Zero-Label Routing When Tier-0 Already Approaches Tier-1 (Part C):**
   - When Tier-0 (`FluidWormhole_PureCrystal`, `R²=0.4253`) already captures `94.2%` of Tier-1 (`Blackbox_DilatedCNN`, `R²=0.4515`), `Magnitude_Only` (`AURC_R2 = 0.4422`) slightly edges `ZeroLabelCollisionRouter` (`0.4371`) and `Random` (`0.4388`) on K562 fold 10. Zero-label collision routing delivers its largest gains when Tier-0 is a fast low-capacity crystal with sharp structural blind spots (as on Dyck-2 AST, Mozart/Haydn quartets, and Epistatic `PWM500`).
