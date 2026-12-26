# Track-1 Benchmark: Contractive Cyclic Equilibrium (Boltzmann DEQ) & Alternating Wake–Sleep ("Drunken AI")

Falsifiable Track-1 benchmark testing whether a **dampened cyclic equilibrium layer** (`monDEQ`, exact Implicit Function Theorem gradients verified `< 1e-5` against finite differences) and **alternating relaxed-path/noisy wake–sleep cycles ("drunken AI")** improve de novo sequence-to-expression prediction, 1-bp SNV calibration, neutral-flank clutter, 3-TF displacement cascades, and rare-motif recovery.

## Ground-Truth Physical Simulator (`run_benchmark.py`)

- **Exact thermodynamic Boltzmann partition function** on $L = 10$ bp DNA sequences ($k = 4$ bp motifs, $P = 7$ positions, $4 \times 7 = 28$ micro-sites):
  - `TF0` (Activator A): `ACGT`, $\alpha = +2.0$
  - `TF1` (Repressor B): `CGTA`, $\alpha = -2.5$
  - `TF2` (Activator C): `ATAC`, $\alpha = +2.2$
  - `TF3` (Rare/weak Activator D): `TTGG`, $\alpha = +1.8$ (present in only ~10% of sequences, weaker binding threshold)
- **Hard 3D steric exclusion (`|p_i - p_j| < 4`) + cooperativity (`+1.5` for A–C at spacing 4):** Creates an exact **3-TF displacement cascade** on `ACGTATAC` (`A(0..3)` clashes `B(1..4)`, `B(1..4)` clashes `C(4..7)`, while `A` and `C` co-bind; ground-truth 3-body epistasis `= -0.949`).
- **Strict leakage hygiene:** Zero sequence overlap between training ($N = 280$, $\sigma = 0.15$), held-out test ($N = 240$), and independent 1-bp SNV / 3-TF cascade / rare-TF3 intervention probes; includes a shuffled-target null control.

---

## Results

### Pilot 1: De Novo Raw DNA with Plain SGD + Factorised `W = U * V` (`results.json`, 4 seeds)

| Model | Test MSE | SNV $r$ | Flank Clutter | 3TF-Epi MAE | Rare TF3 Ratio |
|---|---:|---:|---:|---:|---:|
| `unconstrained_cnn` (8 filters + 16-unit MLP) | `1.3236` | `0.4177` | `0.4248` | `1.4367` | `0.1483` |
| `pairwise_steric` | `0.8768` | `0.6307` | `0.3663` | `1.5969` | `0.3230` |
| `cold_start_deq` | `0.8547` | `0.6358` | `0.3619` | `1.6159` | `0.3296` |
| `warm_boltzmann_deq` | `0.8807` | `0.6235` | `0.3722` | `1.5990` | `0.3334` |
| `sleep_drunken_deq` (noisy filters + lateral) | `1.0487` | `0.6050` | `0.4044` | `1.5991` | `0.3591` |
| `shuffled_target_null` | `2.0975` | `0.0543` | `0.1218` | `1.4871` | `0.0164` |

**Diagnostic takeaway from Pilot 1:** Spatial lateral architectures decisively beat the unconstrained CNN (`TestMSE` `0.855` vs. `1.324`, `SNV r` `0.636` vs. `0.418`, `RareTF3` `0.33–0.36` vs. `0.148`), **but** all lateral models stalled on `3TF-Epi` (`~1.60`) because plain SGD on small-init `U * V` got stuck near the pitchfork saddle at `W = 0`—and adding noise directly to already-learned motif filters in `sleep_drunken_deq` degraded MSE (`1.049`) even while nudging `RareTF3` highest (`0.359`).

### Diagnostic Follow-Up (`run_diagnostic.py` → `diagnostic_results.json`, 4 seeds, Adam)

#### Part A: Fixed Exact Affinities (Isolating the Interaction Layer Alone)

| Model | Test MSE | SNV $r$ | Flank Clutter | 3TF-Epi MAE | Rare TF3 Ratio |
|---|---:|---:|---:|---:|---:|
| **`mlp_fixed_aff` (24-unit MLP)** | **`0.1824`** | **`0.9012`** | **`0.1375`** | **`1.0241`** | `0.9311` |
| `pairwise_fixed_aff` | `0.3741` | `0.8526` | `0.1627` | `1.2000` | `0.9902` |
| `deq_directW_fixed_aff` | `0.3455` | `0.8613` | `0.1716` | `1.1432` | `0.9381` |
| `deq_uv_fixed_aff` (factorised `U * V`) | `0.4340` | `0.8373` | `0.2054` | `1.2216` | `0.8528` |
| `sleep_deq_fixed_aff` | `0.3531` | `0.8583` | `0.1705` | `1.1362` | `0.9721` |

#### Part B: De Novo Raw DNA with Adam + Direct `W` (Targeted Lateral-Only Wake–Sleep)

| Model | Test MSE | SNV $r$ | Flank Clutter | 3TF-Epi MAE | Rare TF3 Ratio |
|---|---:|---:|---:|---:|---:|
| `pairwise_adam` | `0.6719` | `0.7175` | `0.4455` | `1.4945` | `0.8478` |
| `cold_deq_adam` | `0.6583` | `0.7308` | `0.4152` | `1.4691` | `0.7501` |
| **`warm_deq_adam`** | **`0.6017`** | `0.7373` | **`0.3865`** | `1.5289` | `0.6560` |
| `sleep_drunken_deq_adam` (lateral-only noise/relax) | `0.6102` | **`0.7376`** | `0.4053` | `1.5090` | `0.6958` |

---

## Key Scientific Findings (Including Negative / Falsifying Results)

1. **Confirmed:** On raw DNA sequences (`de novo`), Adam + direct `W` resolved the `U * V` pitchfork stall (`TestMSE` `0.88 → 0.60`, `RareTF3` `0.33 → 0.66–0.85`). **`warm_deq_adam` beat both `pairwise_adam` (`-10.4%` MSE, `-13.2%` clutter) and `cold_deq_adam` (`-8.6%` MSE, `-6.9%` clutter)**, and beat the unconstrained 8-filter CNN by >`2×` on MSE (`0.602` vs. `1.324`).
2. **Critical Falsification (Why Additive Globally-Contractive `monDEQ` Hit a `0.345` Wall in Part A):**
   - On fixed affinities, a plain 24-unit MLP (`0.1824`) **beat the globally-contractive additive DEQ (`0.3455`) by nearly 2×**!
   - **Root cause:** Guaranteeing global Banach contractivity for $z^\star = \sigma(a + W z^\star)$ requires $\|W\|_1 \le 3.5$ across *all* ~15–20 overlapping neighbours of a site, capping every individual steric inhibition weight at $|W_{ij}| \lesssim 0.3$—an order of magnitude too weak to express hard Boltzmann steric exclusion ($E_{\text{clash}} \to +\infty$)!
   - **Constructive implication:** For hard steric exclusion on DNA, replace additive contractive DEQs with **divisive normalisation / competitive Boltzmann equilibrium** ($z_i^\star = \frac{w_i}{1 + w_i + \sum_{j \in \text{clash}(i)} c_{ij} z_j^\star}$, or damped Bethe belief propagation), which stays strictly bounded in $[0, 1]$ and stable even as repulsion $c_{ij} \to \infty$!
3. **Honest Negative / Mixed Finding on Alternating Wake–Sleep ("Drunken AI") on Additive DEQ:**
   - Perturbing motif filters directly during drunken phases hurt MSE (`1.049` vs. `0.881` in Pilot 1).
   - Restricting relaxation/noise strictly to lateral couplings (`sleep_drunken_deq_adam`) eliminated the MSE penalty (`0.610` vs. `0.602`) and gave a consistent small lift in `RareTF3` across all three runs (`0.359` vs. `0.333`; `0.972` vs. `0.938`; `0.696` vs. `0.656`), **but did not beat monotonic `warm_deq_adam` on overall MSE, flank clutter, or 3-TF cascade error**.

---

## Follow-Up Test (`run_saddle_bakeoff.py` → `saddle_bakeoff_results.json`): Divisive Cavity Equilibrium & Pitchfork Saddle Escape

### Part 1: Divisive Cavity Boltzmann Equilibrium Breaks Past the MLP Ceiling (Fixed Affinities, 4 seeds)

Replacing the global additive row-sum cap with **Divisive Cavity Boltzmann Equilibrium** ($z_i^\star = \sigma(a_i + \sum_j C^+_{ij} z_j^\star) \prod_{j\neq i}(1 - C^-_{ij} z_j^\star)$, $C^-_{ij} \in (0,1)$, damped fixed-point trace) **crushed every baseline by 2.5×–4.7×**:

| Model | Test MSE | SNV $r$ | Flank Clutter | 3TF-Epi MAE | Rare TF3 Ratio |
|---|---:|---:|---:|---:|---:|
| Additive `monDEQ` (capped `||W||_1 <= 3.5`) | `0.3455` | `0.8613` | `0.1716` | `1.1432` | `0.9381` |
| Plain 24-unit MLP (`mlp_fixed_aff`) | `0.1824` | `0.9012` | `0.1375` | `1.0241` | `0.9311` |
| **Divisive Cavity Boltzmann DEQ** | **`0.0743 ± 0.0115`** | **`0.9726`** | **`0.0555`** | **`0.6357`** | `1.0823` |

### Part 2A: Pitchfork Saddle Escape Bake-Off on Factorised `W = U * V` (`init = 0.02`, `wd = 0.008`, 4 seeds)

| Method | Test MSE | SNV $r$ | Flank Clutter | 3TF-Epi MAE | Rare TF3 Ratio | Active `W` |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_uv` | `0.4750` | `0.8288` | `0.2014` | `1.2251` | `0.8829` | `4.0` |
| `temperature_langevin` | `0.4827` | `0.8240` | `0.2114` | `1.2413` | `0.8891` | `3.8` |
| `spectral_kick` | `0.4477` | `0.8317` | `0.2092` | `1.2452` | `0.8766` | `5.0` |
| `total_weight_waves` ("brain waves") | `0.4326` | `0.8502` | `0.1895` | `1.3069` | `0.8340` | `3.8` |
| `waves_temp_sleep` | `0.4293` | `0.8504` | `0.1892` | `1.3134` | `0.8287` | `4.0` |
| **`chessboard_dropout` (red-black spatial mask)** | **`0.3870`** | `0.8478` | **`0.1780`** | **`1.1358`** | **`0.9988`** | **`5.5`** |

### Part 2B: Exact $2 \times 2$ Coupled-Sign Reachability Trap Escape (30 trapped starts; unnormalised trap loss `6.519`, global optimum `0.1991`)

| Method | Escaped | Mean Final Loss | Why |
|---|---:|---:|---|
| `baseline_gd` | `0/30 (0.0%)` | `6.5190` | Strict local minimum |
| `total_weight_waves` (waves alone, zero noise) | `0/30 (0.0%)` | `6.5190` | Symmetric decay shrinks toward 0 but preserves coupled-sign symmetry |
| `chessboard_sublattice` (diag/off-diag mask alone) | `0/30 (0.0%)` | `6.5190` | Masking preserves coupled-sign symmetry |
| `temperature_langevin` (pure thermal noise) | `28/30 (93.3%)` | `0.6217` | Brute-force noise escapes most starts, leaves 2/30 trapped |
| **`waves_temp_sleep` (brain waves + thermal kick + sober sleep)** | **`30/30 (100.0%)`** | **`0.1991`** | **High-decay sleep wave lowers barrier near 0; small thermal kick breaks symmetry; sober phase hits exact global optimum** |

### Mechanistic Synthesis
Two distinct saddle classes require two complementary mechanisms:
1. **Competitive / masking pitchfork saddles (`W = U * V` on overlapping spatial sites):** **Chessboard (red–black sublattice) masking** won decisively (`0.3870` vs. `0.4750` baseline, `RareTF3 = 0.9988`, highest active `W = 5.5`) by silencing clashing competitors on alternating steps so hidden couplings get unmasked gradients without injecting weight noise.
2. **Non-local coupled-sign local minima ($2 \times 2$ reachability trap):** Neither waves alone (`0/30`) nor masking alone (`0/30`) break sign symmetry; **brain waves + temperature + sober sleep (`waves_temp_sleep`)** achieved **`30/30 (100.0%)`** escape to the exact certified global optimum (`0.1991`) via barrier-lowering parametric shrinkage + small symmetry-breaking kicks (stochastic resonance).

## Reproduce

```bash
python3 benchmarks/boltzmann_deq_sleep/run_benchmark.py
python3 benchmarks/boltzmann_deq_sleep/run_diagnostic.py
PYTHONPATH=benchmarks/boltzmann_deq_sleep python3 benchmarks/boltzmann_deq_sleep/run_saddle_bakeoff.py
```
