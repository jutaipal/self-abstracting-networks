# Track-1 Neural Pilot: Feature-Injection Overhead & Bitter-Lesson Crossover

Companion neural architecture pilot to the domain-general 3-law information-theoretic proofs in [`jutaipal/reasoning_helper` (`research/feature-injection-overhead/feature_injection/`)](https://github.com/jutaipal/reasoning_helper/tree/research/feature-injection-overhead/feature_injection).

## Task & Setup (`mlp_pilot.py`)

- **Data-generating process:** $x \sim \mathcal{N}(0, I_6)$, $y = 1.5\,\text{sign}(x_0) + 1.5\,(x_1 x_2) + \varepsilon$ with $\sigma = 0.3$ (irreducible noise floor $= 0.09$).
- **Injected 100%-true coarse feature:** $\phi(x) = \text{sign}(x_0)$ (exact for the coarse main effect; misses the nonlinear interaction $x_1 x_2$, creating a hard-bottleneck DPI floor of $\operatorname{Var}(1.5\,x_1 x_2) + 0.09 = 2.34$).
- **Model & training:** 2-layer `tanh` MLP (hidden width 16), momentum SGD (`lr=0.05, momentum=0.8`), 6 seeds, held-out test set $N_{\text{test}} = 400$, evaluated at both small sample size ($N_{\text{train}} = 80$, 160 epochs) and scaled sample size ($N_{\text{train}} = 400$, 260 epochs).
- **Null control:** `zero_init_shuffled_null` injects a randomly permuted $\phi$ into the identical zero-initialised $p_{\text{cal}} = 1$ residual gate.

## Results (`results.json`)

| Architecture | $N = 80$ Test MSE | $N = 400$ Test MSE | Mechanism tested |
|---|---:|---:|---|
| Pure End-to-End MLP | `2.3010 ± 0.1511` | `0.3536 ± 0.0136` | Baseline; scales past `2.34` DPI floor |
| Hard Bottleneck (`phi` only) | `2.3467 ± 0.1048` | `2.2847 ± 0.1540` | **Law 2 (DPI):** looks competitive at $N=80$, then trapped at `2.34` floor (`6.5×` worse at $N=400$) |
| Blind Internal Overwrite | `2.3087 ± 0.1838` | `0.4902 ± 0.0716` | **Law 1:** overwriting hidden units without internal alignment degrades learned circuits (`+39%` at $N=400$) |
| Wide Uncalibrated Side-Channel | `4.4839 ± 0.3331` | `4.1430 ± 0.5756` | **Law 3:** appending 16 uncalibrated dims into a width-16 MLP adds `16×16 = 256` uncalibrated weights (`11.7×` worse at $N=400$) |
| **Zero-Init Calibrated Residual ($p_{\text{cal}} = 1$)** | **`1.3822 ± 0.1991`** | **`0.1816 ± 0.0129`** | **Constructive recipe:** cuts MSE ~`2×` below E2E at both scales with zero DPI floor |
| Shuffled-Prior Null (`p_cal = 1`) | `2.4354 ± 0.1812` | `0.3569 ± 0.0120` | Null control: tiny `p_cal = 1` tax (`+0.134` at $N=80$, `+0.003` at $N=400$) |

## Scope, Limitations & Track-2 Next Steps

- **Track-1 toy scope:** Demonstrates all three equilibrium/statistical feature-injection overheads and the zero-init calibrated residual recipe on a small pure-Python MLP; does **not** establish real-sequence performance on `PWM500`, `DREAM`, or `TFin3D` (Track 2 pending).
- **Open non-convex question:** In this additive-residual task, `zero_init_calibrated_res` did not suffer SGD shortcut lock-in. Track 2 should test **multiplicative / coupled** prior injection (e.g., `TFin3D` 3D steric + Boltzmann affinities in `PWM500`/`DREAM`) alongside **differentiable lift–flow–contract rewrites** (spectral/residual-covariance splitting + factorised contraction) at matched compute.

## Reproduce

```bash
python3 benchmarks/feature_injection_overhead/mlp_pilot.py
```
