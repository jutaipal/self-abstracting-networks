# PWM500 v2 detector-gradient feedback experiment

Extension of [`benchmarks/pwm500/v2`](../README.md) on a separate research branch (`pwm500-v2-feedback`, based on `feature-keeping` at `50bab8f`). Existing files under `benchmarks/pwm500/v2/` are preserved untouched; this directory reuses `PowerPanel`, `data.py`, `models.py`, `fit.py`, `run.py`, and `v2/sequence.py` directly.

## One-command RTX 3060 launcher

Run from the repository root on a Linux machine with an NVIDIA RTX 3060 (CUDA 12.8 driver, Python 3.10–3.12, `git`, `curl`, `flock`):

```bash
nohup bash benchmarks/pwm500/v2/feedback/launch.sh full independent > "$HOME/pwm500-v2-feedback.log" 2>&1 &
```

Repeat the exact same command to resume after any interruption. An exclusive file lock prevents concurrent writers; completed fits are skipped, and interrupted fits resume from atomic per-epoch checkpoints (`checkpoint.pt`, including the full feedback operator state $P_t, M_t, Q_t, \alpha_t$). Outputs are written outside the repository under `$HOME/pwm500-v2-feedback/<mode>/<stage>` (override via `FEEDBACK_OUT`).

Before launching the GPU stage, `launch.sh` automatically runs:
1. `test_feedback.py` (algebraic bounds, reversibility, selectivity, null invariance, exact mid-epoch resume),
2. a 12-fit CPU `smoke` preflight across all six arms (genuine + permuted), and
3. `audit.py` on both the smoke preflight and the finished GPU stage.

## Six experimental arms

All six arms use pure de novo learned convolutional detectors (`Net('A', ...)` from `benchmarks/pwm500/models.py`: 628 strand-tied width-16 filters, smooth max pooling, layer normalization, 8-context linear head; no supplied JASPAR PWMs enter training), identical initial weights (`seed + 500`), identical optimizer (`AdamW(lr=0.002)`), identical mini-batch order, and matched training epochs (`32` in `full`).

| Arm | Detector-gradient feedback $Q_t$ | Historical feature memory | Primary confirmation readout (on untouched $Q_3, Q_4$) |
|---|---|---|---|
| `baseline` | None ($Q_t = 0$) | Off (final epoch) | Un-gated joint ridge (`joint`) |
| `two_hit` | None ($Q_t = 0$) | Off (final epoch) | Independent two-hit gated ridge (`two_hit`) |
| `memory_two_hit` | None ($Q_t = 0$) | On (`[mid, final]` bank) | Independent two-hit gated ridge (`memory_two_hit`) |
| `direct_feedback_two_hit` | Direct: $Q_t = P_t$ | Off (final epoch) | Independent two-hit gated ridge (`two_hit`) |
| `memory_feedback_two_hit` | Memory-mediated: $Q_t = M_t$ | Off (final epoch) | Independent two-hit gated ridge (`two_hit`) |
| `combined_feedback` | Combined: $Q_t = \beta P_t + (1 - \beta) M_t$ | On (`[mid, final]` bank) | Independent two-hit gated ridge (`memory_two_hit`) |

Every fit also records secondary comparison readouts (`native` end-to-end CNN head, `joint` independent ridge, `one_hit`, `ordinary_residual` sequential residual ridge, `shuffle_gate` control, and `[mid, final]` memory readouts) while marking exactly one primary row (`is_primary=true`) per fit.

## Matrix formulation and reversibility

- **Dimensions**: $M = 628$ detectors, $4$ bases, width $W = 16$, flattened coordinate dimension $D = 4W = 64$, contexts $C = 8$.
- **Detector gradient matrix**: $G = \operatorname{reshape}(\nabla_{\tilde{W}} \mathcal{L}, (M, D)) \in \mathbb{R}^{M \times D}$, intercepted between `loss.backward()` and `clip_grad_norm_` / `opt.step()`. Head gradients are untouched.
- **Disjoint partitions (zero leakage)**:
  - Training half (`x[:n//2]`): split into disjoint quarters $Q_1, Q_2$ for cross-fitted in-training two-hit confirmation ($e_t \in [0, 1)^M$) and Frisch-Waugh-Lovell residual protection ($\pi_t \in [0, 1)^M$).
  - Confirmation half (`x[n//2:]`): split into disjoint quarters $Q_3, Q_4$, strictly untouched during detector training and feedback updates, used exclusively for final permission-to-predict confirmation.
  - Validation (`val`), IID test (`test`), and paired intervention probes (`pre`, `post`, `delta`) never enter training, feedback, or confirmation.
- **Confirmed redundant subspace $P_t \in \mathbb{R}^{D \times D}$**:
  - Two-hit agreement across $Q_1, Q_2$ passes through a zero-grounded $C^1$ gate $g(q; \tau, s) = \max(0, q - \tau)^2 / (\max(0, q - \tau)^2 + s^2)$, multiplied by predictive contribution energy $\|b_m\|_2^2 \operatorname{Var}(z_m) / (\|b_m\|_2^2 \operatorname{Var}(z_m) + \operatorname{median}_+)$, separating activation variance from established predictive evidence.
  - Let $\hat{W} \in \mathbb{R}^{M \times D}$ be base-centered row-normalized filters and $R_{\text{rc}} \in \mathbb{R}^{D \times D}$ the reverse-complement permutation matrix. Then $C_t^{\text{sym}} = \frac{1}{2}(C_t + R_{\text{rc}} C_t R_{\text{rc}}^\top)$ where $C_t = \hat{W}^\top \operatorname{diag}(w_t^{\text{exp}}) \hat{W}$, and
    $$P_t = C_t^{\text{sym}}\bigl(C_t^{\text{sym}} + \tau_P I_D\bigr)^{-1}, \qquad 0 \preceq P_t \prec I_D.$$
- **Historical feedback memory**: $M_t = \rho M_{t-1} + (1 - \rho) P_t$ ($M_0 = 0$, default $\rho = 0.80$), preserving $0 \preceq M_t \prec I_D$.
- **Independent residual protection**: Cross-fitted ridge residualization of both $Y$ and $Z$ onto the confirmed explanatory features yields per-detector residual protection $\pi_m \in [0, 1)$, setting $\alpha_m = \lambda (1 - \pi_m) \in [0, \lambda]$ with $\lambda < 1$ (default $\lambda = 0.75$).
- **Forward suppression and exact matrix inverse**:
  $$G' = G - \operatorname{diag}(\alpha_t)\, G\, Q_t$$
  (reducing to $G' = G(I_D - \lambda Q_t)$ when $\alpha_t = \lambda \mathbf{1}$). With eigendecomposition $Q_t = V_t \operatorname{diag}(\sigma_t) V_t^\top$, every row operator has eigenvalues in $[1 - \lambda, 1] \subset (0, 1]$, giving the exact matrix inverse
  $$G = \Bigl((G' V_t) \oslash (1 - \alpha_t \sigma_t^\top)\Bigr) V_t^\top.$$
  Over training, suppression is also dynamically reversible: withdrawing confirmation sets $P_t \to 0$ and decays $M_t$ geometrically by $\rho$ per epoch.

## Trial schedule and endpoints

| Stage | Fits | Training $n$ | Seeds | Labels | Epochs | Validation | Test | Probe reps |
|---|---:|---|---|---|---|---:|---:|---:|
| `smoke` | 12 | 64 | 67001 | genuine + permuted | 2 | 32 | 64 | 1 |
| `pilot` | 24 | 4,096 | 67001–67002 | genuine + permuted | 12 | 1,024 | 4,096 | 8 |
| `full` | 192 | 4,096, 16,384 | 67001–67008 | genuine + permuted | 32 | 1,024 | 16,384 | 32 |

- **Primary endpoint**: rare strong mechanism recovery at matched specificity (`rare_strong_rate_spec95`, `rare_strong_sens_spec95`, `rare_strong_found_spec95`, `rare_strong_ap`), calibrating thresholds on 64 calibration decoys and reporting achieved specificity on 64 disjoint held-out decoys (`held_spec95`), alongside `spec90`, `spec99`, and power-capped `rare_strong_capped30_sens`.
- **Secondary endpoints**: `common_strong`, `rare_weak`, `common_weak` recovery, midpoint-to-final retention (`rare_strong_kept`, `true_kept`, `true_lost`), exposure-binned sensitivity/specificity, active-context MSE, catastrophic errors (`p99`, `worst1`, `wild`, `rare_strong_wild_rate`), aggregate test MSE / clean $R^2$, permutation false discoveries (`perm=1`), wall time (`fit_s`, `feedback_s`), and peak GPU memory (`peak_mb`).

## Current verification status and limitations

- Verified locally on CPU: algebraic bounds, strand symmetry, exact matrix inversion, selectivity against redundant copycats while protecting rare strong and nested specialisations, null-label invariance, exact mid-epoch resume, and audited 12-fit CPU smoke run (logged in `smoke_check.log` and `smoke_primary.tsv`).
- **Not yet run**: the 192-fit RTX 3060 `full` trial has not been executed here (no GPU in this environment; no escalation performed). No claim of learned-detector empirical advantage is made until the full RTX 3060 trial is run and audited.
- **Limitations**: synthetic PWM500 v2 simulator (real JASPAR 2024 vertebrate PWMs, simulated additive expression); in-training feedback uses split halves ($Q_1, Q_2$) of the training split rather than a third held-out training fold to preserve sample size for rare mechanisms, while final confirmation ($Q_3, Q_4$) remains completely untouched during training. Native execution only; GAME container adapters are outside the training loop.
