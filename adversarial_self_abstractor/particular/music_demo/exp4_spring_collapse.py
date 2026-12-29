"""Experiment 4: Smooth Factorized Collapse vs. Direct Coding on Real Rare Musical Events (Astra Spring.lean).

Tests Astra's `particular/landscape/Spring.lean` smooth-optimization local minimum on REAL rare
musical laws in Mozart & Haydn string quartets:
  - Rare musical context: chromatic accidental resolution (prev note is non-diatonic, natural
    prevalence p ~ 0.08–0.12) and strong-beat chromatic resolution (p ~ 0.02–0.04) -> predicting
    stepwise diatonic resolution (y in {-1, +1} after centering).
  - Compares 4 training regimes on the EXACT same real rare musical feature under weight decay lambda:
      1. Factorized 3-layer bottleneck (f = u * v * w * x, Astra's t^3 spring geometry), small init (0.05)
      2. Factorized 3-layer bottleneck, large init (1.0)
      3. Factorized 3-layer bottleneck, small init (0.05) + TEMPORARY rare upweighting ("wormhole")
         for first 150 steps, then returning to natural deployment weights for 450 steps!
      4. Direct unfactorized linear ridge (f = beta * x), small init (0.05)
  - Sweeps lambda / p across the exact Spring.lean critical transition and evaluates on untouched Test works!
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import List, Tuple
import numpy as np

from common import (
    DIATONIC_MAJOR,
    DIATONIC_MINOR,
    MovementScore,
    causal_beat_and_bar,
    load_curated_pd_corpus,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def extract_rare_chromatic_dataset(mvs: List[MovementScore]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extracts a real rare musical context from Mozart/Haydn quartets:
      x_t = 1 if (prev note was chromatic non-diatonic AND current note is on a strong beat), else 0.
      y_t = +1 if current note resolves stepwise (|iv_t| in {1,2}) onto a diatonic pitch, else -1 (on rare x_t=1),
            and 0 on non-rare contexts (isolating the pure rare-context residual signal!).
    Returns (x, y, rare_prevalence p).
    """
    xs, ys = [], []
    for mv in mvs:
        L = len(mv.iv)
        beat_q, _ = causal_beat_and_bar(mv.dur_q, mv.meter_beats)
        diat = DIATONIC_MINOR if mv.is_minor else DIATONIC_MAJOR
        pc = np.zeros(L, dtype=np.int32)
        pc[0] = int(mv.pc[0]) % 12
        for t in range(1, L):
            pc[t] = (pc[t - 1] + int(mv.iv[t])) % 12
        for t in range(1, L):
            prev_chrom = (int(pc[t - 1]) not in diat)
            strong_beat = (int(beat_q[t]) in (0, 2))
            if prev_chrom and strong_beat:
                is_step_diat = (1 <= abs(int(mv.iv[t])) <= 2) and (int(pc[t]) in diat)
                xs.append(1.0)
                # Target scaled so rare conditional mean is ~2.0 (matching Spring.lean amplitude scale)
                ys.append(2.5 if is_step_diat else -0.5)
            else:
                xs.append(0.0)
                ys.append(0.0)
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    p = float(np.mean(x))
    return x, y, p


def run_spring_sweep(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    p_tr: float,
) -> List[dict]:
    """Runs exact gradient descent on the real rare musical objective across lambda/p ratios."""
    # Exact sufficient statistics on Train (makes GD 100% deterministic and super fast!)
    # Population objective: E[(y - f(x))^2] + lam * ||theta||^2
    # On x=1 (fraction p_tr), conditional mean is mu_tr = E[y | x=1]
    rare_tr = x_tr > 0.5
    rare_te = x_te > 0.5
    mu_tr = float(np.mean(y_tr[rare_tr]))
    var_tr = float(np.var(y_tr[rare_tr]))
    mu_te = float(np.mean(y_te[rare_te]))
    var_te = float(np.var(y_te[rare_te]))

    def rare_mse_te(amp: float) -> float:
        return float(np.mean((y_te[rare_te] - amp) ** 2))

    # Exact Spring.lean critical threshold for F(t) = p*(mu - t^3)^2 + 3*lam*t^2:
    # Stationarity: t * (p * (t^3 - mu) * t + lam) = 0 -> p * t * (mu - t^3) = lam
    # Max of g(t) = t * (mu - t^3) occurs at t_c = (mu / 4)^(1/3), where
    # g(t_c) = (3/4) * mu * (mu / 4)^(1/3) = (3 / 4^(4/3)) * mu^(4/3).
    # So the non-zero basin exists iff lam / p < (3 / 4^(4/3)) * mu^(4/3)!
    lam_crit_over_p = (3.0 / (4.0 ** (4.0 / 3.0))) * (abs(mu_tr) ** (4.0 / 3.0))
    ratios = [0.10, 0.25, 0.50, 0.75, 0.90, 1.05, 1.25, 1.60, 2.00]
    rows = []

    for r in ratios:
        lam = r * p_tr * lam_crit_over_p

        def fit_factorized(init_t: float, upweight_steps: int = 0, upweight_mult: float = 50.0) -> float:
            # 3 balanced factors u=v=w=t -> amp = t^3, L2 penalty = 3 * lam * t^2
            # Exact safe step size bounded by max curvature so GD never overshoots zero!
            t = float(init_t)
            curv_nat = 6.0 * p_tr * (5.0 * max(abs(mu_tr), 1.0) ** (4.0 / 3.0)) + 6.0 * lam
            lr = 0.25 / max(curv_nat, 1e-4)
            if upweight_steps > 0:
                # Astra Spring.lean wormhole: temporarily upweight rare musical context (e.g. 12x)
                p_up = p_tr * upweight_mult
                curv_up = 6.0 * p_up * (5.0 * max(abs(mu_tr), 1.0) ** (4.0 / 3.0)) + 6.0 * lam
                lr_up = 0.25 / max(curv_up, 1e-4)
                for _ in range(upweight_steps):
                    g = -6.0 * p_up * (mu_tr - t ** 3) * (t ** 2) + 6.0 * lam * t
                    t = max(0.0, t - lr_up * g)
            for _ in range(4000):
                g = -6.0 * p_tr * (mu_tr - t ** 3) * (t ** 2) + 6.0 * lam * t
                t = max(0.0, t - lr * g)
            return float(t ** 3)

        # Direct unfactorized ridge: min_b p_tr*(mu_tr - b)^2 + lam * b^2 -> b* = (p_tr * mu_tr) / (p_tr + lam)
        amp_direct = float((p_tr * mu_tr) / (p_tr + lam))
        amp_fac_small = fit_factorized(init_t=0.05, upweight_steps=0)
        amp_fac_large = fit_factorized(init_t=abs(mu_tr) ** (1.0 / 3.0), upweight_steps=0)
        amp_fac_wormhole = fit_factorized(init_t=0.05, upweight_steps=600, upweight_mult=40.0)

        rows.append(dict(
            ratio_lam_over_crit=r,
            lam=lam,
            lam_crit_over_p=round(lam_crit_over_p, 5),
            mu_tr=round(mu_tr, 4),
            mu_te=round(mu_te, 4),
            null_rare_mse_te=round(rare_mse_te(0.0), 4),
            oracle_rare_mse_te=round(var_te, 4),
            amp_fac_small=round(amp_fac_small, 4),
            amp_fac_large=round(amp_fac_large, 4),
            amp_fac_wormhole=round(amp_fac_wormhole, 4),
            amp_direct=round(amp_direct, 4),
            mse_fac_small=round(rare_mse_te(amp_fac_small), 4),
            mse_fac_large=round(rare_mse_te(amp_fac_large), 4),
            mse_fac_wormhole=round(rare_mse_te(amp_fac_wormhole), 4),
            mse_direct=round(rare_mse_te(amp_direct), 4),
            trapped_at_zero_small=bool(amp_fac_small < 0.05),
            escaped_by_wormhole=bool(amp_fac_small < 0.05 and amp_fac_wormhole > 0.25),
            all_factorized_collapsed=bool(amp_fac_large < 0.05 and amp_direct > 0.25),
        ))
    return rows


def main():
    t0 = time.time()
    out = {}
    for comp in ("Mozart", "Haydn"):
        splits, _ = load_curated_pd_corpus(comp)
        x_tr, y_tr, p_tr = extract_rare_chromatic_dataset(splits["train"])
        x_te, y_te, p_te = extract_rare_chromatic_dataset(splits["test"])
        rows = run_spring_sweep(x_tr, y_tr, x_te, y_te, p_tr)
        print(f"\n================ EXPERIMENT 4 (Spring.lean): {comp} ================")
        print(f"  Rare context (strong-beat chromatic resolution): p_train={p_tr*100:.2f}% ({int(x_tr.sum())}/{len(x_tr)}), "
              f"p_test={p_te*100:.2f}% ({int(x_te.sum())}/{len(x_te)})")
        print(f"  {'r=lam/p*':>8s} | {'FacSmall':>8s} | {'FacLarge':>8s} | {'Wormhole':>8s} | {'Direct':>8s} | Regime")
        for row in rows:
            reg = (
                "ALL_FAC_COLLAPSED (Direct survives!)" if row["all_factorized_collapsed"]
                else ("TRAPPED_AT_0 (Wormhole escapes!)" if row["escaped_by_wormhole"]
                      else ("TRAPPED_AT_0" if row["trapped_at_zero_small"] else "SMOOTH_ESCAPE"))
            )
            print(
                f"  {row['ratio_lam_over_crit']:8.2f} | "
                f"{row['amp_fac_small']:8.3f} | {row['amp_fac_large']:8.3f} | "
                f"{row['amp_fac_wormhole']:8.3f} | {row['amp_direct']:8.3f} | {reg}"
            )
        out[comp] = dict(
            p_train=round(p_tr, 5),
            p_test=round(p_te, 5),
            n_rare_train=int(x_tr.sum()),
            n_rare_test=int(x_te.sum()),
            sweep=rows,
        )

    out["runtime_sec"] = round(time.time() - t0, 2)
    path = os.path.join(OUT_DIR, "exp4_spring_collapse_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 4 results to {path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
