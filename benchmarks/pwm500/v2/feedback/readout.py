"""Independent confirmation readouts and matched-specificity evaluation for PWM500 v2 feedback.

Reuses measure() and ap() from benchmarks/pwm500/v2/sequence.py so all core v2 metrics are
definitionally identical, and adds matched-specificity rare strong mechanism recovery metrics
(calibrated on 64 calibration decoys, verified on 64 disjoint held-out decoys).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
PWM500_DIR = V2_DIR.parent
for d in (str(V2_DIR), str(PWM500_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from data import M, C  # noqa: E402
from sequence import ap, measure  # noqa: E402


def full_scores_np(z: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Context-wise signed z-scores without removing cross-context means (handles 'all' motifs)."""
    zc = z - z.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    denom = np.sqrt((zc * zc).sum(axis=0)[:, None] * (yc * yc).mean(axis=0)[None, :] + eps)
    return (zc.T @ yc) / denom


def two_hit_score_np(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """Combined cross-context mean and peak signed two-hit agreement."""
    prod = s1 * s2
    return np.maximum(prod.mean(axis=1), prod.max(axis=1) / 3.0)


def smooth_gate_np(score: np.ndarray, threshold: float = 3.0, scale: float = 2.0,
                   floor: float = 1e-4) -> np.ndarray:
    """Zero-grounded C^1 permission gate in [floor, 1)."""
    excess = np.maximum(0.0, score - threshold)
    sq = excess * excess
    raw = sq / (sq + scale * scale)
    return floor + (1.0 - floor) * raw


def _solve_gated_ridge(X_conf: np.ndarray, y_conf: np.ndarray, h: np.ndarray,
                       gamma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Matrix solve for permission-gated ridge regression over all C contexts."""
    n_conf, f_dim = X_conf.shape
    mu = y_conf.mean(axis=0)
    yc = y_conf - mu
    gram = (X_conf.T @ X_conf) / max(1, n_conf)
    rhs = (X_conf.T @ yc) / max(1, n_conf)
    w = np.sqrt(np.clip(h, 0.0, 1.0))
    A = (gram * w[:, None]) * w[None, :] + gamma * np.eye(f_dim, dtype=np.float64)
    coef = w[:, None] * np.linalg.solve(A, w[:, None] * rhs)
    return coef, mu


def fit_confirmation_heads(
    z_all: np.ndarray,
    y_conf: np.ndarray,
    seed: int,
    tau_gate: float = 3.0,
    scale_gate: float = 2.0,
    gamma: float = 1.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit independent confirmation readouts on untouched Q3 and Q4 partitions.

    Args:
      z_all:  (n_conf + n_eval, F) frozen detector activations; first n_conf rows are Q3 U Q4.
      y_conf: (n_conf, C) confirmation targets; split equally into independent Q3 and Q4.
      seed:   deterministic seed for the internal shuffled-label control.

    Returns dict mapping readout name -> (eval_predictions, permission_weights).
    """
    n_conf = len(y_conf)
    half = n_conf // 2
    y_f = y_conf.astype(np.float64)

    z_conf = z_all[:n_conf].astype(np.float64)
    center = z_conf.mean(axis=0)
    scale = np.clip(z_conf.std(axis=0), 0.01, None)
    x_all = (z_all.astype(np.float64) - center) / scale
    x_conf = x_all[:n_conf]
    x_eval = x_all[n_conf:]

    x3, x4 = x_conf[:half], x_conf[half:]
    y3, y4 = y_f[:half], y_f[half:]

    s3 = full_scores_np(x3, y3)
    s4 = full_scores_np(x4, y4)
    y4_shuf = np.random.default_rng([seed, 9123]).permutation(y4)
    s4_shuf = full_scores_np(x4, y4_shuf)

    q_one = two_hit_score_np(s3, s3)
    q_two = two_hit_score_np(s3, s4)
    q_shuf = two_hit_score_np(s3, s4_shuf)

    h_joint = np.ones(x_conf.shape[1], dtype=np.float64)
    h_one = smooth_gate_np(q_one, threshold=tau_gate, scale=scale_gate)
    h_two = smooth_gate_np(q_two, threshold=tau_gate, scale=scale_gate)
    h_shuf = smooth_gate_np(q_shuf, threshold=tau_gate, scale=scale_gate)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, h in [('joint', h_joint), ('one_hit', h_one), ('two_hit', h_two), ('shuffle_gate', h_shuf)]:
        coef, mu = _solve_gated_ridge(x_conf, y_f, h, gamma=gamma)
        pred = (x_eval @ coef + mu).astype(np.float32)
        out[name] = (pred, h.astype(np.float32))

    # Ordinary sequential residual ridge comparison on Q3 U Q4:
    # Stage 1 fits dominant high-evidence features (q_two >= 6.0);
    # Stage 2 fits two-hit gated ridge on the cross-partition residual.
    h_dom = smooth_gate_np(q_two, threshold=6.0, scale=2.0)
    coef1, mu1 = _solve_gated_ridge(x_conf, y_f, h_dom, gamma=gamma)
    res_conf = y_f - (x_conf @ coef1 + mu1)
    s3_r = full_scores_np(x3, res_conf[:half])
    s4_r = full_scores_np(x4, res_conf[half:])
    q_res = two_hit_score_np(s3_r, s4_r)
    h_res = smooth_gate_np(q_res, threshold=tau_gate, scale=scale_gate)
    coef2, mu2 = _solve_gated_ridge(x_conf, res_conf, h_res, gamma=gamma)
    pred_res = (x_eval @ (coef1 + coef2) + mu1 + mu2).astype(np.float32)
    h_comb = np.maximum(h_dom, h_res).astype(np.float32)
    out['ordinary_residual'] = (pred_res, h_comb)

    return out


def measure_feedback(
    panel,
    clean: np.ndarray,
    delta: np.ndarray,
    pred: np.ndarray,
    reps: int,
    previous: tuple[np.ndarray | None, np.ndarray | None],
    counts: np.ndarray,
    n: int,
) -> tuple[dict, tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Compute all v2 metrics plus matched-specificity rare strong mechanism recovery."""
    row, state, diff = measure(panel, clean, delta, pred, reps, previous)

    # Clean R^2 on IID test set.
    test_pred = pred[:len(clean)].astype(np.float64)
    clean_f = clean.astype(np.float64)
    clean_var = float(np.mean((clean_f - clean_f.mean(axis=0)) ** 2))
    row['clean_r2'] = float(1.0 - row['mse'] / (clean_var + 1e-12))

    # Exposure-binned sensitivity and decoy specificity (matching v2/sequence.py).
    response = diff.mean(axis=1)
    truth = delta.reshape(M, reps, C).mean(axis=1)
    active = np.abs(truth) > 0.01
    hit = ((response * np.sign(truth) >= 0.5 * np.abs(truth)) & active).sum(axis=1) / np.clip(active.sum(axis=1), 1, None)
    detected = (hit >= 0.75) & (panel.kind != 0)

    for lo, hi in [(0, 0), (1, 2), (3, 9), (10, 49), (50, n * 16)]:
        for effect, group in [('strong', 2), ('weak', 1), ('null', 0)]:
            ids = (counts >= lo) & (counts <= hi) & (panel.kind == group)
            key = f'{effect}_{lo}_'
            row[key + 'total'] = int(ids.sum())
            if group:
                row[key + 'sensitivity'] = float(hit[ids].mean()) if ids.any() else None
            else:
                row[key + 'specificity'] = float((np.abs(response[ids]) < 0.5).mean()) if ids.any() else None

    # Primary endpoint: rare strong mechanism recovery at matched specificity.
    # Calibrate amplitude threshold on 64 calibration decoys; verify specificity on 64 disjoint held-out decoys.
    null_ids = np.flatnonzero(panel.kind == 0)
    screen = null_ids[::2]
    hold = null_ids[1::2]
    max_abs = np.abs(response).max(axis=1)

    rs = panel.groups['rare_strong']
    null_mask = panel.kind == 0
    rs_or_null = rs | null_mask
    row['rare_strong_ap'] = ap(rs[rs_or_null], max_abs[rs_or_null])

    for q in (90, 95, 99):
        cut = float(np.percentile(max_abs[screen], q))
        passed = max_abs > cut
        row[f'decoy_cut{q}'] = cut
        row[f'held_spec{q}'] = float((max_abs[hold] <= cut).mean())
        for gname, gmask in panel.groups.items():
            found_q = int((detected & passed & gmask).sum())
            row[f'{gname}_found_spec{q}'] = found_q
            row[f'{gname}_rate_spec{q}'] = float(found_q / max(1, int(gmask.sum())))
            row[f'{gname}_sens_spec{q}'] = float((hit * passed)[gmask].mean())

    # Secondary matched decoy-power cap (shrink-only attenuation so calibration decoy RMS <= 0.30).
    screen_rms = float(np.sqrt(np.mean(response[screen] ** 2) + 1e-12))
    cap_scale = min(1.0, 0.30 / screen_rms)
    adj_resp = response * cap_scale
    adj_hit = ((adj_resp * np.sign(truth) >= 0.5 * np.abs(truth)) & active).sum(axis=1) / np.clip(active.sum(axis=1), 1, None)
    adj_det = (adj_hit >= 0.75) & (panel.kind != 0)
    row['capped30_scale'] = float(cap_scale)
    row['held_capped30_power'] = float(np.mean(adj_resp[hold] ** 2))
    row['rare_strong_capped30_sens'] = float(adj_hit[rs].mean())
    row['rare_strong_capped30_found'] = int((adj_det & rs).sum())

    return row, state, diff
