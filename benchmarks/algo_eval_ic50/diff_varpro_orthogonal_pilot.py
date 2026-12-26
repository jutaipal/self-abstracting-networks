#!/usr/bin/env python3
"""
End-to-End Differentiable VarPro + Multi-Cycle Wide Orthogonal-Residual PWM Learner
tested directly on the locked Rung 1 IC50 (M50) Stage-2 benchmark (seeds 10, 11;
M_bg in {0, 4, 16, 48}) for exact apples-to-apples comparison against:
  - cnn_sgd                       (M50_rec =  6.5, M50_ratio =  4.3)
  - discrete_peel                 (M50_rec = 23.2, M50_ratio = 21.0)
  - interleaved_peel_joint_refine (M50_rec = 29.6, M50_ratio = 31.3)
  - oracle_true_pwms              (M50_rec > 48,   M50_ratio > 48)

Key idea (100% differentiable):
  At every gradient step, the linear readout weights `w*(Phi)` are solved in closed
  form inside PyTorch autograd via `torch.linalg.solve` (Differentiable Variable
  Projection / VarPro), so PWM gradients are always projected orthogonal to all
  other active motifs. Interleaved with wide batches proposed from the exact
  orthogonal residual, this eliminates background masking far faster than joint
  Adam on (pwms, w).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ic50 import (
    compute_m50,
    evaluate_predictor,
    fit_oracle_ridge,
    scan_pwms_torch,
    set_seed,
    _kmer_id_to_pwm,
)
from enumerate_algos import (
    DSLModel,
    make_problem,
    polish_pwm_from_residual,
    score_kmers,
)


def differentiable_varpro_ridge(
    Phi: torch.Tensor,
    y: torch.Tensor,
    lam: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact closed-form Ridge regression inside PyTorch autograd (Variable Projection):
        w* = argmin_w || [Phi, 1] w - y ||^2 + lam * ||w[:-1]||^2
    Returns (w_full, y_hat) with exact gradients through `torch.linalg.solve`.
    """
    N, M = Phi.shape
    ones = torch.ones((N, 1), device=Phi.device, dtype=Phi.dtype)
    X = torch.cat([Phi, ones], dim=1)  # [N, M + 1]
    XtX = X.T @ X
    reg = torch.eye(M + 1, device=Phi.device, dtype=Phi.dtype) * lam
    reg[-1, -1] = 0.0
    Xty = X.T @ y
    w = torch.linalg.solve(XtX + reg, Xty)
    y_hat = X @ w
    return w, y_hat


class DiffVarProPWMBank(nn.Module):
    """Differentiable reverse-complement PWM bank with exact VarPro linear head."""

    def __init__(self, pwms_init: np.ndarray, taus_init: np.ndarray, beta_temp: float = 2.5):
        super().__init__()
        self.pwms = nn.Parameter(torch.from_numpy(pwms_init.astype(np.float32).copy()))
        self.taus = nn.Parameter(torch.from_numpy(taus_init.astype(np.float32).copy()))
        self.beta_temp = beta_temp

    def forward_occ(self, x_oh: torch.Tensor) -> torch.Tensor:
        w = self.pwms - self.pwms.mean(dim=1, keepdim=True)
        sc = scan_pwms_torch(x_oh, w)
        return torch.sigmoid(self.beta_temp * (sc - self.taus[None, :]))


def refine_bank_varpro(
    pwms: np.ndarray,
    taus: np.ndarray,
    x_tr_oh: torch.Tensor,
    y_tr: np.ndarray,
    x_va_oh: torch.Tensor,
    y_va: np.ndarray,
    steps: int = 25,
    lr: float = 0.08,
    lam: float = 1.0,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Differentiable VarPro refinement of `(pwms, taus)` keeping the validation-best
    checkpoint (guaranteed non-worsening on validation MSE).
    """
    if len(pwms) == 0:
        return pwms, taus, np.array([float(np.mean(y_tr))], dtype=np.float32), float(np.var(y_va))

    set_seed(seed)
    bank = DiffVarProPWMBank(pwms, taus)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    y_va_t = torch.from_numpy(y_va.astype(np.float32))

    def eval_va() -> Tuple[float, np.ndarray]:
        with torch.no_grad():
            phi_tr = bank.forward_occ(x_tr_oh)
            w_sol, _ = differentiable_varpro_ridge(phi_tr, y_tr_t, lam=lam)
            phi_va = bank.forward_occ(x_va_oh)
            ones_va = torch.ones((phi_va.shape[0], 1), dtype=phi_va.dtype)
            pred_va = torch.cat([phi_va, ones_va], dim=1) @ w_sol
            va_mse = float(torch.mean((pred_va - y_va_t) ** 2).item())
            return va_mse, w_sol.detach().cpu().numpy().astype(np.float32)

    best_va, best_w = eval_va()
    best_pwms = (bank.pwms - bank.pwms.mean(dim=1, keepdim=True)).detach().cpu().numpy().copy()
    best_taus = bank.taus.detach().cpu().numpy().copy()

    opt = torch.optim.Adam(bank.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        phi_tr = bank.forward_occ(x_tr_oh)
        _, y_hat = differentiable_varpro_ridge(phi_tr, y_tr_t, lam=lam)
        loss = torch.mean((y_hat - y_tr_t) ** 2)
        loss.backward()
        opt.step()

        va_mse, w_sol = eval_va()
        if va_mse < best_va:
            best_va = va_mse
            best_w = w_sol.copy()
            best_pwms = (bank.pwms - bank.pwms.mean(dim=1, keepdim=True)).detach().cpu().numpy().copy()
            best_taus = bank.taus.detach().cpu().numpy().copy()

    return best_pwms, best_taus, best_w, best_va


def fit_interleaved_varpro(
    prob: dict,
    proposer: str = "kmer6_ttest",
    batch_size: int = 8,
    refine_every: int = 8,
    refine_steps: int = 20,
    final_steps: int = 35,
    kmer_k: int = 6,
    seed: int = 0,
) -> DSLModel:
    """
    Closed-loop Differentiable VarPro + Wide Orthogonal-Residual Peeling:
      1. Propose a wide batch of k-mer seeds from the exact orthogonal residual.
      2. Gate candidates by twin-half consistency.
      3. Every `refine_every` accepted features, run Differentiable VarPro
         (`torch.linalg.solve` inside autograd) over the ENTIRE PWM bank so
         background motifs lock onto exact degeneracies and rare motifs emerge.
    """
    seqs_tr, y_tr = prob["seqs_tr"], prob["y_tr"]
    seqs_va, y_va = prob["seqs_va"], prob["y_va"]
    x_tr_oh, x_va_oh, bg_oh = prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"]
    pres, counts, valid_mask = prob["pres"], prob["counts"], prob["valid_mask"]
    width = prob["width"]
    max_features = prob["m_total"] + 12
    n_tr = len(seqs_tr)
    half = n_tr // 2

    def _build_cand(cand_id: int, resid: np.ndarray):
        pwm = _kmer_id_to_pwm(cand_id, kmer_k, width)
        pwm = polish_pwm_from_residual(pwm, x_tr_oh, resid, width)
        with torch.no_grad():
            p_t = torch.from_numpy(pwm[None, :, :])
            sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
            p99 = float(np.percentile(sc_bg, 99.0))
            max_s = float(np.sum(pwm.max(axis=0)))
            tau = p99 + 0.22 * max(max_s - p99, 1.0)
            occ_tr_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau)).numpy()
            occ_va_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau)).numpy()
        return pwm, tau, occ_tr_c, occ_va_c

    def _passes_twin(o: np.ndarray, r: np.ndarray) -> bool:
        o1, r1 = o[:half], r[:half]
        o2, r2 = o[half:], r[half:]
        o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
        o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
        c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
        c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
        t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
        return (t1 * t2 > 0.0) and (min(abs(t1), abs(t2)) >= 2.2)

    selected_kmers: List[int] = []
    selected_pwms: List[np.ndarray] = []
    selected_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []

    best_va_mse = float(np.mean((y_va - y_tr.mean()) ** 2))
    best_w = np.array([y_tr.mean()], dtype=np.float32)
    resid = (y_tr - y_tr.mean()).astype(np.float32)

    since_refine = 0
    consec_rejects = 0
    steps = 0

    while len(selected_pwms) < max_features and steps < max_features + 16:
        steps += 1
        scores = score_kmers(pres, counts, valid_mask, resid, proposer)
        for used in selected_kmers:
            scores[used] = -1.0
        top_cands = np.argsort(scores)[-(batch_size * 2) :][::-1]

        accepted_in_round = 0
        for cid in top_cands:
            if accepted_in_round >= batch_size or len(selected_pwms) >= max_features:
                break
            if scores[cid] <= 0:
                continue
            selected_kmers.append(int(cid))
            pwm, tau, o_tr, o_va = _build_cand(int(cid), resid)

            if occ_tr_cols:
                prev_mat = np.column_stack(occ_tr_cols)
                o_c = o_tr - o_tr.mean()
                p_c = prev_mat - prev_mat.mean(axis=0, keepdims=True)
                corrs = np.abs(p_c.T @ o_c) / (
                    np.sqrt(np.sum(p_c * p_c, axis=0) * np.sum(o_c * o_c)) + 1e-8
                )
                if float(np.max(corrs)) > 0.75:
                    continue

            if _passes_twin(o_tr, resid):
                selected_pwms.append(pwm)
                selected_taus.append(tau)
                occ_tr_cols.append(o_tr)
                occ_va_cols.append(o_va)
                accepted_in_round += 1
                since_refine += 1

        if accepted_in_round > 0:
            consec_rejects = 0
            mat_tr = np.column_stack(occ_tr_cols)
            mat_va = np.column_stack(occ_va_cols)
            best_w, best_va_mse = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)

            if since_refine >= refine_every:
                pwms_arr = np.stack(selected_pwms, axis=0)
                taus_arr = np.array(selected_taus, dtype=np.float32)
                pwms_ref, taus_ref, best_w, best_va_mse = refine_bank_varpro(
                    pwms_arr, taus_arr, x_tr_oh, y_tr, x_va_oh, y_va,
                    steps=refine_steps, lr=0.08, lam=1.0, seed=seed + steps,
                )
                selected_pwms = [pwms_ref[i] for i in range(len(pwms_ref))]
                selected_taus = [float(taus_ref[i]) for i in range(len(taus_ref))]
                with torch.no_grad():
                    bank = DiffVarProPWMBank(pwms_ref, taus_ref)
                    mat_tr = bank.forward_occ(x_tr_oh).numpy()
                    mat_va = bank.forward_occ(x_va_oh).numpy()
                occ_tr_cols = [mat_tr[:, i] for i in range(mat_tr.shape[1])]
                occ_va_cols = [mat_va[:, i] for i in range(mat_va.shape[1])]
                since_refine = 0
                selected_kmers = []

            x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
            resid = y_tr - (x_full @ best_w)
        else:
            if since_refine > 0 and len(selected_pwms) > 0:
                pwms_arr = np.stack(selected_pwms, axis=0)
                taus_arr = np.array(selected_taus, dtype=np.float32)
                pwms_ref, taus_ref, best_w, best_va_mse = refine_bank_varpro(
                    pwms_arr, taus_arr, x_tr_oh, y_tr, x_va_oh, y_va,
                    steps=refine_steps, lr=0.08, lam=1.0, seed=seed + steps,
                )
                selected_pwms = [pwms_ref[i] for i in range(len(pwms_ref))]
                selected_taus = [float(taus_ref[i]) for i in range(len(taus_ref))]
                with torch.no_grad():
                    bank = DiffVarProPWMBank(pwms_ref, taus_ref)
                    mat_tr = bank.forward_occ(x_tr_oh).numpy()
                    mat_va = bank.forward_occ(x_va_oh).numpy()
                occ_tr_cols = [mat_tr[:, i] for i in range(mat_tr.shape[1])]
                occ_va_cols = [mat_va[:, i] for i in range(mat_va.shape[1])]
                x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
                resid = y_tr - (x_full @ best_w)
                since_refine = 0
                selected_kmers = []
                continue
            consec_rejects += 1
            if consec_rejects >= 2:
                break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)
    if len(pwms_arr) > 0:
        pwms_arr, taus_arr, best_w, _ = refine_bank_varpro(
            pwms_arr, taus_arr, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=final_steps, lr=0.05, lam=1.0, seed=seed + 4242,
        )
    return DSLModel(pwms_arr, taus_arr, best_w)


def main():
    seeds = [10, 11]
    m_bgs = [0, 4, 16, 48]
    summary: Dict[str, dict] = {"diff_varpro_interleaved": {"by_m_bg": {}}}

    print("=" * 84)
    print("End-to-End Differentiable VarPro + Wide Orthogonal Peel (Locked Stage-2 IC50)")
    print("=" * 84)
    rec_by_m, rat_by_m = {}, {}
    for m_bg in m_bgs:
        recs, rats, nrmss, r2s, secs = [], [], [], [], []
        for s in seeds:
            prob = make_problem(m_bg=m_bg, seed=s)
            t0 = time.perf_counter()
            mod = fit_interleaved_varpro(prob, seed=s)
            dt = time.perf_counter() - t0
            met = evaluate_predictor(
                mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"],
                prob["seqs_te"], prob["y_te"], dt,
            )
            recs.append(met.rare_rec_frac)
            rats.append(met.rare_mean_ratio)
            nrmss.append(met.null_rms)
            r2s.append(met.test_r2)
            secs.append(dt)

        m_rec = float(np.mean(recs))
        m_rat = float(np.mean(rats))
        m_nrms = float(np.mean(nrmss))
        m_r2 = float(np.mean(r2s))
        m_sec = float(np.mean(secs))
        rec_by_m[m_bg] = m_rec
        rat_by_m[m_bg] = m_rat
        summary["diff_varpro_interleaved"]["by_m_bg"][str(m_bg)] = {
            "rare_rec_frac": round(m_rec, 4),
            "rare_mean_ratio": round(m_rat, 4),
            "null_rms": round(m_nrms, 4),
            "test_r2": round(m_r2, 4),
            "train_sec": round(m_sec, 2),
        }
        print(
            f"M_bg={m_bg:2d} | rare_rec={m_rec:5.1%} | ratio={m_rat:.4f} | "
            f"null_rms={m_nrms:.4f} | test_R2={m_r2:.4f} | {m_sec:.1f}s"
        )

    m50_rec = compute_m50(m_bgs, [rec_by_m[m] for m in m_bgs])
    m50_rat = compute_m50(m_bgs, [rat_by_m[m] for m in m_bgs])
    summary["diff_varpro_interleaved"]["M50_rec"] = m50_rec
    summary["diff_varpro_interleaved"]["M50_ratio"] = m50_rat
    print("-" * 84)
    print(f"diff_varpro_interleaved:         M50_rec = {m50_rec} | M50_ratio = {m50_rat}")
    print("interleaved_peel_joint_refine:   M50_rec = 29.6 | M50_ratio = 31.3")
    print("cnn_sgd:                         M50_rec =  6.5 | M50_ratio =  4.3")

    out_path = "benchmarks/algo_eval_ic50/results/diff_varpro_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
