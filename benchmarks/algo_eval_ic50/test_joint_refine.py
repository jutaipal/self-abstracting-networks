#!/usr/bin/env python3
"""
Test whether adding a joint continuous bank-refinement primitive (interleaved with
discrete residual peeling) breaks the M_bg=48 ceiling on Rung 1 (pushing M50 toward
the Oracle >48), AND test coordinate hill-climbing over the expanded algorithm DSL.

Compares on the exact same held-out Stage 2 seeds (10, 11) across M_bg in {0, 4, 16, 48}:
  1. oracle_true_pwms              (information ceiling)
  2. dsl_v1_winner                 (M50=24.3, no joint continuous bank refinement)
  3. peel_then_joint_refine        (sequential composition: peel all -> joint Adam refine)
  4. interleaved_peel_joint_refine (closed loop: batch peel <-> joint Adam refine every 8 feats)
  5. hillclimb_best                (automated coordinate hill-climbing in expanded DSL)

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/test_joint_refine.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ic50 import (
    compute_m50,
    compute_occupancies,
    evaluate_predictor,
    paired_summary,
    fit_oracle_ridge,
    scan_pwms_torch,
    set_seed,
    _kmer_id_to_pwm,
)
from enumerate_algos import (
    AlgoSpec,
    DSLModel,
    fit_dsl_algo,
    make_problem,
    polish_pwm_from_residual,
    score_kmers,
)


class DifferentiablePWMBank(nn.Module):
    """Differentiable reverse-complement PWM bank + per-motif threshold tau + linear head."""

    def __init__(self, pwms: np.ndarray, taus: np.ndarray, w_ridge: np.ndarray, beta_temp: float = 2.5):
        super().__init__()
        self.pwms = nn.Parameter(torch.from_numpy(pwms.astype(np.float32).copy()))
        self.taus = nn.Parameter(torch.from_numpy(taus.astype(np.float32).copy()))
        self.weights = nn.Parameter(torch.from_numpy(w_ridge[:-1].astype(np.float32).copy()))
        self.bias = nn.Parameter(torch.tensor(float(w_ridge[-1]), dtype=torch.float32))
        self.beta_temp = beta_temp

    def forward_occ(self, x_oh: torch.Tensor) -> torch.Tensor:
        w = self.pwms - self.pwms.mean(dim=1, keepdim=True)
        sc = scan_pwms_torch(x_oh, w)
        return torch.sigmoid(self.beta_temp * (sc - self.taus[None, :]))

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        occ = self.forward_occ(x_oh)
        return occ @ self.weights + self.bias


def joint_refine_bank(
    pwms: np.ndarray,
    taus: np.ndarray,
    w_ridge: np.ndarray,
    x_tr_oh: torch.Tensor,
    y_tr: np.ndarray,
    x_va_oh: torch.Tensor,
    y_va: np.ndarray,
    steps: int = 25,
    lr: float = 0.08,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Jointly refine all currently-peeled PWMs, thresholds tau, and linear weights with AdamW,
    keeping the validation-best checkpoint (guaranteed non-worsening on validation MSE).
    """
    if len(pwms) == 0:
        va_mse = float(np.mean((y_va - w_ridge[-1]) ** 2))
        return pwms, taus, w_ridge, va_mse

    set_seed(seed)
    bank = DifferentiablePWMBank(pwms, taus, w_ridge)
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)

    with torch.no_grad():
        best_va = float(F.mse_loss(bank(x_va_oh), y_va_t).item())
        best_pwms = (bank.pwms - bank.pwms.mean(dim=1, keepdim=True)).detach().cpu().numpy().copy()
        best_taus = bank.taus.detach().cpu().numpy().copy()
        best_w = np.append(bank.weights.detach().cpu().numpy(), float(bank.bias.item())).astype(np.float32)

    opt = torch.optim.AdamW(
        [
            {"params": [bank.pwms, bank.taus], "lr": lr, "weight_decay": 1e-4},
            {"params": [bank.weights, bank.bias], "lr": lr * 0.5, "weight_decay": 1e-4},
        ]
    )

    n = len(y_tr)
    bs = 512
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pred = bank(x_tr_oh[idx])
            loss = F.mse_loss(pred, y_tr_t[idx])
            loss.backward()
            opt.step()

        with torch.no_grad():
            va_mse = float(F.mse_loss(bank(x_va_oh), y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_pwms = (bank.pwms - bank.pwms.mean(dim=1, keepdim=True)).detach().cpu().numpy().copy()
                best_taus = bank.taus.detach().cpu().numpy().copy()
                best_w = np.append(bank.weights.detach().cpu().numpy(), float(bank.bias.item())).astype(np.float32)

    return best_pwms, best_taus, best_w, best_va


def fit_interleaved_peel_refine(
    prob: dict,
    proposer: str = "kmer6_tail_enrich",
    gate: str = "twin_half",
    refine_mode: str = "interleaved",  # none | post_only | interleaved
    refine_every: int = 8,
    refine_steps: int = 20,
    batch_size: int = 4,
    kmer_k: int = 6,
) -> DSLModel:
    """
    Closed-loop two-module learner:
      1. Discrete proposer scans current residual -> twin-half or val-MSE fast gate
      2. Every `refine_every` accepted features, jointly refines ALL peeled PWMs + taus + weights
         with AdamW, slashing cumulative strong-motif residual error so rare motifs emerge!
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

            if gate == "twin_half":
                ok = _passes_twin(o_tr, resid)
            else:
                cand_tr = np.column_stack(occ_tr_cols + [o_tr]) if occ_tr_cols else o_tr[:, None]
                cand_va = np.column_stack(occ_va_cols + [o_va]) if occ_va_cols else o_va[:, None]
                _, va_new = fit_oracle_ridge(cand_tr, y_tr, cand_va, y_va)
                ok = va_new < best_va_mse - 1e-3

            if ok:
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

            # Interleaved joint continuous bank refinement!
            if refine_mode == "interleaved" and since_refine >= refine_every:
                pwms_arr = np.stack(selected_pwms, axis=0)
                taus_arr = np.array(selected_taus, dtype=np.float32)
                pwms_ref, taus_ref, w_ref, va_ref = joint_refine_bank(
                    pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
                    steps=refine_steps, lr=0.08, seed=len(selected_pwms)
                )
                selected_pwms = [pwms_ref[i] for i in range(len(pwms_ref))]
                selected_taus = [float(taus_ref[i]) for i in range(len(taus_ref))]
                best_w = w_ref
                best_va_mse = va_ref
                # Recompute exact occupancies after bank refinement!
                with torch.no_grad():
                    p_all = torch.from_numpy(pwms_ref)
                    t_all = torch.from_numpy(taus_ref)[None, :]
                    mat_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_all) - t_all)).numpy()
                    mat_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_all) - t_all)).numpy()
                occ_tr_cols = [mat_tr[:, i] for i in range(mat_tr.shape[1])]
                occ_va_cols = [mat_va[:, i] for i in range(mat_va.shape[1])]
                since_refine = 0

            x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
            resid = y_tr - (x_full @ best_w)
        else:
            # Before giving up on peeling, if we have unrefined features in interleaved mode, refine once!
            if refine_mode == "interleaved" and since_refine > 0 and len(selected_pwms) > 0:
                pwms_arr = np.stack(selected_pwms, axis=0)
                taus_arr = np.array(selected_taus, dtype=np.float32)
                pwms_ref, taus_ref, w_ref, va_ref = joint_refine_bank(
                    pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
                    steps=refine_steps, lr=0.08, seed=999 + steps
                )
                selected_pwms = [pwms_ref[i] for i in range(len(pwms_ref))]
                selected_taus = [float(taus_ref[i]) for i in range(len(taus_ref))]
                best_w = w_ref
                best_va_mse = va_ref
                with torch.no_grad():
                    p_all = torch.from_numpy(pwms_ref)
                    t_all = torch.from_numpy(taus_ref)[None, :]
                    mat_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_all) - t_all)).numpy()
                    mat_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_all) - t_all)).numpy()
                occ_tr_cols = [mat_tr[:, i] for i in range(mat_tr.shape[1])]
                occ_va_cols = [mat_va[:, i] for i in range(mat_va.shape[1])]
                x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
                resid = y_tr - (x_full @ best_w)
                since_refine = 0
                # Allow previously rejected k-mers to be reconsidered on the MUCH cleaner residual!
                selected_kmers = []
                continue
            consec_rejects += 1
            if consec_rejects >= 2:
                break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)

    if refine_mode in ("post_only", "interleaved") and len(pwms_arr) > 0:
        pwms_arr, taus_arr, best_w, _ = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=35, lr=0.06, seed=4242
        )

    return DSLModel(pwms_arr, taus_arr, best_w)


def run_hillclimb_demo(prob48: dict) -> Tuple[dict, List[dict]]:
    """
    Demonstrate coordinate hill-climbing over the expanded 4-slot DSL on M_bg=48 (seed=0):
      proposer    in [kmer6_corr, kmer6_ttest, kmer6_tail_enrich]
      gate        in [val_mse, twin_half]
      refine_mode in [none, post_only, interleaved]
      batch_size  in [2, 4, 8]
    Starts from a weak point (kmer6_corr, val_mse, none, batch_size=2) and climbs by
    1-coordinate mutations until a local maximum is reached (far fewer evals than 54 full grid).
    """
    space = {
        "proposer": ["kmer6_corr", "kmer6_ttest", "kmer6_tail_enrich"],
        "gate": ["val_mse", "twin_half"],
        "refine_mode": ["none", "post_only", "interleaved"],
        "batch_size": [2, 4, 8],
    }
    cur = {"proposer": "kmer6_corr", "gate": "val_mse", "refine_mode": "none", "batch_size": 2}
    cache: Dict[str, Tuple[float, float, float]] = {}
    trace: List[dict] = []

    def eval_cfg(cfg: dict) -> Tuple[float, float, float]:
        key = json.dumps(cfg, sort_keys=True)
        if key in cache:
            return cache[key]
        t0 = time.perf_counter()
        mod = fit_interleaved_peel_refine(
            prob48,
            proposer=cfg["proposer"],
            gate=cfg["gate"],
            refine_mode=cfg["refine_mode"],
            batch_size=cfg["batch_size"],
        )
        dt = time.perf_counter() - t0
        met = evaluate_predictor(
            mod.predict, prob48["interventions"], prob48["rare_ids"], prob48["null_ids"],
            prob48["seqs_te"], prob48["y_te"], dt
        )
        # Continuous objective for smooth hill-climbing: rare_mean_ratio + 0.5*rare_rec_frac - 2*null_error_rms
        score = met.rare_mean_ratio + 0.5 * met.rare_rec_frac - 2.0 * met.null_error_rms
        cache[key] = (score, met.rare_rec_frac, met.rare_mean_ratio)
        trace.append({
            "eval_idx": len(trace) + 1,
            "cfg": dict(cfg),
            "score": round(score, 4),
            **met.paired_fields(),
            "rare_rec_frac": met.rare_rec_frac,
            "rare_mean_ratio": round(met.rare_mean_ratio, 4),
            "test_r2": round(met.test_r2, 4),
            "sec": round(dt, 2),
        })
        print(
            f"  [HC eval #{len(trace):2d}] score={score:.3f} rec={met.rare_rec_frac:.2f} "
            f"r={met.rare_mean_ratio:.2f} R2={met.test_r2:.3f} ({dt:.1f}s) | {cfg}",
            flush=True,
        )
        return cache[key]

    best_score, _, _ = eval_cfg(cur)
    for round_i in range(3):
        improved = False
        for slot, vals in space.items():
            for v in vals:
                if v == cur[slot]:
                    continue
                cand = dict(cur)
                cand[slot] = v
                sc, _, _ = eval_cfg(cand)
                if sc > best_score + 1e-3:
                    best_score = sc
                    cur = cand
                    improved = True
        if not improved:
            break
    return cur, trace


def main() -> None:
    out_dir = "benchmarks/algo_eval_ic50/results/paired_v2"
    os.makedirs(out_dir, exist_ok=True)

    print("=== PART A: Coordinate Hill-Climbing on M_bg=48 (seed=0) ===", flush=True)
    prob48 = make_problem(m_bg=48, seed=0)
    hc_best, hc_trace = run_hillclimb_demo(prob48)
    print(f"Hill-climber converged in {len(hc_trace)}/54 evals to: {hc_best}", flush=True)
    with open(os.path.join(out_dir, "hillclimb_trace.json"), "w") as f:
        json.dump({"best": hc_best, "trace": hc_trace}, f, indent=2)

    print("\n=== PART B: Held-Out M50 Ladder Verification (fresh seeds 10, 11; M_bg in [0, 4, 16, 48]) ===", flush=True)
    m_bg_list = [0, 4, 16, 48]
    heldout_seeds = [10, 11]
    methods = [
        "oracle_true_pwms",
        "interleaved_peel_joint_refine",
        "hillclimb_best",
        "peel_then_joint_refine",
        "dsl_v1_winner_no_joint",
    ]
    rows = []

    for m_bg in m_bg_list:
        for seed in heldout_seeds:
            prob = make_problem(m_bg=m_bg, seed=seed)

            # 1. Oracle
            t0 = time.perf_counter()
            w_o, _ = fit_oracle_ridge(prob["occ_tr"], prob["y_tr"], prob["occ_va"], prob["y_va"])
            dt_o = time.perf_counter() - t0
            def pred_o(s, lo=prob["lo_pwms"], ta=prob["tau"], ww=w_o):
                o = compute_occupancies(s, lo, ta)
                return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ ww).astype(np.float32)
            m_o = evaluate_predictor(pred_o, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_o)

            # 2. DSL v1 winner (no joint bank refine)
            t0 = time.perf_counter()
            m_v1_mod = fit_interleaved_peel_refine(prob, proposer="kmer6_tail_enrich", gate="twin_half", refine_mode="none", batch_size=4)
            dt_v1 = time.perf_counter() - t0
            m_v1 = evaluate_predictor(m_v1_mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_v1)

            # 3. Peel then joint refine (post_only)
            t0 = time.perf_counter()
            m_post_mod = fit_interleaved_peel_refine(prob, proposer="kmer6_tail_enrich", gate="twin_half", refine_mode="post_only", batch_size=4)
            dt_post = time.perf_counter() - t0
            m_post = evaluate_predictor(m_post_mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_post)

            # 4. Interleaved peel <-> joint refine
            t0 = time.perf_counter()
            m_int_mod = fit_interleaved_peel_refine(prob, proposer="kmer6_tail_enrich", gate="twin_half", refine_mode="interleaved", batch_size=4)
            dt_int = time.perf_counter() - t0
            m_int = evaluate_predictor(m_int_mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_int)

            # 5. Hill-climber winner
            t0 = time.perf_counter()
            m_hc_mod = fit_interleaved_peel_refine(
                prob,
                proposer=hc_best["proposer"],
                gate=hc_best["gate"],
                refine_mode=hc_best["refine_mode"],
                batch_size=hc_best["batch_size"],
            )
            dt_hc = time.perf_counter() - t0
            m_hc = evaluate_predictor(m_hc_mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_hc)

            for name, met in [
                ("oracle_true_pwms", m_o),
                ("interleaved_peel_joint_refine", m_int),
                ("hillclimb_best", m_hc),
                ("peel_then_joint_refine", m_post),
                ("dsl_v1_winner_no_joint", m_v1),
            ]:
                rows.append({
                    "m_bg": m_bg, "seed": seed, "method": name,
                    **met.paired_fields(),
                    "rare_rec_frac": met.rare_rec_frac,
                    "rare_mean_ratio": round(met.rare_mean_ratio, 4),
                    "null_rms": round(met.null_rms, 4),
                    "test_r2": round(met.test_r2, 4),
                    "train_sec": round(met.train_sec, 2),
                })

            print(
                f"M_bg={m_bg:2d} seed={seed} | ora={m_o.rare_rec_frac:.2f}(r={m_o.rare_mean_ratio:.2f}) | "
                f"interleaved={m_int.rare_rec_frac:.2f}(r={m_int.rare_mean_ratio:.2f}, {dt_int:.1f}s) | "
                f"hc={m_hc.rare_rec_frac:.2f}(r={m_hc.rare_mean_ratio:.2f}) | "
                f"post={m_post.rare_rec_frac:.2f}(r={m_post.rare_mean_ratio:.2f}) | "
                f"v1={m_v1.rare_rec_frac:.2f}(r={m_v1.rare_mean_ratio:.2f})",
                flush=True,
            )

    with open(os.path.join(out_dir, "joint_refine_m50.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    summary = {}
    print("\n=== HELD-OUT M50 SUMMARY (JOINT REFINEMENT & HILL-CLIMBING) ===")
    for name in methods:
        rec_c, rat_c, by_m = [], [], {}
        for m_bg in m_bg_list:
            sub = [r for r in rows if r["method"] == name and r["m_bg"] == m_bg]
            rm = float(np.mean([r["rare_rec_frac"] for r in sub]))
            ratm = float(np.mean([r["rare_mean_ratio"] for r in sub]))
            nrms = float(np.mean([r["null_rms"] for r in sub]))
            r2m = float(np.mean([r["test_r2"] for r in sub]))
            sm = float(np.mean([r["train_sec"] for r in sub]))
            rec_c.append(rm)
            rat_c.append(ratm)
            by_m[str(m_bg)] = {
                **paired_summary(sub),
                "rare_rec_frac": round(rm, 4), "rare_mean_ratio": round(ratm, 4),
                "null_rms": round(nrms, 4), "test_r2": round(r2m, 4), "train_sec": round(sm, 2),
            }
        m50_rec = compute_m50(m_bg_list, rec_c, 0.50)
        m50_rat = compute_m50(m_bg_list, rat_c, 0.50)
        summary[name] = {
            "metric": "paired_v2", "M50_rec": m50_rec, "M50_ratio": m50_rat,
            "legacy_M50_rec": compute_m50(m_bg_list, [by_m[str(m)]["legacy_rare_rec_frac"] for m in m_bg_list]),
            "by_m_bg": by_m,
        }
        cstr = "  ".join(f"M{m}:{by_m[str(m)]['rare_rec_frac']:.2f}(r={by_m[str(m)]['rare_mean_ratio']:.2f})" for m in m_bg_list)
        print(f"M50_rec={m50_rec:>5s} | M50_r={m50_rat:>5s} | {cstr} | {name}")

    with open(os.path.join(out_dir, "joint_refine_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
