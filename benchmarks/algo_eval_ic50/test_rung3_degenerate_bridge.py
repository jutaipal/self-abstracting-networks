#!/usr/bin/env python3
"""
Rung 3: Realistic Degenerate-PWM + Power-Law Masking Bridge (toward PWM500).

Stress-tests whether our Rung 1-2 algorithmic gains survive realistic motif degeneracy,
longer sequences, and higher masking density:
  - Width W = 9 bp degenerate PWMs (Dirichlet conc = 0.25, realistic fuzziness & low-IC gaps)
  - Sequence length L = 128 bp, N_train = 3000, N_val = 600, N_test = 600
  - Sweeps co-active power-law masking density M_bg in {8, 32, 80}
  - 6 rare strong targets (p = 0.06, beta = +-2.0) + 4 null controls (beta = 0.0)

Compares 5 arms on identical splits and held-out matched-pair interventions:
  1. oracle_true_pwms              (information ceiling)
  2. cnn_sgd                       (end-to-end RC 1D CNN, W=9)
  3. bottom_up_kmer6_consolidated  (Rung 1 winner: contiguous 6-mer + interleaved refine + consolidate)
  4. bottom_up_gapped_consolidated (+ gapped 3-gap-3 seed proposer inspired by autoseed!)
  5. mixed_75pct_prior_gapped      (75% perturbed top-down priors + gapped/contiguous bottom-up + consolidate)

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/test_rung3_degenerate_bridge.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ic50 import (
    RC_IDX,
    calibrate_thresholds,
    compute_m50,
    compute_occupancies,
    evaluate_predictor,
    fit_cnn_sgd,
    fit_oracle_ridge,
    generate_dataset,
    generate_interventions,
    onehot_from_ints,
    pwm_to_logodds,
    scan_pwms_torch,
    set_seed,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)
from enumerate_algos import DSLModel, polish_pwm_from_residual, score_kmers
from test_joint_refine import joint_refine_bank
from test_rung1_consolidate import consolidate_bank


def sample_degenerate_pwms(
    n_motifs: int, width: int, rng: np.random.Generator, conc: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample realistic degenerate 9-bp PWMs (moderate IC, possible low-IC internal gap columns)."""
    probs_list, lo_list, cons_list = [], [], []
    attempts = 0
    while len(probs_list) < n_motifs:
        attempts += 1
        if attempts > n_motifs * 300:
            raise RuntimeError("Could not sample distinct degenerate PWMs")
        cols = rng.dirichlet(np.full(4, conc), size=width).T  # [4, W]
        # Require at least 5 informative columns (>= 0.65), allowing up to 4 fuzzy/gap columns!
        if np.sum(cols.max(axis=0) >= 0.65) < 5:
            continue
        # Ensure total IC is biologically realistic (>= 7.5 bits over 9 bp)
        ent = -np.sum(cols * np.log2(np.clip(cols, 1e-6, 1.0)), axis=0)
        ic = float(np.sum(2.0 - ent))
        if ic < 7.5:
            continue
        cons = cols.argmax(axis=0)
        rc_cons = RC_IDX[cons[::-1]]
        if np.sum(cons != rc_cons) < 3:
            continue
        too_close = False
        for prev in cons_list:
            if np.sum(cons != prev) < 4 or np.sum(rc_cons != prev) < 4:
                too_close = True
                break
        if too_close:
            continue
        probs_list.append(cols.astype(np.float32))
        lo_list.append(pwm_to_logodds(cols))
        cons_list.append(cons)
    return np.stack(probs_list, axis=0), np.stack(lo_list, axis=0)


def _encode_gapped_3n2n3(seqs: np.ndarray, gap: int = 2) -> np.ndarray:
    """
    Encode canonical gapped 6-mer seeds (3 bp + `gap` wildcards + 3 bp, total span 6+gap bp)
    into integer IDs in [0, 4096), invariant to reverse complement.
    """
    n, length = seqs.shape
    span = 6 + gap
    n_pos = length - span + 1
    offsets = [0, 1, 2, 3 + gap, 4 + gap, 5 + gap]
    powers = 4 ** np.arange(5, -1, -1, dtype=np.int32)
    rc_powers = 4 ** np.arange(0, 6, dtype=np.int32)
    fwd = np.zeros((n, n_pos), dtype=np.int32)
    rev = np.zeros((n, n_pos), dtype=np.int32)
    for j, off in enumerate(offsets):
        sl = seqs[:, off : off + n_pos].astype(np.int32)
        fwd += sl * powers[j]
        rev += (3 - sl) * rc_powers[j]
    return np.minimum(fwd, rev)


def _gapped_id_to_pwm(kmer_id: int, width: int, gap: int = 2) -> np.ndarray:
    bases = []
    x = int(kmer_id)
    for _ in range(6):
        bases.append(x % 4)
        x //= 4
    bases = bases[::-1]
    probs = np.full((4, width), 0.25, dtype=np.float32)
    span = 6 + gap
    offset = max((width - span) // 2, 0)
    cols = [0, 1, 2, 3 + gap, 4 + gap, 5 + gap]
    for b, c in zip(bases, cols):
        if offset + c < width:
            probs[:, offset + c] = 0.05
            probs[b, offset + c] = 0.85
    return pwm_to_logodds(probs)


def make_rung3_problem(
    m_bg: int, seed: int, n_train: int = 2400, n_val: int = 500, n_test: int = 500
) -> dict:
    run_seed = 3000 + m_bg * 10 + seed
    set_seed(run_seed)
    rng = np.random.default_rng(run_seed)
    n_rare, n_null, seq_len, width = 6, 4, 100, 9
    m_total = n_rare + n_null + m_bg

    probs, lo_pwms = sample_degenerate_pwms(m_total, width, rng, conc=0.25)
    tau = calibrate_thresholds(lo_pwms, width, seq_len, rng)

    plant_probs = np.empty(m_total, dtype=np.float32)
    betas = np.empty(m_total, dtype=np.float32)
    for k in range(n_rare):
        plant_probs[k] = 0.06
        betas[k] = 2.0 if (k % 2 == 0) else -2.0
    for k in range(n_rare, n_rare + n_null):
        plant_probs[k] = 0.10
        betas[k] = 0.0
    # Power-law masking background motifs
    for idx, k in enumerate(range(n_rare + n_null, m_total)):
        rank = idx + 1
        plant_probs[k] = float(np.clip(0.36 * (rank ** -0.28), 0.10, 0.36))
        mag = float(np.clip(3.0 * (rank ** -0.18), 1.4, 3.0))
        betas[k] = mag if (idx % 2 == 0) else -mag

    seqs_tr, y_tr, occ_tr = generate_dataset(n_train, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)
    seqs_va, y_va, occ_va = generate_dataset(n_val, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)
    seqs_te, y_te, _ = generate_dataset(n_test, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)

    rare_ids = list(range(n_rare))
    null_ids = list(range(n_rare, n_rare + n_null))
    bg_ids = list(range(n_rare + n_null, m_total))
    interventions = generate_interventions(
        100, seq_len, probs, lo_pwms, tau, plant_probs, betas, rare_ids + null_ids, rng
    )

    # 75% of background motifs supplied as perturbed top-down priors (SD=0.45)
    n_sup = int(round(0.75 * m_bg))
    sup_ids = bg_ids[:n_sup]
    sup_pwms_pert = lo_pwms[sup_ids] + rng.normal(0.0, 0.45, size=lo_pwms[sup_ids].shape).astype(np.float32)
    sup_pwms_pert = sup_pwms_pert - sup_pwms_pert.mean(axis=1, keepdims=True)
    sup_taus_pert = calibrate_thresholds(sup_pwms_pert, width, seq_len, rng)

    # Precompute contiguous 6-mer AND gapped (3-gap2-3) presence matrices
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(seqs_va))
    bg_ints = rng.integers(0, 4, size=(256, seq_len), dtype=np.int8)
    bg_oh = torch.from_numpy(onehot_from_ints(bg_ints))

    km6 = _encode_canonical_kmers(seqs_tr, 6)
    pres6 = np.zeros((n_train, 4096), dtype=np.float32)
    pres6[np.broadcast_to(np.arange(n_train)[:, None], km6.shape), km6] = 1.0
    cnt6 = pres6.sum(axis=0)
    val6 = cnt6 >= 12.0

    kmg = _encode_gapped_3n2n3(seqs_tr, gap=2)
    presg = np.zeros((n_train, 4096), dtype=np.float32)
    presg[np.broadcast_to(np.arange(n_train)[:, None], kmg.shape), kmg] = 1.0
    cntg = presg.sum(axis=0)
    valg = cntg >= 12.0

    return {
        "m_total": m_total, "width": width, "seq_len": seq_len,
        "lo_pwms": lo_pwms, "tau": tau,
        "rare_ids": rare_ids, "null_ids": null_ids,
        "sup_pwms_pert": sup_pwms_pert, "sup_taus_pert": sup_taus_pert,
        "seqs_tr": seqs_tr, "y_tr": y_tr, "occ_tr": occ_tr,
        "seqs_va": seqs_va, "y_va": y_va, "occ_va": occ_va,
        "seqs_te": seqs_te, "y_te": y_te,
        "interventions": interventions,
        "x_tr_oh": x_tr_oh, "x_va_oh": x_va_oh, "bg_oh": bg_oh,
        "pres6": pres6, "cnt6": cnt6, "val6": val6,
        "presg": presg, "cntg": cntg, "valg": valg,
    }


def fit_rung3_peel_consolidate(
    prob: dict,
    use_gapped: bool = False,
    use_prior: bool = False,
    refine_every: int = 10,
    refine_steps: int = 16,
    batch_size: int = 4,
) -> Tuple[DSLModel, dict]:
    seqs_tr, y_tr = prob["seqs_tr"], prob["y_tr"]
    seqs_va, y_va = prob["seqs_va"], prob["y_va"]
    x_tr_oh, x_va_oh, bg_oh = prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"]
    width = prob["width"]
    n_tr = len(seqs_tr)
    half = n_tr // 2

    selected_pwms: List[np.ndarray] = []
    selected_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []
    n_protected = 0

    if use_prior and len(prob["sup_pwms_pert"]) > 0:
        p_td = prob["sup_pwms_pert"].copy()
        t_td = prob["sup_taus_pert"].copy()
        o_tr_td = compute_occupancies(seqs_tr, p_td, t_td)
        o_va_td = compute_occupancies(seqs_va, p_td, t_td)
        w_td, _ = fit_oracle_ridge(o_tr_td, y_tr, o_va_td, y_va)
        p_td, t_td, w_td, _ = joint_refine_bank(
            p_td, t_td, w_td, x_tr_oh, y_tr, x_va_oh, y_va, steps=22, lr=0.07, seed=101
        )
        o_tr_td = compute_occupancies(seqs_tr, p_td, t_td)
        o_va_td = compute_occupancies(seqs_va, p_td, t_td)
        n_protected = len(p_td)
        selected_pwms = [p_td[i] for i in range(n_protected)]
        selected_taus = [float(t_td[i]) for i in range(n_protected)]
        occ_tr_cols = [o_tr_td[:, i] for i in range(n_protected)]
        occ_va_cols = [o_va_td[:, i] for i in range(n_protected)]
        best_w, best_va = fit_oracle_ridge(o_tr_td, y_tr, o_va_td, y_va)
        resid = y_tr - (np.hstack([o_tr_td, np.ones((n_tr, 1), dtype=np.float32)]) @ best_w)
    else:
        best_va = float(np.mean((y_va - y_tr.mean()) ** 2))
        best_w = np.array([y_tr.mean()], dtype=np.float32)
        resid = (y_tr - y_tr.mean()).astype(np.float32)

    max_features = prob["m_total"] + 12
    used_6, used_g = set(), set()
    since_refine = 0
    refine_cycles = 0
    consec_rej = 0

    def _passes_twin(o: np.ndarray, r: np.ndarray) -> bool:
        o1, r1 = o[:half], r[:half]
        o2, r2 = o[half:], r[half:]
        o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
        o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
        c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
        c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
        t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
        return (t1 * t2 > 0.0) and (min(abs(t1), abs(t2)) >= 2.2)

    def _refine_and_consolidate(seed_off: int):
        nonlocal selected_pwms, selected_taus, occ_tr_cols, occ_va_cols
        nonlocal best_w, best_va, resid, since_refine, refine_cycles, used_6, used_g
        pwms_arr = np.stack(selected_pwms, axis=0)
        taus_arr = np.array(selected_taus, dtype=np.float32)
        pwms_ref, taus_ref, w_ref, _ = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=refine_steps, lr=0.07, seed=seed_off
        )
        mat_tr = compute_occupancies(seqs_tr, pwms_ref, taus_ref)
        mat_va = compute_occupancies(seqs_va, pwms_ref, taus_ref)

        if n_protected == 0:
            pwms_c, taus_c, w_c, mat_tr_c, mat_va_c, va_c, _, _ = consolidate_bank(
                pwms_ref, taus_ref, w_ref, mat_tr, y_tr, mat_va, y_va
            )
            selected_pwms = [pwms_c[i] for i in range(len(pwms_c))]
            selected_taus = [float(taus_c[i]) for i in range(len(taus_c))]
            occ_tr_cols = [mat_tr_c[:, i] for i in range(mat_tr_c.shape[1])]
            occ_va_cols = [mat_va_c[:, i] for i in range(mat_va_c.shape[1])]
            best_w, best_va = w_c, va_c
        else:
            bu_p = pwms_ref[n_protected:]
            bu_t = taus_ref[n_protected:]
            if len(bu_p) > 1:
                w_td, _ = fit_oracle_ridge(mat_tr[:, :n_protected], y_tr, mat_va[:, :n_protected], y_va)
                r_tr_td = y_tr - (np.hstack([mat_tr[:, :n_protected], np.ones((n_tr, 1), dtype=np.float32)]) @ w_td)
                r_va_td = y_va - (np.hstack([mat_va[:, :n_protected], np.ones((len(seqs_va), 1), dtype=np.float32)]) @ w_td)
                w_bu, _ = fit_oracle_ridge(mat_tr[:, n_protected:], r_tr_td, mat_va[:, n_protected:], r_va_td)
                bu_pc, bu_tc, _, bu_trc, bu_vac, _, _, _ = consolidate_bank(
                    bu_p, bu_t, w_bu, mat_tr[:, n_protected:], r_tr_td, mat_va[:, n_protected:], r_va_td
                )
                pwms_ref = np.concatenate([pwms_ref[:n_protected], bu_pc], axis=0)
                taus_ref = np.concatenate([taus_ref[:n_protected], bu_tc], axis=0)
                mat_tr = np.hstack([mat_tr[:, :n_protected], bu_trc])
                mat_va = np.hstack([mat_va[:, :n_protected], bu_vac])
            selected_pwms = [pwms_ref[i] for i in range(len(pwms_ref))]
            selected_taus = [float(taus_ref[i]) for i in range(len(taus_ref))]
            occ_tr_cols = [mat_tr[:, i] for i in range(mat_tr.shape[1])]
            occ_va_cols = [mat_va[:, i] for i in range(mat_va.shape[1])]
            best_w, best_va = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)

        mat_now = np.column_stack(occ_tr_cols)
        resid = y_tr - (np.hstack([mat_now, np.ones((n_tr, 1), dtype=np.float32)]) @ best_w)
        since_refine = 0
        refine_cycles += 1
        used_6.clear()
        used_g.clear()

    for step in range(max_features + 12):
        if len(selected_pwms) >= max_features:
            break
        sc6 = score_kmers(prob["pres6"], prob["cnt6"], prob["val6"], resid, "kmer6_tail_enrich")
        for u in used_6:
            sc6[u] = -1.0
        cands: List[Tuple[float, str, int]] = []
        for cid in np.argsort(sc6)[-(batch_size * 2) :][::-1]:
            if sc6[cid] > 0:
                cands.append((float(sc6[cid]), "6mer", int(cid)))
        if use_gapped:
            scg = score_kmers(prob["presg"], prob["cntg"], prob["valg"], resid, "kmer6_tail_enrich")
            for u in used_g:
                scg[u] = -1.0
            for cid in np.argsort(scg)[-(batch_size * 2) :][::-1]:
                if scg[cid] > 0:
                    cands.append((float(scg[cid]), "gap", int(cid)))
        cands.sort(key=lambda x: x[0], reverse=True)

        accepted = 0
        for _, kind, cid in cands[: batch_size * 3]:
            if accepted >= batch_size or len(selected_pwms) >= max_features:
                break
            if kind == "6mer":
                used_6.add(cid)
                init_pwm = _kmer_id_to_pwm(cid, 6, width)
            else:
                used_g.add(cid)
                init_pwm = _gapped_id_to_pwm(cid, width, gap=2)
            pwm = polish_pwm_from_residual(init_pwm, x_tr_oh, resid, width)
            with torch.no_grad():
                p_t = torch.from_numpy(pwm[None, :, :])
                sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
                p99 = float(np.percentile(sc_bg, 99.0))
                max_s = float(np.sum(pwm.max(axis=0)))
                tau_c = p99 + 0.22 * max(max_s - p99, 1.0)
                o_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau_c)).numpy()
                o_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau_c)).numpy()

            if occ_tr_cols:
                prev_mat = np.column_stack(occ_tr_cols)
                o_c = o_tr - o_tr.mean()
                p_c = prev_mat - prev_mat.mean(axis=0, keepdims=True)
                corrs = np.abs(p_c.T @ o_c) / (np.sqrt(np.sum(p_c * p_c, axis=0) * np.sum(o_c * o_c)) + 1e-8)
                if float(np.max(corrs)) > 0.68:
                    continue

            if not _passes_twin(o_tr, resid):
                continue

            selected_pwms.append(pwm)
            selected_taus.append(tau_c)
            occ_tr_cols.append(o_tr)
            occ_va_cols.append(o_va)
            accepted += 1
            since_refine += 1

        if accepted > 0:
            consec_rej = 0
            mat_tr = np.column_stack(occ_tr_cols)
            mat_va = np.column_stack(occ_va_cols)
            best_w, best_va = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)
            if since_refine >= refine_every:
                _refine_and_consolidate(100 + refine_cycles)
            else:
                resid = y_tr - (np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)]) @ best_w)
        else:
            if since_refine > 0 and len(selected_pwms) > 0:
                _refine_and_consolidate(500 + refine_cycles)
                continue
            consec_rej += 1
            if consec_rej >= 2:
                break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)
    if len(pwms_arr) > 0:
        pwms_arr, taus_arr, best_w, _ = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va, steps=20, lr=0.06, seed=4242
        )
    return DSLModel(pwms_arr, taus_arr, best_w), {"n_final": len(pwms_arr), "refine_cycles": refine_cycles}


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--m-bg", type=int, nargs="+", default=[8, 24, 60])
    p.add_argument("--seeds", type=int, nargs="+", default=[30, 31])
    p.add_argument("--append", action="store_true")
    args = p.parse_args()

    out_dir = "benchmarks/algo_eval_ic50/results"
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, "rung3_degenerate_results.tsv")
    methods = [
        "oracle_true_pwms",
        "mixed_75pct_prior_gapped",
        "bottom_up_gapped_consolidated",
        "bottom_up_kmer6_consolidated",
        "cnn_sgd",
    ]
    rows = []
    if args.append and os.path.exists(tsv_path):
        with open(tsv_path) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows.append({
                    "m_bg": int(r["m_bg"]),
                    "seed": int(r["seed"]),
                    "method": r["method"],
                    "rare_rec_frac": float(r["rare_rec_frac"]),
                    "rare_mean_ratio": float(r["rare_mean_ratio"]),
                    "null_rms": float(r["null_rms"]),
                    "test_r2": float(r["test_r2"]),
                    "train_sec": float(r["train_sec"]),
                })

    print(f"=== RUNG 3: Degenerate 9-bp PWM + Power-Law Masking Bridge (M_bg={args.m_bg}, seeds={args.seeds}, L=100) ===", flush=True)
    for m_bg in args.m_bg:
        for seed in args.seeds:
            prob = make_rung3_problem(m_bg=m_bg, seed=seed)

            # 1. Oracle
            t0 = time.perf_counter()
            w_o, _ = fit_oracle_ridge(prob["occ_tr"], prob["y_tr"], prob["occ_va"], prob["y_va"])
            dt_o = time.perf_counter() - t0
            def pred_o(s, lo=prob["lo_pwms"], ta=prob["tau"], ww=w_o):
                o = compute_occupancies(s, lo, ta)
                return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ ww).astype(np.float32)
            m_o = evaluate_predictor(pred_o, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_o)

            # 2. CNN SGD
            t0 = time.perf_counter()
            cnn, _ = fit_cnn_sgd(
                prob["seqs_tr"], prob["y_tr"], prob["seqs_va"], prob["y_va"],
                n_filters=max(48, prob["m_total"] + 16), width=9, epochs=24, seed=3000 + m_bg + seed
            )
            dt_cnn = time.perf_counter() - t0
            def pred_c(s, net=cnn):
                with torch.no_grad():
                    return net(torch.from_numpy(onehot_from_ints(s))).numpy()
            m_cnn = evaluate_predictor(pred_c, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_cnn)

            # 3. Bottom-up contiguous 6-mer consolidated
            t0 = time.perf_counter()
            mod_k6, _ = fit_rung3_peel_consolidate(prob, use_gapped=False, use_prior=False)
            dt_k6 = time.perf_counter() - t0
            m_k6 = evaluate_predictor(mod_k6.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_k6)

            # 4. Bottom-up gapped+contiguous consolidated
            t0 = time.perf_counter()
            mod_gp, _ = fit_rung3_peel_consolidate(prob, use_gapped=True, use_prior=False)
            dt_gp = time.perf_counter() - t0
            m_gp = evaluate_predictor(mod_gp.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_gp)

            # 5. Mixed 75% top-down prior + gapped bottom-up consolidated
            t0 = time.perf_counter()
            mod_mx, _ = fit_rung3_peel_consolidate(prob, use_gapped=True, use_prior=True)
            dt_mx = time.perf_counter() - t0
            m_mx = evaluate_predictor(mod_mx.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_mx)

            for name, met in [
                ("oracle_true_pwms", m_o),
                ("mixed_75pct_prior_gapped", m_mx),
                ("bottom_up_gapped_consolidated", m_gp),
                ("bottom_up_kmer6_consolidated", m_k6),
                ("cnn_sgd", m_cnn),
            ]:
                rows.append({
                    "m_bg": m_bg, "seed": seed, "method": name,
                    "rare_rec_frac": round(met.rare_rec_frac, 4),
                    "rare_mean_ratio": round(met.rare_mean_ratio, 4),
                    "null_rms": round(met.null_rms, 4),
                    "test_r2": round(met.test_r2, 4),
                    "train_sec": round(met.train_sec, 2),
                })

            print(
                f"M_bg={m_bg:2d} s={seed} | ora={m_o.rare_rec_frac:.2f}(r={m_o.rare_mean_ratio:.2f}) | "
                f"mix75={m_mx.rare_rec_frac:.2f}(r={m_mx.rare_mean_ratio:.2f}, R2={m_mx.test_r2:.3f}, {dt_mx:.1f}s) | "
                f"gapBU={m_gp.rare_rec_frac:.2f}(r={m_gp.rare_mean_ratio:.2f}, R2={m_gp.test_r2:.3f}) | "
                f"k6BU={m_k6.rare_rec_frac:.2f}(r={m_k6.rare_mean_ratio:.2f}, R2={m_k6.test_r2:.3f}) | "
                f"cnn={m_cnn.rare_rec_frac:.2f}(r={m_cnn.rare_mean_ratio:.2f})",
                flush=True,
            )

    with open(tsv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    all_m_vals = sorted({r["m_bg"] for r in rows})
    summary = {}
    print("\n=== RUNG 3 DEGENERATE-PWM M50 SUMMARY ===")
    for name in methods:
        rec_c, rat_c, by_m = [], [], {}
        for m_bg in all_m_vals:
            sub = [r for r in rows if r["method"] == name and r["m_bg"] == m_bg]
            rm = float(np.mean([r["rare_rec_frac"] for r in sub]))
            ratm = float(np.mean([r["rare_mean_ratio"] for r in sub]))
            r2m = float(np.mean([r["test_r2"] for r in sub]))
            nrms = float(np.mean([r["null_rms"] for r in sub]))
            rec_c.append(rm)
            rat_c.append(ratm)
            by_m[str(m_bg)] = {"rare_rec_frac": round(rm, 4), "rare_mean_ratio": round(ratm, 4), "test_r2": round(r2m, 4), "null_rms": round(nrms, 4)}
        m50_rec = compute_m50(all_m_vals, rec_c, 0.50)
        m50_r = compute_m50(all_m_vals, rat_c, 0.50)
        summary[name] = {"M50_rec": m50_rec, "M50_ratio": m50_r, "by_m_bg": by_m}
        cstr = "  ".join(f"M{m}:{by_m[str(m)]['rare_rec_frac']:.2f}(r={by_m[str(m)]['rare_mean_ratio']:.2f},R2={by_m[str(m)]['test_r2']:.2f})" for m in all_m_vals)
        print(f"M50_rec={m50_rec:>5s} | M50_r={m50_r:>5s} | {cstr} | {name}")

    with open(os.path.join(out_dir, "rung3_degenerate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
