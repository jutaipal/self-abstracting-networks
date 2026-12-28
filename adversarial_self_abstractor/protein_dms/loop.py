"""Portfolio -> Falsify -> Compose Protein DMS Whitening Loop & Strong-Inference Advisor.

Implements our first-principles discovery protocol for Protein Domain DMS:
  1. Boot with a diverse 4-model biophysical hypothesis portfolio (H1 additive, H2 two-state
     Boltzmann folding, H3 three-state folding+binding, H4 additive + 3D-contact couplings).
  2. Audit all four against locked diverse black boxes (f_BB1 DilatedCNN, f_BB2 Transformer)
     and the Residual Black-Box Hunter r_BB(X) -> Y - f_bio(X).
  3. Falsify weak hypotheses and compose surviving orthogonal mechanisms (winning thermodynamic
     backbone + sparse specific pairwise free-energy couplings on residual-hunter-flagged pairs),
     iterating with reversible validation gating until r_BB is empty!
  4. Design optimal follow-up double/triple mutant DMS libraries combining:
       - 2-Black-Box Epistemic Disagreement |f_BB1(x) - f_BB2(x)|
       - Strong-Inference Biophysical Disagreement |f_H2(x) - f_H4(x)|
       - Biophysical observation-count posterior uncertainty
"""
from __future__ import annotations

import math
import numpy as np
import torch

from ..models_e2e import pearson_r
from .compression import (
    compress_and_refactor_dms_model,
    estimate_p_hat,
    evaluate_probabilistic_nll,
    select_batch_eig_dms,
    total_mdl_score,
)
from .encoding import AA_ALPHABET, apply_mutations, encode_aa_delta_indices, seq_to_mutant_code
from .models_biophys import (
    AdditiveEnergyModel,
    ComposedThermodynamicContactModel,
    ContactCouplingModel,
    ThreeStateFoldingBindingModel,
    TwoStateThermodynamicModel,
)
from .models_e2e import (
    ProteinAttentionNet,
    ProteinDilatedCNN,
    compute_dms_ai_advantage_weights,
    detect_residual_epistatic_pairs,
    extract_epistatic_pairs_from_rbb,
    predict_protein_nn,
    train_protein_nn,
    train_protein_residual_hunter,
)


def extract_contact_pairs(dist_matrix: np.ndarray | None, cutoff_A: float = 8.0, min_seq_sep: int = 3):
    """Extract physical 3D residue contact pairs (i < j) with d_ij <= cutoff_A and |j - i| >= min_seq_sep."""
    if dist_matrix is None:
        return []
    L = dist_matrix.shape[0]
    pairs = []
    for i in range(L):
        for j in range(i + min_seq_sep, L):
            if dist_matrix[i, j] <= cutoff_A:
                pairs.append((i, j))
    return pairs


def run_portfolio_and_whitening(
    splits: dict,
    wt_seq: str,
    dist_matrix: np.ndarray | None = None,
    contact_cutoff_A: float = 8.0,
    max_compose_rounds: int = 3,
    pairs_per_round: int = 6,
    enable_mdl_compression: bool = True,
    seed: int = 42,
    device=None,
):
    """Run full Portfolio -> Expand (r_BB) -> Downward MDL Compress loop on a locked DMS split."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_s, tr_y, tr_ord = splits["train"]
    va_s, va_y, va_ord = splits["val"]
    te_s, te_y, te_ord = splits["test"]
    L = len(wt_seq)

    te_d2 = te_ord == 2
    te_d3 = te_ord >= 3

    def _split_metrics(pred):
        r_all = pearson_r(te_y, pred)
        r2_all = 1.0 - float(np.mean((te_y - pred) ** 2) / max(float(np.var(te_y)), 1e-12))
        r_d2 = pearson_r(te_y[te_d2], pred[te_d2]) if te_d2.any() else float("nan")
        r_d3 = pearson_r(te_y[te_d3], pred[te_d3]) if te_d3.any() else float("nan")
        return {
            "test_r": round(r_all, 4),
            "test_r2": round(r2_all, 4),
            "unseen_doubles_r": round(r_d2, 4),
            "unseen_triples_r": round(r_d3, 4),
        }

    # 1. Train 2 diverse Black-Box baselines (f_BB1 DilatedCNN, f_BB2 Mutation-Set Transformer)
    f_bb1, _ = train_protein_nn(ProteinDilatedCNN(hidden=48), tr_s, tr_y, va_s, va_y, epochs=26, seed=seed, device=dev)
    f_bb2, _ = train_protein_nn(
        ProteinAttentionNet(seq_len=L, wt_seq=wt_seq, d_model=48, n_heads=4, n_layers=2),
        tr_s, tr_y, va_s, va_y, epochs=32, lr=2.5e-3, weight_decay=3e-4, seed=seed + 1, device=dev,
    )
    p_bb1 = predict_protein_nn(f_bb1, te_s, device=dev)
    p_bb2 = predict_protein_nn(f_bb2, te_s, device=dev)
    bb_baselines = {
        "f_BB1_dilated_cnn": _split_metrics(p_bb1),
        "f_BB2_attention": _split_metrics(p_bb2),
        "bb_ensemble": _split_metrics(0.5 * (p_bb1 + p_bb2)),
    }
    print(f"[Black-Box Baselines] f_BB1(CNN)={bb_baselines['f_BB1_dilated_cnn']} | f_BB2(Attn)={bb_baselines['f_BB2_attention']}")

    # 2. Boot 4-model Biophysical Hypothesis Portfolio (H1..H4)
    contacts_3d = extract_contact_pairs(dist_matrix, cutoff_A=contact_cutoff_A, min_seq_sep=3)
    portfolio_models = [
        AdditiveEnergyModel(wt_seq, l2=1e-3),
        TwoStateThermodynamicModel(wt_seq, l2=1e-3),
        ThreeStateFoldingBindingModel(wt_seq, l2=2e-3),
        ContactCouplingModel(wt_seq, contact_pairs=contacts_3d, l2_single=1e-3, l2_pair=4e-3),
    ]
    portfolio_results = {}
    fitted_portfolio = {}
    fitted_rbb = {}
    for idx_m, mod in enumerate(portfolio_models):
        mod.fit_dms(tr_s, tr_y, va_s, va_y, epochs=420, lr=0.05, seed=seed + idx_m, device=dev)
        p_tr = mod.predict(tr_s)
        p_va = mod.predict(va_s)
        p_te = mod.predict(te_s)
        val_mse = float(np.mean((va_y - p_va) ** 2))
        r_bb_m, r_info = train_protein_residual_hunter(
            tr_s, tr_y, p_tr, va_s, va_y, p_va, te_s, te_y, p_te,
            wt_seq=wt_seq, epochs=26, seed=seed + 10 + idx_m, device=dev,
        )
        m_te = _split_metrics(p_te)
        portfolio_results[mod.name] = {
            "val_mse": round(val_mse, 5),
            **m_te,
            "residual_hunter": r_info,
        }
        fitted_portfolio[mod.name] = mod
        fitted_rbb[mod.name] = r_bb_m
        print(
            f"[Portfolio {mod.name:<25}] val_mse={val_mse:.5f} | test_r={m_te['test_r']:.4f} "
            f"(d2={m_te['unseen_doubles_r']:.4f}, d3={m_te['unseen_triples_r']:.4f}) | "
            f"r_BB_resR2={r_info['residual_test_r2']:.4f} var_left={r_info['blackbox_var_fraction_remaining']:.4f}"
        )

    # 3. Falsify & Select Surviving Thermodynamic Backbone on VALIDATION split (zero test leakage!)
    h2_val = portfolio_results["H2_two_state_boltzmann"]["val_mse"]
    h3_val = portfolio_results["H3_three_state_fold_bind"]["val_mse"]
    use_three_state = h3_val < h2_val * 0.995
    bb_key = "H3_three_state_fold_bind" if use_three_state else "H2_two_state_boltzmann"
    cur_model = fitted_portfolio[bb_key]
    cur_rbb = fitted_rbb[bb_key]
    cur_val_mse = min(h2_val, h3_val)
    active_pairs: list[tuple[int, int]] = []
    compose_history = []

    print(f"\n[Compose] Selected backbone={'3-state' if use_three_state else '2-state'} (val_mse={cur_val_mse:.5f})")

    # 4. Iterative Black-Box-to-Biophysics Self-Abstraction (continuously weighted by AI-advantage over f_bio!)
    p_bb2_tr = predict_protein_nn(f_bb2, tr_s, device=dev)
    for rnd in range(1, max_compose_rounds + 1):
        bio_tr_p = cur_model.predict(tr_s)
        tr_resid = tr_y - bio_tr_p
        ai_adv_w = compute_dms_ai_advantage_weights(tr_y, bio_tr_p, p_bb2_tr)
        cands = extract_epistatic_pairs_from_rbb(
            cur_rbb, tr_s, tr_resid, wt_seq, dist_matrix=dist_matrix,
            ai_adv_weights=ai_adv_w, contact_cutoff_A=contact_cutoff_A, min_pair_obs=3,
            top_k=pairs_per_round + len(active_pairs) + 8, device=dev,
        )
        new_pairs = [c["pair"] for c in cands if c["pair"] not in active_pairs][:pairs_per_round]
        if not new_pairs:
            break
        trial_pairs = active_pairs + new_pairs
        # Also test 3-state upgrade during Compose Round 1 if currently 2-state and val_mse improves!
        state_options = [True] if use_three_state else ([False, True] if rnd == 1 else [False])
        best_trial, best_t_vmse, best_ts = None, float("inf"), use_three_state
        for ts_opt in state_options:
            cand_m = ComposedThermodynamicContactModel(
                wt_seq, active_pairs=trial_pairs, three_state=ts_opt,
                l2_single=2.5e-3, l2_pair=4e-3, rank=2,
            ).fit_dms(tr_s, tr_y, va_s, va_y, epochs=480, lr=0.04, seed=seed + 100 + rnd + int(ts_opt), device=dev)
            vm = float(np.mean((va_y - cand_m.predict(va_s)) ** 2))
            if vm < best_t_vmse:
                best_trial, best_t_vmse, best_ts = cand_m, vm, ts_opt

        trial, t_val_mse = best_trial, best_t_vmse
        # Adaptive finite-sample selection guard (Theorem 5.1: scales with sqrt(log(2 + rnd) / N_val))
        va_var = max(float(np.var(va_y)), 1e-6)
        sel_guard = max(1e-4, 0.04 * math.sqrt(math.log(2.0 + rnd) / max(len(va_y), 1)) * va_var)
        accepted = t_val_mse < cur_val_mse - sel_guard

        step_rec = {
            "round": rnd,
            "proposed_pairs": new_pairs,
            "total_pairs": len(trial_pairs),
            "three_state": best_ts,
            "val_mse_before": round(cur_val_mse, 5),
            "val_mse_after": round(t_val_mse, 5),
            "adaptive_guard": round(sel_guard, 5),
            "accepted": accepted,
        }
        if accepted:
            cur_model = trial
            cur_val_mse = t_val_mse
            active_pairs = trial_pairs
            use_three_state = best_ts
            p_tr = cur_model.predict(tr_s)
            p_va = cur_model.predict(va_s)
            p_te = cur_model.predict(te_s)
            cur_rbb, r_info = train_protein_residual_hunter(
                tr_s, tr_y, p_tr, va_s, va_y, p_va, te_s, te_y, p_te,
                wt_seq=wt_seq, epochs=26, seed=seed + 200 + rnd, device=dev,
            )
            m_te = _split_metrics(p_te)
            step_rec["test_metrics"] = m_te
            step_rec["residual_hunter"] = r_info
            print(
                f"[Compose Round {rnd}] ACCEPTED ({'3-state' if use_three_state else '2-state'}) +{len(new_pairs)} r_BB-extracted pairs {new_pairs} | "
                f"val_mse={t_val_mse:.5f} | test_r={m_te['test_r']:.4f} "
                f"(d2={m_te['unseen_doubles_r']:.4f}, d3={m_te['unseen_triples_r']:.4f}) | "
                f"r_BB_resR2={r_info['residual_test_r2']:.4f} var_left={r_info['blackbox_var_fraction_remaining']:.4f}"
            )
            compose_history.append(step_rec)
            # Stop early only if residual hunter finds essentially zero variance AND R2 is near zero
            if r_info["blackbox_var_fraction_remaining"] < 0.002 and r_info["residual_test_r2"] < 0.01:
                break
        else:
            print(f"[Compose Round {rnd}] REJECTED +{len(new_pairs)} pairs (val_mse {t_val_mse:.5f} vs {cur_val_mse:.5f})")
            compose_history.append(step_rec)
            break

    # 5. Mandatory Downward MDL Compression / Refactoring Pass (GENERAL_LEARNING_PRINCIPLE §2.1 & §2.5)
    mdl_report = None
    prob_test = None
    if enable_mdl_compression:
        comp_m, comp_rep, comp_cal = compress_and_refactor_dms_model(
            cur_model, tr_s, tr_y, va_s, va_y, fine_tune_epochs=120, lr=0.015, seed=seed + 300,
        )
        comp_va_mse = float(np.mean((va_y - comp_m.predict(va_s)) ** 2))
        if comp_va_mse <= cur_val_mse + 5e-4 and comp_rep["bits_saved"] > 0:
            cur_model = comp_m
            cur_val_mse = comp_va_mse
            p_te_c = cur_model.predict(te_s)
            prob_test = evaluate_probabilistic_nll(
                te_y, p_te_c, comp_cal.predict_var(estimate_p_hat(cur_model, p_te_c), cur_model.sequence_uncertainty(te_s))
            )
            mdl_report = {**comp_rep, "accepted": True, "compressed_test_metrics": _split_metrics(p_te_c), "compressed_test_prob": prob_test}
            print(
                f"[MDL Compress] ACCEPTED k_eff {comp_rep['before_compression']['k_eff']} -> {comp_rep['after_compression']['k_eff']} "
                f"(saved +{comp_rep['bits_saved']:.1f} bits) | val_mse={comp_va_mse:.5f} | "
                f"test_r={mdl_report['compressed_test_metrics']['test_r']:.4f} | test_NLL={prob_test['nll_bits_per_sample']:.4f} b/s"
            )
        else:
            mdl_report = {**comp_rep, "accepted": False}

    if prob_test is None:
        mi = total_mdl_score(cur_model, tr_s, tr_y, va_s, va_y)
        p_te_f = cur_model.predict(te_s)
        prob_test = evaluate_probabilistic_nll(
            te_y, p_te_f, mi["calibrator"].predict_var(estimate_p_hat(cur_model, p_te_f), cur_model.sequence_uncertainty(te_s))
        )

    return {
        "black_box_baselines": bb_baselines,
        "portfolio": portfolio_results,
        "compose_history": compose_history,
        "mdl_compression": mdl_report,
        "test_probabilistic_nll": prob_test,
        "final_model": cur_model,
        "final_rbb": cur_rbb,
        "fitted_portfolio": fitted_portfolio,
        "f_bb1": f_bb1,
        "f_bb2": f_bb2,
        "active_pairs": active_pairs,
        "top_learned_couplings": cur_model.pair_coupling_norms()[:10] if hasattr(cur_model, "pair_coupling_norms") else [],
    }


def advise_protein_dms_experiments(
    final_bio,
    fitted_portfolio: dict,
    f_bb1,
    f_bb2,
    wt_seq: str,
    existing_seqs: set[str],
    dist_matrix: np.ndarray | None = None,
    n_pool: int = 2500,
    candidate_pool: list[str] | None = None,
    tr_seqs: list[str] | None = None,
    n_select: int = 600,
    use_batch_eig: bool = True,
    seed: int = 0,
    device=None,
):
    """Optimal DMS Mutant Advisor: uses Exact Submodular Laplace Batch EIG when `tr_seqs` is supplied
    (GENERAL_LEARNING_PRINCIPLE §2.7), with Fisher-weighted diverse fallback when `tr_seqs` is omitted.
    """
    rng = np.random.default_rng(seed)
    L = len(wt_seq)
    contacts = extract_contact_pairs(dist_matrix, cutoff_A=8.5, min_seq_sep=3)

    if candidate_pool is not None:
        cands = [s for s in candidate_pool if s not in existing_seqs]
    else:
        cands = []
        seen = set(existing_seqs)
        tries = 0
        while len(cands) < n_pool and tries < n_pool * 8:
            tries += 1
            # Mix 65% 3D-contact double mutants, 25% random double mutants, 10% triple mutants
            u = rng.random()
            if contacts and u < 0.65:
                i, j = contacts[int(rng.integers(0, len(contacts)))]
                pos_list = [i, j]
            elif u < 0.90:
                pos_list = rng.choice(L, size=2, replace=False).tolist()
            else:
                pos_list = rng.choice(L, size=3, replace=False).tolist()
            muts = []
            for p in pos_list:
                alts = [a for a in AA_ALPHABET if a != wt_seq[p]]
                muts.append((int(p), alts[int(rng.integers(0, len(alts)))]))
            s = apply_mutations(wt_seq, muts)
            if s not in seen:
                seen.add(s)
                cands.append(s)

    # If training sequences are supplied and Batch EIG is enabled, use exact submodular Laplace Batch EIG (§2.7)!
    eig_audit = None
    if use_batch_eig and tr_seqs is not None and len(cands) > 0:
        eig_res = select_batch_eig_dms(
            final_bio, fitted_portfolio, f_bb1, f_bb2, wt_seq, tr_seqs, cands,
            n_select=min(n_select, len(cands)), dist_matrix=dist_matrix, device=device,
        )
        eig_audit = {k: v for k, v in eig_res.items() if k not in ("selected_sequences", "selected_indices")}
        sel_set = set(eig_res["selected_indices"])
        order = np.array(
            eig_res["selected_indices"] + [i for i in range(len(cands)) if i not in sel_set],
            dtype=np.int64,
        )
        p_bb1 = predict_protein_nn(f_bb1, cands, device=device)
        p_bb2 = predict_protein_nn(f_bb2, cands, device=device)
        p_bio = final_bio.predict(cands)
        epistemic_bb = np.abs(p_bb1 - p_bb2)
        ai_vs_bio = np.abs(0.5 * (p_bb1 + p_bb2) - p_bio)
        strong_inf = np.zeros(len(cands), dtype=np.float64)
        unc = final_bio.sequence_uncertainty(cands)
        priority = np.linspace(1.0, 0.0, len(cands))
        prio_by_idx = np.zeros(len(cands), dtype=np.float64)
        prio_by_idx[order] = priority
        priority = prio_by_idx
    else:
        p_bb1 = predict_protein_nn(f_bb1, cands, device=device)
        p_bb2 = predict_protein_nn(f_bb2, cands, device=device)
        p_bio = final_bio.predict(cands)
        epistemic_bb = np.abs(p_bb1 - p_bb2)
        ai_vs_bio = np.abs(0.5 * (p_bb1 + p_bb2) - p_bio)

        # Fisher transition-sensitivity weight w_dyn = 4 * p * (1 - p) in [0.15, 1.0]:
        if hasattr(final_bio, "y_min") and hasattr(final_bio, "log_amp"):
            y_lo = float(final_bio.y_min.detach().cpu().item())
            amp = float(np.exp(final_bio.log_amp.detach().cpu().item()))
            p_hat = np.clip((p_bio - y_lo) / max(amp, 1e-6), 0.04, 0.96)
        else:
            lo, hi = float(np.percentile(p_bio, 5)), float(np.percentile(p_bio, 95))
            p_hat = np.clip((p_bio - lo) / max(hi - lo, 1e-6), 0.04, 0.96)
        w_dyn = 4.0 * p_hat * (1.0 - p_hat)

        if "H2_two_state_boltzmann" in fitted_portfolio and "H3_three_state_fold_bind" in fitted_portfolio:
            p_h2 = fitted_portfolio["H2_two_state_boltzmann"].predict(cands)
            p_h3 = fitted_portfolio["H3_three_state_fold_bind"].predict(cands)
            strong_inf = w_dyn * np.abs(p_h2 - p_h3)
        elif "H2_two_state_boltzmann" in fitted_portfolio and "H4_additive_3d_contacts" in fitted_portfolio:
            p_h2 = fitted_portfolio["H2_two_state_boltzmann"].predict(cands)
            p_h4 = fitted_portfolio["H4_additive_3d_contacts"].predict(cands)
            strong_inf = w_dyn * np.abs(p_h2 - p_h4)
        else:
            strong_inf = np.zeros(len(cands), dtype=np.float64)

        unc = final_bio.sequence_uncertainty(cands)

        def _norm(v):
            s = float(np.std(v))
            return (v - float(np.mean(v))) / s if s > 1e-9 else np.zeros_like(v)

        base_priority = (
            1.4 * _norm(w_dyn * epistemic_bb)
            + 1.0 * _norm(strong_inf)
            + 1.1 * _norm(w_dyn * ai_vs_bio)
            + 0.7 * _norm(unc)
        )

        _, is_mut_c = encode_aa_delta_indices(cands, wt_seq)
        cand_pos = [tuple(np.flatnonzero(is_mut_c[r]).tolist()) for r in range(len(cands))]
        pair_cnt = {}
        site_cnt = np.zeros(L, dtype=np.float64)
        raw_order = np.argsort(-base_priority)
        selected = []
        used = set()
        n_rerank = min(len(cands), 1000)
        top_pool = raw_order[: min(len(cands), 2500)].tolist()
        for _ in range(n_rerank):
            best_idx = -1
            best_sc = -1e18
            for idx_c in top_pool:
                if idx_c in used:
                    continue
                ps = cand_pos[idx_c]
                p_pen = 0.8 * pair_cnt.get(ps, 0)
                s_pen = 0.08 * sum(site_cnt[p] for p in ps)
                sc = float(base_priority[idx_c]) - p_pen - s_pen
                if sc > best_sc:
                    best_sc = sc
                    best_idx = idx_c
            if best_idx < 0:
                break
            used.add(best_idx)
            selected.append(best_idx)
            ps = cand_pos[best_idx]
            pair_cnt[ps] = pair_cnt.get(ps, 0) + 1
            for p in ps:
                site_cnt[p] += 1.0
        for idx_c in raw_order:
            if int(idx_c) not in used:
                selected.append(int(idx_c))
        order = np.array(selected, dtype=np.int64)
        priority = base_priority

    top_recs = []
    for k in order[:20]:
        s = cands[int(k)]
        triage = "EXPERIMENT_TARGET" if (epistemic_bb[k] > np.median(epistemic_bb) or strong_inf[k] > np.median(strong_inf)) else (
            "EXTRACTION_TARGET" if ai_vs_bio[k] > 2.0 * max(epistemic_bb[k], 0.01) else "LOW_PRIORITY"
        )
        top_recs.append({
            "mutant": seq_to_mutant_code(s, wt_seq),
            "triage": triage,
            "priority": round(float(priority[k]), 3),
            "bb1_vs_bb2": round(float(epistemic_bb[k]), 4),
            "h2_vs_h4_strong_inf": round(float(strong_inf[k]), 4),
            "ai_vs_bio": round(float(ai_vs_bio[k]), 4),
            "bio_uncertainty": round(float(unc[k]), 3),
        })

    return {
        "designed_sequences": [cands[int(k)] for k in order],
        "top_recommendations": top_recs,
        "eig_bits_audit": eig_audit,
    }
