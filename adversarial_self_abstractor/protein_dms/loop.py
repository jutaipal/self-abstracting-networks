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

import numpy as np
import torch

from ..models_e2e import pearson_r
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
    detect_residual_epistatic_pairs,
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
    seed: int = 42,
    device=None,
):
    """Run full Portfolio -> Falsify -> Compose -> Whiten loop on a locked DMS split."""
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
    for idx_m, mod in enumerate(portfolio_models):
        mod.fit_dms(tr_s, tr_y, va_s, va_y, epochs=420, lr=0.05, seed=seed + idx_m, device=dev)
        p_tr = mod.predict(tr_s)
        p_va = mod.predict(va_s)
        p_te = mod.predict(te_s)
        val_mse = float(np.mean((va_y - p_va) ** 2))
        _, r_info = train_protein_residual_hunter(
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
        print(
            f"[Portfolio {mod.name:<25}] val_mse={val_mse:.5f} | test_r={m_te['test_r']:.4f} "
            f"(d2={m_te['unseen_doubles_r']:.4f}, d3={m_te['unseen_triples_r']:.4f}) | "
            f"r_BB_resR2={r_info['residual_test_r2']:.4f} var_left={r_info['blackbox_var_fraction_remaining']:.4f}"
        )

    # 3. Falsify & Select Surviving Thermodynamic Backbone on VALIDATION split (zero test leakage!)
    h2_val = portfolio_results["H2_two_state_boltzmann"]["val_mse"]
    h3_val = portfolio_results["H3_three_state_fold_bind"]["val_mse"]
    use_three_state = h3_val < h2_val * 0.995
    cur_model = fitted_portfolio["H3_three_state_fold_bind" if use_three_state else "H2_two_state_boltzmann"]
    cur_val_mse = min(h2_val, h3_val)
    active_pairs: list[tuple[int, int]] = []
    compose_history = []

    print(f"\n[Compose] Selected backbone={'3-state' if use_three_state else '2-state'} (val_mse={cur_val_mse:.5f})")

    # 4. Iterative Residual-Hunter-Guided Whitening (add sparse specific pairwise couplings where r_BB sees signal!)
    for rnd in range(1, max_compose_rounds + 1):
        tr_resid = tr_y - cur_model.predict(tr_s)
        cands = detect_residual_epistatic_pairs(
            tr_s, tr_resid, wt_seq, dist_matrix=dist_matrix,
            contact_cutoff_A=contact_cutoff_A, min_pair_obs=3, top_k=pairs_per_round + len(active_pairs) + 6,
        )
        new_pairs = [c["pair"] for c in cands if c["pair"] not in active_pairs][:pairs_per_round]
        if not new_pairs:
            break
        trial_pairs = active_pairs + new_pairs
        trial = ComposedThermodynamicContactModel(
            wt_seq, active_pairs=trial_pairs, three_state=use_three_state,
            l2_single=2.5e-3, l2_pair=4e-3, rank=2,
        ).fit_dms(tr_s, tr_y, va_s, va_y, epochs=460, lr=0.04, seed=seed + 100 + rnd, device=dev)

        t_va_pred = trial.predict(va_s)
        t_val_mse = float(np.mean((va_y - t_va_pred) ** 2))
        accepted = t_val_mse < cur_val_mse - 1e-4

        step_rec = {
            "round": rnd,
            "proposed_pairs": new_pairs,
            "total_pairs": len(trial_pairs),
            "val_mse_before": round(cur_val_mse, 5),
            "val_mse_after": round(t_val_mse, 5),
            "accepted": accepted,
        }
        if accepted:
            cur_model = trial
            cur_val_mse = t_val_mse
            active_pairs = trial_pairs
            p_tr = cur_model.predict(tr_s)
            p_va = cur_model.predict(va_s)
            p_te = cur_model.predict(te_s)
            _, r_info = train_protein_residual_hunter(
                tr_s, tr_y, p_tr, va_s, va_y, p_va, te_s, te_y, p_te,
                wt_seq=wt_seq, epochs=26, seed=seed + 200 + rnd, device=dev,
            )
            m_te = _split_metrics(p_te)
            step_rec["test_metrics"] = m_te
            step_rec["residual_hunter"] = r_info
            print(
                f"[Compose Round {rnd}] ACCEPTED +{len(new_pairs)} pairs {new_pairs} | "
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

    return {
        "black_box_baselines": bb_baselines,
        "portfolio": portfolio_results,
        "compose_history": compose_history,
        "final_model": cur_model,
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
    seed: int = 0,
    device=None,
):
    """Dual-Disagreement Strong-Inference DMS Mutant Advisor.

    Scores a candidate pool (either generatively sampled or provided from real unqueried
    experimental variants) of novel double & triple mutants by:
      1. 2-Black-Box Epistemic Disagreement: |f_BB1(x) - f_BB2(x)|
      2. Strong-Inference Biophysical Disagreement: |f_H2(x) - f_H4(x)| (global folding vs direct contacts!)
      3. AI-vs-Biophysical Disagreement: |0.5*(f_BB1 + f_BB2) - f_bio(x)|
      4. Biophysical observation-count uncertainty (under-sampled mutations / contact pairs)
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

    p_bb1 = predict_protein_nn(f_bb1, cands, device=device)
    p_bb2 = predict_protein_nn(f_bb2, cands, device=device)
    p_bio = final_bio.predict(cands)
    epistemic_bb = np.abs(p_bb1 - p_bb2)
    ai_vs_bio = np.abs(0.5 * (p_bb1 + p_bb2) - p_bio)

    # Strong-inference disagreement between rival biophysical hypotheses (H2 vs H4)
    if "H2_two_state_boltzmann" in fitted_portfolio and "H4_additive_3d_contacts" in fitted_portfolio:
        p_h2 = fitted_portfolio["H2_two_state_boltzmann"].predict(cands)
        p_h4 = fitted_portfolio["H4_additive_3d_contacts"].predict(cands)
        strong_inf = np.abs(p_h2 - p_h4)
    else:
        strong_inf = np.zeros(len(cands), dtype=np.float64)

    unc = final_bio.sequence_uncertainty(cands)
    # Normalize components to comparable scales
    def _norm(v):
        s = float(np.std(v))
        return (v - float(np.mean(v))) / s if s > 1e-9 else np.zeros_like(v)

    priority = 1.5 * _norm(epistemic_bb) + 1.2 * _norm(strong_inf) + 0.8 * _norm(ai_vs_bio) + 0.6 * _norm(unc)
    order = np.argsort(-priority)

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
    }
