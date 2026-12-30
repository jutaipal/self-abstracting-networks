"""Reproducible Leave-One-Cluster-Out (LOCO) Orthogonality Audit vs. Published ΔΔG Predictors.

Quantifies:
  1. Standalone comparison of SAN PureBiophys ASA (40 params) vs ProteinDPO, ThermoMPNN, SaProtdG, ESM3dG
     on the exact 28 unseen MegaScale test proteins (28,172 point mutants, 17 WT_clusters, <=26.6% seq-id).
  2. Point-prediction orthogonality: error correlation, partial correlation r(y, SAN | pub), and strict
     Leave-One-Cluster-Out (LOCO) blending (pub only vs pub + SAN PureBiophys vs pub + SAN_ASA_Guided_NN).
  3. Probabilistic uncertainty orthogonality: transferring SAN's 4-parameter physical variance law
     ([CN_8A, |dV|, pLDDT], fit purely on train/val) onto unmodified published point predictions via a
     single LOCO temperature scale factor.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import evaluate_per_protein_stability

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
RESULTS_DIR = REPO_ROOT / "results"


def main() -> None:
    pq = RESULTS_DIR / "mission2_test_predictions.parquet"
    if not pq.exists():
        pq = DATA_DIR / "mission2_test_predictions.parquet"
    df = pd.read_parquet(pq)
    y = df["y_true"].to_numpy(dtype=np.float64)
    wtn = df["WT_name"].to_numpy()
    cl = df["WT_cluster"].to_numpy()
    cn8 = df["cn_8A"].to_numpy(dtype=np.float64)
    uniq_cl = sorted(set(cl.tolist()))

    p_san = df["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    s_san = df["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    p_fbb = df["pred_f_BB_NoASA"].to_numpy(dtype=np.float64)
    p_snn = df["pred_SAN_ASA_Guided_NN"].to_numpy(dtype=np.float64)

    def loco_fit_predict(X_mat: np.ndarray):
        preds = np.zeros(len(y), dtype=np.float64)
        coefs = []
        for hold_c in uniq_cl:
            m_te = cl == hold_c
            m_tr = ~m_te
            A_tr = np.column_stack([X_mat[m_tr], np.ones(np.sum(m_tr))])
            A_te = np.column_stack([X_mat[m_te], np.ones(np.sum(m_te))])
            w, *_ = np.linalg.lstsq(A_tr, y[m_tr], rcond=None)
            preds[m_te] = A_te @ w
            coefs.append(w.tolist())
        return preds, np.mean(coefs, axis=0).tolist()

    out = {"n_mutants": int(len(y)), "n_proteins": int(df["WT_name"].nunique()), "n_clusters": len(uniq_cl), "comparisons": {}}
    pubs = [
        ("Published_ProteinDPO", "ProteinDPO"),
        ("Published_ThermoMPNN", "ThermoMPNN"),
        ("Published_SaProtdG", "SaProtdG"),
        ("Published_ESM3dG", "ESM3dG"),
    ]
    for col_k, label in pubs:
        p_pub = df[f"pred_{col_k}"].to_numpy(dtype=np.float64)
        err_corr = float(pearsonr(y - p_pub, y - p_san)[0])
        b_p = np.polyfit(p_pub, y, 1)
        b_s = np.polyfit(p_pub, p_san, 1)
        partial_r = float(pearsonr(y - np.polyval(b_p, p_pub), p_san - np.polyval(b_s, p_pub))[0])

        ev_raw = evaluate_per_protein_stability(wtn, y, p_pub, cn_8A=cn8)
        p_loco_pub, _ = loco_fit_predict(p_pub[:, None])
        p_loco_san, w_san = loco_fit_predict(np.column_stack([p_pub, p_san]))
        p_loco_fbb, _ = loco_fit_predict(np.column_stack([p_pub, p_fbb]))
        p_loco_snn, w_snn = loco_fit_predict(np.column_stack([p_pub, p_snn]))

        ev_lp = evaluate_per_protein_stability(wtn, y, p_loco_pub, cn_8A=cn8)
        ev_ls = evaluate_per_protein_stability(wtn, y, p_loco_san, cn_8A=cn8)
        ev_lf = evaluate_per_protein_stability(wtn, y, p_loco_fbb, cn_8A=cn8)
        ev_ln = evaluate_per_protein_stability(wtn, y, p_loco_snn, cn_8A=cn8)

        s_pub_loco = np.zeros(len(y), dtype=np.float64)
        for hold_c in uniq_cl:
            m_te = cl == hold_c
            m_tr = ~m_te
            sc = math.sqrt(float(np.mean(((y[m_tr] - p_pub[m_tr]) / np.maximum(s_san[m_tr], 1e-3)) ** 2)))
            s_pub_loco[m_te] = sc * s_san[m_te]
        ev_unc = evaluate_per_protein_stability(wtn, y, p_pub, y_std=s_pub_loco, cn_8A=cn8)

        wins_mae = sum(
            1 for p in np.unique(wtn)
            if np.mean(np.abs(y[wtn == p] - p_san[wtn == p])) < np.mean(np.abs(y[wtn == p] - p_pub[wtn == p]))
        )
        out["comparisons"][label] = {
            "raw_prot_mae": round(ev_raw["per_protein_mae_mean"], 4),
            "raw_prot_rho": round(ev_raw["per_protein_rho_mean"], 4),
            "raw_all_r": round(ev_raw["overall_r"], 4),
            "raw_cat2": round(ev_raw["cat_rate_2kcal"], 4),
            "raw_nll_const_bits": round(ev_raw["nll_bits"], 4),
            "san_beats_raw_mae_proteins": f"{wins_mae}/28",
            "error_corr_with_san": round(err_corr, 4),
            "partial_r_san_given_pub": round(partial_r, 4),
            "loco_pub_only": {
                "prot_mae": round(ev_lp["per_protein_mae_mean"], 4),
                "prot_rho": round(ev_lp["per_protein_rho_mean"], 4),
                "all_r": round(ev_lp["overall_r"], 4),
                "cat2": round(ev_lp["cat_rate_2kcal"], 4),
            },
            "loco_pub_plus_san_bio": {
                "prot_mae": round(ev_ls["per_protein_mae_mean"], 4),
                "prot_rho": round(ev_ls["per_protein_rho_mean"], 4),
                "all_r": round(ev_ls["overall_r"], 4),
                "cat2": round(ev_ls["cat_rate_2kcal"], 4),
                "mean_weights_pub_san_bias": [round(v, 4) for v in w_san],
            },
            "loco_pub_plus_san_nn": {
                "prot_mae": round(ev_ln["per_protein_mae_mean"], 4),
                "prot_rho": round(ev_ln["per_protein_rho_mean"], 4),
                "all_r": round(ev_ln["overall_r"], 4),
                "cat2": round(ev_ln["cat_rate_2kcal"], 4),
                "mean_weights_pub_snn_bias": [round(v, 4) for v in w_snn],
            },
            "loco_pub_plus_fbb": {
                "prot_mae": round(ev_lf["per_protein_mae_mean"], 4),
                "prot_rho": round(ev_lf["per_protein_rho_mean"], 4),
                "all_r": round(ev_lf["overall_r"], 4),
                "cat2": round(ev_lf["cat_rate_2kcal"], 4),
            },
            "san_physical_uncertainty_on_pub": {
                "const_nll_bits": round(ev_raw["nll_bits"], 4),
                "san_unc_nll_bits": round(ev_unc["nll_bits"], 4),
                "delta_nll_bits": round(ev_unc["nll_bits"] - ev_raw["nll_bits"], 4),
                "san_unc_error_spearman": round(ev_unc["unc_error_spearman"], 4),
                "san_unc_cov90": round(ev_unc["cov90"], 4),
            },
        }

    out_path = RESULTS_DIR / "mission2_orthogonality_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved orthogonality audit -> {out_path}")


if __name__ == "__main__":
    main()
