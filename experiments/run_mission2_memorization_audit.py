"""Reproducible Overfitting, Memorization & Effect-Fidelity Audit on MegaScale (28 Unseen Proteins)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import evaluate_per_protein_stability

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
RESULTS_DIR = REPO_ROOT / "results"


def main() -> None:
    df = pd.read_parquet(DATA_DIR / "mission2_test_predictions.parquet")
    y = df["y_true"].to_numpy(dtype=np.float64)
    wtn = df["WT_name"].to_numpy()
    cl = df["WT_cluster"].to_numpy()
    cn8 = df["cn_8A"].to_numpy(dtype=np.float64)
    is_denovo = df["WT_cluster"].isin(["HEEH", "HHH", "hall"]).to_numpy()
    uniq_cl = sorted(set(cl.tolist()))
    p_san = df["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    s_san = df["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)

    models = [
        "Baseline_Mean",
        "MGnify_AbsDG_FiniteDiff",
        "H0_SeqOnly_Linear",
        "H1_Linear_3D",
        "SAN_Autonomous_ASA",
        "SAN_PureBiophys_ASA",
        "f_BB_NoASA",
        "SAN_ASA_Guided_NN",
        "SAN_ASA_Plus_MGnify",
        "Published_ProteinDPO",
        "Published_ThermoMPNN",
        "Published_SaProtdG",
        "Published_ESM3dG",
    ]
    out: dict = {"n_mutants": int(len(y)), "n_natural_proteins": 21, "n_denovo_proteins": 7, "standalone": {}, "loco_blends": {}}

    print(f"{'Model':25s} | {'StdRat':6s} | {'RespB':5s} | {'TailSup':7s} | {'SignInv':7s} | {'StabInv':7s} | {'DestInv':7s} | {'ProtBias':8s} | {'Nat-DN':7s} | {'DetAUC':6s}")
    print("-" * 116)
    for nm in models:
        yp = df[f"pred_{nm}"].to_numpy(dtype=np.float64)
        ys = df[f"std_{nm}"].to_numpy(dtype=np.float64) if f"std_{nm}" in df.columns else None
        ev = evaluate_per_protein_stability(wtn, y, yp, y_std=ys, cn_8A=cn8, familiar_mask=is_denovo)
        mf = ev["memorization_fidelity"]
        rec = {
            **{k: round(float(v), 4) for k, v in mf.items()},
            "cat_resistance_2kcal": round(ev["cat_resistance_2kcal"], 4),
            "cat_detection_auroc": round(ev["cat_detection_auroc"], 4),
        }
        out["standalone"][nm] = rec
        print(
            f"{nm:25s} | {rec['effect_std_ratio']:6.2f} | {rec['response_slope']:5.2f} | {rec['tail_suppression_ratio_2kcal']:7.2f} "
            f"| {100*rec['sign_inversion_rate_05kcal']:6.1f}% | {100*rec['stabilizing_sign_inversion_rate']:6.1f}% "
            f"| {100*rec['destabilizing_sign_inversion_rate']:6.1f}% | {rec['protein_offset_bias_rmse']:8.3f} "
            f"| {rec['familiarity_mae_gap']:+7.3f} | {rec['cat_detection_auroc']:6.3f}"
        )

    for col_k, label in [
        ("Published_ProteinDPO", "ProteinDPO+SAN40"),
        ("Published_ThermoMPNN", "ThermoMPNN+SAN40"),
        ("Published_SaProtdG", "SaProtdG+SAN40"),
        ("Published_ESM3dG", "ESM3dG+SAN40"),
    ]:
        p_pub = df[f"pred_{col_k}"].to_numpy(dtype=np.float64)
        p_b = np.zeros(len(y), dtype=np.float64)
        s_b = np.zeros(len(y), dtype=np.float64)
        for hc in uniq_cl:
            m_te = cl == hc
            m_tr = ~m_te
            A_tr = np.column_stack([p_pub[m_tr], p_san[m_tr], np.ones(np.sum(m_tr))])
            A_te = np.column_stack([p_pub[m_te], p_san[m_te], np.ones(np.sum(m_te))])
            w, *_ = np.linalg.lstsq(A_tr, y[m_tr], rcond=None)
            p_b[m_te] = A_te @ w
            sc = math.sqrt(float(np.mean(((y[m_tr] - A_tr @ w) / np.maximum(s_san[m_tr], 1e-3)) ** 2)))
            s_b[m_te] = sc * s_san[m_te]
        ev = evaluate_per_protein_stability(wtn, y, p_b, y_std=s_b, cn_8A=cn8, familiar_mask=is_denovo)
        mf = ev["memorization_fidelity"]
        rec = {
            **{k: round(float(v), 4) for k, v in mf.items()},
            "cat_resistance_2kcal": round(ev["cat_resistance_2kcal"], 4),
            "cat_detection_auroc": round(ev["cat_detection_auroc"], 4),
        }
        out["loco_blends"][label] = rec
        print(
            f"{label:25s} | {rec['effect_std_ratio']:6.2f} | {rec['response_slope']:5.2f} | {rec['tail_suppression_ratio_2kcal']:7.2f} "
            f"| {100*rec['sign_inversion_rate_05kcal']:6.1f}% | {100*rec['stabilizing_sign_inversion_rate']:6.1f}% "
            f"| {100*rec['destabilizing_sign_inversion_rate']:6.1f}% | {rec['protein_offset_bias_rmse']:8.3f} "
            f"| {rec['familiarity_mae_gap']:+7.3f} | {rec['cat_detection_auroc']:6.3f}"
        )

    out_p = RESULTS_DIR / "mission2_memorization_fidelity_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved memorization & fidelity audit -> {out_p}")


if __name__ == "__main__":
    main()
