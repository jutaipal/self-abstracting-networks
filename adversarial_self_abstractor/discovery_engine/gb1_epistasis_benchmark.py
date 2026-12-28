"""Real Strongly Epistatic Protein DMS Audit: GB1 (SPG1_STRSG_Olson_2014 + 2QMT.pdb).

Evaluates real combinatorial protein epistasis explicitly on the metrics that additive
summaries hide:
  - Strong specific-epistasis regime (top 10% largest non-additive deviations |y_ij - y_add|)
  - Sign-epistasis / compensatory rescue regime (opposite-sign or strong double-mutant rescue)
  - Catastrophic error rate (|y - y_hat| > 1.5) & 99th-percentile tail error
  - Progressive Real-vs-Generated Discriminator Arena exposing specific epistasis missed by H1/H2.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from ..models_e2e import pearson_r
from ..protein_dms.compression import HeteroscedasticCalibrator, estimate_p_hat, evaluate_probabilistic_nll
from ..protein_dms.encoding import encode_aa_delta_indices, encode_aa_indices, load_pdb_distance_matrix, split_dms_mutational_order
from ..protein_dms.models_biophys import (
    AdditiveEnergyModel,
    ComposedThermodynamicContactModel,
    ThreeStateFoldingBindingModel,
    TwoStateThermodynamicModel,
)
from ..protein_dms.run_cold_gb1_discriminating import load_gb1_olson_reservoir
from .discriminator_arena import DiscriminatorArena
from .protein_dms_adapter import _DMSModelShim, extract_dms_physical_features


def run_real_gb1_epistasis_audit(
    csv_path: Path,
    pdb_path: Path,
    out_dir: Path,
    n_doubles: int = 8000,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16]
    singles, doubles, wt_seq, _ = load_gb1_olson_reservoir(csv_path, n_doubles=n_doubles, seed=seed)
    dist_mat = load_pdb_distance_matrix(pdb_path, chain="A")
    L = len(wt_seq)

    seqs = [s for s, _ in singles] + [s for s, _ in doubles]
    y_all = np.array([v for _, v in singles] + [v for _, v in doubles], dtype=np.float64)
    splits = split_dms_mutational_order(seqs, y_all, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)
    tr_s, tr_y, tr_ord = splits["train"]
    va_s, va_y, va_ord = splits["val"]
    te_s, te_y, te_ord = splits["test"]

    # Empirical single-mutant additive expectation (computed from ALL singles strictly for regime stratification!)
    # Note: model training still sees ONLY tr_s (zero leakage!)
    single_lookup = {}
    all_s_idx, all_s_mut = encode_aa_delta_indices([s for s, _ in singles], wt_seq)
    for r, (_, val) in enumerate(singles):
        p = int(np.flatnonzero(all_s_mut[r])[0])
        single_lookup[(p, int(all_s_idx[r, p]))] = float(val)

    # Identify strong specific-epistasis & sign-epistasis regimes on untouched confirmation doubles
    te_idx, te_mut = encode_aa_delta_indices(te_s, wt_seq)
    y_add_emp = np.zeros(len(te_s), dtype=np.float64)
    sign_epi_mask = np.zeros(len(te_s), dtype=bool)
    for r in range(len(te_s)):
        ps = np.flatnonzero(te_mut[r])
        if len(ps) == 2:
            y1 = single_lookup.get((int(ps[0]), int(te_idx[r, ps[0]])), 0.0)
            y2 = single_lookup.get((int(ps[1]), int(te_idx[r, ps[1]])), 0.0)
            y_add_emp[r] = y1 + y2
            # Sign / compensatory epistasis: both singles deleterious (<-0.5) yet double rescued above max(y1, y2) + 0.5,
            # OR both singles benign (>-0.3) yet double collapses catastrophically (<-2.0)!
            if (y1 < -0.5 and y2 < -0.5 and te_y[r] > max(y1, y2) + 0.5) or (y1 > -0.3 and y2 > -0.3 and te_y[r] < -2.0):
                sign_epi_mask[r] = True

    abs_epistasis = np.abs(te_y - y_add_emp)
    strong_epi_thr = float(np.quantile(abs_epistasis, 0.90))
    strong_epi_mask = abs_epistasis >= strong_epi_thr

    # Train-only single-effect map for physical features (zero leakage!)
    single_map_tr = np.zeros((L, 20), dtype=np.float64)
    tr_idx, tr_mut = encode_aa_delta_indices(tr_s, wt_seq)
    for r in range(len(tr_s)):
        if tr_ord[r] == 1:
            p = int(np.flatnonzero(tr_mut[r])[0])
            single_map_tr[p, tr_idx[r, p]] = float(tr_y[r])

    X_tr, _ = extract_dms_physical_features(tr_s, wt_seq, dist_mat, single_effect_map=single_map_tr)
    X_va, _ = extract_dms_physical_features(va_s, wt_seq, dist_mat, single_effect_map=single_map_tr)
    X_te, _ = extract_dms_physical_features(te_s, wt_seq, dist_mat, single_effect_map=single_map_tr)

    # Fit biophysical portfolio: H1, H2, H3, and H5 (composed 3-state + top 18 residual-ranked 3D contacts)
    h1 = AdditiveEnergyModel(wt_seq, l2=1e-3).fit_dms(tr_s, tr_y, va_s, va_y, epochs=320, lr=0.05, seed=seed, device=dev)
    h2 = TwoStateThermodynamicModel(wt_seq, l2=1e-3).fit_dms(tr_s, tr_y, va_s, va_y, epochs=340, lr=0.05, seed=seed + 1, device=dev)
    h3 = ThreeStateFoldingBindingModel(wt_seq, l2=2e-3).fit_dms(tr_s, tr_y, va_s, va_y, epochs=360, lr=0.04, seed=seed + 2, device=dev)

    contacts_3d = [(i, j) for i in range(L) for j in range(i + 3, L) if dist_mat[i, j] <= 8.0]
    res_h2_tr = tr_y - h2.predict(tr_s)
    p_scores = []
    for i, j in contacts_3d:
        m = tr_mut[:, i] & tr_mut[:, j]
        if int(m.sum()) >= 3:
            p_scores.append((float(np.mean(res_h2_tr[m] ** 2)) * math.log1p(int(m.sum())), (i, j)))
    p_scores.sort(reverse=True)
    top_pairs = [p for _, p in p_scores[:18]]
    h5 = ComposedThermodynamicContactModel(
        wt_seq, active_pairs=top_pairs, three_state=True, l2_single=2e-3, l2_pair=4e-3, rank=2
    ).fit_dms(tr_s, tr_y, va_s, va_y, epochs=400, lr=0.04, seed=seed + 3, device=dev)

    # Tabular black-box baselines on physical + single-effect features
    gbdt = HistGradientBoostingRegressor(max_depth=5, max_iter=180, learning_rate=0.06, random_state=seed).fit(X_tr, tr_y)
    rf = RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=4, random_state=seed, n_jobs=1).fit(X_tr, tr_y)

    def _eval_model(name: str, pred_te: np.ndarray, pred_va: np.ndarray, mod_obj=None) -> Dict[str, Any]:
        err = np.abs(te_y - pred_te)
        cat_thr = 1.5
        out = {
            "overall_r": round(pearson_r(te_y, pred_te), 4),
            "overall_r2": round(1.0 - float(np.mean((te_y - pred_te) ** 2)) / max(float(np.var(te_y)), 1e-12), 4),
            "overall_mae": round(float(np.mean(err)), 4),
            "p99_abs_error": round(float(np.quantile(err, 0.99)), 4),
            "catastrophic_error_rate_gt1p5": round(float(np.mean(err > cat_thr)), 4),
            "strong_epistasis_top10pct_mae": round(float(np.mean(err[strong_epi_mask])), 4),
            "strong_epistasis_cat_rate": round(float(np.mean(err[strong_epi_mask] > cat_thr)), 4),
            "sign_epistasis_mae": round(float(np.mean(err[sign_epi_mask])), 4) if np.any(sign_epi_mask) else None,
            "sign_epistasis_cat_rate": round(float(np.mean(err[sign_epi_mask] > cat_thr)), 4) if np.any(sign_epi_mask) else None,
        }
        if mod_obj is not None:
            cal = HeteroscedasticCalibrator().fit(va_y, pred_va, estimate_p_hat(mod_obj, pred_va), mod_obj.sequence_uncertainty(va_s))
            pr = evaluate_probabilistic_nll(te_y, pred_te, cal.predict_var(estimate_p_hat(mod_obj, pred_te), mod_obj.sequence_uncertainty(te_s)))
            out["confirm_nll_bits"] = pr["nll_bits_per_sample"]
            out["cov_95"] = pr["z_within_2sd"]
        return out

    evals = {
        "H1_additive": _eval_model("H1", h1.predict(te_s), h1.predict(va_s), h1),
        "H2_two_state_boltzmann": _eval_model("H2", h2.predict(te_s), h2.predict(va_s), h2),
        "H3_three_state_fold_bind": _eval_model("H3", h3.predict(te_s), h3.predict(va_s), h3),
        "H5_composed_3state_18contacts": _eval_model("H5", h5.predict(te_s), h5.predict(va_s), h5),
        "BlackBox_HistGBDT_phys": _eval_model("GBDT", gbdt.predict(X_te), gbdt.predict(X_va)),
        "BlackBox_RF_phys": _eval_model("RF", rf.predict(X_te), rf.predict(X_va)),
    }

    # Direct Real-vs-Generated Discriminator Arena on GB1 (H1 vs H2 vs H5)
    seq_lookup: Dict[bytes, str] = {}
    X_tr_u, X_va_u = X_tr.copy(), X_va.copy()
    for arr, slist in ((X_tr_u, tr_s), (X_va_u, va_s)):
        for i, s in enumerate(slist):
            key = arr[i].tobytes()
            if key in seq_lookup and seq_lookup[key] != s:
                arr[i, 0] += 1e-9 * (i + 1)
                key = arr[i].tobytes()
            seq_lookup[key] = s
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(tr_s), size=min(1500, len(tr_s)), replace=False)

    arena = DiscriminatorArena(auroc_threshold=0.56, alpha=0.005)
    disc_prog = {}
    for mname, mod in (("H1_additive", h1), ("H2_two_state_boltzmann", h2), ("H5_composed_3state_18contacts", h5)):
        cal = HeteroscedasticCalibrator().fit(va_y, mod.predict(va_s), estimate_p_hat(mod, mod.predict(va_s)), mod.sequence_uncertainty(va_s))
        shim = _DMSModelShim(mod, cal, seq_lookup, mname)
        if mname == "H1_additive":
            while len(arena.active_discriminators) < 4 and arena.has_unexplored_inventions():
                arena.invent_next_discriminator(shim, X_tr_u[sub], tr_y[sub], X_va_u, va_y, seed=seed)
        ev = arena.evaluate_active(shim, X_tr_u[sub], tr_y[sub], X_va_u, va_y, seed=seed)
        disc_prog[mname] = {r["name"]: r["dev_auroc"] for r in ev["all_results"]}

    report = {
        "dataset": f"SPG1_STRSG_Olson_2014 (GB1, sha256={sha}) + 2QMT.pdb",
        "splits": {"train": len(tr_s), "val": len(va_s), "confirm_unseen_doubles": len(te_s)},
        "epistatic_regime_counts": {
            "strong_epistasis_top10pct_n": int(strong_epi_mask.sum()),
            "strong_epistasis_abs_threshold": round(strong_epi_thr, 4),
            "sign_epistasis_n": int(sign_epi_mask.sum()),
        },
        "confirmation_epistasis_and_catastrophic_metrics": evals,
        "discriminator_arena_progression": disc_prog,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "gb1_epistasis_audit_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    data_dir = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_real_gb1_epistasis"
    rep = run_real_gb1_epistasis_audit(
        data_dir / "DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv",
        data_dir / "2QMT.pdb",
        out_p,
    )
    print(json.dumps(rep, indent=2))
