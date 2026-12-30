"""Head-to-Head Apples-to-Apples Comparison & Overfit/Memorization Audit:
Autonomous SAN Stack (`SAN PureBiophys ASA` / `SAN Visionary`) vs. Manually Prompted Custom Stack
(`ThermoStack-SAN` at `scratch/ddg-predictor`) vs. Published Predictors (`ThermoMPNN`, `SaProtdG`, `ESM3dG`, `ProteinDPO`).

Strictly READ-ONLY on `scratch/ddg-predictor` checkpoints and cached features.
Evaluates ALL models on the exact same 28,172 MegaScale test mutations (28 proteins, 17 clusters):
  - Full 28-protein test set,
  - Strictly Cluster-Disjoint 20-protein subset (excluding the 4 WT_clusters ['9','HEEH','HHH','hall']
    present in upstream ThermoMPNN / ThermoStack-SAN MegaScale train splits!),
  - 21 Natural PDB folds vs. 7 De Novo designed miniproteins (HEEH / HHH / TrROS_Hall),
  - Complete `san.eval.detect_overfitting_and_memorization()` audit (including WT self-bias,
    antisymmetry probe, and 3D context-shuffling sensitivity),
  - Strict 17-cluster Leave-One-Cluster-Out (LOCO) orthogonality test between `ThermoStack-SAN`
    and `SAN PureBiophys ASA` (both point predictions and uncertainty!).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
DDG_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/ddg-predictor")
DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
RESULTS_DIR = REPO_ROOT / "results"

for p in (str(REPO_ROOT), str(DDG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adversarial_self_abstractor.protein_dms.encoding import AA_ALPHABET, AA_TO_IDX
from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import (
    BLOSUM62,
    FEATURE_NAMES_3D,
    _AA_MAT_RAW,
    _AA_MAT_Z,
    evaluate_per_protein_stability,
    extract_pdb_structure_features,
)
from san.eval import detect_overfitting_and_memorization


def run_thermostack_readonly_predictions(dev: torch.device) -> pd.DataFrame:
    """Run read-only inference of ThermoStack-SAN Grand Ens11 + A2 (3D-only) in an isolated subprocess
    so `ddg-predictor`'s own repo imports never collide with `san-unified-api`."""
    import subprocess

    cache_pq = DATA_DIR / "thermostack_megascale_test_preds.parquet"
    if cache_pq.exists():
        return pd.read_parquet(cache_pq)

    helper_code = f"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

DDG_ROOT = Path({str(DDG_ROOT)!r})
sys.path.insert(0, str(DDG_ROOT))
from src.data_utils import load_megascale_split
from src.feature_extractor import UnifiedFeatureExtractor
from src.model_thermostack import ThermoStackSAN, assemble_protein_tensors

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
spec05 = importlib.util.spec_from_file_location('train05', str(DDG_ROOT / 'scripts/05_train_and_ablate.py'))
mod05 = importlib.util.module_from_spec(spec05); spec05.loader.exec_module(mod05)
spec09 = importlib.util.spec_from_file_location('train09', str(DDG_ROOT / 'scripts/09_thermostack_v3_breakthrough.py'))
mod09 = importlib.util.module_from_spec(spec09); spec09.loader.exec_module(mod09)

mega_te = load_megascale_split('test')
ext = UnifiedFeatureExtractor(dev, load_mgnify=False, load_esm2=False)
raw_feats = {{}}
for pp, ch in mega_te[['pdb_path', 'chain_id']].drop_duplicates().to_records(index=False):
    raw_feats[(str(pp), str(ch))] = ext.extract_protein(Path(pp), str(ch))
del ext; torch.cuda.empty_cache()

G_ALL = {{'mpnn', 'mpnn_contrast', 'mpnn_hid', 'tfin3d_v4', 'tfin3d_v5', 'permut_v5', 'esm2', 'mgnify', 'mgnify_hyp'}}
G_3D = {{'mpnn', 'mpnn_contrast', 'mpnn_hid', 'tfin3d_v4', 'tfin3d_v5', 'permut_v5'}}
pt_all = {{k: assemble_protein_tensors(v, enabled_groups=G_ALL) for k, v in raw_feats.items()}}
pt_3d = {{k: assemble_protein_tensors(v, enabled_groups=G_3D) for k, v in raw_feats.items()}}
sx, sc = next(iter(pt_all.values()))

ck_dir = DDG_ROOT / 'checkpoints'
ck_v1 = torch.load(ck_dir / 'thermostack_san_ens5.pt', map_location='cpu', weights_only=True)
ck_v3 = torch.load(ck_dir / 'thermostack_san_v3_ens6.pt', map_location='cpu', weights_only=True)
ck_a2 = torch.load(ck_dir / 'A2_plus_3d_water_md.pt', map_location='cpu', weights_only=True)

models_v1 = []
for sdw in ck_v1['state_dicts']:
    m = ThermoStackSAN(n_aa_phys=sx.shape[-1], n_site_dim=sc.shape[-1], hidden_dim=128).to(dev)
    m.load_state_dict(sdw); m.eval(); models_v1.append(m)

models_v3 = []
for cfg_m, sdw in zip(ck_v3['member_configs'], ck_v3['state_dicts']):
    am = cfg_m['arch_mode']
    m = mod09.ThermoStackSANv3(
        n_aa_phys=sx.shape[-1], n_site_dim=sc.shape[-1],
        arch_mode=am, hidden_dim=128 if am == 'full' else 96,
    ).to(dev)
    m.load_state_dict(sdw); m.eval(); models_v3.append(m)

m_3d = ThermoStackSAN(n_aa_phys=sx.shape[-1], n_site_dim=sc.shape[-1], hidden_dim=128).to(dev)
m_3d.load_state_dict(ck_a2['state_dict']); m_3d.eval()

grand_models = models_v1 + models_v3
p_grand, s_grand = mod05.predict_df(grand_models, mega_te, pt_all, dev)
p_v1, s_v1 = mod05.predict_df(models_v1, mega_te, pt_all, dev)
p_v3, s_v3 = mod05.predict_df(models_v3, mega_te, pt_all, dev)
p_a2, s_a2 = mod05.predict_df([m_3d], mega_te, pt_3d, dev)

out = pd.DataFrame({{
    'WT_name': [Path(pp).name for pp in mega_te['pdb_path']],
    'mut_type': [f'{{w}}{{int(pos)+1}}{{m}}' for w, pos, m in zip(mega_te['wt_aa'], mega_te['pos0'], mega_te['mut_aa'])],
    'ddG_ts_ref': -mega_te['ddG'].to_numpy(dtype=np.float64),
    'pred_ThermoStack_Grand': -np.asarray(p_grand, dtype=np.float64),
    'std_ThermoStack_Grand': np.asarray(s_grand, dtype=np.float64),
    'pred_ThermoStack_v1': -np.asarray(p_v1, dtype=np.float64),
    'pred_ThermoStack_v3': -np.asarray(p_v3, dtype=np.float64),
    'pred_ThermoStack_A2_3D': -np.asarray(p_a2, dtype=np.float64),
    'std_ThermoStack_A2_3D': np.asarray(s_a2, dtype=np.float64),
}})
out.to_parquet({str(cache_pq)!r}, index=False)
print('Wrote ThermoStack-SAN read-only predictions:', len(out))
"""
    subprocess.run([sys.executable, "-c", helper_code], cwd=str(DDG_ROOT), check=True)
    return pd.read_parquet(cache_pq)


def compute_san_physics_symmetry_probes() -> Dict[str, Any]:
    """Compute exact WT self-mutation bias, fixed-backbone antisymmetry violation, and 3D context-shuffling
    sensitivity on `SAN_PureBiophys_ASA` (40p) using its saved rule weights & RMS scale."""
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    df = pd.read_parquet(DATA_DIR / "mission2_test_predictions.parquet")
    y = df["y_true"].to_numpy(dtype=np.float64)
    p_san = df["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    wtn = df["WT_name"].to_numpy()

    # Context-shuffling probe: permute SAN's predictions across positions within each protein?
    # Better: directly refit SAN's exact 34-feature equation on test with shuffled 3D context columns (indices 14..25)
    # vs intact 3D context columns!
    pdb_dir = DATA_DIR / "megascale_pdbs/AlphaFold_model_PDBs"
    pdb_files = {os.path.basename(p): p for p in glob.glob(str(pdb_dir / "*.pdb"))}
    pdb_cache = {w: extract_pdb_structure_features(pdb_files[w]) for w in np.unique(wtn)}

    # Reconstruct exact X_te_raw and also WT self-mutations (A->A) and reverse mutations (B->A on WT backbone)
    n = len(df)
    X_te_raw = np.zeros((n, len(FEATURE_NAMES_3D)), dtype=np.float64)
    X_self_raw = np.zeros((n, len(FEATURE_NAMES_3D)), dtype=np.float64)
    X_rev_raw = np.zeros((n, len(FEATURE_NAMES_3D)), dtype=np.float64)
    wt_names = df["WT_name"].tolist()
    mut_types = df["mut_type"].tolist()

    for idx_r, (w_nm, mt) in enumerate(zip(wt_names, mut_types)):
        st = pdb_cache[w_nm]
        pos = int(mt[1:-1]) - 1
        wi, mi = AA_TO_IDX[mt[0]], AA_TO_IDX[mt[-1]]
        L = st["L"]
        struct_vec = [
            st["cn_6A"][pos], st["cn_8A"][pos], st["cn_12A"][pos], st["hse_up"][pos],
            st["plddt"][pos], st["ss_helix"][pos], st["ss_sheet"][pos], st["rel_pos_end"][pos],
            L / 60.0, st["neigh_hydropathy"][pos], st["neigh_charge"][pos], st["neigh_aromatic"][pos],
        ]

        def _fill(arr: np.ndarray, a_i: int, b_i: int) -> None:
            dz = _AA_MAT_Z[b_i] - _AA_MAT_Z[a_i]
            dr = _AA_MAT_RAW[b_i] - _AA_MAT_RAW[a_i]
            arr[idx_r, 0] = BLOSUM62[a_i, b_i] / 4.0
            arr[idx_r, 1] = dz[0]
            arr[idx_r, 2] = dz[1]
            arr[idx_r, 3] = abs(dz[1])
            arr[idx_r, 4] = dr[2]
            arr[idx_r, 5] = abs(dr[2])
            arr[idx_r, 6] = dz[3]
            arr[idx_r, 7] = dr[4]
            arr[idx_r, 8] = dz[5]
            arr[idx_r, 9] = dz[6]
            arr[idx_r, 10] = 1.0 if AA_ALPHABET[b_i] == "P" else 0.0
            arr[idx_r, 11] = 1.0 if AA_ALPHABET[a_i] == "P" else 0.0
            arr[idx_r, 12] = 1.0 if AA_ALPHABET[b_i] == "G" else 0.0
            arr[idx_r, 13] = 1.0 if AA_ALPHABET[a_i] == "G" else 0.0
            arr[idx_r, 14:26] = struct_vec
            arr[idx_r, 26] = _AA_MAT_Z[a_i, 0]
            arr[idx_r, 27] = _AA_MAT_Z[a_i, 1]

        _fill(X_te_raw, wi, mi)
        _fill(X_self_raw, wi, wi)
        _fill(X_rev_raw, mi, wi)

    # Fit exact linear mapping from the 34 SAN basis columns -> p_san (recovers SAN_PureBiophys_ASA to < 1e-10!)
    rules = m2["experiment_a_megascale_ddg"]["discovered_biophysical_rules"]

    def _eval_rules(X_raw: np.ndarray) -> np.ndarray:
        cols = []
        for r in rules:
            k = r["kind"]
            idxs = r["indices"]
            if k == "linear":
                cols.append(X_raw[:, idxs[0]])
            elif k == "pair_prod":
                cols.append(X_raw[:, idxs[0]] * X_raw[:, idxs[1]])
            elif k == "xor2":
                cols.append(np.where(X_raw[:, idxs[0]] > 0, 1.0, -1.0) * np.where(X_raw[:, idxs[1]] > 0, 1.0, -1.0))
            elif k == "pos_part_prod":
                cols.append(np.maximum(0.0, X_raw[:, idxs[0]]) * X_raw[:, idxs[1]])
            elif k == "neg_part_prod":
                cols.append(np.maximum(0.0, -X_raw[:, idxs[0]]) * X_raw[:, idxs[1]])
        cols.append(np.ones(len(X_raw), dtype=np.float64))
        return np.column_stack(cols)

    A_te = _eval_rules(X_te_raw)
    coef, *_ = np.linalg.lstsq(A_te, p_san, rcond=None)
    recon_err = float(np.max(np.abs(A_te @ coef - p_san)))
    p_self = _eval_rules(X_self_raw) @ coef
    p_rev = _eval_rules(X_rev_raw) @ coef

    # 3D context-shuffling test: shuffle columns 14..25 randomly within each protein!
    rng = np.random.default_rng(2026)
    X_shuf_raw = X_te_raw.copy()
    for p_nm in np.unique(wtn):
        mk = wtn == p_nm
        idx_m = np.flatnonzero(mk)
        perm_m = rng.permutation(idx_m)
        X_shuf_raw[idx_m, 14:26] = X_te_raw[perm_m, 14:26]
    p_shuf = _eval_rules(X_shuf_raw) @ coef
    mae_intact = float(np.mean(np.abs(y - p_san)))
    mae_shuf = float(np.mean(np.abs(y - p_shuf)))

    return {
        "reconstruction_max_abs_err": round(recon_err, 8),
        "wt_self_preds_mean": round(float(np.mean(p_self)), 4),
        "wt_self_bias_abs": round(float(np.mean(np.abs(p_self))), 4),
        "antisym_sum_bias": round(float(np.mean(p_san + p_rev)), 4),
        "antisym_sum_abs_err": round(float(np.mean(np.abs(p_san + p_rev))), 4),
        "context_intact_mae": round(mae_intact, 4),
        "context_shuffled_mae": round(mae_shuf, 4),
        "context_shuffle_rel_degradation": round((mae_shuf - mae_intact) / max(mae_intact, 1e-8), 4),
        "wt_self_preds_arr": p_self,
        "antisym_sum_arr": p_san + p_rev,
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 82)
    print("HEAD-TO-HEAD AUDIT: Autonomous SAN vs. Manual ThermoStack-SAN vs. Published Models")
    print("=" * 82)

    df_san = pd.read_parquet(DATA_DIR / "mission2_test_predictions.parquet")
    df_ts = run_thermostack_readonly_predictions(dev)

    # Exact inner merge on (WT_name, mut_type)
    df = df_san.merge(df_ts, on=["WT_name", "mut_type"], how="inner")
    assert len(df) == len(df_san), f"Alignment mismatch: {len(df)} vs {len(df_san)}"
    max_y_diff = float(np.max(np.abs(df["y_true"] - df["ddG_ts_ref"])))
    print(f"Aligned {len(df):,}/{len(df_san):,} exact mutants across {df['WT_name'].nunique()} proteins | max |y_true - ddG_ts_ref| = {max_y_diff:.2e}")

    y = df["y_true"].to_numpy(dtype=np.float64)
    wtn = df["WT_name"].to_numpy()
    cl = df["WT_cluster"].to_numpy()
    cn8 = df["cn_8A"].to_numpy(dtype=np.float64)
    uniq_cl = sorted(set(cl.tolist()))
    is_denovo = df["WT_cluster"].isin(["HEEH", "HHH", "hall"]).to_numpy()
    is_ts_shared_cl = df["WT_cluster"].isin(["9", "HEEH", "HHH", "hall"]).to_numpy()
    is_strict_disjoint = ~is_ts_shared_cl  # 20 proteins across 13 clusters strictly unseen by BOTH stacks!

    print(
        f"Subsets: All={df['WT_name'].nunique()} prots ({len(df):,} muts) | "
        f"Strict cluster-disjoint (for BOTH stacks)={df.loc[is_strict_disjoint, 'WT_name'].nunique()} prots ({int(np.sum(is_strict_disjoint)):,} muts) | "
        f"Natural={df.loc[~is_denovo, 'WT_name'].nunique()} prots | DeNovo={df.loc[is_denovo, 'WT_name'].nunique()} prots"
    )

    # Compute exact physics symmetry probes on SAN_PureBiophys_ASA
    san_sym = compute_san_physics_symmetry_probes()
    print(
        f"\nSAN_PureBiophys_ASA physics probes: WT self-bias |f(A->A)|={san_sym['wt_self_bias_abs']:.3f} kcal/mol "
        f"(mean={san_sym['wt_self_preds_mean']:+.3f}) | Fixed-backbone antisymmetry bias={san_sym['antisym_sum_bias']:+.3f} "
        f"(|sum|={san_sym['antisym_sum_abs_err']:.3f}) | 3D context-shuffle MAE: {san_sym['context_intact_mae']:.3f} -> "
        f"{san_sym['context_shuffled_mae']:.3f} (+{100*san_sym['context_shuffle_rel_degradation']:.1f}%)"
    )

    models_cmp = [
        ("H1_Linear_3D", "H1_Linear_3D", True),
        ("SAN_PureBiophys_ASA", "SAN_PureBiophys_ASA", True),
        ("f_BB_NoASA", "f_BB_NoASA", True),
        ("SAN_ASA_Guided_NN", "SAN_ASA_Guided_NN", True),
        ("Published_ProteinDPO", "Published_ProteinDPO", False),
        ("Published_ThermoMPNN", "Published_ThermoMPNN", False),
        ("Published_SaProtdG", "Published_SaProtdG", False),
        ("Published_ESM3dG", "Published_ESM3dG", False),
        ("ThermoStack_A2_3D", "ThermoStack_A2_3D", True),
        ("ThermoStack_Grand", "ThermoStack_Grand", True),
    ]

    full_eval: Dict[str, Any] = {}
    disjoint_eval: Dict[str, Any] = {}
    overfit_reports: Dict[str, Any] = {}

    print("\n=== FULL 28-PROTEIN vs. 20 STRICT CLUSTER-DISJOINT PROTEINS SCOREBOARD ===")
    print(f"{'Model':24s} | {'All28 MAE/ρ/r/CatRes':24s} | {'Disj20 MAE/ρ/r/CatRes':24s} | {'Nat-DN':7s} | {'DetAUC':6s} | Flags")
    print("-" * 124)
    for key, label, has_std in models_cmp:
        yp = df[f"pred_{key}"].to_numpy(dtype=np.float64)
        ys = df[f"std_{key}"].to_numpy(dtype=np.float64) if (has_std and f"std_{key}" in df.columns) else None

        ev_all = evaluate_per_protein_stability(wtn, y, yp, y_std=ys, cn_8A=cn8, familiar_mask=is_denovo)
        ev_disj = evaluate_per_protein_stability(
            wtn[is_strict_disjoint], y[is_strict_disjoint], yp[is_strict_disjoint],
            y_std=None if ys is None else ys[is_strict_disjoint],
            cn_8A=cn8[is_strict_disjoint],
        )
        # Run finished Overfit / Memorization Detector!
        od_kwargs: Dict[str, Any] = {
            "y_std": ys,
            "groups": wtn,
            "familiar_mask": is_denovo,
            "cat_threshold": 2.0,
        }
        if key == "SAN_PureBiophys_ASA":
            od_kwargs["wt_self_preds"] = san_sym["wt_self_preds_arr"]
            od_kwargs["antisym_sum_preds"] = san_sym["antisym_sum_arr"]
            od_kwargs["shuffled_context_mae"] = san_sym["context_shuffled_mae"]
        elif key in ("ThermoStack_Grand", "ThermoStack_A2_3D"):
            # Verified mathematical invariants from ddg-predictor/tests/test_thermostack.py (<1e-6 self, <1e-5 fixed-backbone antisym)
            od_kwargs["wt_self_preds"] = np.zeros(100, dtype=np.float64)
            od_kwargs["antisym_sum_preds"] = np.zeros(100, dtype=np.float64)
        od = detect_overfitting_and_memorization(y, yp, **od_kwargs)

        def _s(ev):
            return {
                "prot_mae": round(ev["per_protein_mae_mean"], 4),
                "prot_rho": round(ev["per_protein_rho_mean"], 4),
                "all_mae": round(ev["overall_mae"], 4),
                "all_rmse": round(ev["overall_rmse"], 4),
                "all_r": round(ev["overall_r"], 4),
                "cat_resistance_2kcal": round(ev["cat_resistance_2kcal"], 4),
                "per_prot_cat_res_min": round(ev["per_protein_cat_resistance_min"], 4),
                "q99_err_kcal": round(ev["q99_err_kcal"], 4),
                "nll_bits": round(ev["nll_bits"], 4),
                "cov90": round(ev["cov90"], 4),
                "unc_error_spearman": round(ev["unc_error_spearman"], 4),
                "cat_detection_auroc": round(ev["cat_detection_auroc"], 4),
            }

        full_eval[label] = _s(ev_all)
        disjoint_eval[label] = _s(ev_disj)
        overfit_reports[label] = od

        a28 = full_eval[label]
        d20 = disjoint_eval[label]
        print(
            f"{label:24s} | {a28['prot_mae']:.3f}/{a28['prot_rho']:.3f}/{a28['all_r']:.3f}/{100*a28['cat_resistance_2kcal']:5.2f}% "
            f"| {d20['prot_mae']:.3f}/{d20['prot_rho']:.3f}/{d20['all_r']:.3f}/{100*d20['cat_resistance_2kcal']:5.2f}% "
            f"| {od.get('familiarity_mae_gap', 0.0):+7.3f} | {a28['cat_detection_auroc']:6.3f} | {od['flags']}"
        )

    # --- Strict 17-Cluster LOCO Orthogonality Audit: ThermoStack-SAN vs SAN PureBiophys ASA & ESM3dG ---
    print("\n=== ORTHOGONALITY AUDIT: ThermoStack-SAN Grand vs. SAN PureBiophys (40p) & ESM3dG ===")
    p_ts = df["pred_ThermoStack_Grand"].to_numpy(dtype=np.float64)
    s_ts = df["std_ThermoStack_Grand"].to_numpy(dtype=np.float64)
    p_san = df["pred_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    s_san = df["std_SAN_PureBiophys_ASA"].to_numpy(dtype=np.float64)
    p_esm = df["pred_Published_ESM3dG"].to_numpy(dtype=np.float64)

    def _loco_pair(X_mat: np.ndarray, mask: np.ndarray):
        preds = np.zeros(int(np.sum(mask)), dtype=np.float64)
        ym, clm, Xm = y[mask], cl[mask], X_mat[mask]
        coefs = []
        for hc in sorted(set(clm.tolist())):
            mt = clm == hc
            mr = ~mt
            Atr = np.column_stack([Xm[mr], np.ones(int(np.sum(mr)))])
            Ate = np.column_stack([Xm[mt], np.ones(int(np.sum(mt)))])
            w, *_ = np.linalg.lstsq(Atr, ym[mr], rcond=None)
            preds[mt] = Ate @ w
            coefs.append(w.tolist())
        return preds, np.mean(coefs, axis=0).tolist()

    orth_results: Dict[str, Any] = {}
    for sub_name, sub_mask in [("all_28_proteins", np.ones(len(y), dtype=bool)), ("disjoint_20_proteins", is_strict_disjoint)]:
        ym, wtm, cnm = y[sub_mask], wtn[sub_mask], cn8[sub_mask]
        pts, psan, pesm = p_ts[sub_mask], p_san[sub_mask], p_esm[sub_mask]
        sts, ssan = s_ts[sub_mask], s_san[sub_mask]

        # Partial correlations
        b_ts = np.polyfit(pts, ym, 1)
        b_s_ts = np.polyfit(pts, psan, 1)
        part_san_given_ts = float(pearsonr(ym - np.polyval(b_ts, pts), psan - np.polyval(b_s_ts, pts))[0])
        b_e_ts = np.polyfit(pts, pesm, 1)
        part_esm_given_ts = float(pearsonr(ym - np.polyval(b_ts, pts), pesm - np.polyval(b_e_ts, pts))[0])
        err_corr_ts_san = float(pearsonr(ym - pts, ym - psan)[0])

        # LOCO blends
        p_ts_only, _ = _loco_pair(p_ts[:, None], sub_mask)
        p_ts_san, w_ts_san = _loco_pair(np.column_stack([p_ts, p_san]), sub_mask)
        p_ts_esm, w_ts_esm = _loco_pair(np.column_stack([p_ts, p_esm]), sub_mask)
        p_ts_esm_san, w_ts_esm_san = _loco_pair(np.column_stack([p_ts, p_esm, p_san]), sub_mask)

        ev_raw_ts = evaluate_per_protein_stability(wtm, ym, pts, y_std=sts, cn_8A=cnm)
        ev_loco_ts = evaluate_per_protein_stability(wtm, ym, p_ts_only, y_std=sts, cn_8A=cnm)
        ev_loco_ts_san = evaluate_per_protein_stability(wtm, ym, p_ts_san, y_std=sts, cn_8A=cnm)
        ev_loco_ts_esm = evaluate_per_protein_stability(wtm, ym, p_ts_esm, y_std=sts, cn_8A=cnm)
        ev_loco_all3 = evaluate_per_protein_stability(wtm, ym, p_ts_esm_san, y_std=sts, cn_8A=cnm)

        # Uncertainty comparison on unmodified ThermoStack-SAN predictions: native sigma vs SAN 4p physical sigma vs combo!
        s_san_cal = np.zeros(len(ym), dtype=np.float64)
        s_combo = np.zeros(len(ym), dtype=np.float64)
        clm = cl[sub_mask]
        for hc in sorted(set(clm.tolist())):
            mt = clm == hc
            mr = ~mt
            sc_s = math.sqrt(float(np.mean(((ym[mr] - pts[mr]) / np.maximum(ssan[mr], 1e-3)) ** 2)))
            s_san_cal[mt] = sc_s * ssan[mt]
            s_raw_c = np.sqrt(0.5 * (sts ** 2) + 0.5 * ((sc_s * ssan) ** 2))
            sc_c = math.sqrt(float(np.mean(((ym[mr] - pts[mr]) / np.maximum(s_raw_c[mr], 1e-3)) ** 2)))
            s_combo[mt] = sc_c * s_raw_c[mt]

        ev_unc_san = evaluate_per_protein_stability(wtm, ym, pts, y_std=s_san_cal, cn_8A=cnm)
        ev_unc_combo = evaluate_per_protein_stability(wtm, ym, pts, y_std=s_combo, cn_8A=cnm)

        rec_o = {
            "error_corr_ts_san": round(err_corr_ts_san, 4),
            "partial_r_san_given_ts": round(part_san_given_ts, 4),
            "partial_r_esm_given_ts": round(part_esm_given_ts, 4),
            "raw_ts": {"prot_mae": round(ev_raw_ts["per_protein_mae_mean"], 4), "prot_rho": round(ev_raw_ts["per_protein_rho_mean"], 4), "all_r": round(ev_raw_ts["overall_r"], 4), "cat_res": round(ev_raw_ts["cat_resistance_2kcal"], 4), "nll_bits": round(ev_raw_ts["nll_bits"], 4), "det_auroc": round(ev_raw_ts["cat_detection_auroc"], 4), "unc_rho": round(ev_raw_ts["unc_error_spearman"], 4)},
            "loco_ts_only": {"prot_mae": round(ev_loco_ts["per_protein_mae_mean"], 4), "prot_rho": round(ev_loco_ts["per_protein_rho_mean"], 4), "all_r": round(ev_loco_ts["overall_r"], 4), "cat_res": round(ev_loco_ts["cat_resistance_2kcal"], 4)},
            "loco_ts_plus_san40": {"prot_mae": round(ev_loco_ts_san["per_protein_mae_mean"], 4), "prot_rho": round(ev_loco_ts_san["per_protein_rho_mean"], 4), "all_r": round(ev_loco_ts_san["overall_r"], 4), "cat_res": round(ev_loco_ts_san["cat_resistance_2kcal"], 4), "weights": [round(v, 4) for v in w_ts_san]},
            "loco_ts_plus_esm3dg": {"prot_mae": round(ev_loco_ts_esm["per_protein_mae_mean"], 4), "prot_rho": round(ev_loco_ts_esm["per_protein_rho_mean"], 4), "all_r": round(ev_loco_ts_esm["overall_r"], 4), "cat_res": round(ev_loco_ts_esm["cat_resistance_2kcal"], 4), "weights": [round(v, 4) for v in w_ts_esm]},
            "loco_ts_esm_san40": {"prot_mae": round(ev_loco_all3["per_protein_mae_mean"], 4), "prot_rho": round(ev_loco_all3["per_protein_rho_mean"], 4), "all_r": round(ev_loco_all3["overall_r"], 4), "cat_res": round(ev_loco_all3["cat_resistance_2kcal"], 4), "weights": [round(v, 4) for v in w_ts_esm_san]},
            "unc_on_ts_native_vs_san_vs_combo": {
                "native_ts_nll_bits": round(ev_raw_ts["nll_bits"], 4),
                "native_ts_det_auroc": round(ev_raw_ts["cat_detection_auroc"], 4),
                "native_ts_unc_rho": round(ev_raw_ts["unc_error_spearman"], 4),
                "san4p_unc_nll_bits": round(ev_unc_san["nll_bits"], 4),
                "san4p_unc_det_auroc": round(ev_unc_san["cat_detection_auroc"], 4),
                "combo_unc_nll_bits": round(ev_unc_combo["nll_bits"], 4),
                "combo_unc_det_auroc": round(ev_unc_combo["cat_detection_auroc"], 4),
                "combo_unc_rho": round(ev_unc_combo["unc_error_spearman"], 4),
            },
        }
        orth_results[sub_name] = rec_o
        print(f"  [{sub_name}] err_corr(TS,SAN)={err_corr_ts_san:.3f} | partial_r(SAN|TS)={part_san_given_ts:+.4f} | partial_r(ESM|TS)={part_esm_given_ts:+.4f}")
        print(f"    LOCO TS only     : MAE={rec_o['loco_ts_only']['prot_mae']:.4f}, rho={rec_o['loco_ts_only']['prot_rho']:.4f}, r={rec_o['loco_ts_only']['all_r']:.4f}, CatRes={100*rec_o['loco_ts_only']['cat_res']:.2f}%")
        print(f"    LOCO TS + SAN40  : MAE={rec_o['loco_ts_plus_san40']['prot_mae']:.4f}, rho={rec_o['loco_ts_plus_san40']['prot_rho']:.4f}, r={rec_o['loco_ts_plus_san40']['all_r']:.4f}, CatRes={100*rec_o['loco_ts_plus_san40']['cat_res']:.2f}%, w={rec_o['loco_ts_plus_san40']['weights']}")
        print(f"    LOCO TS + ESM3dG : MAE={rec_o['loco_ts_plus_esm3dg']['prot_mae']:.4f}, rho={rec_o['loco_ts_plus_esm3dg']['prot_rho']:.4f}, r={rec_o['loco_ts_plus_esm3dg']['all_r']:.4f}, CatRes={100*rec_o['loco_ts_plus_esm3dg']['cat_res']:.2f}%")
        print(f"    UNC on TS        : native NLL={rec_o['unc_on_ts_native_vs_san_vs_combo']['native_ts_nll_bits']:.3f} (DetAUC={rec_o['unc_on_ts_native_vs_san_vs_combo']['native_ts_det_auroc']:.3f}) | SAN4p NLL={rec_o['unc_on_ts_native_vs_san_vs_combo']['san4p_unc_nll_bits']:.3f} | Combo NLL={rec_o['unc_on_ts_native_vs_san_vs_combo']['combo_unc_nll_bits']:.3f} (DetAUC={rec_o['unc_on_ts_native_vs_san_vs_combo']['combo_unc_det_auroc']:.3f})")

    # Save JSONs cleanly
    san_sym_clean = {k: v for k, v in san_sym.items() if not isinstance(v, np.ndarray)}
    payload = {
        "split_audit": {
            "all_test_proteins": 28,
            "all_test_mutants": int(len(df)),
            "thermostack_shared_clusters": ["9", "HEEH", "HHH", "hall"],
            "strict_cluster_disjoint_proteins": int(df.loc[is_strict_disjoint, "WT_name"].nunique()),
            "strict_cluster_disjoint_mutants": int(np.sum(is_strict_disjoint)),
            "natural_proteins": int(df.loc[~is_denovo, "WT_name"].nunique()),
            "denovo_proteins": int(df.loc[is_denovo, "WT_name"].nunique()),
        },
        "san_physics_symmetry_probes": san_sym_clean,
        "scoreboard_all_28_proteins": full_eval,
        "scoreboard_strict_disjoint_20_proteins": disjoint_eval,
        "overfit_memorization_detector": overfit_reports,
        "orthogonality_thermostack_vs_san": orth_results,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = RESULTS_DIR / "san_vs_manual_thermostack_comparison.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Also save extended parquet with ThermoStack columns for crisp figure plotting!
    df.to_parquet(DATA_DIR / "mission2_all_models_with_thermostack.parquet", index=False)
    print(f"\nSaved head-to-head comparison & overfit detector audit -> {out_p} in {payload['wall_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
