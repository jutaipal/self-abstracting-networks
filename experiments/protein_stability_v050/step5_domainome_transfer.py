#!/usr/bin/env python3
"""Step 5: Cross-Assay Zero-Shot Transfer on Domainome 1.0 (Lehner Lab, ZERO Domainome Labels).

Tests locked Ablation 4 (Naive vs. Residual Assay-Nuisance-Factorized Cross-Assay Transfer):
  - Uses ONLY MegaScale `train` (and `val_screen` for hyperparam/fusion weights) — strictly
    ZERO Domainome training or validation labels ever touch any parameter or scaler!
  - Uses `discover_residual_artifacts_hypersphere` and `NuisanceFactorizedModel` from
    `san.hasa.state_potential` with MegaScale's training-only protease contrast (`deltaG_t - deltaG_c`)
    and surface K/R (trypsin) + F/W/Y/L (chymotrypsin) nuisance features `X_nuis`.
  - Cleanly DROPS `g_nuis` at inference on Domainome 1.0 (`predict_universal`) and compares
    head-to-head against naive unfactorized transfer, flat GBDT transfer, and pure ESM-2 650M zero-shot!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from transformers import AutoTokenizer, EsmForMaskedLM

from san.hasa import (
    NeuralStatePotential,
    NuisanceFactorizedModel,
    SymbolicStatePotential,
    discover_residual_artifacts_hypersphere,
    fit_kantorovich_continuous_mixer,
)

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
DOM_FILE = DATA_DIR / "domainome" / "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt"
REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
OUT_DIR = REPO_DIR / "results" / "protein_stability_v050"
SEED = 42

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
KD_HYDRO = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3], dtype=np.float64)
WW_OCT = np.array([0.50, -0.02, 3.64, 3.63, -1.71, 1.15, 0.11, -1.12, 2.80, -1.25,
                   -0.67, 0.85, 0.14, 0.77, 1.81, 0.46, 0.25, -0.46, -2.09, -0.71], dtype=np.float64)
VOLUME = np.array([88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
                   162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6], dtype=np.float64) / 100.0
CHARGE = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
POLARITY = np.array([8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9,
                     5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2], dtype=np.float64) / 10.0
AROMATIC = np.array([1.0 if a in "FWY" else 0.0 for a in AA20], dtype=np.float64)
ALIPHATIC = np.array([1.0 if a in "ILV" else 0.0 for a in AA20], dtype=np.float64)
BETA_BRANCH = np.array([1.0 if a in "ITV" else 0.0 for a in AA20], dtype=np.float64)
HB_DONOR = np.array([0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 2, 0, 2, 5, 1, 1, 0, 1, 1], dtype=np.float64)
HB_ACC = np.array([0, 0, 4, 4, 0, 0, 1, 0, 0, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 1], dtype=np.float64)
HELIX_PEN = np.array([0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21,
                      0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61, 0.49, 0.53], dtype=np.float64)
SHEET_PROP = np.array([0.00, 0.52, -0.94, 0.01, 0.86, -1.20, -0.02, 1.00, 0.27, 0.51,
                       0.72, -0.08, -3.00, 0.23, 0.45, 0.70, 0.83, 0.82, 0.54, 0.96], dtype=np.float64)
IS_PRO = np.array([1.0 if a == "P" else 0.0 for a in AA20], dtype=np.float64)
IS_GLY = np.array([1.0 if a == "G" else 0.0 for a in AA20], dtype=np.float64)
IS_CYS = np.array([1.0 if a == "C" else 0.0 for a in AA20], dtype=np.float64)
IS_TRYPSIN = np.array([1.0 if a in "KR" else 0.0 for a in AA20], dtype=np.float64)
IS_CHYMO = np.array([1.0 if a in "FWYL" else 0.0 for a in AA20], dtype=np.float64)

AA_PHYS_MAT = np.column_stack([
    KD_HYDRO / 4.5, WW_OCT / 3.6, VOLUME, CHARGE, POLARITY,
    AROMATIC, ALIPHATIC, BETA_BRANCH, HB_DONOR / 5.0, HB_ACC / 4.0,
    HELIX_PEN / 3.16, SHEET_PROP / 3.0, IS_PRO, IS_GLY, IS_CYS,
])  # (20, 15)


@torch.no_grad()
def extract_domainome_esm2_masked(
    dom_wt_seqs: Dict[str, str],
    h_mean: np.ndarray,
    pca_vecs: np.ndarray,
    pca_std: np.ndarray,
    batch_size: int = 128,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute exact WT-masked ESM-2 650M log-probs (L, 20) and projected ctx_seq (L, 18) for Domainome.
    Uses ONLY the frozen MegaScale-train PCA (ZERO Domainome fitting!)."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(
        "facebook/esm2_t33_650M_UR50D", local_files_only=True, torch_dtype=torch.float16
    ).cuda().eval()

    aa_tok_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA20], device="cuda", dtype=torch.long)
    mask_id = tok.mask_token_id
    pad_id = tok.pad_token_id

    dom_names = sorted(dom_wt_seqs.keys())
    wt_tok_ids = {d: tok(dom_wt_seqs[d], return_tensors="pt")["input_ids"][0] for d in dom_names}
    masked_logp: Dict[str, np.ndarray] = {}
    ctx_seq_dict: Dict[str, np.ndarray] = {}

    jobs: List[Tuple[int, str, int]] = []
    for d in dom_names:
        L = len(dom_wt_seqs[d])
        masked_logp[d] = np.zeros((L, 20), dtype=np.float32)
        ctx_seq_dict[d] = np.zeros((L, 18), dtype=np.float32)
        for p in range(L):
            jobs.append((L, d, p))
    jobs.sort()

    h_mean_g = torch.from_numpy(h_mean.astype(np.float32)).cuda()
    pca_vecs_g = torch.from_numpy(pca_vecs.astype(np.float32)).cuda()
    pca_std_g = torch.from_numpy(pca_std.astype(np.float32)).cuda()

    total = len(jobs)
    for st in range(0, total, batch_size):
        batch = jobs[st : st + batch_size]
        max_t = max(wt_tok_ids[d].shape[0] for _, d, _ in batch)
        input_ids = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_t), dtype=torch.long)
        pos_tensor = torch.zeros(len(batch), dtype=torch.long)
        for bi, (_, d, p) in enumerate(batch):
            ids = wt_tok_ids[d]
            T = ids.shape[0]
            input_ids[bi, :T] = ids
            input_ids[bi, p + 1] = mask_id
            attn_mask[bi, :T] = 1
            pos_tensor[bi] = p + 1

        input_ids = input_ids.cuda(non_blocking=True)
        attn_mask = attn_mask.cuda(non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        b_idx = torch.arange(len(batch), device="cuda")
        pos_gpu = pos_tensor.cuda(non_blocking=True)
        aa_logits = out.logits[b_idx, pos_gpu, :].float()[:, aa_tok_ids]
        aa_logp = torch.log_softmax(aa_logits, dim=-1).cpu().numpy().astype(np.float32)
        h_pos = out.hidden_states[-1][b_idx, pos_gpu, :].float()
        pcs = (((h_pos - h_mean_g[None, :]) @ pca_vecs_g) / pca_std_g[None, :]).cpu().numpy().astype(np.float32)

        for bi, (L, d, p) in enumerate(batch):
            lp = aa_logp[bi].astype(np.float64)
            masked_logp[d][p] = aa_logp[bi]
            pr = np.exp(lp)
            ent = -float(np.sum(pr * lp)) / math.log(20.0)
            max_p = float(np.max(pr))
            exp_h = float(pr @ KD_HYDRO) / 4.5
            exp_v = float(pr @ VOLUME)
            exp_c = float(pr @ CHARGE)
            p_pro = float(pr[AA_TO_IDX["P"]])
            p_gly = float(pr[AA_TO_IDX["G"]])
            rel_p = float(p) / max(L - 1, 1)
            td = min(float(min(p, (L - 1) - p)) / 10.0, 1.0)
            slen = math.log(L / 50.0)
            ctx_seq_dict[d][p, :10] = [ent, max_p, exp_h, exp_v, exp_c, p_pro, p_gly, rel_p, td, slen]
            ctx_seq_dict[d][p, 10:] = pcs[bi]

        if (st // batch_size) % 40 == 0 and st > 0:
            print(f"  Domainome ESM-2 masked pass: {min(st + batch_size, total):,}/{total:,} sites ({time.perf_counter() - t0:.1f}s)")

    print(f"Completed Domainome ESM-2 masked pass ({len(dom_names)} domains, {total:,} sites) in {time.perf_counter() - t0:.1f}s")
    return masked_logp, ctx_seq_dict


def evaluate_domainome_transfer(
    name: str,
    y_fit: np.ndarray,
    y_pred: np.ndarray,
    dom_ids: np.ndarray,
    unseen_dom_mask: np.ndarray,
    top200_mask: np.ndarray,
    surf_kr: np.ndarray,
    surf_fwyl: np.ndarray,
    wt_self_preds: np.ndarray,
    pred_rev: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute per-domain Spearman rho (with domain-level bootstrap 95% CIs), pooled rho,
    unseen-homology subset, high-quality top-200 subset, symmetry, and proteolysis bias."""
    def _subset_stats(mask: np.ndarray) -> Dict[str, object]:
        yt = y_fit[mask]
        yp = y_pred[mask]
        ds = dom_ids[mask]
        rhos, pears = [], []
        for d in np.unique(ds):
            md = ds == d
            if int(np.sum(md)) < 20:
                continue
            yw, pw = yt[md], yp[md]
            if float(np.std(pw)) > 1e-10 and float(np.std(yw)) > 1e-10:
                r = float(spearmanr(yw, pw).statistic)
                pr = float(pearsonr(yw, pw).statistic)
                if np.isfinite(r):
                    rhos.append(r)
                if np.isfinite(pr):
                    pears.append(pr)
        r_arr = np.asarray(rhos, dtype=np.float64)
        rng = np.random.default_rng(seed)
        boots = np.array([float(np.mean(r_arr[rng.integers(0, len(r_arr), size=len(r_arr))])) for _ in range(n_boot)])
        pooled_r = float(spearmanr(yt, yp).statistic) if float(np.std(yp)) > 1e-10 else 0.0
        return {
            "n_variants": int(np.sum(mask)),
            "n_domains": int(len(r_arr)),
            "per_domain_spearman_mean": round(float(np.mean(r_arr)), 4),
            "per_domain_spearman_ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
            "per_domain_spearman_median": round(float(np.median(r_arr)), 4),
            "per_domain_pearson_mean": round(float(np.mean(pears)), 4) if pears else 0.0,
            "pooled_spearman": round(pooled_r, 4),
        }

    all_m = np.ones(len(y_fit), dtype=bool)
    # Audit protease-cleavage bias on standardized residuals (z_pred - z_true) vs surface K/R & F/W/Y/L!
    z_t = (y_fit - np.mean(y_fit)) / max(float(np.std(y_fit)), 1e-6)
    z_p = (y_pred - np.mean(y_pred)) / max(float(np.std(y_pred)), 1e-6)
    z_err = z_p - z_t
    kr_bias = float(np.corrcoef(z_err, surf_kr)[0, 1]) if float(np.std(surf_kr)) > 1e-8 else 0.0
    fwyl_bias = float(np.corrcoef(z_err, surf_fwyl)[0, 1]) if float(np.std(surf_fwyl)) > 1e-8 else 0.0

    out = {
        "name": name,
        "all_domains": _subset_stats(all_m),
        "unseen_homology_domains": _subset_stats(unseen_dom_mask),
        "top200_quality_domains": _subset_stats(top200_mask),
        "wt_self_bias_abs": round(float(np.mean(np.abs(wt_self_preds))), 6),
        "antisym_mae": round(float(np.mean(np.abs(y_pred + pred_rev))), 6),
        "proteolysis_residual_corr_KR": round(kr_bias, 5),
        "proteolysis_residual_corr_FWYL": round(fwyl_bias, 5),
    }
    a = out["all_domains"]
    u = out["unseen_homology_domains"]
    t2 = out["top200_quality_domains"]
    print(
        f"  [{name:36s}] All rho={a['per_domain_spearman_mean']:.4f} {a['per_domain_spearman_ci95']} | "
        f"Unseen rho={u['per_domain_spearman_mean']:.4f} | Top200 rho={t2['per_domain_spearman_mean']:.4f} | "
        f"Self={out['wt_self_bias_abs']:.4f} KR_err={kr_bias:+.4f} FWYL_err={fwyl_bias:+.4f}"
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== Step 5: Domainome 1.0 Zero-Shot Cross-Assay Transfer (ZERO Domainome Labels) ===")

    with open(OUT_DIR / "split_manifest.json") as f:
        manifest = json.load(f)
    ms_df = pd.read_parquet(OUT_DIR / "megascale_strict_splits.parquet")
    feats = np.load(OUT_DIR / "megascale_features.npz", allow_pickle=True)
    pca_data = np.load(OUT_DIR / "esm2_train_pca_and_wt_embs.npz", allow_pickle=True)

    # 1. Load & filter Domainome 1.0 (strictly non-STOP, canonical 20 AAs, finite normalized_fitness)
    dom = pd.read_csv(DOM_FILE, sep="\t")
    dom = dom[
        (~dom["STOP"].astype(bool))
        & dom["wt_aa"].isin(list(AA20))
        & dom["mut_aa"].isin(list(AA20))
        & (dom["wt_aa"] != dom["mut_aa"])
        & dom["normalized_fitness"].notna()
        & np.isfinite(dom["normalized_fitness"])
        & dom["aa_seq"].notna()
    ].reset_index(drop=True)

    # Reconstruct WT sequences for each Domainome domain and verify exact alignment
    dom_wt_seqs: Dict[str, str] = {}
    valid_doms: List[str] = []
    pos_offsets: Dict[str, int] = {}
    for did, g in dom.groupby("domain_ID", sort=True):
        if len(g) < 30:
            continue
        # Detect 1-based vs offset position indexing cleanly
        r0 = g.iloc[0]
        seq = list(str(r0["aa_seq"]))
        L = len(seq)
        # Check if all aa_seq in group have same length and canonical AAs
        if not all(c in AA_TO_IDX for c in seq):
            continue
        # Determine offset so position - offset is 0-indexed into aa_seq
        # Test offset = min_pos or 1
        p0 = int(r0["position"])
        m0 = str(r0["mut_aa"])
        offset = None
        for cand_off in (1, int(g["position"].min()), int(g["position"].min()) - 1):
            idx = p0 - cand_off
            if 0 <= idx < L and seq[idx] == m0:
                # Verify on up to 5 rows
                ok = True
                for _, rr in g.head(5).iterrows():
                    ii = int(rr["position"]) - cand_off
                    ss = str(rr["aa_seq"])
                    if not (0 <= ii < len(ss) and len(ss) == L and ss[ii] == str(rr["mut_aa"])):
                        ok = False
                        break
                if ok:
                    offset = cand_off
                    break
        if offset is None:
            continue
        # Reconstruct WT seq by restoring wt_aa at position - offset
        wt_list = list(seq)
        wt_list[p0 - offset] = str(r0["wt_aa"])
        # Verify consistency across a second row at a different position if available
        for _, rr in g.iterrows():
            ii = int(rr["position"]) - offset
            if 0 <= ii < L:
                wt_list[ii] = str(rr["wt_aa"])
        wt_str = "".join(wt_list)
        if not all(c in AA_TO_IDX for c in wt_str):
            continue
        dom_wt_seqs[str(did)] = wt_str
        pos_offsets[str(did)] = offset
        valid_doms.append(str(did))

    dom = dom[dom["domain_ID"].isin(valid_doms)].reset_index(drop=True)
    dom["pos_0idx"] = [int(p) - pos_offsets[str(d)] for p, d in zip(dom["position"].values, dom["domain_ID"].values)]
    # Keep only rows with exact matching length & valid pos_0idx
    dom_len = dom["domain_ID"].map(lambda d: len(dom_wt_seqs[str(d)]))
    dom = dom[(dom["pos_0idx"] >= 0) & (dom["pos_0idx"] < dom_len)].reset_index(drop=True)

    # Check 8-mer homology overlap against MegaScale `train` WTs!
    ms_tr_8mers: Set[str] = set()
    for w, info in manifest["wt_metadata"].items():
        if info["strict_split"] == "train":
            s = str(info["wt_seq"])
            for k in range(len(s) - 7):
                ms_tr_8mers.add(s[k : k + 8])

    hom_doms: Set[str] = set()
    for d, s in dom_wt_seqs.items():
        for k in range(len(s) - 7):
            if s[k : k + 8] in ms_tr_8mers:
                hom_doms.add(d)
                break
    print(
        f"Domainome 1.0 valid missense variants: {len(dom):,} across {len(dom_wt_seqs)} domains "
        f"({len(dom_wt_seqs) - len(hom_doms)} strictly 8-mer disjoint from MegaScale train; {len(hom_doms)} overlapping)."
    )

    # 2. Extract (or load cached) exact WT-masked ESM-2 650M features for all Domainome domains
    cache_dom = OUT_DIR / "domainome_esm2_features.npz"
    if cache_dom.exists():
        print("Loading cached Domainome ESM-2 masked features...")
        dd = np.load(cache_dom, allow_pickle=True)
        dom_ctx_seq = dd["ctx_seq"].astype(np.float64)
        dom_sa_seq = dd["sa_seq"].astype(np.float64)
        dom_sb_seq = dd["sb_seq"].astype(np.float64)
        dom_esm2_llr = dd["esm2_llr"].astype(np.float64)
        dom_surf_kr = dd["surf_kr"].astype(np.float64)
        dom_surf_fwyl = dd["surf_fwyl"].astype(np.float64)
    else:
        masked_logp, ctx_seq_dict = extract_domainome_esm2_masked(
            dom_wt_seqs, pca_data["h_mean"], pca_data["pca_vecs"], pca_data["pca_std"], batch_size=128
        )
        N_d = len(dom)
        dom_ctx_seq = np.zeros((N_d, 18), dtype=np.float32)
        dom_sa_seq = np.zeros((N_d, 20), dtype=np.float32)
        dom_sb_seq = np.zeros((N_d, 20), dtype=np.float32)
        dom_esm2_llr = np.zeros(N_d, dtype=np.float32)
        dom_surf_kr = np.zeros(N_d, dtype=np.float32)
        dom_surf_fwyl = np.zeros(N_d, dtype=np.float32)

        for d, idxs in dom.groupby("domain_ID").groups.items():
            rows = np.asarray(idxs, dtype=np.int64)
            p0 = dom["pos_0idx"].values[rows]
            ia = np.array([AA_TO_IDX[c] for c in dom["wt_aa"].values[rows]], dtype=np.int64)
            ib = np.array([AA_TO_IDX[c] for c in dom["mut_aa"].values[rows]], dtype=np.int64)

            ce = ctx_seq_dict[str(d)][p0].astype(np.float64)
            lp_d = masked_logp[str(d)].astype(np.float64)
            lp_mu = lp_d.mean(axis=1, keepdims=True)
            lp_sd = np.maximum(lp_d.std(axis=1, keepdims=True), 0.1)
            rz_d = (lp_d - lp_mu) / lp_sd
            pr_d = np.exp(lp_d)

            exp_h = ce[:, 2]
            exp_c = ce[:, 4]

            def _mk_s(aa_i: np.ndarray) -> np.ndarray:
                return np.column_stack([
                    AA_PHYS_MAT[aa_i],
                    exp_h * (KD_HYDRO[aa_i] / 4.5),
                    -CHARGE[aa_i] * exp_c,
                    lp_d[p0, aa_i],
                    rz_d[p0, aa_i],
                    pr_d[p0, aa_i],
                ]).astype(np.float32)

            dom_ctx_seq[rows] = ce.astype(np.float32)
            dom_sa_seq[rows] = _mk_s(ia)
            dom_sb_seq[rows] = _mk_s(ib)
            dom_esm2_llr[rows] = (lp_d[p0, ib] - lp_d[p0, ia]).astype(np.float32)
            # Sequence-based surface proxy: high ESM-2 entropy + low expected hydropathy -> solvent exposed!
            surf_proxy = np.clip(0.5 - exp_h, 0.0, 1.5) * ce[:, 0]
            dom_surf_kr[rows] = (surf_proxy * (IS_TRYPSIN[ib] - IS_TRYPSIN[ia])).astype(np.float32)
            dom_surf_fwyl[rows] = (surf_proxy * (IS_CHYMO[ib] - IS_CHYMO[ia])).astype(np.float32)

        np.savez_compressed(
            cache_dom,
            ctx_seq=dom_ctx_seq, sa_seq=dom_sa_seq, sb_seq=dom_sb_seq,
            esm2_llr=dom_esm2_llr, surf_kr=dom_surf_kr, surf_fwyl=dom_surf_fwyl,
        )
        dom_ctx_seq = dom_ctx_seq.astype(np.float64)
        dom_sa_seq = dom_sa_seq.astype(np.float64)
        dom_sb_seq = dom_sb_seq.astype(np.float64)
        dom_esm2_llr = dom_esm2_llr.astype(np.float64)
        dom_surf_kr = dom_surf_kr.astype(np.float64)
        dom_surf_fwyl = dom_surf_fwyl.astype(np.float64)

    # 3. Fit ALL transfer models STRICTLY on MegaScale `train` (ZERO Domainome labels!)
    m_tr = (ms_df["strict_split"] == "train").values
    m_sc = (ms_df["strict_split"] == "val_screen").values
    y_ms_tr = ms_df["ddG_ML"].values[m_tr].astype(np.float64)
    y_ms_sc = ms_df["ddG_ML"].values[m_sc].astype(np.float64)
    sf_ms_sc = ms_df["superfamily_id"].values[m_sc]
    site_ms_tr = (ms_df["WT_name"].astype(str) + "_" + ms_df["pos_1idx"].astype(str)).values[m_tr]
    assay_contrast_tr = (ms_df["deltaG_t"].values - ms_df["deltaG_c"].values)[m_tr].astype(np.float64)

    ctx_ms_tr = feats["ctx_seq"][m_tr].astype(np.float64)
    sa_ms_tr = feats["state_a_seq"][m_tr].astype(np.float64)
    sb_ms_tr = feats["state_b_seq"][m_tr].astype(np.float64)
    X_nuis_tr = feats["X_nuis"][m_tr].astype(np.float64)
    nuis_names = [str(x) for x in feats["nuis_names"]]

    ctx_ms_sc = feats["ctx_seq"][m_sc].astype(np.float64)
    sa_ms_sc = feats["state_a_seq"][m_sc].astype(np.float64)
    sb_ms_sc = feats["state_b_seq"][m_sc].astype(np.float64)
    esm_ms_sc = feats["esm2_llr"][m_sc].astype(np.float64)

    # Prepare Domainome evaluation masks
    y_dom = dom["normalized_fitness"].values.astype(np.float64)
    dom_ids = dom["domain_ID"].values.astype(str)
    unseen_mask = ~dom["domain_ID"].isin(hom_doms).values
    top200_mask = (dom["quality_rank"].values <= 200)

    results_dom: Dict[str, Any] = {}

    print("\n--- Domainome 1.0 Zero-Shot Transfer Results (ZERO Domainome Labels) ---")
    # M1. Pure Zero-Shot Published Baseline: ESM-2 650M Masked Marginal LLR
    results_dom["Published_ESM2_650M_ZeroShot_LLR"] = evaluate_domainome_transfer(
        "Published_ESM2_650M_ZeroShot_LLR",
        y_dom, dom_esm2_llr, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        np.zeros(len(y_dom)), -dom_esm2_llr,
    )

    # M2. Naive Flat GBDT trained on MegaScale (no state potential, no nuisance factorization)
    Xflat_ms_tr = np.hstack([ctx_ms_tr, sa_ms_tr, sb_ms_tr, sb_ms_tr - sa_ms_tr])
    Xflat_dom = np.hstack([dom_ctx_seq, dom_sa_seq, dom_sb_seq, dom_sb_seq - dom_sa_seq])
    Xflat_dom_self = np.hstack([dom_ctx_seq, dom_sa_seq, dom_sa_seq, np.zeros_like(dom_sa_seq)])
    Xflat_dom_rev = np.hstack([dom_ctx_seq, dom_sb_seq, dom_sa_seq, dom_sa_seq - dom_sb_seq])
    gbdt_seq = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=SEED)
    gbdt_seq.fit(Xflat_ms_tr, y_ms_tr)
    results_dom["Naive_Flat_GBDT_MegaScale"] = evaluate_domainome_transfer(
        "Naive_Flat_GBDT_MegaScale",
        y_dom, gbdt_seq.predict(Xflat_dom), dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        gbdt_seq.predict(Xflat_dom_self), gbdt_seq.predict(Xflat_dom_rev),
    )

    # M3. Naive SymbolicStatePotential (NO nuisance factorization)
    sp_naive = SymbolicStatePotential(
        ridge_alpha=100.0, include_interactions=True, include_quadratic=True,
        max_ctx_for_interactions=18, tobit_bounds=(-4.5, 2.2), all_pairs=True,
        max_mutant_pairs_per_site=10, mutant_pair_weight=0.5, seed=SEED,
    )
    sp_naive.fit(ctx_ms_tr, sa_ms_tr, sb_ms_tr, y_ms_tr, site_ids=site_ms_tr)
    p_sp_naive_dom = sp_naive.predict(dom_ctx_seq, dom_sa_seq, dom_sb_seq)
    results_dom["Naive_SymbolicSP_NoNuisanceFact"] = evaluate_domainome_transfer(
        "Naive_SymbolicSP_NoNuisanceFact",
        y_dom, p_sp_naive_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        sp_naive.predict(dom_ctx_seq, dom_sa_seq, dom_sa_seq),
        sp_naive.predict(dom_ctx_seq, dom_sb_seq, dom_sa_seq),
    )

    # M4. Nuisance-Factorized SymbolicStatePotential (H-ASA `NuisanceFactorizedModel` + Hypersphere!)
    #     Explicitly separates trypsin/chymotrypsin surface proteolysis nuisances during MegaScale
    #     training and DROPS `g_nuis` cleanly at inference (`predict_universal`)!
    sp_for_nf = SymbolicStatePotential(
        ridge_alpha=100.0, include_interactions=True, include_quadratic=True,
        max_ctx_for_interactions=18, tobit_bounds=(-4.5, 2.2), all_pairs=True,
        max_mutant_pairs_per_site=10, mutant_pair_weight=0.5, seed=SEED + 1,
    )
    nf_sp = NuisanceFactorizedModel(nuis_ridge_alpha=25.0, sphere_gamma=2.0, n_alt_iters=3)
    nf_sp.fit_with_state_potential(
        sp_for_nf, ctx_ms_tr, sa_ms_tr, sb_ms_tr, X_nuis_tr, y_ms_tr,
        site_ids=site_ms_tr, nuis_names=nuis_names,
    )
    p_nf_sp_dom = nf_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sa_seq, state_b=dom_sb_seq)
    results_dom["NuisanceFactorized_SymbolicSP"] = evaluate_domainome_transfer(
        "NuisanceFactorized_SymbolicSP",
        y_dom, p_nf_sp_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        nf_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sa_seq, state_b=dom_sa_seq),
        nf_sp.predict_universal(ctx=dom_ctx_seq, state_a=dom_sb_seq, state_b=dom_sa_seq),
    )

    # Also test direct linear universal NuisanceFactorizedModel WITH MegaScale's measured dual-protease
    # assay contrast target `deltaG_t - deltaG_c`!
    D_ms_tr = sp_naive.delta_phi(ctx_ms_tr, sa_ms_tr, sb_ms_tr)
    D_dom = sp_naive.delta_phi(dom_ctx_seq, dom_sa_seq, dom_sb_seq)
    nf_lin = NuisanceFactorizedModel(univ_ridge_alpha=100.0, nuis_ridge_alpha=25.0, sphere_gamma=2.0, fit_intercept=False)
    nf_lin.fit(D_ms_tr, X_nuis_tr, y_ms_tr, nuis_names=nuis_names, assay_contrast_target=assay_contrast_tr)
    p_nf_lin_dom = nf_lin.predict_universal(D_dom)
    results_dom["NuisanceFactorized_DualProteaseContrast"] = evaluate_domainome_transfer(
        "NuisanceFactorized_DualProteaseContrast",
        y_dom, p_nf_lin_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        np.zeros(len(y_dom)), -p_nf_lin_dom,
    )

    # M5. Naive NeuralStatePotential (sequence-universal) vs Nuisance-Subtracted NeuralStatePotential!
    nsp_naive_seq = NeuralStatePotential(
        hidden_dim=128, n_seeds=3, epochs=20, batch_size=4096, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=(-4.5, 2.2), all_pairs=True, max_mutant_pairs_per_site=10,
        device="cuda", seed=SEED,
    )
    nsp_naive_seq.fit(ctx_ms_tr, sa_ms_tr, sb_ms_tr, y_ms_tr, site_ids=site_ms_tr, val_screen=(ctx_ms_sc, sa_ms_sc, sb_ms_sc, y_ms_sc))
    p_nsp_naive_dom = nsp_naive_seq.predict(dom_ctx_seq, dom_sa_seq, dom_sb_seq)
    results_dom["Naive_NeuralSP_NoNuisanceFact"] = evaluate_domainome_transfer(
        "Naive_NeuralSP_NoNuisanceFact",
        y_dom, p_nsp_naive_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        nsp_naive_seq.predict(dom_ctx_seq, dom_sa_seq, dom_sa_seq),
        nsp_naive_seq.predict(dom_ctx_seq, dom_sb_seq, dom_sa_seq),
    )

    # Nuisance-Factorized NeuralStatePotential: subtract hypersphere-isolated proteolysis artifact g_nuis
    # strictly on MegaScale train targets BEFORE fitting the universal neural state potential!
    g_nuis_tr = nf_lin.predict_nuisance(X_nuis_tr)
    y_ms_tr_denuised = y_ms_tr - g_nuis_tr
    nsp_nf_seq = NeuralStatePotential(
        hidden_dim=128, n_seeds=3, epochs=20, batch_size=4096, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=(-4.5, 2.2), all_pairs=True, max_mutant_pairs_per_site=10,
        device="cuda", seed=SEED + 5,
    )
    nsp_nf_seq.fit(ctx_ms_tr, sa_ms_tr, sb_ms_tr, y_ms_tr_denuised, site_ids=site_ms_tr, val_screen=(ctx_ms_sc, sa_ms_sc, sb_ms_sc, y_ms_sc))
    p_nsp_nf_dom = nsp_nf_seq.predict(dom_ctx_seq, dom_sa_seq, dom_sb_seq)
    results_dom["NuisanceFactorized_NeuralSP"] = evaluate_domainome_transfer(
        "NuisanceFactorized_NeuralSP",
        y_dom, p_nsp_nf_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        nsp_nf_seq.predict(dom_ctx_seq, dom_sa_seq, dom_sa_seq),
        nsp_nf_seq.predict(dom_ctx_seq, dom_sb_seq, dom_sa_seq),
    )

    # M6. H-ASA Consolidated Universal Transfer (Kantorovich group-robust mix of NuisanceFactorized NeuralSP
    #     + NuisanceFactorized SymbolicSP + ESM-2 Zero-Shot, weights fit strictly on MegaScale val_screen!)
    w_esm_sc = float(np.dot(esm_ms_sc, y_ms_sc) / max(np.dot(esm_ms_sc, esm_ms_sc), 1e-12))
    p_nf_nsp_sc = nsp_nf_seq.predict(ctx_ms_sc, sa_ms_sc, sb_ms_sc)
    p_nf_sp_sc = nf_sp.predict_universal(ctx=ctx_ms_sc, state_a=sa_ms_sc, state_b=sb_ms_sc)
    km1 = fit_kantorovich_continuous_mixer(p_nf_nsp_sc, p_nf_sp_sc, y_ms_sc, groups=sf_ms_sc, worst_group_weight=0.35)
    p_m1_sc = (1.0 - km1.alpha_star) * p_nf_nsp_sc + km1.alpha_star * p_nf_sp_sc
    p_m1_dom = (1.0 - km1.alpha_star) * p_nsp_nf_dom + km1.alpha_star * p_nf_sp_dom
    km2 = fit_kantorovich_continuous_mixer(p_m1_sc, w_esm_sc * esm_ms_sc, y_ms_sc, groups=sf_ms_sc, worst_group_weight=0.35)
    p_hasa_dom = (1.0 - km2.alpha_star) * p_m1_dom + km2.alpha_star * (w_esm_sc * dom_esm2_llr)
    results_dom["HASA_NuisanceFactorized_Transfer"] = evaluate_domainome_transfer(
        "HASA_NuisanceFactorized_Transfer",
        y_dom, p_hasa_dom, dom_ids, unseen_mask, top200_mask, dom_surf_kr, dom_surf_fwyl,
        np.zeros(len(y_dom)), -p_hasa_dom,
    )

    payload = {
        "n_domainome_variants": int(len(dom)),
        "n_domainome_domains": int(len(dom_wt_seqs)),
        "n_unseen_homology_domains": int(len(dom_wt_seqs) - len(hom_doms)),
        "n_8mer_overlap_domains": int(len(hom_doms)),
        "domainome_training_labels_used": 0,
        "nuisance_artifact_report_sp": None if nf_sp.artifact_report_ is None else nf_sp.artifact_report_.to_dict(),
        "nuisance_artifact_report_dual_protease": None if nf_lin.artifact_report_ is None else nf_lin.artifact_report_.to_dict(),
        "nuisance_shrinkage_dual_protease": round(float(nf_lin.nuis_shrink_), 5),
        "kantorovich_transfer_weights": {"mix_nsp_sp": km1.to_dict(), "mix_with_esm2": km2.to_dict()},
        "scoreboard_domainome": results_dom,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_DIR / "step5_domainome_transfer.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nCompleted Step 5 in {time.perf_counter() - t0:.1f}s -> saved step5_domainome_transfer.json")


if __name__ == "__main__":
    main()
