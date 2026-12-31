#!/usr/bin/env python3
"""Step 3: Absolute Folding Stability (Delta-G) vs Single-Mutation Effects (Delta-Delta-G).

Uses the published Rocklin MGnify Stability dataset (`mgnify_dmsv4_splits.csv`):
  1. Purges any MGnify training sequence sharing any 8-mer with MegaScale val_screen,
     val_confirm, or test_locked proteins (strict zero cross-dataset leakage!).
  2. Extracts ESM-2 650M mean sequence embeddings + amino-acid composition features on
     a leak-free 30,000-sequence MGnify train subset + all 817 validation + all 3,282 test domains.
  3. Fits a Ridge + PyTorch MLP absolute-dG predictor strictly on MGnify train (hyperparams on val),
     evaluating:
       (a) Absolute dG prediction on MGnify test (3,282 unseen domains),
       (b) Zero-shot absolute dG transfer to MegaScale test_locked WT & mutant dG_ML,
       (c) Zero-shot single-mutation ddG prediction via exact state difference
           dG_hat(x_mut) - dG_hat(x_wt) on MegaScale val_screen, val_confirm, and test_locked
           (producing an orthogonal external EKI pillar `MGnify_dG_Diff` with exact 0.000
           self-bias & antisymmetry and ZERO MegaScale training labels!).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from transformers import AutoTokenizer, EsmModel

from eval_utils import full_ddg_evaluation

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
OUT_DIR = REPO_DIR / "results" / "protein_stability_v050"

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
KD_HYDRO = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3], dtype=np.float64)
CHARGE = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def seq_comp_features(seqs: List[str]) -> np.ndarray:
    """24-dim sequence-level biophysical composition (AA freqs + length + hydro/charge/aromatic)."""
    X = np.zeros((len(seqs), 24), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = max(len(s), 1)
        cnt = np.zeros(20, dtype=np.float64)
        for ch in s:
            idx = AA_TO_IDX.get(ch)
            if idx is not None:
                cnt[idx] += 1.0
        freq = cnt / L
        X[i, :20] = freq
        X[i, 20] = np.log(L / 60.0)
        X[i, 21] = float(freq @ KD_HYDRO) / 4.5
        X[i, 22] = float(freq @ CHARGE)
        X[i, 23] = float(freq @ np.abs(CHARGE))
    return X


@torch.no_grad()
def embed_sequences_esm2(
    seqs: List[str],
    tok: AutoTokenizer,
    model: EsmModel,
    batch_size: int = 256,
    label: str = "seqs",
) -> np.ndarray:
    t0 = time.perf_counter()
    N = len(seqs)
    out_embs = np.zeros((N, 1280), dtype=np.float32)
    # Sort by length for tight batches
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, N, batch_size):
        idx_b = order[st : st + batch_size]
        batch_seqs = [seqs[int(i)] for i in idx_b]
        enc = tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        res = model(**enc)
        h = res.last_hidden_state.float()  # (B, T, 1280)
        # Mask out BOS (pos 0), EOS, and PAD tokens cleanly
        attn = enc["attention_mask"].float()  # (B, T)
        # Zero out position 0 (BOS) and last active token (EOS)
        lengths = attn.sum(dim=1).long()
        mask = attn.clone()
        mask[:, 0] = 0.0
        b_arange = torch.arange(len(batch_seqs), device="cuda")
        mask[b_arange, torch.clamp(lengths - 1, min=0)] = 0.0
        denom = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        mean_h = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
        out_embs[idx_b] = mean_h.cpu().numpy().astype(np.float32)
        if (st // batch_size) % 40 == 0 and st > 0:
            print(f"  ESM-2 embed [{label}]: {st:,}/{N:,} ({time.perf_counter() - t0:.1f}s)")
    print(f"Embedded {N:,} [{label}] sequences in {time.perf_counter() - t0:.1f}s")
    return out_embs


class DeltaGMLP(nn.Module):
    def __init__(self, d_in: int, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(h // 2, 1),
        )
        self.lin = nn.Linear(d_in, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x) + self.lin(x)).squeeze(-1)


def main() -> None:
    t0 = time.perf_counter()
    with open(OUT_DIR / "split_manifest.json") as f:
        manifest = json.load(f)
    ms_df = pd.read_parquet(OUT_DIR / "megascale_strict_splits.parquet")
    wt_meta = manifest["wt_metadata"]

    # Collect 8-mers from MegaScale val_screen, val_confirm, test_locked WTs to purge from MGnify train!
    eval_kmers: Set[str] = set()
    for w, info in wt_meta.items():
        if info["strict_split"] in ("val_screen", "val_confirm", "test_locked"):
            s = str(info["wt_seq"])
            for k in range(len(s) - 7):
                eval_kmers.add(s[k : k + 8])
    print(f"Collected {len(eval_kmers):,} protected 8-mers from MegaScale val/test vaults.")

    mg = pd.read_csv(DATA_DIR / "mgnify_dmsv4_splits.csv")
    mg = mg[mg["deltaG"].notna() & np.isfinite(mg["deltaG"]) & mg["aa_seq"].notna()].reset_index(drop=True)
    mg_tr_all = mg[mg["split"] == "train"].reset_index(drop=True)
    mg_va = mg[mg["split"] == "validation"].reset_index(drop=True)
    mg_te = mg[mg["split"] == "test"].reset_index(drop=True)

    # Filter out any MGnify train sequence containing a protected MegaScale eval 8-mer
    rng = np.random.default_rng(42)
    # Deterministic 35,000-sequence candidate sample, then strict 8-mer purge -> ~30,000+ clean train sequences
    cand_idx = rng.choice(len(mg_tr_all), size=min(35000, len(mg_tr_all)), replace=False)
    mg_tr_cand = mg_tr_all.iloc[np.sort(cand_idx)].reset_index(drop=True)

    keep_mask = np.ones(len(mg_tr_cand), dtype=bool)
    for i, s in enumerate(mg_tr_cand["aa_seq"].astype(str)):
        for k in range(len(s) - 7):
            if s[k : k + 8] in eval_kmers:
                keep_mask[i] = False
                break
    n_purged = int((~keep_mask).sum())
    mg_tr = mg_tr_cand[keep_mask].reset_index(drop=True)
    print(f"MGnify train sample: {len(mg_tr):,} clean sequences ({n_purged} purged for 8-mer overlap with MegaScale val/test).")
    print(f"MGnify val: {len(mg_va):,}, MGnify test: {len(mg_te):,}")

    # Load ESM-2 650M encoder
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    esm_model = EsmModel.from_pretrained(
        "facebook/esm2_t33_650M_UR50D", local_files_only=True, torch_dtype=torch.float16
    ).cuda().eval()

    # Embed MGnify train / val / test
    E_tr = embed_sequences_esm2(mg_tr["aa_seq"].astype(str).tolist(), tok, esm_model, batch_size=256, label="MGnify_train")
    E_va = embed_sequences_esm2(mg_va["aa_seq"].astype(str).tolist(), tok, esm_model, batch_size=256, label="MGnify_val")
    E_te = embed_sequences_esm2(mg_te["aa_seq"].astype(str).tolist(), tok, esm_model, batch_size=256, label="MGnify_test")

    X_tr = np.hstack([E_tr, seq_comp_features(mg_tr["aa_seq"].astype(str).tolist())])
    X_va = np.hstack([E_va, seq_comp_features(mg_va["aa_seq"].astype(str).tolist())])
    X_te = np.hstack([E_te, seq_comp_features(mg_te["aa_seq"].astype(str).tolist())])
    y_tr = mg_tr["deltaG"].values.astype(np.float64)
    y_va = mg_va["deltaG"].values.astype(np.float64)
    y_te = mg_te["deltaG"].values.astype(np.float64)

    # Standardize strictly on MGnify train
    mu_x = X_tr.mean(axis=0)
    sd_x = np.maximum(X_tr.std(axis=0), 1e-6)
    Z_tr = ((X_tr - mu_x) / sd_x).astype(np.float32)
    Z_va = ((X_va - mu_x) / sd_x).astype(np.float32)
    Z_te = ((X_te - mu_x) / sd_x).astype(np.float32)

    # 1. Closed-form Ridge on MGnify dG (alpha tuned on MGnify val)
    t_fit0 = time.perf_counter()
    d = Z_tr.shape[1]
    Z_tr64 = Z_tr.astype(np.float64)
    ZtZ = Z_tr64.T @ Z_tr64
    Zty = Z_tr64.T @ (y_tr - y_tr.mean())
    best_a, best_va_mse, w_ridge = 100.0, float("inf"), np.zeros(d)
    for alpha in (10.0, 50.0, 200.0, 1000.0, 5000.0):
        w = np.linalg.solve(ZtZ + alpha * np.eye(d), Zty)
        p_va = y_tr.mean() + Z_va.astype(np.float64) @ w
        mse = float(np.mean((y_va - p_va) ** 2))
        if mse < best_va_mse:
            best_va_mse, best_a, w_ridge = mse, alpha, w
    b_ridge = float(y_tr.mean())
    pred_te_ridge = b_ridge + Z_te.astype(np.float64) @ w_ridge
    print(f"MGnify Ridge (alpha={best_a}): val RMSE={np.sqrt(best_va_mse):.4f}, test MAE={np.mean(np.abs(y_te - pred_te_ridge)):.4f}, test R2={1 - np.mean((y_te - pred_te_ridge)**2)/np.var(y_te):.4f}, rho={spearmanr(y_te, pred_te_ridge).statistic:.4f}")

    # 2. 3-seed PyTorch MLP Ensemble on MGnify dG (selected on MGnify val)
    dev = torch.device("cuda")
    tZ_tr = torch.from_numpy(Z_tr).to(dev)
    ty_tr = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    tZ_va = torch.from_numpy(Z_va).to(dev)
    tZ_te = torch.from_numpy(Z_te).to(dev)

    mlp_models: List[DeltaGMLP] = []
    va_preds_mlp = []
    te_preds_mlp = []
    for s_idx in range(3):
        torch.manual_seed(100 + s_idx)
        net = DeltaGMLP(d, h=256).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        best_v = float("inf")
        best_sd = None
        for ep in range(20):
            net.train()
            perm = torch.randperm(len(tZ_tr), device=dev)
            for st in range(0, len(tZ_tr), 512):
                idx = perm[st : st + 512]
                opt.zero_grad(set_to_none=True)
                pred = net(tZ_tr[idx])
                loss = nn.functional.mse_loss(pred, ty_tr[idx])
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                pv = net(tZ_va).cpu().numpy()
                vmse = float(np.mean((y_va - pv) ** 2))
            if vmse < best_v:
                best_v = vmse
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        assert best_sd is not None
        net.load_state_dict(best_sd)
        net.eval()
        mlp_models.append(net)
        with torch.no_grad():
            va_preds_mlp.append(net(tZ_va).cpu().numpy().astype(np.float64))
            te_preds_mlp.append(net(tZ_te).cpu().numpy().astype(np.float64))

    train_secs = time.perf_counter() - t_fit0
    pred_va_mlp = np.mean(va_preds_mlp, axis=0)
    pred_te_mlp = np.mean(te_preds_mlp, axis=0)
    # Ensemble 0.35 Ridge + 0.65 MLP (or pure MLP if better on MGnify val)
    best_w, best_v_ens = 1.0, float("inf")
    pred_va_ridge = b_ridge + Z_va.astype(np.float64) @ w_ridge
    for wm in np.linspace(0.0, 1.0, 21):
        pv = wm * pred_va_mlp + (1.0 - wm) * pred_va_ridge
        vm = float(np.mean((y_va - pv) ** 2))
        if vm < best_v_ens:
            best_v_ens, best_w = vm, float(wm)

    pred_te_dg = best_w * pred_te_mlp + (1.0 - best_w) * pred_te_ridge
    sig_te_dg = np.std(te_preds_mlp, axis=0) + 0.5 * float(np.sqrt(best_v_ens))

    mg_test_metrics = {
        "n_test": int(len(y_te)),
        "mae_kcal": round(float(np.mean(np.abs(y_te - pred_te_dg))), 4),
        "rmse_kcal": round(float(np.sqrt(np.mean((y_te - pred_te_dg) ** 2))), 4),
        "r2": round(float(1.0 - np.mean((y_te - pred_te_dg) ** 2) / np.var(y_te)), 4),
        "spearman": round(float(spearmanr(y_te, pred_te_dg).statistic), 4),
        "cat_rate_gt2": round(float(np.mean(np.abs(y_te - pred_te_dg) > 2.0)), 4),
        "ridge_weight": round(1.0 - best_w, 3),
        "mlp_weight": round(best_w, 3),
        "train_seconds": round(train_secs, 2),
    }
    print("\nMGnify Absolute dG Test Metrics:", json.dumps(mg_test_metrics, indent=2))

    def predict_dg_from_embs(embs: np.ndarray, seqs: List[str]) -> np.ndarray:
        Xf = np.hstack([embs, seq_comp_features(seqs)])
        Zf = ((Xf - mu_x) / sd_x).astype(np.float32)
        p_r = b_ridge + Zf.astype(np.float64) @ w_ridge
        p_m = np.zeros(len(Zf), dtype=np.float64)
        with torch.no_grad():
            for net in mlp_models:
                chunks = []
                for st in range(0, len(Zf), 4096):
                    chunks.append(net(torch.from_numpy(Zf[st : st + 4096]).to(dev)).cpu().numpy().astype(np.float64))
                p_m += np.concatenate(chunks) / len(mlp_models)
        return best_w * p_m + (1.0 - best_w) * p_r

    # 3. Transfer to MegaScale: predict WT dG + Mutant dG on val_screen, val_confirm, test_locked!
    #    (Gives BOTH absolute dG evaluation on MegaScale AND exact finite-diff ddG = dG_mut - dG_wt!)
    wt_names_all = sorted(wt_meta.keys())
    wt_seqs_all = [str(wt_meta[w]["wt_seq"]) for w in wt_names_all]
    E_wt_ms = embed_sequences_esm2(wt_seqs_all, tok, esm_model, batch_size=128, label="MegaScale_WTs")
    dG_wt_pred = {w: float(v) for w, v in zip(wt_names_all, predict_dg_from_embs(E_wt_ms, wt_seqs_all))}

    # Predict mutant dG for ALL eval splits (val_screen, val_confirm, test_locked = 129,528 seqs -> ~65s on RTX 3060!)
    # We also do a 20k train subset? Wait: H-ASA Tier 2B ParallelEKIScoutWorker only needs predictions on
    # val_screen, val_confirm, and test_locked (ZERO training labels from MegaScale!)!
    eval_mask = ms_df["strict_split"].isin(["val_screen", "val_confirm", "test_locked"]).values
    eval_idx = np.flatnonzero(eval_mask)
    eval_seqs = ms_df["aa_seq"].values[eval_idx].astype(str).tolist()
    t_inf0 = time.perf_counter()
    E_mut_eval = embed_sequences_esm2(eval_seqs, tok, esm_model, batch_size=256, label="MegaScale_eval_muts")
    dG_mut_pred_eval = predict_dg_from_embs(E_mut_eval, eval_seqs)
    infer_secs = time.perf_counter() - t_inf0

    dG_wt_vec_eval = np.array([dG_wt_pred[w] for w in ms_df["WT_name"].values[eval_idx]], dtype=np.float64)
    ddG_mgnify_eval = dG_mut_pred_eval - dG_wt_vec_eval

    # Store full-length array (NaN on train, exact predictions on val_screen / val_confirm / test_locked)
    full_mgnify_dG = np.full(len(ms_df), np.nan, dtype=np.float32)
    full_mgnify_ddG = np.full(len(ms_df), np.nan, dtype=np.float32)
    full_mgnify_dG[eval_idx] = dG_mut_pred_eval.astype(np.float32)
    full_mgnify_ddG[eval_idx] = ddG_mgnify_eval.astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "mgnify_transfer_preds.npz",
        mgnify_dG_pred=full_mgnify_dG,
        mgnify_ddG_pred=full_mgnify_ddG,
        wt_names=np.array(wt_names_all),
        wt_dG_pred=np.array([dG_wt_pred[w] for w in wt_names_all], dtype=np.float32),
    )

    # Evaluate zero-shot MegaScale test_locked: Absolute dG vs Single-Mutation ddG!
    m_te = (ms_df["strict_split"] == "test_locked").values
    y_dG_te = ms_df["dG_ML"].values[m_te].astype(np.float64)
    y_ddG_te = ms_df["ddG_ML"].values[m_te].astype(np.float64)
    p_dG_te = full_mgnify_dG[m_te].astype(np.float64)
    p_ddG_te = full_mgnify_ddG[m_te].astype(np.float64)

    # WT-level absolute dG on 50 test_locked proteins (true WT dG = median(dG_ML - ddG_ML) per WT)
    te_df = ms_df[m_te].copy()
    te_df["wt_dG_true"] = te_df["dG_ML"] - te_df["ddG_ML"]
    wt_true_dG = te_df.groupby("WT_name")["wt_dG_true"].median()
    wt_pred_dG_s = pd.Series({w: dG_wt_pred[w] for w in wt_true_dG.index})

    ms_dg_eval = {
        "wt_level_50_proteins": {
            "n_proteins": int(len(wt_true_dG)),
            "mae_kcal": round(float(np.mean(np.abs(wt_true_dG.values - wt_pred_dG_s.values))), 4),
            "rmse_kcal": round(float(np.sqrt(np.mean((wt_true_dG.values - wt_pred_dG_s.values) ** 2))), 4),
            "r2": round(float(1.0 - np.mean((wt_true_dG.values - wt_pred_dG_s.values) ** 2) / np.var(wt_true_dG.values)), 4),
            "spearman": round(float(spearmanr(wt_true_dG.values, wt_pred_dG_s.values).statistic), 4),
        },
        "pooled_mutant_dG": {
            "n_mutants": int(len(y_dG_te)),
            "mae_kcal": round(float(np.mean(np.abs(y_dG_te - p_dG_te))), 4),
            "rmse_kcal": round(float(np.sqrt(np.mean((y_dG_te - p_dG_te) ** 2))), 4),
            "r2": round(float(1.0 - np.mean((y_dG_te - p_dG_te) ** 2) / np.var(y_dG_te)), 4),
            "spearman": round(float(spearmanr(y_dG_te, p_dG_te).statistic), 4),
        },
        "zero_shot_ddG_finite_diff": full_ddg_evaluation(
            "MGnify_dG_FiniteDiff_ZeroShot",
            y_ddG_te,
            p_ddG_te,
            ms_df["WT_name"].values[m_te],
            ms_df["superfamily_id"].values[m_te],
            wt_self_preds=np.zeros(len(y_ddG_te)),  # Exact dG(wt) - dG(wt) = 0
            pred_forward=p_ddG_te,
            pred_reverse=-p_ddG_te,                 # Exact dG(wt) - dG(mut) = -(dG(mut) - dG(wt))
            train_seconds=train_secs,
            infer_seconds=infer_secs,
        ),
    }

    report = {
        "mgnify_train_n": int(len(mg_tr)),
        "mgnify_purged_8mer_overlap": n_purged,
        "mgnify_absolute_dG_test": mg_test_metrics,
        "megascale_test_locked_transfer": ms_dg_eval,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_DIR / "step3_mgnify_dg_vs_ddg.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== Step 3 Summary: MGnify dG vs MegaScale dG & ddG ===")
    print("MGnify test dG:", mg_test_metrics)
    print("MegaScale WT dG (50 unseen proteins):", ms_dg_eval["wt_level_50_proteins"])
    print("MegaScale mutant dG (pooled):", ms_dg_eval["pooled_mutant_dG"])
    ddg_r = ms_dg_eval["zero_shot_ddG_finite_diff"]
    print(f"MegaScale ddG (dG_mut - dG_wt zero-shot): per-prot MAE={ddg_r['per_protein_mae_mean']}, per-prot rho={ddg_r['per_protein_spearman_mean']}, pooled R2={ddg_r['pooled_r2']}")


if __name__ == "__main__":
    main()
