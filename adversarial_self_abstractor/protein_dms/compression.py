"""General Optimally Compressing Self-Abstraction Primitives for Protein DMS (GENERAL_LEARNING_PRINCIPLE.md).

Implements the four core expansions empirically on real Protein DMS data:
  1. Explicit Two-Part MDL Bit-Cost J(M) = L(M) + L(D | M) + Mandatory Downward Compression/Refactoring Pass (§2.1, §2.5).
  2. Full Probabilistic Compression via Heteroscedastic Strictly Proper NLL (bits/sample) & Z-calibration (§2.3).
  3. Replicate Noise-Floor Calibration + Escalated Feature-Conditioned Residual Adversary r_BB_esc (§2.2).
  4. Exact Submodular Batch Expected Information Gain (Laplace Log-Det Batch EIG + Model-Ensemble MI) (§2.7).

All methods are established prior art (Rissanen 1978, Dawid 1984, Gneiting & Raftery 2007, Lindley 1956,
Houlsby et al. 2011, Kirsch et al. 2019) applied to test whether expanding adversarial self-abstraction yields
measurably better compression, calibration, adversary-blindness recovery, and experimental efficiency.
"""
from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models_e2e import pearson_r
from .encoding import AA_PROPS, N_AA, encode_aa_delta_indices, encode_aa_indices
from .models_e2e import predict_protein_nn


# --------------------------------------------------------------------------- §2.3 Heteroscedastic Strictly Proper NLL

class HeteroscedasticCalibrator:
    """3-parameter calibrated predictive variance: log(sigma^2(x)) = s0 + s1 * w_dyn(x) + s2 * log1p(unc(x)).

    Fit strictly on VALIDATION residuals by minimizing exact Gaussian NLL (bits/sample).
    Captures real DMS heteroscedasticity (flat dead floor vs steep transition vs sparse mutants).
    """
    def __init__(self):
        self.params = np.array([-2.5, 0.0, 0.0], dtype=np.float64)

    @staticmethod
    def _features(p_hat: np.ndarray, unc: np.ndarray | None) -> np.ndarray:
        w_dyn = 4.0 * p_hat * (1.0 - p_hat)
        u = np.log1p(np.maximum(unc, 0.0)) if unc is not None else np.zeros_like(p_hat)
        return np.stack([np.ones_like(p_hat), w_dyn, u], axis=1)

    def fit(self, y_va: np.ndarray, mu_va: np.ndarray, p_hat_va: np.ndarray, unc_va: np.ndarray | None = None):
        r2 = (np.asarray(y_va, dtype=np.float64) - np.asarray(mu_va, dtype=np.float64)) ** 2
        X = torch.from_numpy(self._features(p_hat_va, unc_va)).float()
        r2_t = torch.from_numpy(r2).float()
        theta = nn.Parameter(torch.tensor([float(np.log(max(np.mean(r2), 1e-5))), 0.0, 0.0]))
        opt = torch.optim.Adam([theta], lr=0.05)
        for _ in range(300):
            lv = (X @ theta).clamp(-9.0, 3.0)
            nll = 0.5 * (lv + r2_t * torch.exp(-lv)).mean() + 1e-3 * (theta[1:] ** 2).sum()
            opt.zero_grad()
            nll.backward()
            opt.step()
        self.params = theta.detach().cpu().numpy().astype(np.float64)
        return self

    def predict_var(self, p_hat: np.ndarray, unc: np.ndarray | None = None) -> np.ndarray:
        X = self._features(p_hat, unc)
        lv = np.clip(X @ self.params, -9.0, 3.0)
        return np.exp(lv)


def estimate_p_hat(model, mu: np.ndarray) -> np.ndarray:
    """Map biophysical prediction mu to normalized activity p_hat in [0.02, 0.98]."""
    if hasattr(model, "y_min") and hasattr(model, "log_amp"):
        y_lo = float(model.y_min.detach().cpu().item())
        amp = float(np.exp(model.log_amp.detach().cpu().item()))
        return np.clip((mu - y_lo) / max(amp, 1e-6), 0.02, 0.98)
    lo, hi = float(np.percentile(mu, 5)), float(np.percentile(mu, 95))
    return np.clip((mu - lo) / max(hi - lo, 1e-6), 0.02, 0.98)


def evaluate_probabilistic_nll(y: np.ndarray, mu: np.ndarray, var_pred: np.ndarray) -> dict:
    """Strictly proper Gaussian NLL in bits/sample + homoscedastic NLL + Z-score calibration."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    v = np.maximum(np.asarray(var_pred, dtype=np.float64), 1e-6)
    err2 = (y - mu) ** 2
    nll_nats = 0.5 * (np.log(2.0 * np.pi * v) + err2 / v)
    nll_bits = float(np.mean(nll_nats) / math.log(2.0))

    mse = max(float(np.mean(err2)), 1e-8)
    homo_bits = float(0.5 * math.log(2.0 * math.pi * math.e * mse) / math.log(2.0))
    z = (y - mu) / np.sqrt(v)
    return {
        "nll_bits_per_sample": round(nll_bits, 4),
        "homo_nll_bits_per_sample": round(homo_bits, 4),
        "total_data_bits": round(nll_bits * len(y), 1),
        "z_within_1sd": round(float(np.mean(np.abs(z) <= 1.0)), 4),
        "z_within_2sd": round(float(np.mean(np.abs(z) <= 2.0)), 4),
        "mse": round(mse, 5),
    }


# --------------------------------------------------------------------------- §2.1 Explicit Two-Part MDL Bit-Cost & Downward Compression

def _log2_comb(n: int, k: int) -> float:
    if k <= 0 or k >= n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def count_model_mdl_bits(model, n_train: int, zero_tol: float = 1e-3) -> dict:
    """Explicit two-part model code length L(M) in bits: structure + Rissanen (k_eff/2) log2(N).

    Accounts for:
      - Scalar thermodynamics params (y_min, log_amp, dg_f_wt, dg_b_wt)
      - Active physical-property weights w_phys (L x 5) and sparse non-zero residue deviations delta_i(a)
      - Sparse index code log2 C(L*(L-1)/2, P_active) for active pairwise couplings + non-zero M / (U, V) entries
    """
    L = int(getattr(model, "L", 56))
    half_logN = 0.5 * math.log2(max(n_train, 2))
    k_scalar = 4 if getattr(model, "three_state", False) or hasattr(model, "dg_b_wt") and model.dg_b_wt is not None else 3

    k_phys = 0
    k_delta = 0
    struct_bits = 0.0

    for attr in ("ddg", "ddg_f", "ddg_b"):
        tbl = getattr(model, attr, None)
        if tbl is None:
            continue
        if hasattr(tbl, "w_phys") and hasattr(tbl, "delta"):
            wp = tbl.w_phys.detach().cpu().numpy()
            dl = tbl.delta.detach().cpu().numpy()
            kp = int(np.sum(np.abs(wp) > zero_tol))
            kd = int(np.sum(np.abs(dl) > zero_tol))
            k_phys += kp
            k_delta += kd
            struct_bits += _log2_comb(L * 19, min(kd, L * 19))
        elif isinstance(tbl, nn.Parameter):
            arr = tbl.detach().cpu().numpy()
            kd = int(np.sum(np.abs(arr) > zero_tol))
            k_delta += kd
            struct_bits += _log2_comb(L * 19, min(kd, L * 19))

    # Support flat CrossHomologBiophysModel / HomologCalibratedBiophysModel where w_phys, delta live directly on model
    if k_phys == 0 and k_delta == 0 and hasattr(model, "w_phys") and hasattr(model, "delta"):
        wp = model.w_phys.detach().cpu().numpy()
        dl = model.delta.detach().cpu().numpy()
        kp = int(np.sum(np.abs(wp) > zero_tol))
        kd = int(np.sum(np.abs(dl) > zero_tol))
        k_phys += kp
        k_delta += kd
        struct_bits += _log2_comb(L * 19, min(kd, L * 19))
        if hasattr(model, "w_bg"):
            k_phys += int(np.sum(np.abs(model.w_bg.detach().cpu().numpy()) > zero_tol))

    # Pairwise couplings
    k_pair_params = 0
    n_active_pairs = 0
    n_phys_only_pairs = 0
    ptbl = getattr(model, "pair_tbl", None)
    if ptbl is not None and getattr(ptbl, "M", None) is not None and len(ptbl.pairs) > 0:
        M_np = ptbl.M.detach().cpu().numpy()
        U_np = ptbl.U.detach().cpu().numpy()
        V_np = ptbl.V.detach().cpu().numpy()
        for k_p in range(len(ptbl.pairs)):
            km = int(np.sum(np.abs(M_np[k_p]) > zero_tol))
            kuv = int(np.sum(np.abs(U_np[k_p]) > zero_tol)) + int(np.sum(np.abs(V_np[k_p]) > zero_tol))
            if km + kuv > 0:
                n_active_pairs += 1
                if kuv == 0:
                    n_phys_only_pairs += 1
                k_pair_params += km + kuv
        struct_bits += _log2_comb(L * (L - 1) // 2, n_active_pairs) + n_active_pairs * 1.0  # 1 bit/pair: phys-only vs full

    k_eff = k_scalar + k_phys + k_delta + k_pair_params
    param_bits = k_eff * half_logN
    model_bits = struct_bits + param_bits
    return {
        "k_eff": int(k_eff),
        "k_phys": int(k_phys),
        "k_delta": int(k_delta),
        "k_pair_params": int(k_pair_params),
        "n_active_pairs": int(n_active_pairs),
        "n_phys_only_pairs": int(n_phys_only_pairs),
        "struct_bits": round(struct_bits, 1),
        "param_bits": round(param_bits, 1),
        "model_bits": round(model_bits, 1),
    }


def total_mdl_score(model, tr_seqs, tr_y, va_seqs, va_y, zero_tol: float = 1e-3) -> dict:
    """Compute explicit Two-Part MDL J(M) = L(M) + L(D_train | M) AND held-out validation NLL bits."""
    mu_tr = model.predict(tr_seqs)
    mu_va = model.predict(va_seqs)
    p_tr = estimate_p_hat(model, mu_tr)
    p_va = estimate_p_hat(model, mu_va)
    unc_tr = model.sequence_uncertainty(tr_seqs) if hasattr(model, "sequence_uncertainty") else None
    unc_va = model.sequence_uncertainty(va_seqs) if hasattr(model, "sequence_uncertainty") else None

    cal = HeteroscedasticCalibrator().fit(va_y, mu_va, p_va, unc_va)
    tr_prob = evaluate_probabilistic_nll(tr_y, mu_tr, cal.predict_var(p_tr, unc_tr))
    va_prob = evaluate_probabilistic_nll(va_y, mu_va, cal.predict_var(p_va, unc_va))
    mdl_m = count_model_mdl_bits(model, n_train=len(tr_seqs), zero_tol=zero_tol)
    # Two-part MDL on training data (Rissanen) + prequential/held-out validation code length
    total_mdl_bits = mdl_m["model_bits"] + tr_prob["total_data_bits"]
    # Combined validation-aware MDL proxy (model bits scaled to val size + val NLL bits)
    val_mdl_bits = mdl_m["model_bits"] * (len(va_seqs) / max(len(tr_seqs), 1)) + va_prob["total_data_bits"]
    return {
        **mdl_m,
        "train_nll_bits": tr_prob["nll_bits_per_sample"],
        "train_data_bits": tr_prob["total_data_bits"],
        "total_mdl_bits": round(total_mdl_bits, 1),
        "val_nll_bits": va_prob["nll_bits_per_sample"],
        "val_mse": va_prob["mse"],
        "val_mdl_bits": round(val_mdl_bits, 1),
        "calibrator": cal,
    }


def compress_and_refactor_dms_model(
    model,
    tr_seqs,
    tr_y,
    va_seqs,
    va_y,
    fine_tune_epochs: int = 120,
    lr: float = 0.015,
    seed: int = 0,
):
    """Mandatory Downward Compression / Refactoring Pass (§2.1 & §2.5 of GENERAL_LEARNING_PRINCIPLE.md).

    Given an expanded biophysical model (e.g., H5 with 8-12 pairs), systematically tests:
      1. Pairwise Refactoring: for each pair, test (a) keeping full M + (U, V) [105 params],
         (b) compressing to pure 5x5 AA-physics bilinear M only [25 params, zeroing U & V],
         or (c) pruning the pair completely [0 params], keeping whichever lowers total MDL bits
         without hurting validation MSE (> +0.0005).
      2. Sparse Residue-Residual & Binding-Site Pruning: test hard-pruning small |delta_i(a)|
         and weak ddg_b sites where universal AA-physics w_i already explains site i, followed
         by masked fine-tuning of surviving active parameters only!
    """
    dev = model.wt_idx.device
    best_model = copy.deepcopy(model).to(dev)
    base_info = total_mdl_score(best_model, tr_seqs, tr_y, va_seqs, va_y)
    best_mdl = base_info["total_mdl_bits"]
    best_val_mse = base_info["val_mse"]
    actions = []

    # Step 1: Pairwise Refactoring (Full -> AA-Physics Bilinear Only -> Pruned)
    ptbl = getattr(best_model, "pair_tbl", None)
    if ptbl is not None and getattr(ptbl, "M", None) is not None and len(ptbl.pairs) > 0:
        for k_p, pair in enumerate(ptbl.pairs):
            # Try A: compress pair to pure 5x5 AA-physics bilinear (zero U, V -> saves 80 params!)
            cand_phys = copy.deepcopy(best_model).to(dev)
            with torch.no_grad():
                cand_phys.pair_tbl.U[k_p].zero_()
                cand_phys.pair_tbl.V[k_p].zero_()
            info_phys = total_mdl_score(cand_phys, tr_seqs, tr_y, va_seqs, va_y)

            # Try B: prune pair completely (zero M, U, V -> saves 105 params!)
            cand_zero = copy.deepcopy(best_model).to(dev)
            with torch.no_grad():
                cand_zero.pair_tbl.M[k_p].zero_()
                cand_zero.pair_tbl.U[k_p].zero_()
                cand_zero.pair_tbl.V[k_p].zero_()
            info_zero = total_mdl_score(cand_zero, tr_seqs, tr_y, va_seqs, va_y)

            # Pick shortest valid representation that drops MDL AND preserves validation MSE within tolerance
            val_tol = best_val_mse + 0.0004
            chosen = None
            if info_zero["val_mse"] <= val_tol and info_zero["total_mdl_bits"] < best_mdl:
                chosen = ("prune_pair", cand_zero, info_zero)
            if info_phys["val_mse"] <= val_tol and info_phys["total_mdl_bits"] < (chosen[2]["total_mdl_bits"] if chosen else best_mdl):
                chosen = ("factor_pair_to_5x5_phys", cand_phys, info_phys)

            if chosen is not None:
                act_name, best_model, c_info = chosen
                actions.append({
                    "action": act_name,
                    "pair": list(pair),
                    "mdl_before": round(best_mdl, 1),
                    "mdl_after": round(c_info["total_mdl_bits"], 1),
                    "val_mse_after": c_info["val_mse"],
                })
                best_mdl = c_info["total_mdl_bits"]
                best_val_mse = min(best_val_mse, c_info["val_mse"])

    # Step 2: Sparse Residue-Deviation Pruning (where w_phys already explains site i!)
    best_pruned = copy.deepcopy(best_model).to(dev)
    best_p_info = total_mdl_score(best_pruned, tr_seqs, tr_y, va_seqs, va_y)
    best_tau = 0.0
    for tau in (0.08, 0.15, 0.25, 0.35, 0.50):
        cand = copy.deepcopy(best_model).to(dev)
        with torch.no_grad():
            for attr in ("ddg", "ddg_f", "ddg_b"):
                tbl = getattr(cand, attr, None)
                if tbl is not None and hasattr(tbl, "delta"):
                    mask = tbl.delta.abs() >= tau
                    tbl.delta.mul_(mask.float())
            if getattr(cand, "ddg_b", None) is not None:
                # Prune entire non-binding sites whose RMS |ddg_b| < tau * 0.6
                tb = cand.ddg_b.table()
                site_rms = torch.sqrt((tb ** 2).mean(dim=1))
                keep_site = (site_rms >= tau * 0.6).float().unsqueeze(1)
                cand.ddg_b.w_phys.mul_(keep_site)
                cand.ddg_b.delta.mul_(keep_site)
        c_info = total_mdl_score(cand, tr_seqs, tr_y, va_seqs, va_y)
        # Accept pruning if total MDL drops AND validation MSE does not degrade by > 0.0008
        if c_info["total_mdl_bits"] < best_p_info["total_mdl_bits"] and c_info["val_mse"] <= base_info["val_mse"] + 0.0008:
            best_pruned = cand
            best_p_info = c_info
            best_tau = tau

    if best_tau > 0.0:
        # Masked fine-tune ONLY surviving non-zero weights so pruned zeros stay exact 0!
        masks = {name: (p.detach().abs() > 1e-6).float() for name, p in best_pruned.named_parameters()}
        x_tr = torch.from_numpy(encode_aa_indices(tr_seqs)).long().to(dev)
        y_tr_t = torch.from_numpy(np.asarray(tr_y, dtype=np.float32)).to(dev)
        x_va = torch.from_numpy(encode_aa_indices(va_seqs)).long().to(dev)
        y_va_t = torch.from_numpy(np.asarray(va_y, dtype=np.float32)).to(dev)
        opt = torch.optim.Adam(best_pruned.parameters(), lr=lr)
        best_ft_v = float("inf")
        best_ft_st = None
        for ep in range(fine_tune_epochs):
            best_pruned.train()
            loss = F.mse_loss(best_pruned.forward_idx(x_tr), y_tr_t) + best_pruned.reg_loss()
            opt.zero_grad()
            loss.backward()
            for name, p in best_pruned.named_parameters():
                if p.grad is not None and name in masks:
                    p.grad.mul_(masks[name])
            opt.step()
            with torch.no_grad():
                for name, p in best_pruned.named_parameters():
                    if name in masks:
                        p.mul_(masks[name])
            if ep % 5 == 0 or ep == fine_tune_epochs - 1:
                best_pruned.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(best_pruned.forward_idx(x_va), y_va_t).item())
                if vl < best_ft_v:
                    best_ft_v = vl
                    best_ft_st = {k: v.detach().cpu().clone() for k, v in best_pruned.state_dict().items()}
        best_pruned.load_state_dict({k: v.to(dev) for k, v in best_ft_st.items()})
        best_pruned.eval()
        ft_info = total_mdl_score(best_pruned, tr_seqs, tr_y, va_seqs, va_y)
        actions.append({
            "action": f"prune_deltas_tau={best_tau}",
            "k_eff_before": base_info["k_eff"],
            "k_eff_after": ft_info["k_eff"],
            "mdl_before": base_info["total_mdl_bits"],
            "mdl_after": ft_info["total_mdl_bits"],
            "val_mse_after": ft_info["val_mse"],
        })
        best_model = best_pruned
        final_info = ft_info
    else:
        final_info = total_mdl_score(best_model, tr_seqs, tr_y, va_seqs, va_y)

    return best_model, {
        "before_compression": {k: v for k, v in base_info.items() if k != "calibrator"},
        "after_compression": {k: v for k, v in final_info.items() if k != "calibrator"},
        "bits_saved": round(base_info["total_mdl_bits"] - final_info["total_mdl_bits"], 1),
        "param_compression_ratio": round(base_info["k_eff"] / max(final_info["k_eff"], 1), 2),
        "actions": actions,
    }, final_info["calibrator"]


# --------------------------------------------------------------------------- §2.2 Escalated Feature-Conditioned Adversary (r_BB_esc)

def train_escalated_residual_adversary(
    feat_tr: np.ndarray,
    res_tr: np.ndarray,
    feat_va: np.ndarray,
    res_va: np.ndarray,
    feat_te: np.ndarray,
    res_te: np.ndarray,
    y_te: np.ndarray,
    noise_floor_mse: float | None = None,
    seed: int = 0,
    device=None,
) -> dict:
    """Escalated Feature-Conditioned Adversary r_BB_esc (§2.2):
    Conditions a structurally diverse Residual MLP directly on f_bio's extracted latents + 3D structural
    features (burial, contact number, WT/mut AA physics) to break sequence-only r_BB blindness walls!
    Also checks remaining error against the empirical replicate noise floor sigma^2_noise.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Standardize features strictly on train split (zero leakage!)
    mu = feat_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(feat_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr = torch.from_numpy(((feat_tr - mu) / sd).astype(np.float32))
    X_va = torch.from_numpy(((feat_va - mu) / sd).astype(np.float32))
    X_te = torch.from_numpy(((feat_te - mu) / sd).astype(np.float32))
    y_tr_t = torch.from_numpy(res_tr.astype(np.float32))

    d_in = feat_tr.shape[1]
    net = nn.Sequential(
        nn.Linear(d_in, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, 1),
    ).to(dev)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    rng = np.random.default_rng(seed)

    def _p(X_arr):
        net.eval()
        with torch.no_grad():
            return net(X_arr.to(dev)).squeeze(-1).cpu().numpy().astype(np.float64)

    best_v = float(np.mean((_p(X_va) - res_va) ** 2))
    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    for _ in range(35):
        net.train()
        perm = rng.permutation(len(X_tr))
        for a in range(0, len(X_tr), 256):
            idx = perm[a : a + 256]
            loss = F.mse_loss(net(X_tr[idx].to(dev)).squeeze(-1), y_tr_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        vm = float(np.mean((_p(X_va) - res_va) ** 2))
        if vm < best_v:
            best_v = vm
            best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    te_pred = _p(X_te)

    bio_mse = float(np.mean(res_te ** 2))
    joint_mse = float(np.mean((res_te - te_pred) ** 2))
    tot_var = float(np.var(y_te))
    res_r2 = 1.0 - joint_mse / max(float(np.var(res_te)), 1e-12)
    var_left = max(0.0, (bio_mse - joint_mse) / max(tot_var, 1e-12))

    out = {
        "esc_residual_test_r": round(pearson_r(res_te, te_pred), 4),
        "esc_residual_test_r2": round(res_r2, 4),
        "esc_var_fraction_remaining": round(var_left, 4),
        "bio_test_mse": round(bio_mse, 5),
        "joint_test_mse": round(joint_mse, 5),
    }
    if noise_floor_mse is not None:
        bayes_r2 = 1.0 - noise_floor_mse / max(tot_var, 1e-12)
        bio_r2 = 1.0 - bio_mse / max(tot_var, 1e-12)
        gap_above_noise = max(0.0, bio_mse - noise_floor_mse)
        out.update({
            "replicate_noise_mse": round(float(noise_floor_mse), 5),
            "bayes_r2_ceiling": round(bayes_r2, 4),
            "bio_r2": round(bio_r2, 4),
            "learnable_var_gap_above_noise": round(gap_above_noise / max(tot_var, 1e-12), 4),
            "status": (
                "ESCALATED_SIGNAL_FOUND" if var_left >= 0.005 else (
                    "ADVERSARY_BLINDNESS_OR_DOMAIN_SHIFT_WALL" if gap_above_noise > 0.02 * tot_var else "AT_NOISE_FLOOR"
                )
            ),
        })
    return out


# --------------------------------------------------------------------------- §2.7 Exact Submodular Batch EIG (Laplace Log-Det + Model MI)

def _biophys_sensitivity_basis(model, seqs, wt_seq: str, dist_matrix: np.ndarray | None = None) -> np.ndarray:
    """Compact biophysical Jacobian feature matrix G(X) = df_bio/d(energy_basis) for exact Laplace Batch EIG.

    Each row g(x) = (df/dG(x)) * phi_basis(x) AUTOMATICALLY incorporates exact chain-rule Fisher
    sensitivity df/dG = amp * p * (1 - p) — vanishing on the flat unfolded dead floor and peaking
    at the folding/binding transition! Basis covers:
      - 56 * 5 = 280 site-level physical AA delta features
      - Top 40 3D-contact pairwise physical-interaction indicators (d_ij <= 8 A)
      - Global constant & folding curvature basis
    """
    mu = model.predict(seqs)
    p_hat = estimate_p_hat(model, mu)
    amp = float(np.exp(model.log_amp.detach().cpu().item())) if hasattr(model, "log_amp") else 1.0
    fisher_slope = amp * p_hat * (1.0 - p_hat)  # exact |df/dG|!

    idx, is_mut = encode_aa_delta_indices(seqs, wt_seq)
    wt_idx = encode_aa_indices([wt_seq])[0]
    N, L = idx.shape

    # Site physical-property deltas (N, L * 5)
    dphi = AA_PROPS[idx] - AA_PROPS[wt_idx][None, :, :]  # (N, L, 5)
    g_site = (dphi * fisher_slope[:, None, None]).reshape(N, L * 5)

    # Pairwise 3D-contact indicator features for top contacts (captures pairwise coupling uncertainty!)
    if dist_matrix is not None:
        pairs = []
        for i in range(L):
            for j in range(i + 4, L):
                if dist_matrix[i, j] <= 7.5:
                    pairs.append((i, j, float(dist_matrix[i, j])))
        pairs.sort(key=lambda t: t[2])
        pairs = [(i, j) for i, j, _ in pairs[:60]]
    else:
        pairs = []

    if pairs:
        g_pair = np.zeros((N, len(pairs)), dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            both = (is_mut[:, i] & is_mut[:, j]).astype(np.float64)
            # Scale by physical delta norm so non-conservative mutations at 3D contacts carry higher information!
            mag = np.linalg.norm(dphi[:, i, :], axis=1) * np.linalg.norm(dphi[:, j, :], axis=1)
            g_pair[:, k] = fisher_slope * both * np.minimum(mag, 4.0)
        G = np.concatenate([g_site, 1.5 * g_pair, fisher_slope[:, None]], axis=1)
    else:
        G = np.concatenate([g_site, fisher_slope[:, None]], axis=1)
    return G.astype(np.float64)


def select_batch_eig_dms(
    final_bio,
    fitted_portfolio: dict,
    f_bb1,
    f_bb2,
    wt_seq: str,
    tr_seqs: list[str],
    candidate_pool: list[str],
    n_select: int = 600,
    dist_matrix: np.ndarray | None = None,
    noise_var: float = 0.04,
    prior_lambda: float = 1.0,
    device=None,
) -> dict:
    """Exact Submodular Greedy Batch Expected Information Gain (Laplace Log-Det + Model-Ensemble MI, §2.7).

    Maximizes:
      EIG(X_B) = 0.5 * log2 det(I + sigma^-2 G(X_B) Sigma_0 G(X_B)^T) + sum_{x in X_B} ModelMI(x)
    via fast rank-1 Sherman-Morrison posterior covariance updates (provably (1-1/e)-optimal for
    submodular parameter EIG; naturally includes Fisher sensitivity AND penalizes batch redundancy!).
    """
    G_tr = _biophys_sensitivity_basis(final_bio, tr_seqs, wt_seq, dist_matrix=dist_matrix)
    G_cand = _biophys_sensitivity_basis(final_bio, candidate_pool, wt_seq, dist_matrix=dist_matrix)
    D = G_tr.shape[1]

    # Posterior covariance Sigma_0 = (lambda I + sigma^-2 G_tr^T G_tr)^-1
    prec = prior_lambda * np.eye(D, dtype=np.float64) + (G_tr.T @ G_tr) / max(noise_var, 1e-5)
    Sigma = np.linalg.inv(prec)

    # Model-ensemble strong-inference MI per candidate (bits):
    # Variance across rival models {H2, H3, H5, f_BB1, f_BB2} weighted by noise_var -> 0.5*log2(1 + var_M / sigma^2)
    preds = [final_bio.predict(candidate_pool)]
    for key in ("H2_two_state_boltzmann", "H3_three_state_fold_bind"):
        if key in fitted_portfolio:
            preds.append(fitted_portfolio[key].predict(candidate_pool))
    if f_bb1 is not None:
        preds.append(predict_protein_nn(f_bb1, candidate_pool, device=device))
    if f_bb2 is not None:
        preds.append(predict_protein_nn(f_bb2, candidate_pool, device=device))
    P_mat = np.stack(preds, axis=0)  # (M, N_cand)
    # Use Fisher-modulated predictive variance across rival models (exact BALD Gaussian MI proxy in bits!)
    p_hat = estimate_p_hat(final_bio, preds[0])
    w_dyn = 4.0 * p_hat * (1.0 - p_hat)
    var_models = np.var(P_mat, axis=0) * w_dyn
    model_mi_bits = 0.5 * np.log2(1.0 + var_models / max(noise_var, 1e-5))

    # Fast greedy sequential Batch EIG with rank-1 Sherman-Morrison updates
    N_c = len(candidate_pool)
    k_sel = min(int(n_select), N_c)
    # Precompute initial quadratic forms q_i = g_i^T Sigma g_i
    SG = G_cand @ Sigma  # (N_c, D)
    q = np.sum(SG * G_cand, axis=1)  # (N_c,)

    selected_idx = []
    used = np.zeros(N_c, dtype=bool)
    total_param_eig_bits = 0.0
    total_model_mi_bits = 0.0

    for _ in range(k_sel):
        param_gain = 0.5 * np.log2(1.0 + np.maximum(q, 0.0) / max(noise_var, 1e-5))
        score = param_gain + 0.5 * model_mi_bits
        score[used] = -1e18
        best = int(np.argmax(score))
        used[best] = True
        selected_idx.append(best)
        total_param_eig_bits += float(param_gain[best])
        total_model_mi_bits += float(model_mi_bits[best])

        # Exact rank-1 Sherman-Morrison update of q for ALL remaining candidates in O(N_c * D)!
        g_b = G_cand[best]  # (D,)
        u = Sigma @ g_b     # (D,)
        denom = noise_var + float(g_b @ u)
        if denom > 1e-12:
            Sigma -= np.outer(u, u) / denom
            proj = G_cand @ u  # (N_c,)
            q = np.maximum(q - (proj ** 2) / denom, 0.0)

    # Also compute Random baseline EIG of same batch size for direct bits-of-information comparison!
    rng_cmp = np.random.default_rng(777)
    rnd_idx = rng_cmp.choice(N_c, size=k_sel, replace=False)
    G_rnd = G_cand[rnd_idx]
    _, logdet_rnd = np.linalg.slogdet(np.eye(D) + (G_rnd.T @ G_rnd) @ np.linalg.inv(prec) / max(noise_var, 1e-5))
    rnd_eig_bits = float(0.5 * logdet_rnd / math.log(2.0))

    return {
        "selected_sequences": [candidate_pool[i] for i in selected_idx],
        "selected_indices": selected_idx,
        "batch_param_eig_bits": round(total_param_eig_bits, 2),
        "batch_model_mi_bits": round(total_model_mi_bits, 2),
        "random_batch_param_eig_bits": round(rnd_eig_bits, 2),
        "eig_gain_ratio_vs_random": round(total_param_eig_bits / max(rnd_eig_bits, 1e-6), 2),
    }
