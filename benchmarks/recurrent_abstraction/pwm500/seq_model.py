"""Track 2 DNA-sequence Twin-Hasse Feedback Network (TwinHasseSeqNet) and matched baselines.

Direct sequence-level realization of the verified Track 1 winner (twin_v2_2h_hasse):
  1. Strand-tied PWM convolution with smooth max-site pooling and physical sigmoid occupancy.
  2. K=2 strictly disjoint training halves (D1, D2) synchronized by directional agreement.
  3. Exact fast 1-step IRLS Huber-robust VarPro readout + symmetric Sigma^{-1/2} whitening +
     zero-grounded self-calibrating cross-replica gate (reusing Track 1 primitives directly).
  4. Reversible two-level Matrix Hasse Cover over motif families (OOF-verified; zero extra
     inference cost, collapsing into a single linear readout head).
  5. Cross-half residual-window seeding via one vectorized F.conv1d pass (candidates from
     high-residual D1 sequences scored strictly out-of-sample on D2 against a permuted null).
  6. Uniform prior addition (at start or mid-training) via elastic tether + bounded cosine leash.

Every fitted model exposes `predict_array(x_uint8)` and `predict_dna(dna_list)` for direct
Native PWM500 v2 evaluation AND blinded Native / localhost GAME HTTP VEP evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
TRACK1_DIR = HERE.parent
PWM500_DIR = TRACK1_DIR.parent / "pwm500"
for p in (str(TRACK1_DIR), str(PWM500_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import C, L, W  # noqa: E402
from matrix_ops import (  # noqa: E402
    _fit_ridge_half,
    _fit_ridge_robust,
    _kfold_readout_with_hasse,
    _sym_inv_sqrt,
)


_DNA_LUT = np.zeros(256, dtype=np.uint8)
_DNA_LUT[ord("A")] = 0
_DNA_LUT[ord("C")] = 1
_DNA_LUT[ord("G")] = 2
_DNA_LUT[ord("T")] = 3
_DNA_LUT[ord("a")] = 0
_DNA_LUT[ord("c")] = 1
_DNA_LUT[ord("g")] = 2
_DNA_LUT[ord("t")] = 3


def dna_strings_to_uint8(seqs: list[str]) -> np.ndarray:
    """Fast vectorized conversion of equal-length DNA strings to (N, L) uint8 array."""
    if not seqs:
        return np.zeros((0, L), dtype=np.uint8)
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), len(seqs[0]))
    return _DNA_LUT[raw]


def onehot_batch(x_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(x_uint8, dtype=torch.long, device=device)
    return F.one_hot(t, num_classes=4).float().transpose(1, 2).contiguous()


def _normalize_filters_t(F_raw: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    Fc = F_raw - F_raw.mean(dim=1, keepdim=True)
    norms = torch.sqrt((Fc * Fc).sum(dim=(1, 2), keepdim=True) + eps)
    return Fc / norms


def _normalize_filters_np(F_raw: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    Fc = F_raw - F_raw.mean(axis=1, keepdims=True)
    norms = np.sqrt((Fc * Fc).sum(axis=(1, 2), keepdims=True) + eps)
    return (Fc / norms).astype(np.float32)


def _apply_filter_leash_np(
    F_cur: np.ndarray,
    F_anc: np.ndarray,
    is_prior: np.ndarray,
    min_cos: float = 0.70,
) -> np.ndarray:
    if not np.any(is_prior):
        return F_cur
    F_out = _normalize_filters_np(F_cur)
    Fp = F_out[is_prior]
    Fa = F_anc[is_prior]
    cos_v = (Fp * Fa).sum(axis=(1, 2))
    viol = cos_v < min_cos
    if np.any(viol):
        perp = Fp[viol] - Fa[viol] * cos_v[viol, None, None]
        perp = _normalize_filters_np(perp)
        sin_m = float(np.sqrt(max(0.0, 1.0 - min_cos * min_cos)))
        Fp[viol] = _normalize_filters_np(min_cos * Fa[viol] + sin_m * perp)
        F_out[is_prior] = Fp
    return F_out


class StrandTiedPWMConv(nn.Module):
    """Exact reverse-complement equivariant PWM conv with smooth max-site pooling & occupancy."""

    def __init__(
        self,
        F_init: np.ndarray,
        theta_init: np.ndarray,
        tau_init: float = 8.0,
        beta_pos: float = 12.0,
    ) -> None:
        super().__init__()
        Fn = _normalize_filters_np(F_init)
        self.filters = nn.Parameter(torch.from_numpy(Fn))
        self.theta = nn.Parameter(torch.from_numpy(theta_init.astype(np.float32).copy()))
        self.log_tau = nn.Parameter(torch.full((len(theta_init),), float(np.log(tau_init)), dtype=torch.float32))
        self.beta_pos = float(beta_pos)

    def forward(self, x_onehot: torch.Tensor) -> torch.Tensor:
        Fn = _normalize_filters_t(self.filters)
        both = torch.cat([Fn, Fn.flip((1, 2))], dim=0)
        s = F.conv1d(x_onehot, both).unflatten(1, (2, Fn.shape[0]))
        n_sites = 2 * s.shape[-1]
        s_max = (torch.logsumexp(self.beta_pos * s, dim=(1, 3)) - float(np.log(n_sites))) / self.beta_pos
        tau = torch.exp(self.log_tau.clamp(float(np.log(2.0)), float(np.log(20.0))))
        return torch.sigmoid(tau[None, :] * (s_max - self.theta[None, :]))


@dataclass
class FittedSeqModel:
    name: str
    filters: np.ndarray          # (K, 4, W) normalized centered filters
    theta: np.ndarray            # (K,) thresholds
    log_tau: np.ndarray          # (K,) log stringencies
    B: np.ndarray                # (K, C) executable readout weights
    intercept: np.ndarray        # (C,)
    pi_eff: np.ndarray           # (K,) executable permissions in [0, 1]
    beta_pos: float
    fit_seconds: float
    peak_mb: float
    device_str: str

    @torch.no_grad()
    def encode_array(self, x_uint8: np.ndarray, batch_size: int = 256, device: torch.device | None = None) -> np.ndarray:
        dev = device or torch.device(self.device_str)
        enc = StrandTiedPWMConv(self.filters, self.theta, beta_pos=self.beta_pos).to(dev)
        enc.log_tau.data.copy_(torch.from_numpy(self.log_tau.astype(np.float32)).to(dev))
        enc.eval()
        parts = []
        for i in range(0, len(x_uint8), batch_size):
            xb = onehot_batch(x_uint8[i : i + batch_size], dev)
            parts.append(enc(xb).cpu().numpy())
        return np.vstack(parts).astype(np.float64) if parts else np.zeros((0, len(self.theta)), dtype=np.float64)

    @torch.no_grad()
    def predict_array(self, x_uint8: np.ndarray, batch_size: int = 256, device: torch.device | None = None) -> np.ndarray:
        Z = self.encode_array(x_uint8, batch_size=batch_size, device=device)
        return (Z @ self.B + self.intercept[None, :]).astype(np.float64)

    def predict_dna(self, seqs: list[str], batch_size: int = 256, device: torch.device | None = None) -> np.ndarray:
        x_u8 = dna_strings_to_uint8(seqs)
        return self.predict_array(x_u8, batch_size=batch_size, device=device)


@torch.no_grad()
def _encode_numpy(
    F_np: np.ndarray,
    th_np: np.ndarray,
    log_tau_np: np.ndarray,
    x_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    beta_pos: float = 12.0,
) -> np.ndarray:
    enc = StrandTiedPWMConv(F_np, th_np, beta_pos=beta_pos).to(device)
    enc.log_tau.data.copy_(torch.from_numpy(log_tau_np.astype(np.float32)).to(device))
    enc.eval()
    parts = []
    for i in range(0, len(x_u8), batch_size):
        xb = onehot_batch(x_u8[i : i + batch_size], device)
        parts.append(enc(xb).cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def _max_shift_strand_cos(cand_f: np.ndarray, ref_f: np.ndarray) -> np.ndarray:
    """Max pairwise cosine over shifts and both strands between cand_f (Q,4,W) and ref_f (K,4,W)."""
    if ref_f.shape[0] == 0 or cand_f.shape[0] == 0:
        return np.zeros((cand_f.shape[0],), dtype=np.float32)
    a = _normalize_filters_np(cand_f)
    b = _normalize_filters_np(ref_f)
    best = np.zeros((a.shape[0],), dtype=np.float32)
    for b_dir in (b, b[:, ::-1, ::-1]):
        for shift in range(-W + 1, W):
            i, j = max(0, shift), max(0, -shift)
            wa = a[:, :, i : W - j].reshape(a.shape[0], -1)
            wb = b_dir[:, :, j : W - i].reshape(b_dir.shape[0], -1)
            s = np.abs(wa @ wb.T).max(axis=1)
            np.maximum(best, s, out=best)
    return best


@torch.no_grad()
def _seed_windows_from_cross_half_residual(
    X1: np.ndarray,
    R1: np.ndarray,
    X2: np.ndarray,
    R2: np.ndarray,
    F_active: np.ndarray,
    n_seed: int,
    device: torch.device,
    seed: int,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequence analog of Track 1 cross-replica residual excess feedback.

    1. Whiten residuals R1, R2 via Sigma^{-1/2} (Winsorized at 6x median against spikes).
    2. Extract stride-4 W-bp windows from the highest-residual sequences of D1 (filtering out
       windows overlapping F_active), scan them in ONE vectorized F.conv1d across DISJOINT D2,
       and score out-of-sample alignment with R2 against a row-permuted R2 null.
    3. Symmetrically propose from D2 -> D1.
    4. Accept only non-redundant windows exceeding 1.35 * max(permuted_null), refine each into
       a local PWM average over top hits, and return (F_new, theta_new).
    """
    if n_seed <= 0 or len(X1) < 8 or len(X2) < 8:
        return np.zeros((0, 4, W), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    rng = np.random.default_rng(seed)

    def whiten_resid(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r2 = np.sum(R * R, axis=1)
        med = float(np.median(r2)) + 1e-8
        cap = np.minimum(1.0, (6.0 * np.sqrt(med)) / np.sqrt(r2 + 1e-12))
        Rs = R * cap[:, None]
        Sigma = (Rs.T @ Rs) / len(R) + 1e-6 * np.eye(R.shape[1])
        Rw = Rs @ _sym_inv_sqrt(Sigma)
        rw2 = np.sum(Rw * Rw, axis=1)
        return Rw.astype(np.float32), rw2

    Rw1, rw2_1 = whiten_resid(R1)
    Rw2, rw2_2 = whiten_resid(R2)

    def propose_one_direction(
        X_src: np.ndarray,
        rw2_src: np.ndarray,
        X_tgt: np.ndarray,
        Rw_tgt: np.ndarray,
        perm_seed: int,
    ) -> list[tuple[float, np.ndarray, float]]:
        n_top_seq = min(12, max(4, len(X_src) // 16))
        top_idx = np.argsort(-rw2_src)[:n_top_seq]
        # Extract stride-4 W-bp one-hot windows from top high-residual sequences
        oh_src = onehot_batch(X_src[top_idx], torch.device("cpu")).numpy()  # (S, 4, L)
        wins = []
        for s_i in range(oh_src.shape[0]):
            for pos in range(0, L - W + 1, 4):
                wins.append(oh_src[s_i, :, pos : pos + W])
        U = _normalize_filters_np(np.stack(wins, axis=0))  # (Q, 4, W)
        # Drop windows overlapping already-confirmed active filters
        if F_active.shape[0] > 0:
            ov = _max_shift_strand_cos(U, F_active)
            keep = ov < 0.72
            if not np.any(keep):
                return []
            U = U[keep]
        # Cap candidate pool for fast single-pass conv1d
        if len(U) > 384:
            sub = rng.choice(len(U), size=384, replace=False)
            U = U[sub]

        # Scan candidate windows across DISJOINT target half in one batched F.conv1d
        Ut = torch.from_numpy(U).to(device)
        both = torch.cat([Ut, Ut.flip((1, 2))], dim=0)
        Q = len(U)
        scores_max = []
        for i in range(0, len(X_tgt), batch_size):
            xb = onehot_batch(X_tgt[i : i + batch_size], device)
            s = F.conv1d(xb, both).unflatten(1, (2, Q)).amax(dim=(1, 3))
            scores_max.append(s.cpu().numpy())
        S_tgt = np.vstack(scores_max).astype(np.float64)  # (n_tgt, Q)
        # Thresholded activation of candidate windows (focusing on top matches in target half)
        q85 = np.quantile(S_tgt, 0.88, axis=0, keepdims=True)
        Z_cand = np.maximum(0.0, S_tgt - q85)
        Z_c = Z_cand - Z_cand.mean(axis=0, keepdims=True)
        z_norm = np.sqrt(np.sum(Z_c * Z_c, axis=0) + 1e-8)

        # Out-of-sample alignment with target whitened residual Rw_tgt vs 3 permuted nulls
        R_c = Rw_tgt - Rw_tgt.mean(axis=0, keepdims=True)
        real_proj = (Z_c.T @ R_c) / z_norm[:, None]  # (Q, C)
        real_score = np.sum(real_proj * real_proj, axis=1) / max(1, len(X_tgt))

        null_max = 0.0
        prng = np.random.default_rng(perm_seed)
        for _ in range(20):
            Rp = R_c[prng.permutation(len(R_c))]
            np_proj = (Z_c.T @ Rp) / z_norm[:, None]
            null_max = max(null_max, float(np.max(np.sum(np_proj * np_proj, axis=1) / max(1, len(X_tgt)))))

        cutoff = max(1e-4, 1.50 * null_max)
        passed = np.where(real_score > cutoff)[0]
        if passed.size == 0:
            return []
        order = passed[np.argsort(-real_score[passed])]
        out = []
        for idx in order[: n_seed * 2]:
            # Refine window into a cleaner motif seed using top-matching threshold
            th_est = float(np.clip(q85[0, idx], 0.25, 1.25))
            out.append((float(real_score[idx]), U[idx], th_est))
        return out

    cands = propose_one_direction(X1, rw2_1, X2, Rw2, seed + 11) + propose_one_direction(
        X2, rw2_2, X1, Rw1, seed + 23
    )
    if not cands:
        return np.zeros((0, 4, W), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    cands.sort(key=lambda t: -t[0])
    chosen_f: list[np.ndarray] = []
    chosen_th: list[float] = []
    for _, f_cand, th_cand in cands:
        if chosen_f:
            ov = _max_shift_strand_cos(f_cand[None], np.stack(chosen_f, axis=0))[0]
            if ov > 0.75:
                continue
        chosen_f.append(f_cand)
        chosen_th.append(th_cand)
        if len(chosen_f) >= n_seed:
            break
    return np.stack(chosen_f, axis=0).astype(np.float32), np.array(chosen_th, dtype=np.float32)


def _local_seq_replica_varpro(
    X_u8: np.ndarray,
    Y: np.ndarray,
    F_init: np.ndarray,
    th_init: np.ndarray,
    log_tau_init: np.ndarray,
    F_anchor: np.ndarray,
    is_prior: np.ndarray,
    B_init: np.ndarray,
    int_init: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    prior_tether: float,
    prior_min_cos: float,
    beta_pos: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run local Adam steps on one strictly disjoint sequence half with fixed fast VarPro head B."""
    enc = StrandTiedPWMConv(F_init, th_init, beta_pos=beta_pos).to(device)
    enc.log_tau.data.copy_(torch.from_numpy(log_tau_init.astype(np.float32)).to(device))
    B_t = torch.from_numpy(B_init.astype(np.float32)).to(device)
    int_t = torch.from_numpy(int_init.astype(np.float32)).to(device)
    F_anc_t = torch.from_numpy(F_anchor.astype(np.float32)).to(device)
    prior_t = torch.from_numpy(is_prior).to(device)

    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    n = len(X_u8)

    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = onehot_batch(X_u8[idx], device)
            yb = torch.from_numpy(Y[idx].astype(np.float32)).to(device)
            z = enc(xb)
            pred = z @ B_t + int_t[None, :]
            err = pred - yb
            # Huber-winsorized per-sequence loss (protects against spikes cleanly)
            e2 = (err * err).sum(dim=1)
            med = torch.median(e2).detach() + 1e-6
            w = torch.clamp(torch.sqrt(64.0 * med / (e2.detach() + 1e-8)), max=1.0)
            loss = (w[:, None] * (err * err)).mean()
            if prior_tether > 0.0 and torch.any(prior_t):
                Fn = _normalize_filters_t(enc.filters)
                loss = loss + prior_tether * ((Fn[prior_t] - F_anc_t[prior_t]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
            opt.step()

    F_out = _normalize_filters_np(enc.filters.detach().cpu().numpy())
    F_out = _apply_filter_leash_np(F_out, F_anchor, is_prior, min_cos=prior_min_cos)
    th_out = np.clip(enc.theta.detach().cpu().numpy(), -0.5, 2.5).astype(np.float32)
    lt_out = np.clip(enc.log_tau.detach().cpu().numpy(), np.log(2.0), np.log(20.0)).astype(np.float32)
    return F_out, th_out, lt_out


def fit_twin_hasse_seq(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    seed: int,
    name: str,
    device: torch.device,
    F_prior_init: np.ndarray | None = None,
    th_prior_init: np.ndarray | None = None,
    family_ids_init: np.ndarray | None = None,
    F_prior_late: np.ndarray | None = None,
    th_prior_late: np.ndarray | None = None,
    family_ids_late: np.ndarray | None = None,
    n_plastic: int = 128,
    n_cycles: int = 4,
    local_epochs: int = 2,
    batch_size: int = 64,
    lr: float = 0.01,
    lam: float = 8.0,
    prior_tether: float = 0.005,
    prior_min_cos: float = 0.70,
    use_hasse: bool = True,
    use_robust: bool = True,
    use_window_seed: bool = True,
    beta_pos: float = 12.0,
) -> FittedSeqModel:
    """Train Track 2 TwinHasseSeqNet (K=2 disjoint halves + Huber VarPro + Hasse + cross-half window seeding)."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed + 500)
    rng = np.random.default_rng(seed + 777)

    half = len(X_train) // 2
    X1, Y1 = X_train[:half], Y_train[:half].astype(np.float64)
    X2, Y2 = X_train[half:], Y_train[half:].astype(np.float64)
    X_folds = [X1, X2]
    Y_folds = [Y1, Y2]

    F_pl = _normalize_filters_np(rng.normal(size=(n_plastic, 4, W)).astype(np.float32))
    th_pl = np.full(n_plastic, 0.45, dtype=np.float32)

    if F_prior_init is not None and len(F_prior_init) > 0:
        P0 = len(F_prior_init)
        F_cur = np.concatenate([_normalize_filters_np(F_prior_init), F_pl], axis=0)
        th_cur = np.concatenate([th_prior_init.astype(np.float32), th_pl])
        is_prior = np.array([True] * P0 + [False] * n_plastic, dtype=bool)
        fam_cur = family_ids_init.copy() if family_ids_init is not None else None
    else:
        F_cur = F_pl
        th_cur = th_pl
        is_prior = np.zeros(n_plastic, dtype=bool)
        fam_cur = None

    K_tot = len(F_cur)
    log_tau = np.full(K_tot, float(np.log(8.0)), dtype=np.float32)
    F_anchor = F_cur.copy()
    mid_injected = False

    B_exec = np.zeros((K_tot, C), dtype=np.float64)
    intercept = Y_train.mean(axis=0).astype(np.float64)
    pi_eff = np.zeros(K_tot, dtype=np.float64)

    for cycle in range(n_cycles):
        # Seamless mid-training prior addition
        if (not mid_injected) and cycle == n_cycles // 2 and F_prior_late is not None and len(F_prior_late) > 0:
            P_late = len(F_prior_late)
            F_late = _normalize_filters_np(F_prior_late)
            F_cur = np.concatenate([F_cur, F_late], axis=0)
            th_cur = np.concatenate([th_cur, th_prior_late.astype(np.float32)])
            log_tau = np.concatenate([log_tau, np.full(P_late, float(np.log(8.0)), dtype=np.float32)])
            is_prior = np.concatenate([is_prior, np.ones(P_late, dtype=bool)])
            F_anchor = np.concatenate([F_anchor, F_late], axis=0)
            if fam_cur is not None or family_ids_late is not None:
                f_old = fam_cur if fam_cur is not None else np.full(K_tot, -1, dtype=np.int64)
                f_pad = np.full(K_tot, -1, dtype=np.int64)
                f_pad[: len(f_old)] = f_old
                f_new = family_ids_late if family_ids_late is not None else np.full(P_late, -1, dtype=np.int64)
                fam_cur = np.concatenate([f_pad, f_new])
            K_tot = len(F_cur)
            mid_injected = True

        Z1 = _encode_numpy(F_cur, th_cur, log_tau, X1, device, batch_size=batch_size, beta_pos=beta_pos)
        Z2 = _encode_numpy(F_cur, th_cur, log_tau, X2, device, batch_size=batch_size, beta_pos=beta_pos)
        W_flat = F_cur.reshape(K_tot, -1).T  # (64, K_tot) unit columns
        B_exec, intercept, pi_eff, B_oof = _kfold_readout_with_hasse(
            [Z1, Z2], Y_folds, W_flat, fam_cur,
            lam=lam, use_hasse=use_hasse, use_robust=use_robust, c_fdr=3.8,
        )
        active_mask = pi_eff > 0.0

        # Cross-half residual-window seeding into dormant plastic slots
        seeded_any = False
        if use_window_seed and cycle < n_cycles - 1:
            dormant_pl = np.where((~is_prior) & (~active_mask))[0]
            if dormant_pl.size > 0:
                int1 = Y2.mean(axis=0) - Z2.mean(axis=0) @ B_oof[0]
                int2 = Y1.mean(axis=0) - Z1.mean(axis=0) @ B_oof[1]
                R1 = Y1 - (Z1 @ B_oof[0] + int1[None, :])
                R2 = Y2 - (Z2 @ B_oof[1] + int2[None, :])
                F_act = F_cur[active_mask] if np.any(active_mask) else np.zeros((0, 4, W), dtype=np.float32)
                n_try = min(int(dormant_pl.size), 12)
                F_new, th_new = _seed_windows_from_cross_half_residual(
                    X1, R1, X2, R2, F_act, n_seed=n_try, device=device,
                    seed=seed + 1000 * (cycle + 1), batch_size=batch_size,
                )
                if len(F_new) > 0:
                    slots = dormant_pl[: len(F_new)]
                    F_cur[slots] = F_new
                    th_cur[slots] = th_new
                    log_tau[slots] = float(np.log(8.0))
                    seeded_any = True
                    # Re-encode & refresh VarPro head for newly seeded slots
                    Z1 = _encode_numpy(F_cur, th_cur, log_tau, X1, device, batch_size=batch_size, beta_pos=beta_pos)
                    Z2 = _encode_numpy(F_cur, th_cur, log_tau, X2, device, batch_size=batch_size, beta_pos=beta_pos)

        # Clean early exit under pure null after at least one exploration cycle and any scheduled late prior injection
        late_pending = (F_prior_late is not None) and (len(F_prior_late) > 0) and (not mid_injected)
        if cycle >= 1 and (not late_pending) and (not np.any(active_mask)) and (not seeded_any):
            break

        # Fit local Huber-VarPro head on each disjoint half independently for local detector refinement
        fit_fn = _fit_ridge_robust if use_robust else _fit_ridge_half
        B1_loc, int1_loc, _, _, _, _ = fit_fn(Z1, Y1, lam=lam)
        B2_loc, int2_loc, _, _, _, _ = fit_fn(Z2, Y2, lam=lam)

        lr_c = lr * (0.4 + 0.6 * 0.5 * (1.0 + np.cos(np.pi * cycle / max(1, n_cycles - 1))))
        F1, th1, lt1 = _local_seq_replica_varpro(
            X1, Y1, F_cur, th_cur, log_tau, F_anchor, is_prior, B1_loc, int1_loc,
            device=device, epochs=local_epochs, batch_size=batch_size, lr=lr_c,
            prior_tether=prior_tether, prior_min_cos=prior_min_cos, beta_pos=beta_pos,
            rng=np.random.default_rng(seed + 100 * cycle + 1),
        )
        F2, th2, lt2 = _local_seq_replica_varpro(
            X2, Y2, F_cur, th_cur, log_tau, F_anchor, is_prior, B2_loc, int2_loc,
            device=device, epochs=local_epochs, batch_size=batch_size, lr=lr_c,
            prior_tether=prior_tether, prior_min_cos=prior_min_cos, beta_pos=beta_pos,
            rng=np.random.default_rng(seed + 100 * cycle + 2),
        )

        # Synchronize twin replicas ONLY when independent halves agree on both filter update and readout direction
        dF1 = F1 - F_cur
        dF2 = F2 - F_cur
        n1 = np.sqrt((dF1 * dF1).sum(axis=(1, 2)) + 1e-12)
        n2 = np.sqrt((dF2 * dF2).sum(axis=(1, 2)) + 1e-12)
        upd_cos = (dF1 * dF2).sum(axis=(1, 2)) / (n1 * n2)
        bn1 = np.sqrt((B1_loc * B1_loc).sum(axis=1) + 1e-12)
        bn2 = np.sqrt((B2_loc * B2_loc).sum(axis=1) + 1e-12)
        b_cos = (B1_loc * B2_loc).sum(axis=1) / (bn1 * bn2)
        agree = (upd_cos > 0.20) & (b_cos > 0.20)

        F_next = F_cur.copy()
        th_next = th_cur.copy()
        lt_next = log_tau.copy()
        if np.any(agree):
            F_next[agree] = _normalize_filters_np(F1[agree] + F2[agree])
            th_next[agree] = 0.5 * (th1[agree] + th2[agree])
            lt_next[agree] = 0.5 * (lt1[agree] + lt2[agree])
        # Respawn dormant unconfirmed plastic slots that failed cross-half agreement
        div_pl = (~is_prior) & (~agree) & (~active_mask)
        if np.any(div_pl):
            F_next[div_pl] = _normalize_filters_np(rng.normal(size=(int(np.sum(div_pl)), 4, W)).astype(np.float32))
            th_next[div_pl] = 0.45
            lt_next[div_pl] = float(np.log(8.0))

        F_cur = _apply_filter_leash_np(F_next, F_anchor, is_prior, min_cos=prior_min_cos)
        th_cur = th_next
        log_tau = lt_next

    # Final exact K=2 cross-replica gated + Matrix Hasse Cover + full-n Huber refit
    Z1 = _encode_numpy(F_cur, th_cur, log_tau, X1, device, batch_size=batch_size, beta_pos=beta_pos)
    Z2 = _encode_numpy(F_cur, th_cur, log_tau, X2, device, batch_size=batch_size, beta_pos=beta_pos)
    W_flat = F_cur.reshape(K_tot, -1).T
    B_exec, intercept, pi_eff, _ = _kfold_readout_with_hasse(
        [Z1, Z2], Y_folds, W_flat, fam_cur,
        lam=lam, use_hasse=use_hasse, use_robust=use_robust, c_fdr=3.8,
    )

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    return FittedSeqModel(
        name=name,
        filters=F_cur,
        theta=th_cur,
        log_tau=log_tau,
        B=B_exec,
        intercept=intercept,
        pi_eff=pi_eff,
        beta_pos=beta_pos,
        fit_seconds=time.perf_counter() - t0,
        peak_mb=peak_mb,
        device_str=str(device),
    )


def fit_cnn_baseline(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    seed: int,
    name: str,
    device: torch.device,
    F_prior_init: np.ndarray | None = None,
    th_prior_init: np.ndarray | None = None,
    n_plastic: int = 128,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 0.005,
    beta_pos: float = 12.0,
) -> FittedSeqModel:
    """Matched end-to-end AdamW strand-tied CNN baseline (de novo or prior-initialized)."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed + 101)
    rng = np.random.default_rng(seed + 101)

    F_pl = _normalize_filters_np(rng.normal(size=(n_plastic, 4, W)).astype(np.float32))
    th_pl = np.full(n_plastic, 0.45, dtype=np.float32)
    if F_prior_init is not None and len(F_prior_init) > 0:
        F_init = np.concatenate([_normalize_filters_np(F_prior_init), F_pl], axis=0)
        th_init = np.concatenate([th_prior_init.astype(np.float32), th_pl])
    else:
        F_init = F_pl
        th_init = th_pl

    enc = StrandTiedPWMConv(F_init, th_init, beta_pos=beta_pos).to(device)
    head = nn.Linear(len(F_init), C).to(device)
    with torch.no_grad():
        head.bias.copy_(torch.from_numpy(Y_train.mean(axis=0).astype(np.float32)).to(device))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-3)

    best_val = np.inf
    best_state = None
    n = len(X_train)

    for ep in range(epochs):
        enc.train()
        head.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = onehot_batch(X_train[idx], device)
            yb = torch.from_numpy(Y_train[idx].astype(np.float32)).to(device)
            loss = F.mse_loss(head(enc(xb)), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 2.0)
            opt.step()

        enc.eval()
        head.eval()
        with torch.no_grad():
            vp = []
            for i in range(0, len(X_val), batch_size):
                vp.append(head(enc(onehot_batch(X_val[i : i + batch_size], device))).cpu().numpy())
            v_mse = float(np.mean((np.vstack(vp) - Y_val) ** 2))
            if v_mse < best_val:
                best_val = v_mse
                best_state = (
                    _normalize_filters_np(enc.filters.detach().cpu().numpy()),
                    enc.theta.detach().cpu().numpy().copy(),
                    enc.log_tau.detach().cpu().numpy().copy(),
                    head.weight.detach().cpu().numpy().T.astype(np.float64).copy(),
                    head.bias.detach().cpu().numpy().astype(np.float64).copy(),
                )

    Fb, thb, ltb, Bb, intb = best_state
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    return FittedSeqModel(
        name=name, filters=Fb, theta=thb, log_tau=ltb, B=Bb, intercept=intb,
        pi_eff=np.ones(len(Fb)), beta_pos=beta_pos,
        fit_seconds=time.perf_counter() - t0, peak_mb=peak_mb, device_str=str(device),
    )


def fit_frozen_prior_ridge_seq(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    F_prior: np.ndarray,
    th_prior: np.ndarray,
    name: str,
    device: torch.device,
    batch_size: int = 256,
    beta_pos: float = 12.0,
) -> FittedSeqModel:
    """Frozen imperfect prior bank + validation-tuned ridge readout (no polishing or discovery)."""
    t0 = time.perf_counter()
    F_cur = _normalize_filters_np(F_prior)
    th_cur = th_prior.astype(np.float32).copy()
    lt_cur = np.full(len(F_cur), float(np.log(8.0)), dtype=np.float32)

    Z_tr = _encode_numpy(F_cur, th_cur, lt_cur, X_train, device, batch_size=batch_size, beta_pos=beta_pos)
    Z_va = _encode_numpy(F_cur, th_cur, lt_cur, X_val, device, batch_size=batch_size, beta_pos=beta_pos)

    best_val = np.inf
    best_B, best_int = np.zeros((len(F_cur), C)), Y_train.mean(axis=0).astype(np.float64)
    for lam in (1.0, 4.0, 16.0, 64.0, 256.0):
        B_c, int_c, _, _, _, _ = _fit_ridge_half(Z_tr, Y_train.astype(np.float64), lam=lam)
        vmse = float(np.mean((Z_va @ B_c + int_c[None, :] - Y_val) ** 2))
        if vmse < best_val:
            best_val = vmse
            best_B, best_int = B_c, int_c

    return FittedSeqModel(
        name=name, filters=F_cur, theta=th_cur, log_tau=lt_cur, B=best_B, intercept=best_int,
        pi_eff=np.ones(len(F_cur)), beta_pos=beta_pos,
        fit_seconds=time.perf_counter() - t0, peak_mb=0.0, device_str=str(device),
    )


def fit_varpro_single_seq(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    seed: int,
    name: str,
    device: torch.device,
    F_prior_init: np.ndarray,
    th_prior_init: np.ndarray,
    n_plastic: int = 128,
    n_cycles: int = 4,
    local_epochs: int = 2,
    batch_size: int = 64,
    lr: float = 0.01,
    lam: float = 8.0,
    beta_pos: float = 12.0,
) -> FittedSeqModel:
    """Single-replica Adam + VarPro sequence control (no twin halves, no gate, no Hasse, no window seed)."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed + 301)
    rng = np.random.default_rng(seed + 301)

    P0 = len(F_prior_init)
    F_pl = _normalize_filters_np(rng.normal(size=(n_plastic, 4, W)).astype(np.float32))
    th_pl = np.full(n_plastic, 0.45, dtype=np.float32)
    F_cur = np.concatenate([_normalize_filters_np(F_prior_init), F_pl], axis=0)
    th_cur = np.concatenate([th_prior_init.astype(np.float32), th_pl])
    log_tau = np.full(len(F_cur), float(np.log(8.0)), dtype=np.float32)
    is_prior = np.array([True] * P0 + [False] * n_plastic, dtype=bool)
    F_anchor = F_cur.copy()

    best_val = np.inf
    best_state = None
    Y64 = Y_train.astype(np.float64)

    for cycle in range(n_cycles):
        Z_tr = _encode_numpy(F_cur, th_cur, log_tau, X_train, device, batch_size=batch_size, beta_pos=beta_pos)
        B_c, int_c, _, _, _, _ = _fit_ridge_half(Z_tr, Y64, lam=lam)
        Z_va = _encode_numpy(F_cur, th_cur, log_tau, X_val, device, batch_size=batch_size, beta_pos=beta_pos)
        vmse = float(np.mean((Z_va @ B_c + int_c[None, :] - Y_val) ** 2))
        if vmse < best_val:
            best_val = vmse
            best_state = (F_cur.copy(), th_cur.copy(), log_tau.copy(), B_c.copy(), int_c.copy())

        lr_c = lr * (0.4 + 0.6 * 0.5 * (1.0 + np.cos(np.pi * cycle / max(1, n_cycles - 1))))
        F_cur, th_cur, log_tau = _local_seq_replica_varpro(
            X_train, Y64, F_cur, th_cur, log_tau, F_anchor, is_prior, B_c, int_c,
            device=device, epochs=local_epochs, batch_size=batch_size, lr=lr_c,
            prior_tether=0.005, prior_min_cos=0.70, beta_pos=beta_pos,
            rng=np.random.default_rng(seed + 300 + cycle),
        )

    Z_tr = _encode_numpy(F_cur, th_cur, log_tau, X_train, device, batch_size=batch_size, beta_pos=beta_pos)
    B_c, int_c, _, _, _, _ = _fit_ridge_half(Z_tr, Y64, lam=lam)
    Z_va = _encode_numpy(F_cur, th_cur, log_tau, X_val, device, batch_size=batch_size, beta_pos=beta_pos)
    vmse = float(np.mean((Z_va @ B_c + int_c[None, :] - Y_val) ** 2))
    if vmse < best_val:
        best_state = (F_cur.copy(), th_cur.copy(), log_tau.copy(), B_c.copy(), int_c.copy())

    Fb, thb, ltb, Bb, intb = best_state
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    return FittedSeqModel(
        name=name, filters=Fb, theta=thb, log_tau=ltb, B=Bb, intercept=intb,
        pi_eff=np.ones(len(Fb)), beta_pos=beta_pos,
        fit_seconds=time.perf_counter() - t0, peak_mb=peak_mb, device_str=str(device),
    )
