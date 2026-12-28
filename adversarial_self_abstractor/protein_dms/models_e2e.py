"""Black-box protein DMS predictors (f_BB1, f_BB2) and Residual Black-Box Hunter (r_BB).

Two genuinely diverse neural architectures on 20-AA sequences (NO reverse complement):
  1. ProteinDilatedCNN (f_BB1): local + dilated 1D ResNet over 20-AA one-hot + biophysical descriptors.
  2. ProteinAttentionNet (f_BB2): residue embeddings + multi-head self-attention (captures
     long-range 3D contacts directly across arbitrary sequence separations |i - j|).
  3. ProteinResidualHunter (r_BB): trains a compact self-attention + MLP hunter directly on
     `Y - f_bio(X)` to measure whether the black box is EMPTY and localize remaining single-site
     or pairwise epistatic residue pairs (i, j) still trapped inside the black box!
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models_e2e import pearson_r
from .encoding import AA_PROPS, N_AA, encode_aa_delta_indices, encode_aa_indices, encode_aa_onehot


def _make_protein_features(seqs):
    """(N, 25, L) float32: 20 one-hot + 5 physical AA descriptors."""
    oh = encode_aa_onehot(seqs)  # (N, 20, L)
    idx = encode_aa_indices(seqs)  # (N, L)
    props = AA_PROPS[idx].transpose(0, 2, 1)  # (N, 5, L)
    return np.concatenate([oh, props], axis=1).astype(np.float32)


class _ProtResBlock(nn.Module):
    def __init__(self, ch, k=5, dilation=1, dropout=0.1):
        super().__init__()
        pad = ((k - 1) * dilation) // 2
        self.c1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.drop(h)
        h = F.gelu(self.n2(self.c2(h)))
        return x + h


class ProteinDilatedCNN(nn.Module):
    """Black Box #1 (f_BB1): 1D dilated residual CNN on 20-AA + physical features + position."""
    def __init__(self, hidden=48, dropout=0.1):
        super().__init__()
        self.stem = nn.Conv1d(26, hidden, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([_ProtResBlock(hidden, k=5, dilation=d, dropout=dropout) for d in (1, 2, 4)])
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        # x: (B, 25, L)
        B, _, L = x.shape
        pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, 1, L).expand(B, 1, L)
        h = F.gelu(self.stem(torch.cat([x, pos], dim=1)))
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


class ProteinAttentionNet(nn.Module):
    """Black Box #2 (f_BB2) and Residual Hunter (r_BB): Mutation-Set Transformer Encoder.

    Uses WT-delta encoding (`x - x_wt`) and masks self-attention to `[CLS]` + mutated residue
    tokens so mutated positions are NOT diluted 1/L by unmutated background residues.
    Directly captures arbitrary long-range 3D residue contacts (|i - j| >> 10) and higher-order
    (double/triple) epistasis without local convolutional receptive-field bias.
    """
    def __init__(self, seq_len: int, wt_seq: str | None = None, d_model=48, n_heads=4, n_layers=2, dropout=0.1, zero_init_head: bool = False):
        super().__init__()
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(25, d_model)
        self.pos_aa_emb = nn.Embedding(seq_len * N_AA, d_model)
        nn.init.normal_(self.pos_aa_emb.weight, std=0.05)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.05)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        if wt_seq is not None:
            wt_feat = torch.from_numpy(_make_protein_features([wt_seq]))  # (1, 25, L)
            self.register_buffer("wt_feat", wt_feat)
        else:
            self.register_buffer("wt_feat", torch.zeros(1, 25, seq_len))
        self.has_wt = wt_seq is not None
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        if zero_init_head:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        # x: (B, 25, L)
        B, _, L = x.shape
        aa_idx = x[:, :N_AA, :].argmax(dim=1)  # (B, L)
        pos_offsets = (torch.arange(L, device=x.device) * N_AA).unsqueeze(0)
        tok_emb = self.pos_aa_emb(pos_offsets + aa_idx) + self.pos_emb[:, :L, :]

        if self.has_wt:
            delta = x - self.wt_feat[:, :, :L]  # (B, 25, L), exact 0 at unmutated positions
            is_mut = delta[:, :N_AA, :].abs().sum(dim=1) > 0.5  # (B, L)
            tok = (self.in_proj(delta.transpose(1, 2)) + tok_emb) * is_mut.unsqueeze(-1).float()
            cls = self.cls_tok.expand(B, 1, -1)
            seq_tok = torch.cat([cls, tok], dim=1)  # (B, 1+L, d)
            # True in src_key_padding_mask means IGNORE token; [CLS] (index 0) is always active!
            pad_mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~is_mut], dim=1)
            h = self.norm(self.encoder(seq_tok, src_key_padding_mask=pad_mask))
            h_cls = h[:, 0, :]
            h_mut_sum = (h[:, 1:, :] * is_mut.unsqueeze(-1).float()).sum(dim=1)
            pooled = torch.cat([h_cls, h_mut_sum], dim=-1)
        else:
            tok = self.in_proj(x.transpose(1, 2)) + tok_emb
            h = self.norm(self.encoder(tok))
            pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


def train_protein_nn(
    model,
    tr_seqs,
    tr_y,
    va_seqs,
    va_y,
    epochs=24,
    batch_size=128,
    lr=2e-3,
    weight_decay=1e-4,
    seed=0,
    device=None,
):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = model.to(dev)

    x_tr = torch.from_numpy(_make_protein_features(tr_seqs))
    y_tr = torch.from_numpy(np.asarray(tr_y, dtype=np.float32))
    y_va = np.asarray(va_y, dtype=np.float64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    # Evaluate initial state (important for zero-init residual hunter!)
    pred_va0 = predict_protein_nn(model, va_seqs, device=dev)
    best_mse = float(np.mean((pred_va0 - y_va) ** 2))
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for a in range(0, len(x_tr), batch_size):
            idx = perm[a : a + batch_size]
            loss = F.mse_loss(model(x_tr[idx].to(dev)), y_tr[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        pred_va = predict_protein_nn(model, va_seqs, device=dev)
        mse = float(np.mean((pred_va - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {"val_mse": best_mse, "val_r": pearson_r(y_va, predict_protein_nn(model, va_seqs, device=dev))}


@torch.no_grad()
def predict_protein_nn(model, seqs, batch_size=256, device=None) -> np.ndarray:
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    X = _make_protein_features(seqs)
    out = []
    for a in range(0, len(X), batch_size):
        out.append(model(torch.from_numpy(X[a : a + batch_size]).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_protein_residual_hunter(
    tr_seqs,
    tr_y,
    bio_tr_pred,
    va_seqs,
    va_y,
    bio_va_pred,
    te_seqs,
    te_y,
    bio_te_pred,
    wt_seq: str | None = None,
    epochs=26,
    seed=0,
    device=None,
):
    """Residual Black-Box Hunter r_BB(X) -> Y - f_bio(X) using Mutation-Set ProteinAttentionNet.

    Directly measures how much fitness/epistasis signal remains trapped in the black box
    after subtracting f_bio(X). Target: residual_test_r2 -> 0, blackbox_var_fraction_remaining -> 0!
    """
    L = len(tr_seqs[0])
    res_tr = np.asarray(tr_y, dtype=np.float64) - np.asarray(bio_tr_pred, dtype=np.float64)
    res_va = np.asarray(va_y, dtype=np.float64) - np.asarray(bio_va_pred, dtype=np.float64)
    res_te = np.asarray(te_y, dtype=np.float64) - np.asarray(bio_te_pred, dtype=np.float64)

    r_bb = ProteinAttentionNet(
        seq_len=L, wt_seq=wt_seq, d_model=48, n_heads=4, n_layers=2, dropout=0.15, zero_init_head=True
    )
    r_bb, _ = train_protein_nn(
        r_bb, tr_seqs, res_tr, va_seqs, res_va, epochs=epochs, lr=2.5e-3, weight_decay=5e-4, seed=seed, device=device
    )

    te_res_pred = predict_protein_nn(r_bb, te_seqs, device=device)
    va_res_pred = predict_protein_nn(r_bb, va_seqs, device=device)
    var_res = float(np.var(res_te))
    res_r2 = 1.0 - float(np.mean((res_te - te_res_pred) ** 2) / max(var_res, 1e-12)) if var_res > 1e-12 else 0.0
    total_var = float(np.var(te_y))
    bio_mse = float(np.mean(res_te ** 2))
    joint_mse = float(np.mean((res_te - te_res_pred) ** 2))
    frac_var_left = max(0.0, (bio_mse - joint_mse) / max(total_var, 1e-12))

    return r_bb, {
        "residual_val_r": round(pearson_r(res_va, va_res_pred), 4),
        "residual_test_r": round(pearson_r(res_te, te_res_pred), 4),
        "residual_test_r2": round(res_r2, 4),
        "blackbox_var_fraction_remaining": round(frac_var_left, 4),
        "bio_only_test_r": round(pearson_r(te_y, bio_te_pred), 4),
        "bio_only_test_r2": round(1.0 - bio_mse / max(total_var, 1e-12), 4),
        "bio_plus_residual_test_r": round(pearson_r(te_y, np.asarray(bio_te_pred) + te_res_pred), 4),
    }


def detect_residual_epistatic_pairs(
    tr_seqs,
    tr_residuals,
    wt_seq: str,
    dist_matrix: np.ndarray | None = None,
    contact_cutoff_A: float = 8.5,
    min_pair_obs: int = 3,
    top_k: int = 12,
):
    """Localize residue pairs (i, j) with strongest unexplained residual signal on TRAIN split only.

    Combines observed double-mutant residual magnitude (RMS & mean |r| over training doubles
    carrying mutations at both i and j) with optional 3D structural contact proximity bonus.
    Strictly train-only (zero val/test leakage!).
    """
    idx, is_mut = encode_aa_delta_indices(tr_seqs, wt_seq)
    L = len(wt_seq)
    pair_res = {}
    for r in range(len(tr_seqs)):
        mpos = np.flatnonzero(is_mut[r])
        if len(mpos) < 2:
            continue
        rv = float(tr_residuals[r])
        for a in range(len(mpos)):
            for b in range(a + 1, len(mpos)):
                key = (int(mpos[a]), int(mpos[b]))
                pair_res.setdefault(key, []).append(rv)

    # Also compute overall baseline residual RMS for SNR scoring
    base_rms = float(np.sqrt(np.mean(np.asarray(tr_residuals) ** 2))) + 1e-6
    scored = []
    for (i, j), vals in pair_res.items():
        if len(vals) < min_pair_obs:
            continue
        v = np.asarray(vals, dtype=float)
        rms = float(np.sqrt(np.mean(v ** 2)))
        # Excess energy above global noise floor, weighted by sqrt(count)
        snr = (rms / base_rms) * np.sqrt(min(len(vals), 25))
        dist = float(dist_matrix[i, j]) if dist_matrix is not None else float("nan")
        # Mild 3D contact prior boost (does NOT forbid non-contact allosteric pairs if SNR is huge!)
        if dist_matrix is not None:
            prox_mult = 2.0 if dist <= contact_cutoff_A else (1.3 if dist <= 12.0 else 0.7)
        else:
            prox_mult = 1.0
        scored.append({
            "pair": (i, j),
            "score": float(snr * prox_mult),
            "rms_resid": round(rms, 4),
            "n_obs": len(vals),
            "dist_A": round(dist, 2) if np.isfinite(dist) else None,
        })

    scored.sort(key=lambda d: -d["score"])
    return scored[:top_k]


def compute_dms_ai_advantage_weights(tr_y, bio_tr_pred, ai_tr_pred, tau: float | None = None) -> np.ndarray:
    """Continuous per-mutant AI-advantage weight w_adv(x_i) >= 0 (train-only, no discrete cutoff).

    Up-weights mutants where the AI model predicts strictly better than f_bio:
        delta_i = (y_i - f_bio(x_i))^2 - (y_i - f_AI(x_i))^2
        w_adv(x_i) = softplus(delta_i / tau) / mean(...)
    Automatically down-weights noisy experimental outliers where BOTH models have large error!
    """
    y_a = np.asarray(tr_y, dtype=np.float64)
    eb = (y_a - np.asarray(bio_tr_pred, dtype=np.float64)) ** 2
    ea = (y_a - np.asarray(ai_tr_pred, dtype=np.float64)) ** 2
    delta = eb - ea
    scale = float(tau) if tau is not None else max(float(np.std(delta)), 1e-4)
    z = np.clip(delta / scale, -20.0, 20.0)
    w = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    return (w / max(float(np.mean(w)), 1e-9)).astype(np.float64)


def extract_epistatic_pairs_from_rbb(
    r_bb,
    tr_seqs,
    tr_residuals,
    wt_seq: str,
    dist_matrix: np.ndarray | None = None,
    ai_adv_weights: np.ndarray | None = None,
    contact_cutoff_A: float = 8.5,
    min_pair_obs: int = 3,
    top_k: int = 16,
    device=None,
):
    """True Black-Box-to-Biophysics Self-Abstraction: extract residue pairs continuously from r_BB!

    For every training double mutant x_{ij}, evaluates r_BB's exact denoised pairwise epistasis:
        eps_BB(i, j) = r_BB(x_{ij}) - r_BB(x_i) - r_BB(x_j) + r_BB(wt)
    and weights each mutant continuously by `ai_adv_weights[r]` (how much better the AI predicts
    mutant r than f_bio, filtering out experimental noise outliers where both fail!).
    Strictly train-only (zero val/test leakage).
    """
    from .encoding import apply_mutations

    idx, is_mut = encode_aa_delta_indices(tr_seqs, wt_seq)
    w_all = np.ones(len(tr_seqs), dtype=np.float64) if ai_adv_weights is None else np.asarray(ai_adv_weights, dtype=np.float64)
    dbl_rows = []
    single_needed = {wt_seq}
    dbl_info = []
    for r in range(len(tr_seqs)):
        mpos = np.flatnonzero(is_mut[r])
        if len(mpos) != 2:
            continue
        i, j = int(mpos[0]), int(mpos[1])
        si = apply_mutations(wt_seq, [(i, tr_seqs[r][i])])
        sj = apply_mutations(wt_seq, [(j, tr_seqs[r][j])])
        single_needed.add(si)
        single_needed.add(sj)
        dbl_rows.append(r)
        dbl_info.append((i, j, tr_seqs[r], si, sj, float(tr_residuals[r]), float(w_all[r])))

    if not dbl_info:
        return detect_residual_epistatic_pairs(
            tr_seqs, tr_residuals, wt_seq, dist_matrix=dist_matrix,
            contact_cutoff_A=contact_cutoff_A, min_pair_obs=min_pair_obs, top_k=top_k,
        )

    # Batch-evaluate r_BB on unique singles + wt and on training doubles
    uniq_s = list(single_needed)
    s_pred_map = dict(zip(uniq_s, predict_protein_nn(r_bb, uniq_s, device=device)))
    dbl_seqs = [d[2] for d in dbl_info]
    d_preds = predict_protein_nn(r_bb, dbl_seqs, device=device)
    wt_p = float(s_pred_map[wt_seq])

    pair_bb_eps = {}
    pair_raw = {}
    pair_w = {}
    for (i, j, _, si, sj, raw_r, wr), dp in zip(dbl_info, d_preds):
        eps = float(dp) - float(s_pred_map[si]) - float(s_pred_map[sj]) + wt_p
        key = (i, j)
        pair_bb_eps.setdefault(key, []).append(eps)
        pair_raw.setdefault(key, []).append(raw_r)
        pair_w.setdefault(key, []).append(wr)

    base_rms = float(np.sqrt(np.mean(np.asarray(tr_residuals) ** 2))) + 1e-6
    all_eps = np.concatenate([np.asarray(v) for v in pair_bb_eps.values()])
    eps_rms_global = float(np.sqrt(np.mean(all_eps ** 2))) + 1e-6

    scored = []
    for (i, j), eps_vals in pair_bb_eps.items():
        if len(eps_vals) < min_pair_obs:
            continue
        ev = np.asarray(eps_vals, dtype=float)
        rv = np.asarray(pair_raw[(i, j)], dtype=float)
        wv = np.maximum(np.asarray(pair_w[(i, j)], dtype=float), 1e-6)
        w_sum = float(np.sum(wv))
        # Continuous AI-advantage weighted RMS for both r_BB epistasis and raw residual!
        ev_wrms = float(np.sqrt(np.sum(wv * (ev ** 2)) / w_sum))
        rv_wrms = float(np.sqrt(np.sum(wv * (rv ** 2)) / w_sum))
        eff_n = min(w_sum, 25.0)
        bb_snr = (ev_wrms / eps_rms_global) * np.sqrt(eff_n)
        raw_snr = (rv_wrms / base_rms) * np.sqrt(eff_n)
        comb = 0.65 * bb_snr + 0.35 * raw_snr
        dist = float(dist_matrix[i, j]) if dist_matrix is not None else float("nan")
        if dist_matrix is not None:
            prox_mult = 1.8 if dist <= contact_cutoff_A else (1.2 if dist <= 12.0 else 0.75)
        else:
            prox_mult = 1.0
        scored.append({
            "pair": (i, j),
            "score": float(comb * prox_mult),
            "rbb_eps_rms": round(ev_wrms, 4),
            "raw_resid_rms": round(rv_wrms, 4),
            "n_obs": len(ev),
            "dist_A": round(dist, 2) if np.isfinite(dist) else None,
        })

    scored.sort(key=lambda d: -d["score"])
    return scored[:top_k]
