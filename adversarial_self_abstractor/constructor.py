"""Adversarial Self-Abstractor Constructor & Optimal Experimental Design Advisor.

Uses BOTH the biophysical model (G_bio, f_bio) and the end-to-end neural models
(G_E2E generating the feed, D_AI + D_kmer critics, and f_BB1 + f_BB2 diverse predictors) to:
  1. Audit the 5-way generative gap (Real vs keep_features, keep_features vs G_bio,
     Real vs G_bio, Real vs G_E2E ceiling, and G_E2E feed vs G_bio).
  2. Detect specific biophysical errors & missing features from the E2E feed (missing motifs
     from critic attributions, spacing/orientation/co-occurrence gaps, TSS/anchor gaps,
     affinity spectrum mismatches, and adjacent-dinucleotide ADM couplings).
  3. Autonomously upgrade the biophysical model with reversible validation gating.
  4. Design and rank optimal large-scale experiments using 2-black-box epistemic disagreement
     (|f_BB1 - f_BB2|), AI-vs-biophys disagreement, and exact Bayesian parameter uncertainty
     from genint-syntax's posterior variance tensors.
"""
from __future__ import annotations

import copy
import math
from collections import Counter
import numpy as np

import tss_motif as tm
from .genint_syntax_ext import (
    _normalize_cols,
    _sample_single_site_bases,
    _scan_motif_hits,
    compare_syntax_sequences,
    motif_pfm_similarity,
)

from .models_e2e import (
    auroc_score,
    critic_attributions,
    evaluate_kmer_critic,
    pearson_r,
    predict_expression,
    train_critic,
)


def _rc_str(s):
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _canon_kmer(s, stranded=False):
    return s if stranded else min(s, _rc_str(s))


def _hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


# --------------------------------------------------------------------------- 1. Five-way Adversarial Critic Audit

def audit_generative_gaps(
    real_train,
    real_val,
    real_test,
    bio_model,
    e2e_gen,
    stranded=False,
    seed=0,
    critic_epochs=12,
    device=None,
):
    """Run the 5-way adversarial critic audit on locked test splits (both CNN & 6-mer critics).

    Returns dict with test AUROCs for:
      - gap1_real_vs_keepfeat  : missing motifs / ADM / flanks / background
      - gap2_keepfeat_vs_bio   : missing syntax / anchor / affinity / overlaps
      - total_real_vs_bio      : total biophysical generative gap (target -> 0.50)
      - ceiling_real_vs_e2e    : end-to-end neural generator ceiling
      - feed_e2e_vs_bio        : E2E-feed vs biophysical gap (drives constructor)
    """
    L = len(real_train[0])
    n_tr, n_va, n_te = len(real_train), len(real_val), len(real_test)

    # Generate matched-size splits from G_bio and G_E2E
    bio_tr = bio_model.generate(n_tr, seed=seed + 101, length=L)["sequences"]
    bio_va = bio_model.generate(n_va, seed=seed + 102, length=L)["sequences"]
    bio_te = bio_model.generate(n_te, seed=seed + 103, length=L)["sequences"]

    e2e_tr = e2e_gen.sample(n_tr, L, seed=seed + 201, device=device)
    e2e_va = e2e_gen.sample(n_va, L, seed=seed + 202, device=device)
    e2e_te = e2e_gen.sample(n_te, L, seed=seed + 203, device=device)

    # keep_features (Gap 1 diagnostic): preserve current motifs in real sequences, redraw rest
    mats_kf = [m["probs"] for m in bio_model.gen_model["motifs"]]
    ps_bg = bool(getattr(bio_model, "position_specific_bg", False))
    if mats_kf:
        kf_tr = tm.keep_features(real_train, mats_kf, pvalue=bio_model.strong_pvalue, order=1, position_specific=ps_bg, rescan=True, seed=seed + 301)["sequences"]
        kf_va = tm.keep_features(real_val, mats_kf, pvalue=bio_model.strong_pvalue, order=1, position_specific=ps_bg, rescan=True, seed=seed + 302)["sequences"]
        kf_te = tm.keep_features(real_test, mats_kf, pvalue=bio_model.strong_pvalue, order=1, position_specific=ps_bg, rescan=True, seed=seed + 303)["sequences"]
    else:
        kf_tr, kf_va, kf_te = bio_tr, bio_va, bio_te

    pairs = {
        "gap1_real_vs_keepfeat": (real_train, kf_tr, real_val, kf_va, real_test, kf_te),
        "gap2_keepfeat_vs_bio": (kf_tr, bio_tr, kf_va, bio_va, kf_te, bio_te),
        "total_real_vs_bio": (real_train, bio_tr, real_val, bio_va, real_test, bio_te),
        "ceiling_real_vs_e2e": (real_train, e2e_tr, real_val, e2e_va, real_test, e2e_te),
        "feed_e2e_vs_bio": (e2e_tr, bio_tr, e2e_va, bio_va, e2e_te, bio_te),
    }

    report = {}
    feed_critic = None
    for tag, (ptr, ntr, pva, nva, pte, nte) in pairs.items():
        cnn_m, cnn_info = train_critic(
            ptr, ntr, pva, nva, pte, nte,
            stranded=stranded, epochs=critic_epochs, seed=seed, device=device,
        )
        km_info = evaluate_kmer_critic(ptr, ntr, pte, nte, k=6, stranded=stranded)
        report[tag] = {
            "cnn_val_auroc": round(cnn_info["val_auroc"], 4),
            "cnn_test_auroc": round(cnn_info["test_auroc"], 4),
            "kmer6_test_auroc": round(km_info["test_auroc"], 4),
            "top_pos_6mers": km_info["top_pos_kmers"][:5],
        }
        if tag == "feed_e2e_vs_bio":
            feed_critic = cnn_m

    return report, feed_critic, {"e2e_feed": e2e_tr, "bio_gen": bio_tr, "e2e_val": e2e_va, "bio_val": bio_va}


# --------------------------------------------------------------------------- 2. Error Detectors on the E2E Feed

def compute_continuous_ai_advantage(y, pred_bio, pred_ai, task="regression", tau=None) -> np.ndarray:
    """Continuous per-example AI-advantage weight w_adv(x_i) >= 0 (no hard discrete threshold).

    Measures how much BETTER the AI model classifies or predicts each data point x_i than f_bio:
        delta_i = loss(y_i, f_bio(x_i)) - loss(y_i, f_AI(x_i))
        w_adv(x_i) = softplus(delta_i / tau) / mean(...)
    Automatically suppresses noisy outliers where BOTH models have large loss (delta_i ~ 0)
    and focuses continuous feature extraction onto genuine mechanisms learned by the AI.
    """
    y_a = np.asarray(y, dtype=np.float64)
    pb = np.asarray(pred_bio, dtype=np.float64)
    pa = np.asarray(pred_ai, dtype=np.float64)
    if task == "activity":
        eps = 1e-6
        p_b = np.clip(pb, eps, 1.0 - eps)
        p_a = np.clip(pa, eps, 1.0 - eps)
        loss_bio = -(y_a * np.log(p_b) + (1.0 - y_a) * np.log(1.0 - p_b))
        loss_ai = -(y_a * np.log(p_a) + (1.0 - y_a) * np.log(1.0 - p_a))
    else:
        loss_bio = (y_a - pb) ** 2
        loss_ai = (y_a - pa) ** 2
    delta = loss_bio - loss_ai
    scale = float(tau) if tau is not None else max(float(np.std(delta)), 1e-4)
    z = np.clip(delta / scale, -20.0, 20.0)
    # Numerically stable softplus(z) = log(1 + exp(z))
    w = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    return (w / max(float(np.mean(w)), 1e-9)).astype(np.float64)


def compute_generative_residual_weights(
    e2e_seqs,
    bio_seqs,
    feed_critic,
    real_vs_e2e_critic=None,
    device=None,
) -> dict:
    """Two-sided continuous generative residual weights with Two-Triangle real-fidelity gating.

    Uses the exact log-density-ratio residual s*(x) = logit(D(x)) = log(p_E2E(x) / p_bio(x)):
      - Positive side (x ~ G_E2E, s*(x) > 0 -> missing attractions):
            w_pos(x) = softplus(s_e2e(x)) * w_fidelity(x)
        where Two-Triangle real-fidelity weighting (when `real_vs_e2e_critic` is supplied) is:
            w_fidelity(x) = min(1, p_data(x) / p_E2E(x)) = exp(-max(0, -logit(D_{real vs E2E}(x))))
        automatically suppressing G_E2E hallucination artifacts (s_{real vs E2E} < 0) while
        giving full weight (1.0) where G_E2E is faithful or conservative (s_{real vs E2E} >= 0)!
      - Negative side (x ~ G_bio, s*(x) < 0 -> hallucinated repulsions / forbidden syntax):
            w_neg(x) = softplus(-s_bio(x))
        focusing continuously onto sequences that G_bio over-produces and D flags as fake.
    All weights are bounded/linear-tail (avoiding raw density-ratio exp(s*) explosion under
    support mismatch) and mean-normalized to 1.0.
    """
    p_e2e, _, pos_imp_e2e = critic_attributions(feed_critic, e2e_seqs, device=device)
    p_bio, _, pos_imp_bio = critic_attributions(feed_critic, bio_seqs, device=device)

    pe = np.clip(p_e2e.astype(np.float64), 1e-4, 1.0 - 1e-4)
    pb = np.clip(p_bio.astype(np.float64), 1e-4, 1.0 - 1e-4)
    s_e2e = np.log(pe / (1.0 - pe))
    s_bio = np.log(pb / (1.0 - pb))

    # Numerically stable softplus(s) for missing attractions (s > 0 on E2E)
    w_pos = np.log1p(np.exp(-np.abs(s_e2e))) + np.maximum(s_e2e, 0.0)
    # Numerically stable softplus(-s) for hallucinated repulsions (s < 0 on bio)
    ns_bio = -s_bio
    w_neg = np.log1p(np.exp(-np.abs(ns_bio))) + np.maximum(ns_bio, 0.0)

    # Two-Triangle real-fidelity modulation: min(1, p_data / p_E2E) = exp(-max(0, -s_fid))
    # Suppresses G_E2E hallucinations (s_fid < 0) without penalizing faithful/conservative E2E (s_fid >= 0).
    w_fid = np.ones(len(e2e_seqs), dtype=np.float64)
    if real_vs_e2e_critic is not None:
        p_fid, _, _ = critic_attributions(real_vs_e2e_critic, e2e_seqs, device=device)
        pf = np.clip(p_fid.astype(np.float64), 1e-4, 1.0 - 1e-4)
        s_fid = np.log(pf / (1.0 - pf))
        w_fid = np.exp(-np.maximum(0.0, -s_fid))
        w_pos = w_pos * w_fid

    w_pos = w_pos / max(float(np.mean(w_pos)), 1e-9)
    w_neg = w_neg / max(float(np.mean(w_neg)), 1e-9)
    return {
        "w_pos": w_pos,
        "w_neg": w_neg,
        "w_fidelity": w_fid,
        "s_e2e": s_e2e,
        "s_bio": s_bio,
        "pos_imp_e2e": pos_imp_e2e,
        "pos_imp_bio": pos_imp_bio,
    }


def _seqs_to_onehot_tensor(seqs, device):
    """Vectorized DNA -> (N, 4, L) float32 one-hot tensor."""
    import torch

    lut = np.full(128, -1, dtype=np.int8)
    for idx, ch in enumerate("ACGT"):
        lut[ord(ch)] = idx
        lut[ord(ch.lower())] = idx
    N = len(seqs)
    L = len(seqs[0])
    arr = np.zeros((N, 4, L), dtype=np.float32)
    for r, s in enumerate(seqs):
        codes = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        valid = codes >= 0
        pos = np.flatnonzero(valid)
        arr[r, codes[valid], pos] = 1.0
    return torch.from_numpy(arr).to(device)


def extract_missing_motif_continuous_e2e(
    e2e_seqs,
    bio_seqs,
    feed_critic=None,
    bio_model=None,
    ai_adv_weights=None,
    bio_repulsion_weights=None,
    real_vs_e2e_critic=None,
    mode: str = "attract",
    width: int = 8,
    n_restarts: int = 6,
    steps: int = 140,
    lr: float = 0.12,
    l2: float = 1e-3,
    stranded: bool = False,
    min_auroc: float = 0.57,
    min_ic: float = 3.5,
    sim_reject: float = 0.62,
    seed: int = 0,
    device=None,
):
    """Fully continuous, zero-k-mer-discretization two-sided generative motif extractor.

    Learns a differentiable log-odds PWM M in R^{4 x W} directly by gradient ascent on
    the continuous Boltzmann free-energy pooling score:
        z(x) = (1 / beta) * logsumexp_{i, strand}(beta * conv1d(x, M)) + b
    with TWO-SIDED continuous generative residual weights and Two-Triangle real-fidelity gating:
      - `mode="attract"` (default): extracts missing attractions enriched in `e2e_seqs`
        (weighted by `w_pos = softplus(s_e2e) * exp(-|s_{real vs E2E}|)`) vs `bio_seqs`
        (weighted by `w_neg = softplus(-s_bio)` when `feed_critic` or `bio_repulsion_weights`
        is provided, enforcing exact partition-function balance).
      - `mode="repel"`: extracts hallucinated/forbidden features over-produced in `bio_seqs`
        (weighted by `w_neg = softplus(-s_bio)`) vs `e2e_seqs` (weighted by `w_pos`), catching
        negative-residual (`s*(x) < 0`) steric clashes or forbidden syntax invisible to one-sided
        E2E-only extraction.
    Zero k-mer tables, zero Hamming cutoffs, and zero hard probability thresholds.
    """
    import torch
    import torch.nn.functional as F

    if mode not in ("attract", "repel"):
        raise ValueError(f"Unknown mode={mode!r}; expected 'attract' or 'repel'")
    if len(e2e_seqs) < 12 or len(bio_seqs) < 12:
        return None
    L = len(e2e_seqs[0])
    if L < width:
        return None

    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Mask positions already covered by existing motifs in bio_model (if provided)
    existing_probs = []
    if bio_model is not None and getattr(bio_model, "gen_model", None) is not None:
        gm = bio_model.gen_model
        existing_probs = [m["probs"] for m in gm["motifs"]]
        e2e_codes = tm.generate._as_codes(e2e_seqs)
        bio_codes = tm.generate._as_codes(bio_seqs)

        def _valid_window_mask(codes):
            N_s = len(codes)
            L_w = L - width + 1
            cov = np.zeros((N_s, L), dtype=bool)
            for m_idx, mot in enumerate(gm["motifs"]):
                Wm = mot["width"]
                hs = _scan_motif_hits(codes, mot, gm["strong_thrs"][m_idx])
                for r, seq_h in enumerate(hs):
                    for st, _, _ in seq_h:
                        cov[r, max(0, st - 1) : min(L, st + Wm + 1)] = True
            valid = np.ones((N_s, L_w), dtype=bool)
            for r in range(N_s):
                c = codes[r]
                bad = cov[r] | (c >= 4)
                if bad.any():
                    cs = np.concatenate(([0], np.cumsum(bad.astype(np.int32))))
                    valid[r] = (cs[width:] - cs[:-width]) == 0
            return valid

        valid_e2e_np = _valid_window_mask(e2e_codes)
        valid_bio_np = _valid_window_mask(bio_codes)
    else:
        valid_e2e_np = np.ones((len(e2e_seqs), L - width + 1), dtype=bool)
        valid_bio_np = np.ones((len(bio_seqs), L - width + 1), dtype=bool)

    # Two-sided continuous generative residual weights + Two-Triangle real-fidelity gating
    pos_imp_e2e = None
    pos_imp_bio = None
    gen_w = None
    if feed_critic is not None and (ai_adv_weights is None or bio_repulsion_weights is None):
        gen_w = compute_generative_residual_weights(
            e2e_seqs, bio_seqs, feed_critic, real_vs_e2e_critic=real_vs_e2e_critic, device=device
        )
        pos_imp_e2e = gen_w["pos_imp_e2e"]
        pos_imp_bio = gen_w["pos_imp_bio"]

    if ai_adv_weights is not None:
        w_e2e = np.maximum(np.asarray(ai_adv_weights, dtype=np.float64), 0.0)
        if real_vs_e2e_critic is not None:
            p_fid, _, _ = critic_attributions(real_vs_e2e_critic, e2e_seqs, device=device)
            pf = np.clip(p_fid.astype(np.float64), 1e-4, 1.0 - 1e-4)
            w_e2e = w_e2e * np.exp(-np.maximum(0.0, -np.log(pf / (1.0 - pf))))
        w_e2e = w_e2e / max(float(np.mean(w_e2e)), 1e-9)
    elif gen_w is not None:
        w_e2e = gen_w["w_pos"]
    else:
        w_e2e = np.ones(len(e2e_seqs), dtype=np.float64)

    if bio_repulsion_weights is not None:
        w_bio = np.maximum(np.asarray(bio_repulsion_weights, dtype=np.float64), 0.0)
        w_bio = w_bio / max(float(np.mean(w_bio)), 1e-9)
    elif gen_w is not None:
        w_bio = gen_w["w_neg"]
    else:
        w_bio = np.ones(len(bio_seqs), dtype=np.float64)

    # Orient positive vs negative target according to mode ("attract" vs "repel")
    if mode == "attract":
        pos_seqs, neg_seqs = e2e_seqs, bio_seqs
        valid_pos_np, valid_neg_np = valid_e2e_np, valid_bio_np
        w_seq, w_bg = w_e2e, w_bio
        pos_imp = pos_imp_e2e
    else:
        pos_seqs, neg_seqs = bio_seqs, e2e_seqs
        valid_pos_np, valid_neg_np = valid_bio_np, valid_e2e_np
        w_seq, w_bg = w_bio, w_e2e
        pos_imp = pos_imp_bio

    X_pos = _seqs_to_onehot_tensor(pos_seqs, dev)  # (N+, 4, L)
    X_neg = _seqs_to_onehot_tensor(neg_seqs, dev)  # (N-, 4, L)
    valid_pos = torch.from_numpy(valid_pos_np).to(dev)  # (N+, L_w)
    valid_neg = torch.from_numpy(valid_neg_np).to(dev)  # (N-, L_w)
    w_pos_t = torch.from_numpy((w_seq / max(float(np.sum(w_seq)), 1e-9)).astype(np.float32)).to(dev)
    w_neg_t = torch.from_numpy((w_bg / max(float(np.sum(w_bg)), 1e-9)).astype(np.float32)).to(dev)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Continuous multi-restart initialization: half Gaussian noise, half smooth advantage-weighted windows
    K = max(2, int(n_restarts))
    W_init = torch.randn((K, 4, width), device=dev) * 0.25
    n_guided = K // 2
    p_seq_sample = w_seq / max(float(np.sum(w_seq)), 1e-9)
    L_w = L - width + 1
    for k_i in range(n_guided):
        r_idx = int(rng.choice(len(pos_seqs), p=p_seq_sample))
        v_idx = np.flatnonzero(valid_pos_np[r_idx])
        if len(v_idx) == 0:
            continue
        if pos_imp is not None:
            imp_r = np.maximum(pos_imp[r_idx], 0.0)
            win_scores = np.array([float(imp_r[i : i + width].mean()) for i in v_idx], dtype=np.float64)
            ws = win_scores / max(float(np.std(win_scores)), 1e-4)
            ws = ws - np.max(ws)
            pw = np.exp(2.0 * ws)
            pw = pw / max(float(np.sum(pw)), 1e-9)
            st = int(rng.choice(v_idx, p=pw))
        else:
            st = int(rng.choice(v_idx))
        W_init[k_i] = 0.45 * (X_pos[r_idx, :, st : st + width] - 0.25) + 0.12 * torch.randn((4, width), device=dev)

    W = torch.nn.Parameter(W_init)
    b = torch.nn.Parameter(torch.zeros((K,), device=dev))
    opt = torch.optim.Adam([W, b], lr=lr)

    def _boltzmann_pool(X, valid_m, Wc, bias, beta_val):
        s_fwd = F.conv1d(X, Wc).masked_fill(~valid_m[:, None, :], -1e4)  # (N, K, L_w)
        if stranded:
            s_all = s_fwd
        else:
            Wc_rc = torch.flip(Wc, dims=[1, 2])
            s_rev = F.conv1d(X, Wc_rc).masked_fill(~valid_m[:, None, :], -1e4)
            s_all = torch.cat([s_fwd, s_rev], dim=-1)  # (N, K, 2*L_w)
        z = (1.0 / beta_val) * torch.logsumexp(beta_val * s_all, dim=-1) + bias[None, :]
        return z, s_all

    # Anneal inverse temperature beta smoothly: broad scan -> sharp Boltzmann binding energy
    # Weighted on BOTH sides (w_pos_t on target side, w_neg_t on background side)
    for step in range(steps):
        beta_t = 1.5 + 1.5 * (step / max(steps - 1, 1))
        opt.zero_grad(set_to_none=True)
        Wc = W - W.mean(dim=1, keepdim=True)
        z_pos, _ = _boltzmann_pool(X_pos, valid_pos, Wc, b, beta_t)
        z_neg, _ = _boltzmann_pool(X_neg, valid_neg, Wc, b, beta_t)
        loss_pos = (w_pos_t[:, None] * F.softplus(-z_pos)).sum(dim=0)
        loss_neg = (w_neg_t[:, None] * F.softplus(z_neg)).sum(dim=0)
        reg = l2 * (Wc ** 2).mean(dim=(1, 2))
        loss = (loss_pos + loss_neg + reg).sum()
        loss.backward()
        opt.step()

    # Evaluate all restarts and extract continuous Boltzmann-weighted PFMs
    beta_eval = 3.0
    with torch.no_grad():
        Wc = W - W.mean(dim=1, keepdim=True)
        z_pos, s_all_pos = _boltzmann_pool(X_pos, valid_pos, Wc, b, beta_eval)
        z_neg, _ = _boltzmann_pool(X_neg, valid_neg, Wc, b, beta_eval)

        z_pos_np = z_pos.cpu().numpy()
        z_neg_np = z_neg.cpu().numpy()

        # Rank restarts by continuous two-sided weighted discriminative separation
        ranked = []
        y_all = np.concatenate([np.ones(len(pos_seqs)), np.zeros(len(neg_seqs))])
        for k_i in range(K):
            zp = z_pos_np[:, k_i]
            zn = z_neg_np[:, k_i]
            auc = auroc_score(y_all, np.concatenate([zp, zn]))
            w_mean_pos = float(np.sum(w_seq * zp) / max(float(np.sum(w_seq)), 1e-9))
            w_mean_neg = float(np.sum(w_bg * zn) / max(float(np.sum(w_bg)), 1e-9))
            std_neg = max(float(np.std(zn)), 1e-4)
            z_sep = (w_mean_pos - w_mean_neg) / std_neg
            ranked.append((z_sep * max(auc - 0.5, 0.0), k_i, auc, z_sep))
        ranked.sort(key=lambda x: -x[0])

        patches = X_pos.unfold(2, width, 1)  # (N+, 4, L_w, width)
        w_seq_t = torch.from_numpy(w_seq.astype(np.float32)).to(dev)

        for _, k_i, auc, z_sep in ranked:
            if auc < min_auroc:
                continue
            s_k = s_all_pos[:, k_i, :]  # (N+, L_w or 2*L_w)
            p_site = F.softmax(beta_eval * s_k, dim=-1)
            # Continuous excess-binding gate relative to background distribution
            bg_ref = float(np.percentile(z_neg_np[:, k_i], 75))
            gate = torch.sigmoid(2.0 * (z_pos[:, k_i] - bg_ref))
            w_eff = w_seq_t * gate  # (N+,)

            if stranded:
                counts_t = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_site, patches)
            else:
                p_fwd = p_site[:, :L_w]
                p_rev = p_site[:, L_w:]
                c_fwd = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_fwd, patches)
                c_rev = torch.einsum("nl,nblw->bw", w_eff[:, None] * p_rev, patches).flip(dims=[0, 1])
                counts_t = c_fwd + c_rev

            counts = counts_t.cpu().numpy().astype(np.float64) + 0.5
            p_new = _normalize_cols(counts)
            ic_bits = float(np.sum(2.0 + np.sum(p_new * np.log2(np.clip(p_new, 1e-12, 1.0)), axis=0)))
            if ic_bits < min_ic:
                continue
            if mode == "attract" and any(motif_pfm_similarity(p_new, ep) >= sim_reject for ep in existing_probs):
                continue

            bases = "ACGT"
            cons = "".join(bases[int(np.argmax(p_new[:, j]))] for j in range(width))
            tf_tag = ""
            try:
                bm = tm.best_motif(counts)
                if bm and bm.get("score", 0.0) >= 0.45 and bm.get("tf"):
                    tf_tag = f"_{bm['tf']}"
            except Exception:
                pass
            eff_n = float(w_eff.sum().item())
            bg_gate_mean = float(np.sum(w_bg * (1.0 / (1.0 + np.exp(-2.0 * (z_neg_np[:, k_i] - bg_ref))))) / max(float(np.sum(w_bg)), 1e-9))
            pos_gate_mean = float(np.sum(w_seq * (1.0 / (1.0 + np.exp(-2.0 * (z_pos_np[:, k_i] - bg_ref))))) / max(float(np.sum(w_seq)), 1e-9))
            fold_est = (pos_gate_mean + 1e-3) / (bg_gate_mean + 1e-3)
            prefix = "ContExtracted" if mode == "attract" else "ContHallucRepel"
            return {
                "name": f"{prefix}_{cons}{tf_tag}",
                "counts": counts,
                "discovery_stats": {
                    "method": "continuous_boltzmann_pwm",
                    "mode": mode,
                    "sign": +1 if mode == "attract" else -1,
                    "real_fidelity_gated": real_vs_e2e_critic is not None,
                    "consensus": cons,
                    "k": width,
                    "auroc": round(float(auc), 4),
                    "ic_bits": round(ic_bits, 2),
                    "fold": round(float(fold_est), 2),
                    "z": round(float(z_sep), 2),
                    "eff_weighted_instances": round(eff_n, 1),
                    "tf_match": tf_tag.lstrip("_") or None,
                },
            }
    return None


def extract_missing_motif_from_e2e_feed(
    e2e_seqs,
    bio_seqs,
    feed_critic,
    bio_model,
    k_values=(8, 7, 6),
    stranded=False,
    min_fold=1.7,
    min_count=20,
    sim_reject=0.62,
    device=None,
):
    """Multi-scale attribution-guided missing motif detector on the E2E feed (k=6,7,8).

    Masks out positions already covered by existing motifs in `bio_model`, scores candidate
    6/7/8-mers in high-attribution E2E windows vs G_bio, extends 6/7-mer seeds to 8 bp via
    aligned flanking bases in `e2e_seqs`, checks novelty against existing motifs via
    `motif_pfm_similarity`, and optionally annotates the best TF match via `motifscan.best_motif`.
    """
    gm = bio_model.gen_model
    e2e_codes = tm.generate._as_codes(e2e_seqs)
    bio_codes = tm.generate._as_codes(bio_seqs)

    def _existing_masks(codes):
        masks = [np.zeros(len(c), dtype=bool) for c in codes]
        for m_idx, mot in enumerate(gm["motifs"]):
            W = mot["width"]
            hs = _scan_motif_hits(codes, mot, gm["strong_thrs"][m_idx])
            for r, seq_h in enumerate(hs):
                for st, _, _ in seq_h:
                    masks[r][max(0, st - 1) : min(len(codes[r]), st + W + 1)] = True
        return masks

    e2e_masks = _existing_masks(e2e_codes)
    bio_masks = _existing_masks(bio_codes)
    existing_probs = [m["probs"] for m in gm["motifs"]]

    probs, _, pos_imp = critic_attributions(feed_critic, e2e_seqs, device=device)
    # Continuous critic log-odds advantage weights across ALL sequences (no hard discrete cutoff!)
    p_clip = np.clip(probs.astype(np.float64), 1e-4, 1.0 - 1e-4)
    logits = np.log(p_clip / (1.0 - p_clip))
    w_seq = np.log1p(np.exp(-np.abs(logits))) + np.maximum(logits, 0.0)
    w_seq = w_seq / max(float(np.mean(w_seq)), 1e-9)
    total_w = float(np.sum(w_seq))
    scale = total_w / max(len(bio_seqs), 1)

    bases = "ACGT"
    b2i = {b: i for i, b in enumerate(bases)}

    candidates = []
    for k in k_values:
        attr_scores = Counter()
        e2e_cnt = Counter()
        for r in range(len(e2e_seqs)):
            wr = float(w_seq[r])
            if wr < 0.05:
                continue
            s = e2e_seqs[r]
            mk = e2e_masks[r]
            imp = pos_imp[r]
            L = len(s)
            for i in range(L - k + 1):
                if mk[i : i + k].any():
                    continue
                sub = s[i : i + k]
                if "N" in sub:
                    continue
                ck = _canon_kmer(sub, stranded=stranded)
                w_imp = wr * float(np.sum(np.maximum(imp[i : i + k], 0.0)))
                e2e_cnt[ck] += wr
                attr_scores[ck] += w_imp

        bio_cnt = Counter()
        for r, s in enumerate(bio_seqs):
            mk = bio_masks[r]
            L = len(s)
            for i in range(L - k + 1):
                if mk[i : i + k].any():
                    continue
                sub = s[i : i + k]
                if "N" in sub:
                    continue
                bio_cnt[_canon_kmer(sub, stranded=stranded)] += 1

        # Prefer stronger fold for shorter k (6-mers have higher background rate)
        fold_req = min_fold if k >= 7 else max(1.45, min_fold - 0.2)
        z_req = 4.0 if k >= 7 else 5.0
        for ck, c_e in e2e_cnt.items():
            if c_e < min_count:
                continue
            c_b = bio_cnt.get(ck, 0) * scale
            fold = (c_e + 1.0) / (c_b + 1.0)
            z = (c_e - c_b) / math.sqrt(c_b + 2.0)
            if fold < fold_req or z < z_req:
                continue
            # Slight bonus for longer specific seeds (8 > 7 > 6)
            sc = float(attr_scores[ck]) * math.log(fold) * min(z, 30.0) * (1.0 + 0.15 * (k - 6))
            candidates.append((sc, k, ck, int(c_e), round(c_b, 2), round(fold, 2), round(z, 2)))

    candidates.sort(key=lambda x: -x[0])

    # Build aligned PFM (width 8, extending 6/7-mers by 1 bp flanks) for top novel candidate
    for _, k, seed_k, c_e, c_b, fold, z in candidates[:15]:
        flank = (8 - k) // 2
        W_out = k + 2 * flank  # 8 for k=8 or k=6; 7 for k=7
        counts = np.full((4, W_out), 0.5, dtype=float)
        n_inst = 0
        rc_seed = _rc_str(seed_k)
        max_mm = 1 if k >= 7 else 0
        for r, s in enumerate(e2e_seqs):
            wr = float(w_seq[r])
            mk = e2e_masks[r]
            L = len(s)
            i = flank
            while i <= L - k - flank:
                if mk[i : i + k].any():
                    i += 1
                    continue
                sub = s[i : i + k]
                ext = s[i - flank : i + k + flank]
                if "N" in ext:
                    i += 1
                    continue
                if _hamming(sub, seed_k) <= max_mm:
                    for j, ch in enumerate(ext):
                        counts[b2i[ch], j] += wr
                    n_inst += 1
                    i += k
                elif (not stranded) and _hamming(sub, rc_seed) <= max_mm:
                    rext = _rc_str(ext)
                    for j, ch in enumerate(rext):
                        counts[b2i[ch], j] += wr
                    n_inst += 1
                    i += k
                else:
                    i += 1
        if n_inst < min_count:
            continue
        p_new = _normalize_cols(counts)
        if any(motif_pfm_similarity(p_new, ep) >= sim_reject for ep in existing_probs):
            continue
        # Optional TF family annotation via motifscan.best_motif
        tf_tag = ""
        try:
            bm = tm.best_motif(counts)
            if bm and bm.get("score", 0.0) >= 0.45 and bm.get("tf"):
                tf_tag = f"_{bm['tf']}"
        except Exception:
            pass
        return {
            "name": f"Extracted_{seed_k}{tf_tag}",
            "counts": counts,
            "discovery_stats": {
                "seed": seed_k,
                "k": k,
                "e2e_count": c_e,
                "bio_exp": c_b,
                "fold": fold,
                "z": z,
                "n_aligned_instances": n_inst,
                "tf_match": tf_tag.lstrip("_") or None,
            },
        }
    return None


def detect_adm_dinucleotide_from_e2e_feed(e2e_seqs, bio_seqs, bio_model, mi_thr=0.07, g_thr=18.0):
    """Detect adjacent-dinucleotide couplings in E2E feed inside existing PWM motifs.

    Tests every step j -> j+1 of every PWM motif via mutual information & G-test comparing
    E2E feed instances vs G_bio (which has zero dinucleotide coupling for PWMs).
    Returns list of (motif_idx, adm_dict, max_mi, coupled_steps) for motifs exceeding thresholds.
    """
    gm = bio_model.gen_model
    e2e_codes = tm.generate._as_codes(e2e_seqs)
    upgrades = []

    for m_idx, mot in enumerate(gm["motifs"]):
        if mot["kind"] == "adm":
            continue
        W = mot["width"]
        if W < 2:
            continue
        hs = _scan_motif_hits(e2e_codes, mot, gm["strong_thrs"][m_idx])
        insts = []
        for r, seq_h in enumerate(hs):
            c = e2e_codes[r]
            for st, sd, _ in seq_h:
                w = c[st : st + W]
                if (w < 4).all():
                    insts.append((3 - w[::-1]) if sd == 1 else w)
        if len(insts) < 60:
            continue
        arr = np.stack(insts, axis=0)  # (K, W)
        K = len(arr)

        mono = np.zeros((4, W), dtype=float)
        for j in range(W):
            mono[:, j] = (np.bincount(arr[:, j], minlength=4) + 0.5) / (K + 2.0)

        trans = np.zeros((16, W - 1), dtype=float)
        coupled_steps = []
        max_mi = 0.0
        for j in range(W - 1):
            # Joint 4x4 count matrix
            idx_di = arr[:, j].astype(int) * 4 + arr[:, j + 1].astype(int)
            obs = np.bincount(idx_di, minlength=16).reshape(4, 4).astype(float)
            p_joint = (obs + 0.25) / (K + 4.0)
            p_ind = np.outer(p_joint.sum(axis=1), p_joint.sum(axis=0))
            mi = float(np.sum(p_joint * np.log2(np.maximum(p_joint, 1e-12) / np.maximum(p_ind, 1e-12))))
            g_stat = 2.0 * K * mi * math.log(2.0)
            if mi > max_mi:
                max_mi = mi
            if mi >= mi_thr and g_stat >= g_thr:
                coupled_steps.append((j, round(mi, 4), round(g_stat, 1)))
                # Dirichlet-shrunk conditional P(b|a) toward independent mono[:, j+1]
                prior_n = 2.0
                cond = (obs + prior_n * mono[:, j + 1][None, :]) / (obs.sum(axis=1, keepdims=True) + prior_n)
                trans[:, j] = cond.ravel()
            else:
                # Denoised: exact independent mononucleotide product (ADMC2 principle!)
                cond = np.tile(mono[:, j + 1][None, :], (4, 1))
                trans[:, j] = cond.ravel()

        if coupled_steps:
            upgrades.append((m_idx, {"mono": mono, "trans": trans}, max_mi, coupled_steps))
    return upgrades


def diagnose_and_upgrade_step(
    bio_model,
    e2e_feed,
    e2e_val,
    feed_critic,
    train_seqs,
    val_seqs,
    anchors_train=None,
    anchors_val=None,
    train_y=None,
    val_y=None,
    stranded=False,
    available_struct3d=None,
    real_vs_e2e_critic=None,
    round_idx=1,
    seed=0,
    device=None,
):
    """Run one autonomous Adversarial Self-Abstractor step fed by G_E2E.

    1. Diagnoses the largest discrepancy between E2E feed (G_E2E) and G_bio across:
       missing motifs, spacing/orientation/co-occurrence syntax, TSS/anchor positioning,
       Boltzmann/Fermi-Dirac affinity, ADM dinucleotides, and 3D structural priors.
    2. Proposes prioritized candidate upgrades.
    3. Tests the top candidate(s) with a reversible validation gate (accept only if E2E-vs-bio
       validation AUROC drops closer to 0.50 or validation expression R^2 improves).
    """
    L = len(train_seqs[0])
    bio_gen_tr = bio_model.generate(len(e2e_feed), seed=seed + 11, length=L)["sequences"]
    bio_gen_va = bio_model.generate(len(e2e_val), seed=seed + 12, length=L)["sequences"]

    # Current validation AUROC on E2E feed vs G_bio (note: zero touch of real test split!)
    _, cur_info = train_critic(
        e2e_feed, bio_gen_tr, e2e_val, bio_gen_va,
        stranded=stranded, epochs=10, seed=seed, device=device,
    )
    cur_val_auc = cur_info["val_auroc"]
    cur_val_r = None
    if train_y is not None and val_y is not None:
        bio_model.fit_expression(train_seqs, train_y, anchors=anchors_train)
        cur_val_r = pearson_r(val_y, bio_model.predict_expression(val_seqs, anchors=anchors_val))

    # Run all diagnostics on E2E feed vs G_bio
    cmp_e2e = compare_syntax_sequences(
        e2e_feed, bio_gen_tr, bio_model.gen_model,
        real_anchors=anchors_train[: len(e2e_feed)] if anchors_train is not None else None,
        gen_anchors=anchors_train[: len(bio_gen_tr)] if anchors_train is not None else None,
    )
    candidates = []

    # Diagnostic 0a: Position-specific base composition (e.g. TSS/Inr Y_{-1}R_{+1}, core-promoter profile)
    pos_max_diff = cmp_e2e.get("pos_composition", {}).get("max_abs_diff", 0.0)
    if (not bio_model.position_specific_bg) and pos_max_diff > 0.06:
        candidates.append((pos_max_diff * 40.0, "enable_position_specific_bg", {
            "max_abs_diff": round(pos_max_diff, 4),
            "peak_pos": cmp_e2e.get("pos_composition", {}).get("peak_pos", -1),
        }))

    # Diagnostic 0b: Per-sequence GC heterogeneity (single Markov vs GC-stratified Mixture-of-Markov)
    gc_ks = cmp_e2e["gc"].get("gc_ks", 0.0)
    gc_std_r = cmp_e2e["gc"].get("real_std", 0.0)
    gc_std_g = cmp_e2e["gc"].get("generated_std", 0.0)
    if bio_model.bg_components == 1 and (not np.isnan(gc_ks)) and gc_ks > 0.055 and gc_std_r > gc_std_g + 0.01:
        candidates.append((gc_ks * 18.0, "enable_bg_mixture", {
            "gc_ks": round(gc_ks, 4),
            "e2e_gc_std": round(gc_std_r, 4),
            "bio_gc_std": round(gc_std_g, 4),
        }))

    # Diagnostic A: Missing motif from E2E critic attributions
    # Prefer fully continuous zero-k-mer Boltzmann PWM extraction first (catches both sharp AND degenerate motifs);
    # keep continuous-weighted k-mer extractor as fallback if continuous filter finds no novel motif.
    cand_motif = extract_missing_motif_continuous_e2e(
        e2e_feed, bio_gen_tr, feed_critic=feed_critic, bio_model=bio_model,
        real_vs_e2e_critic=real_vs_e2e_critic,
        width=8, stranded=stranded, seed=seed, device=device,
    )
    if cand_motif is None:
        cand_motif = extract_missing_motif_from_e2e_feed(
            e2e_feed, bio_gen_tr, feed_critic, bio_model, k_values=(8, 7, 6), stranded=stranded, device=device
        )
    if cand_motif is not None:
        fold = cand_motif["discovery_stats"]["fold"]
        candidates.append((fold * 2.0, "add_motif", cand_motif))

    # Diagnostic B: Pairwise spacing / orientation / co-occurrence syntax
    syn_js = cmp_e2e["syntax"]["mean_spacing_ori_js"]
    cooc_mae = cmp_e2e["cooccurrence"]["corr_mae"]
    if not bio_model.use_syntax:
        sev = (0.0 if np.isnan(syn_js) else syn_js * 6.0) + cooc_mae * 5.0
        if sev > 0.4:
            candidates.append((sev, "enable_syntax", {"syn_js": syn_js, "cooc_mae": cooc_mae}))
    elif not bio_model.use_weak_smoothing:
        sev = (0.0 if np.isnan(syn_js) else syn_js * 4.0) + 0.8
        candidates.append((sev, "enable_weak_smoothing", {"syn_js": syn_js}))

    # Diagnostic C: Anchor / TSS positional distribution
    anc_js_vals = [v["anchor_js"] for v in cmp_e2e["sites"].values() if not np.isnan(v["anchor_js"])]
    max_anc_js = max(anc_js_vals) if anc_js_vals else 0.0
    if (not bio_model.use_anchor) and max_anc_js > 0.12:
        candidates.append((max_anc_js * 6.0, "enable_anchor", {"max_anchor_js": round(max_anc_js, 4)}))

    # Diagnostic D: Affinity distribution mismatch (raw PFM -> Fermi-Dirac / Boltzmann)
    aff_ks_vals = [v["affinity_ks"] for v in cmp_e2e["sites"].values() if not np.isnan(v["affinity_ks"])]
    max_aff_ks = max(aff_ks_vals) if aff_ks_vals else 0.0
    if bio_model.affinity_mode == "pfm" and max_aff_ks > 0.035:
        candidates.append((max_aff_ks * 10.0, "upgrade_affinity_fermi_dirac", {"max_aff_ks": round(max_aff_ks, 4)}))

    # Diagnostic E: Adjacent-dinucleotide ADM coupling in E2E feed
    adm_ups = detect_adm_dinucleotide_from_e2e_feed(e2e_feed, bio_gen_tr, bio_model)
    if adm_ups:
        top_mi = max(u[2] for u in adm_ups)
        candidates.append((top_mi * 8.0, "upgrade_adm", {"upgrades": adm_ups, "top_mi": round(top_mi, 4)}))

    # Diagnostic F: 3D structural prior (.pfmc2/.admc2) if available and not yet enabled
    if (not bio_model.use_struct3d) and available_struct3d:
        candidates.append((1.2, "enable_struct3d", {"n_struct": len(available_struct3d)}))

    candidates.sort(key=lambda x: -x[0])

    # Try candidates in priority order with reversible validation gate
    for sev, action, payload in candidates:
        trial = copy.deepcopy(bio_model)
        desc = ""
        if action == "enable_position_specific_bg":
            trial.position_specific_bg = True
            desc = (
                f"Upgrade stationary Markov -> position-specific order-1 ADM background "
                f"(E2E pos base max_diff={payload['max_abs_diff']} at pos {payload['peak_pos']})"
            )
        elif action == "enable_bg_mixture":
            trial.bg_components = 6
            desc = (
                f"Upgrade homogeneous Markov -> 6-component GC-stratified Mixture-of-Markov "
                f"(E2E gc_std={payload['e2e_gc_std']} vs bio={payload['bio_gc_std']}, gc_ks={payload['gc_ks']})"
            )
        elif action == "add_motif":
            trial.motifs.append(payload)
            desc = f"Add E2E-extracted motif {payload['name']} (k={payload['discovery_stats']['k']}, fold={payload['discovery_stats']['fold']}, z={payload['discovery_stats']['z']})"
        elif action == "enable_syntax":
            trial.use_syntax = True
            trial.use_weak_smoothing = True
            trial.cooccurrence = "parametric"
            desc = f"Enable genint-syntax (spacing+orientation+Ising co-occurrence+weak smoothing; E2E syn_js={payload['syn_js']:.3f})"
        elif action == "enable_weak_smoothing":
            trial.use_weak_smoothing = True
            desc = f"Enable weak-match hierarchical smoothing (E2E syn_js={payload['syn_js']:.3f})"
        elif action == "enable_anchor":
            trial.use_anchor = True
            desc = f"Enable two-scale TSS/anchor positioning (E2E max_anchor_js={payload['max_anchor_js']:.3f})"
        elif action == "upgrade_affinity_fermi_dirac":
            trial.affinity_mode = "fermi_dirac"
            desc = f"Upgrade PFM -> deconvolved Fermi-Dirac affinity model (E2E max_aff_ks={payload['max_aff_ks']:.3f})"
        elif action == "upgrade_adm":
            names_up = []
            for m_idx, adm_d, mi_val, steps in payload["upgrades"]:
                trial.motifs[m_idx] = dict(trial.motifs[m_idx])
                trial.motifs[m_idx]["adm"] = adm_d
                names_up.append(f"{trial.motifs[m_idx]['name']}(MI={mi_val:.2f})")
            desc = "Upgrade PWM -> denoised ADM for " + ", ".join(names_up)
        elif action == "enable_struct3d":
            trial.use_struct3d = True
            for m in trial.motifs:
                if m["name"] in available_struct3d:
                    m["struct3d"] = available_struct3d[m["name"]]
            desc = f"Enable TFin3D 3D steric/grazing structural prior ({payload['n_struct']} motifs)"

        trial.fit_generative(train_seqs, anchors=anchors_train)
        t_gen_tr = trial.generate(len(e2e_feed), seed=seed + 11, length=L)["sequences"]
        t_gen_va = trial.generate(len(e2e_val), seed=seed + 12, length=L)["sequences"]
        _, t_info = train_critic(
            e2e_feed, t_gen_tr, e2e_val, t_gen_va,
            stranded=stranded, epochs=10, seed=seed, device=device,
        )
        new_val_auc = t_info["val_auroc"]
        new_val_r = None
        if train_y is not None and val_y is not None:
            trial.fit_expression(train_seqs, train_y, anchors=anchors_train)
            new_val_r = pearson_r(val_y, trial.predict_expression(val_seqs, anchors=anchors_val))

        auc_gain = cur_val_auc - new_val_auc  # positive = critic got closer to 0.50!
        r_gain = (new_val_r - cur_val_r) if (new_val_r is not None and cur_val_r is not None) else 0.0
        # Adaptive finite-sample selection guard (Theorem 5.1: scales with sqrt(log(2 + round) / N_val))
        sel_guard = max(0.005, 0.20 * float(np.sqrt(np.log(2.0 + round_idx) / max(len(e2e_val), 1))))
        accepted = (auc_gain > sel_guard) or (r_gain > sel_guard)

        if accepted:
            return trial, {
                "accepted": True,
                "action": action,
                "description": desc,
                "adaptive_guard": round(sel_guard, 4),
                "val_e2e_auc_before": round(cur_val_auc, 4),
                "val_e2e_auc_after": round(new_val_auc, 4),
                "val_expr_r_before": round(cur_val_r, 4) if cur_val_r is not None else None,
                "val_expr_r_after": round(new_val_r, 4) if new_val_r is not None else None,
            }

    return bio_model, {
        "accepted": False,
        "action": "stop",
        "description": "No further candidate upgrade improved validation critic AUROC or expression r.",
        "val_e2e_auc_before": round(cur_val_auc, 4),
        "val_e2e_auc_after": round(cur_val_auc, 4),
        "val_expr_r_before": round(cur_val_r, 4) if cur_val_r is not None else None,
        "val_expr_r_after": round(cur_val_r, 4) if cur_val_r is not None else None,
    }


# --------------------------------------------------------------------------- 2b. Downward MDL Compression (DNA)

def compress_dna_motifs_step(
    bio_model,
    e2e_feed,
    e2e_val,
    train_seqs,
    stranded=False,
    seed=0,
    device=None,
):
    """Downward MDL compression pass for DNA biophysical models (GENERAL_LEARNING_PRINCIPLE §2.1):
    Tests pruning the rarest/weakest motif and accepts if validation critic AUROC does not degrade (> +0.002).
    """
    if len(bio_model.motifs) <= 1:
        return bio_model, {"accepted": False, "action": "compress_skip", "pruned_motif": None}

    L = len(train_seqs[0])
    cur_gen_tr = bio_model.generate(len(e2e_feed), seed=seed + 1, length=L)["sequences"]
    cur_gen_va = bio_model.generate(len(e2e_val), seed=seed + 2, length=L)["sequences"]
    _, cur_info = train_critic(e2e_feed, cur_gen_tr, e2e_val, cur_gen_va, stranded=stranded, epochs=8, seed=seed, device=device)
    cur_auc = cur_info["val_auroc"]

    gm = bio_model.gen_model
    counts = np.asarray(gm.get("cooccurrence", {}).get("p_single", np.ones(len(bio_model.motifs))), dtype=float)
    weak_idx = int(np.argmin(counts))
    weak_name = bio_model.names[weak_idx]

    trial = bio_model.clone()
    trial.motifs.pop(weak_idx)
    trial.names.pop(weak_idx)
    trial.fit_generative(train_seqs)
    t_gen_tr = trial.generate(len(e2e_feed), seed=seed + 11, length=L)["sequences"]
    t_gen_va = trial.generate(len(e2e_val), seed=seed + 12, length=L)["sequences"]
    _, t_info = train_critic(e2e_feed, t_gen_tr, e2e_val, t_gen_va, stranded=stranded, epochs=8, seed=seed, device=device)
    new_auc = t_info["val_auroc"]

    if new_auc <= cur_auc + 0.002:
        return trial, {
            "accepted": True,
            "action": f"prune_motif:{weak_name}",
            "pruned_motif": weak_name,
            "val_e2e_auc_before": round(cur_auc, 4),
            "val_e2e_auc_after": round(new_auc, 4),
        }
    return bio_model, {
        "accepted": False,
        "action": "compress_keep_all",
        "pruned_motif": None,
        "val_e2e_auc_before": round(cur_auc, 4),
        "val_e2e_auc_after": round(new_auc, 4),
    }


# --------------------------------------------------------------------------- 3. Optimal Experimental Design Advisor

def advise_optimal_experiments(
    bio_model,
    e2e_gen,
    f_bb1=None,
    f_bb2=None,
    seq_length=100,
    anchor_val=None,
    n_candidates_per_pair=24,
    n_e2e_pool=800,
    seed=0,
    device=None,
):
    """Design and rank large-scale follow-up experiments to maximally improve BOTH models.

    Uses generative design + 2-black-box epistemic triage:
      - If |f_BB1 - f_BB2| is small AND |f_E2E - f_bio| is large -> EXTRACTION_TARGET
        (both black boxes agree on a real pattern missing from G_bio/f_bio -> code it!)
      - If |f_BB1 - f_BB2| is large OR biophysical posterior variance Var(psi_AB(d, o)) is high
        -> EXPERIMENT_TARGET (data is insufficient -> run targeted MPRA/STARR-seq/CAP-SELEX!).

    Returns dict with ranked recommendations and designed candidate oligo sequences.
    """
    rng = np.random.default_rng(seed)
    gm = bio_model.gen_model
    motifs = gm["motifs"]
    names = gm["names"]
    M = len(motifs)
    sp = gm["spacing"]
    post_var = sp["post_var"]
    d_vals = sp["d_vals"]
    has_expr = (f_bb1 is not None) and (f_bb2 is not None) and (bio_model.expr_weights is not None)

    def _score_probes(probe_seqs):
        if not has_expr or not probe_seqs:
            return np.zeros(len(probe_seqs)), np.zeros(len(probe_seqs)), np.zeros(len(probe_seqs))
        p1 = predict_expression(f_bb1, probe_seqs, device=device)
        p2 = predict_expression(f_bb2, probe_seqs, device=device)
        anc_arr = np.full(len(probe_seqs), float(anchor_val)) if anchor_val is not None else None
        pb = bio_model.predict_expression(probe_seqs, anchors=anc_arr)
        epistemic = np.abs(p1 - p2)
        ai_vs_bio = np.abs(0.5 * (p1 + p2) - pb)
        return epistemic, ai_vs_bio, pb

    # Helper: synthesize a clean neutral Markov background sequence with planted motif(s)
    from tss_motif.generate import _bridge, decode

    def _design_pair_probes(a, b, d, o, n_probes=8):
        Wa, Wb = motifs[a]["width"], motifs[b]["width"]
        span = Wa + d + Wb
        if span >= seq_length - 4 or d < -min(Wa, Wb) + 1:
            return []
        sd1, sd2 = o // 2, o % 2
        fx = np.full((n_probes, seq_length), 4, dtype=np.uint8)
        for i in range(n_probes):
            st1 = int(rng.integers(4, max(5, seq_length - span - 4)))
            st2 = st1 + Wa + d
            ba = _sample_single_site_bases(rng, motifs[a], gm["affinities"][a], gm["base_freq"], gm["bg_trans"])
            bb = _sample_single_site_bases(rng, motifs[b], gm["affinities"][b], gm["base_freq"], gm["bg_trans"])
            if sd1:
                ba = (3 - ba[::-1]).astype(np.uint8)
            if sd2:
                bb = (3 - bb[::-1]).astype(np.uint8)
            fx[i, st1 : st1 + Wa] = ba
            if d >= 0:
                fx[i, st2 : st2 + Wb] = bb
            else:
                fx[i, st1 + Wa : st2 + Wb] = bb[-d:]
        codes = _bridge(rng, seq_length, fx, gm["pi"], gm["T"])
        return decode(codes)

    recommendations = []
    designed_library = []  # list of (priority_score, tag, sequence)

    # 1. Pairwise spacing & orientation sweep candidates (short-range d in [-2, 16])
    ori_names = ("++", "+-", "-+", "--")
    short_d = [int(d) for d in d_vals if -2 <= d <= 16]
    for a in range(M):
        for b in range(a if not bio_model.stranded else 0, M):
            # Pick top-uncertainty & structural-grazing spacings for this pair
            cell_scores = []
            for d in short_d:
                di = d - sp["d_min"]
                for o in range(4):
                    pv = float(post_var[a, b, di, o])
                    s3 = abs(float(sp["psi0_struct"][a, b, di, o])) if sp["has_struct"][a] and sp["has_struct"][b] else 0.0
                    cell_scores.append((pv * (1.0 + 0.5 * s3), d, o, pv))
            cell_scores.sort(reverse=True)
            top_cells = cell_scores[: max(4, n_candidates_per_pair // 4)]
            probes = []
            for _, d, o, pv in top_cells:
                probes.extend(_design_pair_probes(a, b, d, o, n_probes=4))
            if not probes:
                continue
            ep, ab, _ = _score_probes(probes)
            mean_pv = float(np.mean([c[3] for c in top_cells]))
            mean_ep = float(np.mean(ep))
            mean_ab = float(np.mean(ab))
            # Triage: high epistemic disagreement or high posterior variance -> EXPERIMENT; else if ab >> ep -> EXTRACTION
            triage = "EXPERIMENT_TARGET" if (mean_ep > 0.15 or mean_pv > 0.25 or not has_expr) else (
                "EXTRACTION_TARGET" if mean_ab > 2.0 * max(mean_ep, 0.02) else "LOW_PRIORITY"
            )
            priority = mean_ep * 2.0 + mean_ab * 1.0 + 0.5 * math.sqrt(mean_pv)
            d_list = sorted({c[1] for c in top_cells})
            recommendations.append({
                "assay": "Spacing/Orientation MPRA or CAP-SELEX",
                "target": f"{names[a]} + {names[b]} (d={d_list[:6]})",
                "triage": triage,
                "priority_score": round(priority, 4),
                "epistemic_bb1_vs_bb2": round(mean_ep, 4),
                "disagreement_ai_vs_bio": round(mean_ab, 4),
                "biophys_post_var": round(mean_pv, 4),
            })
            for s, e_s, ab_s in zip(probes, ep, ab):
                designed_library.append((float(e_s * 2.0 + ab_s + 0.5 * math.sqrt(mean_pv)), f"pair:{names[a]}_{names[b]}", s))

    # 2. Affinity titration candidates per motif (strong / moderate / weak)
    for m in range(M):
        W = motifs[m]["width"]
        if W >= seq_length - 6:
            continue
        aff = gm["affinities"][m]
        probes = []
        for beta_scale in (0.45, 0.75, 1.15):
            aff_tmp = dict(aff, beta=max(0.25, aff["beta"] * beta_scale))
            fx = np.full((6, seq_length), 4, dtype=np.uint8)
            for i in range(6):
                st = int(rng.integers(5, seq_length - W - 5))
                fx[i, st : st + W] = _sample_single_site_bases(rng, motifs[m], aff_tmp, gm["base_freq"], gm["bg_trans"])
            probes.extend(decode(_bridge(rng, seq_length, fx, gm["pi"], gm["T"])))
        ep, ab, _ = _score_probes(probes)
        mean_ep, mean_ab = float(np.mean(ep)), float(np.mean(ab))
        # Uncertainty proxy: fewer observed excess sites => higher (beta, mu) uncertainty
        eff_n = float(gm["soft_counts"][:, m].sum())
        aff_unc = 1.0 / math.sqrt(eff_n + 5.0)
        priority = mean_ep * 2.0 + mean_ab * 1.0 + aff_unc
        triage = "EXPERIMENT_TARGET" if (mean_ep > 0.12 or eff_n < 100) else (
            "EXTRACTION_TARGET" if mean_ab > 2.0 * max(mean_ep, 0.02) else "LOW_PRIORITY"
        )
        recommendations.append({
            "assay": "Affinity Titration MPRA / Fiber-SELEX",
            "target": f"{names[m]} (beta={aff['beta']:.2f}, eff_n={eff_n:.0f})",
            "triage": triage,
            "priority_score": round(priority, 4),
            "epistemic_bb1_vs_bb2": round(mean_ep, 4),
            "disagreement_ai_vs_bio": round(mean_ab, 4),
            "biophys_post_var": round(aff_unc, 4),
        })
        for s, e_s, ab_s in zip(probes, ep, ab):
            designed_library.append((float(e_s * 2.0 + ab_s + aff_unc), f"aff:{names[m]}", s))

    # 3. E2E counterfactual pool ranked by 2-black-box epistemic disagreement (active learning pool)
    if e2e_gen is not None and has_expr:
        e2e_pool = e2e_gen.sample(n_e2e_pool, seq_length, seed=seed + 777, device=device)
        ep, ab, _ = _score_probes(e2e_pool)
        for s, e_s, ab_s in zip(e2e_pool, ep, ab):
            designed_library.append((float(e_s * 2.5 + ab_s * 1.0), "e2e_active_probe", s))

    recommendations.sort(key=lambda r: -r["priority_score"])
    designed_library.sort(key=lambda x: -x[0])

    return {
        "recommendations": recommendations[:15],
        "designed_sequences": [s for (_, _, s) in designed_library],
        "designed_metadata": [(round(sc, 4), tag) for (sc, tag, _) in designed_library],
    }
