r"""Track AJ — "The Dig Dug Point": Multi-Minima Model-Size Landscape (k), End-to-End vs. Features-First,
and Systematic Benchmark of 6 Neural Feature Injectors (+ Decoy Prior Safety Test)
========================================================================================================
Uses "the Dig Dug point" — a rare, high-structure iconic arcade regime (8% Dig Dug) embedded inside an
abundant classical background (46% Mozart + 46% Vivaldi) — as a controlled testbed to investigate:

  1. MULTI-MINIMA LANDSCAPE OVER MODEL SIZE k (100 -> 400,000 params):
       Sweeps both Features-First (Autoseed transposition-invariant motif bank + compact readout) and
       End-to-End Neural GRU models across 7 model scales on:
         - Global Held-Out Predictive Loss (bits/note) & Total MDL (bits)
         - Rare "Dig Dug Point" Held-Out Loss (unseen transposed/varied Dig Dug passages!)
         - OOD Transposition-Shift (+5/-4 semitone) Catastrophic Error (testing invariance vs memorization!)
       Explicitly tests for TWO distinct minima in model size k:
         * Valley 1 (Small k ~ 300-1,500p): Low-bandwidth Features-First minimum (minimum MDL, zero OOD collapse!)
         * Middle Barrier / Interpolation Peak (k ~ 5k-40k): Unstructured E2E struggles on rare & OOD!
         * Valley 2 (Large k ~ 150k-400k): Overparameterized E2E improves abundant classical average, yet
           check honestly whether it still degrades on Rare Dig Dug, OOD transposition, and Total MDL!

  2. SYSTEMATIC BENCHMARK OF 6 FEATURE INJECTORS (3 seeds each on RTX 3060 GPU):
       Injects discovered Autoseed transposition-invariant features (Mozart/Vivaldi/DigDug positive excess
       + negative avoided motifs) into the same E2E neural backbone (~42k params) via 6 mechanisms:
         - Inj-0: Pure End-to-End (No Injection baseline)
         - Inj-1: Naive Early Concatenation (`[e_t ; f_t]` into GRU input)
         - Inj-2: Soft-Anchored Convolutional Filter Bank (warm-started & L2-anchored to Autoseed motifs, `EKI` style)
         - Inj-3: FiLM Multiplicative Gating (`h' = (1 + gamma(f_t)) * h + beta(f_t)`)
         - Inj-4: Low-Bandwidth Residual Logit-Skip (`logit = logit_autoseed + alpha * logit_neural`)
         - Inj-5: Dual-Sign Rare-Gated Highway (Positive+Negative Autoseed Logit-Skip + FiLM Context Gate)
         - Inj-Decoy: Invalid/Permuted Garbage Features into Inj-4/Inj-5 (verifying safe prior rejection!)
       Measures Global Loss, Rare Dig Dug Loss, OOD Transposition Loss, Rare Dig Dug Detection AUROC,
       AND Feature Survival Index (ablation delta proving SGD actually uses the injected features!).
"""
import glob
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_track_ag_joint_motifs_mixtype_c64_sid import (
    build_digdug_authentic_joint_blocks,
    extract_joint_bar_blocks_from_midi,
)

MIDI_CANON = "/home/agy/.gemini/antigravity-cli/scratch/midi_canon"
OUT_DIR    = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_aj_digdug_minima_injectors"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Token vocabulary: absolute MIDI pitch [48..95] (48 pitches) x quantized duration [0..5] (6 durs) = 288 tokens!
# CRUCIAL SCIENTIFIC DESIGN:
#   - Raw E2E sees raw absolute pitch + duration tokens (so it CAN memorize training keys, and faces real
#     OOD transposition shift if it fails to learn translation/transposition invariance!).
#   - Features-First (Autoseed) extracts TRANSPOSITION-INVARIANT relative interval + duration + bass-step motifs!
N_PITCH = 48    # MIDI 48..95
N_DUR   = 6     # quantized durations [0.25, 0.5, 0.75, 1.0, 1.5, 2.0+]
N_IV    = 25    # relative pitch interval [-12..+12] shifted +12
DUR_GRID = np.array([0.25, 0.50, 0.75, 1.00, 1.50, 2.00], dtype=np.float32)


def _qdur(d: float) -> int:
    return int(np.argmin(np.abs(DUR_GRID - d)))


# ==============================================================================
# 1. BUILD "THE DIG DUG POINT" DATASET (ABUNDANT CLASSICAL + RARE 8% DIG DUG!)
# ==============================================================================
def block_to_sequence(blk, key_shift: int = 0, seq_len: int = 48, rng=None):
    """Realizes a sequence of 4 blocks into a 48-note raw pitch+dur stream + relative iv stream."""
    pass


def build_digdug_point_dataset(seed: int = 1982):
    """Constructs strictly separated Train / Val / Test / Rare-DigDug / OOD-Transposed splits:
      - Mozart & Vivaldi split strictly BY PIECE (disjoint works in Train vs Test!)
      - Train keys: strictly restricted to {C, F, G} (key shifts 0, +5, -5)
      - Rare Dig Dug in Train: ONLY 8% of training sequences (iconic walking-bass + syncopated hook in keys {C, G})
      - Held-Out Rare Dig Dug Test: UNSEEN transpositions (D, Eb, A, Bb -> shifts +2, +3, -3, -2) + subtle bar permutations!
      - Held-Out OOD Transposed Classical+DigDug Test: ALL unseen pieces transposed to UNSEEN keys {D, Eb, Ab, A}!
    This directly tests Memorization vs. True Transposition-Invariant Feature Generalization!
    """
    moz_files = sorted(glob.glob(os.path.join(MIDI_CANON, "Mozart", "*.mid")))[:28]
    viv_files = sorted(glob.glob(os.path.join(MIDI_CANON, "Vivaldi", "*.mid")))[:28]
    dd_blocks = build_digdug_authentic_joint_blocks()

    # Disjoint piece-level split (65% Train, 35% Held-Out Test)
    n_tr_m = int(0.65 * len(moz_files)); n_tr_v = int(0.65 * len(viv_files))
    moz_tr = [b for p in moz_files[:n_tr_m] for b in extract_joint_bar_blocks_from_midi(p, "Mozart", max_blocks=16)]
    moz_te = [b for p in moz_files[n_tr_m:] for b in extract_joint_bar_blocks_from_midi(p, "Mozart", max_blocks=16)]
    viv_tr = [b for p in viv_files[:n_tr_v] for b in extract_joint_bar_blocks_from_midi(p, "Vivaldi", max_blocks=16)]
    viv_te = [b for p in viv_files[n_tr_v:] for b in extract_joint_bar_blocks_from_midi(p, "Vivaldi", max_blocks=16)]

    # Split Dig Dug's 6 bars: Train sees bars [0,1,2,3] & [2,3,4,5] in Train keys {0, +7};
    # Held-out Rare Dig Dug Test sees unseen transpositions {+2, +3, -3, -2} + unseen bar orderings & octave shifts!
    def _make_seq(blks_4, key_shift: int, label: int, seq_len: int = 40):
        pitches, durs, bass_ivs = [], [], []
        for b in blks_4:
            bs_p = [48 + key_shift + x[2] for x in b["bass_rel"]]
            b_mean = float(np.mean(bs_p)) if bs_p else 48.0 + key_shift
            b_step = (bs_p[-1] - bs_p[0]) if len(bs_p) >= 2 else 0
            for t_in, dur, rel, vel in b["lead_rel"]:
                p = int(np.clip(72 + key_shift + rel, 48, 95))
                pitches.append(p - 48)
                durs.append(_qdur(dur))
                bass_ivs.append(int(np.clip(b_step, -6, 6)))
        # Pad or slice cleanly to seq_len
        while len(pitches) < seq_len:
            pitches.extend(pitches[:seq_len - len(pitches)])
            durs.extend(durs[:seq_len - len(durs)])
            bass_ivs.extend(bass_ivs[:seq_len - len(bass_ivs)])
        p_arr = np.array(pitches[:seq_len], dtype=np.int64)
        d_arr = np.array(durs[:seq_len], dtype=np.int64)
        iv_arr = np.zeros(seq_len, dtype=np.int64)
        iv_arr[1:] = np.clip(np.diff(p_arr), -12, 12) + 12
        return dict(pitch=p_arr, dur=d_arr, iv=iv_arr, label=label)  # label: 0=Mozart, 1=Vivaldi, 2=DigDug (RARE!)

    rng = np.random.default_rng(seed)
    tr_keys  = [0, 5, -5]      # C, F, G (Training key support!)
    ood_keys = [2, 3, -3, -2]  # D, Eb, A, Bb (UNSEEN OOD keys!)

    def _sample_pool(pool_m, pool_v, n_m, n_v, n_d, keys_cls, keys_dd, dd_perm=False):
        seqs = []
        for _ in range(n_m):
            i0 = int(rng.integers(0, max(1, len(pool_m) - 4)))
            seqs.append(_make_seq(pool_m[i0:i0 + 4], int(rng.choice(keys_cls)), 0))
        for _ in range(n_v):
            i0 = int(rng.integers(0, max(1, len(pool_v) - 4)))
            seqs.append(_make_seq(pool_v[i0:i0 + 4], int(rng.choice(keys_cls)), 1))
        for k_d in range(n_d):
            if dd_perm:
                idxs = rng.choice(len(dd_blocks), size=4, replace=False)
                bl = [dd_blocks[i] for i in idxs]
            else:
                s0 = k_d % max(1, len(dd_blocks) - 3)
                bl = [dd_blocks[(s0 + j) % len(dd_blocks)] for j in range(4)]
            seqs.append(_make_seq(bl, int(rng.choice(keys_dd)), 2))
        rng.shuffle(seqs)
        return seqs

    # Train: 552 Classical (276 Moz + 276 Viv = 92%) + 48 Rare Dig Dug (8%) = 600 seqs (24,000 notes!)
    train_seqs = _sample_pool(moz_tr, viv_tr, 276, 276, 48, tr_keys, [0, 5], dd_perm=False)
    # In-Key Held-Out Global Test (unseen Mozart/Vivaldi pieces + DigDug in training keys)
    test_global = _sample_pool(moz_te, viv_te, 110, 110, 20, tr_keys, [0, 5], dd_perm=True)
    # Rare Dig Dug OOD Transposed Test (unseen keys + unseen bar combinations!)
    test_rare_dd = _sample_pool(moz_te, viv_te, 0, 0, 120, ood_keys, ood_keys, dd_perm=True)
    # Full OOD Transposed Test (unseen pieces + unseen keys across all 3 classes!)
    test_ood = _sample_pool(moz_te, viv_te, 90, 90, 60, ood_keys, ood_keys, dd_perm=True)

    print(f"  Dataset ready: Train={len(train_seqs)} (8.0% Rare DigDug) | GlobalTest={len(test_global)} | RareDigDugOOD={len(test_rare_dd)} | FullOOD={len(test_ood)}", flush=True)
    return dict(train=train_seqs, test_global=test_global, test_rare_dd=test_rare_dd, test_ood=test_ood)


# ==============================================================================
# 2. FEATURES-FIRST: AUTOSEED TRANSPOSITION-INVARIANT FEATURE BANK + COMPACT PREDICTOR
# ==============================================================================
class AutoseedFeatureBank:
    """Discovers transposition-invariant Positive Excess & Negative Avoided joint `(iv, dur)` motifs
    strictly on `Train` (explicitly discovering BOTH abundant classical motifs AND rare Dig Dug hooks!).
    Produces:
      1. Compact per-step interpretable feature vector `f_t in R^F` (for neural Feature Injectors!),
      2. Direct calibrated Features-First next-step log-probability `logit_iv_autoseed(t)`, `logit_dur_autoseed(t)`,
      3. Direct Features-First Rare Dig Dug detector score!
    """
    def __init__(self, train_seqs: list, n_motifs: int = 32):
        self.n_motifs = n_motifs
        # 1. Compact transposition-invariant tables (Features-First generative predictor!)
        c_iv0 = np.ones(N_IV, dtype=np.float64)
        c_du0 = np.ones(N_DUR, dtype=np.float64)
        c_iv_tr = np.ones((N_IV, N_IV), dtype=np.float64)     # iv_{t-1} -> iv_t
        c_du_tr = np.ones((N_DUR, N_DUR), dtype=np.float64)   # dur_{t-1} -> dur_t
        c_iv_du = np.ones((N_DUR, N_IV), dtype=np.float64)    # dur_{t-1} -> iv_t

        # Discover differential Positive & Negative joint (iv, dur) 2-gram and 3-gram motifs per class
        # (including Rare DigDug class via exact differential excess over background!)
        c_bg_all = Counter()
        c_bg_cls = {0: Counter(), 1: Counter(), 2: Counter()}
        c_tri_nxt = defaultdict(Counter)
        c_tri_tot = Counter()

        for s in train_seqs:
            iv = s["iv"]; du = s["dur"]; lbl = s["label"]
            for t in range(1, len(iv)):
                c_iv0[iv[t]] += 1; c_du0[du[t]] += 1
                c_iv_tr[iv[t - 1], iv[t]] += 1
                c_du_tr[du[t - 1], du[t]] += 1
                c_iv_du[du[t - 1], iv[t]] += 1
                bg = (int(iv[t - 1]), int(du[t - 1]), int(iv[t]), int(du[t]))
                c_bg_all[bg] += 1; c_bg_cls[lbl][bg] += 1
                if t >= 2:
                    ctx = (int(iv[t - 2]), int(du[t - 2]), int(iv[t - 1]), int(du[t - 1]))
                    c_tri_nxt[ctx][(int(iv[t]), int(du[t]))] += 1
                    c_tri_tot[ctx] += 1

        self.logp_iv0 = np.log(c_iv0 / c_iv0.sum())
        self.logp_du0 = np.log(c_du0 / c_du0.sum())
        self.logp_iv_tr = np.log(c_iv_tr / c_iv_tr.sum(axis=1, keepdims=True))
        self.logp_du_tr = np.log(c_du_tr / c_du_tr.sum(axis=1, keepdims=True))
        self.lr_iv_du   = np.log(c_iv_du / c_iv_du.sum(axis=1, keepdims=True)) - self.logp_iv0

        # Select top Positive Excess motifs per class (balanced: 10 Mozart, 10 Vivaldi, 12 Rare DigDug!)
        # + 6 Negative Depleted anti-motifs (avoided in DigDug!) -> total 38 explicit readable motif detectors!
        tot_all = max(sum(c_bg_all.values()), 1)
        selected_motifs = []
        seen = set()
        for cls_id, k_take in [(2, 12), (0, 10), (1, 10)]:
            tot_c = max(sum(c_bg_cls[cls_id].values()), 1)
            scored = []
            for bg, cnt in c_bg_cls[cls_id].items():
                if cnt < 3 or bg in seen:
                    continue
                p_c = (cnt + 0.5) / (tot_c + 1.0)
                p_o = (c_bg_all[bg] - cnt + 0.5) / (tot_all - tot_c + 1.0)
                llr = math.log2(p_c / p_o)
                scored.append((llr * math.sqrt(cnt), llr, bg, cls_id, +1))
            scored.sort(key=lambda x: x[0], reverse=True)
            for item in scored[:k_take]:
                selected_motifs.append((item[2], item[3], item[4], float(item[1])))
                seen.add(item[2])

        # Also 6 Negative Anti-Motifs (abundant in Mozart/Vivaldi, strictly avoided in Dig Dug!)
        tot_dd = max(sum(c_bg_cls[2].values()), 1)
        neg_scored = []
        for bg, cnt_all in c_bg_all.items():
            cnt_dd = c_bg_cls[2].get(bg, 0)
            if cnt_all >= 25 and cnt_dd == 0 and bg not in seen:
                neg_scored.append((cnt_all, bg))
        neg_scored.sort(reverse=True)
        for cnt_all, bg in neg_scored[:6]:
            selected_motifs.append((bg, 2, -1, -3.0))
            seen.add(bg)

        self.motifs = selected_motifs  # list of (bg_4tuple, owner_cls, sign, llr)
        self.motif_to_idx = {m[0]: i for i, m in enumerate(self.motifs)}

        # Top transposition-invariant 3-gram continuation rules (explicit Autoseed motif transitions!)
        self.tri_rules = {}
        for ctx, nxt_c in c_tri_nxt.items():
            tot = c_tri_tot[ctx]
            if tot >= 4:
                self.tri_rules[ctx] = {k: v / float(tot) for k, v in nxt_c.items() if v >= 2}

        # Exact feature dim = len(self.motifs) [38 binary/smoothed motif hits] + 8 local transposition-invariant stats = 46D!
        self.feat_dim = len(self.motifs) + 8
        self.n_params_compact = N_IV * N_IV + N_DUR * N_DUR + len(self.motifs) * 4 + len(self.tri_rules) * 2

    def extract_sequence_features(self, seq: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns:
          - `F_seq (L, feat_dim)`: causal transposition-invariant Autoseed features at every step t
          - `base_logit_iv (L, N_IV)`: calibrated Features-First next-interval log-probs
          - `base_logit_du (L, N_DUR)`: calibrated Features-First next-duration log-probs
        """
        iv = seq["iv"]; du = seq["dur"]
        L = len(iv)
        F_seq = np.zeros((L, self.feat_dim), dtype=np.float32)
        b_iv = np.zeros((L, N_IV), dtype=np.float32)
        b_du = np.zeros((L, N_DUR), dtype=np.float32)

        # Running causal motif-class evidence (gives low-bandwidth rare-regime context!)
        cls_acc = np.zeros(3, dtype=np.float32)
        neg_acc = 0.0

        for t in range(L):
            # 1. Motif hits at (t-1 -> t)
            if t >= 1:
                bg = (int(iv[t - 1]), int(du[t - 1]), int(iv[t]), int(du[t]))
                if bg in self.motif_to_idx:
                    mi = self.motif_to_idx[bg]
                    F_seq[t, mi] = 1.0
                    _, own, sgn, llr = self.motifs[mi]
                    if sgn > 0:
                        cls_acc[own] += min(2.0, max(0.2, llr * 0.35))
                    else:
                        neg_acc += 1.0

            # 8 compact transposition-invariant summary channels (causal!)
            iv_signed = float(iv[t] - 12)
            base_off = len(self.motifs)
            F_seq[t, base_off + 0] = iv_signed / 12.0
            F_seq[t, base_off + 1] = abs(iv_signed) / 12.0
            F_seq[t, base_off + 2] = 1.0 if abs(iv_signed) == 1 else 0.0     # chromatic half-step
            F_seq[t, base_off + 3] = 1.0 if iv_signed == 0 else 0.0          # repeated note
            F_seq[t, base_off + 4] = float(du[t]) / 5.0
            F_seq[t, base_off + 5] = float(np.tanh(cls_acc[2] / 2.5))        # RARE DIG DUG EVIDENCE!
            F_seq[t, base_off + 6] = float(np.tanh((cls_acc[0] - cls_acc[1]) / 3.0))  # Mozart vs Vivaldi!
            F_seq[t, base_off + 7] = float(np.tanh(neg_acc / 3.0))           # DigDug Negative Anti-Motif veto!

            # 2. Features-First next-step log-probs (predicting t+1 from <=t!)
            li = self.logp_iv_tr[iv[t]] + 0.35 * self.lr_iv_du[du[t]]
            ld = self.logp_du_tr[du[t]].copy()
            # Boost exact Autoseed 3-gram motif continuation (captures rare Dig Dug syncopated hook!)
            if t >= 1:
                ctx = (int(iv[t - 1]), int(du[t - 1]), int(iv[t]), int(du[t]))
                if ctx in self.tri_rules:
                    for (ni, nd), pr in self.tri_rules[ctx].items():
                        li[ni] += 2.2 * pr
                        ld[nd] += 2.2 * pr
            li = li - (np.log(np.sum(np.exp(li - np.max(li)))) + np.max(li))
            ld = ld - (np.log(np.sum(np.exp(ld - np.max(ld)))) + np.max(ld))
            b_iv[t] = li; b_du[t] = ld

        return F_seq, b_iv, b_du


def precompute_tensors(seqs: list, bank: AutoseedFeatureBank, permute_features: bool = False, seed: int = 0):
    """Precomputes GPU-ready tensors for raw tokens, Autoseed features, and Features-First base logits."""
    P = np.stack([s["pitch"] for s in seqs])
    D = np.stack([s["dur"]   for s in seqs])
    IV = np.stack([s["iv"]   for s in seqs])
    Y = np.array([s["label"] for s in seqs], dtype=np.int64)

    F_list, bi_list, bd_list = [], [], []
    for s in seqs:
        f, bi, bd = bank.extract_sequence_features(s)
        F_list.append(f); bi_list.append(bi); bd_list.append(bd)
    F_arr = np.stack(F_list)
    BI_arr = np.stack(bi_list)
    BD_arr = np.stack(bd_list)

    if permute_features:
        # Decoy/Invalid Prior Stress Test: completely permute feature & base-logit rows across sequences!
        rng = np.random.default_rng(seed + 999)
        p_idx = rng.permutation(len(seqs))
        F_arr = F_arr[p_idx].copy()
        BI_arr = BI_arr[p_idx].copy()
        BD_arr = BD_arr[p_idx].copy()

    return dict(
        pitch=torch.from_numpy(P), dur=torch.from_numpy(D), iv=torch.from_numpy(IV),
        label=torch.from_numpy(Y), feat=torch.from_numpy(F_arr),
        base_iv=torch.from_numpy(BI_arr), base_dur=torch.from_numpy(BD_arr),
    )


# ==============================================================================
# 3. NEURAL ARCHITECTURES: E2E WIDTH SWEEP + 6 FEATURE INJECTORS!
# ==============================================================================
class MusicModel(nn.Module):
    """Unified multi-mode PyTorch model supporting:
      - `mode="features_first"` : Pure compact low-bandwidth readout over Autoseed features (no raw pitch memorization!)
      - `mode="e2e"`            : Pure End-to-End GRU over raw `(pitch, dur)` tokens (variable width `d_hid`!)
      - `mode="inj1_concat"`    : Naive Early Concatenation (`[e_raw ; f_autoseed]`)
      - `mode="inj2_soft_anchor"`: Soft-Anchored Convolutional Filter Bank (`W_conv` warm-started & L2-anchored to Autoseed!)
      - `mode="inj3_film"`      : FiLM Multiplicative Gating (`h' = (1 + gamma(f)) * h + beta(f)`)
      - `mode="inj4_logit_skip"`: Low-Bandwidth Residual Logit-Skip (`logit = gate_b * base_autoseed + alpha * logit_neural`)
      - `mode="inj5_dual_highway"`: Dual-Sign Rare-Gated Residual Highway (Positive+Negative Logit-Skip + FiLM Context Gate!)
    Predicts BOTH next relative interval `iv_{t+1}`, next duration `dur_{t+1}`, AND Rare Dig Dug class `y_rare`!
    """
    def __init__(self, mode: str, feat_dim: int, d_hid: int = 64, n_layers: int = 2):
        super().__init__()
        self.mode = mode
        self.feat_dim = feat_dim
        self.d_hid = d_hid

        if mode == "features_first":
            # Low-bandwidth biological feature-first model (scales cleanly via d_hid in {8, 16, 32, 64})
            self.ff_net = nn.Sequential(
                nn.Linear(feat_dim, d_hid),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(d_hid, d_hid),
                nn.GELU(),
            )
            self.h_iv  = nn.Linear(d_hid, N_IV)
            self.h_dur = nn.Linear(d_hid, N_DUR)
            self.h_cls = nn.Linear(d_hid, 3)
            self.base_scale = nn.Parameter(torch.tensor(1.0))
            return

        # Raw token embeddings for all E2E & Injector variants
        d_emb = max(8, min(48, d_hid // 2))
        self.e_p = nn.Embedding(N_PITCH, d_emb)
        self.e_d = nn.Embedding(N_DUR, max(4, d_emb // 2))
        raw_in = d_emb + max(4, d_emb // 2)

        if mode == "inj1_concat":
            gru_in = raw_in + feat_dim
        elif mode == "inj2_soft_anchor":
            # Dedicated motif projection initialized to identity-like feature extractor + soft L2 anchor!
            self.anchor_proj = nn.Linear(feat_dim, d_emb)
            with torch.no_grad():
                init_w = torch.zeros(d_emb, feat_dim)
                for i in range(min(d_emb, feat_dim)):
                    init_w[i, i] = 1.0
                # Ensure rare Dig Dug evidence channels always survive in anchor init!
                init_w[-3:, -3:] = torch.eye(3)
                self.anchor_proj.weight.copy_(init_w)
                self.anchor_proj.bias.zero_()
            self.register_buffer("anchor_w0", self.anchor_proj.weight.detach().clone())
            gru_in = raw_in + d_emb
        else:
            gru_in = raw_in

        self.gru = nn.GRU(gru_in, d_hid, num_layers=n_layers, batch_first=True, dropout=(0.15 if n_layers > 1 else 0.0))

        if mode in ("inj3_film", "inj5_dual_highway"):
            self.film_gamma = nn.Sequential(nn.Linear(feat_dim, d_hid), nn.Tanh())
            self.film_beta  = nn.Linear(feat_dim, d_hid)

        if mode in ("inj4_logit_skip", "inj5_dual_highway"):
            # Learnable trust gate on injected base prior + neural residual gate (can turn off bad decoy priors!)
            self.prior_trust = nn.Parameter(torch.tensor(0.85))
            self.neural_alpha = nn.Parameter(torch.tensor(0.50))
            self.feat_cls_skip = nn.Linear(feat_dim, 3)

        self.h_iv  = nn.Linear(d_hid, N_IV)
        self.h_dur = nn.Linear(d_hid, N_DUR)
        self.h_cls = nn.Linear(d_hid, 3)

    def anchor_reg_loss(self) -> torch.Tensor:
        if self.mode == "inj2_soft_anchor":
            return 0.05 * torch.mean((self.anchor_proj.weight - self.anchor_w0) ** 2)
        return torch.tensor(0.0, device=DEVICE)

    def forward(self, batch: dict, ablate_injected: bool = False):
        f = batch["feat"]
        b_iv = batch["base_iv"]
        b_du = batch["base_dur"]
        if ablate_injected:
            f = torch.zeros_like(f)
            b_iv = torch.zeros_like(b_iv)
            b_du = torch.zeros_like(b_du)

        if self.mode == "features_first":
            h = self.ff_net(f)
            li = self.base_scale * b_iv + 0.4 * self.h_iv(h)
            ld = self.base_scale * b_du + 0.4 * self.h_dur(h)
            lc = self.h_cls(h.mean(dim=1))
            return li, ld, lc

        x_raw = torch.cat([self.e_p(batch["pitch"]), self.e_d(batch["dur"])], dim=-1)
        if self.mode == "inj1_concat":
            x_in = torch.cat([x_raw, f], dim=-1)
        elif self.mode == "inj2_soft_anchor":
            x_in = torch.cat([x_raw, F.gelu(self.anchor_proj(f))], dim=-1)
        else:
            x_in = x_raw

        h, _ = self.gru(x_in)

        if self.mode in ("inj3_film", "inj5_dual_highway"):
            h = (1.0 + 0.6 * self.film_gamma(f)) * h + 0.4 * self.film_beta(f)

        li = self.h_iv(h)
        ld = self.h_dur(h)
        lc = self.h_cls(h.mean(dim=1))

        if self.mode in ("inj4_logit_skip", "inj5_dual_highway"):
            pt = torch.sigmoid(self.prior_trust * 2.0)  # cleanly bounded in (0, 1) -> rejects decoy priors!
            li = pt * b_iv + self.neural_alpha * li
            ld = pt * b_du + self.neural_alpha * ld
            lc = lc + pt * self.feat_cls_skip(f.mean(dim=1))

        return li, ld, lc


def train_and_eval_model(
    mode: str,
    d_hid: int,
    n_layers: int,
    T_tr: dict,
    T_gl: dict,
    T_dd: dict,
    T_ood: dict,
    feat_dim: int,
    epochs: int = 22,
    seed: int = 42,
):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MusicModel(mode, feat_dim=feat_dim, d_hid=d_hid, n_layers=n_layers).to(DEVICE)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3 if d_hid <= 64 else 1.8e-3, weight_decay=2e-3)
    rng = np.random.default_rng(seed)
    N = len(T_tr["label"])
    bs = 48

    # Class weights for classification head (gentle boost for rare DigDug detection!)
    cls_w = torch.tensor([1.0, 1.0, 3.0], device=DEVICE)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            b = {k: v[idx].to(DEVICE) for k, v in T_tr.items()}
            li, ld, lc = model(b)
            loss_seq = (F.cross_entropy(li[:, :-1].reshape(-1, N_IV), b["iv"][:, 1:].reshape(-1)) +
                        F.cross_entropy(ld[:, :-1].reshape(-1, N_DUR), b["dur"][:, 1:].reshape(-1)))
            loss_cls = F.cross_entropy(lc, b["label"], weight=cls_w)
            loss = loss_seq + 0.35 * loss_cls + model.anchor_reg_loss()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()

    def _eval_split(T_s: dict, ablate: bool = False):
        with torch.no_grad():
            b = {k: v.to(DEVICE) for k, v in T_s.items()}
            li, ld, lc = model(b, ablate_injected=ablate)
            nats = (F.cross_entropy(li[:, :-1].reshape(-1, N_IV), b["iv"][:, 1:].reshape(-1), reduction="mean") +
                    F.cross_entropy(ld[:, :-1].reshape(-1, N_DUR), b["dur"][:, 1:].reshape(-1), reduction="mean"))
            bpn = float(nats.item()) / math.log(2.0)
            probs = torch.softmax(lc, dim=-1).cpu().numpy()
            y = T_s["label"].numpy()
            # Rare DigDug (class 2) OvR ROC-AUC if both classes present
            if len(np.unique(y == 2)) == 2:
                dd_auc = float(roc_auc_score((y == 2).astype(int), probs[:, 2]))
            else:
                dd_auc = float(np.mean(probs[:, 2]))  # mean confidence on pure DigDug OOD set
            return bpn, dd_auc

    gl_bpn, gl_dd_auc   = _eval_split(T_gl, ablate=False)
    dd_bpn, dd_conf     = _eval_split(T_dd, ablate=False)
    ood_bpn, ood_dd_auc = _eval_split(T_ood, ablate=False)
    # Feature Survival Index: how much does Rare DigDug OOD loss worsen when injected features are ablated?
    dd_bpn_abl, _       = _eval_split(T_dd, ablate=True)
    feat_survival = max(0.0, dd_bpn_abl - dd_bpn)

    # Exact Total Description Length (BIC Model Bits + Held-Out Global Data Bits)
    n_tr_notes = N * 39
    n_gl_notes = len(T_gl["label"]) * 39
    mdl_bits = 0.5 * n_params * math.log2(max(n_tr_notes, 2)) + gl_bpn * n_gl_notes
    prior_gate = float(torch.sigmoid(model.prior_trust * 2.0).item()) if hasattr(model, "prior_trust") else None

    return dict(
        n_params=n_params,
        global_bpn=gl_bpn,
        rare_dd_bpn=dd_bpn,
        ood_bpn=ood_bpn,
        global_dd_auc=gl_dd_auc,
        ood_dd_auc=ood_dd_auc,
        rare_dd_conf=dd_conf,
        mdl_bits=mdl_bits,
        feat_survival_delta_bpn=feat_survival,
        prior_trust_gate=prior_gate,
    )


# ==============================================================================
# 4. MAIN EXPERIMENT: MULTI-MINIMA SIZE SWEEP + 6 FEATURE INJECTORS BENCHMARK
# ==============================================================================
def main():
    t0 = time.time()
    print(f"\n================ TRACK AJ: 'THE DIG DUG POINT' — MULTI-MINIMA LANDSCAPE & FEATURE INJECTORS ({DEVICE}) ================", flush=True)
    data = build_digdug_point_dataset(seed=1982)
    bank = AutoseedFeatureBank(data["train"], n_motifs=32)
    print(f"  Autoseed Feature Bank: {bank.feat_dim}D transposition-invariant features ({len(bank.motifs)} positive+negative motifs) | {len(bank.tri_rules)} 3-gram rules", flush=True)

    T_tr  = precompute_tensors(data["train"],        bank)
    T_gl  = precompute_tensors(data["test_global"],  bank)
    T_dd  = precompute_tensors(data["test_rare_dd"], bank)
    T_ood = precompute_tensors(data["test_ood"],     bank)
    # Decoy (invalid/permuted) tensors for safety check!
    T_tr_dec  = precompute_tensors(data["train"],        bank, permute_features=True, seed=1)
    T_gl_dec  = precompute_tensors(data["test_global"],  bank, permute_features=True, seed=2)
    T_dd_dec  = precompute_tensors(data["test_rare_dd"], bank, permute_features=True, seed=3)
    T_ood_dec = precompute_tensors(data["test_ood"],     bank, permute_features=True, seed=4)

    seeds = [42, 142, 242]

    # ------------------------------------------------------------------
    # EXPERIMENT 1: MULTI-MINIMA MODEL-SIZE SWEEP (k: 300 -> 400,000!)
    # ------------------------------------------------------------------
    print("\n--- EXPERIMENT 1: MODEL-SIZE LANDSCAPE (FEATURES-FIRST vs END-TO-END ACROSS 3.5 ORDERS OF MAGNITUDE!) ---", flush=True)
    ff_sweep = []
    for dh in (8, 16, 32, 64):
        runs = [train_and_eval_model("features_first", dh, 1, T_tr, T_gl, T_dd, T_ood, bank.feat_dim, epochs=22, seed=s) for s in seeds]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in ("global_bpn", "rare_dd_bpn", "ood_bpn", "ood_dd_auc", "mdl_bits")}
        agg["n_params"] = runs[0]["n_params"] + bank.n_params_compact
        agg["readout_params"] = runs[0]["n_params"]
        agg["rare_dd_se"] = round(float(np.std([r["rare_dd_bpn"] for r in runs]) / math.sqrt(len(seeds))), 4)
        # Recompute exact MDL including Autoseed feature bank params!
        agg["total_mdl_bits"] = round(0.5 * agg["n_params"] * math.log2(len(data["train"]) * 39) + agg["global_bpn"] * len(data["test_global"]) * 39, 1)
        ff_sweep.append(agg)
        print(f"  [Features-First d={dh:3d}] TotalParams={agg['n_params']:6d} | Global={agg['global_bpn']:.3f} | RareDD={agg['rare_dd_bpn']:.3f}±{agg['rare_dd_se']:.3f} | OOD={agg['ood_bpn']:.3f} | OOD-DD-AUC={agg['ood_dd_auc']:.3f} | MDL={agg['total_mdl_bits']:.0f}b", flush=True)

    e2e_sweep = []
    for dh, nl in [(8, 1), (16, 1), (32, 1), (64, 2), (128, 2), (256, 2), (384, 2)]:
        runs = [train_and_eval_model("e2e", dh, nl, T_tr, T_gl, T_dd, T_ood, bank.feat_dim, epochs=24, seed=s) for s in seeds]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in ("global_bpn", "rare_dd_bpn", "ood_bpn", "ood_dd_auc", "mdl_bits")}
        agg["n_params"] = runs[0]["n_params"]
        agg["rare_dd_se"] = round(float(np.std([r["rare_dd_bpn"] for r in runs]) / math.sqrt(len(seeds))), 4)
        agg["total_mdl_bits"] = round(agg["mdl_bits"], 1)
        e2e_sweep.append(agg)
        print(f"  [End-to-End     d={dh:3d}] TotalParams={agg['n_params']:6d} | Global={agg['global_bpn']:.3f} | RareDD={agg['rare_dd_bpn']:.3f}±{agg['rare_dd_se']:.3f} | OOD={agg['ood_bpn']:.3f} | OOD-DD-AUC={agg['ood_dd_auc']:.3f} | MDL={agg['total_mdl_bits']:.0f}b", flush=True)

    # ------------------------------------------------------------------
    # EXPERIMENT 2: BENCHMARK OF 6 FEATURE INJECTORS (+ DECOY SAFETY!)
    # ------------------------------------------------------------------
    print("\n--- EXPERIMENT 2: SYSTEMATIC BENCHMARK OF 6 FEATURE INJECTORS (d=64, 2-LAYER GRU BACKBONE, 3 SEEDS) ---", flush=True)
    injector_specs = [
        ("Inj-0: Pure E2E (None)",         "e2e",              False),
        ("Inj-1: Early Concat",            "inj1_concat",      False),
        ("Inj-2: Soft-Anchored Filter",    "inj2_soft_anchor", False),
        ("Inj-3: FiLM Modulated Gate",     "inj3_film",        False),
        ("Inj-4: Residual Logit-Skip",     "inj4_logit_skip",  False),
        ("Inj-5: Dual-Sign Highway+FiLM",  "inj5_dual_highway", False),
        ("Safety: Decoy Prior -> Inj-5",   "inj5_dual_highway", True),
    ]
    inj_results = []
    for lbl, m_name, is_decoy in injector_specs:
        tr_, gl_, dd_, ood_ = (T_tr_dec, T_gl_dec, T_dd_dec, T_ood_dec) if is_decoy else (T_tr, T_gl, T_dd, T_ood)
        runs = [train_and_eval_model(m_name, 64, 2, tr_, gl_, dd_, ood_, bank.feat_dim, epochs=24, seed=s) for s in seeds]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in ("global_bpn", "rare_dd_bpn", "ood_bpn", "ood_dd_auc", "feat_survival_delta_bpn")}
        agg["label"] = lbl; agg["mode"] = m_name; agg["is_decoy"] = is_decoy
        agg["n_params"] = runs[0]["n_params"]
        agg["rare_dd_se"] = round(float(np.std([r["rare_dd_bpn"] for r in runs]) / math.sqrt(len(seeds))), 4)
        agg["prior_trust_gate"] = round(float(np.mean([r["prior_trust_gate"] for r in runs])), 3) if runs[0]["prior_trust_gate"] is not None else None
        inj_results.append(agg)
        pt_s = f" | TrustGate={agg['prior_trust_gate']:.2f}" if agg["prior_trust_gate"] is not None else ""
        print(f"  {lbl:32s} | Glb={agg['global_bpn']:.3f} | RareDD={agg['rare_dd_bpn']:.3f}±{agg['rare_dd_se']:.3f} | OOD={agg['ood_bpn']:.3f} | OOD-DD-AUC={agg['ood_dd_auc']:.3f} | SurvΔ={agg['feat_survival_delta_bpn']:+.3f}b{pt_s}", flush=True)

    # ------------------------------------------------------------------
    # 4-PANEL PUBLICATION FIGURE
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(17.2, 10.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.25, top=0.90, bottom=0.09, left=0.06, right=0.97)
    fig.suptitle(
        "Track AJ — 'The Dig Dug Point': Multi-Minima Model-Size Landscape (k), End-to-End vs. Features-First & 6 Feature Injectors",
        fontsize=12.6, fontweight="bold", y=0.962
    )

    # Panel A: Model-Size Landscape (log10 Params vs. Global & Rare Dig Dug OOD Predictive Loss!)
    ax = fig.add_subplot(gs[0, 0])
    x_ff  = [math.log10(r["n_params"]) for r in ff_sweep]
    x_e2e = [math.log10(r["n_params"]) for r in e2e_sweep]
    ax.plot(x_e2e, [r["global_bpn"]  for r in e2e_sweep], "o-",  color="#4338ca", lw=2.2, label="E2E Neural: Global In-Key Test (↓)")
    ax.plot(x_e2e, [r["rare_dd_bpn"] for r in e2e_sweep], "s--", color="#dc2626", lw=2.2, label="E2E Neural: Rare Dig Dug OOD (↓)")
    ax.plot(x_ff,  [r["global_bpn"]  for r in ff_sweep],  "^-",  color="#059669", lw=2.4, ms=8, label="Features-First: Global Test (↓)")
    ax.plot(x_ff,  [r["rare_dd_bpn"] for r in ff_sweep],  "D--", color="#0f766e", lw=2.4, ms=7, label="Features-First: Rare Dig Dug OOD (↓)")
    # Also overlay best injector (Inj-5) right at log10(n_params)!
    best_inj = min([r for r in inj_results if not r["is_decoy"]], key=lambda x: x["rare_dd_bpn"])
    ax.scatter([math.log10(best_inj["n_params"])], [best_inj["rare_dd_bpn"]], s=220, marker="*", c="#f59e0b", edgecolors="#0f172a", lw=1.2, zorder=6, label=f"Best Injector ({best_inj['label'].split(':')[0]}): RareDD={best_inj['rare_dd_bpn']:.2f}b")
    ax.set_xlabel("Model Complexity: log10(# Parameters)", fontsize=8.4)
    ax.set_ylabel("Held-Out Predictive Loss (bits/note ↓)", fontsize=8.4)
    ax.set_title("A. Model-Size Landscape: Features-First Valley vs. E2E Rare/OOD Gap", fontsize=9.3, fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper right"); ax.grid(alpha=0.25)

    # Panel B: Total Description Length (MDL) Landscape + OOD Rare Dig Dug Detection AUROC across k!
    ax = fig.add_subplot(gs[0, 1])
    ax2 = ax.twinx()
    ax.plot(x_ff,  [r["total_mdl_bits"] / 1000.0 for r in ff_sweep],  "^-", color="#059669", lw=2.3, ms=8, label="Features-First Total MDL (kbits ↓)")
    ax.plot(x_e2e, [r["total_mdl_bits"] / 1000.0 for r in e2e_sweep], "o-", color="#4338ca", lw=2.2, label="E2E Neural Total MDL (kbits ↓)")
    ax2.plot(x_ff,  [r["ood_dd_auc"] for r in ff_sweep],  "D:", color="#0f766e", lw=2.0, label="Features-First OOD DigDug AUROC (↑)")
    ax2.plot(x_e2e, [r["ood_dd_auc"] for r in e2e_sweep], "s:", color="#dc2626", lw=2.0, label="E2E Neural OOD DigDug AUROC (↑)")
    ax.set_yscale("log")
    ax.set_xlabel("Model Complexity: log10(# Parameters)", fontsize=8.4)
    ax.set_ylabel("Total Test MDL (kilobits, log scale ↓)", fontsize=8.2)
    ax2.set_ylabel("OOD Transposed Rare Dig Dug Detection AUROC (↑)", fontsize=8.0, color="#dc2626")
    ax2.set_ylim(0.45, 1.05)
    ax.set_title("B. Total MDL & OOD Rare Dig Dug Recovery Across Scales k", fontsize=9.3, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.9, loc="center left"); ax.grid(alpha=0.25)

    # Panel C: Feature Injector Head-to-Head (Global vs. Rare Dig Dug OOD vs. Full OOD bits/note!)
    ax = fig.add_subplot(gs[1, 0])
    xi = np.arange(len(inj_results))
    ilbls = [r["label"].replace(": ", "\n").replace(" -> ", "\n-> ") for r in inj_results]
    v_gl  = [r["global_bpn"]  for r in inj_results]
    v_dd  = [r["rare_dd_bpn"] for r in inj_results]
    v_ood = [r["ood_bpn"]     for r in inj_results]
    w3 = 0.26
    ax.bar(xi - w3, v_gl,  width=w3, color="#0284c7", label="Global In-Key (↓)")
    ax.bar(xi,      v_dd,  width=w3, color="#059669", label="Rare Dig Dug OOD (↓)")
    ax.bar(xi + w3, v_ood, width=w3, color="#ea580c", label="Full OOD Keys (↓)")
    for i in range(len(inj_results)):
        ax.text(i, v_dd[i] + 0.08, f"{v_dd[i]:.2f}", ha="center", fontsize=7.2, fontweight="bold", color="#065f46")
    ax.set_xticks(xi); ax.set_xticklabels(ilbls, fontsize=6.8)
    ax.set_ylim(0, max(max(v_dd), max(v_ood)) + 1.1)
    ax.set_ylabel("Held-Out Predictive Loss (bits/note ↓)", fontsize=8.2)
    ax.set_title("C. Feature Injector Benchmark (d=64 Backbone, 3 Seeds + Decoy Prior Safety!)", fontsize=9.2, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Feature Survival Index (Does SGD Actually KEEP Using the Injected Rare Features?!) & OOD AUROC!
    ax = fig.add_subplot(gs[1, 1])
    surv = [r["feat_survival_delta_bpn"] for r in inj_results]
    aucs = [r["ood_dd_auc"] for r in inj_results]
    ax2d = ax.twinx()
    cols_d = ["#94a3b8" if r["is_decoy"] else ("#059669" if s > 0.30 else "#4338ca") for r, s in zip(inj_results, surv)]
    ax.bar(xi - 0.17, surv, width=0.34, color=cols_d, alpha=0.90, label="Feature Survival ΔLoss on Ablation (bits ↑)")
    ax2d.bar(xi + 0.17, aucs, width=0.34, color="#ea580c", alpha=0.80, label="OOD Rare Dig Dug AUROC (↑)")
    for i in range(len(inj_results)):
        ax.text(i - 0.17, surv[i] + 0.04, f"{surv[i]:.2f}", ha="center", fontsize=7.2, fontweight="bold")
        ax2d.text(i + 0.17, aucs[i] + 0.015, f"{aucs[i]:.2f}", ha="center", fontsize=7.1, fontweight="bold", color="#9a3412")
    ax.set_xticks(xi); ax.set_xticklabels(ilbls, fontsize=6.8)
    ax.set_ylim(0, max(surv) + 0.55); ax2d.set_ylim(0.40, 1.12)
    ax.set_ylabel("Injected Feature Utilization (Ablation Δbits ↑)", fontsize=8.1)
    ax2d.set_ylabel("OOD Rare Dig Dug Detection AUROC (↑)", fontsize=8.0, color="#9a3412")
    ax.set_title("D. Which Feature Injectors Actually Survive SGD? (+Decoy Gate Check)", fontsize=9.2, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2d.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.9, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig_png = os.path.join(OUT_DIR, "track_aj_digdug_minima_injectors.png")
    fig_pdf = os.path.join(OUT_DIR, "track_aj_digdug_minima_injectors.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        device=str(DEVICE),
        autoseed_bank=dict(feat_dim=bank.feat_dim, n_motifs=len(bank.motifs), n_tri_rules=len(bank.tri_rules), compact_params=bank.n_params_compact),
        features_first_sweep=ff_sweep,
        end_to_end_sweep=e2e_sweep,
        feature_injectors=inj_results,
    )
    with open(os.path.join(OUT_DIR, "track_aj_digdug_minima_injectors.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AJ in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
